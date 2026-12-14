"""Branch the trained planner at the first physical three-box tower on fresh layouts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import mujoco
import numpy as np
import torch

from assignment.training.data.signals import tower
from assignment.training.data.task import STATE_SPEC, StackTaskEnv, TaskConfig
from assignment.training.planning.evaluate import (
    make_agent,
    scene_goal_frames,
)
from assignment.training.training.diagnostic_episode import run_episode
from assignment.training.planning.fourth_profile import DIMS, RADIUS, context, profiles
from assignment.training.training.fit_box_choice import save
from assignment.training.training.option_eval import accelerate
from assignment.training.training.replay_fourth_placement import (
    fork_agent,
    fork_env,
    tile,
)
from assignment.training.training.world_error_roots import write_npz

PROTOCOL = Path("docs/contact_planner/evaluation/fourth-feedback-protocol.json")
OUT = Path("outputs/fourth-feedback-v1")
GOALS = OUT / "goals/goals.npz"
SETTINGS = json.loads(PROTOCOL.read_text())["incumbent"]
CONFIG = {name: SETTINGS[name] for name in ("motion_profile", "option_outcome_model")}
TASK = dict(target_count=4, horizon=1795, terminate_on_ground=False)


def agent_for(model=None):
    torch.set_num_threads(1)
    settings = dict(CONFIG)
    if model is not None:
        settings["fourth_placement_model"] = str(model)
    agent = make_agent("contact-mcts", SETTINGS["policy"], SETTINGS["world"], settings)
    accelerate(agent)
    return agent


def integration(env):
    state = np.empty(mujoco.mj_stateSize(env.env.model, STATE_SPEC))
    mujoco.mj_getState(env.env.model, env.env.data, state, STATE_SPEC)
    return state


def rootspec(env):
    row = env.env.history[-1]
    members = tower(row, env.goal, env.half)[0]
    centers = row["object_pose"][members, :3]
    centers = centers[np.argsort(centers[:, 2])]
    return dict(
        step=env.steps,
        protected=np.flatnonzero(members).tolist(),
        centers=centers.tolist(),
        max_adjacent_offset_mm=float(
            np.linalg.norm(np.diff(centers[:, :2], axis=0), axis=1).max() * 1000
        ),
    )


def physical_step(env, action, metrics, digest=None):
    _, _, terminated, truncated, info = env.step(action)
    count = int(info["count"])
    metrics["peak"] = max(metrics["peak"], count)
    metrics.update(final=count, strict=bool(info["success"]), steps=env.steps)
    if count == 4 and metrics["first_four"] is None:
        metrics["first_four"] = env.steps
    if digest is not None:
        for value in (action, env.env.data.qpos, env.env.data.qvel, env.env.targets):
            digest.update(value.tobytes())
    return terminated or truncated


def finish(env, agent, metrics, protected):
    tower_members = tower(env.env.history[-1], env.goal, env.half)[0]
    metrics.update(
        retained=int(tower_members[protected].sum()),
        visual_fourth_step=agent.fourth_step,
    )
    return metrics


def rollout(env, agent, metrics, protected, pending=(), digest=None, capture=False):
    branch = None
    while True:
        if len(pending):
            block, pending = pending, ()
        else:
            # The option will be selected inside this call using the next RGB frame.
            guide = agent.guide
            can_select = (
                capture
                and branch is None
                and agent.fourth_step is None
                and guide.phase == "select"
                and len(guide.placed) == 3
                and any(
                    i not in guide.placed and i not in guide.failed for i in range(4)
                )
            )
            if can_select:
                branch = fork_env(env), fork_agent(agent), metrics.copy()
            block = agent.step(tile(env))
            if can_select and agent.fourth_step is None:
                raise RuntimeError("Expected fourth option was not selected")
        for action in block:
            if physical_step(env, action, metrics, digest):
                return finish(env, agent, metrics, protected), branch


class Probe:
    def __init__(self, direction):
        self.direction = direction
        self.record = None

    def __call__(self, guide, base):
        profile = profiles(base, np.asarray([self.direction]))[0]
        self.record = dict(
            context=context(guide).tolist(),
            base=base.tolist(),
            delta=((profile[DIMS] - base[DIMS]) / RADIUS).tolist(),
        )
        return profile


def utility(row):
    return (
        row["peak"]
        + 0.30 * row["final"]
        + 0.25 * row["strict"]
        + 0.10 * row["retained"] / 3
        + 0.05 * row["strict"] * (1 - row["steps"] / TASK["horizon"])
    )


def search(seed, branch, protected, incumbent):
    base_env, base_agent, prior = branch
    cache, points, results = {}, [], []
    progress = OUT / "roots" / f"{seed}.progress"
    if progress.exists():
        saved = json.loads(progress.read_text())
        if saved["baseline"] != incumbent:
            raise RuntimeError("Cannot reuse branches after a change to the incumbent")
        points, results, observed = saved["points"], saved["results"], saved["observed"]
        cache = {tuple(point): i for i, point in enumerate(points)}
    else:
        observed = None

    def evaluate(direction):
        nonlocal observed
        key = tuple(direction)
        if key not in cache:
            env, agent = fork_env(base_env), fork_agent(base_agent)
            probe = agent.fourth_placement_model = Probe(direction)
            final, _ = rollout(env, agent, prior.copy(), protected)
            if probe.record is None:
                raise RuntimeError("Branch missed the fourth option")
            if not points and final != incumbent:
                raise RuntimeError("Zero motion changed the baseline outcome")
            if observed is None:
                observed = {k: probe.record[k] for k in ("context", "base")}
            cache[key] = len(points)
            points.append(direction.tolist())
            results.append(
                dict(**final, utility=utility(final), delta=probe.record["delta"])
            )
            save(
                progress,
                dict(
                    baseline=incumbent,
                    observed=observed,
                    points=points,
                    results=results,
                ),
            )
        return cache[key]

    def scores(ids):
        return np.asarray([results[i]["utility"] for i in ids])

    rng = np.random.default_rng([seed, 59071])
    draws = rng.uniform(-1, 1, (4, 3, 4))
    origin = evaluate(np.zeros(4))
    shared = [evaluate(x) for x in draws[0]]
    arms = {name: [origin, *shared] for name in ("random", "empso")}
    arms["random"].extend(evaluate(x) for x in draws[1:].reshape(-1, 4))
    x = draws[0].copy()
    p, best_ids = x.copy(), np.asarray(shared)
    weaker = scores(best_ids) < scores([origin])[0]
    p[weaker], best_ids[weaker] = 0, origin
    momentum = velocity = np.zeros_like(x)
    for _ in range(3):
        r1, r2 = rng.random((2, *x.shape))
        best = p[np.argmax(scores(best_ids))]
        momentum = 0.5 * momentum + 0.5 * velocity
        nxt = np.clip(x + momentum + 1.5 * r1 * (p - x) + 1.5 * r2 * (best - x), -1, 1)
        velocity, x = nxt - x, nxt
        ids = np.array([evaluate(point) for point in x])
        arms["empso"].extend(ids.tolist())
        improved = scores(ids) > scores(best_ids)
        p[improved], best_ids[improved] = x[improved], ids[improved]
    members = tower(base_env.env.history[-1], base_env.goal, base_env.half)[0]
    return dict(
        **observed,
        decision_step=base_env.steps,
        decision_count=int(members.sum()),
        protected_at_decision=int(members[protected].sum()),
        points=points,
        results=results,
        arms=arms,
    )


def collect(seed):
    folder = OUT / "roots"
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / f"{seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    agent = agent_for()
    agent.reset(*scene_goal_frames(str(GOALS), seed), seed)
    env = StackTaskEnv(TaskConfig(**TASK), seed)
    env.reset(("init", seed))
    env.env.resolution = 128
    if env.start_count:
        raise ValueError("Expected empty starting tower")
    root, spec, prefix = None, None, []
    original = hashlib.sha256()
    metrics = dict(peak=0, final=0, strict=False, steps=0, first_four=None)
    done = False
    while not done:
        block = agent.step(tile(env))
        for i, action in enumerate(block):
            done = physical_step(env, action, metrics, original if root else None)
            if root is None:
                prefix.append(action.copy())
                if metrics["final"] == 3:
                    spec = rootspec(env)
                    pending = block[i + 1 :].copy()
                    root = fork_env(env), fork_agent(agent), metrics.copy(), pending
                    archive = dict(
                        prefix=np.asarray(prefix),
                        pending=pending,
                        integration=integration(env),
                        targets=env.env.targets,
                        protected=spec["protected"],
                        hold=env.hold,
                    )
                    for name in ("generator", "extra_generator", "option_generator"):
                        archive[name] = getattr(agent, name).get_state().cpu().numpy()
                    write_npz(path.with_suffix(".npz"), **archive)
            if done:
                break
    record = dict(
        seed=seed,
        root=spec,
        baseline=finish(env, agent, metrics, spec["protected"] if spec else []),
    )
    if root:
        sim, copy_agent, prefix_metrics, pending = root
        check = hashlib.sha256()
        if prefix_metrics["steps"] == metrics["steps"]:
            replay, branch = (
                finish(sim, copy_agent, prefix_metrics, spec["protected"]),
                None,
            )
        else:
            replay, branch = rollout(
                sim, copy_agent, prefix_metrics, spec["protected"], pending, check, True
            )
        if check.digest() != original.digest() or replay != record["baseline"]:
            raise RuntimeError(f"Native replay diverged for scene {seed}")
        record.update(exact=True, suffix_sha256=check.hexdigest())
        if branch is not None:
            record["search"] = search(seed, branch, spec["protected"], replay)
        elif agent.fourth_step is not None and agent.fourth_step >= spec["step"]:
            raise RuntimeError("Missed fourth decision after the physical root")
    env.close()
    save(path, record)
    path.with_suffix(".progress").unlink(missing_ok=True)
    print(
        "root",
        seed,
        record["baseline"],
        "branches",
        len(record.get("search", {}).get("points", [])),
        flush=True,
    )
    return record


def retreat_check(agent, seed, official):
    """Continue beyond early strict success to observe withdrawal within the original deadline."""
    agent.reset(*scene_goal_frames(str(GOALS), seed), seed)
    env = StackTaskEnv(TaskConfig(**TASK), seed)
    env.reset(("init", seed))
    env.env.resolution = 128
    peak, stop = 0, None
    try:
        while True:
            block = agent.step(tile(env))
            for action in block:
                _, _, term, trunc, info = env.step(action)
                peak = max(peak, info["placed"])
                if stop is None and (term or trunc):
                    measured = (env.steps, peak, info["count"], bool(info["success"]))
                    expected = tuple(
                        official[k]
                        for k in ("steps", "max_placed", "final_count", "success")
                    )
                    if measured != expected:
                        raise RuntimeError(
                            "Withdrawal diagnostic changed the official episode"
                        )
                    stop = env.steps
                    stop_phase = agent.guide.phase
                if stop is not None:
                    withdrawn = (
                        agent.guide.phase in ("inspect", "settle", "park")
                        and agent.fourth_step is not None
                    )
                    if (
                        withdrawn
                        or env.steps >= min(TASK["horizon"], stop + 120)
                        or env.env.status != "running"
                    ):
                        return dict(
                            official_step=stop,
                            official_phase=stop_phase,
                            step=env.steps,
                            phase=agent.guide.phase,
                            withdrawal_observed=withdrawn,
                            count=info["count"],
                            capped=not withdrawn,
                        )
    finally:
        env.close()


def feedback(job):
    seed, label, split = job
    dest = OUT / "episodes" / split / label
    dest.mkdir(exist_ok=True, parents=True)
    path = dest / f"{seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    model = None if label == "champion" else OUT / "models" / f"{label}.npz"
    agent = agent_for(model)
    row = run_episode(
        (
            "contact-mcts",
            SETTINGS["policy"],
            SETTINGS["world"],
            CONFIG,
            seed,
            TASK,
            128,
            None,
            str(GOALS),
            0,
        ),
        agent=agent,
    )
    row["visual_fourth_step"] = agent.fourth_step
    row["fourth_changed"] = agent.fourth_changed
    if split == "confirm":
        with np.load(GOALS) as archive:
            check = seed in archive["seeds"][80:88]
        if check:
            row["withdrawal"] = retreat_check(agent, seed, row)
    save(path, row)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["pilot", "expand", "dev", "confirm"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--labels", nargs="+", default=["champion"])
    args = p.parse_args()
    with np.load(GOALS) as bundle:
        seeds = bundle["seeds"].tolist()
    bounds = dict(pilot=(0, 16), expand=(16, 64), dev=(64, 80), confirm=(80, 128))
    start, end = bounds[args.stage]
    scenes = seeds[start:end]
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        if args.stage in ("pilot", "expand"):
            list(pool.map(collect, scenes))
        else:
            jobs = [(s, label, args.stage) for label in args.labels for s in scenes]
            list(pool.map(feedback, jobs))


if __name__ == "__main__":
    main()
