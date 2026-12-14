"""Matched-budget physical option search from states reached by frozen MCTS."""

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import json
import multiprocessing as mp
from pathlib import Path
import pickle
import time

import numpy as np

from assignment.training.data.signals import tower
from assignment.training.data.task import StackTaskEnv, TaskConfig
from assignment.training.planning.contact_guide import ACTION_SCALE
from assignment.training.planning.motion_profile import MotionGuide, PARAMETERS, features
from assignment.training.planning.visual_geometry import VisualBox
from assignment.training.training.fit_box_choice import save
from cube_pick.sharpa import SharpaCubeEnv

OUT = Path("outputs/mcts-option-swarm-v1")
POP = 6
GENERATIONS = 4


def branch(sim):
    cloned = copy.copy(sim)
    cloned.data = copy.copy(sim.data)
    cloned.targets = sim.targets.copy()
    return cloned


class TeacherGuide(MotionGuide):
    """Offline teacher observes native centroids at controller decision boundaries."""

    def observe_target(self, frame):
        box = self.boxes[self.index]
        q = self.sim.object_qids[self.index]
        pos = self.sim.data.qpos[q : q + 3].copy()
        self.last_observation = VisualBox(box.color, pos, box.size, 0.0, True)
        if self.phase in ("clear", "approach") and pos[2] < box.size[2] / 2 + 0.015:
            self.source[:2] = pos[:2]
        return self.last_observation


def simulate(original, root, values, protected, goal, half, *, trace=False, camera=False, states=None,
             continuation=None):
    sim = branch(original)
    guide = copy.deepcopy(root["guide"])
    guide.__class__ = MotionGuide if camera else TeacherGuide
    if not camera:
        guide.sim = sim
    guide.apply(values)
    target = guide.index
    budget = min(620, 1795 - root["step"])
    commands = []
    peak_z = 0.0
    count = 0
    stable = 0
    distance = 1.0
    preserved = False
    acquired = False
    phases = []
    for t in range(0, budget, 5):
        if guide.phase == "settle" and guide.age >= 15:
            break
        frame = np.concatenate(list(sim.render()), axis=1) if camera else None
        guide.decide(frame)
        phases.append(guide.phase)
        if states is not None:
            from assignment.training.training.option_chunk_flow import option_features

            states.append(option_features(guide))
        for _ in range(min(5, budget - t)):
            desired, limits = guide.desired()
            action = np.clip(
                np.clip(desired - guide.targets, -limits, limits) / ACTION_SCALE, -1.0, 1.0
            ).astype("f")
            # Same bounded motor integration as MixedStackEnv.step. Extra task reward and
            # observation calculations have no effect on mjData and are omitted in branches.
            SharpaCubeEnv.step(sim, action)
            guide.targets = np.clip(guide.targets + ACTION_SCALE * action, guide.low, guide.high)
            guide.age += 1
            guide.step_count += 1
            if trace:
                commands.append(action)
            count += 1
        q = sim.object_qids[target]
        pos = sim.data.qpos[q : q + 3]
        distance = float(np.linalg.norm(pos[:2] - root["guide"].goal))
        peak_z = max(peak_z, float(pos[2]))
        if guide.phase in ("release", "retreat", "inspect", "settle") or t + 5 >= budget:
            row = sim.privileged()
            members, _ = tower(row, goal, half)
            preserved = bool(np.all(members[protected]))
            acquired = bool(members[target] and preserved)
            stable = stable + 5 if acquired else 0
        if guide.phase == "failed":
            break
    row = sim.privileged()
    members, _ = tower(row, goal, half)
    retained = bool(np.all(members[protected]))
    success = bool(retained and members[target] and stable >= 15)
    # Rank a safe addition first, then duration and centering. Failed searches
    # receive smooth credit for carrying towards the real visual support.
    score = (
        10 * success
        + 2 * retained
        + float(members[target])
        + min(peak_z, 0.16)
        - 2.4 * min(distance, 0.6)
        - 0.0020 * count
    )
    result = dict(
        score=float(score),
        success=success,
        retained=retained,
        steps=count,
        distance=distance,
        height=peak_z,
        final=int(members.sum()),
        last_phase=guide.phase,
    )
    if continuation is not None and success:
        # The order study continues this exact offline branch from its final
        # contacts and motor targets. No state is kept during ordinary search.
        if not camera:
            del guide.sim
            guide.__class__ = MotionGuide
        continuation.update(sim=sim, guide=guide)
    return result, np.asarray(commands), phases


def search(path, i, folder):
    with path.open("rb") as f:
        track = pickle.load(f)
    seed = track["seed"]
    r = track["roots"][i]
    dest = folder / f"{seed}-{i:02d}"
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
    env.reset(("init", seed))
    sim = env.env
    try:
        # Verify the fast branch uses the very same physics as a standard environment step.
        a = track["actions"][0]
        fast = branch(sim)
        SharpaCubeEnv.step(fast, a)
        test = branch(sim)
        test.history = sim.history.copy()
        test.step(a)
        np.testing.assert_array_equal(fast.data.qpos, test.data.qpos)
        np.testing.assert_array_equal(fast.data.qvel, test.data.qvel)
        for a in track["actions"][: r["step"]]:
            SharpaCubeEnv.step(sim, a)
        row = sim.privileged()
        protected, _ = tower(row, env.goal, env.half)
        metadata = dict(
            seed=seed,
            root=i,
            step=r["step"],
            box=int(r["box"]),
            level=int(r["level"]),
            physical_start=int(protected.sum()),
            features=features(r["guide"]).tolist(),
        )
        if protected[r["box"]] or 1795 - r["step"] < 220:
            save(
                dest.with_suffix(".json"),
                dict(**metadata, skipped="already in tower or fewer than 220 controls"),
            )
            return
        dims = len(PARAMETERS)
        rng = np.random.default_rng([seed, i, 8953])
        random_points = rng.uniform(-1, 1, (GENERATIONS, POP, dims))
        multipliers = rng.random((GENERATIONS - 1, 2, POP, dims))
        points, results, cache = [], [], {}

        def evaluate(x):
            key = x.tobytes()
            if key not in cache:
                cache[key] = len(points)
                points.append(x.copy())
                results.append(simulate(sim, r, x, protected, env.goal, env.half)[0])
            return cache[key]

        def scores(ids):
            return np.array([results[j]["score"] for j in ids])

        origin = evaluate(np.zeros(dims))
        random_ids = [evaluate(x) for x in random_points.reshape(-1, dims)]
        arms = dict(identity=[origin], random=[origin] + random_ids)
        for name in ("empso", "pso"):
            x = random_points[0].copy()
            p = x.copy()
            pids = np.array(random_ids[:POP])
            weaker = scores(pids) < results[origin]["score"]
            p[weaker] = 0
            pids[weaker] = origin
            ids = [origin] + random_ids[:POP]
            velocity = np.zeros_like(x)
            momentum = np.zeros_like(x)
            for r1, r2 in multipliers:
                best = p[scores(pids).argmax()]
                momentum = 0.5 * momentum + 0.5 * velocity if name == "empso" else 0.5 * velocity
                nxt = np.clip(x + momentum + 1.5 * r1 * (p - x) + 1.5 * r2 * (best - x), -1, 1)
                velocity, x = nxt - x, nxt
                new = np.array([evaluate(v) for v in x])
                ids.extend(new.tolist())
                improved = scores(new) > scores(pids)
                p[improved], pids[improved] = x[improved], new[improved]
            arms[name] = ids
        tapes = {}
        winners = {}
        for name, ids in arms.items():
            best = ids[scores(ids).argmax()]
            winners[name] = best
            if best not in tapes:
                result, actions, _ = simulate(sim, r, points[best], protected, env.goal, env.half, trace=True)
                if result != results[best]:
                    raise RuntimeError("Native replay of a winning option diverged")
                tapes[best] = actions
        np.savez_compressed(
            dest.with_suffix(".npz"),
            points=points,
            current=r["current"],
            goal=r["goal"],
            **{f"tape{k}": v for k, v in tapes.items()},
        )
        save(
            dest.with_suffix(".json"),
            dict(**metadata, budget=1 + POP * GENERATIONS, results=results, winners=winners, arms=arms),
        )
        print(
            seed, i, [(n, results[j]["success"], results[j]["steps"]) for n, j in winners.items()], flush=True
        )
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--layouts", type=int, default=24)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    folder = args.out / "teacher"
    folder.mkdir(parents=True, exist_ok=True)
    from assignment.training.training.mcts_option_roots import GOALS

    with np.load(GOALS) as data:
        expected = list(map(int, data["seeds"][: args.layouts]))
    pending = {}
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        while True:
            live = set(pending.values())
            total = 0
            ready = 0
            for seed in expected:
                root = args.out / "roots" / f"{seed}.json"
                if not root.exists():
                    continue
                ready += 1
                n = len(json.loads(root.read_text())["roots"])
                for i in range(n):
                    key = seed, i
                    if (folder / f"{seed}-{i:02d}.json").exists():
                        continue
                    total += 1
                    if key not in live:
                        pending[pool.submit(search, root.with_suffix(".pkl"), i, folder)] = key
            if pending:
                finished, _ = wait(pending, timeout=15, return_when=FIRST_COMPLETED)
                for f in finished:
                    f.result()
                    del pending[f]
            elif ready == len(expected) and not total:
                break
            else:
                time.sleep(5)


if __name__ == "__main__":
    main()
