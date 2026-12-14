"""Distill physical option winners into prefix parameters and the action diffusion policy."""

import argparse
import json
import mujoco
import pickle
from pathlib import Path

import numpy as np
import torch

from assignment.training.planning.agent import GoalPlanningAgent
from assignment.training.planning.evaluate import scene_goal_frames
from assignment.training.planning.motion_profile import features
from assignment.training.training.fit_box_choice import save
from assignment.training.training.mcts_option_roots import GOALS
from assignment.training.training.mcts_option_teacher import OUT, branch
from assignment.training.training.replay_fourth_placement import tile
from assignment.training.training.swarm_student import BASE, WORLD, fit
from assignment.training.data.task import StackTaskEnv, TaskConfig
from cube_pick.sharpa import SharpaCubeEnv


def read_rows(out, seeds):
    rows = []
    for seed in seeds:
        with (out / "roots" / f"{seed}.pkl").open("rb") as f:
            root_meta = pickle.load(f)
        for i in range(len(root_meta["roots"])):
            path = out / "teacher" / f"{seed}-{i:02d}.json"
            r = json.loads(path.read_text())
            if "skipped" not in r:
                r["features"] = features(root_meta["roots"][i]["guide"]).tolist()
                rows.append(r)
    return rows


def fit_prefix(out, rows, arm, folder):
    x, y = [], []
    for r in rows:
        best = r["winners"][arm]
        if not r["results"][best]["success"]:
            continue
        with np.load(out / "teacher" / f"{r['seed']}-{r['root']:02d}.npz") as f:
            y.append(f["points"][best])
        x.append(r["features"])
    x, y = np.array(x), np.array(y)
    if len(x) < 5:
        raise RuntimeError(f"Only {len(x)} successful option labels for {arm}")
    mean = x.mean(0)
    scale = x.std(0).clip(0.30)
    x = (x - mean) / scale
    center = y.mean(0)
    weights = np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * len(x) * 0.75, x.T @ (y - center))
    np.savez(folder / f"{arm}-profile.npz", center=center, mean=mean, scale=scale, weights=weights)
    return dict(labels=len(y), mean_profile=center.tolist())


def trajectory_examples(agent, sim, tape, original_goal, poses=None):
    last_start = (len(tape) - 80) // 25 * 25
    if last_start < 0:
        return []
    frames = []
    if poses is None:
        for t in range(last_start + 1):
            if t % 5 == 0:
                frames.append(np.concatenate(list(sim.render()), axis=1))
            if t != last_start:
                SharpaCubeEnv.step(sim, tape[t])
    else:
        if len(poses) != last_start // 5 + 1:
            raise ValueError("Cached render states do not match the trajectory length")
        np.testing.assert_array_equal(sim.data.qpos, poses[0])
        check = branch(sim)
        for action in tape[:5]:
            SharpaCubeEnv.step(check, action)
        expected = np.concatenate(list(check.render()), axis=1)
        for j, pose in enumerate(poses):
            sim.data.qpos[:] = pose
            mujoco.mj_forward(sim.model, sim.data)
            frames.append(np.concatenate(list(sim.render()), axis=1))
            if j == 1:
                np.testing.assert_array_equal(pose, check.data.qpos)
                np.testing.assert_array_equal(frames[-1], expected)
    z = torch.cat([agent._encode(np.stack(frames[i : i + 32])) for i in range(0, len(frames), 32)])
    goal = torch.tensor(original_goal, device=agent.device)
    agent.index = int((agent.goals - goal).square().sum(1).argmin())
    examples = []
    for j, latent in enumerate(z):
        g = agent.goals[agent.goal_index(latent)]
        t = 5 * j
        if t % 25 == 0:
            target = (tape[t : t + 80].reshape(1, 16, 125) - agent.a_mean) / agent.a_std
            examples.append(
                (
                    ((latent - agent.z_mean) / agent.z_std).cpu(),
                    ((g - agent.z_mean) / agent.z_std).cpu(),
                    torch.from_numpy(target),
                )
            )
    return examples


def make_examples(agent, out, rows, arm, diverse=False):
    examples, seeds, count = [], sorted({r["seed"] for r in rows}), 0
    for seed in seeds:
        with (out / "roots" / f"{seed}.pkl").open("rb") as f:
            episode = pickle.load(f)
        goal_frames, init = scene_goal_frames(str(GOALS), seed)
        agent.reset(goal_frames, init, seed)
        env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
        env.reset(("init", seed))
        env.env.resolution = 128
        cursor = 0
        try:
            for r in (row for row in rows if row["seed"] == seed):
                best = r["winners"][arm]
                if not r["results"][best]["success"]:
                    continue
                root = episode["roots"][r["root"]]
                for action in episode["actions"][cursor : r["step"]]:
                    SharpaCubeEnv.step(env.env, action)
                cursor = r["step"]
                np.testing.assert_array_equal(tile(env), root["frame"])
                source = "diverse" if diverse else "teacher"
                with np.load(out / source / f"{seed}-{r['root']:02d}.npz") as bundle:
                    for idx in bundle[arm] if diverse else [best]:
                        tape = bundle[f"tape{idx}"]
                        poses = None
                        state_path = out / "render-states" / f"{seed}-{r['root']:02d}.npz"
                        if diverse and state_path.exists():
                            with np.load(state_path) as states:
                                poses = states[f"pose{idx}"]
                        examples.extend(
                            trajectory_examples(agent, branch(env.env), tape, root["goal"], poses)
                        )
                        count += 1
        finally:
            env.close()
    return examples, count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--train-layouts", type=int, default=16)
    p.add_argument("--seed", type=int, default=63245)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--updates", type=int, default=200)
    p.add_argument("--arms", nargs="+", default=["empso", "random"])
    p.add_argument("--prefix-only", action="store_true")
    p.add_argument("--diverse", action="store_true")
    args = p.parse_args()
    with np.load(GOALS) as f:
        seeds = f["seeds"][: args.train_layouts].tolist()
    suffix = "-diverse" if args.diverse else ""
    folder = args.out / f"fit-{len(seeds)}{suffix}"
    folder.mkdir(exist_ok=True)
    rows = read_rows(args.out, seeds)
    agent = None if args.prefix_only else GoalPlanningAgent(BASE, world_model=WORLD, tau=0.75)
    for arm in args.arms:
        record = folder / f"{arm}-{'prefix' if args.prefix_only else 'training'}.json"
        settings = dict(fitting_layouts=seeds, seed=args.seed, batch=args.batch, updates=args.updates)
        if record.exists():
            previous = json.loads(record.read_text())
            if any(previous.get(k) != v for k, v in settings.items()):
                raise ValueError(f"Existing fit uses different settings at {record}")
            if (folder / f"{arm}-profile.npz").exists() and (
                args.prefix_only or (folder / f"{arm}.pt").exists()
            ):
                continue
        stats = fit_prefix(args.out, rows, arm, folder)
        if agent is not None:
            examples, branches = make_examples(agent, args.out, rows, arm, args.diverse)
            stats.update(branches=branches, diffusion=fit(agent, examples, arm, folder, args))
        save(record, dict(**settings, **stats))
        print(arm, stats, flush=True)


if __name__ == "__main__":
    main()
