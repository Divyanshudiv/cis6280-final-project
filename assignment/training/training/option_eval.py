"""Resumable matched full-episode evaluations of trained option and diffusion policies."""

import argparse
import hashlib
from functools import partial
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from assignment.training.planning.evaluate import make_agent
from assignment.training.training.diagnostic_episode import run_episode
from assignment.training.planning.graph_inference import accelerate
from assignment.training.training.fit_box_choice import save
from assignment.training.training.swarm_student import BASE, WORLD

OUT = Path("outputs/mcts-option-swarm-v1")
DEV = Path("outputs/swarm-planner-v1/swarm-broad-v1/contact-mcts/sampler0")
PUBLIC = Path("dataset/goals/scripted-val300-every80/goals.npz")


def episode(job, world_model=WORLD):
    seed, sampler, goals, checkpoint, profile, path, graphs = job
    torch.set_num_threads(1)
    config = {"motion_profile": profile} if profile else {}
    agent = make_agent("contact-mcts", checkpoint, world_model, config)
    if graphs:
        accelerate(agent)
    result = run_episode(
        (
            "contact-mcts",
            checkpoint,
            world_model,
            config,
            seed,
            dict(target_count=4, horizon=1795, terminate_on_ground=False),
            128,
            None,
            goals,
            sampler,
        ),
        agent=agent,
    )
    result.update(
        sample_seed=sampler,
        profile_uses=agent.profile_uses,
        device_peak_mib=round(torch.cuda.max_memory_allocated() / 2**20),
    )
    save(path, result)
    print(
        seed,
        sampler,
        result["max_placed"],
        result["final_count"],
        result["success"],
        result["seconds"],
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--label", required=True)
    p.add_argument("--checkpoint", default=BASE)
    p.add_argument("--world-model", default=WORLD)
    p.add_argument("--profile")
    p.add_argument("--split", choices=["dev", "public"], default="dev")
    p.add_argument("--layouts", type=int, default=12)
    p.add_argument("--samplers", type=int, nargs="+", default=[0])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--graphs", action="store_true")
    args = p.parse_args()
    dest = args.out / args.split / args.label
    dest.mkdir(exist_ok=True, parents=True)

    def digest(path):
        hash_value = hashlib.sha256()
        with Path(path).open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                hash_value.update(block)
        return hash_value.hexdigest()

    config = dict(
        checkpoint=digest(args.checkpoint),
        world=digest(args.world_model),
        motion=digest(args.profile) if args.profile else None,
        graphs=args.graphs,
        split=args.split,
    )
    manifest = dest / "settings.manifest"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError(f"Output directory contains a different experiment: {dest}")
    save(manifest, config)
    if args.split == "dev":
        seeds = json.loads((DEV / "summary.json").read_text())["layouts"]
    else:
        with np.load(PUBLIC) as f:
            seeds = f["seeds"].tolist()
        seeds = np.random.default_rng(9062).permutation(seeds).tolist()
    jobs = []
    for seed in seeds[: args.layouts]:
        goals = str(DEV / f"goal-{seed}.npz" if args.split == "dev" else PUBLIC)
        for sampler in args.samplers:
            path = dest / f"{seed}-s{sampler}.json"
            if not path.exists():
                jobs.append((seed, sampler, goals, args.checkpoint, args.profile, path, args.graphs))
    if not jobs:
        return
    run = partial(episode, world_model=args.world_model)
    if args.workers == 1:
        for job in jobs:
            run(job)
    else:
        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
            for _ in pool.map(run, jobs):
                pass


if __name__ == "__main__":
    main()
