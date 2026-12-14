"""Collect paired RGB reset images and training-only labels for stereo calibration."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import count, islice
import multiprocessing as mp
from pathlib import Path

import numpy as np

from assignment.training.data.signals import scene_split
from assignment.training.data.task import StackTaskEnv, TaskConfig
from assignment.training.planning.software_rendering import select_software_renderer
from assignment.training.planning.visual_geometry import COLORS, INITIAL_SLOTS

OUT = Path("outputs/stereo-training-v1")
SPLITS = {"fit": (2136000, 4096), "develop": (2156000, 512), "check": (2176000, 512)}
SHARD = 64


def layouts(label):
    first, n = SPLITS[label]
    return list(islice((s for s in count(first) if scene_split(s) == "train"), n))


def render(seed):
    if scene_split(seed) != "train":
        raise ValueError("Only train scenes are permitted for stereo calibration")
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
    try:
        env.reset(("init", seed))
        env.env.resolution = 128
        frame = np.concatenate(list(env.env.render()), axis=1)
        specs = env.env.config.objects
        xy = np.array([o.xy for o in specs])
        if np.max(np.abs(xy - INITIAL_SLOTS)) > 0.00601:
            raise ValueError("Check camera calibration and reset slots")
        widths = np.array([round(o.size[0] * 1000) for o in specs], dtype=np.int16)
        heights = np.array([round(o.size[2] * 1000) for o in specs], dtype=np.int16)
        colors = np.array([COLORS.index(o.material) for o in specs], dtype=np.int16)
        return frame, xy, widths, heights, colors
    finally:
        env.close()


def collect(job):
    path, seeds = job
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            if data["seeds"].tolist() != seeds:
                raise ValueError(f"Different layouts in {path}")
        return len(seeds)
    rows = [render(s) for s in seeds]
    fields = {k: np.stack(x) for k, x in zip(("frames", "xy", "width", "height", "color"), zip(*rows))}
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, seeds=seeds, **fields)
    tmp.replace(path)
    return len(seeds)


def read(label):
    paths = sorted((OUT / label).glob("shard-*.npz"))
    rows = []
    for p in paths:
        with np.load(p, allow_pickle=False) as f:
            rows.append(dict(f))
    if not rows:
        raise ValueError(f"No images for {label}. Run calibration_data first.")
    result = {key: np.concatenate([r[key] for r in rows]) for key in rows[0]}
    if result["seeds"].tolist() != layouts(label):
        raise ValueError(f"Incomplete or unexpected set of layouts for {label}")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--splits", choices=list(SPLITS), nargs="+", default=["develop", "fit", "check"])
    args = p.parse_args()
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"),
                             initializer=select_software_renderer) as pool:
        for label in args.splits:
            directory = OUT / label
            directory.mkdir(exist_ok=True, parents=True)
            seeds = layouts(label)
            jobs = [(directory / f"shard-{i:05d}.npz", seeds[i:i+SHARD])
                    for i in range(0, len(seeds), SHARD)]
            total = 0
            for n in pool.map(collect, jobs):
                total += n
                print(label, total, "/", len(seeds), flush=True)


if __name__ == "__main__":
    main()
