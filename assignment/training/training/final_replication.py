"""A fixed four-controller comparison on fresh training layouts, outside Stage 5."""

import argparse
import hashlib
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path

import numpy as np

from assignment.training.data.signals import scene_split
from scripts.benchmark_training import CENTER_CHECKS, OUT, WORLD, configuration

ROOT = Path("outputs/final-replication-v1")
SEEDS = [s for s in range(7834000, 7835000) if scene_split(s) == "train"][:300]
SAMPLER = 2
TASK = {"target_count": 4, "horizon": 1795, "terminate_on_ground": False}
METHODS = {
    "full": "opening_options_anchor",
    "uniform": "uniform_opening_options_anchor",
    "guide": "anchor_unranked",
    "released": "released_opening_options_anchor",
}
CACHE = {}


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False) + "\n")
    tmp.replace(path)


def split_goals(goals, parts, seeds):
    """Store dense subgoals in small read-only inputs for the individual CPU tasks."""
    parts.mkdir(exist_ok=True, parents=True)
    with np.load(goals, allow_pickle=False) as f:
        if f["seeds"].tolist() != seeds or np.any(f["sub_count"] < 1):
            raise ValueError("Invalid training goals")
        arrays = {k: f[k] for k in ("seeds", "sub_count", "sub_frames", "init_frames")}
    for i, seed in enumerate(seeds):
        part = parts / f"{seed}.npz"
        tmp = part.with_suffix(".tmp.npz")
        np.savez(tmp, **{k: a[i : i + 1] for k, a in arrays.items()})
        tmp.replace(part)


class InspectionTrace:
    """Record the information available at the placement check, without changing decisions."""

    def __init__(self, agent):
        self.agent = agent

    def reset(self, *args):
        self.agent.reset(*args)
        self.digest = sha256()
        self.events = []
        self.first_frame = None

    @property
    def index(self):
        return self.agent.index

    def step(self, frame):
        guide = self.agent.guide
        step, cursor = guide.step_count, len(guide.events)
        inspection = guide.phase == "settle" and guide.age >= 15
        if inspection:
            box = guide.boxes[guide.index]
            predicted = np.r_[guide.goal, guide.stack_height + box.size[2] / 2]
            fit = guide.perception.at_height(frame, box, predicted)
            votes = guide.top_face_votes(frame, box)
        commands = self.agent.step(frame)
        placed = [e for e in guide.events[cursor:] if e.get("visual_placed") and not e.get("recovered")]
        if placed:
            if not inspection or len(placed) != 1 or placed[0]["step"] != step:
                raise ValueError("Unexpected placement outside inspection")
            aligned = (
                fit.observed
                and np.linalg.norm(fit.position[:2] - predicted[:2]) < 0.045
                and abs(fit.position[2] - predicted[2]) < 0.035
            )
            rejected = bool(fit.observed and not aligned)
            if not aligned and max(votes) < 5:
                raise ValueError("Unconfirmed placement")
            bound = guide.bounded_center is True or (
                guide.bounded_center == "upper" and predicted[2] > box.size[2] / 2
            )
            update = fit.observed and (aligned or not bound)
            np.testing.assert_array_equal(guide.goal, fit.position[:2] if update else predicted[:2])
            self.events.append(
                {
                    "step": step,
                    "box": int(guide.index),
                    "color": box.color,
                    "size": box.size.tolist(),
                    "predicted": predicted.tolist(),
                    "center": fit.position.tolist(),
                    "observed": bool(fit.observed),
                    "error": fit.fit_error,
                    "votes": votes,
                    "outside": rejected,
                    "target": guide.goal.tolist(),
                    "prefix": self.digest.hexdigest(),
                    "rgb": sha256(frame.tobytes()).hexdigest(),
                }
            )
            if rejected and self.first_frame is None:
                self.first_frame = frame.copy()
        self.digest.update(commands.tobytes())
        return commands


def read(path):
    return json.loads(path.read_text())


def settings(name, choice):
    """Match the three public ablations, applying the same support rule in each."""
    if choice is not None and choice not in CENTER_CHECKS:
        raise ValueError("Unknown training choice")
    base = METHODS["full"] if name == "original" else METHODS[name]
    p, kind, cfg = configuration(OUT / "m", base)
    if kind != "contact-mcts" or not cfg.pop("graphs"):
        raise ValueError("Expected a deployed controller")
    if choice is not None and name != "original":
        cfg["bounded_center"] = CENTER_CHECKS[choice]
    return {"policy": str(p), "kind": kind, "world": str(WORLD), "config": cfg}


def inputs(choice, digest):
    names = [*METHODS] + (["original"] if choice else [])
    return {
        "seeds": SEEDS,
        "sampler": SAMPLER,
        "choice": choice,
        "task": TASK,
        "goals_sha256": digest,
        "settings": {name: settings(name, choice) for name in names},
    }


def changed(row, choice):
    return any(
        e["outside"]
        and (choice == "bounded" or (choice == "upper" and e["predicted"][2] > e["size"][2] / 2))
        for e in row["inspections"]
    )


def prepare():
    # The prior training studies selected this rule before these scenes were created.
    choice = "upper"
    source = ROOT / "goals/goals.npz"
    with source.open("rb") as stream:
        manifest = inputs(choice, hashlib.file_digest(stream, "sha256").hexdigest())
    path = ROOT / "layouts.json"
    if path.exists() and read(path) != manifest:
        raise ValueError("The replication was locked with different inputs")
    for name in manifest["settings"]:
        (ROOT / name).mkdir(exist_ok=True)
    split_goals(source, ROOT / "parts", SEEDS)
    save(path, manifest)
    return choice


def initialize():
    import torch

    from assignment.training.planning.software_rendering import select_software_renderer

    torch.set_num_threads(1)
    select_software_renderer()


def controller(name, cfg):
    from assignment.training.planning.geometry_order import make_contact_mcts

    class OpeningTrace(InspectionTrace):
        def reset(self, *args):
            self.first_box = None
            super().reset(*args)

        def step(self, frame):
            block = super().step(frame)
            if self.first_box is None and self.agent.guide.index is not None:
                self.first_box = int(self.agent.guide.index)
            return block

    if name not in CACHE:
        # Jobs are ordered in contiguous groups. Allow the extra original
        # controller on changed episodes without retaining every checkpoint.
        if name not in ("full", "original"):
            CACHE.clear()
        CACHE[name] = OpeningTrace(
            make_contact_mcts(cfg["policy"], "cpu", world_model=cfg["world"], **cfg["config"])
        )
    return CACHE[name]


def run(job):
    from assignment.training.training.diagnostic_episode import run_episode

    name, seed, choice = job
    if seed not in SEEDS or scene_split(seed) != "train":
        raise ValueError("Unexpected scene for training replication")
    path = ROOT / name / f"{seed}.json"
    cfg = settings(name, choice)
    if path.exists():
        row = read(path)
        if row["scene_seed"] != seed or row["sample_seed"] != SAMPLER or row["config"] != cfg["config"]:
            raise ValueError("Stale episode in replication")
        return name, seed
    trace = controller(name, cfg)
    row = run_episode(
        (
            cfg["kind"],
            cfg["policy"],
            cfg["world"],
            cfg["config"],
            seed,
            TASK,
            128,
            None,
            str(ROOT / "parts" / f"{seed}.npz"),
            SAMPLER,
        ),
        agent=trace,
    )
    row.update(
        device="cpu",
        sample_seed=SAMPLER,
        config=cfg["config"],
        first_box=trace.first_box,
        inspections=trace.events,
        blocks_sha256=trace.digest.hexdigest(),
    )
    save(path, row)
    return name, seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    choice = prepare()
    totals = {}
    with ProcessPoolExecutor(
        args.workers, mp_context=mp.get_context("spawn"), initializer=initialize
    ) as pool:

        def group(jobs):
            results = [pool.submit(run, job) for job in jobs]
            for future in as_completed(results):
                name, _ = future.result()
                totals[name] = totals.get(name, 0) + 1
                if totals[name] % 25 == 0:
                    print("Completed", name, totals[name], flush=True)

        # Identify every eligible intervention before scheduling the original
        # controls. This avoids a long tail at the end of the study.
        group([("full", seed, choice) for seed in SEEDS])
        checks, bypass = [], []
        if choice:
            checks = [s for s in SEEDS if changed(read(ROOT / "full" / f"{s}.json"), choice)]
            bypass = [s for s in SEEDS if s not in checks][:12]
        jobs = [("original", seed, choice) for seed in checks + bypass]
        jobs += [(name, seed, choice) for name in METHODS if name != "full" for seed in SEEDS]
        group(jobs)
    save(ROOT / "complete.json", {"totals": totals, "interventions": len(checks), "audits": len(bypass)})
    print("Completed the four comparisons", totals, flush=True)


if __name__ == "__main__":
    main()
