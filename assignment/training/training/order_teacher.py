"""Offline physical comparisons of complete four-box orders on training layouts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
import multiprocessing as mp
from pathlib import Path
import pickle
import time
from types import SimpleNamespace

import numpy as np

from assignment.training.data.signals import scene_split, tower
from assignment.training.data.task import StackTaskEnv, TaskConfig
from assignment.training.planning.fourth_profile import FourthProfile
from assignment.training.planning.motion_profile import OptionOutcomeModel, ProfileStudent
from assignment.training.training.choice_attribution import OUT as ONE_MOVE, motion
from assignment.training.training.fit_box_choice import save
from assignment.training.training.mcts_option_teacher import simulate
from assignment.training.training.pickup_study import OUT as STUDY, TASK, trained_agent_files

OUT = Path("outputs/order-teacher-v1/physical")
SENSOR = "unranked_anchor"
STRESS = {"right": (3, 0), "left": (-3, 0), "up": (0, 6), "down": (0, -6)}


def read(path):
    return json.loads(path.read_text())


def after_placement(guide, sim):
    """Give the training teacher the measured center of the support it just placed."""
    index = guide.index
    q = sim.object_qids[index]
    position = sim.data.qpos[q:q+3].copy()
    box = guide.boxes[index]
    box.position = position.copy()
    guide.goal = position[:2].copy()
    guide.stack_height += box.size[2]
    guide.placed.append(index)
    guide.transition("select", visual_placed=True)


def visit(sim, guide, models, goal, half, moves, first_reference, bias=None):
    protected = tower(sim.privileged(), goal, half)[0]
    prefix = list(guide.placed)
    if not all(protected[i] for i in prefix):
        raise ValueError("An accepted prefix lost a support")
    remaining = guide.available_boxes()
    for box in remaining:
        start = guide
        if prefix:
            start = copy.deepcopy(guide)
            start.failed = [i for i in remaining if i != box]
            start.select()
            start.failed = []
        g, profile = motion(start, box, models)
        if len(prefix) == 3:
            profile = models.fourth(g, profile)
        root = dict(guide=g, step=g.step_count, box=box, level=len(prefix))
        next_state = {}
        result, _, _ = simulate(sim, root, profile, protected, goal, half, continuation=next_state)
        trial = dict(stable=bool(result["success"] and not protected[box]), already=bool(protected[box]),
                     retained=result["retained"], steps=result["steps"], final=result["final"])
        if not prefix and trial != first_reference[str(box)]:
            raise ValueError("First motion failed to reproduce the independent one-step branch")
        end = g.step_count + trial["steps"]
        moves.append(dict(order=prefix + [box], start=g.step_count, end=end,
                          phase=result["last_phase"], **trial))
        if trial["stable"] and len(remaining) > 1 and end < TASK["horizon"]:
            child, advanced = next_state["sim"], next_state["guide"]
            if advanced.step_count != end or advanced.index != box:
                raise ValueError("Incorrect branch continuation")
            after_placement(advanced, child)
            if bias is not None:
                # The same error affects each new estimate. Errors do not accumulate in the estimate itself.
                advanced.goal += bias
            visit(child, advanced, models, goal, half, moves, first_reference, bias)


def layout(seed, scenario="physical"):
    started = time.monotonic()
    if scene_split(seed) != "train":
        raise ValueError("Only training layouts may supply physical labels")
    output = OUT.parent / scenario / f"{seed}.json"
    if output.exists():
        return seed, "cached"
    # Use a recorded training guide before issuing the first command.
    with (STUDY / "decisions/transfer" / SENSOR / f"{seed}.pkl").open("rb") as stream:
        tape = pickle.load(stream)
    reference = read(ONE_MOVE / SENSOR / output.name)
    guide = tape["decisions"][0]["guide"]
    first = reference["decisions"][0]
    if (tape["seed"] != seed or reference["seed"] != seed or guide.placed or guide.step_count
            or guide.phase != "clear" or first["step"] or guide.index != first["choices"]["guide"]
            or guide.available_boxes() != list(range(4))):
        raise ValueError("Wrong initial observation")
    _, cfg = trained_agent_files()
    models = SimpleNamespace(motion_profile=ProfileStudent(cfg["motion_profile"]),
                             option_outcome_model=OptionOutcomeModel(cfg["option_outcome_model"]),
                             fourth=FourthProfile(cfg["fourth_placement_model"]))
    visual = [[round(1000 * b.size[0]), round(1000 * b.size[2]), b.color] for b in guide.boxes]
    moves = []
    bias = None if scenario == "physical" else np.asarray(STRESS[scenario]) / 1000.
    env = StackTaskEnv(TaskConfig(**TASK), seed)
    try:
        env.reset(("init", seed))
        visit(env.env, guide, models, env.goal, env.half, moves, first["outcomes"], bias)
    finally:
        env.close()
    info = {} if bias is None else dict(bias_mm=STRESS[scenario])
    save(output, dict(seed=seed, visual=visual, moves=moves, **info))
    return seed, len(moves), sum(int(m["steps"]) for m in moves), round(time.monotonic() - started, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--stress", action="store_true", help="Apply the four training-only support biases")
    args = parser.parse_args()
    seeds = read(STUDY / "cpu/transfer/layouts.json")["seeds"]
    if seeds != [s for s in range(2246000, 2247000) if scene_split(s) == "train"][:96]:
        raise ValueError("Incorrect transfer cohort")
    scenarios = tuple(STRESS) if args.stress else ("physical",)
    for name in scenarios:
        (OUT.parent / name).mkdir(exist_ok=True, parents=True)
    jobs = [(s, k) for s in seeds for k in scenarios]
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        results = pool.map(layout, (s for s, _ in jobs), (k for _, k in jobs))
        for (_, scenario), summary in zip(jobs, results, strict=True):
            print(scenario, *summary, flush=True)


if __name__ == "__main__":
    main()
