"""Replay three MCTS variants with identical visual inputs at unranked training decisions."""

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import pickle

import numpy as np
import torch

from assignment.training.data.signals import scene_split, tower
from assignment.training.data.task import StackTaskEnv, TaskConfig
from assignment.training.planning.motion_profile import features
from assignment.training.planning.option_mcts import ApproachGuide, OptionMCTSAgent
from assignment.training.training.fit_box_choice import save
from assignment.training.training.mcts_option_teacher import simulate
from assignment.training.training.pickup_study import OUT as STUDY, SETTINGS, TASK, trained_agent_files
from assignment.training.training.policy import load_policy
from cube_pick.sharpa import SharpaCubeEnv

OUT = Path("outputs/choice-attribution-v1")
RELEASED = Path("checkpoints/policy/df-smwm-c1-sigma04/policy.pt")
REGISTRY = {}


class RecordedTree(OptionMCTSAgent):
    def first_box(self, boxes, means, incumbent):
        # There is no first-choice override in this controller. The hook only
        # records the actual root values at the end of the regular search.
        if self.first_box_model is not None:
            raise RuntimeError("This diagnostic assumes unmodified MCTS choice")
        self.root_means = means.tolist()
        return incumbent


def build():
    if not REGISTRY:
        torch.set_num_threads(1)
        path, config = trained_agent_files()
        agent = RecordedTree(path, device="cpu", world_model=SETTINGS["world"],
                             rank_with_world="options", **config)
        policy, info = load_policy(RELEASED, device="cpu")
        for key in ("z_mean", "z_std", "action_mean", "action_std"):
            np.testing.assert_array_equal(info[key], agent.info[key])
        REGISTRY.update(agent=agent, tuned=agent.policy, released=policy)
    return REGISTRY


@torch.no_grad()
def alternatives(snapshot, noise):
    models = build()
    agent = models["agent"]
    original = snapshot["guide"]
    boxes = original.available_boxes()
    if len(boxes) < 2 or original.phase != "clear" or len(original.placed) >= 3:
        raise ValueError("Invalid visible alternatives")
    result = dict(guide=int(original.index))
    scores = {}
    end_state = None
    for name in ("released", "tuned", "profiled"):
        agent.policy = models["released" if name == "released" else "tuned"]
        agent.profile_tree = name == "profiled"
        agent.guide = copy.deepcopy(original)
        agent.option_tracker = ApproachGuide(agent.guide)
        for attr in ("frames", "executed", "initial", "goals", "gap", "index"):
            setattr(agent, attr, snapshot[attr])
        agent.option_generator = torch.Generator(device="cpu").set_state(noise)
        agent.first_box_decided = False
        agent.choose_option(agent.frames[-1])
        state = agent.option_generator.get_state()
        if end_state is not None and not torch.equal(end_state, state):
            raise ValueError("Different MCTS random-stream budgets")
        end_state = state
        result[name] = int(agent.guide.index)
        scores[name] = agent.root_means
    if not all(x in boxes for x in result.values()):
        raise ValueError("Unavailable box selected")
    return result, scores, end_state


def motion(guide, box, agent):
    # Repeat the normal rule for replacing the default box, then apply the
    # common motion profile in simulate() exactly once.
    g = copy.deepcopy(guide)
    if g.index != box:
        g.tries[g.index] -= 1
        failures = g.failed
        g.failed = failures + [i for i in g.available_boxes() if i != box]
        g.phase = "select"
        g.select()
        g.failed = failures
    if g.index != box or g.phase != "clear":
        raise ValueError("Could not select the candidate")
    profile = agent.motion_profile(g)
    profile, _ = agent.option_outcome_model.refine(features(g), profile)
    return g, profile


def physical(env, guide):
    protected = tower(env.env.privileged(), env.goal, env.half)[0]
    outcomes = {}
    for box in guide.available_boxes():
        g, profile = motion(guide, box, build()["agent"])
        root = dict(guide=g, step=guide.step_count, box=box, level=len(guide.placed))
        r, _, _ = simulate(env.env, root, profile, protected, env.goal, env.half)
        outcomes[str(box)] = dict(stable=bool(r["success"] and not protected[box]),
                                  already=bool(protected[box]), retained=bool(r["retained"]),
                                  steps=r["steps"], final=r["final"])
    return int(protected.sum()), outcomes


def replay(job):
    label, seed = job
    path = OUT / label / f"{seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    if scene_split(seed) != "train":
        raise ValueError("Only training trajectories are eligible")
    tape_path = STUDY / "decisions/transfer" / label / f"{seed}.pkl"
    with tape_path.open("rb") as stream:
        tape = pickle.load(stream)
    row = json.loads((STUDY / "cpu/transfer" / label / f"{seed}.json").read_text())
    if tape["seed"] != seed or row["config"]["rank_with_world"] or len(tape["actions"]) != row["steps"]:
        raise ValueError("Expected the complete unranked trajectory")
    noise = tape["noise"]
    decisions = []
    for snap in tape["decisions"]:
        guide = snap["guide"]
        if guide.step_count > 1575:
            raise ValueError("Decision outside the preregistered budget")
        choices, scores, noise = alternatives(snap, noise)
        decisions.append(dict(step=guide.step_count, level=len(guide.placed),
                              boxes=guide.available_boxes(), choices=choices, scores=scores))
    # All three rankings are complete before creating the replay environment.
    env = StackTaskEnv(TaskConfig(**TASK), seed)
    try:
        env.reset(("init", seed))
        cursor = 0
        for snap, decision in zip(tape["decisions"], decisions):
            stop = decision["step"]
            for action in tape["actions"][cursor:stop]:
                SharpaCubeEnv.step(env.env, action)
            cursor = stop
            count, outcomes = physical(env, snap["guide"])
            decision.update(protected=count, outcomes=outcomes)
    finally:
        env.close()
    output = dict(seed=seed, controller=label, decisions=decisions)
    save(path, output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=["unranked_color", "unranked_anchor"], required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=96)
    args = parser.parse_args()
    seeds = json.loads((STUDY / "cpu/transfer/layouts.json").read_text())["seeds"]
    if len(set(seeds)) != len(seeds) or len(seeds) != 96 or not 1 <= args.limit <= len(seeds):
        raise ValueError("Expected 96 training layouts")
    (OUT / args.arm).mkdir(exist_ok=True, parents=True)
    jobs = [(args.arm, s) for s in seeds[:args.limit]]
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        for item in pool.map(replay, jobs):
            print(item["seed"], len(item["decisions"]), [d["choices"] for d in item["decisions"]], flush=True)


if __name__ == "__main__":
    main()
