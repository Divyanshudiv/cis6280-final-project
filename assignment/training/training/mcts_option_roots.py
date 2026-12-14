"""Record visually observed option starts reached by the unmodified contact MCTS."""

import argparse
import copy
import pickle
from pathlib import Path

import numpy as np

from assignment.training.data.task import StackTaskEnv, TaskConfig
from assignment.training.planning.evaluate import scene_goal_frames
from assignment.training.planning.option_mcts import OptionMCTSAgent
from assignment.training.training.fit_box_choice import save
from assignment.training.training.replay_fourth_placement import tile
from assignment.training.training.swarm_student import BASE, WORLD


OUT = Path("outputs/mcts-option-swarm-v1")
GOALS = Path("outputs/box-choice-pilot/goals/goals.npz")


class RecordingAgent(OptionMCTSAgent):
    def _prefix(self, speed):
        guide = self.guide
        if self.snapshot is None and guide.phase == "clear" and guide.age == 0:
            self.snapshot = copy.deepcopy(guide)
        return super()._prefix(speed)


def collect(out, count, rank=0, shards=1, graphs=False):
    folder = out / "roots"
    folder.mkdir(parents=True, exist_ok=True)
    with np.load(GOALS) as data:
        seeds = data["seeds"][:count].tolist()[rank::shards]
    agent = RecordingAgent(BASE, world_model=WORLD)
    if graphs:
        from assignment.training.training.option_eval import accelerate

        accelerate(agent)
    for seed in seeds:
        report = folder / f"{seed}.json"
        if report.exists():
            continue
        frames, initial = scene_goal_frames(str(GOALS), seed)
        agent.reset(frames, initial, seed)
        env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
        env.reset(("init", seed))
        env.env.resolution = 128
        tape, roots = [], []
        peak = 0
        try:
            done = False
            while not done:
                frame = tile(env)
                agent.snapshot = None
                block = agent.step(frame)
                if agent.snapshot is not None:
                    guide = agent.snapshot
                    roots.append(
                        dict(
                            step=len(tape),
                            guide=guide,
                            frame=frame,
                            current=agent.frames[-1].cpu().numpy(),
                            goal=agent.goals[agent.index].cpu().numpy(),
                            box=guide.index,
                            level=len(guide.placed),
                        )
                    )
                for action in block:
                    tape.append(action.copy())
                    _, _, term, trunc, info = env.step(action)
                    peak = max(peak, int(info["placed"]))
                    if term or trunc:
                        done = True
                        break
        finally:
            env.close()
        tmp = folder / f"{seed}.tmp.pkl"
        with tmp.open("wb") as f:
            pickle.dump(dict(seed=seed, actions=np.stack(tape), roots=roots), f, protocol=5)
        tmp.replace(folder / f"{seed}.pkl")
        save(
            report,
            dict(
                seed=seed,
                peak=peak,
                final=int(info["count"]),
                strict=bool(info["success"]),
                steps=len(tape),
                roots=[[r["step"], r["box"], r["level"]] for r in roots],
            ),
        )
        print(seed, peak, len(roots), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--graphs", action="store_true")
    args = parser.parse_args()
    collect(args.out, args.count, args.rank, args.shards, args.graphs)
