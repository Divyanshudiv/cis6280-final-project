"""Compare late pickup recovery on training layouts with the locked trained MCTS agent."""

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import pickle

import numpy as np
import torch

from assignment.training.data.signals import scene_split
from assignment.training.planning.constrained_contact_planning import ConstrainedContactAgent
from assignment.training.planning.option_mcts import OptionMCTSAgent
from assignment.training.planning.geometry_order import GeometryOrderAgent, ValueOrderAgent
from assignment.training.planning.paired_sampling import PairedBlocks
from assignment.training.planning.graph_inference import accelerate
from assignment.training.planning.software_rendering import select_software_renderer
from assignment.training.training.diagnostic_episode import run_episode
from assignment.training.training.fit_box_choice import save

EVIDENCE = Path("docs/contact_planner/evaluation")
LOCK = json.loads((EVIDENCE / "fourth-closeout-selection.json").read_text())
SETTINGS = json.loads((EVIDENCE / "fourth-feedback-protocol.json").read_text())["incumbent"]
TASK = dict(target_count=4, horizon=1795, terminate_on_ground=False)
OUT = Path("outputs/pickup-study-v1")
AGENTS = {}
ORDER_CONTROLS = ("tree_first", "fit_first", "fit_all")


def trained_agent_files():
    """Resolve the same learned artifacts for full rollouts and offline replays."""
    config = dict(LOCK["config"])
    policy = SETTINGS["policy"]
    original = (policy, config["motion_profile"], config["option_outcome_model"],
                config["fourth_placement_model"])
    if not all(Path(p).is_file() for p in original):
        # The frozen submission restores this set together with --restore-only.
        models = Path("outputs/submission-v1/m")
        policy = str(models / "p.pt")
        config.update(motion_profile=str(models / "motion-profile.npz"),
                      option_outcome_model=str(models / "empso-early.npz"),
                      fourth_placement_model=str(models / "empso-high.npz"))
        if not Path(policy).is_file():
            raise FileNotFoundError("Run python scripts/benchmark_training.py --restore-only first")
    return policy, config


class AuditedAgent(OptionMCTSAgent):
    """Count decisions on the separate transfer study without changing their outputs."""

    record_starts = False
    record_decisions = False
    record_first_batch = False

    def reset(self, *args, **kwargs):
        super().reset(*args, **kwargs)
        self.starts, self.commands = [], []
        self.decisions = []
        self.box_choices = []
        self.first_batch = None
        self.chunk_stats = dict(total=0, free=0, guided=0, no_reference=0,
                                differs_from_closest=0, weighted_error_sum=0.0)

    def choose_option(self, current):
        before = self.guide.index
        size = len(self.guide.available_boxes())
        result = super().choose_option(current)
        if self.record_starts and len(self.guide.placed) >= 2 and self.guide.step_count <= 1575:
            # Capture the visual estimate before the profile is applied, without the simulator.
            guide = copy.deepcopy(self.guide)
            self.starts.append(dict(step=guide.step_count, guide=guide, box=guide.index,
                                    level=len(guide.placed)))
        if size >= 2:
            self.box_choices.append(dict(step=self.guide.step_count, placed=len(self.guide.placed),
                                         available=size, original=before, chosen=self.guide.index))
        return result

    def _proposals(self, z):
        if self.record_decisions:
            guide = self.guide
            clear = any(e["to_phase"] == "clear" for e in guide.events[self.event_cursor:])
            if clear and len(guide.available_boxes()) >= 2 and guide.step_count <= 1575:
                # Preserve the exact input to box ranking. This controller never
                # runs the hypothetical tree or observes its choices at execution.
                if guide.step_count != 5 * len(self.commands) or guide.phase != "clear":
                    raise ValueError("Unexpected decision boundary")
                context = len(self.frames) - 1
                self.decisions.append(dict(
                    guide=copy.deepcopy(guide), frames=[x.detach().clone() for x in self.frames],
                    executed=[x.detach().clone() for x in self.executed[-context:]] if context else [],
                    initial=self.initial.detach().clone(), goals=self.goals.detach().clone(),
                    gap=self.gap.detach().clone(), index=self.index,
                ))
        return super()._proposals(z)

    def step(self, frame):
        before = len(self.starts)
        block = super().step(frame)
        if self.record_starts or self.record_decisions:
            if len(self.starts) > before:
                if self.starts[-1]["step"] != len(self.commands) * len(block):
                    raise RuntimeError("Motion and command prefix are misaligned")
                self.starts[-1]["profile"] = self.guide.motion.copy()
            self.commands.append(block.copy())
        return block

    def _select_candidate(self, z, blocks, distance):
        chosen = super()._select_candidate(z, blocks, distance)
        counts = self.chunk_stats
        if self.record_first_batch and not counts["total"]:
            if distance is None or self.guide.step_count:
                raise ValueError("Missing the calibrated first motion reference")
            digest = hashlib.sha256()
            for values in (blocks, distance):
                digest.update(values.detach().cpu().contiguous().numpy().tobytes())
            self.first_batch = dict(sha256=digest.hexdigest(), box=int(self.guide.index),
                                    shape=list(blocks.shape), chosen=int(chosen), nearest=int(distance.argmin()))
        counts["total"] += 1
        if distance is None:
            counts["no_reference"] += 1
        else:
            free = chosen < self.candidates and not isinstance(self, PairedBlocks)
            counts["free" if free else "guided"] += 1
            counts["differs_from_closest"] += int(chosen != int(distance.argmin()))
            counts["weighted_error_sum"] += float(distance[chosen])
        return chosen


class PairedAgent(AuditedAgent, PairedBlocks):
    """Keep the tree, model and motion correction fixed while replacing the execution sampler."""


class RankedBlocksOnly(AuditedAgent):
    """Use normal world-model motion ranking after a box is chosen by the guide."""

    def __init__(self, *args, rank_with_world, **kwargs):
        if rank_with_world != "chunks":
            raise ValueError("Expected the motion-only ranking control")
        super().__init__(*args, rank_with_world=True, **kwargs)
        self.rank_options = False


class SupportAgent(AuditedAgent):
    """Keep each first tree's original scores for an independent ranking check."""

    def reset(self, *args, **kwargs):
        super().reset(*args, **kwargs)
        self.opening = None

    def first_box(self, boxes, means, incumbent):
        from assignment.training.planning.base_support import supported_base
        widths = [float(self.guide.boxes[i].size[0]) for i in boxes]
        default = self.guide.index
        chosen = supported_base(boxes, widths, means, default)
        self.opening = dict(boxes=boxes, widths=widths, means=means.tolist(), default=default,
                            unconstrained=incumbent, chosen=chosen)
        return chosen


class GeometryStudy(AuditedAgent, GeometryOrderAgent):
    """Save every constrained choice for comparison with the unmodified rankings."""

    def reset(self, *args, **kwargs):
        super().reset(*args, **kwargs)
        self.rankings = []

    def first_box(self, boxes, means, incumbent):
        chosen = super().first_box(boxes, means, incumbent)
        dims = [[float(self.guide.boxes[i].size[axis]) for axis in (0, 2)] for i in boxes]
        self.rankings.append(dict(step=self.guide.step_count, level=len(self.guide.placed),
                                  boxes=boxes, dimensions=dims, means=means.tolist(),
                                  default=self.guide.index, unconstrained=incumbent, chosen=chosen))
        return chosen


class ValueOrderStudy(AuditedAgent, ValueOrderAgent):
    """Store RGB estimates and tree means to audit the learned eligibility rule."""

    def reset(self, *args, **kwargs):
        super().reset(*args, **kwargs)
        self.rankings = []

    def first_box(self, boxes, means, incumbent):
        chosen = super().first_box(boxes, means, incumbent)
        self.rankings.append(dict(step=self.guide.step_count, placed=list(self.guide.placed),
                                  visual=self.visual_inventory(), boxes=boxes, means=means.tolist(),
                                  advantages=self.order_advantages.tolist(), default=self.guide.index,
                                  unconstrained=incumbent, chosen=chosen))
        return chosen


class OrderControlStudy(ValueOrderStudy):
    """Compute the same forecasts on a common prefix, then use one score alone."""

    def __init__(self, *args, order_control, **kwargs):
        if order_control not in ORDER_CONTROLS:
            raise ValueError("Unknown ordering control")
        self.order_control = order_control
        super().__init__(*args, **kwargs)

    def first_box(self, boxes, means, incumbent):
        # The parent records the means, order scores and visual inventory. The
        # controlled decision replaces the parent's choice before any execution.
        super().first_box(boxes, means, incumbent)
        chosen = self.guide.index
        if self.order_control == "tree_first":
            if self.completed_trees == 1:
                chosen = incumbent
        elif self.order_control == "fit_all" or self.completed_trees == 1:
            best = int(np.argmax(self.order_advantages))
            if self.order_advantages[best] > 1e-9:
                chosen = boxes[best]
        self.rankings[-1]["chosen"] = chosen
        return chosen


class DirectBlocks(ConstrainedContactAgent):
    """Replace only the execution sampler in the training control.

    The cooperative super() call in OptionMCTSAgent._proposals reaches this
    method after the normal inspection, optional MCTS, and motion refinement.
    No production methods or candidate generators are patched at runtime.
    """

    def _proposals(self, z):
        if self.rank_chunks:
            raise ValueError("Direct execution has no chunk-ranking step")
        if self.guide.targets is None:
            self.stationary += 1
            action = torch.zeros_like(z.new_tensor(self.a_mean))
        else:
            action = z.new_tensor(self._prefix(1.0)[0])
        normalized = (action - z.new_tensor(self.a_mean)) / z.new_tensor(self.a_std)
        return normalized.reshape(1, 1, -1), None


class DirectAgent(AuditedAgent, DirectBlocks):
    def reset(self, *args, **kwargs):
        super().reset(*args, **kwargs)
        self.stationary = 0
        self.before = [g.get_state().clone() for g in (self.generator, self.extra_generator, self.option_generator)]

    def execution_audit(self):
        change = [not torch.equal(g.get_state(), s)
                  for g, s in zip((self.generator, self.extra_generator, self.option_generator), self.before)]
        if any(change[:2]) or change[2] != bool(self.box_choices):
            raise ValueError("Unexpected diffusion use by a direct-execution control")
        count = self.chunk_stats["total"]
        if count != self.chunk_stats["no_reference"]:
            raise ValueError("Unexpected proposal ranking")
        return dict(blocks=count, stationary=self.stationary, draws=change)


def episode(job, device, goals, root, record_starts=False, record_decisions=False):
    label, seed = job
    path = root / label / f"{seed}.json"
    snapshots = "decisions" if record_decisions else "starts"
    snapshot = OUT / snapshots / root.name / label / f"{seed}.pkl"
    if path.exists():
        if (record_starts or record_decisions) and not snapshot.is_file():
            raise ValueError("Cannot infer motion starts from a completed episode")
        return json.loads(path.read_text())
    torch.set_num_threads(1)
    policy, config = trained_agent_files()
    mode = label.removeprefix("frozen_").removeprefix("profiled_")
    support = label == "support_options_anchor"
    geometry = label == "geometry_options_anchor"
    control = label.removesuffix("_options_anchor") in ORDER_CONTROLS
    value_order = control or label in ("value_options_anchor", "robust_options_anchor",
                                      "opening_options_anchor", "later_options_anchor")
    if value_order:
        cohorts = ("order_controls",) if control else ("orders", "replication")
        if (device != "cpu" or root.name not in cohorts or scene_split(seed) != "train"
                or record_starts or record_decisions):
            raise ValueError("The fitted order model requires the fresh training group")
        prefix, mode = label.removesuffix("_options_anchor"), "options_anchor"
        if control:
            config["order_control"] = prefix
        filename = "weights.npy" if prefix == "value" else "robust.npy"
        weights = Path("evidence/order-teacher") / filename
        if not weights.is_file():
            weights = Path("outputs/order-teacher-v1") / filename
        config["order_model"] = str(weights)
        if prefix in ("opening", "later"):
            config["order_stage"] = prefix
    if support or geometry:
        if (device != "cpu" or root.name not in ("paired", "prospective") or scene_split(seed) != "train"
                or record_starts or record_decisions):
            raise ValueError("The base support study requires recorded training groups")
        mode = mode.removeprefix("support_").removeprefix("geometry_")
    pairing = None
    if mode.startswith(("independent_", "antithetic_")):
        pairing, mode = mode.split("_", 1)
        if (device != "cpu" or root.name != "paired" or mode not in ("options_color", "options_anchor")
                or label != f"{pairing}_{mode}" or record_starts or record_decisions
                or scene_split(seed) != "train"):
            raise ValueError("Invalid paired execution experiment")
        config["pairing"] = pairing
    if "_grip_" in mode:
        method, mode = mode.split("_grip_", 1)
        if (method not in ("empso", "random") or root.name != "prospective" or device != "cpu"
                or mode not in ("options_color", "options_anchor") or label != f"{method}_grip_{mode}"
                or scene_split(seed) != "train" or record_starts or record_decisions):
            raise ValueError("Invalid grip trial")
        path_to_fit = Path("evidence/grasp-search/locked.json")
        if not path_to_fit.is_file():
            path_to_fit = Path("outputs/grasp-search-v1/locked.json")
        lock = json.loads(path_to_fit.read_text())
        config["grip_delta"] = lock["deltas"][lock["order"].index(method)]
    teacher = None
    if "_profile_" in mode:
        teacher, mode = mode.split("_profile_", 1)
        if (teacher not in ("pso", "random", "shared") or mode != "options_color"
                or device != "cpu" or root.name != "transfer" or scene_split(seed) != "train"
                or label != f"{teacher}_profile_options_color" or record_starts or record_decisions):
            raise ValueError("Invalid motion-student comparison")
        profile = Path("evidence/teacher-search") / (teacher + ".npz")
        if not profile.is_file():
            profile = Path("outputs/teacher-search-v1") / profile.name
        config["motion_profile"] = str(profile)
    direct = mode.startswith("direct_")
    if direct:
        mode = mode.removeprefix("direct_")
        if (root.name != "transfer" or device != "cpu" or scene_split(seed) != "train"
                or record_starts or record_decisions):
            raise ValueError("Direct action controls require the training transfer study")
    mode = mode.removesuffix("_color").removesuffix("_calibrated").removesuffix("_anchor")
    if label.startswith("profiled_"):
        config["profile_tree"] = True
    if mode == "unranked":
        config["rank_with_world"] = False
    elif mode == "options":
        config["rank_with_world"] = "options"
    elif mode == "chunks":
        if (label != "chunks_anchor" or root.name != "transfer" or scene_split(seed) != "train"
                or device != "cpu" or record_starts or record_decisions):
            raise ValueError("Motion-only ranking requires the anchored transfer study")
        config["rank_with_world"] = "chunks"
    else:
        config["fourth_recovery"] = mode
    if label.endswith("_color"):
        config["adaptive_color"] = True
    if label.endswith(("_calibrated", "_anchor")):
        trained = Path("outputs/stereo-training-v1/stereo.npz")
        config["stereo_model"] = str(trained if trained.exists() else EVIDENCE / "stereo.npz")
        config["anchor_reset"] = label.endswith("_anchor")
    if label.startswith("frozen_"):
        # Isolate the denoiser while retaining the same motion profile and decision heads.
        policy = "checkpoints/policy/df-smwm-c1-sigma04/policy.pt"
    if label not in AGENTS:
        audit = device == "cpu" and root.name in (
            "transfer", "paired", "prospective", "orders", "replication", "order_controls")
        agent_class = AuditedAgent if audit else OptionMCTSAgent
        if direct:
            agent_class = DirectAgent
        elif mode == "chunks":
            agent_class = RankedBlocksOnly
        elif support:
            agent_class = SupportAgent
        elif geometry:
            agent_class = GeometryStudy
        elif control:
            agent_class = OrderControlStudy
        elif value_order:
            agent_class = ValueOrderStudy
        elif pairing:
            agent_class = PairedAgent
        agent = agent_class(policy, device=device, world_model=SETTINGS["world"], **config)
        if audit and root.name == "transfer" and label in ("timed_anchor", "chunks_anchor"):
            agent.record_first_batch = True
        if device == "cuda":
            accelerate(agent)
        AGENTS[label] = agent
    agent = AGENTS[label]
    if record_starts:
        if not isinstance(agent, AuditedAgent) or not agent.rank_options or scene_split(seed) != "train":
            raise ValueError("Recording needs a ranked training-layout transfer study")
        agent.record_starts = True
    if record_decisions:
        if not isinstance(agent, AuditedAgent) or agent.rank_options or scene_split(seed) != "train":
            raise ValueError("Decision recording needs an unranked training transfer study")
        agent.record_decisions = True
    sampler = 2 if root.name == "replication" else 0
    row = run_episode(
        ("contact-mcts", policy, SETTINGS["world"], config, seed, TASK,
         128, None, str(goals), sampler), agent=agent
    )
    guide = agent.guide
    row.update(sample_seed=sampler, device=device, config=config, fourth_step=agent.fourth_step,
               last_phase=guide.phase, transitions=guide.events, recovery=guide.recovery_events,
               strict_purple=getattr(guide.perception, "strict_purple", False))
    if "stereo_model" in config:
        row["used_regression"] = guide.perception.used_regression
    if label.startswith("frozen_"):
        row["policy"] = policy
    if teacher is not None:
        row["teacher_fit_sha256"] = hashlib.sha256(profile.read_bytes()).hexdigest()
    if support:
        row["base_selection"] = agent.opening
    if geometry:
        row["geometric_choices"] = agent.rankings
    if value_order:
        row["order_choices"] = agent.rankings
        row["order_fit_sha256"] = hashlib.sha256(weights.read_bytes()).hexdigest()
    if isinstance(agent, AuditedAgent):
        row.update(choices=agent.box_choices, profile_uses=agent.profile_uses, profile_changes=agent.profile_changes)
        if agent.record_first_batch:
            row["first_batch"] = agent.first_batch
        if direct:
            row["direct"] = agent.execution_audit()
        else:
            row["chunk_stats"] = agent.chunk_stats
    if record_starts or record_decisions:
        snapshot.parent.mkdir(exist_ok=True, parents=True)
        tmp = snapshot.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            episode_data = dict(seed=seed, roots=agent.starts, actions=np.concatenate(agent.commands)[:row["steps"]])
            if record_decisions:
                episode_data.update(decisions=agent.decisions, noise=agent.option_generator.get_state().clone())
            pickle.dump(episode_data, stream, protocol=5)
        tmp.replace(snapshot)
    save(path, row)
    return row


def evaluate(args):
    goals = args.goals
    with np.load(goals) as archive:
        available = archive["seeds"].tolist()
    seeds = LOCK["challenge_layouts"] if args.split == "development" else available
    if args.split == "triggers":
        # The two mechanisms have the same prefix as the control until their
        # first intervention. Replay the union of all development interventions.
        seeds = []
        for seed in LOCK["challenge_layouts"]:
            for arm in ("retry_late", "retry_carry"):
                path = OUT / args.device / "development" / arm / f"{seed}.json"
                if path.exists() and any(e["kind"] in ("missed_lift", "dropped_in_transit")
                                         for e in json.loads(path.read_text())["recovery"]):
                    seeds.append(seed)
                    break
    if any(scene_split(s) != "train" or s not in available for s in seeds):
        raise ValueError("Expected training layouts and complete goals")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Duplicate layout")
    if args.split in ("confirmation", "transfer", "paired", "prospective", "orders", "replication") and set(seeds).intersection(
            LOCK["challenge_layouts"]):
        raise ValueError("Confirmation overlaps development")
    if args.split == "replication":
        # Resolve this once, from the ordering study. Replication outcomes
        # never participate in the choice of weights or settings.
        tables = json.loads((EVIDENCE.parent / "report/results.json").read_text())
        selected = tables["training_decisions"]["native_order_candidate"] or "robust_options_anchor"
        expected = [s for s in range(4103000, 4104000) if scene_split(s) == "train"][:300]
        if (seeds != expected or args.device != "cpu" or args.record_starts or args.record_decisions
                or args.arms != ["options_anchor", "unranked_anchor", selected]):
            raise ValueError("Replication requires the fixed three controllers on 300 new training layouts")
    if args.split == "order_controls":
        expected = [s for s in range(2731000, 2732000) if scene_split(s) == "train"][:96]
        if (seeds != expected or args.device != "cpu" or args.record_starts or args.record_decisions
                or args.arms != [k + "_options_anchor" for k in ORDER_CONTROLS]):
            raise ValueError("Use the three diagnostic rules on the original ordering layouts")
    if args.split == "orders":
        expected = [s for s in range(2731000, 2732000) if scene_split(s) == "train"][:96]
        controls = ["options_anchor", "unranked_anchor"]
        matched = [controls + [rule] for rule in ("value_options_anchor", "robust_options_anchor")]
        root = OUT / "cpu/orders"
        if (root / "layouts.json").exists() and all((root / name).is_dir() for name in controls):
            matched.append(["robust_options_anchor"])
            if (root / "robust_options_anchor").is_dir():
                matched.append(["opening_options_anchor", "later_options_anchor"])
        if (seeds != expected or args.device != "cpu" or args.record_starts or args.record_decisions
                or args.arms not in matched):
            raise ValueError("Use the matched order controls on the 96 fresh layouts")
    if args.split in ("paired", "prospective"):
        start, prefixes = {
            "paired": (2467000, ("", "independent_", "antithetic_")),
            "prospective": (2359000, ("", "empso_grip_", "random_grip_")),
        }[args.split]
        expected = [s for s in range(start, start + 1000) if scene_split(s) == "train"][:64]
        triplet = len(args.arms) == len(prefixes) and any(
            set(args.arms) == {v + base for v in prefixes} for base in ("options_color", "options_anchor"))
        order_test = args.arms in (["support_options_anchor"], ["geometry_options_anchor"], ["unranked_anchor"])
        if (seeds != expected or args.device != "cpu" or args.record_starts or args.record_decisions
                or not (triplet or order_test)):
            raise ValueError("Use a matched triplet or an ordering study on the 64 training layouts")
    root = OUT / args.device / args.split
    for label in args.arms:
        (root / label).mkdir(exist_ok=True, parents=True)
    manifest = dict(goals=str(goals), seeds=seeds, sampler=0, device=args.device, task=TASK)
    if args.split == "replication":
        manifest.update(sampler=2, agents=args.arms, goals_sha256=hashlib.sha256(goals.read_bytes()).hexdigest())
    manifest_path = root / "layouts.json"
    if args.split != "triggers" and manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("The archived layout protocol differs")
    if args.split == "triggers" or not manifest_path.exists():
        save(manifest_path, manifest)
    jobs = [(name, seed) for seed in seeds for name in args.arms]
    execute = partial(episode, device=args.device, goals=goals, root=root, record_starts=args.record_starts,
                      record_decisions=args.record_decisions)
    initializer = select_software_renderer if args.device == "cpu" else None
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"), initializer=initializer) as pool:
        for (name, seed), row in zip(jobs, pool.map(execute, jobs)):
            print(name, seed, row["max_placed"], row["final_count"], row["success"],
                  row["seconds"], [e["kind"] for e in row["recovery"]], flush=True)
    scores = {}
    for label in args.arms:
        rows = [json.loads((root / label / f"{s}.json").read_text()) for s in seeds]
        scores[label] = dict(episodes=len(rows), peak=sum(r["max_placed"] for r in rows),
                             final=sum(r["final_count"] for r in rows), strict=sum(r["success"] for r in rows),
                             retried=sum(any(e["kind"] in ("missed_lift", "dropped_in_transit")
                                             for e in r["recovery"]) for r in rows))
    print(scores, flush=True)
    name = args.arms[0] + "-summary.json" if len(args.arms) == 1 else "summary.json"
    if any(a.endswith(("_calibrated", "_anchor")) for a in args.arms):
        name = "-".join(args.arms) + "-summary.json"
    save(root / name, scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["development", "confirmation", "transfer", "triggers", "paired",
                                           "prospective", "orders", "replication", "order_controls"],
                        required=True)
    parser.add_argument("--goals", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--workers", type=int, default=4)
    recording = parser.add_mutually_exclusive_group()
    recording.add_argument("--record-starts", action="store_true",
                           help="Save commanded actions and visual guides for offline training replay")
    recording.add_argument("--record-decisions", action="store_true",
                           help="Save unranked visual contexts for offline matched choice comparisons")
    parser.add_argument("--arms", nargs="+", default=["timed", "retry_fourth", "retry_late"])
    evaluate(parser.parse_args())
