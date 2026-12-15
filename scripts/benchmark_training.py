"""Restore the locked model and invoke Stage 5 for matched Training-track comparisons."""

import argparse
import hashlib
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from statistics import mean

EVIDENCE = Path("docs/contact_planner/evaluation")
BASE = Path("checkpoints/policy/df-smwm-c1-sigma04/policy.pt")
WORLD = Path("checkpoints/jepa/smwm-c3/model.pt")
GOALS = Path("dataset/goals/scripted-val300-every80/goals.npz")
SAMPLERS = (0, 2, 3)
OUT = Path("outputs/submission-v1")
FROZEN_ARM = "upper_opening_options_anchor"
EVALUATOR = Path("assignment/training/planning/evaluate.py")
CENTER_CHECKS = {"bounded": True, "upper": "upper"}
CENTER_ARMS = {f"{key}_{base}": (base, mode) for key, mode in CENTER_CHECKS.items()
               for base in ("opening_options_anchor", "anchor_unranked")}
ARMS = ("goal", "full", "unranked", "adaptive", "adaptive_unranked", "options_color",
        "calibrated", "calibrated_unranked", "options_calibrated",
        "anchor", "anchor_unranked", "options_anchor",
        "released_options_color", "released_options_anchor", "released_full", "released_adaptive",
        "released_anchor_unranked", "uniform_options_anchor", "uniform_anchor_unranked",
        "opening_options_anchor", "released_opening_options_anchor", "uniform_opening_options_anchor",
        *CENTER_ARMS)
RANDOM_ARCHIVE = EVIDENCE / "random-mcts-model.zip"
RANDOM_SHA256 = "112145189e3c23c74dad7f800dcdfae385692afa83df12d49d719f034bfa565c"


def check_evaluator():
    """Verify the local f6883a6 evaluator byte for byte outside make_agent."""
    source = EVALUATOR.read_bytes()
    rest = source[:source.index(b"def make_agent(")] + source[source.index(b"def scene_goal_frames("):]
    if hashlib.sha256(rest).hexdigest() != "8c54c49ac61f356bc696d7b6652ec8f3702876f33608e0524a15392ba7f76043":
        raise ValueError("Evaluation code outside make_agent differs from the reference checkout")


def validation_layouts():
    """Reconstruct the course evaluation list for report checks, outside the agent."""
    if str(Path.cwd()) not in sys.path:
        sys.path.insert(0, str(Path.cwd()))
    from assignment.training.data.signals import scene_split

    layouts = []
    seed = 100000
    while len(layouts) < 300:
        if scene_split(seed) == "val":
            layouts.append(seed)
        seed += 1
    return layouts


def verify(path, digest):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {path}")


def apply_delta(work):
    # Run outside the checkout so git always treats paths as relative.
    with tempfile.TemporaryDirectory() as isolated:
        folder = Path(isolated).resolve()
        shutil.copyfile(BASE, folder / "policy.pt")
        subprocess.run(["git", "apply", "-p2", str(work / "policy-forward.patch")], check=True, cwd=folder)
        shutil.copyfile(folder / "policy.pt", work / "p.pt")
    (work / "policy-forward.patch").unlink()


def restore_uniform(root):
    """Rebuild the matched comparison with four random-search students."""
    verify(RANDOM_ARCHIVE, RANDOM_SHA256)
    with zipfile.ZipFile(RANDOM_ARCHIVE) as archive:
        hashes = json.loads(archive.read("manifest.json"))["hashes"]
    target = root / "random"
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=root) as temp:
            work = Path(temp).resolve()
            for filename, entries in (
                (RANDOM_ARCHIVE, ("policy-forward.patch", "motion-profile.npz")),
                (EVIDENCE / "world-choice-models.zip", ("random-early.npz",)),
                (EVIDENCE / "fourth-feedback-models.zip", ("random-high.npz",)),
            ):
                with zipfile.ZipFile(filename) as archive:
                    for entry in entries:
                        archive.extract(entry, work)
            apply_delta(work)
            for name, digest in hashes.items():
                verify(work / name, digest)
            work.rename(target.resolve())
    for name, digest in hashes.items():
        verify(target / name, digest)
    return target


def restore(root, *, validation=True):
    for line in (EVIDENCE.parent / "weights.sha256").read_text().splitlines():
        digest, path = line.split()
        # The course supplies a separate goal archive for the held-out run.
        if not validation and Path(path) == GOALS:
            continue
        verify(Path(path), digest)
    hashes = json.loads((EVIDENCE / "fourth-closeout-selection.json").read_text())["hashes"]
    target = root / "m"
    files = {
        "policy": "p.pt",
        "motion_profile": "motion-profile.npz",
        "option_outcome_model": "empso-early.npz",
        "fourth_selector": "empso-high.npz",
    }
    root.mkdir(exist_ok=True, parents=True)
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            work = Path(tmp).resolve()
            for name, entries in (
                ("empso-mcts-model", ("policy-forward.patch", "motion-profile.npz")),
                ("world-choice-models", ("empso-early.npz",)),
                ("fourth-feedback-models", ("empso-high.npz",)),
            ):
                with zipfile.ZipFile(EVIDENCE / f"{name}.zip") as archive:
                    for entry in entries:
                        archive.extract(entry, work)
            apply_delta(work)
            for key, name in files.items():
                verify(work / name, hashes[key])
            work.rename(target.resolve())
    for key, name in files.items():
        verify(target / name, hashes[key])
    # Keep all three learned motion modules fixed in a policy-only ablation.
    # The evaluator locates them next to the named checkpoint. A relative
    # link keeps this file identical to the already verified course policy.
    released = target / "released.pt"
    if not released.exists():
        released.symlink_to(os.path.relpath(BASE, target))
    if not released.samefile(BASE):
        raise ValueError("Released-policy comparison must use the supplied course checkpoint")
    calibration = EVIDENCE / "stereo.npz"
    verify(calibration, json.loads((EVIDENCE / "stereo-fit.json").read_text())["sha256"])
    return target


def configuration(model, arm):
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm}")
    if arm == "goal":
        return BASE, "goal", dict(candidates=16, generate=16, execute=1, tau=0.25, graphs=True)
    if arm in CENTER_ARMS:
        base, mode = CENTER_ARMS[arm]
        policy, kind, config = configuration(model, base)
        return policy, kind, dict(config, bounded_center=mode)
    if arm == "opening_options_anchor":
        policy, kind, config = configuration(model, "options_anchor")
        return policy, kind, dict(config, order="opening")
    if arm.startswith("released_"):
        _, kind, config = configuration(model, arm.removeprefix("released_"))
        return model / "released.pt", kind, config
    if arm.startswith("uniform_"):
        _, kind, config = configuration(model, arm.removeprefix("uniform_"))
        config["trained_bundle"] = "random"
        return model.parent / "random" / "p.pt", kind, config
    config = dict(trained_bundle=True, fourth_recovery="timed", graphs=True)
    if arm in ("adaptive", "adaptive_unranked", "options_color"):
        config["adaptive_color"] = True
    if "calibrated" in arm or "anchor" in arm:
        config["stereo_model"] = "stereo-v1"
        if "anchor" in arm:
            config["anchor_reset"] = True
    if arm.endswith("unranked"):
        config["rank_with_world"] = False
    if arm.startswith("options_"):
        config["rank_with_world"] = "options"
    return model / "p.pt", "contact-mcts", config


def evaluate(args, model, arm):
    policy, kind, config = configuration(model, arm)
    dest = args.out / ("smoke" if args.smoke else "official") / arm
    dest.mkdir(parents=True, exist_ok=True)
    scenes = args.workers if args.smoke else 300
    seeds = [0] if args.smoke else list(SAMPLERS)
    gpu_info = subprocess.check_output(
        ["nvidia-smi", "-i", str(args.gpu), "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"],
        text=True,
    ).strip()
    run_info = dict(gpu=gpu_info, workers=args.workers, scenes=scenes, kind=kind,
                    config=config, policy=str(policy), world=str(WORLD), goals=str(GOALS))
    settings = dest.parent / f"{arm}-settings.json"
    if settings.exists() and json.loads(settings.read_text()) != run_info:
        raise ValueError(f"Different hardware or config in {dest}. Choose a new output directory.")
    settings.write_text(json.dumps(run_info, indent=2) + "\n")
    for path in dest.glob("*.json"):
        report = json.loads(path.read_text())
        if (report["kind"] != kind or report["config"] != config or len(report["episodes"]) != scenes
                or report["task"] != dict(target_count=4, horizon=1795, terminate_on_ground=False)
                or report["split"] != "val" or report["policy"] != str(policy)):
            raise ValueError(f"Unexpected evaluator output in {path}")
        seeds.remove(report["sample_seed"])
    if not seeds:
        return
    command = [sys.executable, "-u", "-m", "assignment.training.planning.evaluate", str(policy),
               "--world-model", str(WORLD), "--kind", kind, "--goals", str(GOALS),
               "--configs", json.dumps(config, separators=(",", ":")), "--split", "val",
               "--start-seed", "100000", "--scenes", str(scenes), "--sample-seeds", *map(str, seeds),
               "--target-count", "4", "--horizon", "1795", "--resolution", "128",
               "--gpus", str(args.gpu), "--workers", str(args.workers), "--out-dir", str(dest)]
    print(json.dumps(dict(hardware=gpu_info, command=command)), flush=True)
    subprocess.run(command, check=True)


def read_reports(directory, arm, model, expected):
    policy, kind, config = configuration(model, arm)
    reports = {}
    for path in (directory / arm).glob("*.json"):
        report = json.loads(path.read_text())
        sample = report["sample_seed"]
        rows = report["episodes"]
        fields = dict(policy=str(policy), kind=kind, config=config, split="val", goals=str(GOALS),
                      world_model=str(WORLD), task=dict(target_count=4, horizon=1795, terminate_on_ground=False))
        if any(report[k] != v for k, v in fields.items()):
            raise ValueError(f"Settings mismatch in {path}")
        if (sample in reports or sample not in SAMPLERS or [r["scene_seed"] for r in rows] != expected
                or report["seeds"] != [expected[0], expected[-1]]):
            raise ValueError(f"Unexpected sample or layout sequence in {path}")
        for r in rows:
            if not (0 <= r["final_count"] <= r["max_placed"] <= 4 and 1 <= r["steps"] <= 1795
                    and len(r["stage_steps"]) == r["max_placed"]
                    and (not r["success"] or r["max_placed"] == r["final_count"] == 4)
                    and 0 < r["agent_s"] <= r["seconds"] < math.inf):
                raise ValueError(f"Unexpected episode in {path}")
        # Use the course's aggregation code and independently check both reported means.
        if str(Path.cwd()) not in sys.path:
            sys.path.insert(0, str(Path.cwd()))
        from assignment.training.planning.evaluate import summarize as course_summary
        summary = course_summary(rows, 4)
        summary.update(mean_max_placed=mean(r["max_placed"] for r in rows),
                       mean_final_count=mean(r["final_count"] for r in rows))
        if summary != report["summary"]:
            raise ValueError(f"Summary mismatch in {path}")
        reports[sample] = rows
    return reports


def summarize(args, model):
    import numpy as np

    directory = args.out / ("smoke" if args.smoke else "official")
    samples = (0,) if args.smoke else SAMPLERS
    expected = validation_layouts()
    if not args.verify_only:
        with np.load(GOALS) as archive:
            if archive["seeds"].tolist() != expected:
                raise ValueError("Goal file disagrees with the 300 course layouts")
    if args.smoke:
        expected = expected[:args.workers]
    scores = {}
    hardware = set()
    for arm in args.arms:
        settings = json.loads((directory / f"{arm}-settings.json").read_text())
        policy, kind, config = configuration(model, arm)
        if any(settings[k] != v for k, v in dict(
                policy=str(policy), kind=kind, config=config, world=str(WORLD), goals=str(GOALS),
                scenes=len(expected), workers=args.workers).items()):
            raise ValueError(f"Unexpected run metadata for {arm}")
        hardware.add((settings["gpu"], settings["workers"]))
        reports = read_reports(directory, arm, model, expected)
        if set(reports) != set(samples):
            raise ValueError(f"Incomplete evaluator reports for {arm}")
        rows = [row for sample in samples for row in reports[sample]]
        scores[arm] = dict(episodes=len(rows), mean_max_placed=mean(r["max_placed"] for r in rows),
                           mean_final_count=mean(r["final_count"] for r in rows),
                           strict=sum(r["success"] for r in rows), agent_s=mean(r["agent_s"] for r in rows),
                           peak_by_seed={s: mean(r["max_placed"] for r in reports[s]) for s in samples})
    if len(hardware) != 1:
        raise ValueError("Need the same GPU and worker count to compare agent time")
    if "goal" in scores:
        for row in scores.values():
            row["compute_ratio"] = row["agent_s"] / scores["goal"]["agent_s"]
            if not args.smoke:
                row["within_budget"] = row["compute_ratio"] <= 3
    gpu, workers = hardware.pop()
    results = dict(smoke=args.smoke, gpu=gpu, workers=workers, scores=scores)
    text = json.dumps(results, indent=2)
    print(text)
    comparison = directory / "comparison.json"
    if args.verify_only:
        if comparison.exists():
            saved = json.loads(comparison.read_text())
            if set(saved["scores"]) == set(scores) and saved != json.loads(text):
                raise ValueError("Stored comparison disagrees with original evaluator reports")
        return
    # Keep the previous complete comparison intact through an interrupted write.
    with tempfile.NamedTemporaryFile("w", dir=directory, delete=False) as output:
        output.write(text + "\n")
    Path(output.name).replace(comparison)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--arms", nargs="+", choices=ARMS,
                        default=["goal", "full", "unranked"])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--restore-only", action="store_true")
    mode.add_argument("--restore-agent", action="store_true",
                      help="Restore the frozen agent and print its evaluator arguments without loading validation goals")
    parser.add_argument("--smoke", action="store_true")
    mode.add_argument("--verify-only", action="store_true",
                      help="Read original reports without restoring weights or writing files")
    args = parser.parse_args()
    check_evaluator()
    if args.verify_only:
        summarize(args, args.out / "m")
        return
    model = restore(args.out, validation=not args.restore_agent)
    if args.restore_agent:
        policy, kind, config = configuration(model, FROZEN_ARM)
        print(shlex.join([str(policy), "--world-model", str(WORLD), "--kind", kind,
                          "--configs", json.dumps(config, separators=(",", ":"))]))
        return
    if args.restore_only or any(name.startswith("uniform_") for name in args.arms):
        restore_uniform(args.out)
    print("Verified released inputs, trained policy, motion models and stereo calibration", flush=True)
    if not args.restore_only:
        for arm in args.arms:
            evaluate(args, model, arm)
        summarize(args, model)


if __name__ == "__main__":
    main()
