"""Check teacher budgets, diffusion targets and training-split studies from the paper."""

import argparse
import gzip
import json
import sys
from pathlib import Path
from statistics import mean

import numpy as np

sys.path.insert(0, str(Path.cwd()))
from benchmark_training import BASE, OUT, restore

from assignment.training.data.signals import scene_split

RECORDS = Path("training_records")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def training(ids):
    require(all(scene_split(int(s)) == "train" for s in ids), "Unexpected split")


def fit_pools():
    """Recover IDs of candidate training layouts, before any eligibility filtering."""
    with gzip.open(RECORDS / "branches.json.gz") as file:
        motion = json.load(file)["fitting"]
    with gzip.open(RECORDS / "fourth.json.gz") as file:
        fourth = [r["seed"] for r in json.load(file)]
    with np.load(RECORDS / "orders.npz", allow_pickle=False) as file:
        order = file["seeds"].tolist()
    meta = Path("docs/contact_planner/evaluation/stereo-fit.json")
    fit = json.loads(meta.read_text())["protocol"]["splits"]["fit"]
    stereo = []
    seed = fit["first"]
    while len(stereo) < fit["layouts"]:
        if scene_split(seed) == "train":
            stereo.append(seed)
        seed += 1
    pools = [motion, fourth, order, stereo]
    ids = [seed for pool in pools for seed in pool]
    require(
        [len(s) for s in pools] == [16, 64, 64, 4096] and len(set(ids)) == len(ids),
        "Overlapping or incomplete fitting pools",
    )
    training(ids)
    print(f"{len(ids)} distinct train layouts across four candidate pools")


def teachers():
    with gzip.open(RECORDS / "branches.json.gz") as file:
        data = json.load(file)
    training(data["layouts"])
    fitting = set(data["fitting"])
    require(len(set(data["layouts"])) == 24 and len(fitting) == 16, "Incorrect teacher split")
    rows = [r for r in data["rows"] if "skipped" not in r]
    for fit in (True, False):
        group = [r for r in rows if (r["seed"] in fitting) == fit]
        print("Fitting" if fit else "Reserved", len(group), "eligible starts")
        keys = {}
        for name in ("identity", "random", "pso", "empso"):
            successes, distinct = [], 0
            keys[name] = []
            for r in group:
                ids = r["arms"][name]
                require(len(ids) == (1 if name == "identity" else 25), "Unequal budget")
                distinct += len(set(ids))
                winner = max(ids, key=lambda i: r["results"][i]["score"])
                require(winner == r["winners"][name], "Wrong teacher selection")
                if r["results"][winner]["success"]:
                    successes.append(r["results"][winner]["steps"])
                    keys[name].append([r["seed"], r["root"], r["step"], r["level"]])
            windows = sum(max(0, (n - 80) // 25 + 1) for n in successes)
            print(
                f"  {name:9} {len(successes)} stable, {mean(successes):6.2f} controls, "
                f"{windows} windows, {distinct} distinct requests"
            )
            if fit and name in ("empso", "random"):
                log = json.loads((RECORDS / f"{name}-training.json").read_text())
                require(
                    log["diffusion"]["pairs"] == windows
                    and log["branches"] == len(successes)
                    and set(log["fitting_layouts"]) == fitting,
                    "Fit records disagree",
                )
        require(keys["empso"] == keys["random"], "Teacher starts differ")
    return np.array(keys["empso"])


def denoising(keys):
    """Reuse the same 32 noise draws across networks at the first window of each start."""
    import torch

    from assignment.training.training.policy import load_policy

    torch.set_num_threads(1)
    root = restore(OUT)
    with np.load(RECORDS / "denoising.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["keys"], keys)
        x = {k: torch.as_tensor(f[k], dtype=torch.float32) for k in ("current", "goals", "actions")}
    original, info = load_policy(BASE, "cpu")
    policy, _ = load_policy(root / "p.pt", "cpu")
    projection, _ = load_policy(root / "p.pt", "cpu")
    with torch.inference_mode():
        for i in (-1, -2):
            projection.blocks[i].qkv.weight.copy_(original.blocks[i].qkv.weight)
        z = ((x["current"] - torch.as_tensor(info["z_mean"])) / torch.as_tensor(info["z_std"]))[:, None]
        g = (x["goals"] - torch.as_tensor(info["z_mean"])) / torch.as_tensor(info["z_std"])
        a = (x["actions"][:, 0] - torch.as_tensor(info["action_mean"])) / torch.as_tensor(
            info["action_std"]
        )
        perm = np.full(len(keys), -1)
        for level in np.unique(keys[:, 3]):
            group = np.flatnonzero(keys[:, 3] == level)
            for offset in range(1, len(group)):
                idx = np.roll(group, offset)
                if (keys[idx, 0] != keys[group, 0]).all():
                    perm[group] = idx
                    break
        require(np.array_equal(np.sort(perm), np.arange(len(keys))), "Goal swap failed")
        configs = {
            "released": (original, None),
            "goal projection only": (projection, g),
            "attention only": (policy, None),
            "both": (policy, g),
            "both with swapped goals": (policy, g[perm]),
        }
        print(f"Denoising on {len(keys)} starts from {len(set(keys[:, 0]))} training layouts")
        for name, (model, goal) in configs.items():
            rng = torch.Generator().manual_seed(6280)
            losses = [
                model.loss(z, a, torch.ones_like(a[:, :, 0]), rng, goal=goal).item() for _ in range(32)
            ]
            print(f"  {name:25} {mean(losses):.6f}")


def replication(folder):
    """Summarize an optional complete train-only replication without using its results for selection."""
    from assignment.training.training.final_replication import (
        METHODS,
        SAMPLER,
        SEEDS,
        inputs,
        read,
    )

    done = read(folder / "complete.json")
    run = read(folder / "layouts.json")
    require(run == inputs("upper", run["goals_sha256"]), "Wrong training replication inputs")
    group = {"seeds": SEEDS, "outcomes": {}, "first_box": {}, "commands_match": {}}
    commands = {}
    for name in METHODS:
        require(done["totals"][name] == len(SEEDS), "Incomplete replication")
        rows = [read(folder / name / f"{seed}.json") for seed in SEEDS]
        cfg = run["settings"][name]["config"]
        require(
            all(
                r["scene_seed"] == seed and r["sample_seed"] == SAMPLER and r["config"] == cfg
                for seed, r in zip(SEEDS, rows)
            ),
            "Replication configuration mismatch",
        )
        group["outcomes"][name] = [
            [
                r["max_placed"],
                r["final_count"],
                int(r["success"]),
                r["stage_steps"][3] if r["max_placed"] == 4 else None,
            ]
            for r in rows
        ]
        group["first_box"][name] = [r["first_box"] for r in rows]
        commands[name] = [r["blocks_sha256"] for r in rows]
    for name in METHODS:
        group["commands_match"][name] = [a == b for a, b in zip(commands["full"], commands[name])]
    return group


def diagnostics(replication_dir):
    with gzip.open(RECORDS / "diagnostics.json.gz") as file:
        data = json.load(file)
    if replication_dir is not None:
        data["replication"] = replication(replication_dir)
    early = data["early"]
    training([r[0] for r in early])
    for label, col in (("base", 2), ("early model", 3)):
        print(
            f"Early placement {label}: {sum(r[col][0] for r in early)}/{len(early)} stable, "
            f"{mean(r[col][1] for r in early):.2f} controls"
        )
    stereo = data["stereo"]
    training(stereo["seeds"])
    for label in ("baseline", "fitted"):
        d = stereo[label]
        print(
            f"Reset {label}: {d['all_correct']}/{len(stereo['seeds'])} correct, "
            f"{d['mean_mm']:.3f} mm center error"
        )
    print("Illustrated support estimate", data["example"])
    for study in ("fourth", "reset", "ordering", "support", "replication"):
        if study not in data:
            continue
        group = data[study]
        training(group["seeds"])
        n = len(group["seeds"])
        require(n == len(set(group["seeds"])), "Repeated training layout")
        scores = group["outcomes"]
        for name, rows in scores.items():
            require(len(rows) == n, "Incomplete group")
            peak, final, held, _ = zip(*rows)
            print(
                f"{study:12} {name:24} peak {mean(peak):.4f} ({sum(peak)}/{n}), "
                f"final {mean(final):.4f}, held {sum(held)}, reached {peak.count(4)}"
            )
        if study == "replication":
            for arm in ("uniform", "released", "guide"):
                pairs = list(zip(scores["full"], scores[arm]))
                gains = np.array([a[0] - b[0] for a, b in pairs])
                picks = group["first_box"]
                switches = sum(a != b for a, b in zip(picks["full"], picks[arm]))
                agreement = sum(group["commands_match"][arm])
                print(
                    f"Full vs {arm}: {switches} different openings, {agreement} identical command sequences, "
                    f"{(gains > 0).sum()} peak wins and {(gains < 0).sum()} losses"
                )
                saved = [b[3] - a[3] for a, b in pairs if a[0] == b[0] == 4]
                rng = np.random.default_rng(6280)
                draws = rng.choice(gains, size=(20000, n)).mean(1)
                lo, hi = np.percentile(draws, [2.5, 97.5])
                print(
                    f"Full minus {arm}: peak {gains.mean():+.4f} [{lo:+.4f}, {hi:+.4f}], "
                    f"{mean(saved):.2f} controls saved on {len(saved)} joint completions"
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--denoising", action="store_true", help="Measure the restored policies on CPU")
    parser.add_argument(
        "--replication-dir", type=Path, help="Include the optional completed 300-layout CPU study"
    )
    args = parser.parse_args()
    fit_pools()
    keys = teachers()
    diagnostics(args.replication_dir)
    if args.denoising:
        denoising(keys)


if __name__ == "__main__":
    main()
