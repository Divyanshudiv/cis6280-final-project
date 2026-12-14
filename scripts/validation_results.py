"""Print the paper's scores directly from the original Stage 5 reports, without a GPU."""

import argparse
import csv
import io
import json
import tempfile
import zipfile
from pathlib import Path
from statistics import mean

import numpy as np
from benchmark_training import (
    ARMS,
    OUT,
    SAMPLERS,
    check_evaluator,
    read_reports,
    validation_layouts,
)


def validation(path):
    """Stage 5 checks each episode, all scene IDs, each config and both summary means."""
    check_evaluator()
    layouts = validation_layouts()
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(path) as archive:
        root = Path(tmp)
        for filename in archive.namelist():
            parts = Path(filename).parts
            if len(parts) != 2 or parts[0] not in ARMS or not parts[1].endswith(".json"):
                raise ValueError(f"Unexpected entry {filename}")
            file = root / filename
            file.parent.mkdir(exist_ok=True)
            with file.open("xb") as f:
                f.write(archive.read(filename))
        for name in ARMS:
            if not (root / name).exists():
                continue
            by_seed = read_reports(root, name, OUT / "m", layouts)
            if sorted(by_seed) != list(SAMPLERS):
                raise ValueError(f"Missing sampler in {name}")
            yield name, [by_seed[s] for s in SAMPLERS]


def development():
    """Descriptive milestones from the earlier hardware or the diagnostic episode wrapper."""
    expected = {(layout, seed) for layout in validation_layouts() for seed in SAMPLERS}
    names = ("contact", "contact-mcts", "empso-full", "empso-early", "fourth")
    rows = {k: {} for k in (*names, "goal")}
    seconds = {"contact-mcts": [], "goal": []}

    def add(name, seed, row):
        key = int(row["scene_seed"]), int(seed)
        if key not in expected or key in rows[name]:
            raise ValueError(f"Invalid historical key {key} in {name}")
        rows[name][key] = [int(row["max_placed"]), int(row["final_count"]), int(row["success"])]

    with zipfile.ZipFile("results/development.zip") as archive:
        for row in csv.DictReader(io.StringIO(archive.read("diagnostics.csv").decode())):
            add(row["method"], row["sample_seed"], row)
        for f in archive.namelist():
            if f.endswith(".json"):
                doc = json.loads(archive.read(f))
                for row in doc["episodes"]:
                    add(doc["kind"], doc["sample_seed"], row)
                    seconds[doc["kind"]].append(row["agent_s"])
    if any(arm.keys() != expected for arm in rows.values()):
        raise ValueError("Incomplete public development run")
    print("Development only, separate from current Stage 5 timing")
    for name in names:
        values = rows[name]
        peaks = [mean(v[0] for (_, s), v in values.items() if s == seed) for seed in SAMPLERS]
        peak, final, held = zip(*values.values())
        print(
            f"  {name:17} seeds {peaks[0]:.4f} {peaks[1]:.4f} {peaks[2]:.4f}  "
            f"peak {mean(peak):.4f} final {mean(final):.4f} held {sum(held)}/900"
        )
    timing = mean(seconds["contact-mcts"])
    reference = mean(seconds["goal"])
    print(f"Earlier machine only, MCTS {timing:.2f}s / goal {reference:.2f}s = {timing / reference:.3f}x")


def summarize(groups, ablations):
    times = {}
    data = {}
    for name, samplers in groups.items():
        times[name] = mean(r["agent_s"] for rows in samplers for r in rows)
        data[name] = np.array(
            [[[r["max_placed"], r["final_count"], r["success"]] for r in rows] for rows in samplers],
            dtype=float,
        )
    primary = ("goal", "options_anchor", "opening_options_anchor", "upper_opening_options_anchor")
    print("Course references: single sample 1.27, goal planner 1.41")
    for label, names in [
        ("H100 timing baseline and joint systems", primary),
        ("Component ablations", [k for k in data if k not in primary] if ablations else []),
    ]:
        if not names:
            continue
        print("\n" + label)
        print(f"{'Agent':37}  Peak    Final   Held  Reached  Agent s   Ratio")
        for name in names:
            if name not in data:
                continue
            a = data[name]
            peak, final, _ = a.mean(axis=(0, 1))
            print(
                f"{name:37} {peak:7.4f} {final:7.4f} {int(a[:, :, 2].sum()):5d} "
                f"{int((a[:, :, 0] == 4).sum()):7d} {times[name]:8.3f} {times[name] / times['goal']:7.3f}x"
            )
            per_seed = ", ".join(f"{x:.4f}" for x in a[:, :, 0].mean(axis=1))
            print(f"  peak by seed 0, 2, 3 = {per_seed}")
    return data


def completion(groups, folder):
    """Use all 900 episodes per method, counting a missed fourth box as never reached."""
    hit = {}
    if folder:
        folder.mkdir(parents=True, exist_ok=True)
    print("\nFourth-box times from the official traces")
    for name, samples in groups.items():
        hit[name] = np.array(
            [
                [r["stage_steps"][3] if len(r["stage_steps"]) == 4 else 1796 for r in rows]
                for rows in samples
            ]
        )
        t = hit[name]
        print(f"{name:37} by 1300 = {(t <= 1300).sum()}, by horizon = {(t <= 1795).sum()}")
        if folder and name in ("options_anchor", "uniform_options_anchor", "released_options_anchor"):
            points = np.arange(1100, 1796, 5)
            count = np.cumsum(np.bincount(t.ravel(), minlength=1797))
            np.savetxt(folder / f"{name}.dat", np.c_[points, count[points]], fmt="%d")
    return hit


def contrasts(data, pairs, hit):
    """Resample scenes, retaining all three samplers of the two arms together."""
    print("\nPaired change in peak boxes with 95% layout bootstrap intervals")
    for row in pairs:
        a, b = row["A"], row["B"]
        diff = data[a] - data[b]
        delta = diff.mean(axis=0)
        rng = np.random.default_rng(6280)
        draws = np.concatenate(
            [delta[rng.integers(0, len(delta), (1000, len(delta)))].mean(1) for _ in range(20)]
        )
        lo, hi = np.percentile(draws[:, 0], [2.5, 97.5])
        if not np.allclose(
            [delta[:, 0].mean(), lo, hi],
            [float(row[k]) for k in ("peak_delta", "low95", "high95")],
            atol=5.01e-7,
            rtol=0,
        ):
            raise ValueError(f"Paired table differs from episode data for {a} versus {b}")
        print(f"{a} minus {b}  {delta[:, 0].mean():+.4f}  [{lo:+.4f}, {hi:+.4f}]")
        both = (hit[a] < 1796) & (hit[b] < 1796)
        saved = (hit[b] - hit[a])[both]
        changed = (diff[:, :, 0] != 0).any(axis=0).sum()
        print(
            f"  Peak wins/ties/losses: {(diff[:, :, 0] > 0).sum()}/{(diff[:, :, 0] == 0).sum()}/"
            f"{(diff[:, :, 0] < 0).sum()}, {changed} affected layouts. Held {diff[:, :, 2].sum():+.0f}, "
            f"final {diff[:, :, 1].mean():+.4f}, saved {saved.mean():.2f} controls on {len(saved)} pairs"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("results/validation-json.zip"))
    parser.add_argument(
        "--development", action="store_true", help="Show the five earlier public milestones"
    )
    parser.add_argument(
        "--paired", action="store_true", help="Show component ablations and paired estimates"
    )
    parser.add_argument("--curves", type=Path, help="Write first-hit data files for the report")
    args = parser.parse_args()
    groups = dict(validation(args.archive))
    if args.development:
        development()
    results = summarize(groups, args.paired)
    if args.paired or args.curves:
        hits = completion(groups, args.curves)
    if args.paired:
        with open("results/paired-effects.csv", newline="") as stream:
            contrasts(results, csv.DictReader(stream), hits)
