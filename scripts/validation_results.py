"""Print the paper's scores directly from the original Stage 5 reports, without a GPU."""
import argparse
import csv
from pathlib import Path
from statistics import mean
import tempfile
import zipfile

import numpy as np

from benchmark_training import ARMS, OUT, SAMPLERS, check_evaluator, read_reports, validation_layouts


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
            if not (root/name).exists():
                continue
            by_seed = read_reports(root, name, OUT/"m", layouts)
            if sorted(by_seed) != list(SAMPLERS):
                raise ValueError(f"Missing sampler in {name}")
            yield name, [by_seed[s] for s in SAMPLERS]


def summarize(groups):
    times = {}
    data = {}
    for name, samplers in groups.items():
        times[name] = mean(r["agent_s"] for rows in samplers for r in rows)
        data[name] = np.array([[[r["max_placed"], r["final_count"], r["success"]] for r in rows]
                               for rows in samplers], dtype=float)
    print(f"{'Agent':37}  Peak    Final   Held  Reached  Agent s   Ratio")
    for name, a in data.items():
        peak, final, held = a.mean(axis=(0, 1))
        print(f"{name:37} {peak:7.4f} {final:7.4f} {int(a[:,:,2].sum()):5d} "
              f"{int((a[:,:,0] == 4).sum()):7d} {times[name]:8.3f} {times[name]/times['goal']:7.3f}x")
    return data


def contrasts(data, pairs):
    """Resample scenes, retaining all three samplers of the two arms together."""
    print("\nPaired change in peak boxes with 95% layout bootstrap intervals")
    for row in pairs:
        a, b = row["A"], row["B"]
        delta = (data[a] - data[b]).mean(axis=0)
        rng = np.random.default_rng(6280)
        draws = np.concatenate([delta[rng.integers(0, len(delta), (1000, len(delta)))].mean(1)
                                for _ in range(20)])
        lo, hi = np.percentile(draws[:, 0], [2.5, 97.5])
        print(f"{a} minus {b}  {delta[:,0].mean():+.4f}  [{lo:+.4f}, {hi:+.4f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("results/validation-json.zip"))
    parser.add_argument("--paired", action="store_true")
    args = parser.parse_args()
    results = summarize(dict(validation(args.archive)))
    if args.paired:
        with open("results/paired-effects.csv", newline="") as stream:
            contrasts(results, csv.DictReader(stream))
