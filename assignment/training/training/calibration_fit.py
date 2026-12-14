"""Fit and test a small supervised RGB calibration model on separate training layouts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path

import numpy as np

from assignment.training.data.signals import scene_split
from assignment.training.planning.stereo_calibration import ResetEstimator, decode, features
from assignment.training.planning.visual_geometry import AdaptiveBoxPerception, COLORS, INITIAL_SLOTS
from assignment.training.training.calibration_data import OUT, read
from assignment.training.training.fit_box_choice import save

MODEL = OUT / "stereo.npz"


def archived_images():
    # Only offline diagnostics reconstruct TRAIN labels. The deployed estimator is image-only.
    from cube_pick.varied_boxes import varied_box_scene
    data = {}
    for experiment in ("fourth-closeout-v1", "fourth-feedback-v1", "world-choice-swarm-v1"):
        path = Path("outputs") / experiment / "goals/goals.npz"
        with np.load(path, allow_pickle=False) as f:
            frames = f["init_frames"]
            for seed, frame in zip(f["seeds"].tolist(), frames):
                if scene_split(seed) != "train" or seed in data:
                    raise ValueError("Need distinct archived training layouts")
                objs = varied_box_scene(seed).objects
                data[seed] = dict(seeds=seed, frames=frame, xy=[o.xy for o in objs],
                                  width=[round(o.size[0]*1000) for o in objs],
                                  height=[round(o.size[2]*1000) for o in objs],
                                  color=[COLORS.index(o.material) for o in objs])
    return {k: np.array([row[k] for row in data.values()]) for k in next(iter(data.values()))}


def prepare(rows, representation):
    signal, colors, confidence = zip(*(features(x, representation) for x in
                                       np.array_split(rows["frames"], (len(rows["frames"]) + 63)//64)))
    return np.concatenate(signal), np.concatenate(colors), np.concatenate(confidence)


def targets(rows):
    width = (rows["width"] - 55) / 5
    height = (rows["height"] - 70) / 15
    return np.concatenate((width[..., None], height[..., None], (rows["xy"] - INITIAL_SLOTS) / 0.006), -1)


def ridge(images, labels, penalty):
    """Fit one multi-output linear map per calibrated slot."""
    weights, biases = [], []
    for slot in range(4):
        x, y = images[:, slot].astype(float), labels[:, slot].astype(float)
        x0, y0 = x.mean(axis=0), y.mean(axis=0)
        x -= x0
        cov = x.T @ x
        cov.ravel()[::len(cov)+1] += penalty
        w = np.linalg.solve(cov, x.T @ (y-y0))
        weights.append(w)
        biases.append(y0 - x0 @ w)
    return np.array(weights, np.float32), np.array(biases, np.float32)


def baseline(frame):
    boxes = AdaptiveBoxPerception().initialize(frame)
    if len(boxes) != 4:
        return None
    return [(round(box.size[0]*1000), round(box.size[2]*1000), COLORS.index(box.color),
             *box.position[:2]) for box in boxes]


def score(rows, width, height, xy, color):
    error = np.linalg.norm(xy - rows["xy"], axis=-1) * 1000
    correct = (width == rows["width"]) & (height == rows["height"]) & (color == rows["color"])
    return dict(layouts=len(color), all_correct=int(correct.all(1).sum()),
                width_errors=int((width != rows["width"]).sum()),
                height_errors=int((height != rows["height"]).sum()),
                color_errors=int((color != rows["color"]).sum()),
                mean_mm=float(np.nanmean(error)), p95_mm=float(np.nanquantile(error, 0.95)),
                wrist_mm=float(np.nanmean(error[:, 0])),
                incomplete=int((~np.isfinite(xy)).any(axis=(1, 2)).sum()))


def train(args):
    data, develop = read("fit"), read("develop")
    y = targets(data)
    selection = None
    metrics = []
    for kind in args.representations:
        x, _, _ = prepare(data, kind)
        val, color, conf = prepare(develop, kind)
        for penalty in args.penalties:
            w, b = ridge(x, y, penalty)
            raw = np.einsum("bsf,sfd->bsd", val, w) + b
            results = score(develop, *decode(raw), color)
            results.update(penalty=penalty, representation=kind, min_vote=float(conf.min()))
            print(results, flush=True)
            metrics.append(results)
            # Break ties in exact inventories by mean localization error.
            key = (results["all_correct"], -results["mean_mm"])
            if selection is None or key > selection[0]:
                selection = key, results, dict(weights=w, bias=b, representation=kind)
    np.savez_compressed(MODEL, **selection[2])
    save(OUT / "development.json", dict(results=metrics, selected=selection[1]))


def curve():
    """Compare nested fitting sets with the selected hyperparameters on development only."""
    import json
    params = json.loads((OUT / "development.json").read_text())["selected"]
    train_set, develop = read("fit"), read("develop")
    x, _, _ = prepare(train_set, params["representation"])
    y = targets(train_set)
    x_dev, color, _ = prepare(develop, params["representation"])
    rows = []
    for count in (32, 128, 512, 2048, 4096):
        w, b = ridge(x[:count], y[:count], params["penalty"])
        raw = np.einsum("bsf,sfd->bsd", x_dev, w) + b
        result = score(develop, *decode(raw), color)
        result.update(fitting=count)
        rows.append(result)
        print(count, result["all_correct"], result["mean_mm"], flush=True)
    save(OUT / "learning-curve.json", rows)


def evaluate(label, workers):
    rows = archived_images() if label == "archived" else read(label)
    estimator = ResetEstimator(MODEL)
    results = []
    for x in np.array_split(rows["frames"], (len(rows["frames"])+63)//64):
        results.append(estimator.predict(x))
    raw = np.concatenate([r["raw"] for r in results])
    colors = np.concatenate([r["color"] for r in results])
    confidence = np.concatenate([r["confidence"] for r in results])
    learned = score(rows, *decode(raw), colors)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        values = list(pool.map(baseline, rows["frames"], chunksize=8))
    values = np.array([v if v is not None else np.full((4,5), np.nan) for v in values])
    original = score(rows, values[..., 0], values[..., 1], values[..., 3:], values[..., 2])
    fallback = ((confidence.min(axis=1) < 25) | (np.abs(raw).max(axis=(1,2)) > 2.0)
                | np.array([len(set(c)) != 3 for c in colors]))
    w, h, xy = decode(raw)
    combined = score(rows, np.where(fallback[:, None], values[..., 0], w),
                     np.where(fallback[:, None], values[..., 1], h),
                     np.where(fallback[:, None, None], values[..., 3:], xy),
                     np.where(fallback[:, None], values[..., 2], colors))
    output = dict(split=label, baseline=original, fitted=learned, combined=combined,
                  reverted=int(fallback.sum()), seeds=rows["seeds"].tolist())
    save(OUT / f"{label}-scores.json", output)
    print(label, {k: v for k, v in output.items() if k != "seeds"}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--curve", action="store_true")
    parser.add_argument("--representations", nargs="+", default=["binary", "soft", "ratio"])
    parser.add_argument("--penalties", type=float, nargs="+", default=[1.0, 10.0, 100.0])
    parser.add_argument("--evaluate", nargs="+", choices=["develop", "check", "archived"])
    args = parser.parse_args()
    if args.fit:
        train(args)
    if args.curve:
        curve()
    for split in args.evaluate or ():
        evaluate(split, args.workers)
