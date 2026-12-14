"""Fit the small motion and order models from the saved training trials.

Run from the repository root with python -m assignment.training.training.fit_decisions.
Physics was used to generate these training records. The fitted models take visual
features and the controller's command history as inputs.
"""
from itertools import permutations
import gzip
import json
from pathlib import Path

import numpy as np

from assignment.training.data.signals import scene_split
from assignment.training.planning.order_value import features as order_features
from assignment.training.planning.visual_geometry import COLORS

DATA = Path("training_records")
OUT = Path("outputs/refit")


def records(name):
    with gzip.open(DATA / (name + ".json.gz"), "rt") as stream:
        return json.load(stream)


def training_only(ids, size):
    if len(set(ids)) != size or len(ids) != size or any(scene_split(s) != "train" for s in ids):
        raise ValueError("Expected distinct course training layouts")


def profile(starts, teacher):
    inputs, targets = [], []
    for trial in starts:
        i = trial["winners"][teacher]
        if trial["results"][i]["success"]:
            inputs.append(trial["features_at_fit"])
            targets.append(trial["points"][i])
    x, y = np.asarray(inputs), np.asarray(targets)
    mean, scale, center = x.mean(0), x.std(0).clip(.30), y.mean(0)
    x = (x - mean) / scale
    w = np.linalg.solve(x.T @ x + .75 * len(x) * np.eye(x.shape[1]), x.T @ (y - center))
    return dict(center=center, mean=mean, scale=scale, weights=w)


def design(scene, actions):
    """One column per command term, upper-triangle pair and scene interaction."""
    i, j = np.triu_indices(actions.shape[1])
    interaction = np.einsum("ni,j->nji", actions, scene).reshape(len(actions), -1)
    return np.column_stack([actions, actions[:, i] * actions[:, j], interaction])


def early(records, teacher, feature_key="features"):
    x = np.array([r[feature_key] for r in records])
    if feature_key == "features":
        x[:, 9] = 0.  # The archived correction did not learn blue interactions.
    mean, scale = x.mean(0), x.std(0).clip(.35)
    contexts = (x-mean)/scale
    rows = []
    for context, record in zip(contexts, records):
        ids = np.unique(record["arms"][teacher])
        a = design(context, np.asarray(record["points"])[ids])
        y = np.array([[r["success"], r["retained"], r["steps"]/620]
                      for r in (record["results"][i] for i in ids)])
        rows.append(((a-a.mean(0))/np.sqrt(len(ids)), (y-y.mean(0))/np.sqrt(len(ids)), record["seed"]))
    weights = []
    seeds = sorted(set(r["seed"] for r in records))
    for k in range(4):
        exclude = set(seeds[k::4])
        part = [(a, b) for a, b, seed in rows if seed not in exclude]
        a, b = (np.concatenate(t) for t in zip(*part))
        weights.append(np.linalg.solve(a.T@a + .2*len(part)*np.eye(a.shape[1]), a.T@b))
    return dict(mean=mean, scale=scale, weights=np.asarray(weights))


def late(records, teacher):
    observations = np.array([r["context"] for r in records])
    mean, scale = observations.mean(0), observations.std(0).clip(.15)
    gram, cross = [], []
    for context, r in zip((observations-mean)/scale, records):
        results = [r["results"][i] for i in dict.fromkeys(r["arms"][teacher])]
        design_matrix = design(context, np.array([u["delta"] for u in results]))
        utility = np.array([u["utility"] for u in results])
        a, b = design_matrix-design_matrix.mean(0), utility-utility.mean()
        gram.append(a.T@a / len(results))
        cross.append(a.T@b / len(results))
    weights = []
    boot = np.random.default_rng(51308).integers(len(records), size=(24, len(records)))
    for sample in boot:
        cov = np.asarray(gram)[sample].sum(0)
        target = np.asarray(cross)[sample].sum(0)
        weights.append(np.linalg.solve(cov + 2*np.eye(len(cov)), target))
    directions = np.vstack((np.zeros(4), np.eye(4), -np.eye(4),
                            np.random.default_rng(810911).uniform(-1., 1., (48, 4))))
    return dict(mean=mean, scale=scale, weights=np.array(weights), directions=directions, threshold=.10)


def order_score():
    """Fit within-layout order differences under nominal and perturbed landings."""
    with np.load(DATA / "orders.npz", allow_pickle=False) as data:
        training_only(data["seeds"].tolist(), 64)
        inventory, outcome = data["inventory"], data["outcomes"].astype(float)
        if list(data["conditions"]) != ["physical", "right", "left", "up", "down"]:
            raise ValueError("Expected nominal and four perturbed support conditions")
    orders = list(permutations(range(4)))
    x = np.stack([order_features([(int(w), int(h), COLORS[int(c)]) for w, h, c in row], orders)
                  for row in inventory])
    y = 4 * outcome[0] + outcome[1:].sum(axis=0)
    x = (x - x.mean(1, keepdims=True)).reshape(-1, 43)
    y = (y - y.mean(1, keepdims=True)).ravel()
    scale = np.maximum(x.std(0), .30)
    x /= scale
    return np.linalg.solve(x.T @ x + .1 * len(y) * np.eye(x.shape[1]), x.T @ y) / scale / 8


def main():
    trials = records("branches")
    training_only(trials["layouts"], 24)
    if trials["fitting"] != trials["layouts"][:16]:
        raise ValueError("Unexpected motion training split")
    starts = [r for r in trials["rows"] if "skipped" not in r and r["seed"] in trials["fitting"]]
    fourth = records("fourth")
    training_only([r["seed"] for r in fourth], 64)
    fourth = [r["search"] for r in fourth if "search" in r]
    if (len(starts), len(fourth)) != (65, 60):
        raise ValueError("Unexpected number of physical starts")
    for teacher in ("empso", "random"):
        dest = OUT / teacher
        dest.mkdir(exist_ok=True, parents=True)
        np.savez(dest / "motion-profile.npz", **profile(starts, teacher))
        np.savez_compressed(dest / f"{teacher}-early.npz", mode="early", **early(starts, teacher))
        np.savez_compressed(dest / f"{teacher}-high.npz", **late(fourth, teacher))
    np.save(OUT / "order-robust.npy", order_score())
    print("Fitted teacher-specific models and the shared opening score in", OUT)


if __name__ == "__main__":
    main()
