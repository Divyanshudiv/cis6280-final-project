"""Select a bounded fourth-placement motion using RGB guide observations."""

import numpy as np

from assignment.training.planning.motion_profile import features, option_features

DIMS = [2, 5, 6, 7]
RADIUS = 0.65


def context(guide):
    # Include elapsed controls and the RGB-estimated top box's displacement from the fixed goal.
    top = guide.boxes[guide.placed[-1]]
    return np.r_[
        features(guide)[:-1],
        guide.step_count / 1795,
        (guide.goal - np.array([0.16, 0.0])) / 0.04,
        top.size[:1] / 0.06,
    ]


def profiles(base, directions):
    directions = np.asarray(directions, dtype=float)
    base = np.asarray(base, dtype=float)
    points = np.tile(base, (len(directions), 1))
    points[:, DIMS] = np.clip(base[DIMS] + RADIUS * directions, -1, 1)
    return points


class FourthProfile:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as archive:
            self.mean, self.scale = archive["mean"], archive["scale"]
            self.weights, self.threshold = (
                archive["weights"],
                float(archive["threshold"]),
            )
            self.directions = archive["directions"]

    def __call__(self, guide, base):
        points = profiles(base, self.directions)
        delta = (points[:, DIMS] - base[DIMS]) / RADIUS
        matrix = option_features((context(guide) - self.mean) / self.scale, delta)
        scores = matrix @ self.weights.T
        lower = scores.mean(1) - scores.std(1)
        best = int(lower.argmax())
        return points[best] if lower[best] >= self.threshold else base
