"""Predict the peak-count difference between two opening box choices."""
import json
from pathlib import Path

import numpy as np


FEATURES = ("bias", "tree_value_delta", "width_delta_cm", "height_delta_cm",
            "wrist_travel_delta_dm", "purple_delta")


def candidate_pair(guide, boxes, means, incumbent):
    """Compare the incumbent with the highest tree value among the other boxes."""
    alternative = max((j for j, i in enumerate(boxes) if i != incumbent), key=means.__getitem__)
    challenger = boxes[alternative]

    def attributes(i):
        box = guide.boxes[i]
        grasp_xy = box.position[:2] - guide.profile(box)[0][:2]
        travel = np.linalg.norm(grasp_xy - guide.targets[:2])
        return np.array([means[boxes.index(i)], 100 * box.size[0], 100 * box.size[2],
                         10 * travel, float(box.color == "purple")])

    return challenger, np.r_[1., attributes(challenger) - attributes(incumbent)]


def load_ranker(path):
    data = json.loads(Path(path).read_text())
    weights = np.asarray(data["weights"], dtype=float)
    if tuple(data["features"]) != FEATURES or weights.shape != (len(FEATURES),) or not np.isfinite(weights).all():
        raise ValueError(f"Invalid first-box ranker in {path}")
    return weights
