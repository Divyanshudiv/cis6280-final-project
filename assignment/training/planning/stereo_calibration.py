"""Predict cuboid dimensions and centers once from two small RGB patches per reset slot."""

from itertools import product
from pathlib import Path

import numpy as np

from assignment.training.planning.visual_geometry import (
    AdaptiveBoxPerception, COLORS, INITIAL_SLOTS, StereoCalibration, VisualBox,
)


def inventory(n, unique, small=None):
    return np.asarray([p for p in product(range(n), repeat=4)
                       if len(set(p)) == unique and (small is None or p.count(0) == small)])


WIDTHS = inventory(3, 3) - 1
HEIGHTS = inventory(2, 2, 2) * 2 - 1


def patches():
    """Coordinates of two 25x25 patches per slot, common to all layouts."""
    camera = StereoCalibration()
    centers = np.column_stack([INITIAL_SLOTS, np.full(4, 0.035)])
    points = np.stack([camera.project(centers, v) for v in (0, 1)], axis=1)
    y, x = np.mgrid[-12:13, -12:13]
    pixels = np.rint(points).astype(int)[:, :, None, :] + np.column_stack((x.ravel(), y.ravel()))
    pixels = pixels.clip(0, camera.resolution - 1)
    pixels[:, 1, :, 0] += camera.resolution
    return pixels[..., 1], pixels[..., 0]


Y, X = patches()
CENTER = np.flatnonzero(np.square(np.mgrid[-12:13, -12:13]).sum(0).ravel() <= 4)


def features(frames, representation):
    """Color votes at each center and a soft silhouette for both cameras."""
    rgb = np.asarray(frames)[:, Y, X].astype(np.float32)
    r, g, b = np.moveaxis(rgb, -1, 0)
    responses = np.stack((np.minimum(g - r, b - r),
                          np.minimum(r - g, r - b),
                          np.minimum(r - g, b - g)), axis=-1)
    votes = responses[:, :, :, CENTER].mean(axis=(2, 3))
    colors = votes.argmax(-1)
    strength = np.take_along_axis(responses, colors[:, :, None, None, None], axis=-1)[..., 0]
    if representation == "binary":
        signal = (strength > 37).astype(np.float32)
    elif representation == "soft":
        signal = ((strength - 12) / 65).clip(0, 1)
    elif representation == "ratio":
        signal = ((strength - 8) / (rgb.max(axis=-1) * 0.49 + 1)).clip(0, 1)
    elif representation == "rgb":
        signal = rgb / 255
    else:
        raise ValueError(f"Unknown patch representation: {representation}")
    return signal.reshape(len(frames), 4, -1), colors, votes.max(axis=-1)


def assign(values, choices):
    costs = np.square(values[:, None] - choices).sum(-1)
    return choices[costs.argmin(axis=1)]


def decode(raw):
    width = 55 + 5 * assign(raw[:, :, 0], WIDTHS)
    height = 70 + 15 * assign(raw[:, :, 1], HEIGHTS)
    xy = INITIAL_SLOTS + 0.006 * raw[:, :, 2:4].clip(-1, 1)
    return width, height, xy


class ResetEstimator:
    def __init__(self, path):
        if path == "stereo-v1":
            path = Path(__file__).resolve().parents[3] / "docs/contact_planner/evaluation/stereo.npz"
        with np.load(path, allow_pickle=False) as f:
            self.representation = str(f["representation"])
            self.weights = f["weights"]
            self.bias = f["bias"]

    def predict(self, frames):
        patches, color, confidence = features(frames, self.representation)
        raw = np.einsum("bsf,sfd->bsd", patches, self.weights) + self.bias
        return dict(raw=raw, color=color, confidence=confidence)


class CalibratedBoxPerception(AdaptiveBoxPerception):
    """Use the supervised fit only at the beginning of an episode."""

    def __init__(self, model, anchor=False):
        super().__init__()
        self.model = ResetEstimator(model)
        self.anchor = anchor
        self.start_episode()

    def start_episode(self):
        self.initial_frame = True
        self.used_regression = False

    def initialize(self, frame):
        if not self.initial_frame:
            return super().initialize(frame)
        self.initial_frame = False
        self.strict_purple = self.separate_slots = False
        result = self.model.predict(frame[None])
        colors = result["color"][0]
        raw = result["raw"]
        if (result["confidence"].min() < 25 or len(set(colors)) != 3 or
                not np.isfinite(raw).all() or np.max(np.abs(raw)) > 2.0):
            return super().initialize(frame)
        width, height, xy = decode(raw)
        self.used_regression = True
        boxes = []
        for i, color in enumerate(colors):
            size = np.array([width[0, i], width[0, i], height[0, i]], dtype=float) / 1000
            box = VisualBox(COLORS[color], np.r_[xy[0, i], size[2] / 2], size, 0.0)
            if self.anchor:
                box.reset_xy = xy[0, i].copy()
            boxes.append(box)
        return boxes
