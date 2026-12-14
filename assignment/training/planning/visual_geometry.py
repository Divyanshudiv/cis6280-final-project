"""RGB-only cuboid geometry for the assignment's two calibrated static cameras.

No simulator imports, scene seed, object state, contacts or proprioception.
Dimensions and camera calibration are static documented task/robot metadata.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares

CAMERA_POS = np.array([[0.48, -0.65, 0.58], [-0.50, -0.55, 0.52]])
CAMERA_AXES = np.array([[0.804, 0.594, 0.0, -0.330, 0.447, 0.831], [0.740, -0.673, 0.0, 0.363, 0.399, 0.842]])
SIGNS = np.array(list(product((-1.0, 1.0), repeat=3)))
COLORS = ("blue", "orange", "purple")
INITIAL_SLOTS = np.array([[-0.17, -0.15], [-0.17, 0.15], [-0.34, -0.15], [-0.34, 0.15]])


class StereoCalibration:
    def __init__(self, resolution=128):
        self.resolution = resolution
        self.focal = 0.5 * resolution / np.tan(np.deg2rad(58.0) / 2)
        self.center = (resolution - 1) / 2
        self.rotations = []
        for axes in CAMERA_AXES:
            x = axes[:3] / np.linalg.norm(axes[:3])
            y = axes[3:] - x * (axes[3:] @ x)
            y /= np.linalg.norm(y)
            self.rotations.append(np.stack([x, y, np.cross(x, y)], axis=1))
        self.rotations = np.asarray(self.rotations)

    def project(self, points, view):
        xyz = (np.asarray(points) - CAMERA_POS[view]) @ self.rotations[view]
        depth = -xyz[..., 2]
        return self.center + self.focal * np.stack([xyz[..., 0], -xyz[..., 1]], axis=-1) / depth[..., None]

    def bbox(self, position, size, view):
        xy = self.project(np.asarray(position) + SIGNS * np.asarray(size) / 2, view)
        return np.r_[xy.min(0), xy.max(0)]

    def plane(self, pixel, z, view):
        uv = (np.asarray(pixel) - self.center) / self.focal
        direction = self.rotations[view] @ np.array([uv[0], -uv[1], -1.0])
        return CAMERA_POS[view] + direction * ((z - CAMERA_POS[view, 2]) / direction[2])


def color_masks(image):
    rgb = np.asarray(image, dtype=float)
    r, g, b = np.moveaxis(rgb, -1, 0)
    return {
        "blue": (b > 85) & (b > 1.24 * g) & (g > 1.5 * r),
        "orange": (r > 85) & (r > 1.45 * g) & (g > 1.4 * b),
        "purple": (b > 80) & (b > 1.10 * r) & (r > 1.35 * g),
    }


def components(mask):
    labels, _n = ndimage.label(mask)
    out = []
    for i, sl in enumerate(ndimage.find_objects(labels), 1):
        if sl is None:
            continue
        ys, xs = sl
        count = int((labels[sl] == i).sum())
        if 5 <= count <= 600 and xs.stop - xs.start >= 2 and ys.stop - ys.start >= 2:
            out.append(
                {
                    "box": np.array([xs.start - 0.5, ys.start - 0.5, xs.stop - 0.5, ys.stop - 0.5]),
                    "pixels": count,
                    "label": i,
                }
            )
    return out


@dataclass
class VisualBox:
    color: str
    position: np.ndarray
    size: np.ndarray
    fit_error: float
    observed: bool = True


class BoxPerception:
    def __init__(self, resolution=128):
        self.camera = StereoCalibration(resolution)

    def masks(self, frame):
        n = self.camera.resolution
        return [color_masks(frame[:, i * n : (i + 1) * n]) for i in range(2)]

    def initial_components(self, mask, view):
        return components(mask)

    def initialize(self, frame):
        masks = self.masks(frame)
        candidates = []
        for color in COLORS:
            parts = [self.initial_components(m[color], v) for v, m in enumerate(masks)]
            for i, a in enumerate(parts[0]):
                for j, b in enumerate(parts[1]):
                    observed = np.stack([a["box"], b["box"]])
                    for width, height in product((0.050, 0.055, 0.060), (0.055, 0.085)):
                        size = np.array([width, width, height])
                        starts = [
                            self.camera.plane((r[:2] + r[2:]) / 2, height / 2, v)[:2]
                            for v, r in enumerate(observed)
                        ]
                        if np.linalg.norm(starts[0] - starts[1]) > 0.08:
                            continue
                        start = np.mean(starts, axis=0)
                        slot = int(np.linalg.norm(INITIAL_SLOTS - start, axis=1).argmin())
                        low, high = INITIAL_SLOTS[slot] - 0.006, INITIAL_SLOTS[slot] + 0.006
                        start = np.clip(start, low + 1e-8, high - 1e-8)

                        def residual(xy, height=height, size=size, observed=observed):
                            pos = np.r_[xy, height / 2]
                            return (
                                np.stack([self.camera.bbox(pos, size, v) for v in range(2)]) - observed
                            ).ravel()

                        fit = least_squares(
                            residual, start, bounds=(low, high), max_nfev=20, loss="soft_l1", f_scale=0.5
                        )
                        error = float(np.sqrt(2 * fit.cost / 8))
                        if error < 2.0:
                            candidates.append((slot, error, color, i, j, np.r_[fit.x, height / 2], size))
        # The documented inventory has two short/two tall boxes, and contains
        # each of the three widths plus one repeated width. These are common
        # task priors; no seed-specific dimensions or positions are read.
        groups = [[c for c in candidates if c[0] == slot] for slot in range(4)]
        best = None
        for proposal in product(*groups):
            if sum(c[6][2] == 0.055 for c in proposal) != 2:
                continue
            if len({c[6][0] for c in proposal}) != 3:
                continue
            ids = [(c[2], v, c[3 + v]) for c in proposal for v in range(2)]
            if len(set(ids)) != 8:
                continue
            score = sum(c[1] ** 2 for c in proposal)
            if best is None or score < best[0]:
                best = (score, proposal)
        if best is None:
            return []
        return [VisualBox(c[2], c[5], c[6], c[1]) for c in best[1]]

    def track(self, frame, box, predicted=None):
        camera = self.camera
        masks = self.masks(frame)
        initial = box.position.copy() if predicted is None else np.asarray(predicted).copy()
        observed = []
        for v in range(2):
            expected = camera.bbox(initial, box.size, v)
            bounds = np.clip(
                np.r_[np.floor(expected[:2] - 6), np.ceil(expected[2:] + 6)], 0, camera.resolution - 1
            ).astype(int)
            l, t, r, b = bounds
            mask = masks[v][box.color].copy()
            mask[:t] = False
            mask[b + 1 :] = False
            mask[:, :l] = False
            mask[:, r + 1 :] = False
            parts = components(mask)
            if not parts:
                observed.append(None)
                continue
            target = min(
                parts,
                key=lambda p: np.linalg.norm(
                    (p["box"][:2] + p["box"][2:]) / 2 - (expected[:2] + expected[2:]) / 2
                ),
            )
            observed.append(target["box"])
        if any(x is None for x in observed):
            return VisualBox(box.color, initial, box.size, 99.0, False)
        expected = np.stack([camera.bbox(initial, box.size, v) for v in range(2)])
        observed = np.asarray(observed)
        # Fingers can hide the upper silhouette. Lower image edges and broad
        # horizontal edges are more reliable while the grasp surrounds a box.
        visible_ratio = (observed[:, 2] - observed[:, 0]) / np.maximum(expected[:, 2] - expected[:, 0], 1.0)
        weights = np.ones((2, 4))
        weights[:, 1] = np.where(observed[:, 1] > expected[:, 1] + 1.5, 0.15, 1.0)
        weights[:, [0, 2]] = np.where(visible_ratio[:, None] < 0.7, 0.2, 1.0)

        def residual(position):
            predicted_boxes = np.stack([camera.bbox(position, box.size, v) for v in range(2)])
            prior = (position - initial) * 15.0
            return np.r_[((predicted_boxes - observed) * weights).ravel(), prior]

        # A command-integrated wrist pose plus the grasp offset can lie outside
        # the tracking volume. Constrain the solver start while preserving the
        # original image windows and position prior in the residual.
        bounds = ([-0.5, -0.5, 0.005], [0.4, 0.5, 0.65])
        start = np.clip(initial, *bounds)
        fit = least_squares(residual, start, bounds=bounds, max_nfev=18)
        error = float(np.sqrt(np.mean(fit.fun[:8] ** 2)))
        return VisualBox(box.color, fit.x, box.size, error, error < 2.0)

    def at_height(self, frame, box, predicted):
        """Placement inspection with known layer height; tolerate one hidden view."""
        predicted = np.asarray(predicted)
        masks = self.masks(frame)
        observations = []
        for view in range(2):
            expected = self.camera.bbox(predicted, box.size, view)
            bounds = np.clip(np.r_[np.floor(expected[:2] - 6), np.ceil(expected[2:] + 6)], 0, 127).astype(int)
            left, top, right, bottom = bounds
            mask = masks[view][box.color].copy()
            mask[:top] = False
            mask[bottom + 1 :] = False
            mask[:, :left] = False
            mask[:, right + 1 :] = False
            parts = components(mask)
            if parts:
                target = min(
                    parts,
                    key=lambda p: np.linalg.norm(
                        (p["box"][:2] + p["box"][2:] - expected[:2] - expected[2:]) / 2
                    ),
                )
                observations.append((view, target["box"]))
        if not observations:
            return VisualBox(box.color, predicted.copy(), box.size, 99.0, False)

        def residual(xy):
            pos = np.r_[xy, predicted[2]]
            return np.concatenate([self.camera.bbox(pos, box.size, v) - bounds for v, bounds in observations])

        fit = least_squares(
            residual,
            predicted[:2],
            bounds=(predicted[:2] - 0.06, predicted[:2] + 0.06),
            loss="soft_l1",
            f_scale=0.75,
            max_nfev=20,
        )
        error = float(np.sqrt(2 * fit.cost / len(fit.fun)))
        return VisualBox(box.color, np.r_[fit.x, predicted[2]], box.size, error, error < 2.0)


class AdaptiveBoxPerception(BoxPerception):
    """Retry a failed stereo fit with a narrower color mask and separated silhouettes."""

    strict_purple = False
    separate_slots = False

    def masks(self, frame):
        views = super().masks(frame)
        if self.strict_purple:
            n = self.camera.resolution
            for view, masks in enumerate(views):
                image = frame[:, view * n : (view + 1) * n]
                # Purple objects have lower green-to-blue ratios than the tabletop.
                masks["purple"] &= image[..., 1] < 0.48 * image[..., 2]
        return views

    def initial_components(self, mask, view):
        if not self.separate_slots:
            return components(mask)
        # Two same-color boxes can touch in one projection. Partition pixels
        # only at reset, when the four possible source slots are known.
        centers = self.camera.project(np.column_stack((INITIAL_SLOTS, np.full(4, 0.035))), view)
        y, x = np.nonzero(mask)
        distances = np.column_stack((x, y))[:, None, :] - centers
        nearest = np.square(distances).sum(axis=2).argmin(axis=1)
        parts = []
        for slot in range(len(centers)):
            group = np.zeros_like(mask)
            keep = nearest == slot
            group[y[keep], x[keep]] = True
            parts.extend(components(group))
        return parts

    def initialize(self, frame):
        self.strict_purple = False
        self.separate_slots = False
        boxes = super().initialize(frame)
        if len(boxes) == 4:
            return boxes
        self.strict_purple = True
        boxes = super().initialize(frame)
        if len(boxes) == 4:
            return boxes
        self.separate_slots = True
        return super().initialize(frame)
