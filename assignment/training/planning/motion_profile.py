"""Condition MCTS's action prefixes on a distilled option-level motion profile."""

import numpy as np

from assignment.training.planning.contact_guide import ContactGuide

PARAMETERS = (
    "grasp_x",
    "grasp_y",
    "grasp_z",
    "clearance",
    "empty_speed",
    "carry_speed",
    "descent_speed",
    "landing_z",
    "inspection",
    "landing_tracking",
)


def features(guide):
    box = guide.boxes[guide.index]
    return np.r_[
        box.size[0] / 0.01 - 5.5,
        box.size[2] / 0.03 - 1.5,
        guide.stack_height / 0.12,
        (guide.source[:2] - guide.goal) / 0.25,
        (guide.targets[:2] - guide.source[:2]) / 0.25,
        guide.tries[guide.index] - 1,
        box.color == "purple",
        box.color == "blue",
        len(guide.placed) / 3,
    ]


class MotionGuide(ContactGuide):
    def apply(self, values):
        v = np.asarray(values, dtype=float)
        if v.shape != (len(PARAMETERS),) or not np.isfinite(v).all() or np.max(np.abs(v)) > 1.000001:
            raise ValueError("Invalid option motion profile")
        self.motion = v
        self.offset = self.offset + np.array([0.006, 0.006, 0.010]) * v[:3]
        self.clearance = max(
            self.stack_height + self.boxes[self.index].size[2] + 0.025, self.clearance + 0.043 * v[3]
        )
        self.empty_travel_scale = 2.2 ** v[4]
        self.carry_speed = 2.0 ** v[5]

    def inspection_target(self):
        position = super().inspection_target()
        # Move the wrist away from the tower far enough to see the released box.
        position[:2] += 0.70 * max(0.0, self.motion[8]) * (self.goal - (position[:2] + self.offset[:2]))
        return position

    def landing_height(self):
        return super().landing_height() + 0.009 * self.motion[7]

    def desired(self):
        desired, limits = super().desired()
        if self.phase in ("lower", "descend"):
            limits[2] *= 1.85 ** self.motion[6]
        if self.phase == "lower" and self.last_observation.observed:
            blend = max(0.0, self.motion[9])
            tracked = self.targets[:2] + 0.20 * (self.goal - self.last_observation.position[:2])
            desired[:2] += blend * np.clip(tracked - desired[:2], -0.012, 0.012)
        return desired, limits


class ProfileStudent:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as f:
            self.global_profile = f["center"]
            self.weights = f["weights"]
            self.mean = f["mean"]
            self.scale = f["scale"]

    def __call__(self, guide):
        x = (features(guide) - self.mean) / self.scale
        return np.clip(self.global_profile + x @ self.weights, -1.0, 1.0)


def option_features(scene, actions):
    actions = np.asarray(actions)
    left, right = np.triu_indices(actions.shape[1])
    crosses = (scene[:, None] * actions[:, None, :]).reshape(len(actions), -1)
    return np.column_stack((actions, actions[:, left] * actions[:, right], crosses))


class OptionOutcomeModel:
    """Predict relative placement, retention and duration for bounded changes to a motion profile."""

    def __init__(self, path):
        with np.load(path) as bundle:
            self.mean = bundle["mean"]
            self.scale = bundle["scale"]
            self.weights = bundle["weights"]
            self.mode = str(bundle["mode"]) if "mode" in bundle else "full"
        if self.mode not in ("full", "early", "transit", "fixed-transit"):
            raise ValueError(f"Unknown option refinement mode {self.mode}")
        rng = np.random.default_rng(782431)
        self.directions = np.vstack((np.zeros(10), np.eye(10), -np.eye(10), rng.uniform(-1, 1, (60, 10))))

    def refine(self, scene, base):
        if self.mode == "early" and scene[-1] >= 1:
            return base, 0.0
        if self.mode in ("transit", "fixed-transit"):
            offsets = np.array([(i, j) for i in (0.0, 0.175, 0.35) for j in (0.0, 0.175, 0.35)])
            points = np.tile(base, (len(offsets), 1))
            points[:, 4:6] = (points[:, 4:6] + offsets).clip(-1, 1)
            if self.mode == "fixed-transit":
                return points[-1], 0.0
        else:
            points = (base + 0.35 * self.directions).clip(-1, 1)
        matrix = option_features((np.asarray(scene) - self.mean) / self.scale, points)
        pred = (matrix - matrix[:1]) @ self.weights
        if self.mode == "transit":
            # Every fitted model must predict a time saving. Preserve mean placement and retention.
            time_saved = (-pred[:, :, 2]).min(0)
            admissible = (pred[:, :, :2].mean(0) >= 0).all(1)
            choice = int(np.where(admissible, time_saved, -np.inf).argmax())
            return points[choice], float(time_saved[choice])
        utility = pred[:, :, 0] + 0.3 * pred[:, :, 1] - 0.15 * pred[:, :, 2]
        lower = utility.mean(0) - utility.std(0)
        choice = int(lower.argmax())
        return points[choice if lower[choice] >= 0.025 else 0], float(lower[choice])
