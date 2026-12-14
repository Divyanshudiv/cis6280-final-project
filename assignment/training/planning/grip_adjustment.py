"""A fixed five-angle correction for late pickups of visually wide boxes."""

import numpy as np

from assignment.training.planning.fourth_recovery import FourthRecoveryGuide

RADIUS = np.array([0.080, 0.200, 0.120, 0.200, 0.200])


def flex(guide, delta):
    """Add flexion in radians, keeping all joints in their calibrated limits."""
    angles = guide.closed.copy()
    for j, name in enumerate(guide.joint_names):
        if name == "right_thumb_CMC_FE":
            angles[j] += delta[0]
        elif name == "right_thumb_IP":
            angles[j] += delta[1]
        elif "thumb" not in name:
            for k, ending in enumerate(("_MCP_FE", "_PIP", "_DIP"), 2):
                if name.endswith(ending):
                    angles[j] += delta[k]
    return np.clip(angles, guide.low[3:], guide.high[3:])


class GripAdjustmentGuide(FourthRecoveryGuide):
    def __init__(self, delta):
        self.delta = np.asarray(delta, dtype=float)
        if (self.delta.shape != RADIUS.shape or not np.all(np.isfinite(self.delta))
                or np.any(np.abs(self.delta) > RADIUS)):
            raise ValueError("Grip offsets must be five bounded joint angles")
        super().__init__("timed")

    def apply(self, values):
        super().apply(values)
        width = float(self.boxes[self.index].size[0])
        if len(self.placed) >= 2 and width >= 0.059 and self.step_count <= 1575:
            self.closed = flex(self, self.delta)
            self.log("grip_adjustment", self.index, level=len(self.placed), width=width)
