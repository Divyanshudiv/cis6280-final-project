"""Optional phase features recorded by the offline motion teacher."""
import numpy as np
from assignment.training.planning.motion_profile import features


PHASES = (
    "clear",
    "approach",
    "descend",
    "close",
    "lift",
    "transport",
    "lower",
    "release",
    "retreat",
    "inspect",
    "settle",
    "failed",
)


def option_features(guide):
    phase = np.array([guide.phase == key for key in PHASES], dtype=float)
    g = guide.targets[:3]
    box = guide.boxes[guide.index]
    source = guide.source
    target = np.r_[guide.goal, guide.stack_height + box.size[2] / 2]
    held = guide.holding_offset if guide.holding_offset is not None else guide.offset
    span = guide.closed - guide.open
    closure = (guide.targets[3:] - guide.open) @ span / max(span @ span, 1e-6)
    # All inputs are calculated from the observed scene, static calibration or commands.
    geometry = np.r_[
        features(guide),
        (g + guide.offset - source) / 0.20,
        (g + held - target) / 0.20,
        guide.clearance / 0.25,
        guide.age / 70,
        np.clip(closure, -0.2, 1.2),
        (guide.holding_offset is not None),
        guide.step_count / 1795,
    ]
    # The same error vector calls for different actions while approaching, lifting and lowering.
    return np.r_[geometry, phase, (phase[:, None] * geometry[None]).ravel()]
