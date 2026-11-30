"""Run the calibrated RGB pick-and-place guide directly on the robot."""
import numpy as np

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.planning.contact_guide import ACTION_SCALE, ContactGuide


class VisualServoAgent(ContactGuide):
    """Deterministic two-camera controller with a five-action feedback interval."""

    def step(self, frame):
        self.decide(frame)
        block = np.zeros((STRIDE, RAW_ACTION_DIM), dtype=np.float32)
        if self.targets is None:
            self.step_count += STRIDE
            return block

        for command in block:
            desired, limits = self.desired()
            delta = np.clip(desired - self.targets, -limits, limits)
            command[:] = np.clip(delta / ACTION_SCALE, -1, 1)
            self.targets = np.clip(self.targets + command * ACTION_SCALE, self.low, self.high)
            self.age += 1
            self.step_count += 1
        return block
