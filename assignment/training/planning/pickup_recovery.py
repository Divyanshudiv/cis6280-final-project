"""Try a grasp again when both views still see the box on the table during lift."""

import numpy as np

from assignment.training.planning.fourth_recovery import FourthRecoveryGuide


class PickupRecoveryGuide(FourthRecoveryGuide):
    def __init__(self, include_third=False, check_carry=False, retry_limit=1):
        self.minimum_placed = 2 if include_third else 3
        self.check_carry = check_carry
        self.retry_limit = retry_limit
        super().__init__("timed")

    def reset(self):
        super().reset()
        self.previous_floor = None
        self.retries = {}

    def decide(self, frame):
        was_lifting = self.phase == "lift"
        carrying = self.check_carry and self.phase == "transport" and self.age >= 10
        super().decide(frame)
        if self.retries.get(self.index, 0) >= self.retry_limit:
            self.previous_floor = None
            return
        if carrying and self.phase in ("transport", "lower") and len(self.placed) == 3:
            self._check_table(frame, "dropped_in_transit", 0.18)
            return
        if not was_lifting or self.phase not in ("lift", "failed"):
            self.previous_floor = None
            return
        if len(self.placed) < self.minimum_placed:
            return

        # Wait until the commanded grasp center has risen clear of the source.
        # Veto the retry if the tracker sees the target moving with the fingers.
        height = self.targets[2] + self.offset[2] - self.source[2]
        seen = self.last_observation
        if height < 0.115 or (seen.observed and seen.position[2] > self.source[2] + 0.055):
            self.previous_floor = None
            return
        self._check_table(frame, "missed_lift", 0.08)

    def _check_table(self, frame, event, radius):
        floor = self.floor_location(frame, self.index)
        if floor is None or np.linalg.norm(floor[:2] - self.source[:2]) > radius:
            self.previous_floor = None
            return
        previous = self.previous_floor
        self.previous_floor = floor
        if previous is None or np.linalg.norm(previous[:2] - floor[:2]) > 0.012:
            return

        # Re-enter the normal option selection, including MCTS and motion fitting.
        # The hand can open above the source without inspecting the tower first.
        position = (previous + floor) / 2
        self.boxes[self.index].position = position
        self.retries[self.index] = self.retries.get(self.index, 0) + 1
        height = self.targets[2] + self.offset[2] - self.source[2]
        self.log(event, self.index, position=position.tolist(), height=float(height))
        self.transition("select", visual_placed=False, reason="still_on_table")
        self.previous_floor = None
