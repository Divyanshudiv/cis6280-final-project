"""RGB-guided recovery for blocked third placements and last-box pickups."""

import numpy as np

from assignment.training.planning.motion_profile import MotionGuide
from assignment.training.planning.visual_geometry import components


class FourthRecoveryGuide(MotionGuide):
    def __init__(self, mode):
        if mode not in ("access", "recognition", "combined", "timed"):
            raise ValueError(f"Unknown fourth-attempt recovery mode {mode}")
        self.access = mode in ("access", "combined", "timed")
        self.recognition = mode in ("recognition", "combined", "timed")
        self.timed = mode == "timed"
        super().__init__()

    def reset(self):
        super().reset()
        self.reopened = set()
        self.defer_step, self.deferred_box = -1, None
        self.top_estimates = []
        self.review_index = None
        self.recovery_events = []

    def log(self, kind, idx, **evidence):
        self.recovery_events.append(
            dict(step=self.step_count, kind=kind, box=idx, **evidence)
        )

    def available_boxes(self):
        choices = super().available_boxes()
        if self.step_count == self.defer_step and len(choices) > 1:
            choices = [i for i in choices if i != self.deferred_box]
        return choices

    def floor_location(self, frame, idx):
        """Match same-color components independently seen at table height by both cameras."""
        box = self.boxes[idx]
        camera = self.perception.camera
        pairs = []
        for view, mask in enumerate(self.perception.masks(frame)):
            items = []
            for part in components(mask[box.color]):
                bounds = part["box"]
                center = (bounds[:2] + bounds[2:]) / 2
                position = camera.plane(center, box.size[2] / 2, view)
                if np.linalg.norm(position[:2] - self.goal) < 0.085:
                    continue
                items.append((position, bounds))
            pairs.append(items)
        best, location = np.inf, None
        for first, left in pairs[0]:
            for second, right in pairs[1]:
                if np.linalg.norm(first[:2] - second[:2]) > 0.030:
                    continue
                pos = (first + second) / 2
                error = np.sqrt(
                    np.mean(
                        np.square(
                            [
                                camera.bbox(pos, box.size, 0) - left,
                                camera.bbox(pos, box.size, 1) - right,
                            ]
                        )
                    )
                )
                distance = np.linalg.norm(pos[:2] - box.position[:2])
                # An unplaced sibling of the same color can occupy another initial slot.
                ambiguous = any(
                    j != idx
                    and j not in self.placed
                    and b.color == box.color
                    and np.linalg.norm(pos[:2] - b.position[:2]) + 0.03 < distance
                    for j, b in enumerate(self.boxes)
                )
                cost = error + 4 * distance
                if not ambiguous and error <= 2.8 and cost < best:
                    best, location = cost, pos
        return location

    def _prepare_selection(self, frame):
        available = super().available_boxes()
        last = self.events[-1]
        if (
            len(self.placed) == 2
            and len(available) == 2
            and last.get("visual_placed") is False
        ):
            idx = self.index
            others = [i for i in available if i != idx and not self.tries.get(i, 0)]
            if (
                idx in available
                and self.tries[idx] == 1
                and others
                and self.floor_location(frame, others[0]) is not None
            ):
                self.defer_step, self.deferred_box = self.step_count, idx
                self.log("defer_retry", idx, alternate=others[0])
        if not available:
            for idx in dict.fromkeys(self.failed):
                if idx in self.placed or idx in self.reopened:
                    continue
                pos = self.floor_location(frame, idx)
                if pos is not None:
                    self.reopened.add(idx)
                    self.failed = [j for j in self.failed if j != idx]
                    self.boxes[idx].position = pos
                    self.log("reopen", idx, position=pos.tolist())
                    return
        if len(self.placed) == 3 and len(available) == 1:
            idx = available[0]
            if self.tries.get(idx, 0):
                pos = self.floor_location(frame, idx)
                if (
                    pos is not None
                    and np.linalg.norm(self.boxes[idx].position[:2] - pos[:2]) > 0.012
                ):
                    self.boxes[idx].position = pos
                    self.log("relocate", idx, position=pos.tolist())

    def decide(self, frame):
        if self.phase == "select":
            self.top_estimates.clear()
            if self.access and len(self.placed) >= 2:
                self._prepare_selection(frame)
        super().decide(frame)

    def needs_review(self):
        if not self.recognition or len(self.placed) != 2:
            return False
        rejected = (
            self.phase == "select" and self.events[-1].get("visual_placed") is False
        )
        return self.phase in ("inspect", "settle") or rejected

    def _top_center(self, frame):
        box = self.boxes[self.index]
        camera = self.perception.camera
        axis = np.arange(-0.036, 0.037, 0.012)
        x, y = np.meshgrid(axis, axis)
        centers = np.column_stack((x.ravel(), y.ravel())) + self.goal
        inner = (
            np.array([(i, j) for i in (-0.22, 0, 0.22) for j in (-0.22, 0, 0.22)])
            * box.size[:2]
        )
        xy = centers[:, None, :] + inner
        xyz = np.zeros((*xy.shape[:2], 3))
        xyz[:, :, :2] = xy
        xyz[:, :, 2] = self.stack_height + box.size[2] - 0.004
        views = []
        for v, masks in enumerate(self.perception.masks(frame)):
            pixels = (
                np.rint(camera.project(xyz, v))
                .astype(int)
                .clip(0, camera.resolution - 1)
            )
            views.append(masks[box.color][pixels[..., 1], pixels[..., 0]].sum(1))
        votes = np.minimum(*views)
        best = np.argmax(votes - 12 * np.linalg.norm(centers - self.goal, axis=1))
        return centers[best] if votes[best] >= 6 else None

    def review(self, frame, released, three):
        if self.review_index != self.index:
            self.top_estimates.clear()
            self.review_index = self.index
        xy = self._top_center(frame) if released >= 0.65 and three >= 0.55 else None
        if xy is None:
            self.top_estimates.clear()
            return
        self.top_estimates = (self.top_estimates + [xy])[-3:]
        if (
            len(self.top_estimates) < 3
            or np.max(np.linalg.norm(np.asarray(self.top_estimates) - xy, axis=1))
            > 0.019
        ):
            return
        rejected = self.phase == "select"
        if not rejected and (self.step_count < 1200 or self.phase != "settle"):
            return
        box = self.boxes[self.index]
        if self.floor_location(frame, self.index) is not None:
            return
        self.goal = np.median(self.top_estimates, axis=0)
        box.position = np.r_[self.goal, self.stack_height + box.size[2] / 2]
        self.stack_height += box.size[2]
        self.placed.append(self.index)
        self.failed = [i for i in self.failed if i != self.index]
        self.log(
            "verify_third",
            self.index,
            native_rejected=rejected,
            p_three=three,
            p_release=released,
        )
        self.transition("select", visual_placed=True, recovered=True)
        self.top_estimates.clear()

    def apply(self, values):
        if self.timed and len(self.placed) == 3 and self.step_count > 1395:
            fast = values.copy()
            fast[[4, 5, 6]] = 1.0
            if not np.array_equal(fast, values):
                self.log("late_motion", self.index)
            values = fast
        super().apply(values)
