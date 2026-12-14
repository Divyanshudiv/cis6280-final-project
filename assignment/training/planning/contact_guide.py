"""Image-only geometric pick/place controller using static robot grasp calibration.

The agent never imports a simulator, accepts a scene seed as state, reads robot
proprioception, or loads an expert action trajectory. All dynamic box estimates
come from RGB; actuator targets are integrated from the agent's own commands.
"""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from assignment.training.planning.visual_geometry import BoxPerception

ROOT = Path(__file__).resolve().parents[3]
ROTATION = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
ACTION_SCALE = np.r_[np.full(3, 0.015), np.full(22, 0.15)]


def carry_speed_scale(distance, cruise_speed):
    """Return to nominal lateral speed within 45 mm of the support."""
    return 1.0 + (cruise_speed - 1.0) * np.clip((distance - 0.045) / 0.090, 0.0, 1.0)


class ContactGuide:
    bounded_center = False

    def __init__(self):
        self.empty_travel_scale = 1.0
        self.carry_speed = 1.0
        calibration = json.loads((ROOT / "assets/sharpa-size-grasps.json").read_text())
        self.joint_names = calibration["joint_names"]
        self.profiles = calibration["profiles"]
        tree = ET.parse(ROOT / "assets/sharpa/wave_01/right_sharpa_wave/right_sharpa_wave.xml")
        ranges = [
            np.fromstring(tree.find(f'.//joint[@name="{n}"]').get("range"), sep=" ") for n in self.joint_names
        ]
        self.low = np.r_[[-0.5, -0.5, 0.03], np.asarray(ranges)[:, 0]]
        self.high = np.r_[[0.5, 0.5, 0.75], np.asarray(ranges)[:, 1]]
        self.perception = BoxPerception()
        self.reset()

    def reset(self):
        self.boxes = []
        self.targets = None
        self.phase = "initialize"
        self.age = 0
        self.step_count = 0
        self.placed = []
        self.failed = []
        self.tries = {}
        self.index = None
        self.stack_height = 0.0
        self.goal = np.array([0.16, 0.0])
        self.events = []
        self.holding_offset = None
        self.last_observation = None

    def profile(self, box, width=None):
        width = box.size[0] if width is None else width
        sizes = np.array([x["edge_mm"] for x in self.profiles]) / 1000
        data = {
            k: np.array([np.interp(width, sizes, col) for col in np.array([x[k] for x in self.profiles]).T])
            for k in ("grasp_center_local", "open", "closed")
        }
        margin = 0.3 if width >= 0.059 else 0.2 if box.color == "purple" else 0.1
        for j, name in enumerate(self.joint_names):
            if name.endswith(("PIP", "DIP", "IP", "MCP_FE")):
                data["closed"][j] += margin
        data["closed"] = np.clip(data["closed"], self.low[3:], self.high[3:])
        return ROTATION @ data["grasp_center_local"], data["open"], data["closed"]

    def transition(self, phase, **extra):
        self.events.append(
            dict(step=self.step_count, from_phase=self.phase, to_phase=phase, box=self.index, **extra)
        )
        self.phase = phase
        self.age = 0

    def available_boxes(self):
        return [i for i in range(len(self.boxes)) if i not in self.placed and i not in self.failed]

    def select(self):
        available = self.available_boxes()
        if not available:
            self.transition("park")
            return
        if not self.placed:
            idx = min(
                available,
                key=lambda i: (
                    -self.boxes[i].size[0],
                    self.boxes[i].size[2],
                    self.boxes[i].color == "purple",
                ),
            )
        else:
            idx = min(available, key=lambda i: (self.boxes[i].size[2], self.boxes[i].size[0]))
        self.index = idx
        box = self.boxes[idx]
        self.tries[idx] = self.tries.get(idx, 0) + 1
        width = 0.060 if self.tries[idx] == 2 else float(box.size[0])
        self.offset, self.open, self.closed = self.profile(box, width)
        self.source = box.position.copy()
        self.source[2] = box.size[2] / 2
        self.clearance = max(0.18, self.stack_height + box.size[2] + 0.06)
        self.holding_offset = None
        self.transition("clear", attempt=self.tries[idx])

    def observe_target(self, frame):
        box = self.boxes[self.index]
        if self.phase in ("clear", "approach", "descend", "close", "failed"):
            predicted = self.source.copy()
        else:
            predicted = self.targets[:3] + (
                self.holding_offset if self.holding_offset is not None else self.offset
            )
        predicted[2] = np.clip(predicted[2], 0.005, 0.64)
        estimate = self.perception.track(frame, box, predicted)
        self.last_observation = estimate
        if estimate.observed:
            box.position = estimate.position.copy()
            box.fit_error = estimate.fit_error
            if self.phase in ("clear", "approach") and estimate.position[2] < box.size[2] / 2 + 0.015:
                # On the first approach, an occluding hand can bias the silhouette fit.
                # Prefer the calibrated reset center only while the box appears stationary.
                anchor = getattr(box, "reset_xy", None)
                if (anchor is not None and self.tries[self.index] == 1
                        and np.linalg.norm(estimate.position[:2] - anchor) < 0.012):
                    self.source[:2] = anchor
                else:
                    self.source[:2] = estimate.position[:2]
        return estimate

    def top_face_votes(self, frame, box):
        """Count pixels of the expected top box color in each camera view."""
        masks = self.perception.masks(frame)
        upper = np.r_[self.goal, self.stack_height + 0.75 * box.size[2]]
        votes = []
        for view in range(2):
            x, y = np.rint(self.perception.camera.project(upper, view)).astype(int)
            patch = masks[view][box.color][
                max(0, y - 2) : min(128, y + 3), max(0, x - 2) : min(128, x + 3)
            ]
            votes.append(int(patch.sum()))
        return votes

    def decide(self, frame):
        if self.phase == "initialize":
            self.boxes = self.perception.initialize(frame)
            if len(self.boxes) != 4:
                return
            # Known reset convention: wrist grasp centre starts 170mm above the
            # first workcell slot. Its XY is inferred from the observed box.
            reset_offset = ROTATION @ np.array([0.035, 0.0, 0.115])
            wrist = np.r_[self.boxes[0].position[:2], 0.17] - reset_offset
            self.targets = np.r_[wrist, np.asarray(self.profiles[1]["open"])]
            self.transition("select")
        if self.phase == "select":
            self.select()
        if self.phase == "park":
            return
        box = self.boxes[self.index]
        estimate = self.observe_target(frame)
        phase = self.phase
        if phase == "clear":
            target_z = self.clearance - self.offset[2]
            if abs(self.targets[2] - target_z) < 0.002 and self.age >= 10:
                self.transition("approach")
        elif phase == "approach":
            wanted = np.r_[self.source[:2], self.clearance] - self.offset
            if np.linalg.norm(self.targets[:3] - wanted) < 0.003 and self.age >= 5:
                self.transition("descend")
        elif phase == "descend":
            if (
                np.linalg.norm(self.targets[:3] - (self.source - self.offset)) < 0.002
                and self.age >= 10
                or self.age >= 80
            ):
                self.transition("close")
        elif phase == "close" and self.age >= 30:
            self.transition("lift")
        elif phase == "lift":
            wanted = np.r_[self.source[:2], self.clearance] - self.offset
            if (
                estimate.observed
                and estimate.position[2] > 0.10
                and np.linalg.norm(self.targets[:3] - wanted) < 0.006
            ):
                self.holding_offset = estimate.position - self.targets[:3]
                self.transition("transport")
            elif self.age >= 90:
                self.transition("failed", reason="no_visual_lift")
        elif phase == "transport":
            pos = estimate.position if estimate.observed else self.targets[:3] + self.holding_offset
            if (
                np.linalg.norm(pos[:2] - self.goal) < 0.006
                and abs(pos[2] - self.clearance) < 0.015
                and self.age >= 10
            ):
                if estimate.observed:
                    self.holding_offset = pos - self.targets[:3]
                self.transition("lower")
            elif self.age >= 140:
                if np.linalg.norm(pos[:2] - self.goal) < 0.018:
                    self.transition("lower")
                else:
                    self.transition("failed", reason="transport_timeout")
        elif phase == "lower":
            desired_z = self.landing_height() - self.holding_offset[2]
            if abs(self.targets[2] - desired_z) < 0.0015 and self.age >= 10 or self.age >= 130:
                self.release_targets = self.targets[:3].copy()
                self.transition("release")
        elif phase == "release" and self.age >= 35:
            self.transition("retreat")
        elif phase in ("retreat", "failed"):
            if abs(self.targets[2] - (self.clearance - self.offset[2] + 0.05)) < 0.003 and self.age >= 10:
                self.retreat_failed = phase == "failed"
                self.transition("inspect")
        elif phase == "inspect":
            wanted = self.inspection_target()
            if np.linalg.norm(self.targets[:3] - wanted) < 0.004 and self.age >= 10:
                self.transition("settle")
        elif phase == "settle" and self.age >= 15:
            predicted = np.r_[self.goal, self.stack_height + box.size[2] / 2]
            placed = self.perception.at_height(frame, box, predicted)
            votes = self.top_face_votes(frame, box)
            aligned = (
                placed.observed
                and np.linalg.norm(placed.position[:2] - self.goal) < 0.045
                and abs(placed.position[2] - predicted[2]) < 0.035
            )
            visible = aligned or max(votes) >= 5
            if not self.retreat_failed and visible:
                box.position = predicted
                # Color votes can confirm a placement without locating its
                # center. In that case keep the last trusted support target.
                # Before the first placement the target is only a workcell
                # reference. In upper mode a physical support must exist.
                bound = self.bounded_center is True or (self.bounded_center == "upper" and bool(self.placed))
                if placed.observed and (aligned or not bound):
                    self.goal = placed.position[:2].copy()
                self.stack_height += box.size[2]
                self.placed.append(self.index)
                self.transition("select", visual_placed=True)
            else:
                if self.tries[self.index] >= 2:
                    self.failed.append(self.index)
                box.position = self.source.copy()
                self.transition("select", visual_placed=False)

    def inspection_target(self):
        return np.array([-0.10, -0.25, max(0.25, self.clearance)]) - self.offset

    def landing_height(self):
        return self.stack_height + self.boxes[self.index].size[2] / 2 + 0.002

    def desired(self):
        desired = self.targets.copy()
        limits = np.r_[np.full(3, 0.006), np.full(22, 0.15)]
        if self.phase in ("initialize", "select"):
            return desired, limits
        if self.phase == "park":
            desired[:3] = np.array([-0.3, -0.25, 0.55])
            desired[3:] = np.asarray(self.profiles[1]["open"])
            return desired, limits
        phase = self.phase
        box = self.boxes[self.index]
        desired[3:] = self.open
        if phase in ("clear", "retreat", "failed"):
            desired[2] = self.clearance - self.offset[2] + (0.05 if phase in ("retreat", "failed") else 0.0)
        elif phase == "approach":
            desired[:3] = np.r_[self.source[:2], self.clearance] - self.offset
        elif phase in ("descend", "close"):
            desired[:3] = self.source - self.offset
            limits[2] = 0.004
            if phase == "close":
                desired[3:] = self.open + (self.closed - self.open) * min(1.0, (self.age + 1) / 15)
        elif phase == "lift":
            desired[:3] = np.r_[self.source[:2], self.clearance] - self.offset
            desired[3:] = self.closed
            limits[:3] = [0.003, 0.003, 0.006]
        elif phase == "transport":
            pos = (
                self.last_observation.position
                if self.last_observation.observed
                else self.targets[:3] + self.holding_offset
            )
            desired[:3] = self.targets[:3] + (0.8 / 5) * (np.r_[self.goal, self.clearance] - pos)
            desired[3:] = self.closed
            limits[:3] = [0.004, 0.004, 0.003]
            if self.carry_speed != 1.0:
                limits[:2] *= carry_speed_scale(np.linalg.norm(pos[:2] - self.goal), self.carry_speed)
        elif phase == "lower":
            desired[:3] = np.r_[self.goal, self.landing_height()] - self.holding_offset
            desired[3:] = self.closed
            limits[:3] = [0.0015, 0.0015, 0.002]
        elif phase == "release":
            desired[:3] = self.release_targets
            desired[3:] = self.closed + (self.open - self.closed) * min(1.0, (self.age + 1) / 25)
        elif phase == "inspect":
            desired[:3] = self.inspection_target()
        if self.empty_travel_scale != 1.0 and phase in ("clear", "approach", "inspect"):
            limits[:3] *= self.empty_travel_scale
        return desired, limits
