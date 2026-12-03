"""Two-level UCT for choosing a target box at the start of a contact attempt."""

import math
import numpy as np
import torch
from assignment.training.planning.constrained_contact_planning import ConstrainedContactAgent
from assignment.training.planning.contact_guide import ACTION_SCALE


@torch.no_grad()
def complete_prefixes(policy, context, prefixes, noise, n_steps, prefix_noise=0.0):
    """Denoise the suffix with zero or low noise on the correction prefix."""
    horizon = noise.shape[1]
    length = prefixes.shape[1]
    if (
        not 0 < length < horizon
        or prefixes.shape[0] != noise.shape[0]
        or prefixes.shape[2] != noise.shape[2]
        or n_steps < 1
        or not 0 <= prefix_noise <= 1
    ):
        raise ValueError("Invalid completion horizon, prefixes, or noise schedule")
    actions = noise.clone()
    actions[:, :length] = torch.lerp(prefixes, noise[:, :length], prefix_noise)
    start = actions.new_ones(horizon)
    start[:length] = prefix_noise
    times = start[None].expand(len(actions), -1)
    for step in range(n_steps):
        velocity = policy(context, actions, times * (1 - step / n_steps)).float()
        actions = actions - (times / n_steps)[..., None] * velocity
    return actions


class ApproachGuide:
    def __init__(self, calibration):
        self.calibration = calibration

    def _support(self):
        resting = [
            (idx, box)
            for idx, box in enumerate(self.boxes)
            if np.linalg.norm(box.position[:2] - self.goal) < 0.040
        ]
        level = 0.0
        center = self.goal
        for idx, box in sorted(resting, key=lambda item: item[1].position[2]):
            base = box.position[2] - box.size[2] / 2
            if abs(base - level) > 0.019 or np.linalg.norm(box.position[:2] - center) > 0.039:
                break
            level += box.size[2]
            center = box.position[:2]
        return level

    def _tape(self, index, lift_height, offset_xy, speed, blocks):
        box = self.boxes[index]
        offset, opened, closed = self.calibration.profile(box)
        height = self._support()
        target = self.targets.copy()
        actions = []
        clearance = max(0.14, height + box.size[2] + lift_height)
        table = box.position.copy()
        table[:2] += offset_xy

        def track(wrist, fingers, limits, dwell=0):
            goal = np.r_[wrist, fingers]
            lower, upper = self.calibration.low, self.calibration.high
            goal = np.clip(goal, lower, upper)
            velocity = np.r_[np.asarray(limits) * speed, np.full(22, 0.15)]
            settled = 0
            while len(actions) < blocks * 5:
                at_goal = np.max(np.abs(goal - target)) < 0.001
                if at_goal:
                    if settled >= dwell:
                        break
                    settled += 1
                action = np.clip(np.clip(goal - target, -velocity, velocity) / ACTION_SCALE, -1.0, 1.0)
                actions.append(action)
                target[:] = np.clip(target + action * ACTION_SCALE, lower, upper)

        table[2] = box.size[2] / 2
        grasp = table - offset
        contact_xy = np.linalg.norm(self.targets[:2] - grasp[:2])
        span = closed - opened
        closure = float((target[3:] - opened) @ span / max(span @ span, 1e-6))
        contact_z = target[2] - grasp[2]
        continuing = contact_xy < 0.018 and -0.012 < contact_z < 0.093 and closure > 0.22
        if continuing:
            # A replan that starts while the fingers close must offer a
            # continuation of the closure and lift from the current target.
            if closure < 0.85:
                near = np.r_[grasp[:2], max(grasp[2], target[2])]
                track(near, closed, [0.003, 0.003, 0.003], 1)
        elif contact_xy > 0.030:
            above = np.r_[table[:2], clearance] - offset
            track(np.r_[target[:2], max(target[2], above[2])], opened, [0.010, 0.010, 0.010])
            track(above, opened, [0.012, 0.012, 0.007])
        if not continuing:
            track(grasp, opened, [0.004, 0.004, 0.005], 3)
            track(grasp, closed, [0.003, 0.003, 0.003], 6)
        track(grasp + [0.0, 0.0, 0.10], closed, [0.003, 0.003, 0.007])
        actions.extend([np.zeros(25, np.float32)] * (5 * blocks - len(actions)))
        return np.asarray(actions, np.float32).reshape(blocks, 125)


class OptionMCTSAgent(ConstrainedContactAgent):
    def __init__(
        self,
        *args,
        support_weight=0.0,
        early_inspection=False,
        empty_travel_scale=1.0,
        carry_speed=1.0,
        **kwargs,
    ):
        if not math.isfinite(support_weight) or support_weight < 0:
            raise ValueError("support_weight must be finite and nonnegative")
        if not isinstance(early_inspection, bool):
            raise ValueError("early_inspection must be a boolean")
        if not all(math.isfinite(rate) and rate > 0 for rate in (empty_travel_scale, carry_speed)):
            raise ValueError("Travel speeds must be finite and positive")
        super().__init__(*args, **kwargs)
        self.guide.empty_travel_scale = empty_travel_scale
        self.guide.carry_speed = carry_speed
        self.option_tracker = ApproachGuide(self.guide)
        self.support_weight = support_weight
        self.early_inspection = early_inspection

    def reset(self, *args, **kwargs):
        super().reset(*args, **kwargs)
        self.option_generator = torch.Generator(self.device).manual_seed(
            (self.generator.initial_seed() + 127723) % (2**63 - 1)
        )
        self.event_cursor = 0
        self.inspection_streak = 0
        self.inspection_frame = None

    def step(self, frame):
        if self.early_inspection:
            self.inspection_frame = frame
        return super().step(frame)

    def _check_inspection(self, current):
        guide = self.guide
        if guide.phase != "inspect" or guide.age < 10 or guide.retreat_failed or len(guide.placed) >= 3:
            self.inspection_streak = 0
            return
        _, released, counts = self.score.count_release.features(current - self.initial)
        level = len(guide.placed) + 1
        verified = (
            counts.cpu().numpy()[level:].sum() >= 0.85
            and released.item() >= 0.80
            and min(guide.top_face_votes(self.inspection_frame, guide.boxes[guide.index])) >= 5
        )
        self.inspection_streak = self.inspection_streak + 1 if verified else 0
        if self.inspection_streak == 2:
            guide.transition("settle", early_inspection=True, inspected_for=guide.age)

    def _constrain_proposals(self, blocks):
        scale = blocks.new_tensor(self.a_std)
        mean = blocks.new_tensor(self.a_mean)
        return ((blocks * scale + mean).clamp(-1, 1) - mean) / scale

    def _proposals(self, z):
        if self.early_inspection:
            self._check_inspection(z)
        events = self.guide.events[self.event_cursor :]
        if any(event["to_phase"] == "clear" for event in events):
            self.choose_option(z)
        self.event_cursor = len(self.guide.events)
        return super()._proposals(z)

    def choose_option(self, current):
        guide = self.guide
        default = guide.index
        boxes = [i for i in range(len(guide.boxes)) if i not in guide.placed and i not in guide.failed]
        n = len(boxes)
        if n < 2:
            return None
        # Prefer a wider support surface and a lower partial tower. The spans
        # normalize RGB-estimated sizes using the documented box inventory.
        sizes = np.stack([guide.boxes[i].size for i in boxes])
        width_bonus = 0.55 * (sizes[:, 0] - sizes[:, 0].min()) / 0.010
        height_bonus = 0.45 * (sizes[:, 2].max() - sizes[:, 2]) / 0.030
        support = self.support_weight * (width_bonus + height_bonus)
        tracker = self.option_tracker
        tracker.boxes, tracker.targets, tracker.goal = guide.boxes, guide.targets, guide.goal
        context = ((current - self.z_mean) / self.z_std)[None, None].expand(n, -1, -1)
        mean = context.new_tensor(self.a_mean)
        scale = context.new_tensor(self.a_std)
        # Four-second root edges. Anchor the first six blocks of each approach.
        raw = np.stack([tracker._tape(i, 0.055, np.zeros(2), 1.0, 6) for i in boxes])
        noise = torch.randn(n, 8, 125, device=self.device, generator=self.option_generator)
        roots = complete_prefixes(
            self.policy,
            context,
            (context.new_tensor(raw) - mean) / scale,
            noise,
            self.n_steps,
            prefix_noise=0.04,
        )
        roots = self._constrain_proposals(roots)
        past = self.executed[-(len(self.frames) - 1) :] if len(self.frames) > 1 else []
        acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), roots], 1) if past else roots
        with self._autocast():
            prefix = self.encoder.rollout(
                torch.stack(self.frames)[None].expand(n, -1, -1), self.encoder.action_encoder(acts), 8
            ).float()
        applied = (roots * scale + mean).cpu().numpy().reshape(n, 40, 25)
        # Child wrist estimates follow only proposed commands. Box geometry is
        # held at its last observed position for these short approach prefixes.
        variants = []
        for j, box in enumerate(boxes):
            target = guide.targets.copy()
            for command in applied[j]:
                target = np.clip(target + command * ACTION_SCALE, guide.low, guide.high)
            tracker.targets = target
            variants.append(
                [
                    tracker._tape(box, 0.055, delta, speed, 4)
                    for delta, speed in ((np.zeros(2), 1.0), (np.array([0.003, 0.0]), 0.85))
                ]
            )
        guides = (context.new_tensor(np.asarray(variants)) - mean) / scale
        # A leaf's kth visit uses the same noise in both experimental arms.
        noise = torch.randn(n, 2, 4 * n, 8, 125, device=self.device, generator=self.option_generator)
        visits = np.zeros((n, 2), int)
        totals = np.zeros((n, 2))
        count = 4 * n
        for t in range(count):
            if t < 2 * n:
                j, k = t % n, (t // n) % 2
            else:
                parent = visits.sum(1)
                j = int(np.argmax(totals.sum(1) / parent + 0.35 * np.sqrt(math.log(t) / parent)))
                k = int(np.argmax(totals[j] / visits[j] + 0.35 * np.sqrt(math.log(parent[j]) / visits[j])))
            z = prefix[j : j + 1, -1:]
            tail = complete_prefixes(
                self.policy,
                (z - self.z_mean) / self.z_std,
                guides[j : j + 1, k],
                noise[j : j + 1, k, visits[j, k]],
                self.n_steps,
                prefix_noise=0.04,
            )
            tail = self._constrain_proposals(tail)
            c = self.encoder.cfg.context
            hist = prefix[j : j + 1, -c:]
            preceding = roots[j : j + 1, -(c - 1) :] if c > 1 else roots[j : j + 1, :0]
            with self._autocast():
                pred = self.encoder.rollout(
                    hist, self.encoder.action_encoder(torch.cat((preceding, tail), 1)), 8
                )
            full = torch.cat((prefix[j : j + 1], pred.float()), 1)
            gap = self.gap[self.index].clamp_min(1e-6)
            cost = self.score(full, self.initial, current, self.goals[self.index], gap)
            stages = self.score.stages(full[:, 3:] - self.initial)
            gain = -cost / gap + 0.45 * (stages[..., 1] * stages[..., 2]).amax(1)
            totals[j, k] += float(gain.item()) + support[j]
            visits[j, k] += 1
        means = totals.sum(1) / visits.sum(1)
        winner = int(np.argmax(means))
        selected = boxes[winner] if means[winner] - means[boxes.index(default)] >= 0.20 else default
        if selected != default:
            guide.tries[default] -= 1
            saved = guide.failed
            try:
                guide.failed = saved + [i for i in boxes if i != selected]
                guide.phase = "select"
                guide.select()
            finally:
                guide.failed = saved
