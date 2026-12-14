"""Frozen diffusion planning with RGB-guided constraints on the executed action block."""

import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.planning.agent import GoalPlanningAgent
from assignment.training.planning.contact_guide import ACTION_SCALE, ContactGuide
from assignment.training.planning.contact_score import ContactScore


class ConstrainedContactAgent(GoalPlanningAgent):
    speeds = (0.82, 0.90, 0.96, 1.0, 1.04, 1.08, 1.12, 1.18)

    def __init__(self, policy_path, device="cuda", world_model=None, rank_with_world=True):
        if not isinstance(rank_with_world, bool) and rank_with_world != "options":
            raise ValueError("rank_with_world must be a boolean or 'options'")
        self.rank_options = rank_with_world is not False
        self.rank_chunks = rank_with_world is True
        self.guide = ContactGuide()
        super().__init__(
            policy_path, device, candidates=8, generate=16, execute=1, tau=0.75, world_model=world_model
        )
        if self.policy.cfg.context != 1:
            raise ValueError("The contact planner requires a one-frame diffusion policy.")
        self.policy.requires_grad_(False)
        self.encoder.requires_grad_(False)
        self.score = ContactScore(self.device)
        self.prediction_observer = None

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self.extra_generator = torch.Generator(self.device).manual_seed(
            (self.generator.initial_seed() + 16792741) % (2**63 - 1)
        )
        self.guide.reset()
        self.initial = None

    def _prefix(self, speed):
        guide = self.guide
        targets, age = guide.targets, guide.age
        guide.targets = targets.copy()
        actions = []
        try:
            for _ in range(2 * STRIDE):
                desired, limits = guide.desired()
                delta = np.clip(desired - guide.targets, -speed * limits, speed * limits)
                command = np.clip(delta / ACTION_SCALE, -1.0, 1.0)
                guide.targets = np.clip(guide.targets + command * ACTION_SCALE, guide.low, guide.high)
                guide.age += 1
                actions.append(command.astype(np.float32))
        finally:
            guide.targets, guide.age = targets, age
        return np.asarray(actions).reshape(2, STRIDE * RAW_ACTION_DIM)

    def _proposals(self, z):
        context = ((z - self.z_mean) / self.z_std)[None, None].expand(self.candidates, -1, -1)
        sample_args = (context, self.generate, self.n_steps, self.lag)
        goal = self.policy_goal()
        base = self.policy.sample(*sample_args, self.generator, goal=goal)
        mean, scale = base.new_tensor(self.a_mean), base.new_tensor(self.a_std)
        nominal = None
        if self.guide.targets is None:
            extra = self.policy.sample(*sample_args, self.extra_generator, goal=goal)
        else:
            raw = base.new_tensor(np.stack([self._prefix(speed) for speed in self.speeds]))
            nominal = raw[self.speeds.index(1.0), 0].reshape(STRIDE, RAW_ACTION_DIM)
            noise = torch.randn(base.shape, device=self.device, generator=self.extra_generator)
            extra = noise.clone()
            extra[:, :2] = torch.lerp((raw - mean) / scale, noise[:, :2], 0.04)
            times = extra.new_ones(self.generate)
            times[:2] = 0.04
            times = times[None].expand(len(extra), -1)
            for i in range(self.n_steps):
                velocity = self.policy(context, extra, times * (1 - i / self.n_steps), goal=goal).float()
                extra = extra - (times / self.n_steps)[..., None] * velocity

        blocks = ((torch.cat((base, extra)) * scale + mean).clamp(-1, 1) - mean) / scale
        if nominal is None:
            return blocks, None
        immediate = (blocks[:, 0] * scale + mean).reshape(-1, STRIDE, RAW_ACTION_DIM)
        deviation = (immediate - nominal).abs()
        distance = 0.65 * deviation[:, :, :3].mean((1, 2)) + 0.35 * deviation[:, :, 3:].mean((1, 2))
        return blocks, distance

    def _choose_chunk(self, blocks, costs, pred):
        return int(costs.argmin())

    def _select_candidate(self, z, blocks, distance):
        if not self.rank_chunks:
            # The RGB guide provides a reference command only after initialization.
            return int(distance.argmin()) if distance is not None else 0
        n = len(blocks)
        past = self.executed[-(len(self.frames) - 1) :] if len(self.frames) > 1 else []
        acts = torch.cat((torch.stack(past)[None].expand(n, -1, -1), blocks), 1) if past else blocks
        with self._autocast():
            pred = self.encoder.rollout(
                torch.stack(self.frames)[None].expand(n, -1, -1),
                self.encoder.action_encoder(acts),
                self.generate,
            )
        costs = self.score(
            pred.float(), self.initial, z, self.goals[self.index], self.gap[self.index].clamp_min(1e-6)
        )
        if distance is not None:
            eligible = distance <= 0.09
            eligible[distance.topk(4, largest=False).indices] = True
            costs = costs.masked_fill(~eligible, torch.inf)
        chosen = self._choose_chunk(blocks, costs, pred)
        if self.prediction_observer is not None:
            self.prediction_observer(self.guide.phase, z, pred[chosen, 0])
        return chosen

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError("Call reset(goal_frames, init_frame, seed) before stepping.")
        self.guide.decide(frame)
        z = self._encode(frame[None])[0]
        if self.initial is None:
            self.initial = z
        self.frames = (self.frames + [z])[-self.encoder.cfg.context :]
        self.goal_index(z)
        blocks, distance = self._proposals(z)
        chosen = self._select_candidate(z, blocks, distance)
        block = np.clip(
            blocks[chosen, :1].cpu().numpy() * self.a_std + self.a_mean, -1.0, 1.0
        ).reshape(STRIDE, RAW_ACTION_DIM)
        self.executed.append(torch.from_numpy((block.reshape(-1) - self.a_mean) / self.a_std).to(self.device))
        if self.guide.targets is not None:
            for command in block:
                self.guide.targets = np.clip(
                    self.guide.targets + ACTION_SCALE * command, self.guide.low, self.guide.high
                )
        self.guide.age += len(block)
        self.guide.step_count += len(block)
        return block
