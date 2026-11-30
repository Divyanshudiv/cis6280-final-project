"""Frozen auxiliary heads for the contact planner. Inputs are visual latents."""

from pathlib import Path

import torch
from torch import nn


class DeltaCountRelease(nn.Module):
    def __init__(self, mean, scale, class_weights, hidden=256):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32).clamp_min(0.01))
        self.register_buffer("class_weights", torch.as_tensor(class_weights, dtype=torch.float32))
        self.trunk = nn.Sequential(
            nn.Linear(len(mean), hidden), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden, hidden), nn.GELU()
        )
        self.count = nn.Linear(hidden, 5)
        self.release = nn.Linear(hidden, 1)

    def forward(self, delta):
        hidden = self.trunk((delta.float() - self.mean) / self.scale)
        return self.count(hidden), self.release(hidden).squeeze(-1)

    def features(self, delta):
        logits, release = self(delta)
        probability = (logits - self.class_weights.log()).softmax(-1)
        count = (probability * torch.arange(5, device=delta.device)).sum(-1)
        return count, release.sigmoid(), probability

    @classmethod
    def load(cls, path, device):
        data = torch.load(path, map_location=device, weights_only=True)
        if data["kind"] != "delta_count_release_v1":
            raise ValueError("Wrong auxiliary checkpoint type")
        state = data["state_dict"]
        model = cls(state["mean"], state["scale"], state["class_weights"], **data["config"]).to(device)
        model.load_state_dict(state)
        return model.eval().requires_grad_(False)


class DenseStageReadout(nn.Module):
    def __init__(self, mean, scale, hidden=256):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32).clamp_min(0.01))
        self.net = nn.Sequential(
            nn.Linear(len(mean), hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 4),
        )

    def forward(self, delta):
        return self.net((delta.float() - self.mean) / self.scale).sigmoid()

    @classmethod
    def load(cls, path, device="cpu"):
        data = torch.load(path, map_location=device, weights_only=True)
        if data["kind"] != "dense_stage_readout_v1":
            raise ValueError("Wrong checkpoint type")
        state = data["state_dict"]
        model = cls(state["mean"], state["scale"], **data["config"]).to(device)
        model.load_state_dict(state)
        return model.eval().requires_grad_(False)


def branch_features(prediction, initial, current, goal):
    """Candidate features at aligned 2, 4, 6 and 8 second horizons."""
    milestones = prediction.float()[:, [3, 7, 11, 15]]
    relative = (milestones - current).flatten(1)
    start = (current - initial).expand(len(prediction), -1)
    target = (goal - current).expand_as(start)
    return torch.cat((start, target, relative), dim=-1)


class BranchValue(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", mean.float())
        self.register_buffer("std", std.float())
        self.net = nn.Sequential(
            nn.Linear(len(mean), 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(192, 96),
            nn.SiLU(),
            nn.Linear(96, 1),
        )

    def forward(self, features):
        return self.net(((features - self.mean) / self.std).clamp(-8.0, 8.0)).squeeze(-1)

    @classmethod
    def load(cls, path, device):
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        if checkpoint["kind"] != "physical_branch_value_v1":
            raise ValueError("Wrong branch value checkpoint type")
        state = checkpoint["state_dict"]
        value = cls(state["mean"], state["std"]).to(device)
        value.load_state_dict(state)
        return value.eval().requires_grad_(False)


class ContactScore:
    def __init__(self, device):
        weights = Path(__file__).with_name("contact_weights")
        self.count_release = DeltaCountRelease.load(weights / "count_release.pt", device)
        self.stages = DenseStageReadout.load(weights / "stages.pt", device)
        self.branch = BranchValue.load(weights / "branch.pt", device)

    def __call__(self, prediction, initial, current, goal, gap):
        delta = prediction[:, -2:] - initial
        count, released, probability = self.count_release.features(delta)
        stages = self.stages(delta)
        partial = (stages * stages.new_tensor([0.15, 0.25, 0.25, 0.25])).sum(-1)
        four = probability[..., 4]
        value = (count + 0.25 * (1 - four) * partial + four * released).mean(1)
        current_count = self.count_release.features(current - initial)[0]
        risk = (current_count - count.mean(1) - 0.25).clamp_min(0)
        endpoint = (prediction - goal).square().sum(-1)[:, -1]
        stage_cost = 0.05 * endpoint + gap * (-value + risk)
        reward = self.branch(branch_features(prediction, initial, current, goal))
        return 0.20 * stage_cost - gap * reward
