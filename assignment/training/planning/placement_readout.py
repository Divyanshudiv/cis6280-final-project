"""Predict relative placement and retention outcomes for the world model's eligible branches."""

import numpy as np


def motion_features(predicted, blocks, current, goal):
    z = predicted[:, [3, 7, 11, 15]].astype(np.float32)
    # Use the same latent coordinates and standardized policy actions as the planner.
    motion = blocks.reshape(-1, 4, 20, 25)
    epochs = motion.mean(2)
    wrist_energy = np.sqrt(np.square(motion[:, :, :, :3]).mean(2))
    hand_energy = np.sqrt(np.square(motion[:, :, :, 3:]).mean((2, 3)))
    goal_dist = np.square(z - goal).sum(-1)
    return np.concatenate(
        (
            (z - current).reshape(len(z), -1),
            epochs.reshape(len(z), -1),
            wrist_energy.reshape(len(z), -1),
            hand_energy,
            goal_dist,
        ),
        axis=1,
    )


def choose(costs, relative, strength, prefix_weight):
    long = relative[:, 0] - relative[:, 1]
    short = relative[:, 2] - relative[:, 3]
    physical = (1 - prefix_weight) * long + prefix_weight * short
    adjusted = (costs - costs.min()) / max(float(costs.std()), 0.05) - strength * physical
    return int(adjusted.argmin())


class PlacementReadout:
    def __init__(self, path):
        with np.load(path) as f:
            self.weights = {key: f[key] for key in ("lower", "release")}
            self.strength = float(f["strength"])
            self.prefix_weight = float(f["prefix_weight"])

    def select(self, agent, blocks, costs, pred):
        idx = np.flatnonzero(np.isfinite(costs.detach().cpu().numpy()))
        normalized = costs[idx].detach().cpu().numpy() / float(agent.gap[agent.index].clamp_min(1e-6))
        matrix = motion_features(
            pred[idx].float().cpu().numpy(),
            blocks[idx].float().cpu().numpy(),
            agent.frames[-1].cpu().numpy(),
            agent.goals[agent.index].cpu().numpy(),
        )
        relative = (matrix - matrix.mean(0)) @ self.weights[agent.guide.phase]
        return int(idx[choose(normalized, relative, self.strength, self.prefix_weight)])
