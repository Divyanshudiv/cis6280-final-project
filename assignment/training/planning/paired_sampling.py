"""Average matched diffusion proposals for an RGB-guided motion."""

import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.planning.constrained_contact_planning import ConstrainedContactAgent
from assignment.training.planning.option_mcts import complete_prefixes


def guided_pairs(agent, z, pairing):
    """Denoise two motions at each speed and average them in clipped action space."""
    if pairing not in ("independent", "antithetic"):
        raise ValueError("Expected independent or antithetic noise")
    if agent.rank_chunks or len(agent.speeds) != agent.candidates:
        raise ValueError("The paired sampler requires closest-command selection at each step")
    if agent.guide.targets is None:
        return ConstrainedContactAgent._proposals(agent, z)
    n = agent.candidates
    context = ((z - agent.z_mean) / agent.z_std)[None, None].expand(2 * n, -1, -1)
    mean, scale = context.new_tensor(agent.a_mean), context.new_tensor(agent.a_std)
    raw = context.new_tensor(np.stack([agent._prefix(speed) for speed in agent.speeds]))
    reference = raw[agent.speeds.index(1.0), 0].reshape(STRIDE, RAW_ACTION_DIM)
    shape = (n, agent.generate, STRIDE * RAW_ACTION_DIM)
    first = torch.randn(shape, device=agent.device, generator=agent.extra_generator)
    second = -first if pairing == "antithetic" else torch.randn(
        shape, device=agent.device, generator=agent.generator)
    samples = complete_prefixes(
        agent.policy, context, ((raw - mean) / scale).repeat(2, 1, 1),
        torch.cat((first, second)), agent.n_steps, prefix_noise=0.04, goal=agent.policy_goal())
    clipped = (samples * scale + mean).clamp(-1, 1)
    average = 0.5 * (clipped[:n] + clipped[n:])
    blocks = (average - mean) / scale
    immediate = (blocks[:, 0] * scale + mean).reshape(n, STRIDE, RAW_ACTION_DIM)
    error = (immediate - reference).abs()
    distance = 0.65 * error[:, :, :3].mean((1, 2)) + 0.35 * error[:, :, 3:].mean((1, 2))
    return blocks, distance


class PairedBlocks(ConstrainedContactAgent):
    """Execution stage reached by super() after the standard option search."""

    def __init__(self, *args, pairing, **kwargs):
        if pairing not in ("independent", "antithetic"):
            raise ValueError("Unknown pair formation rule")
        super().__init__(*args, **kwargs)
        self.pairing = pairing

    def _proposals(self, z):
        return guided_pairs(self, z, self.pairing)
