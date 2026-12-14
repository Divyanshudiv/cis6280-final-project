"""Branch the training task and controller before an offline trial."""
import copy

import numpy as np
import torch


def fork_agent(agent):
    # Frozen modules, past latent tensors and immutable model configuration can be shared.
    branch = copy.copy(agent)
    branch.guide, branch.option_tracker = copy.deepcopy((agent.guide, agent.option_tracker))
    branch.frames, branch.executed = list(agent.frames), list(agent.executed)
    for name in ("generator", "extra_generator", "option_generator"):
        rng = torch.Generator(device=agent.device)
        setattr(branch, name, rng.set_state(getattr(agent, name).get_state()))
    branch.bank, branch.capture, branch.forced = None, False, None
    return branch


def fork_env(env):
    branch = copy.copy(env)
    sim = branch.env = copy.copy(env.env)
    # MuJoCo's native MjData copy includes integrator, solver and derived data.
    sim.data = copy.copy(env.env.data)
    sim.targets = env.env.targets.copy()
    sim.history = env.env.history.copy()  # step appends new rows, which are never edited
    for field in ("members", "levels", "ground"):
        setattr(branch, field, getattr(env, field).copy())
    return branch


def tile(env):
    return np.concatenate(list(env.env.render()), axis=1)
