"""Plan an approach with the same EMPSO motion profile as the execution guide.

Only the issued commands update the planned hand targets. All object positions
remain at their visual estimates. The visual world model scores the completed
motions in OptionMCTSAgent.
"""

from copy import copy

import numpy as np

from assignment.training.planning.contact_guide import ACTION_SCALE
from assignment.training.planning.motion_profile import features


def for_box(guide, index, profile_model, outcome_model):
    """Return an independent command schedule at an alternative box choice."""
    ctrl = copy(guide)
    ctrl.targets = guide.targets.copy()
    ctrl.tries = dict(guide.tries)
    ctrl.events = []
    if index != guide.index:
        # Reproduce the real selection rule on this branch without charging the
        # previously selected box for an attempt that will never be executed.
        ctrl.tries[guide.index] -= 1
        ctrl.failed = [idx for idx in range(len(guide.boxes)) if idx != index]
        ctrl.select()
        if ctrl.index != index or ctrl.phase != "clear":
            raise ValueError("The requested approach is unavailable")
    ctrl.source = ctrl.source.copy()
    profile = profile_model(ctrl)
    if outcome_model is not None:
        profile, _ = outcome_model.refine(features(ctrl), profile)
    ctrl.apply(profile)
    return ctrl


def _advance(ctrl):
    """Use the guide's wrist tolerances and finger dwell without future measurements."""
    phase = ctrl.phase
    position = ctrl.targets[:3] + ctrl.offset
    if phase == "clear" and abs(position[2] - ctrl.clearance) < 0.002 and ctrl.age >= 10:
        ctrl.phase = "approach"
    elif phase == "approach" and ctrl.age >= 5:
        if np.linalg.norm(position - np.r_[ctrl.source[:2], ctrl.clearance]) < 0.003:
            ctrl.phase = "descend"
    elif phase == "descend" and ctrl.age >= 10:
        if np.linalg.norm(position - ctrl.source) < 0.002 or ctrl.age >= 80:
            ctrl.phase = "close"
    elif phase == "close" and ctrl.age >= 30:
        ctrl.phase = "lift"
    if ctrl.phase != phase:
        ctrl.age = 0


def approach(ctrl, blocks, preceding=(), delta_x=0., speed=1.):
    """Supply six root or four continuation blocks, each containing five commands."""
    plan = copy(ctrl)
    plan.targets = ctrl.targets.copy()
    plan.source = ctrl.source.copy()
    for i, action in enumerate(preceding):
        plan.targets = np.clip(plan.targets + ACTION_SCALE * action, plan.low, plan.high)
        plan.age += 1
        if (i+1) % 5 == 0:
            _advance(plan)
    plan.source[0] += delta_x
    commands = []
    for _ in range(blocks):
        for _ in range(5):
            target, limits = plan.desired()
            step = np.clip(target - plan.targets, -limits * speed, limits * speed)
            command = np.clip(step / ACTION_SCALE, -1, 1)
            plan.targets = np.clip(plan.targets + command * ACTION_SCALE, plan.low, plan.high)
            plan.age += 1
            commands.append(command)
        _advance(plan)
    return np.asarray(commands, np.float32).reshape(blocks, 125)
