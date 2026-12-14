"""Fit the goal projection and low-rank attention updates from teacher motions."""
from dataclasses import replace
import time

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parametrize

from assignment.training.training.policy import DFPolicy, load_policy, save_policy


BASE = 'checkpoints/policy/df-smwm-c1-sigma04/policy.pt'


WORLD = 'checkpoints/jepa/smwm-c3/model.pt'


class AttentionUpdate(nn.Module):
    def __init__(self, weight, rank=8):
        super().__init__()
        self.down = nn.Parameter(weight.new_empty(rank, weight.shape[1]))
        self.up = nn.Parameter(weight.new_zeros(weight.shape[0], rank))
        nn.init.kaiming_uniform_(self.down, a=np.sqrt(5))

    def forward(self, weight):
        return weight + self.up @ self.down


def fit(agent, examples, arm, out, args, *, pair_weights=None, optimizer_kind='adamw', objective=None):
    torch.manual_seed(args.seed)
    device = agent.device
    model = DFPolicy(replace(agent.policy.cfg, goal_conditioned=True)).to(device)
    incompatible = model.load_state_dict(agent.policy.state_dict(), strict=False)
    assert incompatible.missing_keys == ['goal_in.weight'] and not incompatible.unexpected_keys
    model.requires_grad_(False)
    model.goal_in.requires_grad_(True)
    for block in model.blocks[-2:]:
        parametrize.register_parametrization(block.qkv, 'weight', AttentionUpdate(block.qkv.weight))
    params = [p for p in model.parameters() if p.requires_grad]
    count = len(examples)
    weights = None
    if pair_weights is not None:
        weights = torch.as_tensor(pair_weights, dtype=torch.float32, device=device)
        if weights.shape != (count,) or not torch.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError('Each training pair must have a finite positive sampling weight')
    z = torch.stack([e[0] for e in examples]).to(device)[:, None]
    goals = torch.stack([e[1] for e in examples]).to(device)
    actions = torch.cat([e[2] for e in examples]).to(device)
    sizes = torch.tensor([len(e[2]) for e in examples], device=device)
    starts = sizes.cumsum(0) - sizes
    generator = torch.Generator(device).manual_seed(args.seed)
    def sample(model, goal=None):
        generator.manual_seed(732)
        return model.sample(z[:1], generator=generator, goal=goal)
    torch.testing.assert_close(sample(model, goals[:1]), sample(agent.policy), atol=0, rtol=0)
    generator.manual_seed(args.seed)
    optimizer_type = {'adamw':torch.optim.AdamW, 'adam':torch.optim.Adam}[optimizer_kind]
    opt = optimizer_type(params, lr=1e-4)
    mask = actions.new_ones(args.batch, actions.shape[1])
    losses, grad_norms = [], []
    on_cuda = torch.device(device).type == 'cuda'
    if on_cuda:
        torch.cuda.synchronize()
    loop_start = time.monotonic()
    for _ in range(args.updates):
        idx = (torch.randint(count, (args.batch,), generator=generator, device=device)
               if weights is None else torch.multinomial(weights, args.batch, replacement=True, generator=generator))
        draw = torch.rand(args.batch, generator=generator, device=device)
        selected = starts[idx] + (draw * sizes[idx]).long()
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', torch.bfloat16, enabled=on_cuda):
            if objective is None:
                loss = model.loss(z[idx], actions[selected], mask, generator, goal=goals[idx])
            else:
                loss = objective(model, z[idx], actions[selected], mask, generator, goals[idx])
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
        grad_norms.append(norm.detach())
    if on_cuda:
        torch.cuda.synchronize()
    loop_seconds = time.monotonic()-loop_start
    model.eval()
    # Merge the low-rank updates so every checkpoint loads through the ordinary planner.
    before_merge = sample(model, goals[:1])
    for block in model.blocks[-2:]:
        parametrize.remove_parametrizations(block.qkv, 'weight', leave_parametrized=True)
    torch.testing.assert_close(before_merge, sample(model, goals[:1]))
    info = dict(agent.info, teacher=arm, updates=args.updates, training_seed=args.seed, optimizer=optimizer_kind)
    path = out / f'{arm}.pt'
    tmp = path.with_suffix('.tmp')
    save_policy(tmp, model, info)
    tmp.replace(path)
    checked, _ = load_policy(path, device)
    torch.testing.assert_close(before_merge, sample(checked, goals[:1]), atol=0, rtol=0)
    norms = torch.stack(grad_norms)
    return dict(pairs=count, trajectories=len(actions), parameters=sum(p.numel() for p in params),
                loop_seconds=loop_seconds, grad_clip_fraction=float((norms>1).float().mean()),
                median_preclip_grad_norm=float(norms.median()),
                loss_first16=float(np.mean(losses[:16])), loss_last16=float(np.mean(losses[-16:])))
