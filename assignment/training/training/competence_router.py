"""Retain the frozen diffusion prior where paired visual goals predict it already succeeds."""
import copy

import numpy as np
import torch
from torch import nn

from assignment.training.training.policy import DFPolicy


def describe(z, goal):
    return torch.cat((z,goal-z),dim=-1)


def fit_router(features, targets, groups):
    """Fit a kernel ridge competence score. Choose its scale by leaving out whole fitting layouts."""
    x = np.stack(features).astype(np.float64)
    y = np.array(targets,dtype=np.float64)
    ids = np.array(groups)
    if len(np.unique(y))!=2:
        raise ValueError('The competence fit requires successful and unsuccessful frozen-policy cases')
    # The whitening constants are independent of outcomes and are computed only on fitting inputs.
    mean,std = x.mean(0),x.std(0).clip(.10)
    x = ((x-mean)/std).clip(-8,8)
    dist = ((x[:,None]-x[None,:])**2).mean(-1)
    cross = ids[:,None]!=ids[None,:]
    span = np.median(dist[cross])
    best = None
    for width in (.125,.25,.5,1.):
        scale = max(1e-5,span*width)
        gram = np.exp(-dist/scale)
        for penalty in (.01,.1):
            mat = gram+np.eye(len(y))*penalty
            inv = np.linalg.inv(mat)
            alpha = inv@ y
            # Exact block leave-one-layout-out kernel ridge predictions.
            pred = np.zeros(len(y))
            for seed in np.unique(ids):
                idx = np.flatnonzero(ids==seed)
                pred[idx] = y[idx]-np.linalg.solve(inv[np.ix_(idx,idx)],alpha[idx])
            correct = (pred>=0)==(y>0)
            rates = [correct[y==label].mean() for label in (-1,1)]
            quality = (min(rates),np.mean(rates))
            if best is None or quality>best[0]:
                best=(quality,scale,alpha,rates)
    _,scale,alpha,rates = best
    nearest_dist = np.where(cross,dist,np.inf).min(1)
    weights = dict(mean=torch.from_numpy(mean).float(),std=torch.from_numpy(std).float(),
                   exemplars=torch.from_numpy(x).float(),coef=torch.from_numpy(alpha).float(),
                   scale=float(scale), novelty_distance=float(np.quantile(nearest_dist,.99)*1.25))
    report = dict(training_pairs=len(y),training_layouts=len(set(groups)),base_adequate=int((y>0).sum()),
                  loo_recall_adapt=float(rates[0]),loo_recall_frozen=float(rates[1]),width=float(scale))
    return weights,report


class FrozenFallbackPolicy(nn.Module):
    """A fine-tuned denoiser with an image-only competence gate and its original frozen parameters."""
    def __init__(self, tuned, state):
        super().__init__()
        self.tuned=tuned
        self.cfg=tuned.cfg
        self.base=copy.deepcopy(tuned)
        with torch.no_grad():
            for key,value in state['base_weights'].items():
                self.base.get_parameter(key).copy_(value)
        cal=state['router']
        for key in ('mean','std','exemplars','coef'):
            self.register_buffer(key,cal[key])
        self.scale=cal['scale']
        self.novelty_distance=cal['novelty_distance']

    def base_mask(self,z,goal):
        if goal is None:
            return torch.ones(len(z),device=z.device,dtype=torch.bool)
        goal=goal.expand(len(z),-1)
        x=((describe(z[:,-1],goal)-self.mean)/self.std).clamp(-8,8)
        dist=(x[:,None]-self.exemplars).square().mean(-1)
        return ((-dist/self.scale).exp()@self.coef>=0) | (dist.amin(1)>self.novelty_distance)

    def forward(self,z,x,t,goal=None):
        mask=self.base_mask(z,goal)
        if mask.all():
            return self.base(z,x,t)
        if not mask.any():
            return self.tuned(z,x,t,goal)
        out=torch.empty_like(x)
        out[mask]=self.base(z[mask],x[mask],t[mask])
        out[~mask]=self.tuned(z[~mask],x[~mask],t[~mask],goal.expand(len(z),-1)[~mask])
        return out

    @torch.no_grad()
    def sample(self,z,steps=None,n_steps=10,lag=0,generator=None,*,goal=None,initial_noise=None):
        mask=self.base_mask(z,goal)
        if mask.all():
            return self.base.sample(z,steps,n_steps,lag,generator,initial_noise=initial_noise)
        if not mask.any():
            return self.tuned.sample(z,steps,n_steps,lag,generator,goal=goal,initial_noise=initial_noise)
        # Mixed batches keep the same initial draws and per-token schedule as ordinary sampling.
        return DFPolicy.sample(self,z,steps,n_steps,lag,generator,goal=goal,initial_noise=initial_noise)
