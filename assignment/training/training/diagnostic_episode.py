"""Offline copy of the Stage 5 loop for training experiments and physical labels.

Supports injecting an experimental agent and recording diagnostics after a decision.
The official evaluator never imports this module.
"""

from pathlib import Path
import time

import numpy as np

from assignment.training.planning.evaluate import make_agent, scene_goal_frames


def run_episode(job, *, agent=None, after_decision=None):
    kind, checkpoint, world_model, config, seed, task_kwargs, resolution, video, goals, sample_seed = job
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.signals import row_hand_parts, row_lifted
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    if agent is None:
        agent = make_agent(kind, checkpoint, world_model, config)
    episode_seed = seed + 1_000_000*sample_seed
    goal_frames = None
    if kind in ('goal', 'contact', 'contact-mcts'):
        goal_frames, init_frame = scene_goal_frames(goals, seed)
        agent.reset(goal_frames, init_frame, episode_seed)
    elif kind == 'rgb-servo':
        agent.reset()
    else:
        agent.reset(episode_seed)
    task = TaskConfig(**task_kwargs)
    env = StackTaskEnv(task, seed)
    env.reset(('init', seed))
    env.env.resolution = resolution
    max_placed, first_placement, ground, info, success = 0, None, 0, {}, False
    touched = lifted = 0
    stage_steps = []
    frames, start, agent_s = [], time.time(), 0.
    for step in range(task.horizon):
        if step % STRIDE == 0:
            frame = np.concatenate(list(env.env.render()), axis=1)
            t0 = time.time()
            block = agent.step(frame)
            agent_s += time.time()-t0
            if after_decision is not None:
                after_decision(step, env)
            if video:
                frames.append(frame if goal_frames is None else
                              np.concatenate([frame, goal_frames[min(agent.index, len(goal_frames)-1)]], axis=0))
        _, _, terminated, truncated, info = env.step(block[step % STRIDE])
        while len(stage_steps) < info['placed']:
            stage_steps.append(step+1)
        ground += info['ground']
        row = env.env.history[-1]
        touched += bool((row_hand_parts(row)[0] >= 2).any())
        lifted += bool((row_lifted(row) & ~env.members).any())
        if info['placed'] > max_placed and first_placement is None:
            first_placement = step+1
        max_placed = max(max_placed, info['placed'])
        if terminated or truncated:
            success = bool(info['success'])
            break
    env.close()
    if video:
        from assignment.training.data.recording import write_video
        Path(video).parent.mkdir(parents=True, exist_ok=True)
        write_video(Path(video), [f[None] for f in frames], STRIDE)
    goal_info = dict(goal_index=agent.index, goals=len(goal_frames)) if goal_frames is not None else {}
    return dict(scene_seed=seed, success=success, steps=step+1, max_placed=int(max_placed), **goal_info,
                final_count=int(info.get('count', 0)), first_placement_step=first_placement, ground_falls=int(ground),
                grasp_steps=int(touched), lifted_steps=int(lifted), stage_steps=stage_steps, agent_s=round(agent_s, 1),
                seconds=round(time.time()-start, 1))
