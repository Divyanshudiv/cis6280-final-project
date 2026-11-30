# RGB geometric visual servo

`VisualServoAgent` estimates box geometry from the two 128-pixel camera views. It selects a wide base, uses size-conditioned grasp calibration, and checks the lift and placement visually before choosing the next box. It tracks wrist targets by integrating its own commands. It uses fixed camera geometry, the known box inventory and a fixed goal position. It runs on the CPU and loads no world model, diffusion policy or reference trajectory. The contact planner reuses the same visual guide to propose actions. [Controller](../../../../assignment/training/planning/visual_servo.py) · [Shared visual guide](../../../../assignment/training/planning/contact_guide.py)

The original controller averaged **2.47 final boxes** and **2.67 peak boxes**. It ended with at least two boxes on 27 of 30 layouts and met the strict four-box success condition on 3. The controller was frozen before the first six confirmation layouts and evaluated on 24 more without retuning. Each layout was scored once because the controller is deterministic. [Original episode scores](episodes.csv)

Replaying all 10,766 recorded camera observations through the restored controller reproduced every action block, controller phase and visual placement list exactly. A fresh simulator run on layout 100221 also achieved strict four-box success.

## Comparison on the same layouts

These are the first 30 public validation layouts with scene seed at least 100200. The learned planners use sampler seed 0 from their full evaluation runs. Peak is the largest stack reached during an episode. Final is the stack at termination.

| Controller | Mean peak | Mean final |
|---|---:|---:|
| Assignment goal planner | 1.300 | 1.267 |
| RGB geometric visual servo | 2.667 | 2.467 |
| Contact-constrained planner | 2.400 | 2.333 |
| Contact + MCTS | 3.000 | 2.433 |

On these layouts, MCTS reached the highest peak average, and the geometric controller had the highest final average. The planning-track results use all 300 layouts and three sampler seeds. [Full results](../README.md)

## Run the RGB controller

From the repository root, install the environment and hand assets with `bash scripts/setup.sh`. The evaluator renders two camera views and writes the simulator's episode metrics to JSON.

```bash
source .venv/bin/activate
MUJOCO_GL=egl python -m assignment.training.planning.evaluate \
  --kind rgb-servo --start-seed 100200 --scenes 30 --target-count 4 \
  --horizon 1795 --workers 1 --out-dir outputs/rgb-servo
```
