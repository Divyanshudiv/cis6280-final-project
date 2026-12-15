# Training and evaluation notes

## Offline motion search

Use the environment and course downloads from the [setup](../../README.md#run-public-validation). The original 24 layouts come from the course training split, beginning at 820000. The first 16 supply fit examples. The other eight support the teacher comparison. These commands collect the MCTS decision points and start a separate fit. The precomputed updates in this branch suffice for evaluation.

```bash
python -m assignment.training.planning.goals --out outputs/box-choice-pilot/goals \
  --split train --start-seed 820000 --scenes 24 --every 80 --stages 4 \
  --horizon 1795 --resolution 128 --gpus 0 --workers 1
python -m assignment.training.training.mcts_option_roots --count 24
CUDA_VISIBLE_DEVICES='' python -m assignment.training.training.mcts_option_teacher --workers 4
python -m assignment.training.training.mcts_option_fit --train-layouts 16 --arms empso random
```

At each eligible start the teacher compares a nominal motion and 24 trials. EMPSO and ordinary PSO use six particles over four populations. Uniform search shares their initial population and request budget. Each particle changes three grasp offsets, clearance, unloaded and loaded travel speed, descent speed, release height, inspection position and visual correction during lowering. Replays use simulator state and target membership to score retention, placement, error and duration. These signals are available only to the offline teacher.

EMPSO and uniform search succeeded on the same 57 fitting starts. EMPSO supplied 588 overlapping 80-control windows, uniform search 665. The goal projection and rank-eight attention updates use 200 AdamW steps, batch size 32, learning rate 0.0001 and training seed 63245. The world model stays frozen. The [student](../../assignment/training/training/swarm_student.py) merges the updates into the deployed weights.

## Other learned components

The compact [training records](../../training_records) contain the physical scores and visual features used by the auxiliary regressions. No validation data are required. To refit these small models to a new directory, run

```bash
python -m assignment.training.training.fit_decisions
```

- The early predictor fits within-start differences from 65 eligible starts on the same 16 training layouts. The original early search records lacked the blue indicator. The profile regression uses the recomputed visual features. The early predictor preserves its original inactive indicator.
- The [fourth-placement search](../../assignment/training/training/fourth_feedback.py) supplied 60 eligible starts in a separate pool of 64 training layouts. The deployed selector uses 24 bootstrap predictors.
- The [order teacher](../../assignment/training/training/order_teacher.py) compares all 24 box permutations. The opening score fits 64 layouts using the nominal setting and four perturbed support positions. The [protocol](evaluation/order-teacher-protocol.json) describes training and the 32 reserved layouts.
- The stereo model fits 4,096 training scenes with RGB images and simulator geometry labels. An additional 512 were used to choose the representation and regularization. A further 512 were reserved for checking.

```bash
export CUDA_VISIBLE_DEVICES='' PYTORCH_NVML_BASED_CUDA_CHECK=1
export LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
python -m assignment.training.training.calibration_data --workers 4
python -m assignment.training.training.calibration_fit --fit --evaluate check --workers 4
```

## Online decisions

The controller sees the two camera views, initial RGB observation, supplied RGB subgoals and its own action history. It uses fixed camera calibration, reset slots and wrist offset, box inventory, target position, joint limits and size-dependent hand poses. It integrates the commands it issued. A scripted sequence handles grasp, transport, release and recovery. One phase-specific rule speeds up the last motion after control 1,395. A color vote may confirm placement even if localization is poor. Above an existing support, the planner preserves the previous target if the fitted center fails the existing 45 mm horizontal or 35 mm vertical test. The [initial study](evaluation/inspection-protocol.json) and [follow-up](evaluation/inspection-followup-protocol.json) used separate training cohorts.

The [agent factory](../../assignment/training/planning/geometry_order.py) resolves the trained bundle next to the restored policy. With world-model ranking enabled, the planner evaluates two levels of diffusion-completed actions. The root chooses a box and the second level distinguishes two approaches. Only the screened opening may override the guide. The matched control omits forecasts. Both choose a five-control block by distance to the visual guide.

## Provenance

The three [fixed scoring networks](../../assignment/training/planning/contact_score.py) for count and release, manipulation stages and branch value were trained offline using simulator-derived labels in earlier work on this project. Their weights are unchanged from commit `9e25c9e`. Their original scene lists and fitting scripts are unavailable in this checkout. The new fits used the training split. Public validation informed model selection and error analysis. Treat the 900 episodes as public development results.

The [reference evaluator](evaluation/stage5-9540172.txt) records the course source. The working evaluator adds agent types, connects them to the existing reset interface, and writes extra metadata and final counts. Scene selection, policy seeds, horizon, target, timing and the mean peak metric retain the course definitions. The [original report files](../../results/validation-json.zip) are separate from the model assets.

## Reproducing the training checks

Run these commands from the repository root. The first reads the original search records and the supporting measurements. The second uses the released and restored policies for a fresh CPU measurement on the saved initial windows of 24 successful training attempts outside the fit.

~~~bash
python scripts/training_results.py
python scripts/benchmark_training.py --restore-only
python scripts/training_results.py --denoising
~~~

[The measurement file](../../training_records/diagnostics.json.gz) stores the early predictor decisions, stereo check summary and paired outcomes for the other development studies. Each episode entry gives peak count, final count, sustained success and first time reaching four, with a null time for a miss. The early comparison records success and duration. The ordering check includes the [exploratory controls](evaluation/order-controls-protocol.json). Its guide, unrestricted tree, screened tree and two opening controls share the same 96 layouts. In the support study only episodes with possible interventions and 24 additional checks needed paired replay. The remaining unchanged entries reuse the original outcomes. These records are separate from the official evaluator reports.

[The fresh replication protocol](evaluation/final-replication-protocol.json) specifies a separate CPU experiment on 300 training layouts using sampler 2. The replication code fixes the support rule chosen in the earlier studies. It uses the four matching motion and ranking configurations, including the same support check with each. It can be rerun with Mesa's software EGL implementation as follows.

~~~bash
export CUDA_VISIBLE_DEVICES='' PYTORCH_NVML_BASED_CUDA_CHECK=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
python -m assignment.training.planning.goals --split train --start-seed 7834000 --scenes 300 \
  --every 80 --stages 4 --horizon 1795 --resolution 128 --workers 4 --out outputs/final-replication-v1/goals
python -m assignment.training.training.final_replication --workers 4
python scripts/training_results.py --replication-dir outputs/final-replication-v1
~~~

The auxiliary studies listed above use the training split. Public validation results informed design and configuration choices. The agent has no access to the evaluator reports or training records during an episode.

## Development history

The [progression table](../../results/progression.csv) summarizes five earlier stages followed by the three joint Stage 5 systems. To reproduce the numbers directly from the stored outcomes, use

~~~bash
python scripts/validation_results.py --development
~~~

[Development evidence](../../results/development.zip) includes all six original JSONs for the older goal planner and frozen contact MCTS, plus the scoring fields of four 900-episode diagnostic runs. The earlier goal planner used 27.41 agent seconds per episode, and frozen contact MCTS used 36.20 seconds, a ratio of 1.321. The other four rows used the research rollout wrapper, so we exclude them from the matched compute comparison. The diagnostic sequence starts with visual contact guidance, then adds EMPSO motion and diffusion to MCTS, early outcome prediction and fourth-placement recovery. For the last three methods the H100 runs use calibrated vision and rank at box decisions.

The earlier evaluator settings are shown here. Rerunning them on a different device or a later revision can change the results.

~~~bash
policy=checkpoints/policy/df-smwm-c1-sigma04/policy.pt
world=checkpoints/jepa/smwm-c3/model.pt
goals=dataset/goals/scripted-val300-every80/goals.npz
benchmark=(--world-model "$world" --goals "$goals" --split val --start-seed 100000
           --scenes 300 --target-count 4 --horizon 1795 --sample-seeds 0 2 3 --gpus 0 --workers 1)
python -m assignment.training.planning.evaluate "$policy" "${benchmark[@]}" \
  --kind goal --configs '{"candidates":16,"generate":16,"execute":1,"tau":0.25}' \
  --out-dir outputs/goal-benchmark
python -m assignment.training.planning.evaluate "$policy" "${benchmark[@]}" \
  --kind contact-mcts --configs '{}' --out-dir outputs/mcts-benchmark
~~~
