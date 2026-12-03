# Ending an inspection when the cameras confirm the placement

The original planner releases the box, lifts the hand vertically, flies to a fixed inspection pose and waits before checking the tower. At the first three layers this excursion consumes time the fourth placement could use. The experimental planner starts the usual 15-step settle as soon as two successive camera observations support the placement. MCTS then selects the next box after the ordinary visual verification. The frozen diffusion policy and StackJEPA still generate and score action chunks at every decision.

The hand must have completed its normal release and retreat, with at least ten control steps of inspection. The frozen count head must assign at least 0.85 probability to the expected layer count or higher and at least 0.80 to release. Both views must show the expected box color on five or more pixels of a five-by-five patch near the top of the new layer. Failed attempts and the final four-box hold follow the original procedure. These thresholds were fixed before replaying the archived trajectories. All 16 CUDA development layouts are disjoint from the replay layouts.

## Replay against physical labels

The archived trajectories contain 24 contact-planner episodes from 12 layouts, with camera frames, observed encoder latents and the actions actually executed. Replaying the original guide reproduced its phase on all 8,557 frames. The early condition fired on 64 of 71 eligible completed inspections. In all 64 cases, the simulator confirmed the expected box count and release at that moment. The median lead over the recorded transition to settling was 35 control steps. This replay measures when the signal was available. Only a live run measures how taking the shortcut affects the next grasp. [Per-attempt observations](inspection_gate_audit.json)

## Development screen

The same 16 development layouts and seed 0 used for the other planning treatments. The original MCTS controls were recorded earlier on the same GPUs. Each episode ran to strict success or the 1,795-step deadline.

| Planner | Mean peak | Mean final | Strict successes | Mean agent seconds |
|---|---:|---:|---:|---:|
| Original MCTS | 3.375 | 3.125 | 5/16 | 29.16 |
| MCTS with early inspection | 3.312 | 3.062 | 6/16 | 29.23 |

The planner shortened 43 inspections in 16 episodes. The paired changes in peak and final boxes were -0.062 [-0.438, +0.375] and -0.062 [-0.750, +0.625] respectively, with 95% intervals resampled over layouts. [Episode scores](inspection_screen.csv)

On all 16 layouts, both arms made their first placement before beginning any inspection. The timing of that first placement already differed in 15 pairs, with a median absolute gap of 6.5 control steps. Small GPU screens therefore include variation from repeated runs of this setup. The observed peak and final intervals both include zero.

The evaluator accepts this treatment as `--kind contact-mcts --configs '{"early_inspection":true}'`. [Full benchmark command](../../README.md)
