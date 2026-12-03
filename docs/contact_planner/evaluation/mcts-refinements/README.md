# Refining the frozen contact MCTS planner

The incumbent reached 3.162 mean peak boxes and 2.752 mean final boxes on the full public benchmark. In the 347 episodes that reached four boxes, the median first four-box stack came at control step 1,760 with a deadline of 1,795. The search forecasts eight seconds of approach and grasp. Its choice of box also affects the remaining time and the support available to later layers. [Incumbent measurements](../performance.json)

**Keep the original contact MCTS for the benchmark.** The follow-up ran 448 complete CUDA episodes and 24 exploratory CPU episodes. The box-order bonus changed mean peak by −0.050 and mean final by +0.025 on 80 matched pairs. Faster empty-hand travel, tested on 80 pairs from a separate set of 40 layouts, changed peak by zero and final by −0.238. It reached the fourth box 110 control steps earlier on average in the 34 pairs where both planners reached four. Neither comparison established a higher peak, so the existing 900-episode MCTS run is the best validated result. [Box-order comparison](confirmation.csv) · [Empty-hand travel comparison](empty_travel.md)

The [study archive](study_archive.zip) includes all 472 per-episode records, with guide events and carry-tree decisions where recorded. It also includes the study protocol, the visual landing and carry-tree implementations, and the original cohort and analysis scripts. To recompute the box-order comparison from these records, run the following from the repository root in the project environment. The analysis writes its summary under `outputs/`.

```bash
python -m zipfile -e docs/contact_planner/evaluation/mcts-refinements/study_archive.zip outputs/mcts-study-replay
python outputs/mcts-study-replay/analyze.py confirmation
```

## Development screen

The study also tests whether the frozen model and two-camera evidence can end a placement inspection early, giving MCTS more time to attempt the next layer. [Adaptive inspection and physical replay](inspection.md)

The carry-speed pilot also motivated a GPU comparison of a fixed moderate speed and a second MCTS tree with a lower speed limit. [Carry-speed experiments](carry.md)

The faster empty-hand treatment tied for the best peak in the initial screen and kept the loaded hand at normal speed. It received a separate paired comparison on 40 further layouts. [Empty-hand travel experiment](empty_travel.md)

A confirmation qualified for a full run if its peak gain had a positive lower 95% bound, or if its estimated peak improved and the final-count gain had a positive lower bound. A peak gain of at least 0.10 with a wider interval also qualified for a larger precision check. The checkpoint and goal-archive checksums were verified. [Artifact hashes](../../weights.sha256)

The screen used 16 public layouts chosen by shuffling the sorted 300-layout list with seed 20261202 and taking the first 16, with policy sampler seed 0. Every arm ran a complete episode on the same physical GPU for a given layout, using NVIDIA EGL and the assignment evaluator. The frozen StackJEPA predictor, encoder, diffusion denoiser and three existing score heads were identical in every arm. Each planner ran the original two-level box and grasp-continuation UCT, sampled actions from the policy, scored their predicted trajectories and executed one action block. Runtime observations were RGB and previous commands.

| Treatment | Change | Mean peak | Mean final | Strict four-box successes |
|---|---|---:|---:|---:|
| Original MCTS | Released project settings | 3.375 | 3.125 | 5/16 |
| Box-order bonus | Add an RGB-estimated support term to the UCT return | 3.625 | 3.500 | 6/16 |
| Faster empty-hand travel | Scale wrist speed limits by 1.65 during clearance, approach and inspection | 3.625 | 3.000 | 9/16 |
| Travel and box order | Apply both changes | 3.500 | 2.875 | 8/16 |
| Visual landing correction | Aim within the estimated overlap of prior layers and update the in-hand offset while the box is visibly above its support | 3.188 | 3.188 | 6/16 |

For each available box, the ordering bonus is `0.85 × (0.55 × relative width + 0.45 × relative shortness)`. Width is measured above the narrowest alternative in units of 10 mm. Shortness is measured below the tallest alternative in units of 30 mm. The two dimensions come from the existing calibrated RGB estimator. Each simulated leaf adds this bounded bonus to its frozen world-model return before UCT backs it up. The search can still choose a narrower or taller box. The change adds no diffusion calls or world-model transitions.

Peak was the selection metric, with final count breaking ties. Faster travel reached four about 122 control steps earlier on the seven layouts where it and the incumbent both reached four. Its lower mean final count illustrates the cost of optimizing time alone. The box-order treatment was selected for an independent comparison on the next 40 layouts, using sampler seeds 2 and 3. The screen's 95% paired intervals include zero for both its peak gain and its final gain. The public layouts are disjoint within this study and were also part of earlier full-benchmark evaluations. [Screen episode scores](screen.csv) · [Paired estimates and layout-level intervals](paired_results.json)

## Confirmation

Each arm ran 80 episodes on 40 additional layouts with sampler seeds 2 and 3. Arm order was shuffled within each layout and seed. Intervals below are 95% paired bootstrap intervals over layouts, averaging both seeds before resampling.

| Planner | Peak | Final | Strict successes | Mean agent seconds | Peak difference [95% interval] | Final difference [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| Original MCTS | 3.075 | 2.775 | 21/80 | 34.54 | — | — |
| MCTS with box-order bonus | 3.025 | 2.800 | 23/80 | 34.59 | -0.050 [-0.237, +0.150] | +0.025 [-0.250, +0.300] |

[Confirmation episode scores](confirmation.csv) · [Full paired estimates](paired_results.json)

The bonus changed the first selected box in only one of the 80 confirmation pairs. The complete sequence of attempted boxes differed in 39 pairs, which can also happen when earlier grasps have different outcomes. The bonus did not meet the full-run criterion. To reproduce the comparison use `--kind contact-mcts --configs '{"support_weight":0.85}'`.

## Carry-speed search

A separate eight-layout pilot tested whether the tree could choose a carry speed after a verified lift. All arms used the original box-choice MCTS and faster empty-hand travel. The added tree tried 1×, 1.5× and 2× lateral carry speed, with a second decision to continue or brake. Near the support each option slowed back to nominal. The frozen policy completed action prefixes and the frozen world model predicted the consequences. Each real carry used the chosen option with camera feedback. This probe used CPU inference and Mesa software rendering. Its scores and timing apply to that backend.

| Carry controller | Mean peak | Mean final | Strict successes |
|---|---:|---:|---:|
| Nominal carry | 3.250 | 3.000 | 2/8 |
| Fixed 1.5× carry | 3.625 | 3.625 | 5/8 |
| Two-level carry UCT | 3.375 | 2.875 | 2/8 |

The added tree chose above-nominal speed at 27 of 32 decisions. [Carry pilot episode scores](carry.csv)
