# Carry speed while retaining box-choice MCTS

The added carry-speed tree selected 2× speed on 24 of 32 decisions in the eight-layout CPU pilot. The fixed 1.5× controller had the highest mean peak and final stack. Both use the original box-choice tree. This prompted two NVIDIA tests using identical slower motion near the tower. One fixes the carry speed at 1.5×. The second offers 1×, 1.25× or 1.5× to UCT, with three speed options, two braking continuations each, and 12 leaf evaluations after an eligible confirmed lift. The original tree still decides which box to grasp. In every arm the frozen policy supplies action chunks and the world model scores predicted trajectories. [CPU pilot and original screen](README.md)

## Development screen

Sixteen public layouts at seed 0. Eight were used for the CPU carry pilot. The final eight had no prior carry-speed trial. The original MCTS and nominal-carry GPU controls came from the same development screen on matching physical GPUs.

| Planner | Mean peak | Mean final | Strict successes | Mean agent seconds | Peak difference [95% interval] | Final difference [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| Original MCTS | 3.375 | 3.125 | 5/16 | 29.16 | — | — |
| Faster empty-hand travel, nominal carry | 3.625 | 3.000 | 9/16 | 30.32 | +0.250 [-0.188, +0.625] | -0.125 [-0.688, +0.438] |
| Faster empty-hand travel, fixed 1.5× carry | 3.375 | 2.750 | 6/16 | 28.74 | +0.000 [-0.375, +0.375] | -0.375 [-1.000, +0.188] |
| Faster empty-hand travel, carry UCT capped at 1.5× | 3.312 | 3.062 | 7/16 | 30.79 | -0.062 [-0.438, +0.312] | -0.062 [-0.562, +0.438] |

On the eight layouts absent from the CPU pilot, peak/final means were 3.500/3.375 for original mcts, 3.750/3.375 for faster empty-hand travel, nominal carry, 3.750/2.750 for faster empty-hand travel, fixed 1.5× carry, 3.625/3.500 for faster empty-hand travel, carry uct capped at 1.5×.

The capped tree chose speeds 1× on 13 carries, 1.25× on 2 carries, 1.5× on 48 carries.

[Episode scores](carry_gpu_screen.csv) · [Layout-paired estimates](carry_gpu_paired.json)

The fixed-speed arm can be run with `--kind contact-mcts --configs '{"empty_travel_scale":1.65,"carry_speed":1.5}'`. Omit `carry_speed` to reproduce the faster empty-hand control. [Evaluation command](../../README.md)
