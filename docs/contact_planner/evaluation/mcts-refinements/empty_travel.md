# Faster empty-hand travel with the original MCTS

This treatment increases wrist speed limits by 1.65× while clearing the source, approaching the next box, and moving the empty hand to inspect a placement. Grasp, lift, loaded carry, lowering, release and vertical retreat use their original speeds. MCTS selects the next box, the frozen policy samples actions and the frozen world model ranks them. Only the speed of the RGB-guided action prefixes changes. The initial 16-layout experiment tied for the highest mean peak and delivered nine strict successes versus five for original MCTS. It also had a lower mean final. [Initial screen](README.md)

The follow-up compares the fixed treatment with a new original-MCTS control on 40 layouts outside the original screen, box-order confirmation and archived sensor replay. It uses the next available layouts in the same pre-shuffled public list, policy seeds 2 and 3, and the normal 1,795-step deadline. Each arm uses the same physical GPU for each layout and seed, with treatment order shuffled. This comparison was selected after reviewing the earlier small screens. These 40 layouts had no other treatment evaluations in this follow-up study. They were previously part of the public benchmark.

## Fresh 40-layout comparison

| Planner | Mean peak | Mean final | Reached four | Strict successes | Mean agent seconds |
|---|---:|---:|---:|---:|---:|
| Original MCTS | 3.350 | 3.000 | 42/80 | 27/80 | 29.28 |
| MCTS with faster empty-hand travel | 3.350 | 2.763 | 42/80 | 29/80 | 28.73 |

The paired differences were +0.000 [-0.150, +0.138] peak and -0.237 [-0.562, +0.075] final boxes. Strict success changed by +2.5 percentage points. Intervals are 95% bootstrap intervals over layouts, averaging both seeds before resampling. On the 34 paired episodes where both controllers reached four, faster empty-hand travel reached the fourth layer 110 control steps earlier on average. [Episode scores](transit_confirmation.csv) · [Paired estimates and stage timings](transit_confirmation.json)

The treatment did not meet the peak criterion for a full run.

Use `--kind contact-mcts --configs '{"empty_travel_scale":1.65}'` with the [evaluation command](../../README.md).
