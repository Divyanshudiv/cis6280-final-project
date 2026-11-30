# Planning performance on public validation

The assignment grades the average peak stack size. Each row averages 900 episodes from 300 layouts with sampler seeds 0, 2 and 3. Runtime is the mean evaluator `agent_s` per episode. The baseline used the same physical GPU for every matching layout and sampler seed. The published reference for points is 1.41.

| Configuration | Mean peak | Mean final | Mean agent seconds | Runtime ratio | Planning points before bonus |
|---|---:|---:|---:|---:|---:|
| Published goal configuration (local rerun) | 1.398 | 1.154 | 27.41 | 1.00× | 10/20 |
| Contact | 2.871 | 2.659 | 37.53 | 1.37× | 20/20 |
| Contact + MCTS | 3.162 | 2.752 | 36.20 | 1.32× | 20/20 |

[Machine-readable comparison with per-GPU measurements](performance.json) · [Native baseline JSONs](goal/) · [Original contact episode records](../original_episode_json.zip)

The original contact run saved one JSON per episode through a resumable wrapper around the assignment evaluator. Native rerun reports in this directory were written by the evaluator itself.

MCTS changed mean peak by +0.291 and mean final by +0.093. The 95% paired layout-bootstrap intervals were [+0.194, +0.388] for peak and [-0.022, +0.209] for final. MCTS reached three or more boxes in 725 of 900 episodes, compared with 524 for contact alone. Strict four-box successes fell from 301 to 229. [Native MCTS JSONs](contact-mcts/)

The geometric visual servo comparison used 30 layouts and ran directly from RGB and static calibration. [Results for all four controllers on those layouts](rgb-servo/README.md)
