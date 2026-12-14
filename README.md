# Learning pick-and-place motions with EMPSO and Monte Carlo tree search

CIS 6280 · Training track · Four-box stacking

**3.9911 mean peak boxes on public validation.** The agent reached four boxes in 892 of 900 episodes and sustained four in 870. It used 36.38 agent seconds per episode, or 0.897× the measured 16-candidate goal planner on the same H100 PCIe with four workers.

[CVPR report source](report/main.tex) · [Original evaluator JSONs](results/validation-json.zip) · [All scores](results/results.csv) · [Paired comparisons](results/paired-effects.csv) · [Exact commands](results/stage5-commands.txt) · [Training and method](docs/contact_planner/README.md)

| Method | Mean peak boxes | Mean final boxes | Agent seconds |
|---|---:|---:|---:|
| Course single diffusion sample | 1.27 | — | — |
| Course 16-candidate goal planner | 1.41 | — | — |
| Local goal planner for timing | 1.3489 | 1.1067 | 40.57 |
| EMPSO with unrestricted box search | 3.9544 | 3.7144 | 38.26 |
| EMPSO with screened opening search | 3.9678 | 3.9022 | 37.07 |
| EMPSO with screened search and the support correction | **3.9911** | **3.9267** | **36.38** |

The [course references](assignment/planning/README.md#benchmark-to-beat) are published numbers. Every locally measured row averages the same 300 validation layouts with policy samplers 0, 2 and 3. The final planner's three means are 3.9867, 3.9900 and 3.9967. Public validation informed development and configuration selection.

## Inspect the scores on a CPU

With Python 3.13 and NumPy, run the following from the repository root. This reads the original reports from the ZIP. It checks the configuration and episode list, recomputes the course summaries and pairs each comparison by layout and sampler.

```bash
python scripts/validation_results.py --paired
python scripts/training_results.py
```

The training command checks the four candidate fitting pools and recomputes the teacher outcomes. It also prints the development studies used in the report. Add `--denoising` after restoring the policies to repeat the velocity-error measurement on CPU.

The original JSON field `code` records the working checkout at run time, based on `f6883a6` with local edits. This branch contains the actual inference code and model updates. The evaluator JSONs retain their original contents. The controller never loads the reports.

## Run the benchmark

The [setup script](scripts/setup.sh) uses uv and fetches the pinned Sharpa assets. The two released checkpoints and the original goal archive come from the course. The two diffusion updates are stored as binary patches against the supplied policy. Restoration needs Git.

```bash
PYTHON_BIN="$(uv python find 3.13)" bash scripts/setup.sh
source .venv/bin/activate
uvx --from huggingface_hub hf download YongYong/cis6280-stack-world-models-v2 \
  jepa/smwm-c3/model.pt policy/df-smwm-c1-sigma04/policy.pt --local-dir checkpoints
uvx --from huggingface_hub hf download YongYong/cis6280-stack-datasets-v2 --repo-type dataset \
  goals/scripted-val300-every80/goals.npz --local-dir dataset
sha256sum -c docs/contact_planner/weights.sha256
python scripts/benchmark_training.py --restore-only
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/benchmark_training.py --gpu 0 --workers 4 \
  --arms goal upper_opening_options_anchor upper_anchor_unranked
```

The launcher runs [Stage 5](assignment/training/planning/evaluate.py) with 300 scenes, four targets, 1,795 controls, a resolution of 128 per camera and sampler seeds 0, 2 and 3. It uses the same CUDA graph option for every agent. See the [full command list](results/stage5-commands.txt) for the combined command and the individual alternatives. Run either the combined command or the selected individual ones.

## What changes

- **Offline search.** [EMPSO](assignment/training/training/mcts_option_teacher.py) searches physical training replays for short, stable pick-and-place motions. [Distillation](assignment/training/training/mcts_option_fit.py) fits a motion profile and uses AdamW to adapt a diffusion policy to successful trajectories.
- **Planning.** The [tree](assignment/training/planning/option_mcts.py) ranks alternative boxes and approaches with the frozen world model. A [learned order comparison](assignment/training/planning/geometry_order.py) can veto a change of opening box. The visual guide determines later choices. The count and release network can help recognize a third placement in every variant, including the guide-only control. Both the selected planner and its ranking control execute the diffusion block nearest the guide.
- **Observation and control.** [Stereo RGB estimates](assignment/training/planning/stereo_calibration.py), static grasp calibration and an [explicit controller](assignment/training/planning/contact_guide.py) guide contact and recovery. The agent uses supplied RGB goals and its own commands. Simulation states and physical replay labels are used offline. The sampler seed initializes random draws.

The score belongs to the full system. Restricting box search improved sustained success over unrestricted search. The teacher and denoiser controls are separate comparisons. See the [method notes](docs/contact_planner/README.md) for data provenance and limitations.
