# Learning pick-and-place motions with EMPSO and Monte Carlo tree search

CIS 6280 · Training track · Four-box stacking

**Our best joint EMPSO and MCTS system scores 3.9911 mean peak boxes on public validation.** It reaches four boxes in 892 of 900 episodes and holds four without hand contact in 870. The three means are 3.9867, 3.9900 and 3.9967. Mean agent time is 36.38 seconds per episode, or 0.897× the matched goal planner.

[CVPR source](report/main.tex) · [Results](results/results.csv) · [Method progression](results/progression.csv) · [Original evaluator JSONs](results/validation-json.zip) · [Commands](results/stage5-commands.txt) · [Training](docs/contact_planner/README.md)

## From RGB contact guidance to EMPSO and MCTS

MCTS searches over **which box to move** and how to approach it. EMPSO searches over **how to finish the motion** from the starts reached by the planner. The successful trajectories train the motion profile and diffusion policy that the next planner uses.

| Stage | Mean peak | Mean final | Held / 900 |
|---|---:|---:|---:|
| Course diffusion sample | 1.27 | — | — |
| Course goal planner with 16 candidates | 1.41 | — | — |
| RGB contact guidance | 2.8711 | 2.6589 | 301 |
| RGB + MCTS, frozen diffusion | 3.1622 | 2.7522 | 229 |
| EMPSO motion profile and diffusion + MCTS | 3.7378 | 3.2611 | 559 |
| Add the early outcome predictor | 3.8211 | 3.4422 | 636 |
| Add fourth-placement prediction and recovery | 3.8578 | 3.4778 | 666 |
| EMPSO + MCTS with calibrated stereo and ranking at box decisions | 3.9544 | 3.7144 | 791 |
| EMPSO + screened MCTS | 3.9678 | 3.9022 | 859 |
| **EMPSO + screened MCTS + visual support check** | **3.9911** | **3.9267** | **870** |

The first two rows are the [published references](assignment/planning/README.md#benchmark-to-beat). We measured the remaining rows on the 300 public validation layouts with policy seeds 0, 2 and 3. Public validation informed model selection. The [earlier records](results/development.zip) through 3.8578 are development milestones. The frozen MCTS run used an earlier machine. The other four milestones use diagnostic episode records.

The last three rows come from Stage 5 on one H100 PCIe with four workers. On this device the [timing baseline](results/results.csv) reached 1.3489 peak boxes in 40.57 agent seconds. We use this timing for the compute ratio.

## Component ablations

The [ablation table](results/ablations.csv) and [paired comparisons](results/paired-effects.csv) isolate world-model ranking, teacher choice and diffusion tuning. With unrestricted MCTS, changing the teacher from uniform search to EMPSO adds 0.0478 peak boxes and 121 sustained completions. With the EMPSO policy, screening MCTS adds 68 sustained completions over unrestricted search.

In the submitted configuration, removing world-model ranking gives 3.9900 peak boxes and 865 sustained completions. Screened MCTS wins on peak in three episodes, ties in 895 and loses in two. The 95% layout bootstrap interval for the mean difference spans −0.0044 to +0.0078. The strongest evidence for ranking comes from the uniform-search policy, where screening adds 0.0800 peak boxes over the visual guide.

## Inspect the scores on a CPU

With Python 3.13 and NumPy, run the following from the repository root. This reads the original reports from the ZIP. It checks the configuration and episode list, recomputes the course summaries and pairs each comparison by layout and sampler.

```bash
python scripts/validation_results.py --development --paired
python scripts/training_results.py
```

The training command checks the four candidate fitting pools and recomputes the teacher outcomes. It also prints the development studies used in the report. Add `--denoising` after restoring the policies to repeat the velocity-error measurement on CPU.

The original JSON field `code` records the working checkout at run time, based on `f6883a6` with local edits. This branch contains the actual inference code and model updates. The evaluator JSONs retain their original contents. The controller never loads the reports.

## Run public validation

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

## Frozen agent for the held-out run

Our submitted configuration is `upper_opening_options_anchor`. Check out the submitted commit, follow the setup and checkpoint download above, and run the following from the repository root. This verifies the model weights and prints the agent arguments for `evaluate.py`. It needs no validation dataset and runs no episodes.

```bash
python scripts/benchmark_training.py --restore-agent
```

Use the printed checkpoint, world model, kind and config in the course's December 15 command. Supply the new `goals.npz` and keep the course's 100 held-out scenes, seeds 0, 2 and 3, horizon, targets and metric. The repository's `test` split is a different set of scenes. Keep the three original JSON reports separate from validation and submit them by December 17.

Performance and bonus rankings use the mean of the three held-out `mean_max_placed` values. The performance gain is relative to the supplied held-out baseline. Check that mean `agent_s` stays within 3× the baseline planner on the same GPU. Both held-out measurements were pending at code freeze.

## What changes

- **Offline search.** [EMPSO](assignment/training/training/mcts_option_teacher.py) searches physical training replays for short, stable pick-and-place motions. [Distillation](assignment/training/training/mcts_option_fit.py) fits a motion profile and uses AdamW to adapt a diffusion policy to successful trajectories.
- **Planning.** The [tree](assignment/training/planning/option_mcts.py) ranks alternative boxes and approaches with the frozen world model. A [learned order comparison](assignment/training/planning/geometry_order.py) can veto a change of opening box. The visual guide determines later choices. The count and release network can help recognize a third placement in every variant, including the guide-only control. Both the selected planner and its ranking control execute the diffusion block nearest the guide.
- **Observation and control.** [Stereo RGB estimates](assignment/training/planning/stereo_calibration.py), static grasp calibration and an [explicit controller](assignment/training/planning/contact_guide.py) guide contact and recovery. The agent uses supplied RGB goals and its own commands. Simulation states and physical replay labels are used offline. The sampler seed initializes random draws.

The score belongs to the full system. Restricting box search improved sustained success over unrestricted search. The teacher and denoiser controls are separate comparisons. See the [method notes](docs/contact_planner/README.md) for data provenance and limitations.
