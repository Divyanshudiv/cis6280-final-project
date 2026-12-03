# World Model Gym

This repository contains the MuJoCo dexterous manipulation simulator and the **CIS 6280 course assignment on four-box stacking with a latent world model**. A simulated 22-joint Sharpa Wave five-finger hand mounted on a 3-DoF wrist stage must grasp and stack four boxes (two 55 mm and two 85 mm tall) in a goal zone using only two wrist-camera RGB views.

For a new GPU checkout, start with the setup, one-episode check, best planner configuration and proposed first training experiment in the [GPU handoff](CODEX_HANDOFF.md).

<p align="center">
  <img src="docs/env_demo.gif" width="480" alt="Four-box stacking in VariedBoxEnv (front and side views)" />
</p>

## Course Assignment

Start with **[`assignment/README.md`](assignment/README.md)** for an overview of the task. The assignment offers two tracks:

- **[Planning Track (`assignment/planning/`)](assignment/planning/README.md)** — Keep our pretrained latent world model and action-chunk policy frozen, and design a test-time planner that scores candidate action chunks against visual subgoals. You can run and edit the entire baseline in Google Colab through [`assignment/planning/colab.ipynb`](assignment/planning/colab.ipynb) without local setup.
- **[Training Track (`assignment/training/`)](assignment/training/README.md)** — Build the five-stage pipeline from scratch, covering demonstration collection, world-model pretraining, diffusion-forcing policy training, on-policy predictor finetuning, and parallel closed-loop evaluation. Every stage has a pretrained artifact on Hugging Face so that you can start at whichever stage you want to explore.

## Planning results

The contact planner with Monte Carlo tree search (MCTS) reached **3.162 mean peak boxes** on public validation, using **1.32×** the baseline's mean agent time on matched GPUs. The assignment grades peak stack size and allows up to 3× baseline time.

| Controller | How it chooses actions | Episodes | Mean peak | Mean final |
|---|---|---:|---:|---:|
| Assignment goal planner | Frozen diffusion proposals, world-model distance to the next visual subgoal | 900 | 1.398 | 1.154 |
| RGB geometric visual servo | Two-camera box tracking and calibrated grasp, carry and release commands | 30 | 2.667 | 2.467 |
| Contact-constrained planner | RGB-guided diffusion proposals scored by the frozen world model | 900 | 2.871 | 2.659 |
| Contact + MCTS | World-model search over which box to pick next, followed by contact-constrained planning | 900 | **3.162** | **2.752** |

The 900-episode rows cover 300 layouts and three policy seeds. The baseline's published mean peak is 1.41. The RGB controller is a deterministic, model-free comparison measured on 30 layouts. [Full benchmark and evaluator JSONs](docs/contact_planner/evaluation/README.md) · [All four methods on the same 30 layouts](docs/contact_planner/evaluation/rgb-servo/README.md) · [Reproduction commands](docs/contact_planner/README.md)

Follow-up experiments test box ordering, hand speed and early visual inspection while retaining MCTS and both frozen models. The training proposal uses physical outcomes of competing actions to decide whether to improve the value function, predictor or policy. [Planning experiments](docs/contact_planner/evaluation/mcts-refinements/README.md) · [Training-track design](docs/contact_planner/training_track.md)

## Local Installation

If you are running the training track or evaluating planners locally on Linux or macOS, install [uv](https://docs.astral.sh/uv/getting-started/installation/), then create the Python environment and download the Sharpa Wave hand meshes with the setup script:

```bash
bash scripts/setup.sh
```

Setup uses `uv venv` with `python3` (Python 3.10 or newer) to create `.venv`, then installs the pinned dependencies and this project with `uv pip install`. To choose a different interpreter, run `PYTHON_BIN=python3.12 bash scripts/setup.sh`. An existing `.venv` is reused.

For headless GPU rendering on Linux servers, set `export MUJOCO_GL=egl` before running data collection or evaluation. Interactive viewer scripts and the full simulator specification are documented in:

- **[Simulator Guide (`docs/SIMULATOR.md`)](docs/SIMULATOR.md)** — Local installation, interactive macOS and Linux playback, observation and action spaces, and offscreen rendering.
- **Task and Data Specification ([`docs/SHARPA_BOX_STACKING.md`](docs/SHARPA_BOX_STACKING.md), [`docs/SHARPA_VARIED_BOXES.md`](docs/SHARPA_VARIED_BOXES.md))** — Scene generation, 25-DoF action semantics, support-graph tower scoring, and per-step contact labels.
