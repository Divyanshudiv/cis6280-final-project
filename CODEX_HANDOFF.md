# GPU handoff for four-box stacking

Start with `--kind contact-mcts --configs '{}'`. On the 300 public validation layouts with policy seeds 0, 2 and 3, this configuration averaged **3.162 peak boxes**, **2.752 final boxes** and **36.20 agent seconds per episode**. The matched goal planner averaged 27.41 agent seconds, so MCTS used **1.32×** baseline time and earned **20/20 before bonus** under the stated planning rubric. The contact planner alone had more strict four-box successes (301/900 versus 229/900 for MCTS). Peak stack size is the graded metric. [Performance and original evaluator JSONs](docs/contact_planner/evaluation/README.md)

## Set up a Linux GPU checkout

Use a GPU node with an NVIDIA driver, EGL and `uv`. The benchmark host used Python 3.13, PyTorch 2.14 with CUDA 13.0, and NVIDIA RTX 4000 Ada GPUs. Run the commands from the repository root after cloning. The setup script installs the pinned dependencies and fetches the Sharpa hand meshes, including the STL files the simulator needs. It retries interrupted transfers and reuses completed files when rerun. [Setup script](scripts/setup.sh)

```bash
git clone https://github.com/Divyanshudiv/cis6280-final-project.git
cd cis6280-final-project
nvidia-smi
uv python install 3.13
PYTHON_BIN="$(uv python find 3.13)" bash scripts/setup.sh
source .venv/bin/activate

hf download YongYong/cis6280-stack-world-models-v2 \
  jepa/smwm-c3/model.pt policy/df-smwm-c1-sigma04/policy.pt --local-dir checkpoints
hf download YongYong/cis6280-stack-datasets-v2 --repo-type dataset \
  goals/scripted-val300-every80/goals.npz --local-dir dataset
sha256sum -c docs/contact_planner/weights.sha256

export MUJOCO_GL=egl
if [[ -f /usr/share/glvnd/egl_vendor.d/10_nvidia.json ]]; then
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
fi
python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable in this environment"; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
```

The checksum command verifies the two supplied checkpoints, the public goal images and the three contact score heads included in Git. The supplied world model and diffusion policy stay frozen during planning. The score heads were fitted offline using simulator-derived labels. At evaluation time the planner uses camera images, the provided visual subgoals and its own action history. [Planner and calibration](docs/contact_planner/README.md)

## Run one episode, then reproduce the benchmark

In the same activated shell, run one complete episode on physical GPU 0 (replace the index if your allocation differs). This checks both models, the hand assets, headless rendering and the evaluator together.

```bash
policy=checkpoints/policy/df-smwm-c1-sigma04/policy.pt
world=checkpoints/jepa/smwm-c3/model.pt
goals=dataset/goals/scripted-val300-every80/goals.npz

python -m assignment.training.planning.evaluate "$policy" \
  --world-model "$world" --goals "$goals" --kind contact-mcts --configs '{}' \
  --split val --start-seed 100000 --scenes 1 --target-count 4 --horizon 1795 \
  --sample-seeds 0 --gpus 0 --workers 1 --out-dir outputs/handoff-smoke
```

Open the JSON in `outputs/handoff-smoke/`. It should show `kind` equal to `contact-mcts`, one episode, and a positive `episodes[0].agent_s`. A single scene checks the installation. The full public comparison takes 900 episodes per planner. Run the two commands sequentially on the same GPU with one worker to measure the timing ratio on the new hardware. Keep the evaluator's original JSONs for submission.

```bash
benchmark=(--world-model "$world" --goals "$goals" --split val --start-seed 100000
           --scenes 300 --target-count 4 --horizon 1795 --sample-seeds 0 2 3
           --gpus 0 --workers 1)
python -m assignment.training.planning.evaluate "$policy" "${benchmark[@]}" \
  --kind goal --configs '{"candidates":16,"generate":16,"execute":1,"tau":0.25}' \
  --out-dir outputs/goal-benchmark
python -m assignment.training.planning.evaluate "$policy" "${benchmark[@]}" \
  --kind contact-mcts --configs '{}' --out-dir outputs/mcts-benchmark
```

Each command writes one JSON per policy seed. Average `episodes[].max_placed` for the graded score, `episodes[].final_count` for the tower at termination and `episodes[].agent_s` for latency. The original three-seed reports are already in Git. [MCTS reports](docs/contact_planner/evaluation/contact-mcts/) · [Matched goal reports](docs/contact_planner/evaluation/goal/)

## Where to resume research

The box-order bonus, faster empty-hand travel, alternative landing target, carry-speed tree and early visual inspection were tested with the two frozen models. None established a higher mean peak than the original MCTS. The study archive contains the episode records and experimental code. The RGB-only visual servo is a separate geometric comparison with 2.467 mean final boxes on 30 layouts. [MCTS refinement results and archive](docs/contact_planner/evaluation/mcts-refinements/README.md) · [RGB-only comparison](docs/contact_planner/evaluation/rgb-servo/README.md)

**The first proposed training experiment is to measure where the fourth placement fails.** In 228 of the 378 episodes that peaked at three, the planner had at least 522 control steps left when it reached three. That was the median time to add the fourth box in runs that succeeded in reaching four. [Training-track design and evidence](docs/contact_planner/training_track.md)

1. Extend the released on-policy collector to follow the incumbent MCTS on **training layouts**. It currently follows a single diffusion proposal and saves candidate latents. Generate training goals with `assignment.training.planning.goals --split train`, keeping the public 300-layout archive for evaluation. [Collector](assignment/training/data/collect_onpolicy.py) · [Goal generator](assignment/training/planning/goals.py)
2. With both models still frozen, sample 160 decision states across layouts and replay eight alternative continuations per state from identical simulator and planner state. Record physical outcomes for grasp, carry, landing and retention after release. Hold out entire layouts when checking candidate coverage and ranking.
3. If the alternatives rarely succeed, improve the diffusion proposals. If viable alternatives score poorly on **observed** outcome latents, train a branch value or ranking head. If they rank well on observed latents but poorly on **imagined** ones, finetune the predictor. Use the larger machine first for independent collection workers. The existing Stage 4 trainer uses one GPU per run. [Experiment design and ablations](docs/contact_planner/training_track.md)

These MCTS-specific training steps are proposals. For the assignment's existing Stage 4 reproduction, `jepa/smwm-c3/pretrain.pt` is the initializer and `onpolicy-smwm-c3/` contains the training shards. `jepa/smwm-c3/model.pt` is the released Stage 4 result used by the incumbent. [Stage 4 commands](docs/contact_planner/README.md#training-on-the-new-server)
