# Contact-constrained planning

On the assignment's public 300-layout validation set, the planner averaged **2.871 peak boxes** and **2.659 final boxes**. It used the frozen StackJEPA world model and Diffusion Forcing policy. The published goal planner averaged 1.41 peak boxes. The aggregate difference is +1.46 peak boxes. Some public layouts were used in earlier development. [Published benchmark](../../assignment/planning/README.md#benchmark-to-beat)

| Policy seed | Layouts | Mean peak | Mean final | Ended with ≥2 | Strict four-box success |
|---|---:|---:|---:|---:|---:|
| 0 | 300 | 2.873 | 2.633 | 254 | 97 |
| 2 | 300 | 2.927 | 2.697 | 262 | 102 |
| 3 | 300 | 2.813 | 2.647 | 259 | 102 |
| All | 900 episodes | 2.871 | 2.659 | 775 | 301 |

Peak is the maximum number placed during an episode. Final is the tower count at termination. Strict success requires four boxes and ten consecutive released control steps. The 95% layout-bootstrap intervals are [2.761, 2.979] for mean peak and [2.550, 2.768] for mean final. [All episode scores](episodes.csv) · [Aggregate and per-seed metrics](summary.json) · [Original per-episode JSONs](original_episode_json.zip)

The original 900-episode run called the assignment evaluator’s episode function from a resumable runner and saved one JSON per episode, including `agent_s`. The ZIP preserves those records byte for byte.

## How the planner works

Every five control steps, a calibrated two-camera RGB guide selects a target box and estimates an approach, grasp, carry or release command. The frozen policy samples eight unconstrained sequences and completes eight slightly noised, two-block guide prefixes at different speeds. When visual initialization is unavailable it supplies all sixteen sequences directly. The world model rolls out each sequence for sixteen blocks. The planner scores predicted placement progress, loss of existing boxes, latent distance to the active subgoal and predicted branch outcome. It selects among candidates whose immediate command is close to the guide, always retaining at least four. It executes one block and observes again. Runtime inputs are images and the controller's own action history. The guide uses static camera and hand calibration, and the three bundled score heads were fitted offline with simulator-derived labels. [Planner](../../assignment/training/planning/constrained_contact_planning.py) · [Score heads](../../assignment/training/planning/contact_score.py)

## Reproduce on a CUDA server

From a fresh clone, install the hand assets and download the two released checkpoints and public goal images. The three auxiliary score heads are included with the code. [Assignment artifacts](../../assignment/training/README.md)

```bash
bash scripts/setup.sh
source .venv/bin/activate
hf download YongYong/cis6280-stack-world-models-v2 \
  jepa/smwm-c3/model.pt policy/df-smwm-c1-sigma04/policy.pt --local-dir checkpoints
hf download YongYong/cis6280-stack-datasets-v2 --repo-type dataset \
  goals/scripted-val300-every80/goals.npz --local-dir dataset
sha256sum -c docs/contact_planner/weights.sha256
export MUJOCO_GL=egl
python -m assignment.training.planning.evaluate \
  checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
  --world-model checkpoints/jepa/smwm-c3/model.pt \
  --goals dataset/goals/scripted-val300-every80/goals.npz \
  --kind contact --scenes 300 --target-count 4 --horizon 1795 \
  --sample-seeds 0 2 3 --gpus 0,1 --workers 2 --out-dir outputs/contact
```

To reproduce MCTS, change the last command to use `--kind contact-mcts` and `--out-dir outputs/contact-mcts`. Use the GPU indices available on the host. On Linux hosts with multiple EGL vendors, setting `__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json` selects NVIDIA EGL when that vendor file exists. The original run used NVIDIA EGL, CUDA, two RTX 4000 Ada GPUs and the original task deadline. Average the three equal-size seed reports. The assignment's published planner uses `--kind goal --configs '{"candidates":16,"generate":16,"execute":1,"tau":0.25}'` with the same inputs and scenes. The geometric comparison needs only the hand assets. [Run the RGB controller](evaluation/rgb-servo/README.md)

## Training on the new server

The proposed first experiment measures whether MCTS overlooks successful branches or needs better diffusion proposals. It uses training layouts visited by the planner. [Training-track experiment design](training_track.md)

The original five-stage pipeline is included. Stage 4 adapts the predictor while freezing the image encoder. For the released-data procedure, fetch the on-policy rollout shards and Stage 2 initializer, then follow the training track's Stage 4 command. The Stage 4 trainer uses one GPU per run. Stage 2 supports distributed training with `torchrun`. For contact-specific Stage 4 training, the released collector would need to record alternatives proposed by the new planner on training layouts. The 900 benchmark records contain evaluation metrics. [Training instructions and artifact downloads](../../assignment/training/README.md)

To reproduce the assignment's predictor training on the new host, run from the activated project environment. Choose a fresh output directory for each run.

```bash
hf download YongYong/cis6280-stack-datasets-v2 --repo-type dataset --local-dir dataset \
  --include "onpolicy-smwm-c3/*"
hf download YongYong/cis6280-stack-world-models-v2 jepa/smwm-c3/pretrain.pt --local-dir checkpoints
CUDA_VISIBLE_DEVICES=0 python -m assignment.training.training.finetune_onpolicy \
  --data dataset/onpolicy-smwm-c3 --init checkpoints/jepa/smwm-c3/pretrain.pt \
  --goals dataset/goals/scripted-val300-every80/goals.npz --out outputs/stage4-reproduction
```

## Option search

The optional `--kind contact-mcts` uses a shallow tree to select the next box before the frozen contact planner executes the grasp. On 900 episodes, it averaged 3.162 peak and 2.752 final boxes at 1.32× the baseline’s mean agent time. [Paired comparison and evaluator JSONs](evaluation/README.md)

The follow-up study ran 448 additional CUDA episodes with the same frozen models. The box-order bonus and faster empty-hand travel both fell short of a repeatable peak improvement. A second tree for carry speed and earlier visual inspection also fell short in screening. Use the original MCTS configuration for the reported benchmark. [MCTS refinements and episode scores](evaluation/mcts-refinements/README.md)
