# UMA: Unified Motion-Action Modeling for Heterogeneous Robot Learning

**CoRL 2026**

[Yunhao Cao](https://www.quantumcookie.xyz/)\*, Shitong Liu\*, [Chao Feng](https://cfeng16.github.io/)\*, Meryl Zhang,
[Xuanchen Lu](https://xuanchenlu.com/), [Andrew Owens](https://andrewowens.com/), [Kuan Fang](https://kuanfang.github.io/)

Cornell University &nbsp;&middot;&nbsp; \* equal contribution

[**Website**](https://uma-manipulation.github.io) &nbsp;|&nbsp; [**Paper**](https://arxiv.org/abs/2606.16917) &nbsp;|&nbsp;
[**Checkpoints**](https://huggingface.co/quantumcookie/UMA) &nbsp;|&nbsp; [**BibTeX**](#citation)

![UMA teaser](assets/teaser.png)

UMA is a single transformer that models how objects move (3D point flow) and how the robot acts (end-effector
actions) with one masked flow-matching objective. Because object motion is shared between robots and people, UMA is
pretrained on a mix of simulated robot data, real robot data and human videos (which have flow but no actions), and
then fine-tuned for a robot and its tasks. At test time it is conditioned on a *motion prompt*: the desired 3D
trajectory of a few points on the object to move, or on a language instruction.

> **Release status.** This release contains the model, inference and fine-tuning code (data format, point tracking
> and training). The simulation evaluation code is being cleaned up and will be released in the coming weeks.

## Installation

Python 3.10+. Install [PyTorch](https://pytorch.org/get-started/locally/) for your CUDA version first, then:

```bash
git clone https://github.com/realquantumcookie/UMA.git
cd UMA
pip install -e ".[examples]"   # '.[examples,train]' for fine-tuning
```

The vision-language encoder ([SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224)) is downloaded from
Hugging Face on first use.

## Checkpoints

| Checkpoint | Description |
| --- | --- |
| [`quantumcookie/UMA` / `uma_pretrain.pt`](https://huggingface.co/quantumcookie/UMA) | Pretrained on simulation, real robot and human-video data (trained and EMA weights, 1.0 GB) |

`load_model()` downloads it on first use (cached by `huggingface_hub`); pass a file path to load your own checkpoint.

## Forward pass

`examples/forward_pass.py` runs UMA on one recorded observation from a simulated insertion episode
(`examples/sample_insertion.npz`) and prints the predicted actions:

```bash
python examples/forward_pass.py --plot prediction.png
```

In your own code:

```python
from uma.inference import UMAObservation, load_model, predict, proprioception_from_pose

model = load_model(device="cuda")  # pretrained checkpoint, downloaded on first use; or load_model("/path/to/uma.pt")

observation = UMAObservation(
    rgb=rgb,                    # (B, H, W, 3) uint8, exterior camera
    depth=depth,                # (B, H, W) metres
    intrinsics=K,               # (B, 3, 3)
    extrinsics=T_cam_base,      # (B, 3, 4) robot base -> camera
    proprioception=proprioception_from_pose(eef_pos, eef_quat_wxyz, gripper),  # (B, 8, 10), last 8 steps
    tracked_points=tracked,     # (B, 8, M, 5): xyz (robot base), visible, valid; last 8 steps
    wrist_rgb=wrist_rgb,        # optional (B, H, W, 3) uint8
).to("cuda")

# Condition on a motion prompt ...
out = predict(model, observation, motion_prompt, seed=0)  # motion_prompt: (B, T, N, 4) xyz + valid
# ... or on a language instruction (one string, or one per batch element)
out = predict(model, observation, language="put the spatula into the utensil holder", seed=0)

out["actions"]        # (B, 8, 10): end-effector position, 6D rotation, gripper (robot base frame)
out["future_points"]  # (B, 19, M, 3): predicted positions of the tracked points
```

The policy takes one task description at a time: a motion prompt or a language instruction. During pretraining,
an example that had both was conditioned on one of them at random. With the example script, `--language "..."` replaces the sample's
motion prompt with an instruction.

Conventions:

- **Frames.** 3D inputs and outputs are in the robot-base frame; `extrinsics` maps robot-base points into the camera
  frame (`x_cam = R x_base + t`).
- **Proprioception and actions** are 10-D: end-effector position (m), its rotation as the first two rows of the
  rotation matrix, and the gripper (`0` open, `1` closed). Actions are absolute end-effector targets for the next
  steps at 15 Hz.
- **History.** The model uses the last 8 control steps of proprioception and tracked points (oldest first);
  `future_points` covers the next 16 steps and the far-future steps 32, 64 and 128.
- **Tracked points** need not be the prompt's points. During training they were a random subset of points on the
  scene (1 to 16, moving or not), picked independently of the prompt. So they can come from a point tracker following
  the prompt's points (as in the example), or be any points sampled on the scene, which the model then tracks
  implicitly through its flow prediction. Implicit tracking is easier to set up but costs some performance.
- **Motion prompt.** `(T, N, 4)` positions of `N` points over `T` steps (2 to 16), plus a validity flag, describing
  the whole desired motion from where the points were when the prompt was given. Pass that moment's camera frame as
  `prompt_rgb` / `prompt_depth` (by default the current frame is used). The example's prompt has 24 points: 16 on
  the spatula and 8 on the scene, which stay put.

The model configuration is `uma/configs/uma.yaml`.

## UniEnv policy

`uma.unienv_policy.UMAPolicy` wraps the model as a [UniEnv](https://github.com/UniEnvOrg/UniEnv) `Policy`, so it
runs in a closed loop with any UniEnv environment. It keeps the 8-step observation history, predicts an action chunk,
executes it one step at a time and re-plans when the chunk is used up (`execute_horizon`, 8 by default):

```python
from uma.inference import load_model
from uma.unienv_policy import UMAPolicy

policy = UMAPolicy(load_model(), batch_size=1, image_size=(224, 224), num_tracked_points=24,
                   conditioning="motion_prompt")   # or conditioning="language"
policy.reset(context, observation)                  # context: {"motion_prompt": (B, T, N, 4)} or {"language": [...]}
while not done:
    action = policy.get_action()                    # (B, 10) end-effector target, valid for policy.action_space
    observation, reward, terminated, truncated, info = env.step(action)
    policy.observe_transition(action, observation, dt)
```

`policy.observation_space`, `policy.context_space` and `policy.action_space` describe the expected data: the view
camera's `rgb` / `depth` / `intrinsics` / `extrinsics`, `eef_position`, `eef_quaternion_wxyz`, `gripper`,
`tracked_points` (`(B, M, 5)`, current step only) and optionally `wrist_rgb`, all in the conventions above. Batched
environments can restart some sub-environments with `policy.reset(context, observation, mask=done)`. The policy
expects a 15 Hz control rate.

## Fine-tuning

Fine-tuning takes your robot's demonstrations as a UniEnv replay buffer with episode records, adds 3D point
tracks to them, and trains from the pretrained checkpoint.

**1. Write your data.** A dataset is one [UniEnv](https://github.com/UniEnvOrg/UniEnv) replay buffer (UniEnv >= 1.1)
holding all its episodes, each a segment of steps with an episode record. RGB is stored as HEVC video, depth as
16-bit lossless video, and everything else in HDF5. Each step has
the view camera's `rgb`, `depth` (m), `intrinsics` and `extrinsics` (robot base -> camera), `eef_position`,
`eef_quaternion_wxyz`, `gripper` (`0` open, `1` closed), the commanded `action` (position, quaternion wxyz,
gripper) and optionally `wrist_rgb`. Each episode's record holds its language `instruction`. The full schema is in
`uma/data/episode_dataset.py`. Record at 15 Hz, the model's control rate. `examples/write_episodes.py` writes one from a
directory of `.npz` exports, one file per episode (its docstring lists the arrays):

```bash
python examples/write_episodes.py my_recordings/ data/my_task_raw
```

Or write the buffer from your own code: `uma.data.create_episode_buffer`, then
`rb.extend(steps, episode_data={"instruction": ...})` for each episode and `rb.dumps(path)`.

**2. Track points.** `scripts/track_points.py` picks query points on the first frame of each episode, using
[SAM 3](https://huggingface.co/facebook/sam3) masks of the objects you name plus random scene points. It tracks
them in 3D with [TAPIP3D](https://github.com/realquantumcookie/TAPIP3D), marks the ones that move, and writes a copy of the
dataset with the tracks:

```bash
python scripts/track_points.py data/my_task_raw data/my_task --objects "spatula" "utensil holder" \
    --tapip3d_dir /path/to/TAPIP3D --debug_dir tracking_debug/
```

This needs a CUDA GPU and a checkout of our [TAPIP3D fork](https://github.com/realquantumcookie/TAPIP3D), which
builds with recent PyTorch (we use 2.9), with its compiled `pointops2` extension and `checkpoints/tapip3d_final.pth`
(see its installation instructions). SAM 3 is gated on Hugging Face: accept
its license and log in first. `--debug_dir` saves each episode's first frame with the masks and query points; check
it to see that the objects were found. Episodes with too few moving points (`--min_moving_points`) are skipped.

**3. Train.** `training/train.py` starts from the released checkpoint (`checkpoint.actor_init_path=uma_pretrain`,
downloaded on first use) with a fresh optimizer:

```bash
# One GPU
python training/train.py "dataset.paths=[data/my_task]" num_epochs=5 experiment_name=my_task
# Several GPUs
accelerate launch --multi_gpu --num_processes 2 training/train.py "dataset.paths=[data/my_task]" \
    dataloader.batch_size=32 num_epochs=5 experiment_name=my_task
```

`dataset.paths` takes several directories and glob patterns. Checkpoints go to `checkpoints/<date>-<experiment_name>/`
and load with `load_model("checkpoints/.../epoch_<n>.pt")`. Training options are in `conf/config.yaml`. For example,
`wandb.mode=online` logs to Weights & Biases, and `compile_forward=true` gives about 20% faster steps after a few
minutes of compilation. The model's options are in `uma/configs/uma.yaml`, set with `model.<key>=...`. The
contrastive loss on the motion-prompt encoder uses hard negatives that start from the positive's initial observation
but move differently: played backwards, frozen, turned to another direction
(`model.actor.contrastive_redirected_negatives`) and pushed off course by a cascading Gaussian random walk
(`model.actor.contrastive_drift_negatives`).

## Citation

```bibtex
@inproceedings{cao2026uma,
  title={Unified Motion-Action Modeling for Heterogeneous Robot Learning},
  author={Yunhao Cao and Shitong Liu and Chao Feng and Meryl Zhang and Xuanchen Lu and Andrew Owens and Kuan Fang},
  booktitle={Conference on Robot Learning (CoRL)},
  year={2026},
}
```

## License

MIT (see `LICENSE`).
