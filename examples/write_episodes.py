"""Write your own recordings as a fine-tuning dataset in the per-episode format (``uma/data/episode_dataset.py``).

Input: a directory of ``.npz`` files, one per episode, each with these arrays (T steps; the world frame is the
robot base):

==========================  =================  ====================================================
array                       shape / dtype      meaning
==========================  =================  ====================================================
``rgb``                     (T, H, W, 3) uint8 view-camera images
``depth``                   (T, H, W) float    view-camera depth in meters (0 or NaN: no depth)
``intrinsics``              (3, 3) or (T, 3, 3) view-camera intrinsics for (H, W)
``extrinsics``              (3, 4) or (T, 3, 4) world -> camera, OpenCV convention
``eef_position``            (T, 3)             end-effector position, meters
``eef_quaternion_wxyz``     (T, 4)             end-effector orientation (w, x, y, z)
``gripper``                 (T,)               gripper opening, 0 open ... 1 closed
``action``                  (T, 8)             commanded target: position, quaternion wxyz, gripper
``instruction``             () str             task instruction, e.g. "put the cup on the plate"
``wrist_rgb`` (optional)    (T, Hw, Ww, 3)     wrist-camera images
==========================  =================  ====================================================

Images must be at least 64 pixels per side; every episode needs the same image sizes. The output has no tracked
points yet: run ``scripts/track_points.py`` on it next, then fine-tune with ``training/train.py``.

Usage::

    python examples/write_episodes.py my_recordings/ data/my_task
    python examples/write_episodes.py --synthetic 4 data/synthetic   # random episodes, to try the pipeline
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path
from typing import Dict, Iterator, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uma.data.episode_dataset import create_episode_buffer  # noqa: E402

STEP_KEYS = ("rgb", "depth", "intrinsics", "extrinsics", "eef_position", "eef_quaternion_wxyz", "gripper", "action")


def load_npz_episodes(in_dir: str) -> Iterator[Tuple[Dict[str, np.ndarray], str]]:
    files = sorted(glob.glob(os.path.join(in_dir, "*.npz")))
    assert files, f"no .npz files in {in_dir}"
    for f in files:
        with np.load(f, allow_pickle=False) as data:
            missing = [k for k in STEP_KEYS + ("instruction",) if k not in data]
            assert not missing, f"{f}: missing {missing}"
            steps = {k: data[k] for k in STEP_KEYS + (("wrist_rgb",) if "wrist_rgb" in data else ())}
            yield steps, str(data["instruction"])


def synthetic_episodes(n: int, seed: int = 0, hw: Tuple[int, int] = (96, 128), T: int = 30):
    """Random episodes with the right shapes: random images and depth from a fixed camera behind the robot base
    looking along its x axis, and an end effector moving in a straight line."""
    rng = np.random.default_rng(seed)
    H, W = hw
    K = np.array([[100.0, 0, W / 2], [0, 100.0, H / 2], [0, 0, 1]], dtype=np.float32)
    R = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], dtype=np.float32)  # camera z along world +x
    extrinsics = np.concatenate([R, -R @ np.array([[-0.5], [0.0], [0.3]], dtype=np.float32)], axis=1)
    for _ in range(n):
        start, end = rng.uniform(-0.2, 0.2, 3) + [0.5, 0, 0.3], rng.uniform(-0.2, 0.2, 3) + [0.5, 0, 0.3]
        position = np.linspace(start, end, T).astype(np.float32)
        quaternion = np.tile(np.array([0, 1, 0, 0], np.float32), (T, 1))  # pointing down
        gripper = (np.arange(T) > T // 2).astype(np.float32)
        steps = {
            "rgb": rng.integers(0, 256, (T, H, W, 3), dtype=np.uint8),
            "depth": rng.uniform(0.8, 1.5, (T, H, W)).astype(np.float32),
            "intrinsics": K,
            "extrinsics": extrinsics,
            "eef_position": position,
            "eef_quaternion_wxyz": quaternion,
            "gripper": gripper,
            "action": np.concatenate([np.roll(position, -1, 0), quaternion, gripper[:, None]], axis=1),
        }
        yield steps, "move the gripper"


def to_tensors(steps: Dict[str, np.ndarray]) -> Dict[str, torch.Tensor]:
    T = steps["rgb"].shape[0]
    out = {}
    for k, v in steps.items():
        v = torch.as_tensor(np.asarray(v))
        if k in ("rgb", "wrist_rgb"):
            out[k] = v.to(torch.uint8)
        elif k == "depth":
            out[k] = torch.nan_to_num(v.float(), nan=0.0)
        elif k in ("intrinsics", "extrinsics") and v.ndim == 2:
            out[k] = v.float().expand(T, *v.shape).clone()  # one camera pose for the whole episode
        else:
            out[k] = v.float().reshape(T, *v.shape[1:])
    assert all(len(v) == T for v in out.values()), {k: tuple(v.shape) for k, v in out.items()}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("in_dir", nargs="?", help="directory of per-episode .npz files")
    parser.add_argument("out_dir")
    parser.add_argument("--synthetic", type=int, default=0, help="write this many random episodes instead")
    parser.add_argument("--fps", type=int, default=15)
    args = parser.parse_args()
    assert bool(args.in_dir) != bool(args.synthetic), "give in_dir or --synthetic N"

    episodes = synthetic_episodes(args.synthetic) if args.synthetic else load_npz_episodes(args.in_dir)
    rb = None
    count = 0
    for steps, instruction in episodes:
        steps = to_tensors(steps)
        if rb is None:
            wrist = steps.get("wrist_rgb")
            rb = create_episode_buffer(
                args.out_dir, tuple(steps["rgb"].shape[1:3]),
                wrist_image_hw=None if wrist is None else tuple(wrist.shape[1:3]), fps=args.fps,
            )
        rb.extend(steps, episode_data={"instruction": instruction})
        count += 1
    assert rb is not None, "no episodes"
    rb.dumps(args.out_dir)
    print(f"wrote {count} episodes ({len(rb)} steps) to {args.out_dir}")


if __name__ == "__main__":
    main()
