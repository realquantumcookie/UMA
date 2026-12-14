"""Track 3D points through every episode of a dataset in the per-episode format (``uma/data/episode_dataset.py``)
and write a copy with ``tracked_points`` / ``tracked_visible`` / ``tracked_valid`` and each episode's
``moving_points``, ready for ``dataset=episodes``.

Per episode:

1. query points on the first frame: SAM 3 masks of the ``--objects`` (text prompts such as "red cube"), up to
   ``--points_per_object`` pixels each (``--max_object_points`` in all), plus random pixels anywhere with depth
   (``--random_points``, and more if needed to reach ``--num_points``), lifted to the world frame with the frame's depth, intrinsics and extrinsics;
2. TAPIP3D tracks them in 3D through the episode, resampled to ``--time_scale`` of its steps (at most
   ``--max_tracking_steps``) at the model's image size, then interpolated back to every step;
3. a point moves if it is visible in more than 10% of the steps, valid in all of them and its positions vary by
   more than ``--moving_variance`` (m^2, summed over axes); ``--num_points`` points are kept, moving ones first (at
   most ``--max_moving_points``). Episodes with fewer than ``--min_moving_points`` moving points are skipped.

Needs a CUDA GPU, a checkout of https://github.com/realquantumcookie/TAPIP3D (``--tapip3d_dir`` or ``$TAPIP3D_DIR``,
with its compiled ``pointops2`` and ``checkpoints/tapip3d_final.pth``)
and access to ``facebook/sam3`` on Hugging Face (gated: accept its license and log in).

Usage::

    python scripts/track_points.py IN_DIR OUT_DIR --objects "red cube" "cup"
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uma.data.episode_dataset import (  # noqa: E402
    TRACK_KEYS, create_episode_buffer, load_episode_buffer, moving_points_from_tracks,
)


def to_4x4(extrinsics: torch.Tensor) -> torch.Tensor:
    bottom = torch.zeros(*extrinsics.shape[:-2], 1, 4, dtype=extrinsics.dtype, device=extrinsics.device)
    bottom[..., 0, 3] = 1.0
    return torch.cat([extrinsics, bottom], dim=-2)


def pixels_to_world(pixels_xy: torch.Tensor, depth: torch.Tensor, intrinsics: torch.Tensor, extrinsics: torch.Tensor):
    """(N, 2) integer pixels (x, y) of an (H, W) depth image -> ((N, 3) world points, (N,) has depth)."""
    z = depth[pixels_xy[:, 1], pixels_xy[:, 0]]
    valid = torch.isfinite(z) & (z > 0)
    z = torch.where(valid, z, torch.zeros_like(z))
    homogeneous = torch.cat([pixels_xy.float(), torch.ones_like(z)[:, None]], dim=-1) # (N, 3)
    camera = (torch.linalg.inv(intrinsics) @ homogeneous.T).T * z[:, None]
    rotation, translation = extrinsics[:3, :3], extrinsics[:3, 3]
    world = (camera - translation) @ rotation # R^T (x - t), row vectors
    return world, valid


class QueryProposer:
    """First-frame query pixels: SAM 3 object masks for the text prompts, plus random pixels."""

    def __init__(self, device: torch.device):
        from transformers import Sam3Model, Sam3Processor
        self.model = Sam3Model.from_pretrained("facebook/sam3").to(device).eval()
        self.processor = Sam3Processor.from_pretrained("facebook/sam3")
        self.device = device

    @torch.inference_mode()
    def masks(self, image: torch.Tensor, prompts: List[str], threshold: float = 0.5) -> Tuple[List[Optional[torch.Tensor]], List[float]]:
        """Per prompt: the union of its instance masks (None if none scores ``threshold``), and its best score."""
        inputs = self.processor(images=image.cpu().numpy(), return_tensors="pt").to(self.device)
        vision = self.model.get_vision_features(pixel_values=inputs.pixel_values)
        masks, best = [], []
        for prompt in prompts:
            text = self.processor(text=prompt, return_tensors="pt").to(self.device)
            outputs = self.model(vision_embeds=vision, **text)
            all_scores = self.processor.post_process_instance_segmentation(
                outputs, threshold=0.0, mask_threshold=0.5, target_sizes=inputs.get("original_sizes").tolist(),
            )[0]["scores"]
            best.append(float(all_scores.max()) if len(all_scores) else 0.0)
            result = self.processor.post_process_instance_segmentation(
                outputs, threshold=threshold, mask_threshold=0.5, target_sizes=inputs.get("original_sizes").tolist(),
            )[0]
            masks.append(torch.any(result["masks"], dim=0).cpu() if len(result["masks"]) > 0 else None)
        return masks, best


def sample_pixels(mask: torch.Tensor, n: int, generator: torch.Generator) -> torch.Tensor:
    """Up to ``n`` random (x, y) pixels where ``mask`` is set."""
    ys, xs = torch.nonzero(mask, as_tuple=True)
    if len(xs) == 0:
        return torch.zeros(0, 2, dtype=torch.long)
    pick = torch.randperm(len(xs), generator=generator)[:n]
    return torch.stack([xs[pick], ys[pick]], dim=-1)


def select_points(moving: torch.Tensor, valid: torch.Tensor, num_points: int, max_moving: int, generator: torch.Generator):
    """Indices of ``num_points`` points: moving ones first (at most ``max_moving``), then static valid ones, then any."""
    moving_idx = torch.nonzero(moving & valid).squeeze(-1)
    moving_idx = moving_idx[torch.randperm(len(moving_idx), generator=generator)][:max_moving]
    static_idx = torch.nonzero(~moving & valid).squeeze(-1)
    static_idx = static_idx[torch.randperm(len(static_idx), generator=generator)]
    rest_idx = torch.nonzero(~valid).squeeze(-1)
    return torch.cat([moving_idx, static_idx, rest_idx])[:num_points]


def save_debug_frame(debug_dir: str, episode_id: int, image: torch.Tensor, masks, pixels: torch.Tensor, n_object: int) -> None:
    """The first frame with the object masks tinted and the query pixels (object: red, random: blue)."""
    from PIL import Image
    os.makedirs(debug_dir, exist_ok=True)
    frame = image.float().clone()
    colors = torch.tensor([[0, 255, 0], [255, 255, 0], [0, 255, 255], [255, 0, 255]], dtype=torch.float32)
    for i, mask in enumerate(masks):
        if mask is not None:
            frame[mask] = 0.5 * frame[mask] + 0.5 * colors[i % len(colors)]
    for j, (x, y) in enumerate(pixels.tolist()):
        frame[y, x] = torch.tensor([255.0, 0, 0]) if j < n_object else torch.tensor([0, 0, 255.0])
    Image.fromarray(frame.clamp(0, 255).byte().numpy()).resize((frame.shape[1] * 3, frame.shape[0] * 3), Image.NEAREST).save(
        os.path.join(debug_dir, f"episode_{episode_id}.png"))


def resample_time(x: torch.Tensor, length: int) -> torch.Tensor:
    """(T', N, C) -> (length, N, C), linear in time."""
    return F.interpolate(x.permute(1, 2, 0).float(), size=length, mode="linear", align_corners=True).permute(2, 0, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("in_dir")
    parser.add_argument("out_dir")
    parser.add_argument("--objects", nargs="*", default=[], help="SAM 3 text prompts of the objects to track")
    parser.add_argument("--tapip3d_dir", default=os.environ.get("TAPIP3D_DIR"))
    parser.add_argument("--num_points", type=int, default=128)
    parser.add_argument("--max_moving_points", type=int, default=96)
    parser.add_argument("--min_moving_points", type=int, default=16)
    parser.add_argument("--points_per_object", type=int, default=128)
    parser.add_argument("--max_object_points", type=int, default=256)
    parser.add_argument("--random_points", type=int, default=32)
    parser.add_argument("--sam_threshold", type=float, default=0.5, help="SAM 3 instance score threshold")
    parser.add_argument("--debug_dir", default=None, help="save each episode's first frame with masks and queries here")
    parser.add_argument("--moving_variance", type=float, default=0.002)
    parser.add_argument("--time_scale", type=float, default=0.5)
    parser.add_argument("--max_tracking_steps", type=int, default=128)
    parser.add_argument("--num_iters", type=int, default=6)
    parser.add_argument("--grid_size", type=int, default=16)
    parser.add_argument("--max_episodes", type=int, default=0, help="0 or less: all")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    assert args.tapip3d_dir, "pass --tapip3d_dir or set TAPIP3D_DIR"
    assert torch.cuda.is_available(), "tracking needs a CUDA GPU"
    device = torch.device("cuda")

    sys.path.insert(0, args.tapip3d_dir)
    from utils.inference_utils import load_model, inference  # TAPIP3D
    tracker = load_model(os.path.join(args.tapip3d_dir, "checkpoints", "tapip3d_final.pth")).to(device)
    track_hw = tuple(int(s) for s in tracker.image_size)
    proposer = QueryProposer(device) if args.objects else None
    generator = torch.Generator().manual_seed(args.seed)

    source = load_episode_buffer(args.in_dir)
    space = source.single_space.spaces
    image_hw = tuple(space["rgb"].shape[:2])
    wrist_hw = tuple(space["wrist_rgb"].shape[:2]) if "wrist_rgb" in space else None
    out = create_episode_buffer(args.out_dir, image_hw, num_points=args.num_points, wrist_image_hw=wrist_hw)
    episodes = source.get_episode_segments()
    if args.max_episodes > 0:
        episodes = episodes[:args.max_episodes]

    t0, written, skipped = time.time(), 0, 0
    for n_done, (start, end, episode_id) in enumerate(episodes):
        steps = source.get_at(torch.arange(start, end))
        steps = {k: v for k, v in steps.items() if k not in TRACK_KEYS}
        record = source.get_episode_data(episode_id)
        T = end - start
        rgb, depth = steps["rgb"], torch.nan_to_num(steps["depth"].float(), nan=0.0)
        intrinsics, extrinsics = steps["intrinsics"].float(), to_4x4(steps["extrinsics"].float())

        # 1. query points on the first frame
        pixels, masks, scores = [], [], []
        if proposer is not None:
            masks, scores = proposer.masks(rgb[0], list(args.objects), threshold=args.sam_threshold)
            object_pixels = [sample_pixels(m, args.points_per_object, generator) for m in masks if m is not None]
            if object_pixels:
                object_pixels = torch.cat(object_pixels)
                pixels.append(object_pixels[torch.randperm(len(object_pixels), generator=generator)[:args.max_object_points]])
        n_object = sum(len(p) for p in pixels)
        pixels.append(sample_pixels(depth[0] > 0, max(args.random_points, args.num_points - n_object), generator))
        pixels = torch.cat(pixels)
        if args.debug_dir is not None:
            save_debug_frame(args.debug_dir, episode_id, rgb[0], masks, pixels, n_object)
        mask_sizes = [0 if m is None else int(m.sum()) for m in masks]
        queries, query_valid = pixels_to_world(pixels, depth[0], intrinsics[0], extrinsics[0])
        if len(queries) < args.num_points:
            print(f"episode {episode_id}: {len(queries)} query points < {args.num_points}, skipped", flush=True)
            skipped += 1
            continue

        # 2. track at the model's image size, on a time-resampled clip
        T_track = max(2, min(int(round(T * args.time_scale)), args.max_tracking_steps, T))
        index = torch.round(torch.linspace(0, T - 1, T_track)).long()
        scale = torch.tensor([track_hw[1] / image_hw[1], track_hw[0] / image_hw[0], 1.0])
        video = F.interpolate(rgb[index].permute(0, 3, 1, 2).float() / 255.0, size=track_hw, mode="bilinear", align_corners=False, antialias=True)
        depths = F.interpolate(depth[index][:, None], size=track_hw, mode="nearest")[:, 0]
        query = torch.cat([torch.zeros(len(queries), 1), queries], dim=-1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            coords, visibs = inference(
                model=tracker, video=video.to(device), depths=depths.to(device),
                intrinsics=(intrinsics[index] * scale[:, None]).to(device), extrinsics=extrinsics[index].to(device),
                query_point=query.to(device), num_iters=args.num_iters, grid_size=args.grid_size,
            )
        coords = resample_time(coords.float().cpu(), T) # (T, N, 3)
        visible = resample_time(visibs.float().cpu()[..., None], T)[..., 0] > 0.5 # (T, N)
        valid = (query_valid[None] & torch.isfinite(coords).all(dim=-1)).expand(T, -1)
        coords = torch.nan_to_num(coords, nan=0.0)

        # 3. keep num_points, moving first
        moving = moving_points_from_tracks(coords, visible, valid, variance_threshold=args.moving_variance)
        stats = (f"mask pixels {dict(zip(args.objects, mask_sizes))}, best scores "
                 f"{dict(zip(args.objects, [round(x, 2) for x in scores]))}, {n_object} object queries")
        if int(moving.sum()) < args.min_moving_points:
            print(f"episode {episode_id}: {int(moving.sum())} moving points < {args.min_moving_points}, skipped ({stats})", flush=True)
            skipped += 1
            continue
        keep = select_points(moving, valid.all(0), args.num_points, args.max_moving_points, generator)
        steps["tracked_points"] = coords[:, keep].contiguous()
        steps["tracked_visible"] = visible[:, keep].contiguous()
        steps["tracked_valid"] = valid[:, keep].contiguous()
        out.extend(steps, episode_data={"instruction": str(record["instruction"]), "moving_points": moving[keep].numpy()})
        written += 1
        print(f"episode {episode_id}: {int(moving.sum())} moving points ({stats})", flush=True)
        if (n_done + 1) % 5 == 0:
            print(f"{n_done + 1}/{len(episodes)} episodes ({time.time() - t0:.0f} s)", flush=True)
    assert written > 0, "no episode was written"
    out.dumps(args.out_dir)
    print(f"wrote {written} episodes to {args.out_dir} ({skipped} skipped) in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
