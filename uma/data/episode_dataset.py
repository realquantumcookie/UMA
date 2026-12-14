"""Fine-tuning data: one UniEnv replay buffer per dataset, holding all its episodes with per-episode records.

A dataset directory is one UniEnv ``ReplayBuffer`` (UniEnv >= 1.1) whose segments are episodes, each with an
episode record. Write one with :func:`create_episode_buffer`; read it for training with :class:`EpisodeDataset`.

Steps (one view camera, plus an optional wrist camera); the world frame is the robot base:

=========================  ====================  =========================================================
key                        shape / dtype         meaning
=========================  ====================  =========================================================
``rgb``                    (H, W, 3) uint8       view-camera image
``depth``                  (H, W) float32        view-camera depth in meters (0 or NaN: no depth)
``intrinsics``             (3, 3) float32        view-camera intrinsics, for the stored (H, W)
``extrinsics``             (3, 4) float32        world -> camera, OpenCV convention (x right, y down, z forward)
``eef_position``           (3,) float32          end-effector (flange) position in the world frame, meters
``eef_quaternion_wxyz``    (4,) float32          end-effector orientation, (w, x, y, z)
``gripper``                () float32            gripper opening, 0 open ... 1 closed
``action``                 (8,) float32          commanded target: position (3), quaternion wxyz (4), gripper
``wrist_rgb``              (Hw, Ww, 3) uint8     optional wrist-camera image
``tracked_points``         (M, 3) float32        3D points tracked through the episode, world frame
``tracked_visible``        (M,) bool             point visible in the view camera at this step
``tracked_valid``          (M,) bool             tracker output usable at this step
=========================  ====================  =========================================================

Episode record: ``instruction`` (text; empty if the episode has none) and ``moving_points`` ((M,) bool, the points
that move during the episode).

``scripts/track_points.py`` fills ``tracked_points`` / ``tracked_visible`` / ``tracked_valid`` / ``moving_points``
from the RGB-D frames, so a dataset can be written without them first. Episodes need at least 2 steps.
"""

from typing import Optional, Union, Tuple, Any, List, Dict, Sequence
from collections import OrderedDict
from pathlib import Path
import glob
import os
import numpy as np
import torch

from xbarray.transformations.rotation_conversions.pytorch import quaternion_to_matrix, matrix_to_rotation_6d

from unienv_interface.backends.numpy import NumpyComputeBackend
from unienv_interface.backends.pytorch import PyTorchComputeBackend, PyTorchArrayType
from unienv_interface.space import DictSpace, BoxSpace, BinarySpace, TextSpace
from unienv_interface.transformations.crop import CropTransformation
from unienv_interface.transformations.rescale import RescaleTransformation
from unienv_interface.transformations.chained_transform import ChainedTransformation

from unienv_data import ReplayBuffer
from unienv_data.base import IndexableType
from unienv_data.storages.dict_storage import DictStorage
from unienv_data.storages.transformation import TransformedStorage
from unienv_data.storages.video_storage import VideoStorage
from unienv_data.storages.backend_compat import ToBackendOrDeviceStorage
from unienv_data.storages.hdf5 import HDF5Storage

from .base import FlowDataAugmentationConfig
from .single_cam_dataset import SingleCamDataset

IMAGE_KEYS = ("rgb", "depth", "wrist_rgb")
TRACK_KEYS = ("tracked_points", "tracked_visible", "tracked_valid")
MAX_INSTRUCTION_LENGTH = 512
MIN_IMAGE_SIDE = 64
# A point moves if its positions vary by more than this (summed per-axis variance over time, m^2) and it is visible
# in more than MOVING_MIN_VISIBLE of the steps; used when a record has no mask.
MOVING_VARIANCE_THRESHOLD = 0.002
MOVING_MIN_VISIBLE = 0.1


def episode_spaces(
    image_hw : Tuple[int, int],
    num_points : Optional[int] = None,
    wrist_image_hw : Optional[Tuple[int, int]] = None,
) -> Tuple[DictSpace, DictSpace]:
    """``(step space, episode-record space)`` of the format; ``num_points=None`` leaves out the tracked points."""
    B = PyTorchComputeBackend
    f32, H, W = torch.float32, int(image_hw[0]), int(image_hw[1])

    def box(low, high, shape, dtype=f32):
        return BoxSpace(B, low, high, dtype=dtype, shape=shape)

    steps = {
        "rgb": box(0, 255, (H, W, 3), torch.uint8),
        "depth": box(0.0, float("inf"), (H, W)),
        "intrinsics": box(-float("inf"), float("inf"), (3, 3)),
        "extrinsics": box(-float("inf"), float("inf"), (3, 4)),
        "eef_position": box(-float("inf"), float("inf"), (3,)),
        "eef_quaternion_wxyz": box(-1.0, 1.0, (4,)),
        "gripper": box(0.0, 1.0, ()),
        "action": box(-float("inf"), float("inf"), (8,)),
    }
    if wrist_image_hw is not None:
        steps["wrist_rgb"] = box(0, 255, (int(wrist_image_hw[0]), int(wrist_image_hw[1]), 3), torch.uint8)
    episode = {"instruction": TextSpace(NumpyComputeBackend, max_length=MAX_INSTRUCTION_LENGTH)}
    if num_points is not None:
        M = int(num_points)
        steps["tracked_points"] = box(-float("inf"), float("inf"), (M, 3))
        steps["tracked_visible"] = BinarySpace(B, shape=(M,))
        steps["tracked_valid"] = BinarySpace(B, shape=(M,))
        episode["moving_points"] = BinarySpace(NumpyComputeBackend, shape=(M,))
    return DictSpace(B, steps), DictSpace(NumpyComputeBackend, episode)


def _storage_layout(step_space : DictSpace, use_hardware_acceleration : bool = False, writing : bool = True):
    """``storage_cls_map`` / ``key_kwargs`` for the step storage: RGB as HEVC video, depth as 16-bit FFV1 video in
    millimeters (0 - 65.535 m), everything else in one HDF5 file (it grows with the data, no capacity needed)."""
    hwaccel = "auto" if use_hardware_acceleration else None
    rgb_keys = [k for k in ("rgb", "wrist_rgb") if k in step_space.spaces]
    if not writing:
        key_kwargs = {"depth": {"hardware_acceleration": hwaccel, "seek_mode": "exact", "decode_backend": "pyav"}}
        for k in rgb_keys:
            key_kwargs[k] = {"hardware_acceleration": hwaccel, "seek_mode": "exact", "decode_backend": "auto"}
        return None, key_kwargs
    rgb_kwargs = {
        "hardware_acceleration": hwaccel,
        "codec": VideoStorage.get_auto_codec("hevc") if use_hardware_acceleration else "hevc",
        "file_ext": "mp4",
        "buffer_pixel_format": "rgb24",
    }
    depth_kwargs = {
        "inner_storage_cls": TransformedStorage,
        "inner_storage_kwargs": {
            "inner_storage_cls": VideoStorage,
            "inner_storage_kwargs": {
                "hardware_acceleration": hwaccel,
                "codec": "ffv1",
                "file_ext": "mkv",
                "file_pixel_format": "gray16le",
                "buffer_pixel_format": "gray16le",
            },
            "data_transformation": ChainedTransformation([
                CropTransformation(crop_low=0.0, crop_high=65.535),
                RescaleTransformation(0, 65535, new_dtype=np.uint16),
            ]),
        },
        "backend": NumpyComputeBackend,
    }
    storage_cls_map = {"depth": ToBackendOrDeviceStorage, "*": ToBackendOrDeviceStorage}
    key_kwargs = {"depth": depth_kwargs, "*": {"inner_storage_cls": HDF5Storage, "backend": NumpyComputeBackend}}
    for k in rgb_keys:
        storage_cls_map[k] = VideoStorage
        key_kwargs[k] = rgb_kwargs
    return storage_cls_map, key_kwargs


def create_episode_buffer(
    path : Union[str, os.PathLike],
    image_hw : Tuple[int, int],
    num_points : Optional[int] = None,
    wrist_image_hw : Optional[Tuple[int, int]] = None,
    fps : int = 15,
    use_hardware_acceleration : bool = False,
) -> ReplayBuffer:
    """A new, empty dataset at ``path``. Add each episode with
    ``rb.extend(steps, episode_data={"instruction": ..., ["moving_points": ...]})`` (``steps``: a dict of batched
    tensors, one row per step, keys as in the module docstring), then ``rb.dumps(path)``."""
    for hw in (image_hw, wrist_image_hw):
        # x265 corrupts memory on frames smaller than its 64-pixel coding blocks (aborts in ~3 of 4 runs of 48x48)
        if hw is not None and min(hw) < MIN_IMAGE_SIDE:
            raise ValueError(f"images must be at least {MIN_IMAGE_SIDE} pixels per side for HEVC video, got {tuple(hw)}")
    step_space, episode_space = episode_spaces(image_hw, num_points, wrist_image_hw)
    storage_cls_map, key_kwargs = _storage_layout(step_space, use_hardware_acceleration, writing=True)
    for k in ("rgb", "wrist_rgb"):
        if k in key_kwargs:
            key_kwargs[k] = {**key_kwargs[k], "fps": int(fps)}
    return ReplayBuffer.create(
        DictStorage,
        step_space,
        storage_cls_map=storage_cls_map,
        key_kwargs=key_kwargs,
        cache_path=Path(path),
        capacity=None,
        episode_space=episode_space,
        episode_storage_cls=HDF5Storage,
    )


def load_episode_buffer(path : Union[str, os.PathLike], use_hardware_acceleration : bool = False) -> ReplayBuffer:
    """A dataset written by :func:`create_episode_buffer`, read-only."""
    space = ReplayBuffer.get_space_from_path(path, backend=PyTorchComputeBackend, device="cpu")
    _, key_kwargs = _storage_layout(space, use_hardware_acceleration, writing=False)
    return ReplayBuffer.load_from(path, backend=PyTorchComputeBackend, device="cpu", key_kwargs=key_kwargs, multiprocessing=True)


def moving_points_from_tracks(
    points : torch.Tensor,
    visible : torch.Tensor,
    valid : torch.Tensor,
    variance_threshold : float = MOVING_VARIANCE_THRESHOLD,
) -> torch.Tensor:
    """(M,) points that move during an episode, from its (T, M, 3) tracks and (T, M) masks."""
    return (
        (visible.float().mean(dim=0) > MOVING_MIN_VISIBLE)
        & (points.float().var(dim=0).sum(dim=-1) > variance_threshold)
        & valid.all(dim=0)
    )


def _rotation_6d(quaternion_wxyz : torch.Tensor) -> torch.Tensor:
    return matrix_to_rotation_6d(quaternion_to_matrix(torch.nn.functional.normalize(quaternion_wxyz.float(), dim=-1)))


class EpisodeDataset(SingleCamDataset):
    """Training samples from datasets in the per-episode format (module docstring): the same samples as
    :class:`SingleCamDataset` (single-camera recordings with tracked flows), so it takes the same options.

    ``paths`` are dataset directories (glob patterns allowed) and ``parent_path`` adds every directory in it. All of
    them must have the same image sizes and number of tracked points. Flows are in the world (robot-base) frame.
    ``episode_cache_size`` episodes' tracks and first frames are kept per worker.
    """

    def __init__(
        self,
        parent_path : Optional[Union[Path, str]] = None,
        paths : Optional[List[Union[Path, str]]] = None,
        *,
        pred_action : bool = True,
        valid_action : bool = True,
        pred_flow : bool = True,
        valid_flow : bool = True,
        obs_horizon : int,
        pred_horizon : int,
        far_future_times : List[int],
        augmentation_config : FlowDataAugmentationConfig,
        randomize_image : bool = True,
        use_achieved_action : bool = False,
        binarize_gripper : bool = False,
        detach_tracking : bool = False,
        use_hardware_acceleration : bool = False,
        episode_cache_size : int = 64,
        seed : int = 0,
    ):
        expanded = []
        for p in ([] if paths is None else list(paths)):
            if glob.has_magic(str(p)):
                matches = sorted(m for m in glob.glob(str(p)) if os.path.isdir(m))
                if not matches:
                    raise FileNotFoundError(f"No dataset directory matches {p}")
                expanded.extend(matches)
            else:
                expanded.append(p)
        if parent_path is not None:
            expanded.extend(sorted(d for d in glob.glob(os.path.join(parent_path, "*")) if os.path.isdir(d)))
        assert len(expanded) > 0, f"At least one dataset directory is needed ({parent_path}: {paths})"
        self.paths = [Path(p) for p in expanded]

        self.buffers : List[ReplayBuffer] = []
        self.non_image_steps : List[Dict[str, torch.Tensor]] = [] # every step of each dataset, in memory
        self.image_buffers : List[Dict[str, ReplayBuffer]] = []
        episode_starts, episode_ends, episode_ids, buffer_of_episode = [], [], [], []
        shapes = None
        for b, path in enumerate(self.paths):
            rb = load_episode_buffer(path, use_hardware_acceleration)
            space = rb.single_space.spaces
            missing = [k for k in TRACK_KEYS if k not in space]
            if missing:
                raise ValueError(f"{path} has no tracked points ({missing}): run scripts/track_points.py on it first")
            if rb.episode_space is None:
                raise ValueError(f"{path} has no episode records (instruction): not in the per-episode format")
            these = {k: tuple(space[k].shape) for k in ("rgb", "depth", "wrist_rgb", "tracked_points") if k in space}
            if shapes is None:
                shapes = these
            elif these != shapes:
                raise ValueError(f"All dataset directories need the same image sizes and points: {path} has {these}, not {shapes}")
            self.buffers.append(rb)
            storage : DictStorage = rb.storage
            def view(s):
                return ReplayBuffer(s, rb.storage_path_relative, rb.count, rb.offset, rb.cache_path)
            self.non_image_steps.append(view(storage.storage_map["*"]).get_at(torch.arange(len(rb))))
            self.image_buffers.append({k: view(storage.storage_map[k]) for k in IMAGE_KEYS if k in storage.storage_map})
            for start, end, episode_id in rb.get_episode_segments():
                if end - start < 2:
                    continue
                episode_starts.append(start); episode_ends.append(end)
                episode_ids.append(episode_id); buffer_of_episode.append(b)
        assert len(episode_starts) > 0, f"No episodes with 2 or more steps in {self.paths}"
        self.has_wrist = "wrist_rgb" in shapes
        self._episode_start = torch.tensor(episode_starts, dtype=torch.int64)
        self._episode_end = torch.tensor(episode_ends, dtype=torch.int64)
        self._episode_id = torch.tensor(episode_ids, dtype=torch.int64)
        self._episode_buffer = torch.tensor(buffer_of_episode, dtype=torch.int64)
        lengths = self._episode_end - self._episode_start
        self._sample_offset = torch.cumsum(lengths, 0) - lengths # first sample index of each episode
        self._num_samples = int(lengths.sum())
        self._window = torch.cat([
            torch.arange(-obs_horizon, pred_horizon + 1, dtype=torch.int64),
            torch.tensor(list(far_future_times), dtype=torch.int64),
        ])
        self._episode_cache_size = max(1, int(episode_cache_size))
        self._episode_cache : "OrderedDict[int, Dict[str, Any]]" = OrderedDict()

        self._init_sampling(
            pred_action=pred_action,
            valid_action=valid_action,
            pred_flow=pred_flow,
            valid_flow=valid_flow,
            obs_horizon=obs_horizon,
            pred_horizon=pred_horizon,
            far_future_times=far_future_times,
            augmentation_config=augmentation_config,
            randomize_image=randomize_image,
            use_achieved_action=use_achieved_action,
            binarize_gripper=binarize_gripper,
            flow_saved_in_cam_frame=False,
            detach_tracking=detach_tracking,
            epcontext_cache_size=0,
            seed=seed,
        )

    def __len__(self):
        return self._num_samples

    def _locate(self, idx : torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(episode index, step in the buffer)`` of each sample."""
        episode = torch.searchsorted(self._sample_offset, idx, right=True) - 1
        return episode, self._episode_start[episode] + (idx - self._sample_offset[episode])

    def _episode_context(self, episode : int) -> Dict[str, Any]:
        """The episode's context, as :meth:`SingleCamDataset.load_episode_context` returns it (cached)."""
        cached = self._episode_cache.get(episode)
        if cached is not None:
            self._episode_cache.move_to_end(episode)
            return cached
        b = int(self._episode_buffer[episode])
        start, end = int(self._episode_start[episode]), int(self._episode_end[episode])
        steps = {k: v[start:end] for k, v in self.non_image_steps[b].items()}
        record = self.buffers[b].get_episode_data(int(self._episode_id[episode]))
        points, visible, valid = steps["tracked_points"].float(), steps["tracked_visible"].bool(), steps["tracked_valid"].bool()
        moving = record.get("moving_points", None)
        moving = moving_points_from_tracks(points, visible, valid) if moving is None else torch.as_tensor(np.asarray(moving), dtype=torch.bool)
        # An empty instruction means none: the episode's samples are conditioned on the motion prompt (or nothing).
        instruction = str(record["instruction"]).strip()
        images = self.image_buffers[b]
        depth = images["depth"].get_at(start).float()
        context = {
            "origin_is_robot_base": True,
            "intrinsics": steps["intrinsics"][0].float(),
            "extrinsics": steps["extrinsics"][0].float(),
            "achieved_flows": torch.cat([points, (visible & valid).float()[..., None]], dim=-1), # (T, M, 4)
            "flow_moving_mask": moving,
            "language_instructions": np.array([instruction] if instruction else [], dtype=str),
            "language_instructions_post_annotated": False,
            "initial_frame_rgb": images["rgb"].get_at(start),
            "initial_frame_depth": torch.nan_to_num(depth, nan=0.0),
        }
        self._episode_cache[episode] = context
        if len(self._episode_cache) > self._episode_cache_size:
            self._episode_cache.popitem(last=False)
        return context

    def _get_raw_at(self, idx : torch.Tensor):
        episode, step = self._locate(idx)
        start, end = self._episode_start[episode], self._episode_end[episode]
        # Window frames outside the episode are filled as SliceStackedBatch (the other datasets) fills them: past
        # frames with the first frame of the window inside the episode (the episode's first step), future frames with
        # the last one inside it (e.g. a +32 frame past the end repeats the +16 frame, not the episode's last step).
        raw = step[:, None] + self._window[None] # (B, L)
        inside = (raw >= start[:, None]) & (raw < end[:, None])
        zero = self.obs_horizon
        last_inside = zero + inside[:, zero + 1:].sum(dim=1) # window position of the last future frame inside
        future_fill = torch.gather(raw, 1, last_inside[:, None]).expand_as(raw)
        positions = torch.arange(raw.shape[1])[None]
        window = torch.where(inside, raw, torch.where(positions < zero, start[:, None].expand_as(raw), future_fill))
        B, L = window.shape
        buffers = self._episode_buffer[episode]
        steps_list, rgb, depth, wrist, contexts = [], [], [], [], []
        for i in range(B):
            b = int(buffers[i])
            steps_list.append({k: v[window[i]] for k, v in self.non_image_steps[b].items()})
            images = self.image_buffers[b]
            rgb.append(images["rgb"].get_at(int(step[i])))
            depth.append(images["depth"].get_at(int(step[i])).float())
            if self.has_wrist:
                wrist.append(images["wrist_rgb"].get_at(int(step[i])))
            contexts.append(self._episode_context(int(episode[i])))
        steps = {k: torch.stack([s[k] for s in steps_list]) for k in steps_list[0]}

        visible = steps["tracked_visible"].bool()
        valid = steps["tracked_valid"].bool()
        gripper_signed = steps["gripper"].float() * 2.0 - 1.0
        action = steps["action"].float()
        step_data = {
            "episode_id": episode[:, None].expand(B, L),
            "step_i": window - start[:, None],
            "obs": {
                "tracked_flow": torch.cat([
                    steps["tracked_points"].float(), visible.float()[..., None], (visible & valid).float()[..., None],
                ], dim=-1), # (B, L, M, 5)
                "extrinsics": steps["extrinsics"].float(),
                "end_effector_pos": steps["eef_position"].float(),
                "end_effector_6d_rotation": _rotation_6d(steps["eef_quaternion_wxyz"]),
                "gripper_pos": gripper_signed,
            },
            "act": torch.cat([action[..., :3], _rotation_6d(action[..., 3:7]), action[..., 7:8] * 2.0 - 1.0], dim=-1),
        }
        images = (
            torch.stack(rgb),
            torch.nan_to_num(torch.stack(depth), nan=0.0),
            torch.stack(wrist) if self.has_wrist else None,
        )
        return contexts, step_data, images, None
