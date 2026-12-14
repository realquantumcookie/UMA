from typing import Optional, Union, Tuple, Any, Literal, List, Dict
import numpy as np
import torch
from torch.utils.data import Dataset
from tensordict import TensorDict, NonTensorData
from pathlib import Path
import dataclasses
import copy
import time
import os
import glob
import cv2
import logging

from xbarray.transformations.rotation_conversions.pytorch import (
	euler_angles_to_matrix,
	matrix_to_rotation_6d,
	quaternion_to_matrix,
	rotation_6d_to_matrix,
	matrix_to_euler_angles
)

from unienv_interface.backends.numpy import NumpyComputeBackend
from unienv_interface.backends.pytorch import PyTorchComputeBackend, PyTorchArrayType, PyTorchDeviceType, PyTorchDtypeType, PyTorchRNGType
from unienv_interface.space import Space, DictSpace, BoxSpace, TupleSpace, BinarySpace, TextSpace
from unienv_interface.space.space_utils import batch_utils as sbu, flatten_utils as sfu
from unienv_interface.transformations.dict_transform import DictTransformation
from unienv_interface.transformations.crop import CropTransformation
from unienv_interface.transformations.rescale import RescaleTransformation
from unienv_interface.transformations.chained_transform import ChainedTransformation

from unienv_data import CombinedBatch, FrameStackedBatch, SliceStackedBatch, ReplayBuffer
from unienv_data.base import BatchBase, IndexableType
from unienv_data.storages.dict_storage import DictStorage
from unienv_data.storages.flattened import FlattenedStorage
from unienv_data.storages.pytorch import PytorchTensorStorage
from unienv_data.storages.transformation import TransformedStorage
from unienv_data.storages.video_storage import VideoStorage
from unienv_data.storages.backend_compat import ToBackendOrDeviceStorage
from unienv_data.transformations.image_compress import ImageCompressTransformation

from uma.pointcloud.flow import randomize_task_flow, randomize_tracked_flow, pad_flow, pad_dim, pick_flow_T_index, pick_flow_progress_index, pick_flow_M_index, pad_remaining_flows, randomize_tracked_flow_with_task_flow
from uma.pointcloud.pointcloud import randomize_pointcloud

from .base import FlowDataAugmentationConfig, IndividualTokenMaskConfig, GRIPPER_BINARIZE_THRESHOLD, signed_gripper_to_unit, with_unit_gripper
from .lru import worker_lru_cache
from ..policy.input_output import UMATokenItem, UMAImageContext, UMAContextItem, UMAFlowSpecContextItem, UMAMaskedTokens, dict_replace, transform_3d

log = logging.getLogger(__name__)

class SingleCamDataset(BatchBase[
	Tuple[UMAImageContext, UMAMaskedTokens],
	PyTorchArrayType,
	PyTorchDeviceType,
	PyTorchDtypeType,
	PyTorchRNGType,
]):
	is_mutable = False
	# get_at() normalizes every camera context to the vision encoder's fixed
	# resolution before returning.  The declared BatchBase space must describe
	# that returned value rather than the raw replay-buffer video resolution;
	# CombinedBatch allocates mixed-dataset outputs from this contract.
	OUTPUT_IMAGE_HEIGHT = 224
	OUTPUT_IMAGE_WIDTH = 224

	# ========== Static Methods for Replay Buffer / Epcontext Loading ==========

	@staticmethod
	def get_rb_space(
		robot_data : bool,
		n_tracked_flow : bool,
		image_height : int = 224,
		image_width : int = 224,
		gripper_camera : bool = False,
		device : Optional[Union[str, torch.device]] = None
	) -> DictSpace:
		ret_d = {
			"obs": {
				"rgb": BoxSpace(
					PyTorchComputeBackend,
					low=0,
					high=255,
					shape=(image_height, image_width, 3),
					dtype=torch.uint8,
					device=device,
				),
				"depth": BoxSpace(
					PyTorchComputeBackend,
					low=0,
					high=torch.inf,
					shape=(image_height, image_width),
					dtype=torch.float32,
					device=device,
				),
				"tracked_flow": BoxSpace(
					PyTorchComputeBackend,
					low=-torch.inf,
					high=torch.inf,
					shape=(n_tracked_flow, 5),
					dtype=torch.float32,
					device=device,
				),
				"extrinsics": BoxSpace(
					PyTorchComputeBackend,
					low=-torch.inf,
					high=torch.inf,
					shape=(3, 4),
					dtype=torch.float32,
					device=device,
				)
			},
			"episode_id": BoxSpace(
				PyTorchComputeBackend,
				0, torch.inf,
				torch.int32,
				shape=(),
				device=device
			),
			"step_i": BoxSpace(
				PyTorchComputeBackend,
				0, torch.inf,
				torch.int32,
				shape=(),
				device=device
			)
		}
		if robot_data:
			ret_d['obs'].update({
				"end_effector_pos": BoxSpace( # In robot base frame (x = forward, y = left, z = up)
					PyTorchComputeBackend,
					low=-torch.inf,
					high=torch.inf,
					shape=(3,),
					dtype=torch.float32,
					device=device,
				),
				"end_effector_6d_rotation": BoxSpace( # In robot base frame (x = forward, y = left, z = up)
					PyTorchComputeBackend,
					low=-torch.inf,
					high=torch.inf,
					shape=(6,),
					dtype=torch.float32,
					device=device,
				),
				"gripper_pos": BoxSpace( # (-1 open, 1 closed)
					PyTorchComputeBackend,
					low=-1,
					high=1,
					shape=(),
					dtype=torch.float32,
					device=device,
				),
				"qpos": BoxSpace(
					PyTorchComputeBackend,
					low=-torch.inf,
					high=torch.inf,
					shape=(1,7),
					dtype=torch.float32,
					device=device,
				),
				"qvel": BoxSpace(
					PyTorchComputeBackend,
					low=-torch.inf,
					high=torch.inf,
					shape=(1,7),
					dtype=torch.float32,
					device=device,
				),
			})
			ret_d['act'] = BoxSpace(
				PyTorchComputeBackend,
				-torch.inf,
				torch.inf,
				shape=(10,),
				dtype=torch.float32,
				device=device,
			)
		if gripper_camera:
			ret_d['obs'].update({
				"gripper_rgb": BoxSpace(
					PyTorchComputeBackend,
					low=0,
					high=255,
					shape=(image_height, image_width, 3),
					dtype=torch.uint8,
					device=device,
				),
				"gripper_intrinsics": BoxSpace(
					PyTorchComputeBackend,
					low=-torch.inf,
					high=torch.inf,
					shape=(3, 3),
					dtype=torch.float32,
					device=device,
				),
				"gripper_extrinsics": BoxSpace(
					PyTorchComputeBackend,
					low=-torch.inf,
					high=torch.inf,
					shape=(3, 4),
					dtype=torch.float32,
					device=device,
				),
			})
		return DictSpace(
			PyTorchComputeBackend,
			ret_d,
			device=device
		)

	@staticmethod
	def init_replay_buffer(
		save_dir : Path,
		rb_space : DictSpace,
		capacity : int,
		use_hardware_acceleration : bool = False,
	) -> ReplayBuffer:
		hwaccel = 'auto' if use_hardware_acceleration else None
		step_save_location = save_dir / "step_data"
		ep_save_location = save_dir / "episode_context"

		step_save_location.mkdir(parents=True, exist_ok=True)
		ep_save_location.mkdir(parents=True, exist_ok=True)

		storage_cls_map = {
			"obs/rgb": VideoStorage,
			"obs/depth": ToBackendOrDeviceStorage,
			"*": FlattenedStorage
		}
		rgb_storage_kwargs = {
			"hardware_acceleration": hwaccel,
			"codec": VideoStorage.get_auto_codec("hevc") if use_hardware_acceleration else "hevc",
			"file_ext": "mp4",
			"buffer_pixel_format": "rgb24",
		}
		depth_storage_kwargs = depth_storage_kwargs = {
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
					CropTransformation(
						crop_low=0.0,
						crop_high=65.535
					),
					RescaleTransformation(
						0,
						65535,
						new_dtype=np.uint16
					)
				])
			},
			"backend": NumpyComputeBackend,
		}

		key_kwargs = {
			"obs/rgb": rgb_storage_kwargs,
			"obs/depth": depth_storage_kwargs
		}

		# Add gripper camera storage configs if present in space
		obs_space = rb_space['obs']
		has_gripper = 'gripper_rgb' in obs_space.spaces
		if has_gripper:
			storage_cls_map["obs/gripper_rgb"] = VideoStorage
			key_kwargs["obs/gripper_rgb"] = rgb_storage_kwargs

		step_rb = ReplayBuffer.create(
			DictStorage,
			rb_space,
			storage_cls_map=storage_cls_map,
			type_kwargs = {
				FlattenedStorage: {
					"inner_storage_cls": PytorchTensorStorage,
					"is_memmap": True,
				}
			},
			key_kwargs=key_kwargs,
			cache_path=step_save_location,
			capacity=capacity,
			multiprocessing=False
		)
		return step_rb
	
	@staticmethod
	def load_replay_buffer(
		save_dir : Path,
		device=None,
		use_hardware_acceleration : bool = False,
		single_instance_space : Optional[Space] = None,
	) -> ReplayBuffer:
		step_save_location = save_dir / "step_data"
		ep_save_location = save_dir / "episode_context"
		assert step_save_location.exists(), "Step data must exist to load"
		assert ep_save_location.exists(), "Episode context must exist to load"
		hw_accel = 'auto' if use_hardware_acceleration else None
		return ReplayBuffer.load_from(
			step_save_location,
			backend=PyTorchComputeBackend,
			device=device,
			single_instance_space=single_instance_space,
			key_kwargs={
				"*": {
					"is_memmap": False # For proprioception / actions, we don't memmap them (copy to memory)
				},
				"obs/rgb": {
					"hardware_acceleration": hw_accel,
					"seek_mode": "exact",
					"decode_backend": "auto",
				},
				"obs/depth": {
					"hardware_acceleration": hw_accel,
					"seek_mode": "exact",
					"decode_backend": "pyav",
				},
				"obs/gripper_rgb": {
					"hardware_acceleration": hw_accel,
					"seek_mode": "exact",
					"decode_backend": "auto",
				},
			},
			multiprocessing=True,
		)
	
	@staticmethod
	def save_episode_context(
		save_dir : Path,
		episode_id : int,
		origin_is_robot_base : bool,
		intrinsics : Union[torch.Tensor, np.ndarray],
		achieved_flows : Union[torch.Tensor, np.ndarray],
		flow_moving_mask : Union[torch.Tensor, np.ndarray],
		language_instructions : List[str],
		language_instructions_post_annotated : bool,
		extrinsics : Optional[Union[torch.Tensor, np.ndarray]] = None,
		initial_frame_rgb : Optional[Union[torch.Tensor, np.ndarray]] = None,
		initial_frame_depth : Optional[Union[torch.Tensor, np.ndarray]] = None,
	) -> None:
		ep_save_location = save_dir / "episode_context"
		episode_context = {
			"origin_is_robot_base": np.array(origin_is_robot_base),
			"intrinsics": intrinsics if isinstance(intrinsics, np.ndarray) else intrinsics.cpu().numpy(),
			"achieved_flows": achieved_flows if isinstance(achieved_flows, np.ndarray) else achieved_flows.cpu().numpy(),
			"flow_moving_mask": flow_moving_mask if isinstance(flow_moving_mask, np.ndarray) else flow_moving_mask.cpu().numpy(),
			"language_instructions": np.array(language_instructions, dtype=str),
			"language_instructions_post_annotated": np.array(language_instructions_post_annotated),
		}
		if extrinsics is not None:
			extrinsics_np = extrinsics if isinstance(extrinsics, np.ndarray) else extrinsics.cpu().numpy()
			episode_context["extrinsics"] = extrinsics_np.astype(np.float32)
		np.savez_compressed(
			ep_save_location / f"{episode_id}.npz",
			**episode_context
		)
		# Save initial frame RGB as JPEG
		if initial_frame_rgb is not None:
			rgb_np = initial_frame_rgb if isinstance(initial_frame_rgb, np.ndarray) else initial_frame_rgb.cpu().numpy()
			# Convert RGB to BGR for cv2
			bgr_np = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)
			cv2.imwrite(str(ep_save_location / f"{episode_id}_initial_rgb.jpg"), bgr_np)
		# Save initial frame depth as 16-bit PNG
		if initial_frame_depth is not None:
			depth_np = initial_frame_depth if isinstance(initial_frame_depth, np.ndarray) else initial_frame_depth.cpu().numpy()
			# Clip to [0, 2.0] meters and rescale to uint16 [0, 65535]
			depth_clipped = np.clip(depth_np, 0.0, 2.0)
			depth_uint16 = (depth_clipped / 2.0 * 65535).astype(np.uint16)
			cv2.imwrite(str(ep_save_location / f"{episode_id}_initial_depth.png"), depth_uint16)
	
	@staticmethod
	def load_episode_context(
		save_dir : Path,
		episode_id : int,
	):
		ep_save_location = save_dir / "episode_context"
		npz_data = np.load(
			ep_save_location / f"{episode_id}.npz"
		)
		episode_context = {
			"origin_is_robot_base": bool(npz_data["origin_is_robot_base"].item()),
			"intrinsics": torch.from_numpy(npz_data['intrinsics']),
			"achieved_flows": torch.from_numpy(npz_data['achieved_flows']),
			"flow_moving_mask": torch.from_numpy(npz_data['flow_moving_mask']),
			"language_instructions": npz_data['language_instructions'], # numpy array of strings
			"language_instructions_post_annotated": bool(npz_data['language_instructions_post_annotated'].item())
		}
		# Load extrinsics from NPZ (if present)
		if "extrinsics" in npz_data:
			episode_context["extrinsics"] = torch.from_numpy(npz_data['extrinsics'])
		# Load initial frame RGB (.jpg)
		rgb_path = ep_save_location / f"{episode_id}_initial_rgb.jpg"
		if rgb_path.exists():
			bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
			episode_context["initial_frame_rgb"] = torch.from_numpy(
				cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
			)
		# Load initial frame depth (.png, 16-bit)
		depth_path = ep_save_location / f"{episode_id}_initial_depth.png"
		if depth_path.exists():
			depth_uint16 = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
			# Rescale from uint16 [0, 65535] back to float32 meters [0, 2.0]
			episode_context["initial_frame_depth"] = torch.from_numpy(
				(depth_uint16.astype(np.float32) / 65535.0 * 2.0)
			)
		return episode_context
	
	@staticmethod
	def separate_replay_buffers(
		replay_buffer : ReplayBuffer
	) -> Tuple[ReplayBuffer, Tuple[ReplayBuffer, ReplayBuffer, Optional[ReplayBuffer]]]:
		storage : DictStorage = replay_buffer.storage
		rgb_storage = storage.storage_map['obs/rgb']
		depth_storage = storage.storage_map['obs/depth']
		gripper_rgb_storage = storage.storage_map.get('obs/gripper_rgb', None)
		storage_residual = storage.storage_map['*']

		def _make_rb(s):
			if s is None:
				return None
			return ReplayBuffer(
				s,
				replay_buffer.storage_path_relative,
				replay_buffer.count,
				replay_buffer.offset,
				replay_buffer.cache_path
			)

		return (
			_make_rb(storage_residual),
			(
				_make_rb(rgb_storage),
				_make_rb(depth_storage),
				_make_rb(gripper_rgb_storage),
			)
		)
	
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
		use_achieved_action : bool = True,
		binarize_gripper : bool = False,
		flow_saved_in_cam_frame : bool = True,
		detach_tracking : bool = False,
		use_hardware_acceleration : bool = False,
		epcontext_cache_size : int = 0,
		seed : int = 0,
	):
		paths = [] if paths is None else list(paths)
		if parent_path is not None:
			candidate_folders = glob.glob(os.path.join(parent_path, "*"))
			paths.extend([cf for cf in candidate_folders if os.path.isdir(cf)])
		paths = [Path(p) for p in paths]
		assert len(paths) > 0, f"At least one path must be provided, {parent_path}:{paths}"
		
		self.paths = paths
		
		_raw_buffers = []
		_shared_space = None
		for path in paths:
			rb = __class__.load_replay_buffer(path, device='cpu', use_hardware_acceleration=use_hardware_acceleration, single_instance_space=_shared_space)
			if _shared_space is None:
				_shared_space = rb.single_space
			_raw_buffers.append(rb)

		separated_replay_buffers = [self.separate_replay_buffers(rb) for rb in _raw_buffers]
		token_buffers = [rb[0] for rb in separated_replay_buffers]
		rgb_image_buffers = [rb[1][0] for rb in separated_replay_buffers]
		depth_image_buffers = [rb[1][1] for rb in separated_replay_buffers]
		gripper_rgb_buffers = [rb[1][2] for rb in separated_replay_buffers if rb[1][2] is not None]
		assert len(gripper_rgb_buffers) == 0 or len(gripper_rgb_buffers) == len(token_buffers), "Either all paths provide gripper camera data or none do"

		stacked_token_buffers = [
			SliceStackedBatch(
				token_buffer,
				fixed_offset=torch.concat([
					torch.arange(-obs_horizon, pred_horizon + 1, dtype=torch.int64),
					torch.tensor(far_future_times, dtype=torch.int64),
				]),
				get_valid_mask_function=SliceStackedBatch.get_valid_mask_function_with_episodeid_key(
					"episode_id"
				)
			)
			for token_buffer in token_buffers
		]
		has_gripper = len(gripper_rgb_buffers) > 0
		if len(stacked_token_buffers) > 1:
			self.replay_buffer = CombinedBatch(
				stacked_token_buffers,
				use_thread_pool=False
			)
			self.replay_buffer_rgb_image = CombinedBatch(
				rgb_image_buffers,
				use_thread_pool=False
			)
			self.replay_buffer_depth_image = CombinedBatch(
				depth_image_buffers,
				use_thread_pool=False
			)
			self.replay_buffer_gripper_rgb = CombinedBatch(
				gripper_rgb_buffers,
				use_thread_pool=False
			) if has_gripper else None
		else:
			self.replay_buffer = stacked_token_buffers[0]
			self.replay_buffer_rgb_image = rgb_image_buffers[0]
			self.replay_buffer_depth_image = depth_image_buffers[0]
			self.replay_buffer_gripper_rgb = gripper_rgb_buffers[0] if has_gripper else None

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
			flow_saved_in_cam_frame=flow_saved_in_cam_frame,
			detach_tracking=detach_tracking,
			epcontext_cache_size=epcontext_cache_size,
			seed=seed,
		)

	def _init_sampling(
		self,
		*,
		pred_action : bool,
		valid_action : bool,
		pred_flow : bool,
		valid_flow : bool,
		obs_horizon : int,
		pred_horizon : int,
		far_future_times : List[int],
		augmentation_config : FlowDataAugmentationConfig,
		randomize_image : bool,
		use_achieved_action : bool,
		binarize_gripper : bool,
		flow_saved_in_cam_frame : bool,
		detach_tracking : bool,
		epcontext_cache_size : int,
		seed : int,
	) -> None:
		"""Sampling settings, RNGs and the output space, shared with datasets that load their data differently
		(:class:`uma.data.episode_dataset.EpisodeDataset`)."""
		self.obs_horizon = obs_horizon
		self.pred_horizon = pred_horizon
		self.far_future_times = far_future_times

		self.pred_action = pred_action
		self.valid_action = valid_action
		self.pred_flow = pred_flow
		self.valid_flow = valid_flow

		self.base_seed = int(seed)
		self._worker_seed = None
		self.np_rng = np.random.default_rng(self.base_seed)
		self.rng = torch.Generator().manual_seed(self.base_seed)

		self.augmentation_config = augmentation_config
		self.use_achieved_action = use_achieved_action
		self.binarize_gripper = binarize_gripper
		self.flow_saved_in_cam_frame = flow_saved_in_cam_frame
		self.detach_tracking = detach_tracking
		self.randomize_image = randomize_image
		if epcontext_cache_size > 0:
			self.load_episode_context = worker_lru_cache(epcontext_cache_size)(__class__.load_episode_context)

		super().__init__(
			single_space=TupleSpace(
				PyTorchComputeBackend,
				(
					UMAImageContext.create_space(
						batch_shape=(),
						image_height=self.OUTPUT_IMAGE_HEIGHT,
						image_width=self.OUTPUT_IMAGE_WIDTH,
						flow_spec_T_fs_max=augmentation_config.max_flow_timesteps,
						flow_spec_M_max=augmentation_config.max_flow_spec_points,
						max_language_length=augmentation_config.language_max_length,
					),
					TupleSpace(PyTorchComputeBackend,
						[
							UMAFlowSpecContextItem.create_space(
								batch_shape=(),
								flow_spec_T_fs_max=augmentation_config.max_flow_timesteps,
								flow_spec_M_max=augmentation_config.max_flow_spec_points,
								image_height=self.OUTPUT_IMAGE_HEIGHT,
								image_width=self.OUTPUT_IMAGE_WIDTH,
							)
						] * augmentation_config.n_contrastive_positive_fs_per_batch + [
						UMAContextItem.create_space(
							sequence_shape=(),
							data_space=TextSpace(
								PyTorchComputeBackend,
								max_length=self.augmentation_config.language_max_length,
							),
						)
						] * augmentation_config.n_contrastive_positive_language_per_batch
					),
					UMAMaskedTokens.create_space(
						batch_shape=(),
						total_horizon=obs_horizon + pred_horizon + len(far_future_times),
						flow_M_max=augmentation_config.max_tracked_flow_points,
					)
				)
			),
			single_metadata_space=None,
		)

	def __len__(self):
		return len(self.replay_buffer)

	def _ensure_worker_rng(self):
		worker_info = torch.utils.data.get_worker_info()
		worker_seed = self.base_seed if worker_info is None else int(worker_info.seed)
		if self._worker_seed != worker_seed:
			self.np_rng = np.random.default_rng(worker_seed % (2 ** 32))
			self.rng = torch.Generator().manual_seed(worker_seed)
			self._worker_seed = worker_seed

	def _get_raw_at(
		self,
		idx: torch.Tensor
	) -> Tuple[
		List[Dict[str, Any]], # Episode contexts
		Dict[str, Any],  # Step data (B, L, ...)
		Tuple[
			torch.Tensor, # RGB
			torch.Tensor, # Depth
			Optional[torch.Tensor], # Gripper RGB
		],
		Optional[torch.Tensor] # Batch IDs
	]:
		"""
		Get raw episode contexts and step data at the specified indices.
		"""
		step_data, metadata = self.replay_buffer.get_at_with_metadata(idx)
		rgb_data = self.replay_buffer_rgb_image.get_at(idx)
		depth_data = self.replay_buffer_depth_image.get_at(idx)
		gripper_rgb_data = self.replay_buffer_gripper_rgb.get_at(idx) if self.replay_buffer_gripper_rgb is not None else None

		B = idx.shape[0]
		batch_ids = metadata.get("batch_index", None) if metadata is not None else None
		episode_ids = step_data['episode_id'][:, self.obs_horizon]

		all_epcontexts = []
		for i in range(B):
			assert int(episode_ids[i]) == episode_ids[i], "Episode ID is not an integer"
			current_batch_id = int(batch_ids[i]) if batch_ids is not None else None

			epcontext_i_loaded = self.load_episode_context(
				self.paths[current_batch_id] if current_batch_id is not None else self.paths[0],
				int(episode_ids[i])
			)
			all_epcontexts.append(epcontext_i_loaded)

		return all_epcontexts, step_data, (rgb_data, depth_data, gripper_rgb_data), batch_ids

	def postprocess_action(
		self,
		action : torch.Tensor
	) -> torch.Tensor:
		"""
		Postprocess the action tensor to match the expected shape and type.
		"""
		new_action = action
		if self.binarize_gripper:
			gripper_close = (new_action[..., -1:] > GRIPPER_BINARIZE_THRESHOLD).to(new_action.dtype)
			new_action = torch.cat([
				new_action[..., :-1],
				gripper_close
			], dim=-1)
		return new_action

	@torch.inference_mode()
	def get_at(
		self, 
		idx : Union[IndexableType, PyTorchArrayType]
	) -> Tuple[UMAImageContext, UMAMaskedTokens]:
		if isinstance(idx, int):
			return sbu.get_at(
				self._batched_space,
				self.get_at(torch.tensor([idx], dtype=torch.int64)),
				0
			)
		elif idx is Ellipsis:
			idx = torch.arange(len(self))
		elif isinstance(idx, slice):
			idx = torch.arange(*idx.indices(len(self)))
		elif isinstance(idx, torch.Tensor) and PyTorchComputeBackend.dtype_is_boolean(idx.dtype):
			idx = torch.nonzero(idx, as_tuple=False).squeeze(-1)

		assert isinstance(idx, torch.Tensor), "Index must be an integer, slice, ellipsis, or torch.Tensor"
		B = idx.shape[0]
		self._ensure_worker_rng()

		# Get raw data
		raw_contexts, step_data, (rgb_data, depth_data, gripper_rgb_data), batch_ids = self._get_raw_at(idx)

		if batch_ids is None:
			batch_ids = torch.zeros(B, dtype=torch.int64)

		context_idx = torch.arange(
			1, self.obs_horizon + 1
		)
		normal_idx = torch.arange(
			1, self.obs_horizon + self.pred_horizon + len(self.far_future_times) + 1
		)

		current_ts = step_data['step_i'][:, self.obs_horizon] # Current time step in the episode, starting from 0        

		min_flow_spec_points = self.augmentation_config.min_flow_spec_points
		max_flow_spec_points = self.augmentation_config.max_flow_spec_points
		min_tracked_flow_points = self.augmentation_config.min_tracked_flow_points
		max_tracked_flow_points = self.augmentation_config.max_tracked_flow_points

		# Sample target number of keypoints for flow spec and tracked flow independently.
		target_flow_spec_Ms = [self.np_rng.integers(
			min_flow_spec_points,
			max_flow_spec_points + 1
		) for _ in range(self.augmentation_config.n_contrastive_positive_fs_per_batch + 1)]
		target_moving_flow_spec_Ms = []
		for target_flow_spec_M in target_flow_spec_Ms:
			if target_flow_spec_M > 1 and self.np_rng.random() < self.augmentation_config.p_flow_nonmoving:
				target_moving_flow_spec_M = self.np_rng.integers(
					1,
					target_flow_spec_M
				)
			else:
				target_moving_flow_spec_M = target_flow_spec_M
			target_moving_flow_spec_Ms.append(target_moving_flow_spec_M)

		target_tracked_flow_M = self.np_rng.integers(
			min_tracked_flow_points,
			max_tracked_flow_points + 1
		) if self.detach_tracking else target_flow_spec_Ms[0]
		if not self.detach_tracking:
			target_moving_tracked_flow_M = target_moving_flow_spec_Ms[0]
		elif target_tracked_flow_M > 1 and self.np_rng.random() < self.augmentation_config.p_tracked_flow_nonmoving:
			target_moving_tracked_flow_M = self.np_rng.integers(
				1,
				target_tracked_flow_M
			)
		else:
			target_moving_tracked_flow_M = target_tracked_flow_M

		all_flow_specs = []
		all_absolute_noisy_flow = []
		all_intrinsics = []
		all_extrinsics_valid = []
		for i, context_i in enumerate(raw_contexts):
			flow_i = context_i['achieved_flows'] # (full_T_i, full_M_i, 4)
			
			full_T_i, full_M_i = flow_i.shape[-3:-1]
			flow_i_moving_mask = None if 'flow_moving_mask' not in context_i else context_i['flow_moving_mask']
			if flow_i_moving_mask is not None and flow_i_moving_mask.shape[0] != flow_i.shape[-2]:
				# Pad keypoint numbers to match the flow shape
				flow_i_moving_mask = pad_dim(flow_i_moving_mask, 0, full_M_i)

			flow_i_index_Ts = [pick_flow_T_index(
				flow_i,
				self.np_rng.integers(
					min(full_T_i, self.augmentation_config.min_flow_timesteps),
					min(full_T_i, self.augmentation_config.max_flow_timesteps) + 1
				),
				self.augmentation_config.p_truncate_flow,
				self.np_rng,
				self.rng,
				int(current_ts[i])
			) if not self.augmentation_config.use_distance_sampling else pick_flow_progress_index(
				flow_i,
				self.np_rng.integers(
					min(full_T_i, self.augmentation_config.min_flow_timesteps),
					min(full_T_i, self.augmentation_config.max_flow_timesteps) + 1
				),
				self.rng
			) for _ in range(self.augmentation_config.n_contrastive_positive_fs_per_batch + 1)]
			flow_i_index_M_specs = [pick_flow_M_index(
				flow_i,
				target_flow_spec_M,
				target_moving_flow_spec_M,
				self.np_rng,
				self.rng,
				is_moving_mask=flow_i_moving_mask
			) for target_flow_spec_M, target_moving_flow_spec_M in zip(target_flow_spec_Ms, target_moving_flow_spec_Ms)]
			flow_i_index_M_tracked = pick_flow_M_index(
				flow_i,
				target_tracked_flow_M,
				target_moving_tracked_flow_M,
				self.np_rng,
				self.rng,
				is_moving_mask=flow_i_moving_mask
			) if self.detach_tracking else flow_i_index_M_specs[0]
			tracked_flow_i = step_data['obs']['tracked_flow'][i, normal_idx] # (L, M_track, 5)

			subsampled_flow_is = [
				flow_i[flow_i_index_T][:, flow_i_index_M_spec] # (T, target_flow_spec_M, 4)
				for flow_i_index_T, flow_i_index_M_spec in zip(flow_i_index_Ts, flow_i_index_M_specs)
			]
			
			# used as absolute flow tokens when the flow is observed
			dense_absolute_noisy_flow_i = tracked_flow_i[:, flow_i_index_M_tracked] # (L, target_tracked_flow_M, 5)
			
			# Populate the lists and global max T
			all_flow_specs.append(subsampled_flow_is)
			all_absolute_noisy_flow.append(dense_absolute_noisy_flow_i)

			# Intrinsics and Extrinsics
			selected_view_camera_intrinsic_i = context_i['intrinsics'] # (3, 3)
			assert selected_view_camera_intrinsic_i.shape == (3, 3)
			all_intrinsics.append(selected_view_camera_intrinsic_i) # (3, 3)
			extrinsic_valid_i = context_i['origin_is_robot_base']
			all_extrinsics_valid.append(extrinsic_valid_i)

		# L is the total horizon length
		L = self.obs_horizon + self.pred_horizon + len(self.far_future_times)

		# aggregate the flow spec and absolute flows
		all_flow_specs = torch.stack([
			torch.stack([
				pad_flow(flow_i, self.augmentation_config.max_flow_timesteps, max_flow_spec_points)
				for flow_i in flow_is
			], dim=0)
			for flow_is in all_flow_specs
		], dim=0).float() # (B, max_T_subsampled, target_flow_spec_M, 4)
		all_absolute_noisy_flow = torch.stack([
			pad_flow(flow_i, L, max_tracked_flow_points)
			for flow_i in all_absolute_noisy_flow
		], dim=0).float() # (B, prefetch_horizon + postfetch_horizon + 1, target_tracked_flow_M, 5)
		all_absolute_flow = torch.concat([
			all_absolute_noisy_flow[..., :3],
			all_absolute_noisy_flow[..., -1:]
		], dim=-1)
		# Aggregate extrinsics and intrinsics
		all_intrinsics = torch.stack(all_intrinsics, dim=0).float() # (B, 3, 3)
		all_extrinsics = step_data['obs']['extrinsics'][:, self.obs_horizon] # (B, 3, 4)
		all_extrinsics_valid = torch.tensor(all_extrinsics_valid, dtype=torch.bool)
		assert all_extrinsics.shape == (B, 3, 4) or all_extrinsics.shape == (B, 4, 4), "Extrinsics must be of shape (B, 3, 4) or (B, 4, 4)"
		assert all_intrinsics.shape == (B, 3, 3), "Intrinsics must be of shape (B, 3, 3)"
		assert all_extrinsics_valid.shape == (B, )

		# Perform augmentation on absolute_noisy_flow
		all_absolute_noisy_flow = randomize_tracked_flow_with_task_flow(
			all_absolute_flow,
			all_absolute_noisy_flow,
			self.augmentation_config.p_tracked_flow_at_start,
			self.rng
		)
		all_absolute_noisy_flow = randomize_tracked_flow(
			all_absolute_noisy_flow,
			self.augmentation_config.p_perturb_individual_tracked_flow,
			self.augmentation_config.perturb_tracked_flows_std,
			self.augmentation_config.perturb_tracked_flows_occluded_std,
			self.rng,
			copy=True
		) # (B, L, target_flow_M, 5)

		# Collect initial frame data from episode contexts
		H_img, W_img = rgb_data.shape[1], rgb_data.shape[2]
		initial_rgb_list = []
		initial_depth_list = []
		initial_intrinsics_list = []
		initial_extrinsics_list = []
		initial_valid_list = []
		for i, context_i in enumerate(raw_contexts):
			has_initial = 'initial_frame_rgb' in context_i
			if has_initial:
				initial_rgb_list.append(context_i['initial_frame_rgb'])
				initial_depth_list.append(context_i['initial_frame_depth'])
				initial_intrinsics_list.append(context_i.get('intrinsics', all_intrinsics[i]))
				initial_extrinsics_list.append(context_i.get('extrinsics', all_extrinsics[i]))
				initial_valid_list.append(True)
			else:
				initial_rgb_list.append(torch.zeros(H_img, W_img, 3, dtype=torch.uint8))
				initial_depth_list.append(torch.zeros(H_img, W_img, dtype=torch.float32))
				initial_intrinsics_list.append(all_intrinsics[i])
				initial_extrinsics_list.append(all_extrinsics[i])
				initial_valid_list.append(False)
		initial_rgb_batch = torch.stack(initial_rgb_list, dim=0)
		initial_depth_batch = torch.stack(initial_depth_list, dim=0)
		initial_rgb_batch = (initial_rgb_batch.permute(0, 3, 1, 2) / 255.0).contiguous() # (B, 3, H, W)
		initial_intrinsics_batch = torch.stack(initial_intrinsics_list, dim=0)
		initial_extrinsics_batch = torch.stack(initial_extrinsics_list, dim=0)
		initial_valid_mask = torch.tensor(initial_valid_list, dtype=torch.bool)
		if not bool(torch.all(initial_valid_mask).item()):
			log.warning(
				"Missing initial-frame observations for some single-camera samples; disabling initial-frame conditioning for those items."
			)

		# Start constructing dataset reading results
		# Read and construct the context
		rgb_image = rgb_data # (B, H, W, 3)
		depth_image = depth_data # (B, H, W)
		depth_image = torch.nan_to_num(depth_image, 0, 0, 0)
		depth_image[depth_image < 0] = 0
		depth_image[depth_image > 2] = 0
		if depth_image.shape[-1] == 1:
			depth_image = depth_image.squeeze(-1)

		# Gripper camera data
		has_gripper = gripper_rgb_data is not None
		if has_gripper:
			gripper_rgb_image = gripper_rgb_data # (B, H, W, 3)
			gripper_valid_mask = self.augmentation_config.gripper_context_mask_cfg.construct_valid_mask(
				batch_size=B,
				rng=self.rng,
				device=gripper_rgb_image.device,
			) # (B,)

		depth_valid_mask = self.augmentation_config.depth_context_mask_cfg.construct_valid_mask(
			batch_size=B,
			rng=self.rng,
			device=depth_image.device,
		) # (B,)
		
		extrinsics_valid_mask = self.augmentation_config.extrinsics_context_mask_cfg.construct_valid_mask(
			batch_size=B,
			rng=self.rng,
			device=all_extrinsics.device
		) # (B,)
		extrinsics_valid_mask &= all_extrinsics_valid

		language_annotations = [[] for _ in range(self.augmentation_config.n_contrastive_positive_language_per_batch + 1)] # (n_contrastive_languages + 1, B)
		language_annotations_valid_masks = torch.zeros((B, self.augmentation_config.n_contrastive_positive_language_per_batch + 1), dtype=torch.bool, device=rgb_image.device)
		for i, context_i in enumerate(raw_contexts):
			language_anns_i = context_i['language_instructions']
			if len(language_anns_i) == 0:
				for j in range(self.augmentation_config.n_contrastive_positive_language_per_batch + 1):
					language_annotations[j].append("")
					language_annotations_valid_masks[i, j] = False
				continue
			
			self.np_rng.shuffle(language_anns_i)
			for j in range(self.augmentation_config.n_contrastive_positive_language_per_batch + 1):
				if j < len(language_anns_i):
					language_annotations[j].append(language_anns_i[j])
					language_annotations_valid_masks[i, j] = True
				else:
					language_annotations[j].append("")
					language_annotations_valid_masks[i, j] = False

		all_flow_spec_contexts = []
		for i, all_flow_spec in enumerate(all_flow_specs.unbind(dim=1)):
			flow_spec_position = all_flow_spec[..., :3]
			flow_spec_valid_mask = self.augmentation_config.flow_spec_context_mask_cfg.construct_valid_mask(
				batch_size=B,
				sequence_shape=flow_spec_position.shape[1:-1],
				rng=self.rng,
				device=all_flow_spec.device
			)
			flow_spec_valid_mask &= torch.logical_and(
				all_flow_spec[..., -1] != 0,
				torch.all(torch.logical_not(torch.isnan(flow_spec_position)), dim=-1)
			)
			flow_spec_position = torch.nan_to_num(flow_spec_position, 0, 0, 0)
			
			flow_spec_context = UMAFlowSpecContextItem.create(
				flow_spec_position,
				initial_rgb_batch,
				initial_depth_batch,
				initial_intrinsics_batch,
				initial_extrinsics_batch,
				flow_spec_valid_mask
			)
			if not self.flow_saved_in_cam_frame:
				flow_spec_context = dict_replace(
					flow_spec_context,
					flow_spec=transform_3d(
						flow_spec_context['flow_spec'],
						initial_extrinsics_batch
					)
				)
			all_flow_spec_contexts.append(flow_spec_context)

		# Perform instruction type selection
		language_instructions_selected_mask, flow_spec_selected_mask = self.augmentation_config.construct_instruction_valid_masks(
			language_annotations_valid_masks[:, 0],
			all_flow_spec_contexts[0]['valid_mask'],
			rng=self.rng,
		)
		language_annotations_valid_masks[:, 0] &= language_instructions_selected_mask
		all_flow_spec_contexts[0] = dict_replace(
			all_flow_spec_contexts[0],
			valid_mask=all_flow_spec_contexts[0]['valid_mask'] & flow_spec_selected_mask
		)

		context = UMAImageContext.create(
			image=UMAContextItem.create(
				token_data=rgb_image.permute(0, 3, 1, 2) / 255.0, # (B, 3, H, W)
				valid_mask=None,
				sequence_shape=(B,)
			),
			depth=UMAContextItem.create(
				token_data=depth_image,
				valid_mask=depth_valid_mask,
				sequence_shape=(B,)
			),
			intrinsics=UMAContextItem.create(
				token_data=all_intrinsics,
				valid_mask=None,
				sequence_shape=(B,)
			),
			extrinsics=UMAContextItem.create(
				token_data=all_extrinsics,
				valid_mask=extrinsics_valid_mask,
				sequence_shape=(B,)
			),
			gripper_image=UMAContextItem.create(
				token_data=gripper_rgb_image.permute(0, 3, 1, 2) / 255.0,
				valid_mask=gripper_valid_mask,
				sequence_shape=(B,)
			) if has_gripper else None,
			language_instructions=UMAContextItem.create(
				token_data=np.array(language_annotations[0], dtype=object),
				valid_mask=language_annotations_valid_masks[:, 0],
				sequence_shape=(B,),
			),
			flow_spec_context=all_flow_spec_contexts[0],
			flow_spec_T_fs_max=self.augmentation_config.max_flow_timesteps,
			flow_spec_M_max=max_flow_spec_points,
		)
		
		# Read and construct masked tokens
		if "end_effector_pos" in step_data['obs']:
			proprioception_absolute = torch.concat([
				step_data['obs']['end_effector_pos'][:, context_idx],
				step_data['obs']['end_effector_6d_rotation'][:, context_idx],
				signed_gripper_to_unit(step_data['obs']['gripper_pos'][:, context_idx]).unsqueeze(-1)
			], dim=-1) # (B, L_ctx, 3+6+1)
			relabel_action_pos = step_data['obs']['end_effector_pos'][:, normal_idx]
			relabel_action_rotation = step_data['obs']['end_effector_6d_rotation'][:, normal_idx]
			relabel_action_absolute = torch.concat([
				relabel_action_pos,
				relabel_action_rotation,
				signed_gripper_to_unit(step_data['act'][:, normal_idx][..., -1:])
			], dim=-1)
			if self.use_achieved_action:
				action_absolute = relabel_action_absolute
			else:
				action_absolute = with_unit_gripper(step_data['act'][:, torch.arange(self.obs_horizon + self.pred_horizon)])
				action_absolute = torch.concat([
					action_absolute,
					relabel_action_absolute[:, self.obs_horizon+self.pred_horizon:]
				], dim=1)
			action_absolute[:, :self.obs_horizon] = proprioception_absolute
			action_absolute = self.postprocess_action(action_absolute) # (B, prefetch_horizon + postfetch_horizon + 1, action_dim)
			# Keep raw action trajectories absolute here; policy normalization will
			# re-express rotations relative to the current timestep anchor.
			action_absolute = torch.nan_to_num(action_absolute, 0, 0, 0)
			action_pred_mask, action_valid_mask = self.augmentation_config.action_token_mask_cfg.construct_pred_and_valid_mask(
				batch_size=B,
				keypoint_size=None,
				past_time_size=self.obs_horizon - 1,
				future_time_size=self.pred_horizon,
				far_future_time_size=len(self.far_future_times),
				rng=self.rng,
				device=action_absolute.device
			)
			# Apply valid / pred flag
			action_valid_mask &= self.valid_action
			action_pred_mask &= self.pred_action
			# Normalization anchors action trajectories at the current timestep.
			# Keep a trajectory valid only if its current anchor is valid.
			action_valid_mask = action_valid_mask & action_valid_mask[:, self.obs_horizon - 1:self.obs_horizon]
		else:
			action_absolute = torch.zeros(
				(B, L, 10),
				dtype=torch.float32
			)
			action_pred_mask = torch.zeros(
				(B, L),
				dtype=torch.bool
			)
			action_valid_mask = torch.zeros(
				(B, L),
				dtype=torch.bool
			)

		flow_pred_mask, flow_valid_mask = self.augmentation_config.flow_token_mask_cfg.construct_pred_and_valid_mask(
			batch_size=B,
			keypoint_size=max_tracked_flow_points,
			past_time_size=self.obs_horizon - 1,
			future_time_size=self.pred_horizon,
			far_future_time_size=len(self.far_future_times),
			rng=self.rng,
			device=all_absolute_noisy_flow.device
		)
		# Apply valid / pred flag
		flow_valid_mask &= self.valid_flow
		flow_pred_mask &= self.pred_flow
		
		flow_absolute_target = torch.where(
			flow_pred_mask.unsqueeze(-1),
			torch.concat([
				all_absolute_flow[..., :3],
				all_absolute_noisy_flow[..., 3:4],
				all_absolute_flow[..., -1:]
			], dim=-1),  # Use noisy flow for occlusion mask
			all_absolute_noisy_flow
		)
		flow_valid_mask &= torch.logical_and(
			flow_absolute_target[..., -1] != 0,
			torch.all(torch.logical_not(torch.isnan(flow_absolute_target)), dim=-1)
		)
		# Normalization anchors each flow keypoint at the current timestep.
		# Keep a keypoint valid only if its current anchor is valid.
		flow_valid_mask = flow_valid_mask & flow_valid_mask[:, self.obs_horizon - 1:self.obs_horizon, :]
		flow_absolute_target = torch.nan_to_num(flow_absolute_target[..., :-1], 0, 0, 0)

		masked_tokens = UMAMaskedTokens.create(
			action=UMATokenItem.create(
				token_data=action_absolute,
				pred_mask=action_pred_mask,
				valid_mask=action_valid_mask,
				sequence_shape=(B, L)
			),
			flow=UMATokenItem.create(
				token_data=flow_absolute_target,
				pred_mask=flow_pred_mask,
				valid_mask=flow_valid_mask,
				sequence_shape=(B, L, max_tracked_flow_points),
			),
			flow_M_max=max_tracked_flow_points,
		)
		if not self.flow_saved_in_cam_frame:
			masked_tokens = dict_replace(
				masked_tokens,
				flow=UMATokenItem.transform_3d(
					masked_tokens['flow'],
					all_extrinsics,
				)
			)
		else:
			masked_tokens = dict_replace(
				masked_tokens,
				flow=UMATokenItem.transform_3d(
					UMATokenItem.transform_3d(
						masked_tokens['flow'],
						initial_extrinsics_batch,
						inv=True
					), 
					all_extrinsics
				)
			)

		context = UMAImageContext.resize_image(
			context,
			self.OUTPUT_IMAGE_HEIGHT,
			self.OUTPUT_IMAGE_WIDTH,
		)
		all_remaining_flow_spec_contexts = [
			UMAFlowSpecContextItem.resize_image(
				flow_spec_context,
				self.OUTPUT_IMAGE_HEIGHT,
				self.OUTPUT_IMAGE_WIDTH,
			)
			for flow_spec_context in all_flow_spec_contexts[1:]
		]
		all_remaining_language_contexts = [
			UMAContextItem.create(
				token_data=np.array(language_annotations[j], dtype=object),
				valid_mask=language_annotations_valid_masks[:, j],
				sequence_shape=(B,),
			) for j in range(1, self.augmentation_config.n_contrastive_positive_language_per_batch + 1)
		]
		if self.randomize_image:
			context = UMAImageContext.perform_augmentation(
				context,
			)
			all_remaining_flow_spec_contexts = [
				UMAFlowSpecContextItem.perform_augmentation(
					flow_spec_context,
				)
				for flow_spec_context in all_remaining_flow_spec_contexts
			]
		return context, tuple(all_remaining_flow_spec_contexts + all_remaining_language_contexts), masked_tokens

	def get_at_with_metadata(self, idx):
		return self.get_at(idx), None
