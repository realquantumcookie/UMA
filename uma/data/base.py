from typing import Optional, Union, Dict, Tuple
import torch
import dataclasses

from unienv_data import BatchBase
from unienv_interface.backends.pytorch import PyTorchComputeBackend, PyTorchArrayType, PyTorchDeviceType, PyTorchDtypeType, PyTorchRNGType
from unienv_interface.space import Space, DictSpace, BoxSpace

#: Binarization threshold of the gripper channel (model convention ``0`` open
#: … ``1`` closed): values above it count as closed.
GRIPPER_BINARIZE_THRESHOLD = 0.025


def signed_gripper_to_unit(gripper : torch.Tensor) -> torch.Tensor:
	"""Signed gripper (``-1`` open … ``+1`` closed) → model convention (``0`` … ``1``).

	For datasets stored in the signed convention (real-robot recordings, HOI4D, …);
	Genesis DROID data is already in the model's (and DROID's) ``[0, 1]``
	convention.
	"""
	return (gripper + 1.0) / 2.0


def with_unit_gripper(action : torch.Tensor) -> torch.Tensor:
	"""``action`` with its last (gripper) channel mapped by :func:`signed_gripper_to_unit`."""
	return torch.cat([action[..., :-1], signed_gripper_to_unit(action[..., -1:])], dim=-1)

@dataclasses.dataclass(frozen=True)
class IndividualTokenMaskConfig:
    p_dropout_channel : float = 0.0
    p_pred_channel : float = 0.0

    p_dropout_all_past : float = 0.0
    p_pred_all_past : float = 0.0
    
    p_dropout_all_future : float = 0.0
    p_pred_all_future : float = 0.0
    
    p_dropout_all_far_future : float = 0.0
    p_pred_all_far_future : float = 0.0

    p_dropout_all_future_and_far_future : float = 0.0
    p_pred_all_future_and_far_future : float = 0.0

    p_dropout_past_time : float = 0.0
    p_pred_past_time : float = 0.0

    p_dropout_current_time : float = 0.0
    p_pred_current_time : float = 0.0

    p_dropout_future_time : float = 0.0
    p_pred_future_time : float = 0.0

    p_dropout_far_future : float = 0.0
    p_pred_far_future : float = 0.0
    
    p_dropout_keypoint : float = 0.0
    p_pred_keypoint : float = 0.0
    
    p_dropout_individual : float = 0.0
    p_pred_individual : float = 0.0

    def replace(
        self,
        **changes
    ) -> "IndividualTokenMaskConfig":
        return dataclasses.replace(self, **changes)

    def construct_pred_and_valid_mask(
        self,
        batch_size : Optional[int],
        keypoint_size : Optional[int],
        past_time_size : int,
        future_time_size : int,
        far_future_time_size : int,
        *,
        rng : torch.Generator,
        device : Union[str, torch.device] = "cpu",
    ):  
        time_size = past_time_size + 1 + future_time_size + far_future_time_size
        full_shape = (batch_size or 1, time_size, keypoint_size or 1)
        full_mask_valid = torch.ones(
            full_shape, dtype=torch.bool, device=device
        )
        full_mask_pred = torch.zeros(
            full_shape, dtype=torch.bool, device=device
        )

        # Channel dropout and prediction
        valid_channel = torch.rand(
            full_shape[0:1] + (1, 1), 
            device=device,
            generator=rng
        ) >= self.p_dropout_channel
        full_mask_valid &= valid_channel
        pred_channel = torch.rand(
            full_shape[0:1] + (1, 1), 
            device=device,
            generator=rng
        ) < self.p_pred_channel
        full_mask_pred |= pred_channel

        if past_time_size > 0:
            # All past time dropout and prediction
            valid_all_past = torch.rand(
                full_shape[0:1] + (1, 1), 
                device=device,
                generator=rng
            ) >= self.p_dropout_all_past
            pred_all_past = torch.rand(
                full_shape[0:1] + (1, 1), 
                device=device,
                generator=rng
            ) < self.p_pred_all_past
            full_mask_valid[:, :past_time_size] &= valid_all_past
            full_mask_pred[:, :past_time_size] |= pred_all_past

            # past time dropout and prediction
            valid_past_time = torch.rand(
                full_shape[0:1] + (past_time_size, 1), 
                device=device,
                generator=rng
            ) >= self.p_dropout_past_time
            pred_past_time = torch.rand(
                full_shape[0:1] + (past_time_size, 1), 
                device=device,
                generator=rng
            ) < self.p_pred_past_time
            full_mask_valid[:, :past_time_size] &= valid_past_time
            full_mask_pred[:, :past_time_size] |= pred_past_time

        # Current time dropout and prediction
        valid_current_time = torch.rand(
            full_shape[0:1] + (1, 1), 
            device=device,
            generator=rng
        ) >= self.p_dropout_current_time
        pred_current_time = torch.rand(
            full_shape[0:1] + (1, 1), 
            device=device,
            generator=rng
        ) < self.p_pred_current_time
        full_mask_valid[:, past_time_size:past_time_size + 1] &= valid_current_time
        full_mask_pred[:, past_time_size:past_time_size + 1] |= pred_current_time

        if future_time_size > 0:
            # All future time dropout and prediction
            valid_all_future = torch.rand(
                full_shape[0:1] + (1, 1), 
                device=device,
                generator=rng
            ) >= self.p_dropout_all_future
            pred_all_future = torch.rand(
                full_shape[0:1] + (1, 1), 
                device=device,
                generator=rng
            ) < self.p_pred_all_future
            full_mask_valid[:, past_time_size + 1:past_time_size + 1 + future_time_size] &= valid_all_future
            full_mask_pred[:, past_time_size + 1:past_time_size + 1 + future_time_size] |= pred_all_future

            # future time dropout and prediction
            valid_future_time = torch.rand(
                full_shape[0:1] + (future_time_size, 1), 
                device=device,
                generator=rng
            ) >= self.p_dropout_future_time
            pred_future_time = torch.rand(
                full_shape[0:1] + (future_time_size, 1), 
                device=device,
                generator=rng
            ) < self.p_pred_future_time
            full_mask_valid[:, past_time_size + 1:past_time_size + 1 + future_time_size] &= valid_future_time
            full_mask_pred[:, past_time_size + 1:past_time_size + 1 + future_time_size] |= pred_future_time

        if far_future_time_size > 0:
            # All far future dropout and prediction
            valid_all_far_future = torch.rand(
                full_shape[0:1] + (1, 1), 
                device=device,
                generator=rng
            ) >= self.p_dropout_all_far_future
            pred_all_far_future = torch.rand(
                full_shape[0:1] + (1, 1), 
                device=device,
                generator=rng
            ) < self.p_pred_all_far_future
            full_mask_valid[:, past_time_size + 1 + future_time_size:] &= valid_all_far_future
            full_mask_pred[:, past_time_size + 1 + future_time_size:] |= pred_all_far_future

            # far future time dropout and prediction
            valid_far_future_time = torch.rand(
                full_shape[0:1] + (far_future_time_size, 1), 
                device=device,
                generator=rng
            ) >= self.p_dropout_far_future
            pred_far_future_time = torch.rand(
                full_shape[0:1] + (far_future_time_size, 1), 
                device=device,
                generator=rng
            ) < self.p_pred_far_future
            full_mask_valid[:, past_time_size + 1 + future_time_size:] &= valid_far_future_time
            full_mask_pred[:, past_time_size + 1 + future_time_size:] |= pred_far_future_time

        # future and far future dropout and prediction
        if future_time_size > 0 and far_future_time_size > 0:
            valid_all_future_and_far_future = torch.rand(
                full_shape[0:1] + (1, 1), 
                device=device,
                generator=rng
            ) >= self.p_dropout_all_future_and_far_future
            pred_all_future_and_far_future = torch.rand(
                full_shape[0:1] + (1, 1), 
                device=device,
                generator=rng
            ) < self.p_pred_all_future_and_far_future
            full_mask_valid[:, past_time_size + 1:] &= valid_all_future_and_far_future
            full_mask_pred[:, past_time_size + 1:] |= pred_all_future_and_far_future

        # Keypoint dropout and prediction
        if keypoint_size is not None:
            valid_keypoint = torch.rand(
                full_shape[0:1] + (1, keypoint_size), 
                device=device,
                generator=rng
            ) >= self.p_dropout_keypoint
            pred_keypoint = torch.rand(
                full_shape[0:1] + (1, keypoint_size), 
                device=device,
                generator=rng
            ) < self.p_pred_keypoint
            full_mask_valid &= valid_keypoint
            # For keypoint prediction, we want to predict given a query location at the current step.
            full_mask_pred[:, :past_time_size] |= pred_keypoint
            full_mask_pred[:, past_time_size + 1:] |= pred_keypoint
        
        # Individual dropout and prediction
        valid_individual = torch.rand(
            full_shape,
            device=device,
            generator=rng
        ) >= self.p_dropout_individual
        pred_individual = torch.rand(
            full_shape,
            device=device,
            generator=rng
        ) < self.p_pred_individual
        full_mask_valid &= valid_individual
        full_mask_pred |= pred_individual

        # Perform shape changes
        if keypoint_size is None:
            full_mask_valid = full_mask_valid.squeeze(-1)
            full_mask_pred = full_mask_pred.squeeze(-1)
        if batch_size is None:
            full_mask_valid = full_mask_valid.squeeze(0)
            full_mask_pred = full_mask_pred.squeeze(0)

        return full_mask_pred, full_mask_valid

@dataclasses.dataclass(frozen=True)
class IndividualContextMaskConfig:
    p_dropout_channel : float = 0.0
    p_dropout_individual : float = 0.0

    def construct_valid_mask(
        self,
        batch_size : Optional[int],
        sequence_shape : Tuple[int, ...] = (),
        *,
        rng : torch.Generator,
        device : Union[str, torch.device] = "cpu",
    ):  
        full_shape = (batch_size or 1, *sequence_shape)
        full_mask_valid = torch.ones(
            full_shape, dtype=torch.bool, device=device
        )

        # Channel dropout
        valid_channel = torch.rand(
            full_shape[0:1] + (1,) * (len(full_shape) - 1), 
            device=device,
            generator=rng
        ) >= self.p_dropout_channel
        full_mask_valid &= valid_channel
        # Individual dropout
        valid_individual = torch.rand(
            full_shape,
            device=device,
            generator=rng
        ) >= self.p_dropout_individual
        full_mask_valid &= valid_individual
        if batch_size is None:
            full_mask_valid = full_mask_valid.squeeze(0)
        return full_mask_valid

@dataclasses.dataclass(frozen=True)
class FlowDataAugmentationConfig:
    # Config for contrastive learning
    n_contrastive_positive_fs_per_batch : int = 1
    n_contrastive_positive_language_per_batch : int = 1

    # Config for tokenizing language
    language_max_length : int = 64

    # Config for selecting M
    min_tracked_flow_points : int = 1
    max_tracked_flow_points : int = 32
    min_flow_spec_points : int = 1
    max_flow_spec_points : int = 32

    # Config probability for selecting a point that is not moving
    p_flow_nonmoving : float = 0.2
    p_tracked_flow_nonmoving : float = 1.0

    # Config for selecting T
    min_flow_timesteps : int = 2
    max_flow_timesteps : int = 32
    p_truncate_flow : float = 0.3
    use_distance_sampling : bool = True

    # Config for perturbing tracked flows
    p_perturb_individual_tracked_flow : float = 0.4
    perturb_tracked_flows_std : float = 0.03
    perturb_tracked_flows_occluded_std : float = 0.2
    p_tracked_flow_at_start : float = 0.05

    # Config for masked tokens
    flow_token_mask_cfg : IndividualTokenMaskConfig = IndividualTokenMaskConfig(
        p_dropout_channel=0.0,
        p_dropout_all_past=0.1,
        p_dropout_current_time=0.0,
        p_dropout_all_future=0.1,
        p_dropout_all_far_future=0.5,
        p_dropout_individual=0.05,
        p_pred_all_past=0.1,
        p_pred_all_future=0.5,
        p_pred_all_far_future=0.5,
        p_pred_keypoint=0.0,
        p_pred_individual=0.05,
    )
    action_token_mask_cfg : IndividualTokenMaskConfig = IndividualTokenMaskConfig(
        p_dropout_channel=0.0,
        p_dropout_all_past=0.1,
        p_dropout_current_time=0.0,
        p_dropout_all_future=0.1,
        p_dropout_all_far_future=0.5,
        p_pred_all_past=0.1,
        p_pred_all_future=0.7,
        p_pred_all_far_future=0.7,
    )

    # Config for context (observed) tokens
    depth_context_mask_cfg : IndividualContextMaskConfig = IndividualContextMaskConfig(
        p_dropout_channel=0.0,
    )
    extrinsics_context_mask_cfg : IndividualContextMaskConfig = IndividualContextMaskConfig(
        p_dropout_channel=0.0,
    )
    gripper_context_mask_cfg : IndividualContextMaskConfig = IndividualContextMaskConfig(
        p_dropout_channel=0.0,
    )

    # Config for instruction (part of context) tokens
    importance_language_instruction : float = 1.0
    importance_flow_spec : float = 4.0
    flow_spec_context_mask_cfg : IndividualContextMaskConfig = IndividualContextMaskConfig(
        p_dropout_channel=0.0,
        p_dropout_individual=0.05,
    )
    importance_empty_condition : float = 0.0

    def construct_instruction_valid_masks(
        self,
        language_valid_mask : torch.Tensor,
        flow_spec_valid_mask : torch.Tensor,
        rng : Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Choose exactly one instruction source per batch element, using importance-weighted
        sampling among the non-empty sources.

        This is intended to stochastically select which conditioning type is active:
        language, flow-spec, or an "empty" condition (neither language nor flow-spec).
        Inputs:
            language_valid_mask: (B, [L]) bool tensor
            flow_spec_valid_mask: (B, [T], [M]) bool tensor
        Outputs:
            out_language_valid_mask: (B, [L]) bool tensor
            out_flow_spec_valid_mask: (B, [T], [M]) bool tensor
        """
        language_valid_mask = language_valid_mask.bool()
        flow_spec_valid_mask = flow_spec_valid_mask.bool()

        if language_valid_mask.ndim > 1:
            language_out_shape = language_valid_mask.shape
            language_valid_mask = language_valid_mask.flatten(start_dim=1).any(dim=1)
        else:
            language_out_shape = None
        if flow_spec_valid_mask.ndim > 1:
            flow_spec_out_shape = flow_spec_valid_mask.shape
            flow_spec_valid_mask = flow_spec_valid_mask.flatten(start_dim=1).any(dim=1)
        else:
            flow_spec_out_shape = None
        
        language_importance = language_valid_mask.float() * self.importance_language_instruction
        flow_spec_importance = flow_spec_valid_mask.float() * self.importance_flow_spec
        empty_condition_importance = torch.ones_like(language_importance) * self.importance_empty_condition
        total_importance = torch.clamp(
            language_importance +
            flow_spec_importance +
            empty_condition_importance,
            min=1e-3
        )
        language_importance /= total_importance
        flow_spec_importance /= total_importance
        random_vals = torch.rand(total_importance.shape, generator=rng, device=total_importance.device)
        out_language_valid_mask = random_vals < language_importance
        out_flow_spec_valid_mask = (
            ~out_language_valid_mask &
            (random_vals < (language_importance + flow_spec_importance))
        )
        
        if language_out_shape is not None:
            out_language_valid_mask = out_language_valid_mask.reshape((language_out_shape[0], *[1] * (len(language_out_shape) -1)))
            out_language_valid_mask = out_language_valid_mask.expand(language_out_shape)
        if flow_spec_out_shape is not None:
            out_flow_spec_valid_mask = out_flow_spec_valid_mask.reshape((flow_spec_out_shape[0], *[1] * (len(flow_spec_out_shape) -1)))
            out_flow_spec_valid_mask = out_flow_spec_valid_mask.expand(flow_spec_out_shape)

        return out_language_valid_mask, out_flow_spec_valid_mask

    def replace(
        self,
        **changes
    ) -> "FlowDataAugmentationConfig":
        return dataclasses.replace(self, **changes)
