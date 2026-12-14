from typing import Optional, Tuple, Dict, Any, Union, Iterable
import torch
import numpy as np
import dataclasses

@dataclasses.dataclass
class FlowRandomizationConfig:
    # Config for selecting M
    min_flow_points : int = 1
    max_flow_points : int = 16

    # Config for selecting T
    min_flow_timesteps : int = 2
    max_flow_timesteps : int = 16

    # Config for selecting T
    p_truncate_flow : float = 0.2

    # Config for randomizing individual flows
    individual_flow_randomization_p : float = 0.3
    individual_flow_dropout_p : float = 0.2
    individual_flow_perturb_std : float = 0.02

    # Config for adding constraint in the flow
    p_flow_constraint : float = 0.0

    # Config for perturbing tracked flows
    p_perturb_individual_tracked_flow : float = 0.4
    perturb_tracked_flows_std : float = 0.03
    perturb_tracked_flows_occluded_std : float = 0.2
    p_tracked_flow_at_start : float = 0.05

def unpad_flow(
    flow : torch.Tensor, # (T, M, 4)
):
    assert flow.ndim == 3
    flow_valids = flow[..., -1] != 0
    flow_valids_T = torch.any(flow_valids, dim=1) # (T)
    flow_valids_M = torch.any(flow_valids, dim=0) # (M)
    
    next_M_index = flow_valids_M.shape[0]
    while(next_M_index > 0 and not flow_valids_M[next_M_index - 1]):
        next_M_index -= 1
    
    next_T_index = flow_valids_T.shape[0]
    while(next_T_index > 0 and not flow_valids_T[next_T_index - 1]):
        next_T_index -= 1

    return flow[:next_T_index, :next_M_index]

def pick_flow_M_index(
    flow: torch.Tensor, # (T, M, 4)
    target_num_flows : int,
    target_num_moving_flows : int,
    np_rng : np.random.Generator,
    rng : torch.Generator,
    is_moving_mask : Optional[torch.Tensor] = None, # (M, )
):
    m_pixels = flow.shape[1]
    if m_pixels <= target_num_flows:
        return torch.arange(m_pixels, device=flow.device)

    flow_valids = flow[..., -1] != 0 # (T, M)
    flow_valids_M = torch.any(flow_valids, dim=0) # (M)

    if is_moving_mask is not None:
        flow_valids_and_moving = torch.logical_and(flow_valids_M, is_moving_mask) # (M, )
        flow_valids_and_nonmoving = torch.logical_and(flow_valids_M, torch.logical_not(is_moving_mask)) # (M, )
    else:
        flow_valids_and_moving = torch.any(
            torch.logical_and(
                torch.linalg.norm(flow[1:, :, :3] - flow[0:1, :, :3], dim=-1) > 2e-3, 
                flow_valids[1:]
            ),
            dim=0
        ) # (M, )
        flow_valids_and_nonmoving = torch.logical_and(
            flow_valids_M,
            torch.logical_not(flow_valids_and_moving)
        )
 
    indexes_valids_and_moving = torch.nonzero(flow_valids_and_moving, as_tuple=False).squeeze(-1) # (m_pixels_valid, )
    indexes_valids_and_nonmoving = torch.nonzero(flow_valids_and_nonmoving, as_tuple=False).squeeze(-1) # (m_pixels_valid, )

    flow_moving_M = indexes_valids_and_moving.shape[0]
    flow_nonmoving_M = indexes_valids_and_nonmoving.shape[0]

    if (flow_moving_M >= target_num_moving_flows and flow_nonmoving_M >= target_num_flows - target_num_moving_flows) or (flow_moving_M < target_num_moving_flows):
        selected_indexes_moving = indexes_valids_and_moving[torch.randperm(indexes_valids_and_moving.shape[0], device=flow.device, generator=rng)[:target_num_moving_flows]]
        selected_indexes_nonmoving = indexes_valids_and_nonmoving[torch.randperm(indexes_valids_and_nonmoving.shape[0], device=flow.device, generator=rng)[:target_num_flows - selected_indexes_moving.shape[0]]]
    else: # flow_nonmoving_M < target_num_flows - target_num_moving_flows
        selected_indexes_nonmoving = indexes_valids_and_nonmoving[torch.randperm(indexes_valids_and_nonmoving.shape[0], device=flow.device, generator=rng)]
        selected_indexes_moving = indexes_valids_and_moving[torch.randperm(indexes_valids_and_moving.shape[0], device=flow.device, generator=rng)[:target_num_flows - selected_indexes_nonmoving.shape[0]]]
    selected_indexes = torch.concat([selected_indexes_moving, selected_indexes_nonmoving], dim=0)
    return selected_indexes

def pick_flow_T_index(
    flow : torch.Tensor, # (T, M, 4)
    target_flow_timesteps : int,
    p_truncate_flow : float,
    np_rng : np.random.Generator,
    rng : torch.Generator,
    current_t : Optional[int] = None,
):
    length = flow.shape[0]

    assert length >= target_flow_timesteps, f"Flow length {length} is less than target flow timesteps {target_flow_timesteps}"
    assert target_flow_timesteps >= 2, f"Target flow timesteps {target_flow_timesteps} should be at least 2"

    if p_truncate_flow > 0 and current_t is not None and np_rng.random() < p_truncate_flow:
        start_idx = np_rng.integers(0, current_t + 1)
        end_idx = np_rng.integers(max(current_t, start_idx + 1), length + 1)
    else:
        start_idx = 0
        end_idx = length
    
    truncated_length = end_idx - start_idx

    if truncated_length <= 2:
        return torch.arange(start_idx, end_idx, device=flow.device)

    target_intermediate_T = target_flow_timesteps - 2

    if target_intermediate_T <= 0:
        return torch.tensor([start_idx, end_idx - 1], device=flow.device)
    
    if target_intermediate_T >= truncated_length - 2:
        return torch.arange(start_idx, end_idx, device=flow.device)
    
    T_ids_intermediate = torch.randperm(truncated_length - 2, device=flow.device, generator=rng)[:target_intermediate_T] # Exclude start and end
    T_ids_intermediate = T_ids_intermediate.sort().values
    T_ids = torch.concat([
        torch.tensor([start_idx], dtype=T_ids_intermediate.dtype, device=flow.device), # Start
        T_ids_intermediate + start_idx + 1, # Map [0, truncated_length-2] to [start_idx+1, end_idx-2]
        torch.tensor([end_idx - 1], dtype=T_ids_intermediate.dtype, device=flow.device) # End
    ])
    return T_ids

def pick_flow_progress_index(
    flow : torch.Tensor, # (T, M, 4)
    target_flow_timesteps : int,
    rng : torch.Generator,
):
    length = flow.shape[0]

    assert length >= target_flow_timesteps, f"Flow length {length} is less than target flow timesteps {target_flow_timesteps}"
    assert target_flow_timesteps >= 2, f"Target flow timesteps {target_flow_timesteps} should be at least 2"

    # Compute "progress" index:
    positions = flow[..., :3] # xyz positions of the flows (T, M, 3)
    deltas = positions[1:, :, :] - positions[:-1, :, :]  # (T-1, M, 3)
    step_distances = torch.norm(deltas, dim=-1)  # (T-1, M)
    average_M_dist = torch.mean(step_distances, dim=1)  # (T-1,)
    cumulative_dist = torch.cumsum(average_M_dist, dim=0)  # (T-1,). Compute the cumulative distance along the flow specification from start -> index i.
    progress_score = cumulative_dist / cumulative_dist[-1]  # Normalize to [0, 1] (T-1,)

    start_idx = 0
    end_idx = length

    target_intermediate_T = target_flow_timesteps - 2

    if target_intermediate_T <= 0:
        return torch.tensor([start_idx, end_idx - 1], device=flow.device)
    
    # Step 2: Sample progress floats in (0, 1)
    sampled_progress = torch.rand(target_intermediate_T, device=flow.device, generator=rng)

    # Step 3: Match sampled progress to closest indices
    diffs = torch.abs(progress_score[None, :] - sampled_progress[:, None])  # (target_intermediate_T, T-1)
    closest = torch.argmin(diffs, dim=1) + 1  # +1 to map from progress (T-1) to timestep (T)

    intermediate_timesteps = closest.sort().values
    T_ids = torch.cat([
        torch.tensor([0], device=flow.device),
        intermediate_timesteps,
        torch.tensor([length - 1], device=flow.device),
    ])
    return T_ids

def augment_flow_with_recovery(
    flow : torch.Tensor, # (T, M, 4)
    recovery_p : float,
    recovery_std : float,
    recovery_steps : int,
    np_rng : np.random.Generator,
    rng : torch.Generator,
    current_gripper_pos : torch.Tensor, # (H, )
    current_t : int, 
) -> torch.Tensor:
    # We don't perform augmentation if the probability is 0, or gripper is not closed
    if recovery_p <= 0 or recovery_std <= 0 or np_rng.random() > recovery_p or torch.any(current_gripper_pos[-recovery_steps:] < -0.8):
        return flow

    T = flow.shape[0]

    # Calculate if the flow is moving at this timestep (and `recovery_steps` before the current timestep). If it is not moving, we don't augment it.
    if current_t == T - 1 or current_t == 0:
        return flow
    else:
        flow_valid_t = torch.any(flow[current_t - recovery_steps:current_t + 1, :, -1] != 0, dim=0) # (M)
        if not torch.any(flow_valid_t):
            # None of the flows are valid at this timestep, so we don't augment it
            return flow
        flow_movement_t = (flow[current_t:current_t+1, flow_valid_t, :3] - flow[current_t - recovery_steps:current_t + recovery_steps + 1, flow_valid_t, :3]) # (recovery_steps, M, 3)
        flow_movement_t = torch.linalg.norm(flow_movement_t, dim=-1) # (recovery_steps * 2, M)
        has_movement_t = torch.any(flow_movement_t > 1e-3, dim=-1) # (recovery_steps * 2)
        if torch.sum(has_movement_t) < recovery_steps * 2 * 0.8:
            # At least 20% of the augmented steps don't have movement, so we don't augment it
            return flow

    flow = flow.clone()
    noise = torch.normal(0, 1, (3, ), device=flow.device, generator=rng) * recovery_std
    
    start_idx = current_t - recovery_steps
    end_idx = current_t + recovery_steps + 2 # non-inclusive
    start_idx_n = max(start_idx, 1)
    end_idx_n = min(end_idx, T) # non-inclusive

    noise_scales = []
    if start_idx_n < current_t:
        noise_scales.append(
            torch.linspace(0.0, 1.0, current_t - start_idx_n, device=flow.device)
        )
    if end_idx_n > current_t:
        noise_scales.append(
            torch.linspace(1.0, 0.0, end_idx_n - current_t, device=flow.device)
        )
    
    noise_scale = torch.cat(noise_scales, dim=0) # (real_recovery_steps, )
    noise_scaled = noise.unsqueeze(0) * noise_scale.unsqueeze(-1) # (real_recovery_steps, 3)

    flow[start_idx_n:end_idx_n, :, :3] += noise_scaled[:, None]
    return flow

def randomize_task_flow(
    flows : torch.Tensor, # (B, T, n_flows, 4) or (T, n_flows, 4)
    individual_flow_dropout_p : float,
    perturb_std : float,
    np_rng : np.random.Generator,
    rng : torch.Generator,
    workspace_low : Optional[torch.Tensor] = None, # (3, )
    workspace_high : Optional[torch.Tensor] = None, # (3, )
    is_training : bool = True,
) -> torch.Tensor:
    T, M, _ = flows.shape[-3:]
    if flows.ndim == 4:
        B = flows.shape[0]
        batch_indexer = torch.arange(B, device=flows.device)
    else:
        B = None
        batch_indexer = None
    
    flows_valid = flows[..., -1] != 0 # (B, T, M) or (T, M)
    lengths = torch.sum(torch.any(
            flows_valid, dim = -1
        ), # (B, T) or (T, )
        dim = -1
    ) # (B, ) or ()
    
    if individual_flow_dropout_p > 0:
        # Randomly drop individual flows
        valid_after_dropout = torch.rand(flows.shape[:-1], device=flows.device, generator=rng) > individual_flow_dropout_p
        valid_after_dropout[..., 0, :] = True
        if batch_indexer is not None:
            valid_after_dropout[batch_indexer, lengths - 1] = True
        else:
            valid_after_dropout[lengths - 1] = True
        flows[..., :, :, -1] = torch.logical_and(flows[..., :, :, -1], valid_after_dropout)

    # Add gaussian noise
    if is_training and perturb_std > 0:
        noise = torch.normal(0, perturb_std, (*flows.shape[:-1], 3), device=flows.device, generator=rng)
        noise[..., 0, :, :] = 0
        if batch_indexer is not None:
            noise[batch_indexer, lengths - 1] = 0
        else:
            noise[lengths - 1] = 0
        
        flows[..., :3] += noise
        if workspace_low is not None or workspace_high is not None:
            flows[..., :3] = torch.clip(flows[..., :3], workspace_low, workspace_high)

    return flows

def randomize_tracked_flow_with_task_flow(
    task_flow : torch.Tensor, # (..., T, M, 4)
    tracked_flow : torch.Tensor, # (..., H, M, 4) or (..., H, M, 5)
    p_individual_flow_at_start : float,
    rng : torch.Generator,
) -> torch.Tensor:
    start_task_flow = task_flow[..., 0:1, :, :] # (..., 1, M, 4)
    rand_at_start = torch.rand(tracked_flow.shape[:-1], device=tracked_flow.device, generator=rng) < p_individual_flow_at_start
    tracked_flow = torch.concat([
        torch.where(
            torch.logical_and(rand_at_start, start_task_flow[..., -1] != 0).unsqueeze(-1),
            start_task_flow[..., :3],
            tracked_flow[..., :3]
        ),
        tracked_flow[..., 3:]
    ], dim=-1)
    return tracked_flow

def randomize_tracked_flow(
    tracked_flow : torch.Tensor, 
    p_perturb_individual_tracked_flow : float,
    perturb_tracked_flows_std : float,
    perturb_tracked_flows_occluded_std : float,
    rng : Optional[torch.Generator] = None,
    copy : bool = True,
) -> torch.Tensor:
    """
    Perturbs the positions and visibility bits of tracked flow points.

    ``tracked_flow`` is ``(..., 5)``: ``(x, y, z, visible, valid)``; flows with
    4 channels (no visibility) are returned unchanged.
    """
    if ((p_perturb_individual_tracked_flow <= 0 or perturb_tracked_flows_occluded_std <= 0) and perturb_tracked_flows_std <= 0) or tracked_flow.shape[-1] <= 4:
        return tracked_flow

    if copy:
        tracked_flow = tracked_flow.clone()
    occlusion_mask = tracked_flow[..., -2] != 0
    valid_mask = tracked_flow[..., -1] != 0
    valid_and_not_occluded = torch.logical_and(valid_mask, occlusion_mask)

    # With probability p, a visible point becomes "simulated occluded": its
    # visibility bit is cleared and its position drifts with the large occluded
    # std, mimicking tracker drift under occlusion. All other points only get
    # the small jitter, and points the tracker already marked occluded keep
    # their original visibility bit.
    simulated_occluded = torch.logical_and(
        torch.rand(occlusion_mask.shape, device=tracked_flow.device, generator=rng) < p_perturb_individual_tracked_flow,
        valid_and_not_occluded
    )
    gaussian_noise = torch.normal(0, 1, (*tracked_flow.shape[:-1], 3), device=tracked_flow.device, generator=rng)
    tracked_flow[..., -2] = torch.logical_and(
        occlusion_mask, torch.logical_not(simulated_occluded)
    ).to(tracked_flow.dtype)
    tracked_flow[..., :3] += torch.where(
        simulated_occluded.unsqueeze(-1),
        gaussian_noise * perturb_tracked_flows_occluded_std,
        gaussian_noise * perturb_tracked_flows_std
    )
    return tracked_flow

def pad_dim(
    data : torch.Tensor, # (..., T, ...)
    dim : int,
    target_size : int,
    value : Union[float, int] = 0,
) -> torch.Tensor:
    n_pad = target_size - data.shape[dim]
    if n_pad != 0:
        assert n_pad > 0
        return torch.cat([
            data,
            torch.full(data.shape[:dim] + (n_pad,) + data.shape[dim+1:], value, device=data.device, dtype=data.dtype)
        ], dim=dim)
    return data

def pad_flow(
    flow : torch.Tensor, # (T, n_flow, 4)
    target_T : int,
    target_flow_size : int,
):
    assert flow.ndim >= 3
    flow = pad_dim(flow, -3, target_T)
    flow = pad_dim(flow, -2, target_flow_size)
    return flow

def pad_remaining_flows(remaining_flows : torch.Tensor, alignment_timesteps : Optional[int] = None) -> torch.Tensor:
        """
        Transform the remaining flows to make sure that they are at least alignment_timesteps long
        Input:
            remaining_flows: (B, T_MAX, M_MAX, 4)
            alignment_timesteps: int, the number of timesteps to align to
        """
        B, T_MAX, M_MAX, _ = remaining_flows.shape
        remaining_flows_valids = remaining_flows[:, :, :, -1] != 0 # (B, T_MAX, M_MAX)
        remaining_flows_valids_t = torch.any(remaining_flows_valids, dim=-1) # (B, T_MAX)
        # determine the last timestep where there is a valid flow
        last_valid_t = T_MAX - 1 - remaining_flows_valids_t.flip(-1).float().argmax(dim=-1) # (B,)
        
        if not torch.all(last_valid_t == T_MAX - 1):
            last_valid_flows = remaining_flows[torch.arange(B, device=remaining_flows.device), last_valid_t] # (B, M_MAX, 4)
            for b in range(B):
                if last_valid_t[b] < T_MAX - 1:
                    # fill the remaining timesteps with the last valid flow
                    remaining_flows[b, last_valid_t[b] + 1:] = last_valid_flows[b].unsqueeze(0)
        else:
            last_valid_flows = remaining_flows[:, -1] # (B, M_MAX, 4)
        
        if alignment_timesteps is not None and T_MAX < alignment_timesteps:
            remaining_flows = torch.cat([
                remaining_flows,
                last_valid_flows.unsqueeze(1).expand(-1, alignment_timesteps - T_MAX, -1, -1)
            ], dim=1)
        
        return remaining_flows

def compute_closest_point_and_distance_in_segment(
    query_point : torch.Tensor, # (..., 3)
    segment_points : torch.Tensor, # (..., n_segments + 1, 3)
    segment_points_valid : Optional[torch.Tensor] = None, # (..., n_segments + 1)
):
    N_segment_points = segment_points.shape[-2]
    N_segments = N_segment_points - 1

    segment_starts = segment_points[..., :-1, :] # (..., n_segments, 3)
    segment_ends = segment_points[..., 1:, :] # (..., n_segments, 3)
    segment_valids = torch.logical_and(
        segment_points_valid[..., :-1],
        segment_points_valid[..., 1:]
    ) if segment_points_valid is not None else None # (..., n_segments)
    segment_directions = segment_ends - segment_starts # (..., n_segments, 3)
    segment_lengths = torch.linalg.norm(segment_directions, dim=-1) # (..., n_segments)
    segment_directions /= segment_lengths.unsqueeze(-1) # (..., n_segments, 3)
    segment_directions = torch.nan_to_num(segment_directions, nan=0.0, posinf=0.0, neginf=0.0)
    projections_onto_segments = torch.sum(
        (query_point.unsqueeze(-2) - segment_starts) * segment_directions, # (..., n_segments, 3)
        dim=-1
    ) # (..., n_segments)
    projections_onto_segments = torch.clamp(
        projections_onto_segments,
        min=torch.zeros_like(segment_lengths),
        max=segment_lengths
    ) # (..., n_segments)
    projected_points_segments = segment_starts + projections_onto_segments.unsqueeze(-1) * segment_directions # (..., n_segments, 3)
    distances = torch.linalg.norm(
        (query_point.unsqueeze(-2) - projected_points_segments), # (..., n_segments, 3)
        dim=-1
    ) # (..., n_segments)
    if segment_valids is not None:
        distances = torch.where(
            segment_valids,
            distances,
            torch.inf,
        )
    closest_distances, closest_segment_indices = torch.min(distances, dim=-1) # (..., )
    closest_segment_indices = closest_segment_indices.long()
    closest_segment_points = torch.gather(
        projected_points_segments,
        -2,
        closest_segment_indices.unsqueeze(-1).unsqueeze(-1).expand(*closest_segment_indices.shape, 1, 3),
    )
    closest_segment_points = closest_segment_points.squeeze(-2) # (..., 3)
    return closest_segment_points, closest_distances, closest_segment_indices

def compute_flow_accuracy(
    target_flow : torch.Tensor, # (T, M, 4)
    achieved_flow : torch.Tensor, # (T, M, 4)
):
    achieved_flow_diff_task_flow_dist : torch.Tensor = torch.linalg.norm(
        achieved_flow[..., :3].unsqueeze(1) - target_flow[1:-1, ..., :3].unsqueeze(0),
        dim=-1
    ) # (T_achieved - 2, T_task, M)
    achieved_flow_and_task_flow_valid = torch.logical_and(
        (achieved_flow[..., -1] != 0).unsqueeze(1),
        (target_flow[1:-1, ..., -1] != 0).unsqueeze(0)
    ) # (T_achieved, T_task - 2, M)
    achieved_flow_diff_task_flow_dist = achieved_flow_diff_task_flow_dist.masked_fill_(
        ~achieved_flow_and_task_flow_valid,
        0
    )
    achieved_flow_diff_task_flow_mean_dist = torch.sum(
        achieved_flow_diff_task_flow_dist,
        dim=-1
    ) / torch.clamp(torch.sum(achieved_flow_and_task_flow_valid, dim=-1), min=1) # (T_achieved, T_task)
    dist_intermediate = torch.min(achieved_flow_diff_task_flow_mean_dist, dim=0).values # (T_task, )
    avg_dist_intermediate = torch.mean(dist_intermediate)

    keypoints_dist_end : torch.Tensor = torch.linalg.norm(
        target_flow[-1, :, :3] - achieved_flow[-1, :, :3],
        dim=-1
    ) # (M, )
    keypoints_valid_end = torch.logical_and(
        target_flow[-1, :, -1] != 0,
        achieved_flow[-1, :, -1] != 0
    )
    keypoints_dist_end = keypoints_dist_end.masked_fill(
        ~keypoints_valid_end,
        0
    )
    avg_dist_flow_end = torch.sum(keypoints_dist_end) / torch.clamp(torch.sum(keypoints_valid_end), min=1)

    return {
        "avg_dist_flow_end": avg_dist_flow_end.item(),
        "avg_dist_intermediate": avg_dist_intermediate.item(),
        'end_success': (avg_dist_flow_end < 0.05).float().item(),
        'follow_success': (avg_dist_intermediate < 0.05).float().mean().item(),
    }