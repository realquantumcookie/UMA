import torch
import numpy as np
import transforms3d as tr3d
from typing import Optional, Dict

def bilinear_interpolate_2d(
    map : torch.Tensor,
    queries : torch.Tensor,
):
    """
    Query the map with bilinear interpolation.
    Args:
        map: [H, W, ...], float, map to query.
        queries: [N, 2], float, pixel coordinates in (x,y).
    Returns:
        interpolated: [N, ...], float, interpolated
    """
    H, W = map.shape[:2]
    
    # Clamp coordinates to valid range
    x = torch.clamp(queries[:, 0], 0, W - 1.00001)
    y = torch.clamp(queries[:, 1], 0, H - 1.00001)
    
    # Get the four surrounding pixel coordinates
    y0 = torch.floor(y).long() # (N, )
    y1 = y0 + 1 # (N, )
    y1 = torch.clamp(y1, 0, H - 1)
    
    x0 = torch.floor(x).long() # (N, )
    x1 = x0 + 1
    x1 = torch.clamp(x1, 0, W - 1) # (N, )
    
    # Calculate the interpolation weights
    wy1 = y - y0.float() # (N, )
    wy0 = 1 - wy1 # (N, )
    wx1 = x - x0.float() # (N, )
    wx0 = 1 - wx1 # (N, )
    
    # Gather the four surrounding pixel values
    top_left = map[y0, x0]
    w_top_left = wy0 * wx0
    top_right = map[y0, x1]
    w_top_right = wy0 * wx1
    bottom_left = map[y1, x0]
    w_bottom_left = wy1 * wx0
    bottom_right = map[y1, x1]
    w_bottom_right = wy1 * wx1

    # Logic for masking out invalid depth during interpolation
    w_top_left[top_left <= 0] = 0
    w_top_right[top_right <= 0] = 0
    w_bottom_left[bottom_left <= 0] = 0
    w_bottom_right[bottom_right <= 0] = 0

    ws = torch.stack([w_top_left, w_top_right, w_bottom_left, w_bottom_right], dim=-1) # (N, 4)
    ws_norm = torch.sum(ws, dim=-1, keepdim=True) # (N, 1)
    ws_norm[ws_norm < 1e-6] = 1
    ws /= ws_norm

    # Perform bilinear interpolation
    interpolated = (
        ws[..., 0] * top_left +
        ws[..., 1] * top_right +
        ws[..., 2] * bottom_left +
        ws[..., 3] * bottom_right
    )
    return interpolated

def pos2d_and_depth_to_world(
    pos_2d : torch.Tensor, # (..., N, 2) in (x, y)
    depth : torch.Tensor, # (..., N)
    intrinsic_matrix : torch.Tensor, # (..., 3, 3)
    extrinsic_matrix : torch.Tensor, # (..., 3, 4)
):
    N = pos_2d.shape[-2]
    depth_valid = torch.logical_and(
        depth > 0,
        torch.logical_not(torch.isnan(depth))
    ).unsqueeze(-1) # (..., N, 1)

    xs = pos_2d[..., 0] # (..., N)
    ys = pos_2d[..., 1] # (..., N)
    xs_norm = (xs - intrinsic_matrix[..., 0, 2].unsqueeze(-1)) / intrinsic_matrix[..., 0, 0].unsqueeze(-1)
    ys_norm = (ys - intrinsic_matrix[..., 1, 2].unsqueeze(-1)) / intrinsic_matrix[..., 1, 1].unsqueeze(-1)

    # Calculate camera coordinates
    camera_coords = torch.stack([
        xs_norm,
        ys_norm,
        torch.ones_like(depth)
    ], dim=-1) # (..., N, 3)
    camera_coords *= depth.unsqueeze(-1)

    # Calculate world coordinates
    R = extrinsic_matrix[..., :, :3] # (*aux_shape, 3, 3)
    t = extrinsic_matrix[..., :, 3] # (*aux_shape, 3)

    shifted_camera_coords = camera_coords - t.unsqueeze(-2) # (*aux_shape, N, 3)

    world_coords = torch.bmm(shifted_camera_coords.reshape(-1, N, 3), R.reshape(-1, 3, 3)) # (*aux_shape, N, 3)
    world_coords = world_coords.reshape(*pos_2d.shape[:-2], N, 3) # (..., N, 3)
    world_coords = torch.cat([world_coords, depth_valid], dim=-1) # (..., N, 4)

    return world_coords

def depth_to_world(depth_image : torch.Tensor, intrinsic_matrix : torch.Tensor, extrinsic_matrix : torch.Tensor):
    """Projects RGB and depth images into 3D space using PyTorch.

    Args:
        depth_image: Depth image with shape (..., H, W). Unit in meters.
        intrinsic_matrix: Intrinsic matrix with shape (..., 3, 3).
        extrinsic_matrix: Extrinsic matrix with shape (..., 3, 4).

    Returns:
        3D coordinates of the world with shape (..., H, W, 4).
        The last dimension is the homogeneous coordinate -> 0 means the depth is invalid, 1 means the depth is valid.
    """
    H, W = depth_image.shape[-2:]
    aux_shape = depth_image.shape[:-2]
    assert intrinsic_matrix.shape[:-2] == aux_shape and extrinsic_matrix.shape[:-2] == aux_shape

    # Create meshgrid for pixel coordinates
    # Here xs, ys both have shape (H, W)
    xs, ys = torch.meshgrid(
        torch.arange(W, device=depth_image.device), 
        torch.arange(H, device=depth_image.device),
        indexing="xy"
    )

    pixel_coords = torch.stack([xs, ys], dim=-1).reshape((*[1] * len(aux_shape), H * W, 2)).expand(*aux_shape, H * W, 2) # (..., H*W, 2)
    world_coords = pos2d_and_depth_to_world(
        pixel_coords,
        depth_image.reshape(*aux_shape, H * W), # (..., H*W)
        intrinsic_matrix,
        extrinsic_matrix
    )
    world_coords = world_coords.reshape(*aux_shape, H, W, 4) # (..., H, W, 4)
    return world_coords

def world_to_px_and_depth(
    point_3d : torch.Tensor, # (..., N, 4) or (..., N, 3)
    intrinsic_matrix : torch.Tensor, # (..., 3, 3)
    extrinsic_matrix : torch.Tensor, # (..., 3, 4)
):
    """
    Projects 3D points to 2D pixel coordinates using PyTorch.
    Args:
        point_3d: 3D points with shape (..., N, 3) or (..., N, 4).
        intrinsic_matrix: Intrinsic matrix with shape (..., 3, 3).
        extrinsic_matrix: Extrinsic matrix with shape (..., 3, 4).
    Returns:
        2D pixel coordinates with shape (..., N, 2), and depth with shape (..., N).
    """
    aux_shape = point_3d.shape[:-2]
    assert intrinsic_matrix.shape[:-2] == aux_shape and extrinsic_matrix.shape[:-2] == aux_shape

    if point_3d.shape[-1] == 3:
        point_3d_homogeneous = torch.nn.functional.pad(point_3d, (0, 1), value=1) # (..., N, 4)
    else:
        point_3d_homogeneous = point_3d
    
    point_valids = point_3d_homogeneous[..., -1] != 0 # (..., N)

    camera_coords = extrinsic_matrix @ point_3d_homogeneous.swapaxes(-1, -2) # (..., 3, N)
    camera_coords = camera_coords.swapaxes(-1, -2) # (..., N, 3)
    
    depth = camera_coords[..., 2] # (..., N)
    depth[torch.logical_not(point_valids)] = 0

    point_px_homogeneous = intrinsic_matrix @ camera_coords.swapaxes(-1, -2) # (..., 3, N)
    point_px_homogeneous = point_px_homogeneous.swapaxes(-1, -2) # (..., N, 3)
    point_px = point_px_homogeneous[..., :2] / point_px_homogeneous[..., 2:3] # (..., N, 2)

    return point_px, depth

def world_to_px(
    point_3d : torch.Tensor, # (..., N, 3)
    intrinsic_matrix : torch.Tensor, # (..., 3, 3)
    extrinsic_matrix : torch.Tensor, # (..., 3, 4)
):
    """
    Projects 3D points to 2D pixel coordinates using PyTorch.
    Args:
        point_3d: 3D points with shape (..., N, 3).
        intrinsic_matrix: Intrinsic matrix with shape (..., 3, 3).
        extrinsic_matrix: Extrinsic matrix with shape (..., 3, 4).
    Returns:
        2D pixel coordinates with shape (..., N, 2).
    """
    point_px, _ = world_to_px_and_depth(
        point_3d,
        intrinsic_matrix,
        extrinsic_matrix
    ) # (..., N, 2)
    return point_px

def world_transform(
    pose : np.ndarray
) -> np.ndarray:
    pos = pose[:3]
    euler = pose[3:]
    rotation_matrix = tr3d.euler.euler2mat(*euler)
    affine_matrix = tr3d.affines.compose(pos, rotation_matrix, np.ones(3))
    affine_matrix = np.linalg.inv(affine_matrix)
    return affine_matrix[:3]

def clip_pointclouds(
    pointcloud : torch.Tensor, # (B, ..., 4)
    workspace_low : torch.Tensor, # (B, 3)
    workspace_high : torch.Tensor, # (B, 3)
    copy : bool = True
):  
    new_valid = torch.logical_and(
        torch.logical_and(
            torch.logical_not(pointcloud.isnan().any(dim=-1)),
            pointcloud[..., -1] != 0,
        ),
        torch.logical_and(
            torch.all(pointcloud[..., :3] >= workspace_low, dim=-1),
            torch.all(pointcloud[..., :3] <= workspace_high, dim=-1)
        )
    )
    if not copy:
        pointcloud[torch.logical_not(new_valid)] = 0
    else:
        pointcloud = torch.concat([
            pointcloud[..., :-1],
            new_valid.unsqueeze(-1).float(),
        ], dim=-1)
    return pointcloud

POINTCLOUD_STD = 0.005
DROPOUT_PROB = 0.01
def randomize_pointcloud(
    pointclouds : torch.Tensor, # (..., 4)
    rng : torch.Generator,
) -> torch.Tensor:
    target_shape = tuple(list(pointclouds.shape[:-1]) + [3])
    # Add gaussian noise
    noise = torch.normal(0, POINTCLOUD_STD, target_shape, device=pointclouds.device, generator=rng)
    pointclouds[..., :3] += noise
    dropout_mask = torch.rand(pointclouds.shape[:-1], device=pointclouds.device, generator=rng) >= DROPOUT_PROB
    pointclouds[..., -1] = torch.logical_and(pointclouds[..., -1], dropout_mask)
    return pointclouds

def pick_pointcloud_index(
    pointclouds : torch.Tensor, # (n_pointclouds, 4)
    target_pointcloud_size : int,
    rng : torch.Generator,
) -> torch.Tensor:
    mask_valid = pointclouds[..., -1] != 0 # (n_pointclouds, )
    assert mask_valid.shape[0] >= target_pointcloud_size, f"Number of pointclouds is less than target size. Got: {mask_valid.shape[0]}, Expected: {target_pointcloud_size}"

    idx_valid = torch.nonzero(mask_valid, as_tuple=False).flatten()
    invalid_idx = torch.nonzero(torch.logical_not(mask_valid), as_tuple=False).flatten()

    n_take_valid = min(target_pointcloud_size, idx_valid.shape[0])
    n_take_invalid = target_pointcloud_size - n_take_valid
    
    if n_take_invalid > 0:
        return torch.cat([
            idx_valid[torch.randperm(idx_valid.shape[0], device=pointclouds.device, generator=rng)[:n_take_valid]],
            invalid_idx[torch.randperm(invalid_idx.shape[0], device=pointclouds.device, generator=rng)[:n_take_invalid]]
        ])
    else:
        return idx_valid[
            torch.randperm(idx_valid.shape[0], device=pointclouds.device, generator=rng)[:target_pointcloud_size]
        ]

def pointcloud_frame_transform(
    pointcloud : torch.Tensor, # (B, ..., 4)
    new_frame_transform : torch.Tensor, # (B, 4, 4)
) -> torch.Tensor:
    if pointcloud.shape[-1] > 4:
        to_transform = torch.concat([
            pointcloud[..., :3],
            pointcloud[..., -1:],
        ], dim=-1) # (B, ..., 4)
        transformed = pointcloud_frame_transform(to_transform, new_frame_transform)
        return torch.concat([
            transformed[..., :3],
            pointcloud[..., 3:-1],
            transformed[..., -1:],
        ], dim=-1)

    assert pointcloud.shape[-1] == 4
    assert new_frame_transform.shape[-2:] == (4, 4)
    assert new_frame_transform.ndim == 3
    assert pointcloud.shape[0] == new_frame_transform.shape[0]

    aux_shape = pointcloud.shape[1:-1]
    B, N = pointcloud.shape[0], np.prod(aux_shape)
    expanded_frame_transform = new_frame_transform.reshape((B, 1, 4, 4)).expand(B, N, 4, 4).reshape(B*N, 4, 4)
    flat_pointcloud = pointcloud.reshape(B*N, 4, 1)
    transformed_pointcloud = torch.bmm(expanded_frame_transform, flat_pointcloud).squeeze(-1) # (B*N, 4)
    return transformed_pointcloud.reshape(B, *aux_shape, 4)

def check_pointcloud_occlusion(
    pointcloud : torch.Tensor, # (N, 4) or (N, 3)
    camera_extrinsics : Dict[str, torch.Tensor], # (3, 4)
    camera_intrinsics : Dict[str, torch.Tensor], # (3, 3)
    camera_depth : Dict[str, torch.Tensor], # (H, W)
    threshold : float = 0.015,
) -> torch.Tensor:
    """
    Check if the pointcloud is occluded by the camera depth.
    Args:
        pointcloud: Pointcloud with shape (N, 4) or (N, 3).
        camera_extrinsics: A dict containing mapping from a camera name to camera extrinsics with shape (3, 4).
        camera_intrinsics: A dict containing mapping from a camera name to camera intrinsics with shape (3, 3).
        camera_depth: A dict containing mapping from a camera name to camera depth with shape (H, W).
        threshold: Threshold for occlusion check.
    Returns:
        valids: Boolean mask with shape (N,) indicating if the point is occluded (False means occluded).
    """
    valids = None
    for key in camera_extrinsics.keys():
        point_px, point_depth = world_to_px_and_depth(
            pointcloud,
            camera_intrinsics[key],
            camera_extrinsics[key]
        ) # (N, 2), (N,)
        point_px = point_px.nan_to_num(-1, -1, -1)

        est_depths = bilinear_interpolate_2d(
            camera_depth[key],
            point_px
        ) # (N,)

        H, W = camera_depth[key].shape[-2:]

        current_pixel_valid = torch.logical_and(
            torch.logical_and(
                point_px[..., 0] >= 0,
                point_px[..., 0] <= W,
            ),
            torch.logical_and(
                point_px[..., 1] >= 0,
                point_px[..., 1] <= H
            ),
        ) # (N,)
        current_depth_close = torch.logical_and(
            est_depths > 0,
            torch.abs(point_depth - est_depths) < threshold # (N,)
        )
        current_valids = torch.logical_and(
            current_pixel_valid, 
            current_depth_close
        ) # (N,)
        if valids is None:
            valids = current_valids
        else:
            valids = torch.logical_or(valids, current_valids)
    
    if pointcloud.shape[-1] == 4:
        valids = torch.logical_and(valids, pointcloud[..., -1] != 0)
    return valids

def compute_occluded_pointcloud(
    pointcloud : torch.Tensor, # (N, 4) or (N, 3)
    camera_extrinsics : Dict[str, torch.Tensor], # (3, 4)
    camera_intrinsics : Dict[str, torch.Tensor], # (3, 3)
    camera_depth : Dict[str, torch.Tensor], # (H, W)
    threshold : float = 0.015,
) -> torch.Tensor:
    """
    Compute the occluded pointcloud using the camera depth.
    Args:
        pointcloud: Pointcloud with shape (N, 4) or (N, 3).
        camera_extrinsics: A dict containing mapping from a camera name to camera extrinsics with shape (3, 4).
        camera_intrinsics: A dict containing mapping from a camera name to camera intrinsics with shape (3, 3).
        camera_depth: A dict containing mapping from a camera name to camera depth with shape (H, W).
        threshold: Threshold for occlusion check.
    Returns:
        occluded_pointcloud: Pointcloud shaped (N,5) with occluded points set to the nearest projection
    """
    valid_mask = None if pointcloud.shape[-1] == 3 else pointcloud[..., -1] != 0
    
    new_pcd = torch.zeros((*pointcloud.shape[:-1], 4), device=pointcloud.device, dtype=pointcloud.dtype)
    new_pcd_depth_diff = torch.ones(pointcloud.shape[:-1], device=pointcloud.device, dtype=pointcloud.dtype) * 1e10

    for key in camera_extrinsics.keys():
        point_px, point_depth = world_to_px_and_depth(
            pointcloud,
            camera_intrinsics[key],
            camera_extrinsics[key]
        ) # (N, 2), (N,)
        point_px = point_px.nan_to_num(-1, -1, -1)

        est_depths = bilinear_interpolate_2d(
            camera_depth[key],
            point_px
        ) # (N,)
        current_depth_diff = torch.abs(point_depth - est_depths) # (N,)
        
        H, W = camera_depth[key].shape[-2:]
        current_pixel_valid = torch.logical_and(
            torch.logical_and(
                point_px[..., 0] >= 0,
                point_px[..., 0] <= W - 1,
            ),
            torch.logical_and(
                point_px[..., 1] >= 0,
                point_px[..., 1] <= H - 1,
            )
        )

        current_need_compute_reprojection = torch.logical_and(
            torch.logical_and(
                new_pcd_depth_diff > current_depth_diff, # (N,)
                est_depths > 0,
            ),
            current_pixel_valid,
        )
        if valid_mask is not None:
            current_need_compute_reprojection = torch.logical_and(
                current_need_compute_reprojection, valid_mask
            )
        
        if current_need_compute_reprojection.sum() > 0:
            computed_reprojection = pos2d_and_depth_to_world(
                point_px[current_need_compute_reprojection],
                est_depths[current_need_compute_reprojection],
                camera_intrinsics[key],
                camera_extrinsics[key]
            ) # (N_reprojection, 4)
            new_pcd[current_need_compute_reprojection] = computed_reprojection
            new_pcd_depth_diff[current_need_compute_reprojection] = current_depth_diff[current_need_compute_reprojection]
    
    new_pcd_occlusion = new_pcd_depth_diff < threshold # (N,)
    return torch.concat([
        new_pcd[..., :3],
        new_pcd_occlusion.unsqueeze(-1).to(pointcloud.device, dtype=pointcloud.dtype),
        new_pcd[..., 3:]
    ], dim=-1) # (N, 5)