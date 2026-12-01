"""Camera pose to ray-encoding utilities for pose-conditioned world models."""

from __future__ import annotations

import math
from typing import List, Tuple

import torch
from einops import einsum, rearrange, repeat


def _split_pose16(raw_poses: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(B, T, 16)`` -> ``R (B, T, 3, 3)``, ``T (B, T, 3)``, ``K (B, T, 4)``."""
    assert raw_poses.shape[-1] == 16, f"expected 16-dim pose, got {raw_poses.shape[-1]}"
    K, RT = raw_poses.split([4, 12], dim=-1)
    RT = rearrange(RT, "b t (i j) -> b t i j", i=3, j=4)
    R = RT[..., :3, :3]
    T = RT[..., :3, 3]
    return R, T, K


def _normalize_by_first(R: torch.Tensor, T: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Re-express all poses so the first frame is the world origin."""
    R_ref = R[:, 0]
    T_ref = T[:, 0]
    R_inv = rearrange(R_ref, "b i j -> b j i")
    R_new = einsum(R, R_inv, "b t i j1, b j1 j2 -> b t i j2")
    T_new = T - einsum(R_new, T_ref, "b t i j, b j -> b t i")
    return R_new, T_new


def _compute_rays(
    R: torch.Tensor,
    T: torch.Tensor,
    K: torch.Tensor,
    h_res: int,
    w_res: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-pixel ray origin and direction in world coordinates."""
    device, dtype = K.device, K.dtype

    coord_w, coord_h = torch.meshgrid(
        torch.linspace(0, w_res - 1, w_res, device=device, dtype=dtype),
        torch.linspace(0, h_res - 1, h_res, device=device, dtype=dtype),
        indexing="xy",
    )
    coord_w = rearrange(coord_w, "h w -> 1 1 h w") + 0.5
    coord_h = rearrange(coord_h, "h w -> 1 1 h w") + 0.5

    fx = (K[..., 0] * w_res).view(*K.shape[:-1], 1, 1)
    fy = (K[..., 1] * h_res).view(*K.shape[:-1], 1, 1)
    px = (K[..., 2] * w_res).view(*K.shape[:-1], 1, 1)
    py = (K[..., 3] * h_res).view(*K.shape[:-1], 1, 1)

    x = (coord_w - px) / fx
    y = (coord_h - py) / fy
    z = torch.ones_like(x)
    direction = torch.stack([x, y, z], dim=-1)

    R_inv = rearrange(R, "b t i j -> b t j i")
    direction = einsum(R_inv, direction, "b t i j, b t h w j -> b t h w i")

    origin = -einsum(R_inv, T, "b t i j, b t j -> b t i")
    origin = repeat(origin, "b t i -> b t h w i", h=h_res, w=w_res).clone()
    return origin, direction


def _normalize_translation_scale(T: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-clip translation-scale normalisation."""
    max_norm = torch.norm(T, dim=-1).amax(dim=1, keepdim=True)
    scale = torch.where(max_norm > eps, max_norm, torch.ones_like(max_norm))
    return T / scale.unsqueeze(-1)


def _nerf_pos_encoding(x: torch.Tensor, freq: int) -> torch.Tensor:
    """NeRF-style sin/cos positional encoding along the last dim."""
    scale = (
        2 ** torch.linspace(0, freq - 1, freq, device=x.device, dtype=x.dtype)
        * math.pi
    )
    encoding = rearrange(x[..., None] * scale, "b t h w i s -> b t h w (i s)")
    return torch.sin(torch.cat([encoding, encoding + 0.5 * math.pi], dim=-1))


@torch.no_grad()
@torch.autocast(device_type="cuda", enabled=False)
def compute_ray_encoding(
    raw_poses: torch.Tensor,
    h_lat: int,
    w_lat: int,
    freq: int = 15,
    normalize_trans: bool = False,
) -> torch.Tensor:
    """Convert raw poses ``(B, T, 16)`` or ``(B, T, K, 16)`` to ray-encoding volume."""
    assert raw_poses.dim() in (3, 4), (
        f"raw_poses must be (B, T, 16) or (B, T, K, 16); got {raw_poses.shape}"
    )
    raw_poses = raw_poses.float()
    if raw_poses.dim() == 3:
        b, t_lat, _ = raw_poses.shape
        k_per_lat = 1
        flat = raw_poses
    else:
        b, t_lat, k_per_lat, _ = raw_poses.shape
        flat = raw_poses.reshape(b, t_lat * k_per_lat, 16)

    R, T, K = _split_pose16(flat)
    R, T = _normalize_by_first(R, T)
    if normalize_trans:
        T = _normalize_translation_scale(T)
    origin, direction = _compute_rays(R, T, K, h_res=h_lat, w_res=w_lat)
    enc = torch.cat(
        [
            _nerf_pos_encoding(origin, freq),
            _nerf_pos_encoding(direction, freq),
        ],
        dim=-1,
    )

    if k_per_lat == 1:
        return rearrange(enc, "b t h w c -> b t c h w").contiguous()
    return rearrange(
        enc, "b (t k) h w c -> b t (k c) h w", t=t_lat, k=k_per_lat,
    ).contiguous()


def downsample_poses_to_latent(
    raw_poses: torch.Tensor,
    t_latent: int,
) -> torch.Tensor:
    """Map per-raw-frame poses to four poses per WAN-style latent frame."""
    idx_per_latent = [[0, 0, 0, 0]]
    for j in range(1, t_latent):
        idx_per_latent.append([4 * j - 3, 4 * j - 2, 4 * j - 1, 4 * j])
    idx_flat = [i for chunk in idx_per_latent for i in chunk]
    assert raw_poses.shape[1] > max(idx_flat), (
        f"raw_poses has only {raw_poses.shape[1]} frames; need at least "
        f"{max(idx_flat) + 1} to build {t_latent} latent poses."
    )
    b = raw_poses.shape[0]
    return raw_poses[:, idx_flat].view(b, t_latent, 4, 16).contiguous()


def pose_to_mat(poses: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(T, 16)`` raw poses to intrinsics ``(T, 4)`` and homogeneous extrinsics ``(T, 4, 4)``."""
    K, rt = poses[:, :4], poses[:, 4:].reshape(-1, 3, 4)
    E = torch.eye(4, dtype=poses.dtype, device=poses.device).repeat(poses.shape[0], 1, 1)
    E[:, :3, :] = rt
    return K, E


def mat_to_pose(K: torch.Tensor, E: torch.Tensor) -> torch.Tensor:
    return torch.cat([K, E[:, :3, :].reshape(-1, 12)], dim=1)


def chain_poses(base: torch.Tensor, donors: List[torch.Tensor], frames: int) -> torch.Tensor:
    """Extend ``base`` to ``frames`` by replaying donor trajectories' frame-to-frame motion."""
    K, E = pose_to_mat(base.double())
    deltas = []
    for donor in donors:
        _, D = pose_to_mat(donor.double())
        deltas.append(D[1:] @ torch.linalg.inv(D[:-1]))
    deltas = torch.cat(deltas) if deltas else torch.empty(0, 4, 4, dtype=E.dtype, device=E.device)
    need = frames - E.shape[0]
    if need > deltas.shape[0]:
        raise ValueError(f"donors cover {deltas.shape[0]} frames of motion, need {need}")
    out = [E]
    cur = E[-1]
    extra = []
    for k in range(need):
        cur = deltas[k] @ cur
        extra.append(cur)
    if extra:
        out.append(torch.stack(extra))
    E_all = torch.cat(out)
    K_all = torch.cat([K, K[-1:].expand(E_all.shape[0] - K.shape[0], -1)])
    return mat_to_pose(K_all, E_all).float()
