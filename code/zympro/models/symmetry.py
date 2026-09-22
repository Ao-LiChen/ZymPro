from __future__ import annotations

import torch


def symmetrize_pair(x: torch.Tensor) -> torch.Tensor:
    """Return 0.5 * (x_ij + x_ji) for pair tensors.

    Supports tensors shaped [B, N, N] or [B, N, N, C].
    """
    if x.ndim == 3:
        return 0.5 * (x + x.transpose(1, 2))
    if x.ndim == 4:
        return 0.5 * (x + x.transpose(1, 2))
    raise ValueError(f"expected pair tensor rank 3 or 4, got {x.ndim}")


def zero_diagonal(x: torch.Tensor) -> torch.Tensor:
    """Zero the i == j entries for [B, N, N] or [B, N, N, C]."""
    if x.ndim not in (3, 4):
        raise ValueError(f"expected pair tensor rank 3 or 4, got {x.ndim}")
    n = x.shape[1]
    eye = torch.eye(n, device=x.device, dtype=torch.bool).view(1, n, n)
    if x.ndim == 4:
        eye = eye.unsqueeze(-1)
    return x.masked_fill(eye, 0.0)


def symmetrize_zero_diagonal(x: torch.Tensor) -> torch.Tensor:
    return zero_diagonal(symmetrize_pair(x))


def make_offdiag_mask(atom_mask: torch.Tensor) -> torch.Tensor:
    """Build [B, N, N] valid off-diagonal pair mask from [B, N]."""
    mask = atom_mask.bool()
    pair = mask[:, :, None] & mask[:, None, :]
    n = mask.shape[1]
    eye = torch.eye(n, device=mask.device, dtype=torch.bool).view(1, n, n)
    return pair & ~eye


def sample_symmetric_noise(
    shape: tuple[int, int, int],
    *,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample symmetric noise with unit off-diagonal variance and zero diagonal.

    This samples each upper-triangular off-diagonal element once and mirrors it.
    It does not average two independent samples, so the off-diagonal variance is
    preserved.
    """
    if len(shape) != 3 or shape[1] != shape[2]:
        raise ValueError(f"expected [B, N, N] shape, got {shape}")
    bsz, n, _ = shape
    noise = torch.zeros(shape, device=device, dtype=dtype or torch.float32)
    tri_i, tri_j = torch.triu_indices(n, n, offset=1, device=noise.device)
    vals = torch.randn((bsz, tri_i.numel()), device=noise.device, dtype=noise.dtype, generator=generator)
    noise[:, tri_i, tri_j] = vals
    noise[:, tri_j, tri_i] = vals
    return noise


def masked_pair_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """MSE over valid pair positions. Handles empty masks with zero loss."""
    valid = mask.to(dtype=pred.dtype)
    while valid.ndim < pred.ndim:
        valid = valid.unsqueeze(-1)
    denom = valid.sum().clamp_min(1.0)
    return ((pred - target).pow(2) * valid).sum() / denom
