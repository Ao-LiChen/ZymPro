from __future__ import annotations

import torch

from zympro.models.symmetry import make_offdiag_mask
from zympro.training.losses import smooth_lddt_score_per_sample


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(device=values.device, dtype=values.dtype)
    denom = weights.sum(dim=(1, 2)).clamp_min(1.0)
    return (values * weights).sum(dim=(1, 2)) / denom


def _edm_candidate_stats(candidate_a: torch.Tensor, atom_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return target-free EDM inconsistency summaries for candidate distances.

    The two outputs are normalized negative eigenvalue mass and positive tail
    energy beyond rank 3. They are deliberately detached scalar diagnostics:
    the quality head learns to use them, but no gradient should flow through
    the eigendecomposition or the frozen TS denoiser.
    """
    neg_mass: list[torch.Tensor] = []
    rank3_tail: list[torch.Tensor] = []
    for sample_idx in range(candidate_a.shape[0]):
        n = int(atom_mask[sample_idx].detach().bool().sum().item())
        if n <= 3:
            zero = candidate_a.new_zeros(())
            neg_mass.append(zero)
            rank3_tail.append(zero)
            continue
        d = candidate_a[sample_idx, :n, :n].float()
        d = 0.5 * (d + d.transpose(0, 1))
        d = d.clamp_min(0.0)
        eye = torch.eye(n, device=d.device, dtype=d.dtype)
        ones = torch.ones((n, n), device=d.device, dtype=d.dtype) / float(n)
        j = eye - ones
        gram = -0.5 * j @ d.pow(2) @ j
        gram = 0.5 * (gram + gram.transpose(0, 1))
        eig = torch.linalg.eigvalsh(gram)
        pos = eig.clamp_min(0.0)
        neg = (-eig).clamp_min(0.0)
        scale = eig.abs().sum().clamp_min(1.0e-6)
        neg_mass.append((neg.sum() / scale).to(dtype=candidate_a.dtype))
        tail = pos[:-3].sum() if pos.numel() > 3 else pos.new_zeros(())
        rank3_tail.append((tail / pos.sum().clamp_min(1.0e-6)).to(dtype=candidate_a.dtype))
    return torch.stack(neg_mass, dim=0), torch.stack(rank3_tail, dim=0)


def build_pair_quality_extra_scalars(
    out: dict[str, torch.Tensor],
    candidate_d: torch.Tensor,
    reactant_d: torch.Tensor,
    atom_mask: torch.Tensor,
    *,
    distance_scale_A: float,
    lddt_cutoff_A: float = 15.0,
    include_edm_stats: bool = True,
) -> torch.Tensor:
    """Build target-free scalar features for TS candidate confidence.

    All distances are in the normalized model unit on input and converted to
    Angstrom only for summaries. Features are scaled to roughly O(1).
    """
    cand = candidate_d.detach()
    pred = out.get("T_hat_0", cand).detach()
    react = reactant_d.detach()
    mask = make_offdiag_mask(atom_mask).to(device=cand.device)
    cand_a = cand.to(dtype=pred.dtype) * float(distance_scale_A)
    react_a = react.to(device=cand.device, dtype=pred.dtype) * float(distance_scale_A)
    pred_a = pred.to(device=cand.device, dtype=pred.dtype) * float(distance_scale_A)
    delta_a = (cand_a - react_a).abs()
    rec_abs_a = (pred_a - cand_a).abs()
    local = mask & ((cand_a < 8.0) | (react_a < 8.0))
    active = mask & (delta_a > 0.25) & (cand_a < 15.0)
    rec_mae = _masked_mean(rec_abs_a, mask) / 5.0
    rec_local = _masked_mean(rec_abs_a, local) / 5.0
    rec_active = _masked_mean(rec_abs_a, active) / 5.0
    rec_mse = _masked_mean(rec_abs_a.pow(2), mask) / 25.0
    lddt_score = smooth_lddt_score_per_sample(
        pred,
        cand,
        mask,
        {"lddt_cutoff_A": float(lddt_cutoff_A)},
        distance_scale=float(distance_scale_A),
    ).detach()
    lddt_loss = 1.0 - lddt_score
    denoise_shift = _masked_mean((pred_a - react_a).abs(), mask) / 10.0
    if include_edm_stats:
        with torch.no_grad():
            neg_mass, rank3_tail = _edm_candidate_stats(cand_a, atom_mask)
    else:
        neg_mass = cand.new_zeros((cand.shape[0],), dtype=pred.dtype)
        rank3_tail = cand.new_zeros((cand.shape[0],), dtype=pred.dtype)
    return torch.stack(
        [
            rec_mae,
            rec_local,
            rec_active,
            rec_mse,
            lddt_loss,
            denoise_shift,
            neg_mass,
            rank3_tail,
        ],
        dim=-1,
    ).to(device=cand.device, dtype=pred.dtype)
