from __future__ import annotations

import itertools
import math
from typing import Any

import torch
import torch.distributed as dist
from torch.nn import functional as F

from zympro.models.product_ar_edit_decoder import (
    AR_ACTION_ATOM,
    AR_ACTION_BOND,
    AR_ACTION_CHARGE,
    AR_ACTION_CHIRAL,
    AR_ACTION_EXPLICIT_H,
    AR_ACTION_STEREO,
    AR_ACTION_STOP,
    FLAT_ACTION_TOKENS,
    FLAT_GROUP_ACTION,
    FLAT_GROUP_ATOM_VALUE,
    FLAT_GROUP_BOND_VALUE,
    FLAT_GROUP_CHARGE_VALUE,
    FLAT_GROUP_CHIRAL_VALUE,
    FLAT_GROUP_EXPLICIT_H_VALUE,
    FLAT_GROUP_STEREO_VALUE,
    FLAT_TOKEN_BOND,
    FLAT_TOKEN_CHARGE,
    FLAT_TOKEN_CHIRAL,
    FLAT_TOKEN_DROP,
    FLAT_TOKEN_EXPLICIT_H,
    FLAT_TOKEN_STEREO,
    FLAT_TOKEN_STOP,
    flat_allowed_token_mask_from_targets,
    flat_token_offsets,
    flat_token_to_group,
)
from zympro.models.symmetry import make_offdiag_mask


def _entry_float(entry: Any, names: tuple[str, ...], default: float) -> float:
    if isinstance(entry, dict):
        for name in names:
            if name in entry and entry[name] is not None:
                return float(entry[name])
    return float(default)


def _iter_specs(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _source_labels(batch: dict[str, Any]) -> list[str] | None:
    labels = batch.get("mix_source") or batch.get("data_source")
    if not isinstance(labels, (list, tuple)):
        return None
    return [str(x) for x in labels]


def _profile_sources(entry: Any) -> list[str]:
    if not isinstance(entry, dict):
        return []
    value = entry.get("sources", entry.get("source", entry.get("match", entry.get("name"))))
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(x) for x in value]
    return [str(value)]


def _source_loss_multiplier(
    batch: dict[str, Any],
    cfg: dict[str, Any],
    name: str,
    *,
    device: torch.device,
    dtype: torch.dtype,
    size: int,
) -> torch.Tensor | None:
    labels = _source_labels(batch)
    profiles = _iter_specs(cfg.get("source_loss_profiles", cfg.get("source_loss_weights")))
    if labels is None or not profiles:
        return None
    out = torch.ones((size,), device=device, dtype=dtype)
    changed = False
    for entry in profiles:
        if not isinstance(entry, dict):
            continue
        sources = _profile_sources(entry)
        if not sources:
            continue
        key = f"{name}_weight"
        if key not in entry and name not in entry:
            continue
        value = float(entry.get(key, entry.get(name)))
        prefix = bool(entry.get("prefix", False))
        contains = bool(entry.get("contains", False))
        matched = []
        for label in labels:
            if contains:
                matched.append(any(src in label for src in sources))
            elif prefix:
                matched.append(any(label.startswith(src) for src in sources))
            else:
                matched.append(any(label == src for src in sources))
        if any(matched):
            out = torch.where(torch.tensor(matched, device=device), out.new_full((), value), out)
            changed = True
    return out if changed else None


def _combine_sample_weights(
    sample_weights: torch.Tensor | None,
    multiplier: torch.Tensor | None,
) -> torch.Tensor | None:
    if multiplier is None:
        return sample_weights
    if sample_weights is None:
        return multiplier
    return sample_weights.to(device=multiplier.device, dtype=multiplier.dtype) * multiplier


def _three_lane_weights(
    cfg: dict[str, Any],
    key: str,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    raw = cfg.get(key, None)
    if raw is None:
        return torch.ones(3, device=device, dtype=dtype)
    weights = torch.as_tensor(raw, device=device, dtype=dtype)
    if weights.numel() != 3:
        raise ValueError(f"{key} must have 3 values: [formed, broken, order]")
    return weights.reshape(3).clamp_min(0.0)


def _weighted_mean_losses(losses: list[torch.Tensor], weights: torch.Tensor) -> torch.Tensor:
    if not losses:
        return weights.sum() * 0.0
    stack = torch.stack(losses)
    used_weights = weights[: stack.shape[0]].to(device=stack.device, dtype=stack.dtype)
    return (stack * used_weights).sum() / used_weights.sum().clamp_min(1.0)


def reduce_pair_loss(
    values: torch.Tensor,
    mask: torch.Tensor,
    weights: torch.Tensor | None = None,
    *,
    per_molecule: bool = False,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reduce [B, N, N] pair losses with optional per-molecule normalization."""
    valid = mask.to(dtype=values.dtype)
    weighted = valid if weights is None else valid * weights.to(dtype=values.dtype)
    if per_molecule:
        dims = tuple(range(1, values.ndim))
        denom = weighted.sum(dim=dims).clamp_min(1.0)
        per_item = (values * weighted).sum(dim=dims) / denom
        has_pairs = valid.sum(dim=dims) > 0
        if not bool(has_pairs.any()):
            return values.sum() * 0.0
        if sample_weights is not None:
            sw = sample_weights.to(device=values.device, dtype=values.dtype)[has_pairs].clamp_min(0.0)
            return (per_item[has_pairs] * sw).sum() / sw.sum().clamp_min(1.0)
        return per_item[has_pairs].mean()
    if sample_weights is not None:
        view = (values.shape[0],) + (1,) * (values.ndim - 1)
        weighted = weighted * sample_weights.to(device=values.device, dtype=values.dtype).clamp_min(0.0).view(view)
    denom = weighted.sum().clamp_min(1.0)
    return (values * weighted).sum() / denom


def _ts_geometry_scope(cfg: dict[str, Any] | None) -> str:
    cfg = cfg or {}
    return str(cfg.get("ts_geometry_scope", cfg.get("geometry_scope", "global")) or "global").lower()


def _ts_intra_component_requested(cfg: dict[str, Any] | None) -> bool:
    return _ts_geometry_scope(cfg) in {"intra_component", "intra-component", "component", "components"}


def ts_geometry_pair_mask_and_weights(
    batch: dict[str, torch.Tensor],
    base_mask: torch.Tensor,
    cfg: dict[str, Any] | None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Return the geometry-supervision mask, optional reducer weights, and inter-component mask."""
    cfg = cfg or {}
    if not _ts_intra_component_requested(cfg):
        return base_mask, None, base_mask & torch.zeros_like(base_mask, dtype=torch.bool)
    if "R_same_component_pair_mask" not in batch:
        if bool(cfg.get("require_reactant_components", True)):
            raise KeyError("ts_geometry_scope=intra_component requires batch['R_same_component_pair_mask']")
        return base_mask, None, base_mask & torch.zeros_like(base_mask, dtype=torch.bool)
    same = batch["R_same_component_pair_mask"].to(device=base_mask.device).bool()
    geom_mask = base_mask & same
    inter_mask = base_mask & ~same
    weighting = str(
        cfg.get("component_weighting", cfg.get("ts_component_weighting", "molecular_weight")) or "molecular_weight"
    ).lower()
    weights: torch.Tensor | None = None
    if weighting in {"molecular_weight", "mol_weight", "mass", "mw"}:
        weights = batch.get("R_component_pair_weight")
    elif weighting in {"atom_count", "atoms", "size"}:
        weights = batch.get("R_component_atom_count_pair_weight")
    elif weighting in {"pair_count", "pair", "pairs", "none", "uniform_pairs"}:
        weights = None
    else:
        raise ValueError(f"unsupported component_weighting: {weighting}")
    if weights is not None:
        weights = weights.to(device=base_mask.device, dtype=torch.float32)
        weights = torch.where(geom_mask, weights, torch.zeros_like(weights))
        if not bool((weights > 0).any()):
            weights = None
    return geom_mask, weights, inter_mask


def build_pair_loss_weights(
    batch: dict[str, torch.Tensor],
    mask: torch.Tensor,
    cfg: dict[str, Any] | None,
    *,
    distance_scale: float,
) -> torch.Tensor:
    """Build loss-only pair weights.

    Target-distance weights are derived from `D_TS` and are only used here as
    supervision weights. They are not model inputs and are not available during
    inference.
    """
    cfg = cfg or {}
    d_ts = batch["D_TS"]
    valid = mask.bool()
    weights = torch.ones_like(d_ts, dtype=d_ts.dtype)
    scale = float(distance_scale)

    for spec in _iter_specs(cfg.get("target_distance_weights_A", cfg.get("ts_distance_weights_A"))):
        cutoff = _entry_float(spec, ("cutoff_A", "cutoff", "max_distance_A", "max_distance"), 0.0)
        weight = _entry_float(spec, ("weight",), 1.0)
        if cutoff > 0.0 and weight > 0.0:
            keep = valid & (d_ts * scale <= cutoff)
            weights = torch.where(keep, torch.maximum(weights, weights.new_full((), weight)), weights)

    if "D_R" in batch:
        d_r = batch["D_R"]
        for spec in _iter_specs(cfg.get("reactant_distance_weights_A")):
            cutoff = _entry_float(spec, ("cutoff_A", "cutoff", "max_distance_A", "max_distance"), 0.0)
            weight = _entry_float(spec, ("weight",), 1.0)
            if cutoff > 0.0 and weight > 0.0:
                keep = valid & (d_r * scale <= cutoff)
                weights = torch.where(keep, torch.maximum(weights, weights.new_full((), weight)), weights)
        for spec in _iter_specs(cfg.get("reactant_ts_active_weights_A", cfg.get("ts_active_pair_weights_A"))):
            min_delta = _entry_float(spec, ("min_delta_A", "delta_A", "threshold_A", "cutoff_A"), 0.0)
            weight = _entry_float(spec, ("weight",), 1.0)
            target_cutoff = _entry_float(spec, ("target_cutoff_A", "ts_cutoff_A", "max_target_distance_A"), 0.0)
            reactant_cutoff = _entry_float(spec, ("reactant_cutoff_A", "max_reactant_distance_A"), 0.0)
            if min_delta > 0.0 and weight > 0.0:
                delta = (d_ts - d_r.to(device=d_ts.device, dtype=d_ts.dtype)).abs() * scale
                keep = valid & (delta >= min_delta)
                if target_cutoff > 0.0:
                    keep = keep & (d_ts * scale <= target_cutoff)
                if reactant_cutoff > 0.0:
                    keep = keep & (d_r.to(device=d_ts.device, dtype=d_ts.dtype) * scale <= reactant_cutoff)
                weights = torch.where(keep, torch.maximum(weights, weights.new_full((), weight)), weights)

    if "R_shortest_path_matrix" in batch:
        graph = batch["R_shortest_path_matrix"].to(device=d_ts.device)
        for spec in _iter_specs(cfg.get("graph_distance_weights")):
            max_path = _entry_float(spec, ("max_path", "cutoff", "distance"), 0.0)
            weight = _entry_float(spec, ("weight",), 1.0)
            if max_path > 0.0 and weight > 0.0:
                keep = valid & (graph > 0) & (graph <= max_path)
                weights = torch.where(keep, torch.maximum(weights, weights.new_full((), weight)), weights)

    bond_weight = float(cfg.get("bond_weight", 1.0) or 1.0)
    if bond_weight > 1.0 and "R_bond_type_matrix" in batch:
        bonds = batch["R_bond_type_matrix"].to(device=d_ts.device)
        keep = valid & (bonds > 0)
        weights = torch.where(keep, torch.maximum(weights, weights.new_full((), bond_weight)), weights)

    if "R_bond_type_matrix" in batch and "P_bond_type_matrix" in batch:
        r_bond = batch["R_bond_type_matrix"].to(device=d_ts.device).long()
        p_bond = batch["P_bond_type_matrix"].to(device=d_ts.device).long()
        formed = valid & (r_bond <= 0) & (p_bond > 0)
        broken = valid & (r_bond > 0) & (p_bond <= 0)
        order_changed = valid & (r_bond > 0) & (p_bond > 0) & (p_bond != r_bond)
        changed = formed | broken | order_changed
        edit_weight = float(cfg.get("edit_pair_weight", cfg.get("reaction_edit_pair_weight", 1.0)) or 1.0)
        if edit_weight > 1.0:
            weights = torch.where(changed, torch.maximum(weights, weights.new_full((), edit_weight)), weights)
        formed_weight = float(cfg.get("formed_pair_weight", cfg.get("forming_pair_weight", 1.0)) or 1.0)
        if formed_weight > 1.0:
            weights = torch.where(formed, torch.maximum(weights, weights.new_full((), formed_weight)), weights)
        broken_weight = float(cfg.get("broken_pair_weight", cfg.get("breaking_pair_weight", 1.0)) or 1.0)
        if broken_weight > 1.0:
            weights = torch.where(broken, torch.maximum(weights, weights.new_full((), broken_weight)), weights)
        order_weight = float(cfg.get("order_change_pair_weight", cfg.get("bond_order_pair_weight", 1.0)) or 1.0)
        if order_weight > 1.0:
            weights = torch.where(order_changed, torch.maximum(weights, weights.new_full((), order_weight)), weights)

    rc_weight = float(cfg.get("reaction_center_weight", cfg.get("rc_weight", 1.0)) or 1.0)
    if rc_weight > 1.0 and "RC_atom_mask" in batch:
        rc = batch["RC_atom_mask"].to(device=d_ts.device).bool()
        mode = str(cfg.get("reaction_center_pair_mode", "any")).lower()
        if mode == "both":
            keep = valid & rc[:, :, None] & rc[:, None, :]
        else:
            keep = valid & (rc[:, :, None] | rc[:, None, :])
        weights = torch.where(keep, torch.maximum(weights, weights.new_full((), rc_weight)), weights)

    weights = weights * valid.to(dtype=weights.dtype)
    if bool(cfg.get("normalize_weight_mean", False)):
        dims = tuple(range(1, weights.ndim))
        denom = valid.to(dtype=weights.dtype).sum(dim=dims).clamp_min(1.0)
        mean = (weights.sum(dim=dims) / denom).clamp_min(1.0e-8)
        view = (weights.shape[0],) + (1,) * (weights.ndim - 1)
        weights = weights / mean.view(view)
        weights = weights * valid.to(dtype=weights.dtype)
    return weights


def reconstruction_loss_values(
    pred: torch.Tensor,
    target: torch.Tensor,
    cfg: dict[str, Any] | None,
    *,
    distance_scale: float,
) -> torch.Tensor:
    cfg = cfg or {}
    cap_a = cfg.get("rec_distance_cap_A", cfg.get("distance_cap_A"))
    if cap_a is not None:
        cap = float(cap_a) / float(distance_scale)
        pred = pred.clamp(0.0, cap)
        target = target.clamp(0.0, cap)
    diff = pred - target
    loss_type = str(cfg.get("rec_loss", cfg.get("rec_loss_type", "mse"))).lower()
    if loss_type in {"mse", "l2"}:
        return diff.pow(2)
    if loss_type in {"l1", "mae"}:
        return diff.abs()
    if loss_type in {"smooth_l1", "huber"}:
        beta = cfg.get("rec_huber_beta")
        if beta is None:
            beta = float(cfg.get("rec_huber_beta_A", 1.0)) / float(distance_scale)
        beta = float(beta)
        abs_diff = diff.abs()
        if beta <= 0.0:
            return abs_diff
        return torch.where(abs_diff < beta, 0.5 * diff.pow(2) / beta, abs_diff - 0.5 * beta)
    raise ValueError(f"unsupported reconstruction loss type: {loss_type}")


def flow_matching_loss_values(
    pred: torch.Tensor,
    target: torch.Tensor,
    cfg: dict[str, Any] | None,
) -> torch.Tensor:
    """Robust pointwise velocity loss for conditional residual flow matching."""
    cfg = cfg or {}
    diff = pred - target
    loss_type = str(cfg.get("ts_flow_matching_loss", "mse")).lower()
    if loss_type in {"mse", "l2"}:
        return diff.pow(2)
    if loss_type in {"l1", "mae"}:
        return diff.abs()
    if loss_type in {"smooth_l1", "huber"}:
        beta = float(cfg.get("ts_flow_matching_huber_beta", 0.5))
        abs_diff = diff.abs()
        if beta <= 0.0:
            return abs_diff
        return torch.where(abs_diff < beta, 0.5 * diff.pow(2) / beta, abs_diff - 0.5 * beta)
    raise ValueError(f"unsupported TS flow-matching loss type: {loss_type}")


def _pair_mean(
    values: torch.Tensor,
    mask: torch.Tensor,
    *,
    sample_weights: torch.Tensor | None = None,
    per_molecule: bool = False,
) -> torch.Tensor:
    if not bool(mask.any()):
        return values.sum() * 0.0
    return reduce_pair_loss(values, mask, per_molecule=per_molecule, sample_weights=sample_weights)


def smooth_lddt_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    cfg: dict[str, Any] | None,
    *,
    distance_scale: float,
    weights: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
    per_molecule: bool = False,
) -> torch.Tensor:
    cfg = cfg or {}
    cutoff_a = float(cfg.get("lddt_cutoff_A", 15.0))
    thresholds = cfg.get("lddt_thresholds_A", [0.5, 1.0, 2.0, 4.0])
    local_mask = mask & (target * float(distance_scale) < cutoff_a)
    if not bool(local_mask.any()):
        return pred.sum() * 0.0
    diff_a = (pred - target).abs() * float(distance_scale)
    scores = [torch.sigmoid(float(threshold) - diff_a) for threshold in thresholds]
    score = torch.stack(scores, dim=0).mean(dim=0)
    score_mean = reduce_pair_loss(
        score,
        local_mask,
        weights=weights,
        per_molecule=per_molecule,
        sample_weights=sample_weights,
    )
    return 1.0 - score_mean


def smooth_lddt_score_per_sample(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    cfg: dict[str, Any] | None,
    *,
    distance_scale: float,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    cfg = cfg or {}
    cutoff_a = float(cfg.get("lddt_cutoff_A", 15.0))
    thresholds = cfg.get("lddt_thresholds_A", [0.5, 1.0, 2.0, 4.0])
    local_mask = mask & (target * float(distance_scale) < cutoff_a)
    diff_a = (pred - target).abs() * float(distance_scale)
    scores = [torch.sigmoid(float(threshold) - diff_a) for threshold in thresholds]
    score = torch.stack(scores, dim=0).mean(dim=0)
    valid = local_mask.to(dtype=score.dtype)
    if weights is not None:
        valid = valid * weights.to(device=score.device, dtype=score.dtype)
    denom = valid.flatten(1).sum(dim=1).clamp_min(1.0)
    return (score * valid).flatten(1).sum(dim=1) / denom


def coordinate_residual_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    *,
    sample_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    pred = out.get("X_hat_TS")
    target = batch.get("TS_xyz")
    if pred is None or target is None:
        zero_src = next(iter(out.values()))
        return zero_src.sum() * 0.0, zero_src.sum() * 0.0
    atom_mask = batch["R_atom_mask"].to(device=pred.device).bool()
    finite = torch.isfinite(pred).all(dim=-1) & torch.isfinite(target).all(dim=-1) & atom_mask
    weights = finite.to(dtype=pred.dtype)
    if not bool(finite.any()):
        return pred.sum() * 0.0, pred.sum() * 0.0
    pred_clean = torch.nan_to_num(pred, nan=0.0)
    target_clean = torch.nan_to_num(target.to(device=pred.device, dtype=pred.dtype), nan=0.0)
    denom = weights.sum(dim=1, keepdim=True).clamp_min(1.0)
    pred_center = pred_clean - (pred_clean * weights.unsqueeze(-1)).sum(dim=1, keepdim=True) / denom.unsqueeze(-1)
    target_center = target_clean - (target_clean * weights.unsqueeze(-1)).sum(dim=1, keepdim=True) / denom.unsqueeze(-1)
    per_atom = (pred_center - target_center).pow(2).sum(dim=-1)
    per_item = (per_atom * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
    valid_item = finite.any(dim=1)
    if sample_weights is not None:
        sw = sample_weights.to(device=pred.device, dtype=pred.dtype)[valid_item].clamp_min(0.0)
        loss = (per_item[valid_item] * sw).sum() / sw.sum().clamp_min(1.0)
    else:
        loss = per_item[valid_item].mean()
    return loss, loss.clamp_min(0.0).sqrt()


def ts_feasibility_scores(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    mask: torch.Tensor,
    *,
    distance_scale: float,
) -> torch.Tensor:
    """Target-free TS feasibility score.

    When an independent feasibility head is enabled, its logit is used directly
    as s(r, e), with larger values meaning more feasible. Otherwise fall back to
    the legacy predicted-deformation proxy.
    """
    if "ts_feasibility_logit" in out:
        return out["ts_feasibility_logit"]
    pred = out["T_hat_0"]
    ref = batch["D_R"].to(device=pred.device, dtype=pred.dtype)
    values = (pred - ref).abs() * float(distance_scale)
    valid = mask.to(device=values.device, dtype=values.dtype)
    dims = tuple(range(1, values.ndim))
    denom = valid.sum(dim=dims).clamp_min(1.0)
    return (values * valid).sum(dim=dims) / denom


def _gather_owner_grad_vector(
    values: torch.Tensor,
    metadata: dict[str, torch.Tensor],
    *,
    enabled: bool,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor, int]:
    """Gather a variable-length vector while gradients stay on each owner rank.

    Every rank sees the same global forward values. Remote score shards are
    constants; the local shard keeps its graph. Callers compensate for DDP's
    gradient averaging by multiplying only the backward value by world size.
    """
    values = values.reshape(-1)
    normalized_metadata = {name: value.reshape(-1) for name, value in metadata.items()}
    for name, value in normalized_metadata.items():
        if value.numel() != values.numel():
            raise ValueError(
                f"distributed score metadata size mismatch for {name}: "
                f"scores={values.numel()} metadata={value.numel()}"
            )
    if not (
        enabled
        and dist.is_available()
        and dist.is_initialized()
        and int(dist.get_world_size()) > 1
    ):
        rank_ids = torch.zeros((values.numel(),), device=values.device, dtype=torch.long)
        return values, normalized_metadata, rank_ids, 1

    world_size = int(dist.get_world_size())
    rank = int(dist.get_rank())
    local_length = torch.tensor([values.numel()], device=values.device, dtype=torch.long)
    gathered_lengths = [torch.zeros_like(local_length) for _ in range(world_size)]
    dist.all_gather(gathered_lengths, local_length)
    lengths = [int(item.item()) for item in gathered_lengths]
    max_length = max(lengths)

    def padded(value: torch.Tensor, fill: int | float = 0) -> torch.Tensor:
        if value.numel() == max_length:
            return value.contiguous()
        padding = value.new_full((max_length - value.numel(),), fill)
        return torch.cat([value, padding], dim=0).contiguous()

    local_values = padded(values)
    value_shards = [torch.zeros_like(local_values) for _ in range(world_size)]
    dist.all_gather(value_shards, local_values.detach())
    value_shards[rank] = local_values
    gathered_values = torch.cat(
        [shard[:length] for shard, length in zip(value_shards, lengths)],
        dim=0,
    )

    gathered_metadata: dict[str, torch.Tensor] = {}
    for name, value in normalized_metadata.items():
        local = padded(value)
        shards = [torch.zeros_like(local) for _ in range(world_size)]
        dist.all_gather(shards, local)
        gathered_metadata[name] = torch.cat(
            [shard[:length] for shard, length in zip(shards, lengths)],
            dim=0,
        )
    rank_ids = torch.cat(
        [local_length.new_full((length,), shard_rank) for shard_rank, length in enumerate(lengths)],
        dim=0,
    )
    return gathered_values, gathered_metadata, rank_ids, world_size


def _compensate_owner_grad_for_ddp(loss: torch.Tensor, world_size: int) -> torch.Tensor:
    if world_size <= 1:
        return loss
    return loss + (world_size - 1) * (loss - loss.detach())


def compute_ts_feasibility_bce_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    cfg: dict[str, Any] | None,
) -> dict[str, torch.Tensor]:
    cfg = cfg or {}
    src = out.get("ts_feasibility_logit")
    if src is None:
        fallback = next(iter(out.values()))
        zero = fallback.sum() * 0.0
        return {
            "loss_ts_feasibility_bce": zero,
            "ts_feasibility_logit_mean_pos": zero.detach(),
            "ts_feasibility_logit_mean_neg": zero.detach(),
            "ts_feasibility_prob_mean_pos": zero.detach(),
            "ts_feasibility_prob_mean_neg": zero.detach(),
            "ts_feasibility_acc": zero.detach(),
            "ts_feasibility_bce_example_count": zero.detach(),
            "ts_feasibility_bce_positive_count": zero.detach(),
            "ts_feasibility_bce_negative_count": zero.detach(),
            "ts_feasibility_bce_positive_fraction": zero.detach(),
            "ts_feasibility_bce_gathered_world_size": zero.detach(),
        }
    logits = src.reshape(-1)
    zero = logits.sum() * 0.0
    if "ts_contrastive_is_positive" not in batch:
        return {
            "loss_ts_feasibility_bce": zero,
            "ts_feasibility_logit_mean_pos": zero.detach(),
            "ts_feasibility_logit_mean_neg": zero.detach(),
            "ts_feasibility_prob_mean_pos": zero.detach(),
            "ts_feasibility_prob_mean_neg": zero.detach(),
            "ts_feasibility_acc": zero.detach(),
            "ts_feasibility_bce_example_count": zero.detach(),
            "ts_feasibility_bce_positive_count": zero.detach(),
            "ts_feasibility_bce_negative_count": zero.detach(),
            "ts_feasibility_bce_positive_fraction": zero.detach(),
            "ts_feasibility_bce_gathered_world_size": zero.detach(),
        }
    target = batch["ts_contrastive_is_positive"].to(device=logits.device).to(dtype=logits.dtype).reshape(-1)
    if target.numel() != logits.numel():
        raise ValueError(
            "TS feasibility BCE metadata size mismatch: "
            f"scores={logits.numel()} labels={target.numel()}"
        )
    gather_bce = bool(
        cfg.get(
            "ts_feasibility_bce_gather_across_ranks",
            cfg.get("ts_ranking_gather_across_ranks", False),
        )
    )
    logits, gathered, _, gather_world_size = _gather_owner_grad_vector(
        logits,
        {"target": target},
        enabled=gather_bce,
    )
    target = gathered["target"].to(dtype=logits.dtype)
    losses = F.binary_cross_entropy_with_logits(logits.float(), target.float(), reduction="none").to(dtype=logits.dtype)
    is_pos = target.bool()
    is_neg = ~is_pos
    if bool(cfg.get("ts_feasibility_bce_balance_classes", True)) and bool(is_pos.any()) and bool(is_neg.any()):
        loss = 0.5 * (losses[is_pos].mean() + losses[is_neg].mean())
    else:
        loss = losses.mean() if losses.numel() else zero
    loss = _compensate_owner_grad_for_ddp(loss, gather_world_size)
    probs = logits.sigmoid()
    pred_pos = probs >= float(cfg.get("ts_feasibility_threshold", 0.5))
    acc = pred_pos.eq(is_pos).to(dtype=logits.dtype).mean() if pred_pos.numel() else zero.detach()
    pos_logit = logits[is_pos].mean() if bool(is_pos.any()) else zero.detach()
    neg_logit = logits[is_neg].mean() if bool(is_neg.any()) else zero.detach()
    pos_prob = probs[is_pos].mean() if bool(is_pos.any()) else zero.detach()
    neg_prob = probs[is_neg].mean() if bool(is_neg.any()) else zero.detach()
    return {
        "loss_ts_feasibility_bce": loss,
        "ts_feasibility_logit_mean_pos": pos_logit.detach(),
        "ts_feasibility_logit_mean_neg": neg_logit.detach(),
        "ts_feasibility_prob_mean_pos": pos_prob.detach(),
        "ts_feasibility_prob_mean_neg": neg_prob.detach(),
        "ts_feasibility_acc": acc.detach(),
        "ts_feasibility_bce_example_count": logits.new_tensor(float(logits.numel())).detach(),
        "ts_feasibility_bce_positive_count": is_pos.sum().to(dtype=logits.dtype).detach(),
        "ts_feasibility_bce_negative_count": is_neg.sum().to(dtype=logits.dtype).detach(),
        "ts_feasibility_bce_positive_fraction": is_pos.to(dtype=logits.dtype).mean().detach(),
        "ts_feasibility_bce_gathered_world_size": logits.new_tensor(float(gather_world_size)).detach(),
    }


def compute_ts_contrastive_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    cfg: dict[str, Any] | None,
    mask: torch.Tensor,
    *,
    distance_scale: float,
) -> dict[str, torch.Tensor]:
    cfg = cfg or {}
    pred = out.get("T_hat_0")
    if pred is None:
        pred = out.get("ts_feasibility_logit")
    if pred is None:
        pred = batch["D_R"]
    zero = pred.sum() * 0.0
    debug_trace = bool(cfg.get("debug_ts_loss_trace", False))

    def _trace(label: str) -> None:
        if not debug_trace:
            return
        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        print(f"[rank {rank}] ts_loss_trace contrastive: {label}", flush=True)

    if "ts_contrastive_group_id" not in batch or "ts_contrastive_is_positive" not in batch or "D_R" not in batch:
        return {
            "loss_ts_contrastive": zero,
            "ts_contrastive_s_mean_pos": zero.detach(),
            "ts_contrastive_s_mean_neg": zero.detach(),
            "ts_contrastive_s_gap": zero.detach(),
            "ts_contrastive_margin_violation_rate": zero.detach(),
            "ts_contrastive_pair_count": zero.detach(),
            "ts_contrastive_pair_target_met": zero.detach(),
        }

    scores = ts_feasibility_scores(out, batch, mask, distance_scale=distance_scale)
    _trace("scores_ready")
    group_ids = batch["ts_contrastive_group_id"].to(device=scores.device).long()
    is_pos = batch["ts_contrastive_is_positive"].to(device=scores.device).bool()
    if (
        bool(cfg.get("ts_contrastive_gather_across_ranks", False))
        and dist.is_available()
        and dist.is_initialized()
        and int(dist.get_world_size()) > 1
    ):
        use_differentiable_gather = bool(cfg.get("ts_contrastive_differentiable_gather", False))
        if use_differentiable_gather:
            from torch.distributed.nn.functional import all_gather as differentiable_all_gather

            _trace("scores_all_gather_start")
            scores = torch.cat(tuple(differentiable_all_gather(scores.contiguous())), dim=0)
            _trace("scores_all_gather_done")
        else:
            # Remote scores participate in this rank's pairwise loss as
            # constants, while this rank's own slice keeps gradients. This
            # gives every sample a gradient on its owner rank and avoids a
            # differentiable all_gather backward collective, which can hang on
            # NCCL for this small scalar-score path.
            _trace("scores_all_gather_start")
            world_size = int(dist.get_world_size())
            rank = int(dist.get_rank())
            local_scores = scores.contiguous()
            gathered_scores = [torch.zeros_like(local_scores) for _ in range(world_size)]
            dist.all_gather(gathered_scores, local_scores.detach())
            gathered_scores[rank] = local_scores
            scores = torch.cat(gathered_scores, dim=0)
            _trace("scores_all_gather_done")
        gathered_groups = [torch.zeros_like(group_ids) for _ in range(int(dist.get_world_size()))]
        # NCCL collectives do not handle bool tensors consistently across
        # versions. Gather labels as int64 metadata, then convert back.
        is_pos_i64 = is_pos.to(dtype=torch.long)
        gathered_is_pos = [torch.zeros_like(is_pos_i64) for _ in range(int(dist.get_world_size()))]
        _trace("metadata_all_gather_start")
        dist.all_gather(gathered_groups, group_ids.contiguous())
        dist.all_gather(gathered_is_pos, is_pos_i64.contiguous())
        _trace("metadata_all_gather_done")
        group_ids = torch.cat(gathered_groups, dim=0)
        is_pos = torch.cat(gathered_is_pos, dim=0).bool()
    margin = float(cfg.get("ts_contrastive_margin", 0.2))
    # Avoid torch.unique + Python loops on CUDA here. Under NCCL contention this
    # path can stall before backward. The gathered batch is small, so an O(B^2)
    # same-group mask is simpler and more reliable.
    same_group = group_ids.view(-1, 1).eq(group_ids.view(1, -1))
    pair_mask = same_group & is_pos.view(-1, 1) & (~is_pos).view(1, -1)
    margins_all = margin + scores.view(1, -1) - scores.view(-1, 1)
    pair_weight = pair_mask.to(dtype=scores.dtype)
    pair_count_t = pair_weight.sum()
    _trace("pair_matrix_done")
    pair_denom = pair_count_t.clamp_min(1.0)
    loss = (torch.relu(margins_all) * pair_weight).sum() / pair_denom
    violation_rate = ((margins_all > 0).to(dtype=scores.dtype) * pair_weight).sum() / pair_denom
    _trace("margin_loss_done")

    scores_for_metrics = scores.detach()
    pos_weight = is_pos.to(dtype=scores.dtype)
    neg_weight = (~is_pos).to(dtype=scores.dtype)
    pos_weight_metrics = pos_weight.detach()
    neg_weight_metrics = neg_weight.detach()
    s_pos = (scores_for_metrics * pos_weight_metrics).sum() / pos_weight_metrics.sum().clamp_min(1.0)
    s_neg = (scores_for_metrics * neg_weight_metrics).sum() / neg_weight_metrics.sum().clamp_min(1.0)
    _trace("score_stats_done")
    # Keep the actual pair-count metric, but avoid CUDA scalar creation or
    # comparison in the hot path. Those monitor-only ops can stall
    # after differentiable all_gather.
    target = float(cfg.get("ts_contrastive_pairs_per_step_target", 0) or 0)
    if scores.is_cuda:
        target_met = pair_count_t.detach()
    elif target <= 0.0:
        target_met = scores.new_tensor(1.0)
    else:
        target_met = (pair_count_t.detach() >= scores.new_tensor(target)).to(dtype=scores.dtype)
    _trace("target_met_done")
    _trace("return_ready")
    return {
        "loss_ts_contrastive": loss,
        "ts_contrastive_s_mean_pos": s_pos.detach(),
        "ts_contrastive_s_mean_neg": s_neg.detach(),
        "ts_contrastive_s_gap": (s_pos - s_neg).detach(),
        "ts_contrastive_margin_violation_rate": violation_rate.detach(),
        "ts_contrastive_pair_count": pair_count_t.detach(),
        "ts_contrastive_pair_target_met": target_met.detach(),
    }


def compute_ts_top_tail_hard_negative_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    cfg: dict[str, Any] | None,
) -> dict[str, torch.Tensor]:
    """Compare only each labelled group's weakest positive and hardest negative."""
    cfg = cfg or {}
    logits = out.get("ts_feasibility_logit")
    if logits is None:
        logits = next(iter(out.values()))
    scores = logits.float().reshape(-1)
    zero = scores.sum() * 0.0
    empty = {
        "loss_ts_top_tail_hard_negative": zero.to(dtype=logits.dtype),
        "ts_top_tail_group_count": zero.detach().to(dtype=logits.dtype),
        "ts_top_tail_pair_acc": zero.detach().to(dtype=logits.dtype),
        "ts_top_tail_margin_violation_rate": zero.detach().to(dtype=logits.dtype),
        "ts_top_tail_score_gap": zero.detach().to(dtype=logits.dtype),
        "ts_top_tail_lowest_positive_mean": zero.detach().to(dtype=logits.dtype),
        "ts_top_tail_highest_negative_mean": zero.detach().to(dtype=logits.dtype),
    }
    if "ts_contrastive_group_id" not in batch or "ts_contrastive_is_positive" not in batch:
        return empty

    group_ids = batch["ts_contrastive_group_id"].to(device=scores.device).long().reshape(-1)
    is_pos = batch["ts_contrastive_is_positive"].to(device=scores.device).bool().reshape(-1)
    if scores.numel() != group_ids.numel() or scores.numel() != is_pos.numel():
        raise ValueError(
            "TS top-tail metadata size mismatch: "
            f"scores={scores.numel()} groups={group_ids.numel()} labels={is_pos.numel()}"
        )
    if scores.numel() == 0:
        return empty

    same_group = group_ids.view(-1, 1).eq(group_ids.view(1, -1))
    column_is_pos = is_pos.view(1, -1)
    positive_members = same_group & column_is_pos
    negative_members = same_group & (~column_is_pos)

    # One representative row per group avoids weighting a group by its size.
    row_index = torch.arange(scores.numel(), device=scores.device)
    has_earlier_member = (same_group & (row_index.view(1, -1) < row_index.view(-1, 1))).any(dim=1)
    representative = ~has_earlier_member
    valid_group = representative & positive_members.any(dim=1) & negative_members.any(dim=1)
    if not bool(valid_group.any()):
        return empty

    score_rows = scores.view(1, -1).expand(scores.numel(), -1)
    lowest_positive = score_rows.masked_fill(~positive_members, float("inf")).min(dim=1).values[valid_group]
    highest_negative = score_rows.masked_fill(~negative_members, float("-inf")).max(dim=1).values[valid_group]
    score_gap = lowest_positive - highest_negative
    margin = float(cfg.get("ts_top_tail_hard_negative_margin", 0.2) or 0.0)
    temperature = max(float(cfg.get("ts_top_tail_hard_negative_temperature", 1.0) or 1.0), 1.0e-6)
    scaled_violation = (highest_negative - lowest_positive + margin) / temperature
    loss = F.softplus(scaled_violation).mean()

    return {
        "loss_ts_top_tail_hard_negative": loss.to(dtype=logits.dtype),
        "ts_top_tail_group_count": valid_group.sum().detach().to(dtype=logits.dtype),
        "ts_top_tail_pair_acc": (score_gap > 0.0).float().mean().detach().to(dtype=logits.dtype),
        "ts_top_tail_margin_violation_rate": (score_gap < margin).float().mean().detach().to(dtype=logits.dtype),
        "ts_top_tail_score_gap": score_gap.mean().detach().to(dtype=logits.dtype),
        "ts_top_tail_lowest_positive_mean": lowest_positive.mean().detach().to(dtype=logits.dtype),
        "ts_top_tail_highest_negative_mean": highest_negative.mean().detach().to(dtype=logits.dtype),
    }


def compute_ts_group_ranking_losses(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    cfg: dict[str, Any] | None,
) -> dict[str, torch.Tensor]:
    """Losses aligned with one-positive, multi-negative retrieval evaluation."""
    cfg = cfg or {}
    logits = out.get("ts_feasibility_logit")
    if logits is None:
        logits = next(iter(out.values()))
    zero = logits.sum() * 0.0
    empty = {
        "loss_ts_group_softmax": zero,
        "loss_ts_cross_group_pairwise": zero,
        "ts_group_softmax_group_count": zero.detach(),
        "ts_group_top1_acc": zero.detach(),
        "ts_cross_group_pair_count": zero.detach(),
        "ts_cross_group_pair_candidate_count": zero.detach(),
        "ts_cross_group_cross_rank_pair_count": zero.detach(),
        "ts_cross_group_group_id_violation_count": zero.detach(),
        "ts_cross_group_pair_acc": zero.detach(),
    }
    if "ts_contrastive_group_id" not in batch or "ts_contrastive_is_positive" not in batch:
        return empty
    scores = logits.float().reshape(-1)
    group_ids = batch["ts_contrastive_group_id"].to(device=scores.device).long().reshape(-1)
    is_pos = batch["ts_contrastive_is_positive"].to(device=scores.device).bool().reshape(-1)
    level_ids_raw = batch.get("ts_contrastive_ec_level_id")
    if torch.is_tensor(level_ids_raw):
        level_ids = level_ids_raw.to(device=scores.device).long().reshape(-1)
    else:
        level_ids = torch.zeros_like(group_ids)
    if scores.numel() != group_ids.numel() or scores.numel() != is_pos.numel():
        raise ValueError(
            "TS ranking metadata size mismatch: "
            f"scores={scores.numel()} groups={group_ids.numel()} labels={is_pos.numel()}"
        )

    if level_ids.numel() != scores.numel():
        raise ValueError(
            "TS ranking EC-level metadata size mismatch: "
            f" scores={scores.numel()} levels={level_ids.numel()}"
        )

    def level_weights(ids: torch.Tensor, raw: Any, *, label: str) -> torch.Tensor:
        weights = scores.new_ones(ids.shape)
        if not isinstance(raw, dict):
            return weights
        for level in (1, 2, 3):
            value = float(raw.get(level, raw.get(str(level), 1.0)))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{label} L{level} weight must be positive and finite, got {value}")
            weights = torch.where(ids.eq(level), weights.new_tensor(value), weights)
        return weights

    group_level_weights = level_weights(
        level_ids,
        cfg.get("ts_group_negative_level_weights", {}),
        label="TS group negative",
    )
    temperature = max(float(cfg.get("ts_group_softmax_temperature", 1.0) or 1.0), 1.0e-6)
    group_losses: list[torch.Tensor] = []
    group_correct: list[torch.Tensor] = []
    for group_id in torch.unique(group_ids):
        member_mask = group_ids.eq(group_id)
        positive_mask = member_mask & is_pos
        negative_mask = member_mask & (~is_pos)
        if not bool(positive_mask.any()) or not bool(negative_mask.any()):
            continue
        member_scores = scores[member_mask] / temperature
        member_weights = torch.where(
            is_pos[member_mask],
            group_level_weights[member_mask].new_ones(member_scores.shape),
            group_level_weights[member_mask],
        )
        member_scores = member_scores + member_weights.log()
        positive_scores = scores[positive_mask] / temperature
        # Negative log probability assigned to the positive class mass. This is
        # ordinary softmax CE when each group has exactly one positive.
        group_losses.append(torch.logsumexp(member_scores, dim=0) - torch.logsumexp(positive_scores, dim=0))
        group_correct.append((scores[positive_mask].amax() > scores[negative_mask].amax()).to(dtype=scores.dtype))
    if group_losses:
        group_softmax = torch.stack(group_losses).mean()
        group_top1 = torch.stack(group_correct).mean()
        group_count = scores.new_tensor(float(len(group_losses)))
    else:
        group_softmax = zero.float()
        group_top1 = zero.detach().float()
        group_count = zero.detach().float()

    cross_group_requested = bool(
        cfg.get("ts_cross_group_pairwise_enabled", False)
    ) or bool(cfg.get("ts_group_ranking_diagnostics", False))
    if not cross_group_requested:
        return {
            "loss_ts_group_softmax": group_softmax.to(dtype=logits.dtype),
            "loss_ts_cross_group_pairwise": zero.to(dtype=logits.dtype),
            "ts_group_softmax_group_count": group_count.detach().to(dtype=logits.dtype),
            "ts_group_top1_acc": group_top1.detach().to(dtype=logits.dtype),
            "ts_cross_group_pair_count": zero.detach().to(dtype=logits.dtype),
            "ts_cross_group_pair_candidate_count": zero.detach().to(dtype=logits.dtype),
            "ts_cross_group_cross_rank_pair_count": zero.detach().to(dtype=logits.dtype),
            "ts_cross_group_group_id_violation_count": zero.detach().to(dtype=logits.dtype),
            "ts_cross_group_pair_acc": zero.detach().to(dtype=logits.dtype),
        }

    scores, gathered, rank_ids, gather_world_size = _gather_owner_grad_vector(
        scores,
        {
            "group_ids": group_ids,
            "is_pos": is_pos.long(),
            "level_ids": level_ids,
        },
        enabled=bool(cfg.get("ts_ranking_gather_across_ranks", False)),
    )
    group_ids = gathered["group_ids"].long()
    is_pos = gathered["is_pos"].bool()
    level_ids = gathered["level_ids"].long()

    # Cross-group pairs calibrate scores globally, which AUC/AUPR require. Rank
    # IDs are stable global IDs from the manifest-backed dataset, so equality
    # must exclude a pair even when duplicate/padded rows land on other ranks.
    positive_rows = torch.nonzero(is_pos, as_tuple=False).reshape(-1)
    negative_rows = torch.nonzero(~is_pos, as_tuple=False).reshape(-1)
    pair_positive = positive_rows.repeat_interleave(negative_rows.numel())
    pair_negative = negative_rows.repeat(positive_rows.numel())
    different_group = group_ids[pair_positive].ne(group_ids[pair_negative])
    pair_positive = pair_positive[different_group]
    pair_negative = pair_negative[different_group]
    pair_candidate_count = scores.new_tensor(float(pair_positive.numel()))
    pair_cap = int(cfg.get("ts_cross_group_pair_cap", 0) or 0)
    if pair_cap > 0 and pair_positive.numel() > pair_cap:
        selected = torch.linspace(
            0,
            pair_positive.numel() - 1,
            steps=pair_cap,
            device=scores.device,
        ).round().long()
        pair_positive = pair_positive[selected]
        pair_negative = pair_negative[selected]
    pair_count = scores.new_tensor(float(pair_positive.numel()))
    cross_rank_pair_count = rank_ids[pair_positive].ne(rank_ids[pair_negative]).sum().to(dtype=scores.dtype)
    group_id_violation_count = group_ids[pair_positive].eq(group_ids[pair_negative]).sum().to(dtype=scores.dtype)
    if pair_positive.numel() > 0:
        pair_temperature = max(float(cfg.get("ts_cross_group_pairwise_temperature", 1.0) or 1.0), 1.0e-6)
        score_gap = (scores[pair_negative] - scores[pair_positive]) / pair_temperature
        pair_losses = F.softplus(score_gap)
        negative_weights = level_weights(
            level_ids,
            cfg.get("ts_cross_group_negative_level_weights", {}),
            label="TS cross-group negative",
        )
        pair_weights = negative_weights[pair_negative]
        cross_pairwise = (pair_losses * pair_weights).sum() / pair_weights.sum().clamp_min(1.0)
        cross_pairwise = _compensate_owner_grad_for_ddp(cross_pairwise, gather_world_size)
        cross_pair_acc = (score_gap < 0).to(dtype=scores.dtype).mean()
    else:
        cross_pairwise = zero.float()
        cross_pair_acc = zero.detach().float()

    return {
        "loss_ts_group_softmax": group_softmax.to(dtype=logits.dtype),
        "loss_ts_cross_group_pairwise": cross_pairwise.to(dtype=logits.dtype),
        "ts_group_softmax_group_count": group_count.detach().to(dtype=logits.dtype),
        "ts_group_top1_acc": group_top1.detach().to(dtype=logits.dtype),
        "ts_cross_group_pair_count": pair_count.detach().to(dtype=logits.dtype),
        "ts_cross_group_pair_candidate_count": pair_candidate_count.detach().to(dtype=logits.dtype),
        "ts_cross_group_cross_rank_pair_count": cross_rank_pair_count.detach().to(dtype=logits.dtype),
        "ts_cross_group_group_id_violation_count": group_id_violation_count.detach().to(dtype=logits.dtype),
        "ts_cross_group_pair_acc": cross_pair_acc.detach().to(dtype=logits.dtype),
    }


def compute_ts_discriminator_losses(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    cfg: dict[str, Any] | None,
    *,
    distance_scale: float,
) -> dict[str, torch.Tensor]:
    """Train only the target-free TS feasibility discriminator.

    This path intentionally excludes TS reconstruction/DDPM/coordinate
    objectives and can be used with ``ZymProModel.forward_ts_feasibility``.
    It preserves the metric keys expected by train_ts logging while every
    diffusion/geometry term is a detached zero-valued tensor.
    """
    cfg = cfg or {}
    mask = make_offdiag_mask(batch["R_atom_mask"])
    src = out.get("ts_feasibility_logit")
    if src is None:
        src = batch["D_R"]
    zero = src.sum() * 0.0
    lambda_feasibility_bce = float(cfg.get("lambda_ts_feasibility_bce", 1.0) or 0.0)
    lambda_contrastive = float(cfg.get("lambda_ts_contrastive", 0.0) or 0.0)
    lambda_top_tail = float(cfg.get("lambda_ts_top_tail_hard_negative", 0.0) or 0.0)
    lambda_group_softmax = float(cfg.get("lambda_ts_group_softmax", 0.0) or 0.0)
    lambda_cross_group_pairwise = float(cfg.get("lambda_ts_cross_group_pairwise", 0.0) or 0.0)
    if lambda_feasibility_bce != 0.0 or bool(
        cfg.get("ts_feasibility_bce_diagnostics", False)
    ):
        feasibility_bce = compute_ts_feasibility_bce_loss(out, batch, cfg)
    else:
        feasibility_bce = {
            "loss_ts_feasibility_bce": zero,
            "ts_feasibility_logit_mean_pos": zero.detach(),
            "ts_feasibility_logit_mean_neg": zero.detach(),
            "ts_feasibility_prob_mean_pos": zero.detach(),
            "ts_feasibility_prob_mean_neg": zero.detach(),
            "ts_feasibility_acc": zero.detach(),
            "ts_feasibility_bce_example_count": zero.detach(),
            "ts_feasibility_bce_positive_count": zero.detach(),
            "ts_feasibility_bce_negative_count": zero.detach(),
            "ts_feasibility_bce_positive_fraction": zero.detach(),
            "ts_feasibility_bce_gathered_world_size": zero.detach(),
        }
    if bool(cfg.get("ts_contrastive_enabled", False)):
        contrastive = compute_ts_contrastive_loss(out, batch, cfg, mask, distance_scale=distance_scale)
    else:
        contrastive = {
            "loss_ts_contrastive": zero,
            "ts_contrastive_s_mean_pos": zero.detach(),
            "ts_contrastive_s_mean_neg": zero.detach(),
            "ts_contrastive_s_gap": zero.detach(),
            "ts_contrastive_margin_violation_rate": zero.detach(),
            "ts_contrastive_pair_count": zero.detach(),
            "ts_contrastive_pair_target_met": zero.detach(),
        }
    if bool(cfg.get("ts_top_tail_hard_negative_enabled", False)):
        top_tail = compute_ts_top_tail_hard_negative_loss(out, batch, cfg)
    else:
        top_tail = {
            "loss_ts_top_tail_hard_negative": zero,
            "ts_top_tail_group_count": zero.detach(),
            "ts_top_tail_pair_acc": zero.detach(),
            "ts_top_tail_margin_violation_rate": zero.detach(),
            "ts_top_tail_score_gap": zero.detach(),
            "ts_top_tail_lowest_positive_mean": zero.detach(),
            "ts_top_tail_highest_negative_mean": zero.detach(),
        }
    if bool(cfg.get("ts_group_softmax_enabled", False)) or bool(
        cfg.get("ts_cross_group_pairwise_enabled", False)
    ) or bool(cfg.get("ts_group_ranking_diagnostics", False)):
        ranking = compute_ts_group_ranking_losses(out, batch, cfg)
    else:
        ranking = {
            "loss_ts_group_softmax": zero,
            "loss_ts_cross_group_pairwise": zero,
            "ts_group_softmax_group_count": zero.detach(),
            "ts_group_top1_acc": zero.detach(),
            "ts_cross_group_pair_count": zero.detach(),
            "ts_cross_group_pair_candidate_count": zero.detach(),
            "ts_cross_group_cross_rank_pair_count": zero.detach(),
            "ts_cross_group_group_id_violation_count": zero.detach(),
            "ts_cross_group_pair_acc": zero.detach(),
        }
    total = lambda_feasibility_bce * feasibility_bce["loss_ts_feasibility_bce"]
    if bool(cfg.get("ts_contrastive_enabled", False)):
        total = total + lambda_contrastive * contrastive["loss_ts_contrastive"]
    if bool(cfg.get("ts_top_tail_hard_negative_enabled", False)):
        total = total + lambda_top_tail * top_tail["loss_ts_top_tail_hard_negative"]
    if bool(cfg.get("ts_group_softmax_enabled", False)):
        total = total + lambda_group_softmax * ranking["loss_ts_group_softmax"]
    if bool(cfg.get("ts_cross_group_pairwise_enabled", False)):
        total = total + lambda_cross_group_pairwise * ranking["loss_ts_cross_group_pairwise"]
    positive_fraction = zero.detach()
    if "ts_contrastive_is_positive" in batch:
        positive_fraction = batch["ts_contrastive_is_positive"].to(device=src.device, dtype=src.dtype).mean().detach()
    total_pairs = mask.to(dtype=src.dtype).sum().detach()
    if "has_enzyme" in batch:
        has_enzyme = batch["has_enzyme"].to(device=src.device).bool()
    else:
        has_enzyme = batch["E_pocket_mask"].to(device=src.device).bool().any(dim=1)
    has_enzyme_rate = has_enzyme.to(dtype=src.dtype).mean().detach()
    enzyme_mask = out.get("E_pocket_mask", batch.get("E_pocket_mask"))
    enzyme_memory = out.get("E_cond")
    enzyme_mask_rate = zero.detach()
    enzyme_memory_abs_mean = zero.detach()
    if torch.is_tensor(enzyme_mask):
        enzyme_mask = enzyme_mask.to(device=src.device).bool()
        enzyme_mask_rate = enzyme_mask.any(dim=1).to(dtype=src.dtype).mean().detach()
    if torch.is_tensor(enzyme_memory) and torch.is_tensor(enzyme_mask):
        memory_mask = enzyme_mask.to(device=enzyme_memory.device, dtype=enzyme_memory.dtype).unsqueeze(-1)
        enzyme_memory_abs_mean = (
            (enzyme_memory.detach().abs() * memory_mask).sum()
            / (memory_mask.sum() * enzyme_memory.shape[-1]).clamp_min(1.0)
        ).to(dtype=src.dtype)
    metrics = {
        "loss": total,
        "loss_ts_ddpm": zero,
        "loss_ts_rec": zero,
        "loss_delta": zero,
        "loss_lddt": zero,
        "loss_quality": zero,
        "loss_ts_feasibility_bce": feasibility_bce["loss_ts_feasibility_bce"],
        "loss_enzyme_condition_aux": zero,
        "enzyme_condition_aux_acc": zero.detach(),
        "has_enzyme_rate": has_enzyme_rate,
        "ts_feasibility_enzyme_mask_rate": enzyme_mask_rate,
        "ts_feasibility_enzyme_memory_abs_mean": enzyme_memory_abs_mean,
        "loss_coord": zero,
        "loss_ts_rec_cutoff": zero,
        "loss_rc_bce": zero,
        "loss_ts_contrastive": contrastive["loss_ts_contrastive"],
        "loss_ts_top_tail_hard_negative": top_tail["loss_ts_top_tail_hard_negative"],
        "ts_top_tail_group_count": top_tail["ts_top_tail_group_count"],
        "ts_top_tail_pair_acc": top_tail["ts_top_tail_pair_acc"],
        "ts_top_tail_margin_violation_rate": top_tail["ts_top_tail_margin_violation_rate"],
        "ts_top_tail_score_gap": top_tail["ts_top_tail_score_gap"],
        "ts_top_tail_lowest_positive_mean": top_tail["ts_top_tail_lowest_positive_mean"],
        "ts_top_tail_highest_negative_mean": top_tail["ts_top_tail_highest_negative_mean"],
        "loss_ts_group_softmax": ranking["loss_ts_group_softmax"],
        "loss_ts_cross_group_pairwise": ranking["loss_ts_cross_group_pairwise"],
        "ts_group_softmax_group_count": ranking["ts_group_softmax_group_count"],
        "ts_group_top1_acc": ranking["ts_group_top1_acc"],
        "ts_cross_group_pair_count": ranking["ts_cross_group_pair_count"],
        "ts_cross_group_pair_candidate_count": ranking["ts_cross_group_pair_candidate_count"],
        "ts_cross_group_cross_rank_pair_count": ranking["ts_cross_group_cross_rank_pair_count"],
        "ts_cross_group_group_id_violation_count": ranking["ts_cross_group_group_id_violation_count"],
        "ts_cross_group_pair_acc": ranking["ts_cross_group_pair_acc"],
        "loss_ts_negative_copy": zero,
        "ts_contrastive_s_mean_pos": contrastive["ts_contrastive_s_mean_pos"],
        "ts_contrastive_s_mean_neg": contrastive["ts_contrastive_s_mean_neg"],
        "ts_contrastive_s_gap": contrastive["ts_contrastive_s_gap"],
        "ts_contrastive_margin_violation_rate": contrastive["ts_contrastive_margin_violation_rate"],
        "ts_contrastive_pair_count": contrastive["ts_contrastive_pair_count"],
        "ts_contrastive_pair_target_met": contrastive["ts_contrastive_pair_target_met"],
        "ts_feasibility_logit_mean_pos": feasibility_bce["ts_feasibility_logit_mean_pos"],
        "ts_feasibility_logit_mean_neg": feasibility_bce["ts_feasibility_logit_mean_neg"],
        "ts_feasibility_prob_mean_pos": feasibility_bce["ts_feasibility_prob_mean_pos"],
        "ts_feasibility_prob_mean_neg": feasibility_bce["ts_feasibility_prob_mean_neg"],
        "ts_feasibility_acc": feasibility_bce["ts_feasibility_acc"],
        "ts_feasibility_bce_example_count": feasibility_bce["ts_feasibility_bce_example_count"],
        "ts_feasibility_bce_positive_count": feasibility_bce["ts_feasibility_bce_positive_count"],
        "ts_feasibility_bce_negative_count": feasibility_bce["ts_feasibility_bce_negative_count"],
        "ts_feasibility_bce_positive_fraction": feasibility_bce["ts_feasibility_bce_positive_fraction"],
        "ts_feasibility_bce_gathered_world_size": feasibility_bce["ts_feasibility_bce_gathered_world_size"],
        "ts_negative_copy_rmse_A": zero.detach(),
        "ts_negative_copy_mean_abs_delta_pred_A": zero.detach(),
        "ts_diffusion_positive_only_used": zero.detach(),
        "ts_diffusion_positive_fraction": positive_fraction,
        "ts_diffusion_pair_count": zero.detach(),
        "ts_total_pair_count": total_pairs,
        "rc_acc": zero.detach(),
        "rc_positive_rate": zero.detach(),
        "cutoff_pair_count": zero.detach(),
        "pair_weight_mean": zero.detach(),
        "pair_weight_max": zero.detach(),
        "min_snr_weight_mean": zero.detach(),
        "local_dist_mae_A": zero.detach(),
        "near_pair_mae_A": zero.detach(),
        "coord_rmse_A": zero.detach(),
        "quality_pred_mean": zero.detach(),
        "quality_target_mean": zero.detach(),
        "self_condition_rate": zero.detach(),
        "reactant_copy_rmse_A": zero.detach(),
        "model_minus_reactant_copy_rmse_A": zero.detach(),
        "mean_abs_delta_true_A": zero.detach(),
        "mean_abs_delta_pred_A": zero.detach(),
        "RC_delta_mae_A": zero.detach(),
        "nonRC_delta_mae_A": zero.detach(),
    }
    for key in (
        "ts_feasibility_encoder_timestep_mean",
        "ts_feasibility_encoder_state_abs_mean",
        "ts_feasibility_encoder_enzyme_mask_rate",
        "ts_feasibility_encoder_enzyme_memory_abs_mean",
        "ts_feasibility_encoder_uses_enzyme_condition",
        "ts_feasibility_encoder_flow_model_calls",
        "ts_feasibility_encoder_flow_endpoint_readout",
        "ts_feasibility_encoder_flow_source_velocity_abs_mean",
        "ts_feasibility_encoder_flow_endpoint_velocity_abs_mean",
        "ts_feasibility_encoder_flow_predictor_state_abs_mean",
        "ts_feasibility_encoder_flow_corrected_state_abs_mean",
    ):
        value = out.get(key)
        if torch.is_tensor(value):
            metrics[key] = value.detach().float().mean().to(device=src.device, dtype=src.dtype)
    return metrics


def compute_ts_negative_copy_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    cfg: dict[str, Any] | None,
    mask: torch.Tensor,
    *,
    distance_scale: float,
    sample_weights: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    cfg = cfg or {}
    pred = out["T_hat_0"]
    zero = pred.sum() * 0.0
    if "ts_contrastive_is_positive" not in batch or "D_R" not in batch:
        return {
            "loss_ts_negative_copy": zero,
            "ts_negative_copy_rmse_A": zero.detach(),
            "ts_negative_copy_mean_abs_delta_pred_A": zero.detach(),
        }
    is_neg = ~batch["ts_contrastive_is_positive"].to(device=pred.device).bool()
    if not bool(is_neg.any()):
        return {
            "loss_ts_negative_copy": zero,
            "ts_negative_copy_rmse_A": zero.detach(),
            "ts_negative_copy_mean_abs_delta_pred_A": zero.detach(),
        }
    neg_mask = mask.to(device=pred.device).bool() & is_neg.view(-1, 1, 1)
    target = batch["D_R"].to(device=pred.device, dtype=pred.dtype)
    rec_values = reconstruction_loss_values(pred, target, cfg, distance_scale=distance_scale)
    loss_rec = reduce_pair_loss(
        rec_values,
        neg_mask,
        per_molecule=bool(cfg.get("negative_copy_per_molecule", cfg.get("per_molecule", True))),
        sample_weights=sample_weights,
    )
    loss_delta = zero
    if "delta_hat_0" in out:
        loss_delta = reduce_pair_loss(
            out["delta_hat_0"].pow(2),
            neg_mask,
            per_molecule=bool(cfg.get("negative_copy_per_molecule", cfg.get("per_molecule", True))),
            sample_weights=sample_weights,
        )
    delta_weight = float(cfg.get("ts_negative_copy_delta_weight", 1.0) or 0.0)
    loss = loss_rec + delta_weight * loss_delta
    rmse_a = loss_rec.clamp_min(0.0).sqrt() * float(distance_scale)
    mean_abs_delta_pred_a = _pair_mean(
        (pred - target).abs() * float(distance_scale),
        neg_mask,
        per_molecule=True,
    )
    return {
        "loss_ts_negative_copy": loss,
        "ts_negative_copy_rmse_A": rmse_a.detach(),
        "ts_negative_copy_mean_abs_delta_pred_A": mean_abs_delta_pred_a.detach(),
    }


def compute_one_shot_bond_losses(
    out: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Unweighted clean edit CE and diagnostics on valid unordered pairs."""
    reference = out["T_hat_0"]
    zero = reference.sum() * 0.0
    class_names = (
        "keep",
        "delete",
        "set_single",
        "set_double",
        "set_triple",
        "set_aromatic",
    )
    empty: dict[str, torch.Tensor] = {
        "loss_one_shot_bond_ce": zero,
        "one_shot_bond_accuracy": zero.detach(),
        "one_shot_bond_macro_f1": zero.detach(),
        "one_shot_bond_non_keep_macro_f1": zero.detach(),
        "one_shot_bond_exact_edit_set_accuracy": zero.detach(),
        "one_shot_bond_predicted_keep_rate": zero.detach(),
        "one_shot_bond_true_keep_rate": zero.detach(),
        "one_shot_bond_predicted_non_keep_count": zero.detach(),
        "one_shot_bond_true_non_keep_count": zero.detach(),
        "one_shot_bond_valid_unordered_pair_count": zero.detach(),
    }
    for name in class_names:
        empty[f"one_shot_bond_{name}_precision"] = zero.detach()
        empty[f"one_shot_bond_{name}_recall"] = zero.detach()
        empty[f"one_shot_bond_{name}_f1"] = zero.detach()
    for true_idx in range(len(class_names)):
        for pred_idx in range(len(class_names)):
            empty[
                f"one_shot_bond_confusion_true{true_idx}_pred{pred_idx}"
            ] = zero.detach()

    logits = out.get("one_shot_bond_logits")
    if logits is None:
        return empty
    target = out.get("one_shot_bond_target")
    valid = out.get("one_shot_bond_valid_mask")
    if target is None or valid is None:
        raise KeyError(
            "one-shot bond training requires clean targets and a reactant-only valid mask"
        )
    if logits.ndim != 4 or logits.shape[-1] != len(class_names):
        raise ValueError(
            "one-shot bond logits must have shape [B,N,N,6], "
            f"got {tuple(logits.shape)}"
        )
    target = target.to(device=logits.device).long()
    valid = valid.to(device=logits.device).bool()
    upper = torch.triu(
        torch.ones(
            logits.shape[1:3],
            device=logits.device,
            dtype=torch.bool,
        ),
        diagonal=1,
    ).unsqueeze(0)
    unordered = valid & upper
    if not bool(unordered.any()):
        return empty

    # Intentionally plain CE: no class/sample weights, focal term, auxiliary
    # classifier, or inference-time logit adjustment.
    pair_losses = F.cross_entropy(
        logits[unordered].float(),
        target[unordered],
        reduction="none",
    )
    # KEEP dominates the valid-pair population, and molecule sizes vary.  Give
    # every molecule with at least one valid unordered pair equal weight by
    # averaging pairs within a molecule before averaging batch rows.
    batch_indices = (
        torch.arange(logits.shape[0], device=logits.device)
        .view(-1, 1, 1)
        .expand_as(unordered)[unordered]
    )
    per_molecule_sum = pair_losses.new_zeros((logits.shape[0],)).scatter_add(
        0,
        batch_indices,
        pair_losses,
    )
    per_molecule_count = unordered.reshape(logits.shape[0], -1).sum(dim=-1)
    rows_with_pairs = per_molecule_count > 0
    per_molecule_loss = per_molecule_sum / per_molecule_count.to(
        dtype=pair_losses.dtype
    ).clamp_min(1.0)
    loss = per_molecule_loss[rows_with_pairs].mean().to(dtype=logits.dtype)
    pred = logits.detach().argmax(dim=-1)
    flat_pred = pred[unordered]
    flat_target = target[unordered]
    total_count = unordered.sum().to(dtype=logits.dtype)
    metrics = dict(empty)
    metrics["loss_one_shot_bond_ce"] = loss
    metrics["one_shot_bond_accuracy"] = flat_pred.eq(flat_target).to(
        dtype=logits.dtype
    ).mean()
    metrics["one_shot_bond_predicted_keep_rate"] = flat_pred.eq(0).to(
        dtype=logits.dtype
    ).mean()
    metrics["one_shot_bond_true_keep_rate"] = flat_target.eq(0).to(
        dtype=logits.dtype
    ).mean()
    metrics["one_shot_bond_predicted_non_keep_count"] = flat_pred.ne(0).sum().to(
        dtype=logits.dtype
    )
    metrics["one_shot_bond_true_non_keep_count"] = flat_target.ne(0).sum().to(
        dtype=logits.dtype
    )
    metrics["one_shot_bond_valid_unordered_pair_count"] = total_count

    class_f1: list[torch.Tensor] = []
    for class_idx, name in enumerate(class_names):
        pred_class = flat_pred.eq(class_idx)
        true_class = flat_target.eq(class_idx)
        tp = (pred_class & true_class).sum().to(dtype=logits.dtype)
        fp = (pred_class & ~true_class).sum().to(dtype=logits.dtype)
        fn = (~pred_class & true_class).sum().to(dtype=logits.dtype)
        precision = tp / (tp + fp).clamp_min(1.0)
        recall = tp / (tp + fn).clamp_min(1.0)
        f1 = (2.0 * precision * recall) / (precision + recall).clamp_min(
            1.0e-12
        )
        metrics[f"one_shot_bond_{name}_precision"] = precision
        metrics[f"one_shot_bond_{name}_recall"] = recall
        metrics[f"one_shot_bond_{name}_f1"] = f1
        class_f1.append(f1)
        for pred_idx in range(len(class_names)):
            metrics[
                f"one_shot_bond_confusion_true{class_idx}_pred{pred_idx}"
            ] = (
                (true_class & flat_pred.eq(pred_idx))
                .sum()
                .to(dtype=logits.dtype)
            )
    metrics["one_shot_bond_macro_f1"] = torch.stack(class_f1).mean()
    metrics["one_shot_bond_non_keep_macro_f1"] = torch.stack(class_f1[1:]).mean()
    correct_or_invalid = pred.eq(target) | ~unordered
    metrics["one_shot_bond_exact_edit_set_accuracy"] = correct_or_invalid.reshape(
        correct_or_invalid.shape[0],
        -1,
    ).all(dim=1).to(dtype=logits.dtype).mean()
    return {key: value.detach() if key != "loss_one_shot_bond_ce" else value for key, value in metrics.items()}


def _rmcd_geometry_row_controls(
    batch: dict[str, torch.Tensor],
    reference: torch.Tensor,
    cfg: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return rows with usable TS geometry and their path-quality weights."""
    batch_size = int(reference.shape[0])
    row_valid = torch.ones((batch_size,), device=reference.device, dtype=torch.bool)
    multiplier = torch.ones((batch_size,), device=reference.device, dtype=reference.dtype)
    has_controls = False

    raw_valid = batch.get("has_valid_ts_geometry")
    if raw_valid is not None:
        if not torch.is_tensor(raw_valid):
            raise TypeError("batch['has_valid_ts_geometry'] must be a tensor")
        valid = raw_valid.to(device=reference.device).bool().reshape(-1)
        if valid.numel() != batch_size:
            raise ValueError(
                "has_valid_ts_geometry must contain one value per batch row: "
                f"got {valid.numel()} for batch size {batch_size}"
            )
        row_valid = row_valid & valid
        multiplier = multiplier * valid.to(dtype=multiplier.dtype)
        has_controls = True

    use_rmcd_quality = bool(cfg.get("use_rmcd_geometry_quality_weights", False))
    use_path_quality = bool(cfg.get("use_ts_geometry_quality_weights", False))
    if use_rmcd_quality and use_path_quality:
        raise ValueError(
            "RMCD and ZymPro-memres-attenbond geometry quality weights cannot "
            "both be enabled"
        )
    quality_key = (
        "ts_geometry_quality_weight"
        if use_path_quality
        else "rmcd_geometry_quality_weight"
    )
    raw_quality = batch.get(quality_key) if (use_path_quality or use_rmcd_quality) else None
    if raw_quality is not None:
        if not torch.is_tensor(raw_quality):
            raise TypeError(f"batch[{quality_key!r}] must be a tensor")
        quality = raw_quality.to(device=reference.device, dtype=reference.dtype).reshape(-1)
        if quality.numel() != batch_size:
            raise ValueError(
                f"{quality_key} must contain one value per batch row: "
                f"got {quality.numel()} for batch size {batch_size}"
            )
        quality = torch.nan_to_num(quality, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        row_valid = row_valid & (quality > 0.0)
        multiplier = multiplier * quality
        has_controls = True

    return row_valid, multiplier if has_controls else None


def _rmcd_edit_class_weights(
    edit_targets: torch.Tensor,
    cfg: dict[str, Any],
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build stable per-example weights within the five EDIT classes."""
    explicit = cfg.get("reaction_mode_edit_class_weights", cfg.get("reaction_mode_class_weights"))
    if explicit is not None:
        class_weights = torch.as_tensor(explicit, device=edit_targets.device, dtype=dtype).reshape(-1)
        if class_weights.numel() == 5:
            class_weights = torch.cat([class_weights.new_zeros(1), class_weights], dim=0)
        if class_weights.numel() != 6:
            raise ValueError("reaction_mode_edit_class_weights must have 5 EDIT values or 6 clean-class values")
        if not bool(torch.isfinite(class_weights).all()) or bool((class_weights < 0).any()):
            raise ValueError("reaction_mode_edit_class_weights must be finite and non-negative")
        return class_weights.gather(0, edit_targets)

    balance = cfg.get(
        "reaction_mode_edit_class_balance",
        cfg.get("reaction_mode_class_balance", "inverse_frequency"),
    )
    if isinstance(balance, bool):
        balance = "inverse_frequency" if balance else "none"
    balance = str(balance or "none").lower()
    if balance in {"none", "uniform", "off", "false"}:
        return torch.ones_like(edit_targets, dtype=dtype)
    if balance not in {"inverse_frequency", "inverse-frequency", "inverse", "balanced"}:
        raise ValueError(f"unsupported reaction_mode_edit_class_balance: {balance}")
    counts = torch.bincount(edit_targets, minlength=6).to(device=edit_targets.device, dtype=dtype)
    inverse = torch.where(counts > 0, counts.clamp_min(1.0).reciprocal(), torch.zeros_like(counts))
    return inverse.gather(0, edit_targets)


def compute_rmcd_losses(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    cfg: dict[str, Any] | None,
    *,
    geometry_row_valid: torch.Tensor | None = None,
    geometry_sample_weights: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Reaction-mode CE and predicted-mode/geometry coupling constraints."""
    cfg = cfg or {}
    logits = out.get("reaction_mode_logits")
    fallback = logits
    if fallback is None:
        fallback = out.get("delta_hat_0", out.get("T_hat_0", out.get("eps_hat_T")))
    if fallback is None:
        raise KeyError("compute_rmcd_losses requires at least one tensor output")
    zero_mode = fallback.sum() * 0.0
    zero_geometry = out.get("delta_hat_0", fallback).sum() * 0.0
    empty = {
        "loss_mode_edit": zero_mode,
        "loss_mode_keep": zero_mode,
        "loss_mode_likelihood": zero_mode,
        "loss_mode_balanced_aux": zero_mode,
        "loss_mode_total": zero_mode,
        "loss_reaction_mode_ce": zero_mode,
        "loss_reaction_mode_balanced_aux": zero_mode,
        "loss_reaction_mode_consistency": zero_geometry,
        "loss_reaction_mode_consistency_form": zero_geometry,
        "loss_reaction_mode_consistency_break": zero_geometry,
        "loss_reaction_mode_anchor": zero_geometry,
        "loss_mode_consistency": zero_geometry,
        "loss_mode_consistency_form": zero_geometry,
        "loss_mode_consistency_break": zero_geometry,
        "loss_mode_anchor": zero_geometry,
        "reaction_mode_masked_edit_count": zero_mode.detach(),
        "reaction_mode_masked_keep_count": zero_mode.detach(),
        "reaction_mode_masked_edit_accuracy": zero_mode.detach(),
        "reaction_mode_masked_keep_accuracy": zero_mode.detach(),
        "reaction_mode_masked_accuracy": zero_mode.detach(),
        "reaction_mode_forming_count": zero_geometry.detach(),
        "reaction_mode_breaking_count": zero_geometry.detach(),
        "reaction_mode_anchor_count": zero_geometry.detach(),
        "reaction_mode_anchor_pred_abs_delta_A": zero_geometry.detach(),
    }
    if logits is None:
        return empty

    required = ("reaction_mode_target", "reaction_mode_state", "reaction_mode_valid_mask")
    missing = [key for key in required if key not in out]
    if missing:
        return empty
    if logits.ndim != 4 or logits.shape[-1] != 6 or logits.shape[1] != logits.shape[2]:
        raise ValueError(f"reaction_mode_logits must have shape [B, N, N, 6], got {tuple(logits.shape)}")
    pair_shape = logits.shape[:-1]
    target = out["reaction_mode_target"].to(device=logits.device).long()
    state = out["reaction_mode_state"].to(device=logits.device).long()
    valid = out["reaction_mode_valid_mask"].to(device=logits.device).bool()
    for name, value in (("reaction_mode_target", target), ("reaction_mode_state", state), ("reaction_mode_valid_mask", valid)):
        if value.shape != pair_shape:
            raise ValueError(f"{name} must have shape {tuple(pair_shape)}, got {tuple(value.shape)}")

    num_atoms = int(logits.shape[1])
    upper = torch.triu(
        torch.ones((num_atoms, num_atoms), device=logits.device, dtype=torch.bool),
        diagonal=1,
    ).unsqueeze(0)
    if "R_atom_mask" in batch:
        valid = valid & make_offdiag_mask(batch["R_atom_mask"].to(device=logits.device))
    valid_upper = valid & upper
    mask_index = int(cfg.get("reaction_mode_mask_index", 6))
    supervised = valid_upper & state.eq(mask_index)
    keep_mask = supervised & target.eq(0)
    edit_mask = supervised & target.gt(0)

    loss_mode = str(cfg.get("reaction_mode_loss_mode", "legacy") or "legacy").lower()
    if loss_mode not in {"legacy", "calibrated_dual"}:
        raise ValueError(
            "reaction_mode_loss_mode must be 'legacy' or 'calibrated_dual', "
            f"got {loss_mode!r}"
        )
    aux_logits = out.get("reaction_mode_balanced_aux_logits")
    if loss_mode == "calibrated_dual":
        legacy_balance_keys = (
            "reaction_mode_keep_weight",
            "reaction_mode_edit_class_balance",
            "reaction_mode_class_balance",
            "reaction_mode_edit_class_weights",
            "reaction_mode_class_weights",
        )
        present_legacy = [key for key in legacy_balance_keys if key in cfg]
        if present_legacy:
            raise ValueError(
                "calibrated_dual mode forbids legacy balancing keys on the "
                f"likelihood head: {present_legacy}; use "
                "reaction_mode_balanced_aux_* keys"
            )
        if aux_logits is None:
            raise KeyError(
                "calibrated_dual mode requires "
                "out['reaction_mode_balanced_aux_logits']"
            )
        if aux_logits.shape != logits.shape:
            raise ValueError(
                "reaction_mode_balanced_aux_logits must match "
                f"reaction_mode_logits, got {tuple(aux_logits.shape)} and "
                f"{tuple(logits.shape)}"
            )
        balanced_logits = aux_logits
        balanced_cfg = {
            "reaction_mode_keep_weight": cfg.get(
                "reaction_mode_balanced_aux_keep_weight",
                0.25,
            ),
            "reaction_mode_edit_class_balance": cfg.get(
                "reaction_mode_balanced_aux_edit_class_balance",
                "inverse_frequency",
            ),
        }
        explicit_aux_weights = cfg.get(
            "reaction_mode_balanced_aux_edit_class_weights"
        )
        if explicit_aux_weights is not None:
            balanced_cfg["reaction_mode_edit_class_weights"] = (
                explicit_aux_weights
            )
    else:
        if aux_logits is not None:
            raise ValueError(
                "legacy reaction_mode_loss_mode must not receive "
                "reaction_mode_balanced_aux_logits"
            )
        balanced_logits = logits
        balanced_cfg = cfg

    supervised_values = F.cross_entropy(
        logits[supervised].float(),
        target[supervised],
        reduction="none",
    ).to(dtype=logits.dtype)
    loss_likelihood = (
        supervised_values.sum()
        / supervised.sum().to(dtype=logits.dtype).clamp_min(1.0)
    )

    keep_values = F.cross_entropy(
        balanced_logits[keep_mask].float(),
        target[keep_mask],
        reduction="none",
    ).to(dtype=balanced_logits.dtype)
    loss_keep = (
        keep_values.sum()
        / keep_mask.sum().to(dtype=balanced_logits.dtype).clamp_min(1.0)
    )

    edit_targets = target[edit_mask]
    edit_values = F.cross_entropy(
        balanced_logits[edit_mask].float(),
        edit_targets,
        reduction="none",
    ).to(dtype=balanced_logits.dtype)
    edit_weights = _rmcd_edit_class_weights(
        edit_targets,
        balanced_cfg,
        dtype=edit_values.dtype,
    )
    loss_edit = (edit_values * edit_weights).sum() / edit_weights.sum().clamp_min(1.0e-8)

    keep_weight = float(balanced_cfg.get("reaction_mode_keep_weight", 0.25))
    loss_balanced = loss_edit + keep_weight * loss_keep
    if loss_mode == "calibrated_dual":
        aux_weight = float(
            cfg.get("lambda_reaction_mode_balanced_aux", 0.25) or 0.0
        )
        if aux_weight < 0.0:
            raise ValueError(
                "lambda_reaction_mode_balanced_aux must be non-negative"
            )
        loss_mode_total = loss_likelihood + aux_weight * loss_balanced
        loss_reaction_mode_ce = loss_likelihood
        loss_reaction_mode_balanced_aux = loss_balanced
    else:
        loss_mode_total = loss_balanced
        loss_reaction_mode_ce = loss_balanced
        loss_reaction_mode_balanced_aux = zero_mode
    predictions = logits.detach().argmax(dim=-1)
    edit_count = edit_mask.sum().to(dtype=logits.dtype)
    keep_count = keep_mask.sum().to(dtype=logits.dtype)
    edit_acc = (
        predictions[edit_mask].eq(target[edit_mask]).to(dtype=logits.dtype).sum()
        / edit_count.clamp_min(1.0)
    )
    keep_acc = (
        predictions[keep_mask].eq(target[keep_mask]).to(dtype=logits.dtype).sum()
        / keep_count.clamp_min(1.0)
    )
    masked_count = edit_count + keep_count
    masked_correct = predictions[supervised].eq(target[supervised]).to(dtype=logits.dtype).sum()
    masked_acc = masked_correct / masked_count.clamp_min(1.0)

    loss_form = zero_geometry
    loss_break = zero_geometry
    loss_anchor = zero_geometry
    form_count = zero_geometry.detach()
    break_count = zero_geometry.detach()
    anchor_count = zero_geometry.detach()
    anchor_abs_delta = zero_geometry.detach()
    pred_delta = out.get("delta_hat_0")
    reactant_bonds = batch.get("R_bond_type_matrix")
    if pred_delta is not None and reactant_bonds is not None:
        if pred_delta.shape != pair_shape:
            raise ValueError(f"delta_hat_0 must have shape {tuple(pair_shape)}, got {tuple(pred_delta.shape)}")
        reactant_bonds = reactant_bonds.to(device=pred_delta.device).long()
        if reactant_bonds.shape != pair_shape:
            raise ValueError(
                f"R_bond_type_matrix must have shape {tuple(pair_shape)}, got {tuple(reactant_bonds.shape)}"
            )
        geometry_valid = valid_upper.to(device=pred_delta.device)
        if geometry_row_valid is not None:
            row_valid = geometry_row_valid.to(device=pred_delta.device).bool().reshape(-1)
            if row_valid.numel() != pred_delta.shape[0]:
                raise ValueError("geometry_row_valid must contain one value per batch row")
            geometry_valid = geometry_valid & row_valid.view(-1, 1, 1)
        residual_scale_a = float(cfg.get("residual_target_scale_A", 2.0))
        pred_delta_a = pred_delta * residual_scale_a
        forming = geometry_valid & reactant_bonds.eq(0) & target.ge(2) & target.le(5)
        breaking = geometry_valid & reactant_bonds.gt(0) & target.eq(1)
        anchor = geometry_valid & reactant_bonds.gt(0) & target.eq(0)
        per_molecule = bool(cfg.get("reaction_mode_geometry_per_molecule", cfg.get("per_molecule", False)))
        forming_margin_a = float(
            cfg.get(
                "reaction_mode_forming_margin_A",
                cfg.get("reaction_mode_consistency_forming_margin_A", cfg.get("forming_margin_A", 0.25)),
            )
        )
        breaking_margin_a = float(
            cfg.get(
                "reaction_mode_breaking_margin_A",
                cfg.get("reaction_mode_consistency_breaking_margin_A", cfg.get("breaking_margin_A", 0.25)),
            )
        )
        loss_form = reduce_pair_loss(
            torch.relu(pred_delta_a + forming_margin_a),
            forming,
            per_molecule=per_molecule,
            sample_weights=geometry_sample_weights,
        )
        loss_break = reduce_pair_loss(
            torch.relu(breaking_margin_a - pred_delta_a),
            breaking,
            per_molecule=per_molecule,
            sample_weights=geometry_sample_weights,
        )
        anchor_abs = pred_delta_a.abs()
        anchor_loss_type = str(cfg.get("reaction_mode_anchor_loss", "smooth_l1")).lower()
        if anchor_loss_type in {"smooth_l1", "huber"}:
            beta_a = float(cfg.get("reaction_mode_anchor_huber_beta_A", 0.1))
            if beta_a <= 0.0:
                anchor_values = anchor_abs
            else:
                anchor_values = torch.where(
                    anchor_abs < beta_a,
                    0.5 * pred_delta_a.pow(2) / beta_a,
                    anchor_abs - 0.5 * beta_a,
                )
        elif anchor_loss_type in {"l1", "mae", "abs"}:
            anchor_values = anchor_abs
        else:
            raise ValueError(f"unsupported reaction_mode_anchor_loss: {anchor_loss_type}")
        loss_anchor = reduce_pair_loss(
            anchor_values,
            anchor,
            per_molecule=per_molecule,
            sample_weights=geometry_sample_weights,
        )
        form_count = forming.sum().to(dtype=logits.dtype).detach()
        break_count = breaking.sum().to(dtype=logits.dtype).detach()
        anchor_count = anchor.sum().to(dtype=logits.dtype).detach()
        anchor_abs_delta = _pair_mean(
            anchor_abs,
            anchor,
            sample_weights=geometry_sample_weights,
            per_molecule=per_molecule,
        ).detach()

    result = {
        "loss_mode_edit": loss_edit,
        "loss_mode_keep": loss_keep,
        "loss_mode_likelihood": loss_likelihood,
        "loss_mode_balanced_aux": loss_reaction_mode_balanced_aux,
        "loss_mode_total": loss_mode_total,
        "loss_reaction_mode_ce": loss_reaction_mode_ce,
        "loss_reaction_mode_balanced_aux": loss_reaction_mode_balanced_aux,
        "loss_reaction_mode_consistency": loss_form + loss_break,
        "loss_reaction_mode_consistency_form": loss_form,
        "loss_reaction_mode_consistency_break": loss_break,
        "loss_reaction_mode_anchor": loss_anchor,
        "loss_mode_consistency": loss_form + loss_break,
        "loss_mode_consistency_form": loss_form,
        "loss_mode_consistency_break": loss_break,
        "loss_mode_anchor": loss_anchor,
        "reaction_mode_masked_edit_count": edit_count.detach(),
        "reaction_mode_masked_keep_count": keep_count.detach(),
        "reaction_mode_masked_edit_accuracy": edit_acc.detach(),
        "reaction_mode_masked_keep_accuracy": keep_acc.detach(),
        "reaction_mode_masked_accuracy": masked_acc.detach(),
        "reaction_mode_forming_count": form_count,
        "reaction_mode_breaking_count": break_count,
        "reaction_mode_anchor_count": anchor_count,
        "reaction_mode_anchor_pred_abs_delta_A": anchor_abs_delta,
    }
    return result


def compute_path_corrector_losses(
    out: dict[str, torch.Tensor],
    cfg: dict[str, Any],
) -> dict[str, torch.Tensor]:
    reference = out.get("T_hat_0")
    if not torch.is_tensor(reference):
        raise KeyError("path corrector loss requires out['T_hat_0']")
    # Disabled/missing auxiliary losses must not manufacture a zero-valued
    # gradient edge to the external application gate through T_hat_0.
    auxiliary_reference = out.get("path_corrector_return_raw", reference)
    zero = auxiliary_reference.sum() * 0.0
    energy_zero = {
        "loss_path_corrector_signed_progress": zero,
        "loss_path_corrector_peak_distance": zero,
        "loss_path_corrector_energy_gap": zero,
        "loss_path_corrector_energy_slope": zero,
        "loss_path_corrector_peak_sharpness": zero,
        "loss_path_corrector_profile_confidence": zero,
        "loss_path_corrector_tangent_basis": zero,
        "loss_path_corrector_tangent_amplitude": zero,
        "loss_path_corrector_gate_regularization": zero,
        "path_corrector_signed_progress_mae": zero.detach(),
        "path_corrector_peak_distance_mae": zero.detach(),
        "path_corrector_energy_gap_mae": zero.detach(),
        "path_corrector_energy_slope_accuracy": zero.detach(),
        "path_corrector_peak_sharpness_mae": zero.detach(),
        "path_corrector_profile_confidence_mae": zero.detach(),
        "path_corrector_tangent_basis_cosine": zero.detach(),
        "path_corrector_tangent_amplitude_mae": zero.detach(),
        "path_corrector_energy_segment_fraction": zero.detach(),
        "path_corrector_energy_profile_fraction": zero.detach(),
    }
    required = (
        "path_corrector_supervised_pair_mask",
        "path_corrector_return_raw",
        "path_corrector_tangent_raw",
        "path_corrector_on_policy_return_target",
        "path_corrector_on_policy_tangent_target",
        "path_corrector_synthetic_return_raw",
        "path_corrector_synthetic_tangent_raw",
        "path_corrector_synthetic_return_target",
        "path_corrector_synthetic_tangent_target",
        "path_corrector_fixed_return_raw",
        "path_corrector_fixed_tangent_raw",
    )
    if not all(name in out for name in required):
        return {
            "loss_path_corrector_return": zero,
            "loss_path_corrector_tangent": zero,
            "loss_path_corrector_synthetic_return": zero,
            "loss_path_corrector_synthetic_tangent": zero,
            "loss_path_corrector_fixed_point": zero,
            "path_corrector_supervision_fraction": zero.detach(),
            "path_corrector_nearest_path_rms_A": zero.detach(),
            "path_corrector_return_rmse_A": zero.detach(),
            "path_corrector_tangent_rmse_A": zero.detach(),
            "path_corrector_synthetic_return_rmse_A": zero.detach(),
            "path_corrector_synthetic_tangent_rmse_A": zero.detach(),
            "path_corrector_fixed_point_rms_A": zero.detach(),
            **energy_zero,
        }

    mask = out["path_corrector_supervised_pair_mask"].to(
        device=reference.device,
        dtype=torch.bool,
    )
    per_molecule = bool(cfg.get("path_corrector_per_molecule", True))
    loss_kind = str(cfg.get("path_corrector_loss", "smooth_l1")).lower()
    huber_beta = float(cfg.get("path_corrector_huber_beta", 0.1) or 0.1)
    if huber_beta <= 0.0:
        raise ValueError("path_corrector_huber_beta must be positive")

    def pair_values(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        prediction_f32 = prediction.float()
        target_f32 = target.to(
            device=prediction.device,
            dtype=torch.float32,
        )
        difference = prediction_f32 - target_f32
        if loss_kind in {"smooth_l1", "huber"}:
            return F.smooth_l1_loss(
                prediction_f32,
                target_f32,
                reduction="none",
                beta=huber_beta,
            )
        if loss_kind == "mse":
            return difference.square()
        raise ValueError(f"unsupported path_corrector_loss={loss_kind!r}")

    def reduce(values: torch.Tensor) -> torch.Tensor:
        valid = mask.to(device=values.device, dtype=values.dtype)
        if per_molecule:
            per_row = (values * valid).sum(dim=(1, 2)) / valid.sum(
                dim=(1, 2)
            ).clamp_min(1.0)
            row_valid = mask.flatten(1).any(dim=1).to(dtype=values.dtype)
            return (per_row * row_valid).sum() / row_valid.sum().clamp_min(1.0)
        return (values * valid).sum() / valid.sum().clamp_min(1.0)

    def rmse_A(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if "residual_target_scale_A" not in cfg:
            raise ValueError(
                "path corrector metrics require the canonical "
                "loss.residual_target_scale_A injected by the startup contract"
            )
        scale_A = float(cfg["residual_target_scale_A"])
        if not math.isfinite(scale_A) or scale_A <= 0.0:
            raise ValueError("residual_target_scale_A must be finite and positive")
        return torch.sqrt(
            reduce(
                (
                    prediction.float()
                    - target.to(
                        device=prediction.device,
                        dtype=torch.float32,
                    )
                ).square()
            ).clamp_min(0.0)
        ) * scale_A

    return_pred = out["path_corrector_return_raw"]
    tangent_pred = out["path_corrector_tangent_raw"]
    return_target = out["path_corrector_on_policy_return_target"]
    tangent_target = out["path_corrector_on_policy_tangent_target"]
    synthetic_return_pred = out["path_corrector_synthetic_return_raw"]
    synthetic_tangent_pred = out["path_corrector_synthetic_tangent_raw"]
    synthetic_return_target = out["path_corrector_synthetic_return_target"]
    synthetic_tangent_target = out["path_corrector_synthetic_tangent_target"]
    fixed_return = out["path_corrector_fixed_return_raw"]
    fixed_tangent = out["path_corrector_fixed_tangent_raw"]
    zeros_return = torch.zeros_like(fixed_return)
    zeros_tangent = torch.zeros_like(fixed_tangent)
    result = {
        "loss_path_corrector_return": reduce(
            pair_values(return_pred, return_target)
        ),
        "loss_path_corrector_tangent": reduce(
            pair_values(tangent_pred, tangent_target)
        ),
        "loss_path_corrector_synthetic_return": reduce(
            pair_values(synthetic_return_pred, synthetic_return_target)
        ),
        "loss_path_corrector_synthetic_tangent": reduce(
            pair_values(synthetic_tangent_pred, synthetic_tangent_target)
        ),
        # Both interpretable fields must vanish independently at the barrier.
        # Penalizing only their sum would permit arbitrarily large cancelling
        # return/tangent predictions while appearing to satisfy a fixed point.
        "loss_path_corrector_fixed_point": reduce(
            pair_values(fixed_return, zeros_return)
        )
        + reduce(pair_values(fixed_tangent, zeros_tangent)),
        "path_corrector_supervision_fraction": out.get(
            "path_corrector_supervision_fraction", zero
        ).detach(),
        "path_corrector_nearest_path_rms_A": out.get(
            "path_corrector_nearest_path_rms_A", zero
        ).detach(),
        "path_corrector_return_rmse_A": rmse_A(return_pred, return_target).detach(),
        "path_corrector_tangent_rmse_A": rmse_A(
            tangent_pred, tangent_target
        ).detach(),
        "path_corrector_synthetic_return_rmse_A": rmse_A(
            synthetic_return_pred, synthetic_return_target
        ).detach(),
        "path_corrector_synthetic_tangent_rmse_A": rmse_A(
            synthetic_tangent_pred, synthetic_tangent_target
        ).detach(),
        "path_corrector_fixed_point_rms_A": torch.sqrt(
            0.5
            * (
                rmse_A(fixed_return, zeros_return).square()
                + rmse_A(fixed_tangent, zeros_tangent).square()
            )
        ).detach(),
    }

    energy_required = (
        "path_corrector_on_policy_signed_progress_pred",
        "path_corrector_on_policy_signed_progress_target",
        "path_corrector_on_policy_peak_distance_pred",
        "path_corrector_on_policy_peak_distance_target",
        "path_corrector_on_policy_energy_gap_pred",
        "path_corrector_on_policy_energy_gap_target",
        "path_corrector_on_policy_slope_logits",
        "path_corrector_on_policy_slope_target",
        "path_corrector_on_policy_peak_sharpness_pred",
        "path_corrector_on_policy_peak_sharpness_target",
        "path_corrector_on_policy_profile_confidence_pred",
        "path_corrector_on_policy_profile_confidence_target",
        "path_corrector_on_policy_tangent_basis_unit",
        "path_corrector_on_policy_tangent_basis_target",
        "path_corrector_on_policy_tangent_amplitude_pred",
        "path_corrector_on_policy_tangent_amplitude_target",
    )
    if not all(name in out for name in energy_required):
        result.update(energy_zero)
        return result

    def scalar_loss(
        prediction: torch.Tensor,
        target: torch.Tensor,
        scalar_mask: torch.Tensor,
    ) -> torch.Tensor:
        prediction = prediction.reshape(-1).float()
        target = target.to(
            device=prediction.device,
            dtype=torch.float32,
        ).reshape(-1)
        valid = scalar_mask.to(
            device=prediction.device,
            dtype=torch.float32,
        ).reshape(-1)
        values = F.smooth_l1_loss(
            prediction,
            target,
            reduction="none",
            beta=huber_beta,
        )
        return (values * valid).sum() / valid.sum().clamp_min(1.0)

    def scalar_mae(
        prediction: torch.Tensor,
        target: torch.Tensor,
        scalar_mask: torch.Tensor,
    ) -> torch.Tensor:
        prediction = prediction.reshape(-1).float()
        target = target.to(
            device=prediction.device,
            dtype=torch.float32,
        ).reshape(-1)
        valid = scalar_mask.to(
            device=prediction.device,
            dtype=torch.float32,
        ).reshape(-1)
        return (
            (prediction - target).abs() * valid
        ).sum() / valid.sum().clamp_min(1.0)

    structural_main = out["path_corrector_on_policy_structural_profile_mask"]
    structural_synthetic = out[
        "path_corrector_synthetic_structural_profile_mask"
    ]
    structural_fixed = out["path_corrector_fixed_structural_profile_mask"]
    energy_main = out["path_corrector_on_policy_energy_segment_mask"]
    energy_synthetic = out["path_corrector_synthetic_energy_segment_mask"]
    energy_fixed = out["path_corrector_fixed_energy_profile_mask"]
    sharpness_mask = out["path_corrector_on_policy_peak_sharpness_mask"]
    confidence_mask = out["path_corrector_on_policy_profile_confidence_mask"]
    basis_main = out["path_corrector_on_policy_tangent_basis_mask"]
    basis_synthetic = out["path_corrector_synthetic_tangent_basis_mask"]
    amplitude_main = out.get(
        "path_corrector_on_policy_tangent_amplitude_mask",
        structural_main,
    )
    amplitude_synthetic = out.get(
        "path_corrector_synthetic_tangent_amplitude_mask",
        structural_synthetic,
    )
    amplitude_fixed = out.get(
        "path_corrector_fixed_tangent_amplitude_mask",
        structural_fixed,
    )

    def averaged_available(losses: list[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
        weighted = zero
        count = zero.detach()
        for value, valid_mask in losses:
            present = valid_mask.to(device=value.device, dtype=value.dtype).any().to(
                dtype=value.dtype
            )
            weighted = weighted + present * value
            count = count + present
        return weighted / count.clamp_min(1.0)

    progress_losses = []
    progress_maes = []
    distance_losses = []
    distance_maes = []
    for prefix, valid_mask in (
        ("on_policy", structural_main),
        ("synthetic", structural_synthetic),
        ("fixed", structural_fixed),
    ):
        pred = out[f"path_corrector_{prefix}_signed_progress_pred"]
        target = out[f"path_corrector_{prefix}_signed_progress_target"]
        progress_losses.append((scalar_loss(pred, target, valid_mask), valid_mask))
        progress_maes.append((scalar_mae(pred, target, valid_mask), valid_mask))
        pred = out[f"path_corrector_{prefix}_peak_distance_pred"]
        target = out[f"path_corrector_{prefix}_peak_distance_target"]
        distance_losses.append((scalar_loss(pred, target, valid_mask), valid_mask))
        distance_maes.append((scalar_mae(pred, target, valid_mask), valid_mask))

    gap_losses = []
    gap_maes = []
    for prefix, valid_mask in (
        ("on_policy", energy_main),
        ("synthetic", energy_synthetic),
        ("fixed", energy_fixed),
    ):
        pred = out[f"path_corrector_{prefix}_energy_gap_pred"]
        target = out[f"path_corrector_{prefix}_energy_gap_target"]
        gap_losses.append((scalar_loss(pred, target, valid_mask), valid_mask))
        gap_maes.append((scalar_mae(pred, target, valid_mask), valid_mask))

    slope_losses = []
    slope_correct = zero
    slope_count = zero.detach()
    for prefix, valid_mask in (
        ("on_policy", energy_main),
        ("synthetic", energy_synthetic),
    ):
        logits = out[f"path_corrector_{prefix}_slope_logits"]
        target = out[f"path_corrector_{prefix}_slope_target"].to(
            device=logits.device,
            dtype=torch.long,
        )
        valid = valid_mask.to(device=logits.device, dtype=torch.float32)
        values = F.cross_entropy(logits.float(), target, reduction="none")
        value = (values * valid).sum() / valid.sum().clamp_min(1.0)
        slope_losses.append((value, valid_mask))
        slope_correct = slope_correct + (
            (logits.argmax(dim=-1) == target).to(dtype=torch.float32) * valid
        ).sum()
        slope_count = slope_count + valid.sum()

    def tangent_basis_cosine_loss(prefix: str, valid_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        prediction = out[f"path_corrector_{prefix}_tangent_basis_unit"].float()
        target = out[f"path_corrector_{prefix}_tangent_basis_target"].to(
            device=prediction.device,
            dtype=torch.float32,
        )
        pair_valid = mask.to(device=prediction.device, dtype=torch.float32)
        dot = (prediction * target * pair_valid).sum(dim=(1, 2))
        pred_norm = torch.sqrt(
            (prediction.square() * pair_valid).sum(dim=(1, 2)).clamp_min(1.0e-12)
        )
        target_norm = torch.sqrt(
            (target.square() * pair_valid).sum(dim=(1, 2)).clamp_min(1.0e-12)
        )
        cosine = (dot / (pred_norm * target_norm).clamp_min(1.0e-8)).clamp(-1.0, 1.0)
        valid = valid_mask.to(device=prediction.device, dtype=prediction.dtype)
        loss = ((1.0 - cosine) * valid).sum() / valid.sum().clamp_min(1.0)
        metric = (cosine * valid).sum() / valid.sum().clamp_min(1.0)
        return loss, metric

    basis_main_loss, basis_main_cos = tangent_basis_cosine_loss(
        "on_policy", basis_main
    )
    basis_synthetic_loss, basis_synthetic_cos = tangent_basis_cosine_loss(
        "synthetic", basis_synthetic
    )
    amplitude_losses = []
    amplitude_maes = []
    for prefix, valid_mask in (
        ("on_policy", amplitude_main),
        ("synthetic", amplitude_synthetic),
        ("fixed", amplitude_fixed),
    ):
        pred = out[f"path_corrector_{prefix}_tangent_amplitude_pred"]
        target = out[f"path_corrector_{prefix}_tangent_amplitude_target"]
        amplitude_losses.append((scalar_loss(pred, target, valid_mask), valid_mask))
        amplitude_maes.append((scalar_mae(pred, target, valid_mask), valid_mask))

    sharpness_loss = scalar_loss(
        out["path_corrector_on_policy_peak_sharpness_pred"],
        out["path_corrector_on_policy_peak_sharpness_target"],
        sharpness_mask,
    )
    confidence_loss = scalar_loss(
        out["path_corrector_on_policy_profile_confidence_pred"],
        out["path_corrector_on_policy_profile_confidence_target"],
        confidence_mask,
    )
    gate = out.get("path_corrector_gate")
    gate_regularization_target = float(
        cfg.get("path_corrector_gate_regularization_target", 0.0) or 0.0
    )
    if not math.isfinite(gate_regularization_target):
        raise ValueError(
            "path_corrector_gate_regularization_target must be finite"
        )
    gate_regularization = (
        (gate - gate_regularization_target).square().mean()
        if torch.is_tensor(gate)
        else zero
    )
    basis_loss = averaged_available(
        [(basis_main_loss, basis_main), (basis_synthetic_loss, basis_synthetic)]
    )
    basis_cosine = averaged_available(
        [(basis_main_cos, basis_main), (basis_synthetic_cos, basis_synthetic)]
    )
    result.update(
        {
            "loss_path_corrector_signed_progress": averaged_available(progress_losses),
            "loss_path_corrector_peak_distance": averaged_available(distance_losses),
            "loss_path_corrector_energy_gap": averaged_available(gap_losses),
            "loss_path_corrector_energy_slope": averaged_available(slope_losses),
            "loss_path_corrector_peak_sharpness": sharpness_loss,
            "loss_path_corrector_profile_confidence": confidence_loss,
            "loss_path_corrector_tangent_basis": basis_loss,
            "loss_path_corrector_tangent_amplitude": averaged_available(
                amplitude_losses
            ),
            "loss_path_corrector_gate_regularization": gate_regularization,
            "path_corrector_signed_progress_mae": averaged_available(
                progress_maes
            ).detach(),
            "path_corrector_peak_distance_mae": averaged_available(
                distance_maes
            ).detach(),
            "path_corrector_energy_gap_mae": averaged_available(gap_maes).detach(),
            "path_corrector_energy_slope_accuracy": (
                slope_correct / slope_count.clamp_min(1.0)
            ).detach(),
            "path_corrector_peak_sharpness_mae": scalar_mae(
                out["path_corrector_on_policy_peak_sharpness_pred"],
                out["path_corrector_on_policy_peak_sharpness_target"],
                sharpness_mask,
            ).detach(),
            "path_corrector_profile_confidence_mae": scalar_mae(
                out["path_corrector_on_policy_profile_confidence_pred"],
                out["path_corrector_on_policy_profile_confidence_target"],
                confidence_mask,
            ).detach(),
            "path_corrector_tangent_basis_cosine": basis_cosine.detach(),
            "path_corrector_tangent_amplitude_mae": averaged_available(
                amplitude_maes
            ).detach(),
            "path_corrector_energy_segment_fraction": (
                energy_main.to(dtype=reference.dtype).mean()
            ).detach(),
            "path_corrector_energy_profile_fraction": (
                out["path_corrector_on_policy_energy_profile_mask"]
                .to(dtype=reference.dtype)
                .mean()
            ).detach(),
        }
    )
    return result


def masked_distance_gram_matrix(
    distance_A: torch.Tensor,
    atom_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Double-center squared distances in fp32 with padding excluded.

    This is the coordinate Gram matrix ``-0.5 J D^2 J`` without an eigendecomposition.
    It is invariant to rigid transforms and reflection, matching the formal
    reflected-RMSD objective while retaining stable gradients to distances.
    """

    if distance_A.ndim != 3 or distance_A.shape[1] != distance_A.shape[2]:
        raise ValueError("distance_A must have shape [B,N,N]")
    if atom_mask.shape != distance_A.shape[:2]:
        raise ValueError("atom_mask must have shape [B,N]")
    valid_atom = atom_mask.to(device=distance_A.device, dtype=torch.bool)
    valid_pair = valid_atom[:, :, None] & valid_atom[:, None, :]
    values = torch.nan_to_num(
        distance_A.float(),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    ).square()
    weight = valid_pair.to(dtype=values.dtype)
    atom_count = valid_atom.sum(dim=1).to(dtype=values.dtype).clamp_min(1.0)
    row_mean = (values * weight).sum(dim=2) / atom_count[:, None]
    col_mean = (values * weight).sum(dim=1) / atom_count[:, None]
    grand_mean = (values * weight).sum(dim=(1, 2)) / atom_count.square()
    gram = -0.5 * (
        values
        - row_mean[:, :, None]
        - col_mean[:, None, :]
        + grand_mean[:, None, None]
    )
    return gram * weight, valid_pair


def compute_path_corrector_gram_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    *,
    distance_scale: float,
    sample_weights: torch.Tensor | None,
    max_distance_A: float = 40.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalized target-Gram loss for the corrected absolute TS distance.

    The per-molecule value is normalized by target Gram energy, clamped for
    robustness, then receives the existing geometry/path sample weight once.
    No MDS/eigendecomposition is used in the training graph.
    """

    prediction = out["T_hat_0"]
    target = batch["D_TS"].to(device=prediction.device)
    atom_mask = batch["R_atom_mask"].to(device=prediction.device)
    pred_A = (prediction.float() * float(distance_scale)).clamp(
        0.0,
        float(max_distance_A),
    )
    target_A = target.float() * float(distance_scale)
    pred_gram, valid_pair = masked_distance_gram_matrix(pred_A, atom_mask)
    target_gram, target_valid = masked_distance_gram_matrix(target_A, atom_mask)
    finite_target = torch.isfinite(target_A)
    valid_pair = valid_pair & target_valid & finite_target
    weight = valid_pair.to(dtype=pred_gram.dtype)
    pair_count = weight.sum(dim=(1, 2)).clamp_min(1.0)
    numerator = ((pred_gram - target_gram).square() * weight).sum(
        dim=(1, 2)
    ) / pair_count
    denominator = (
        (target_gram.square() * weight).sum(dim=(1, 2)) / pair_count
    ).clamp_min(1.0).detach()
    per_molecule = (numerator / denominator).clamp_max(10.0)
    row_valid = valid_pair.flatten(1).any(dim=1).to(dtype=per_molecule.dtype)
    if sample_weights is not None:
        row_valid = row_valid * sample_weights.to(
            device=per_molecule.device,
            dtype=per_molecule.dtype,
        ).reshape(-1).clamp_min(0.0)
    loss = (per_molecule * row_valid).sum() / row_valid.sum().clamp_min(1.0)
    return loss, per_molecule.detach().mean()


def compute_ts_training_losses(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    cfg: dict[str, Any] | None,
    *,
    distance_scale: float,
    rec_weight: float,
) -> dict[str, torch.Tensor]:
    cfg = cfg or {}
    debug_trace = bool(cfg.get("debug_ts_loss_trace", False))

    def _trace(label: str) -> None:
        if not debug_trace:
            return
        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        print(f"[rank {rank}] ts_loss_trace: {label}", flush=True)

    _trace("start")
    mask = make_offdiag_mask(batch["R_atom_mask"])
    if "has_ts" in batch:
        has_ts = batch["has_ts"].to(device=mask.device).bool()
        mask = mask & has_ts.view(-1, 1, 1)
    geometry_row_valid, rmcd_geometry_multiplier = _rmcd_geometry_row_controls(
        batch,
        batch["D_TS"],
        cfg,
    )
    mask = mask & geometry_row_valid.view(-1, 1, 1)
    per_molecule = bool(cfg.get("per_molecule", False))
    sample_weights = batch.get("tier_loss_weight")
    if sample_weights is not None and not bool(cfg.get("use_tier_loss_weights", True)):
        sample_weights = None
    if (
        sample_weights is not None
        and bool(cfg.get("use_ts_geometry_quality_weights", False))
    ):
        raise ValueError(
            "ZymPro-memres-attenbond path-quality weights must be applied "
            "exactly once; disable legacy tier_loss_weight multiplication"
        )
    if sample_weights is not None and "has_ts" in batch:
        sample_weights = sample_weights.to(device=mask.device) * batch["has_ts"].to(device=mask.device, dtype=sample_weights.dtype)
    sample_weights = _combine_sample_weights(sample_weights, rmcd_geometry_multiplier)
    diffusion_mask = mask
    diffusion_sample_weights = sample_weights
    ts_diffusion_positive_only = bool(
        cfg.get("ts_geometry_positive_only", cfg.get("ts_diffusion_positive_only", False))
    )
    diffusion_positive_fraction = mask.to(dtype=batch["D_TS"].dtype).sum() * 0.0
    if "ts_contrastive_is_positive" in batch:
        positive_rows = batch["ts_contrastive_is_positive"].to(device=mask.device).bool()
        diffusion_positive_fraction = positive_rows.to(dtype=batch["D_TS"].dtype).mean()
        if ts_diffusion_positive_only:
            positive_multiplier = positive_rows.to(device=mask.device, dtype=batch["D_TS"].dtype)
            diffusion_mask = mask & positive_rows.view(-1, 1, 1)
            diffusion_sample_weights = _combine_sample_weights(sample_weights, positive_multiplier)
    else:
        diffusion_positive_fraction = mask.to(dtype=batch["D_TS"].dtype).new_tensor(1.0)
    diffusion_mask, component_pair_weights, inter_component_mask = ts_geometry_pair_mask_and_weights(
        batch,
        diffusion_mask,
        cfg,
    )
    ddpm_source_multiplier = _source_loss_multiplier(
        batch,
        cfg,
        "ddpm",
        device=mask.device,
        dtype=batch["D_TS"].dtype,
        size=batch["D_TS"].shape[0],
    )
    rec_source_multiplier = _source_loss_multiplier(
        batch,
        cfg,
        "rec",
        device=mask.device,
        dtype=batch["D_TS"].dtype,
        size=batch["D_TS"].shape[0],
    )
    delta_source_multiplier = _source_loss_multiplier(
        batch,
        cfg,
        "delta",
        device=mask.device,
        dtype=batch["D_TS"].dtype,
        size=batch["D_TS"].shape[0],
    )
    lddt_source_multiplier = _source_loss_multiplier(
        batch,
        cfg,
        "lddt",
        device=mask.device,
        dtype=batch["D_TS"].dtype,
        size=batch["D_TS"].shape[0],
    )
    quality_source_multiplier = _source_loss_multiplier(
        batch,
        cfg,
        "quality",
        device=mask.device,
        dtype=batch["D_TS"].dtype,
        size=batch["D_TS"].shape[0],
    )
    coord_source_multiplier = _source_loss_multiplier(
        batch,
        cfg,
        "coord",
        device=mask.device,
        dtype=batch["D_TS"].dtype,
        size=batch["D_TS"].shape[0],
    )
    cutoff_source_multiplier = _source_loss_multiplier(
        batch,
        cfg,
        "cutoff",
        device=mask.device,
        dtype=batch["D_TS"].dtype,
        size=batch["D_TS"].shape[0],
    )
    rc_source_multiplier = _source_loss_multiplier(
        batch,
        cfg,
        "rc",
        device=mask.device,
        dtype=batch["D_TS"].dtype,
        size=batch["D_TS"].shape[0],
    )
    rec_sample_weights = _combine_sample_weights(diffusion_sample_weights, rec_source_multiplier)
    delta_sample_weights = _combine_sample_weights(diffusion_sample_weights, delta_source_multiplier)
    lddt_sample_weights = _combine_sample_weights(diffusion_sample_weights, lddt_source_multiplier)
    quality_sample_weights = _combine_sample_weights(diffusion_sample_weights, quality_source_multiplier)
    coord_sample_weights = _combine_sample_weights(diffusion_sample_weights, coord_source_multiplier)
    cutoff_sample_weights = _combine_sample_weights(diffusion_sample_weights, cutoff_source_multiplier)
    rc_sample_weights = _combine_sample_weights(diffusion_sample_weights, rc_source_multiplier)
    is_flow_matching = "flow_velocity_hat" in out
    min_snr_weight = None
    min_snr_weight_mean = batch["D_TS"].sum() * 0.0
    if not is_flow_matching and bool(cfg.get("use_min_snr_weight", False)) and "alpha_bar_t" in out:
        gamma = float(cfg.get("min_snr_gamma", 5.0))
        ab = out["alpha_bar_t"].to(device=batch["D_TS"].device, dtype=batch["D_TS"].dtype).clamp(1.0e-8, 1.0 - 1.0e-8)
        snr = ab / (1.0 - ab)
        min_snr_weight = torch.minimum(snr, snr.new_full(snr.shape, gamma)) / snr.clamp_min(1.0e-8)
        min_snr_weight_mean = min_snr_weight.mean()
    ddpm_sample_weights = _combine_sample_weights(diffusion_sample_weights, ddpm_source_multiplier)
    if min_snr_weight is not None:
        ddpm_sample_weights = min_snr_weight if ddpm_sample_weights is None else ddpm_sample_weights.to(min_snr_weight.device) * min_snr_weight

    pair_weights = build_pair_loss_weights(batch, diffusion_mask, cfg, distance_scale=distance_scale)
    if component_pair_weights is not None:
        pair_weights = pair_weights * component_pair_weights.to(device=pair_weights.device, dtype=pair_weights.dtype)
    process_pair_weights = pair_weights if is_flow_matching else component_pair_weights
    process_values = (
        flow_matching_loss_values(out["eps_hat_T"], out["eps_T"], cfg)
        if is_flow_matching
        else (out["eps_hat_T"] - out["eps_T"]).pow(2)
    )
    loss_process = reduce_pair_loss(
        process_values,
        diffusion_mask,
        weights=process_pair_weights,
        per_molecule=bool(cfg.get("ddpm_per_molecule", per_molecule)),
        sample_weights=ddpm_sample_weights,
    )
    zero_process_loss = loss_process * 0.0
    loss_flow_matching = loss_process if is_flow_matching else zero_process_loss
    loss_ddpm = zero_process_loss if is_flow_matching else loss_process
    _trace("ddpm_done")

    rec_values = reconstruction_loss_values(out["T_hat_0"], batch["D_TS"], cfg, distance_scale=distance_scale)
    loss_rec = reduce_pair_loss(
        rec_values,
        diffusion_mask,
        pair_weights,
        per_molecule=bool(cfg.get("rec_per_molecule", per_molecule)),
        sample_weights=rec_sample_weights,
    )
    loss_delta = rec_values.sum() * 0.0
    if "delta_hat_0" in out and "delta_true" in out:
        delta_values = (out["delta_hat_0"] - out["delta_true"]).pow(2)
        loss_delta = reduce_pair_loss(
            delta_values,
            diffusion_mask,
            pair_weights,
            per_molecule=bool(cfg.get("delta_per_molecule", cfg.get("rec_per_molecule", per_molecule))),
            sample_weights=delta_sample_weights,
        )
    _trace("rec_delta_done")

    loss_lddt = smooth_lddt_loss(
        out["T_hat_0"],
        batch["D_TS"],
        diffusion_mask,
        cfg,
        distance_scale=distance_scale,
        weights=component_pair_weights,
        sample_weights=lddt_sample_weights,
        per_molecule=bool(cfg.get("lddt_per_molecule", per_molecule)),
    )
    _trace("lddt_done")
    loss_quality = rec_values.sum() * 0.0
    quality_pred_mean = rec_values.sum() * 0.0
    quality_target_mean = rec_values.sum() * 0.0
    if "quality_pred" in out:
        quality_target = smooth_lddt_score_per_sample(
            out["T_hat_0"],
            batch["D_TS"],
            diffusion_mask,
            cfg,
            distance_scale=distance_scale,
            weights=component_pair_weights,
        ).detach()
        quality_pred = out["quality_pred"].to(dtype=quality_target.dtype)
        quality_values = (quality_pred - quality_target).pow(2)
        if quality_sample_weights is not None:
            sw = quality_sample_weights.to(device=quality_values.device, dtype=quality_values.dtype).clamp_min(0.0)
            loss_quality = (quality_values * sw).sum() / sw.sum().clamp_min(1.0)
        else:
            loss_quality = quality_values.mean()
        quality_pred_mean = quality_pred.mean()
        quality_target_mean = quality_target.mean()
    _trace("quality_done")

    loss_enzyme_condition_aux = rec_values.sum() * 0.0
    enzyme_condition_aux_acc = rec_values.sum() * 0.0
    has_enzyme_raw = batch.get("has_enzyme")
    enzyme_mask_raw = batch.get("E_pocket_mask")
    if torch.is_tensor(has_enzyme_raw):
        has_enzyme = has_enzyme_raw.to(device=rec_values.device).bool()
        has_enzyme_rate = has_enzyme.to(dtype=rec_values.dtype).mean()
    elif torch.is_tensor(enzyme_mask_raw):
        has_enzyme = enzyme_mask_raw.to(device=rec_values.device).bool().any(dim=1)
        has_enzyme_rate = has_enzyme.to(dtype=rec_values.dtype).mean()
    else:
        has_enzyme = None
        has_enzyme_rate = rec_values.sum() * 0.0
    if "enzyme_condition_logits" in out and "enzyme_label_hash" in batch:
        logits = out["enzyme_condition_logits"]
        if has_enzyme is None:
            has_enzyme = torch.ones((logits.shape[0],), device=logits.device, dtype=torch.bool)
        else:
            has_enzyme = has_enzyme.to(device=logits.device)
        if bool(has_enzyme.any()):
            target = batch["enzyme_label_hash"].to(device=logits.device).long().remainder(int(logits.shape[-1]))
            valid_logits = logits[has_enzyme].float()
            valid_target = target[has_enzyme]
            loss_enzyme_condition_aux = F.cross_entropy(valid_logits, valid_target).to(dtype=rec_values.dtype)
            enzyme_condition_aux_acc = (
                valid_logits.detach().argmax(dim=-1).eq(valid_target).to(dtype=rec_values.dtype).mean()
            )

    loss_coord, coord_rmse_A = coordinate_residual_loss(out, batch, sample_weights=coord_sample_weights)
    _trace("coord_done")

    cutoff_loss = rec_values.sum() * 0.0
    cutoff_count = diffusion_mask.to(dtype=rec_values.dtype).sum() * 0.0
    cutoff_a = cfg.get("rec_distance_cutoff_A", cfg.get("distance_cutoff_A"))
    if cutoff_a is not None:
        cutoff = float(cutoff_a) / float(distance_scale)
        source = str(cfg.get("rec_distance_cutoff_source", "target")).lower()
        ref = batch["D_R"] if source == "reactant" and "D_R" in batch else batch["D_TS"]
        cutoff_mask = diffusion_mask & (ref <= cutoff)
        cutoff_count = cutoff_mask.to(dtype=rec_values.dtype).sum()
        cutoff_loss = reduce_pair_loss(
            rec_values,
            cutoff_mask,
            pair_weights,
            per_molecule=bool(cfg.get("rec_per_molecule", per_molecule)),
            sample_weights=cutoff_sample_weights,
        )
    _trace("cutoff_done")

    inactive_anchor_loss = rec_values.sum() * 0.0
    inactive_anchor_pair_count = rec_values.sum() * 0.0
    inactive_anchor_pred_abs_delta_a = rec_values.sum() * 0.0
    inactive_anchor_true_abs_delta_a = rec_values.sum() * 0.0
    if float(cfg.get("lambda_ts_inactive_anchor", 0.0) or 0.0) > 0.0 and "D_R" in batch:
        delta_max_a = float(cfg.get("ts_inactive_anchor_delta_max_A", 0.2) or 0.2)
        true_abs_delta_a = (batch["D_TS"] - batch["D_R"]).abs() * float(distance_scale)
        inactive_mask = diffusion_mask & (true_abs_delta_a <= delta_max_a)
        if bool(cfg.get("ts_inactive_anchor_exclude_rc", True)) and "RC_atom_mask" in batch:
            rc = batch["RC_atom_mask"].to(device=diffusion_mask.device).bool()
            inactive_mask = inactive_mask & ~(rc[:, :, None] | rc[:, None, :])
        if bool(cfg.get("ts_inactive_anchor_exclude_edit_pairs", True)) and (
            "R_bond_type_matrix" in batch and "P_bond_type_matrix" in batch
        ):
            r_bond = batch["R_bond_type_matrix"].to(device=diffusion_mask.device).long()
            p_bond = batch["P_bond_type_matrix"].to(device=diffusion_mask.device).long()
            edit_pair = ((r_bond <= 0) & (p_bond > 0)) | ((r_bond > 0) & (p_bond <= 0)) | (
                (r_bond > 0) & (p_bond > 0) & (p_bond != r_bond)
            )
            inactive_mask = inactive_mask & ~edit_pair
        anchor_values = (out["T_hat_0"] - batch["D_R"]).pow(2)
        inactive_anchor_loss = reduce_pair_loss(
            anchor_values,
            inactive_mask,
            weights=component_pair_weights,
            per_molecule=bool(cfg.get("inactive_anchor_per_molecule", per_molecule)),
            sample_weights=diffusion_sample_weights,
        )
        inactive_anchor_pair_count = inactive_mask.to(dtype=rec_values.dtype).sum().detach()
        inactive_anchor_pred_abs_delta_a = _pair_mean(
            (out["T_hat_0"] - batch["D_R"]).abs() * float(distance_scale),
            inactive_mask,
            sample_weights=diffusion_sample_weights,
            per_molecule=per_molecule,
        )
        inactive_anchor_true_abs_delta_a = _pair_mean(
            true_abs_delta_a,
            inactive_mask,
            sample_weights=diffusion_sample_weights,
            per_molecule=per_molecule,
        )
    _trace("inactive_anchor_done")

    loss_rc_bce = rec_values.sum() * 0.0
    rc_acc = rec_values.sum() * 0.0
    rc_positive_rate = rec_values.sum() * 0.0
    if "rc_logits" in out and "RC_atom_mask" in batch:
        atom_mask = batch["R_atom_mask"].bool()
        target = batch["RC_atom_mask"].to(device=out["rc_logits"].device).to(dtype=out["rc_logits"].dtype)
        logits = out["rc_logits"]
        bce_values = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        atom_weight = atom_mask.to(dtype=logits.dtype)
        if rc_sample_weights is not None:
            atom_weight = atom_weight * rc_sample_weights.to(device=logits.device, dtype=logits.dtype).clamp_min(0.0).view(-1, 1)
        denom = atom_weight.sum().clamp_min(1.0)
        loss_rc_bce = (bce_values * atom_weight).sum() / denom
        pred = logits.sigmoid() >= 0.5
        rc_acc = ((pred == target.bool()) & atom_mask).to(dtype=logits.dtype).sum() / denom
        rc_positive_rate = (target * atom_weight).sum() / denom
    _trace("rc_done")

    lambda_path_gram = float(
        cfg.get("lambda_path_corrector_gram", 0.0) or 0.0
    )
    if lambda_path_gram > 0.0:
        loss_path_gram, path_gram_error = compute_path_corrector_gram_loss(
            out,
            batch,
            distance_scale=distance_scale,
            sample_weights=diffusion_sample_weights,
            max_distance_A=float(cfg.get("max_ts_distance_A", 40.0) or 40.0),
        )
    else:
        loss_path_gram = rec_values.sum() * 0.0
        path_gram_error = loss_path_gram.detach()

    valid = diffusion_mask.to(dtype=pair_weights.dtype)
    weight_sum = pair_weights.sum()
    valid_sum = valid.sum().clamp_min(1.0)
    lambda_ddpm = float(cfg.get("lambda_ts_ddpm", 1.0))
    lambda_flow_matching = float(cfg.get("lambda_ts_flow_matching", cfg.get("lambda_flow_matching", 1.0)))
    lambda_cutoff = float(cfg.get("lambda_ts_rec_cutoff", cfg.get("lambda_rec_cutoff", 0.0)) or 0.0)
    lambda_inactive_anchor = float(cfg.get("lambda_ts_inactive_anchor", 0.0) or 0.0)
    lambda_rc = float(cfg.get("lambda_rc", cfg.get("lambda_reaction_center", 0.0)) or 0.0)
    lambda_delta = float(cfg.get("lambda_delta", cfg.get("lambda_ts_delta", 0.0)) or 0.0)
    lambda_lddt = float(cfg.get("lambda_lddt", 0.0) or 0.0)
    lambda_quality = float(cfg.get("lambda_quality", 0.0) or 0.0)
    lambda_coord = float(cfg.get("lambda_coord", 0.0) or 0.0)
    lambda_feasibility_bce = float(cfg.get("lambda_ts_feasibility_bce", 0.0) or 0.0)
    lambda_contrastive = float(cfg.get("lambda_ts_contrastive", 0.0) or 0.0)
    lambda_negative_copy = float(cfg.get("lambda_ts_negative_copy", 0.0) or 0.0)
    lambda_reaction_mode_ce = float(cfg.get("lambda_reaction_mode_ce", 0.0) or 0.0)
    lambda_reaction_mode_consistency = float(cfg.get("lambda_reaction_mode_consistency", 0.0) or 0.0)
    lambda_reaction_mode_anchor = float(cfg.get("lambda_reaction_mode_anchor", 0.0) or 0.0)
    lambda_one_shot_bond_ce = float(
        cfg.get("lambda_one_shot_bond_ce", 0.0) or 0.0
    )
    lambda_path_return = float(
        cfg.get("lambda_path_corrector_return", 0.0) or 0.0
    )
    lambda_path_tangent = float(
        cfg.get("lambda_path_corrector_tangent", 0.0) or 0.0
    )
    lambda_path_synthetic_return = float(
        cfg.get("lambda_path_corrector_synthetic_return", 0.0) or 0.0
    )
    lambda_path_synthetic_tangent = float(
        cfg.get("lambda_path_corrector_synthetic_tangent", 0.0) or 0.0
    )
    lambda_path_fixed = float(
        cfg.get("lambda_path_corrector_fixed_point", 0.0) or 0.0
    )
    lambda_path_progress = float(
        cfg.get("lambda_path_corrector_signed_progress", 0.0) or 0.0
    )
    lambda_path_peak_distance = float(
        cfg.get("lambda_path_corrector_peak_distance", 0.0) or 0.0
    )
    lambda_path_energy_gap = float(
        cfg.get("lambda_path_corrector_energy_gap", 0.0) or 0.0
    )
    lambda_path_energy_slope = float(
        cfg.get("lambda_path_corrector_energy_slope", 0.0) or 0.0
    )
    lambda_path_peak_sharpness = float(
        cfg.get("lambda_path_corrector_peak_sharpness", 0.0) or 0.0
    )
    lambda_path_profile_confidence = float(
        cfg.get("lambda_path_corrector_profile_confidence", 0.0) or 0.0
    )
    lambda_path_tangent_basis = float(
        cfg.get("lambda_path_corrector_tangent_basis", 0.0) or 0.0
    )
    lambda_path_tangent_amplitude = float(
        cfg.get("lambda_path_corrector_tangent_amplitude", 0.0) or 0.0
    )
    lambda_path_gate_regularization = float(
        cfg.get("lambda_path_corrector_gate_regularization", 0.0) or 0.0
    )
    lambda_enzyme_condition_aux = float(
        cfg.get("lambda_enzyme_condition_aux", cfg.get("lambda_enzyme_aux", 0.0)) or 0.0
    )
    _trace("feasibility_bce_start")
    feasibility_bce = compute_ts_feasibility_bce_loss(out, batch, cfg)
    _trace("feasibility_bce_done")
    _trace("contrastive_start")
    contrastive = compute_ts_contrastive_loss(out, batch, cfg, mask, distance_scale=distance_scale)
    _trace("contrastive_done")
    if lambda_negative_copy > 0.0:
        _trace("negative_copy_start")
        negative_copy = compute_ts_negative_copy_loss(
            out,
            batch,
            cfg,
            mask,
            distance_scale=distance_scale,
            sample_weights=sample_weights,
        )
        _trace("negative_copy_done")
    else:
        _trace("negative_copy_skipped")
        zero_negative_copy = rec_values.sum() * 0.0
        negative_copy = {
            "loss_ts_negative_copy": zero_negative_copy,
            "ts_negative_copy_rmse_A": zero_negative_copy.detach(),
            "ts_negative_copy_mean_abs_delta_pred_A": zero_negative_copy.detach(),
        }
    rmcd = compute_rmcd_losses(
        out,
        batch,
        cfg,
        geometry_row_valid=geometry_row_valid,
        geometry_sample_weights=sample_weights,
    )
    one_shot_bond = compute_one_shot_bond_losses(out)
    path_corrector = compute_path_corrector_losses(out, cfg)
    total = (
        lambda_flow_matching * loss_flow_matching
        + lambda_ddpm * loss_ddpm
        + float(rec_weight) * loss_rec
        + lambda_delta * loss_delta
        + lambda_lddt * loss_lddt
        + lambda_quality * loss_quality
        + lambda_coord * loss_coord
        + lambda_feasibility_bce * feasibility_bce["loss_ts_feasibility_bce"]
        + lambda_enzyme_condition_aux * loss_enzyme_condition_aux
        + lambda_cutoff * cutoff_loss
        + lambda_inactive_anchor * inactive_anchor_loss
        + lambda_rc * loss_rc_bce
        + lambda_reaction_mode_ce * rmcd["loss_mode_total"]
        + lambda_reaction_mode_consistency * rmcd["loss_reaction_mode_consistency"]
        + lambda_reaction_mode_anchor * rmcd["loss_reaction_mode_anchor"]
        + lambda_one_shot_bond_ce
        * one_shot_bond["loss_one_shot_bond_ce"]
        + lambda_path_return * path_corrector["loss_path_corrector_return"]
        + lambda_path_tangent * path_corrector["loss_path_corrector_tangent"]
        + lambda_path_synthetic_return
        * path_corrector["loss_path_corrector_synthetic_return"]
        + lambda_path_synthetic_tangent
        * path_corrector["loss_path_corrector_synthetic_tangent"]
        + lambda_path_fixed * path_corrector["loss_path_corrector_fixed_point"]
        + lambda_path_progress
        * path_corrector["loss_path_corrector_signed_progress"]
        + lambda_path_peak_distance
        * path_corrector["loss_path_corrector_peak_distance"]
        + lambda_path_energy_gap
        * path_corrector["loss_path_corrector_energy_gap"]
        + lambda_path_energy_slope
        * path_corrector["loss_path_corrector_energy_slope"]
        + lambda_path_peak_sharpness
        * path_corrector["loss_path_corrector_peak_sharpness"]
        + lambda_path_profile_confidence
        * path_corrector["loss_path_corrector_profile_confidence"]
        + lambda_path_tangent_basis
        * path_corrector["loss_path_corrector_tangent_basis"]
        + lambda_path_tangent_amplitude
        * path_corrector["loss_path_corrector_tangent_amplitude"]
        + lambda_path_gate_regularization
        * path_corrector["loss_path_corrector_gate_regularization"]
        + lambda_path_gram * loss_path_gram
    )
    if bool(cfg.get("ts_contrastive_enabled", False)):
        total = total + lambda_contrastive * contrastive["loss_ts_contrastive"]
    if bool(cfg.get("ts_negative_copy_enabled", False)):
        total = total + lambda_negative_copy * negative_copy["loss_ts_negative_copy"]
    _trace("total_done")
    zero_metric = rec_values.sum() * 0.0
    local_dist_mae = zero_metric
    near_pair_mae = zero_metric
    reactant_copy_rmse_a = zero_metric
    model_minus_reactant_copy_rmse_a = zero_metric
    mean_abs_delta_true_a = zero_metric
    mean_abs_delta_pred_a = zero_metric
    rc_delta_mae_a = zero_metric
    nonrc_delta_mae_a = zero_metric
    formed_pair_mae_a = zero_metric
    broken_pair_mae_a = zero_metric
    order_pair_mae_a = zero_metric
    formed_pair_count = zero_metric
    broken_pair_count = zero_metric
    order_pair_count = zero_metric
    skip_train_aux_metrics = bool(cfg.get("ts_skip_train_aux_metrics", False))
    if skip_train_aux_metrics:
        _trace("train_aux_metrics_skipped")
    else:
        _trace("train_aux_metrics_start")
        diff_a = (out["T_hat_0"] - batch["D_TS"]).abs() * float(distance_scale)
        local_cutoff_a = float(cfg.get("lddt_cutoff_A", 15.0))
        near_cutoff_a = float(cfg.get("near_pair_cutoff_A", cfg.get("rec_distance_cutoff_A", 8.0) or 8.0))
        local_dist_mae = _pair_mean(
            diff_a,
            diffusion_mask & (batch["D_TS"] * float(distance_scale) < local_cutoff_a),
            sample_weights=diffusion_sample_weights,
            per_molecule=per_molecule,
        )
        near_pair_mae = _pair_mean(
            diff_a,
            diffusion_mask & (batch["D_TS"] * float(distance_scale) < near_cutoff_a),
            sample_weights=diffusion_sample_weights,
            per_molecule=per_molecule,
        )
        d_r = batch.get("D_R")
        if d_r is not None:
            dr_values = (d_r - batch["D_TS"]).pow(2)
            dr_mse = reduce_pair_loss(
                dr_values,
                diffusion_mask,
                per_molecule=per_molecule,
                sample_weights=diffusion_sample_weights,
            )
            model_mse = reduce_pair_loss(
                (out["T_hat_0"] - batch["D_TS"]).pow(2),
                diffusion_mask,
                per_molecule=per_molecule,
                sample_weights=diffusion_sample_weights,
            )
            reactant_copy_rmse_a = dr_mse.clamp_min(0.0).sqrt() * float(distance_scale)
            model_rmse_a = model_mse.clamp_min(0.0).sqrt() * float(distance_scale)
            model_minus_reactant_copy_rmse_a = model_rmse_a - reactant_copy_rmse_a
            mean_abs_delta_true_a = _pair_mean(
                (batch["D_TS"] - d_r).abs() * float(distance_scale),
                diffusion_mask,
                sample_weights=diffusion_sample_weights,
                per_molecule=per_molecule,
            )
            mean_abs_delta_pred_a = _pair_mean(
                (out["T_hat_0"] - d_r).abs() * float(distance_scale),
                diffusion_mask,
                sample_weights=diffusion_sample_weights,
                per_molecule=per_molecule,
            )
            if "RC_atom_mask" in batch:
                rc = batch["RC_atom_mask"].to(device=mask.device).bool()
                rc_pair = diffusion_mask & (rc[:, :, None] | rc[:, None, :])
                rc_delta_mae_a = _pair_mean(diff_a, rc_pair, sample_weights=diffusion_sample_weights, per_molecule=per_molecule)
                nonrc_delta_mae_a = _pair_mean(
                    diff_a,
                    diffusion_mask & ~rc_pair,
                    sample_weights=diffusion_sample_weights,
                    per_molecule=per_molecule,
                )
            if "R_bond_type_matrix" in batch and "P_bond_type_matrix" in batch:
                r_bond = batch["R_bond_type_matrix"].to(device=mask.device).long()
                p_bond = batch["P_bond_type_matrix"].to(device=mask.device).long()
                formed_pair = diffusion_mask & (r_bond <= 0) & (p_bond > 0)
                broken_pair = diffusion_mask & (r_bond > 0) & (p_bond <= 0)
                order_pair = diffusion_mask & (r_bond > 0) & (p_bond > 0) & (p_bond != r_bond)
                formed_pair_mae_a = _pair_mean(diff_a, formed_pair, sample_weights=diffusion_sample_weights, per_molecule=per_molecule)
                broken_pair_mae_a = _pair_mean(diff_a, broken_pair, sample_weights=diffusion_sample_weights, per_molecule=per_molecule)
                order_pair_mae_a = _pair_mean(diff_a, order_pair, sample_weights=diffusion_sample_weights, per_molecule=per_molecule)
                formed_pair_count = formed_pair.to(dtype=rec_values.dtype).sum().detach()
                broken_pair_count = broken_pair.to(dtype=rec_values.dtype).sum().detach()
                order_pair_count = order_pair.to(dtype=rec_values.dtype).sum().detach()
        _trace("train_aux_metrics_done")
    if skip_train_aux_metrics:
        ts_diffusion_positive_only_used = zero_metric.detach() + float(1.0 if ts_diffusion_positive_only else 0.0)
        ts_diffusion_pair_count = zero_metric.detach()
        ts_total_pair_count = zero_metric.detach()
        pair_weight_mean = zero_metric
        pair_weight_max = zero_metric
    else:
        ts_diffusion_positive_only_used = rec_values.new_tensor(1.0 if ts_diffusion_positive_only else 0.0)
        ts_diffusion_pair_count = diffusion_mask.to(dtype=rec_values.dtype).sum().detach()
        ts_total_pair_count = mask.to(dtype=rec_values.dtype).sum().detach()
        pair_weight_mean = weight_sum / valid_sum
        pair_weight_max = pair_weights.max() if pair_weights.numel() else pair_weights.new_tensor(0.0)
    _trace("return_dict_ready")
    return {
        "loss": total,
        "loss_ts_flow_matching": loss_flow_matching,
        "loss_ts_ddpm": loss_ddpm,
        "loss_ts_rec": loss_rec,
        "loss_delta": loss_delta,
        "loss_lddt": loss_lddt,
        "loss_quality": loss_quality,
        "loss_ts_feasibility_bce": feasibility_bce["loss_ts_feasibility_bce"],
        "loss_enzyme_condition_aux": loss_enzyme_condition_aux,
        "enzyme_condition_aux_acc": enzyme_condition_aux_acc,
        "has_enzyme_rate": has_enzyme_rate,
        "loss_coord": loss_coord,
        "loss_path_corrector_gram": loss_path_gram,
        "path_corrector_gram_error": path_gram_error,
        "loss_ts_rec_cutoff": cutoff_loss,
        "loss_ts_inactive_anchor": inactive_anchor_loss,
        "loss_rc_bce": loss_rc_bce,
        "loss_ts_contrastive": contrastive["loss_ts_contrastive"],
        "loss_ts_negative_copy": negative_copy["loss_ts_negative_copy"],
        "ts_contrastive_s_mean_pos": contrastive["ts_contrastive_s_mean_pos"],
        "ts_contrastive_s_mean_neg": contrastive["ts_contrastive_s_mean_neg"],
        "ts_contrastive_s_gap": contrastive["ts_contrastive_s_gap"],
        "ts_contrastive_margin_violation_rate": contrastive["ts_contrastive_margin_violation_rate"],
        "ts_contrastive_pair_count": contrastive["ts_contrastive_pair_count"],
        "ts_contrastive_pair_target_met": contrastive["ts_contrastive_pair_target_met"],
        "ts_feasibility_logit_mean_pos": feasibility_bce["ts_feasibility_logit_mean_pos"],
        "ts_feasibility_logit_mean_neg": feasibility_bce["ts_feasibility_logit_mean_neg"],
        "ts_feasibility_prob_mean_pos": feasibility_bce["ts_feasibility_prob_mean_pos"],
        "ts_feasibility_prob_mean_neg": feasibility_bce["ts_feasibility_prob_mean_neg"],
        "ts_feasibility_acc": feasibility_bce["ts_feasibility_acc"],
        "ts_negative_copy_rmse_A": negative_copy["ts_negative_copy_rmse_A"],
        "ts_negative_copy_mean_abs_delta_pred_A": negative_copy["ts_negative_copy_mean_abs_delta_pred_A"],
        "ts_diffusion_positive_only_used": ts_diffusion_positive_only_used,
        "ts_diffusion_positive_fraction": diffusion_positive_fraction.detach(),
        "ts_diffusion_pair_count": ts_diffusion_pair_count,
        "ts_total_pair_count": ts_total_pair_count,
        "rc_acc": rc_acc,
        "rc_positive_rate": rc_positive_rate,
        "cutoff_pair_count": cutoff_count,
        "inactive_anchor_pair_count": inactive_anchor_pair_count,
        "inactive_anchor_pred_abs_delta_A": inactive_anchor_pred_abs_delta_a,
        "inactive_anchor_true_abs_delta_A": inactive_anchor_true_abs_delta_a,
        "pair_weight_mean": pair_weight_mean,
        "pair_weight_max": pair_weight_max,
        "min_snr_weight_mean": min_snr_weight_mean,
        "local_dist_mae_A": local_dist_mae,
        "near_pair_mae_A": near_pair_mae,
        "coord_rmse_A": coord_rmse_A,
        "quality_pred_mean": quality_pred_mean,
        "quality_target_mean": quality_target_mean,
        "self_condition_rate": out.get("used_self_conditioning", rec_values.sum() * 0.0),
        "reactant_copy_rmse_A": reactant_copy_rmse_a,
        "model_minus_reactant_copy_rmse_A": model_minus_reactant_copy_rmse_a,
        "mean_abs_delta_true_A": mean_abs_delta_true_a,
        "mean_abs_delta_pred_A": mean_abs_delta_pred_a,
        "RC_delta_mae_A": rc_delta_mae_a,
        "nonRC_delta_mae_A": nonrc_delta_mae_a,
        "formed_pair_mae_A": formed_pair_mae_a,
        "broken_pair_mae_A": broken_pair_mae_a,
        "order_pair_mae_A": order_pair_mae_a,
        "formed_pair_count": formed_pair_count,
        "broken_pair_count": broken_pair_count,
        "order_pair_count": order_pair_count,
        **rmcd,
        **one_shot_bond,
        **path_corrector,
    }


def _safe_div(num: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
    return num / den.clamp_min(1.0)


def _masked_cross_entropy(logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    zero = logits.sum() * 0.0
    valid = valid.to(device=logits.device).bool()
    if not bool(valid.any()):
        return zero
    return F.cross_entropy(logits[valid].float(), target.to(device=logits.device).long()[valid], reduction="mean").to(
        dtype=logits.dtype
    )


def _masked_cross_entropy_weighted(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    weights: torch.Tensor | None,
) -> torch.Tensor:
    if weights is None:
        return _masked_cross_entropy(logits, target, valid)
    zero = logits.sum() * 0.0
    valid = valid.to(device=logits.device).bool()
    if not bool(valid.any()):
        return zero
    losses = F.cross_entropy(
        logits[valid].float(),
        target.to(device=logits.device).long()[valid],
        reduction="none",
    ).to(dtype=logits.dtype)
    w = weights.to(device=logits.device, dtype=logits.dtype)[valid].clamp_min(0.0)
    return (losses * w).sum() / w.sum().clamp_min(1.0)


def _masked_accuracy(logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    zero = logits.sum() * 0.0
    valid = valid.to(device=logits.device).bool()
    if not bool(valid.any()):
        return zero.detach()
    pred = logits.detach().argmax(dim=-1)
    correct = pred[valid].eq(target.to(device=logits.device).long()[valid])
    return correct.to(dtype=logits.dtype).mean()


def _remaining_same_action_target_sets(
    target: torch.Tensor,
    valid: torch.Tensor,
    prev_token: torch.Tensor,
    target_dim: int,
) -> torch.Tensor:
    target = target.long()
    valid = valid.bool()
    prev_token = prev_token.long()
    bsz, steps = target.shape
    out = torch.zeros((bsz, steps, int(target_dim)), device=target.device, dtype=torch.bool)
    for bidx in range(bsz):
        remaining: dict[int, torch.Tensor] = {}
        for step in range(steps - 1, -1, -1):
            if not bool(valid[bidx, step]):
                continue
            action_token = int(prev_token[bidx, step].item())
            if action_token not in remaining:
                remaining[action_token] = torch.zeros((int(target_dim),), device=target.device, dtype=torch.bool)
            tgt = int(target[bidx, step].clamp(0, int(target_dim) - 1).item())
            remaining[action_token][tgt] = True
            out[bidx, step] = remaining[action_token]
    return out


_ACTION_STAGE_BY_TOKEN = {
    int(FLAT_TOKEN_BOND): 10,
    int(FLAT_TOKEN_CHARGE): 20,
    int(FLAT_TOKEN_EXPLICIT_H): 30,
    int(FLAT_TOKEN_CHIRAL): 40,
    int(FLAT_TOKEN_STEREO): 50,
    int(FLAT_TOKEN_DROP): 60,
}


def _remaining_stage_action_target_sets(
    target_token: torch.Tensor,
    action_mask: torch.Tensor,
    target_dim: int,
) -> torch.Tensor:
    """Build legal action sets from the remaining gold edit set.

    Stages are strict (bond -> charge -> explicit H -> chiral -> stereo).
    Within the current minimal remaining stage, any still-unemitted action of
    that stage is legal. STOP is legal only when no non-STOP edit remains.
    """

    target_token = target_token.long()
    action_mask = action_mask.bool()
    bsz, steps = target_token.shape
    out = torch.zeros((bsz, steps, int(target_dim)), device=target_token.device, dtype=torch.bool)
    for bidx in range(bsz):
        remaining_actions: set[int] = set()
        for step in range(steps - 1, -1, -1):
            if not bool(action_mask[bidx, step]):
                continue
            token_id = int(target_token[bidx, step].item())
            if token_id != int(FLAT_TOKEN_STOP):
                remaining_actions.add(token_id)
            if remaining_actions:
                min_stage = min(_ACTION_STAGE_BY_TOKEN.get(action, 10**6) for action in remaining_actions)
                for action in remaining_actions:
                    if _ACTION_STAGE_BY_TOKEN.get(action, 10**6) == min_stage and 0 <= action < int(target_dim):
                        out[bidx, step, action] = True
            elif 0 <= int(FLAT_TOKEN_STOP) < int(target_dim):
                out[bidx, step, int(FLAT_TOKEN_STOP)] = True
    return out


def _remaining_same_action_value_target_sets(
    target: torch.Tensor,
    valid: torch.Tensor,
    value_action: torch.Tensor,
    target_dim: int,
) -> torch.Tensor:
    target = target.long()
    valid = valid.bool()
    value_action = value_action.long()
    bsz, steps = target.shape
    out = torch.zeros((bsz, steps, int(target_dim)), device=target.device, dtype=torch.bool)
    for bidx in range(bsz):
        remaining: dict[int, torch.Tensor] = {}
        for step in range(steps - 1, -1, -1):
            if not bool(valid[bidx, step]):
                continue
            action_id = int(value_action[bidx, step].item())
            if action_id not in remaining:
                remaining[action_id] = torch.zeros((int(target_dim),), device=target.device, dtype=torch.bool)
            tgt = int(target[bidx, step].clamp(0, int(target_dim) - 1).item())
            remaining[action_id][tgt] = True
            out[bidx, step] = remaining[action_id]
    return out


def _masked_set_cross_entropy_weighted(
    logits: torch.Tensor,
    target_sets: torch.Tensor,
    valid: torch.Tensor,
    weights: torch.Tensor | None,
) -> torch.Tensor:
    zero = logits.sum() * 0.0
    valid = valid.to(device=logits.device).bool()
    target_sets = target_sets.to(device=logits.device).bool()
    valid = valid & target_sets.any(dim=-1)
    if not bool(valid.any()):
        return zero
    log_probs = F.log_softmax(logits.float(), dim=-1)
    pos = log_probs.masked_fill(~target_sets, -1.0e9)
    losses = -torch.logsumexp(pos, dim=-1).to(dtype=logits.dtype)
    if weights is None:
        return losses[valid].mean()
    w = weights.to(device=logits.device, dtype=logits.dtype)[valid].clamp_min(0.0)
    return (losses[valid] * w).sum() / w.sum().clamp_min(1.0)


def _masked_set_accuracy(logits: torch.Tensor, target_sets: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    zero = logits.sum() * 0.0
    valid = valid.to(device=logits.device).bool()
    target_sets = target_sets.to(device=logits.device).bool()
    valid = valid & target_sets.any(dim=-1)
    if not bool(valid.any()):
        return zero.detach()
    pred = logits.detach().argmax(dim=-1)
    correct = target_sets.gather(-1, pred.unsqueeze(-1)).squeeze(-1) & valid
    return correct.to(dtype=logits.dtype)[valid].mean()


def _masked_zscore_last(values: torch.Tensor, mask: torch.Tensor, *, eps: float = 1.0e-6) -> torch.Tensor:
    mask = mask.to(device=values.device).bool()
    if mask.shape != values.shape:
        mask = torch.broadcast_to(mask, values.shape)
    work = values.float().masked_fill(~mask, 0.0)
    count = mask.sum(dim=-1, keepdim=True).clamp_min(1).to(dtype=work.dtype)
    mean = work.sum(dim=-1, keepdim=True) / count
    centered = (values.float() - mean).masked_fill(~mask, 0.0)
    var = (centered * centered).sum(dim=-1, keepdim=True) / count
    z = centered / torch.sqrt(var.clamp_min(float(eps) * float(eps)))
    return z.to(dtype=values.dtype).masked_fill(~mask, 0.0)


_COMPONENT_LOGIT_FUSION_MODES = {"component_zscore", "weighted_zscore", "zscore"}


def _component_fusion_enabled(value: Any) -> bool:
    return str(value or "raw_sum").lower() in _COMPONENT_LOGIT_FUSION_MODES


def _require_tensor(mapping: dict[str, torch.Tensor], key: str, *, context: str) -> torch.Tensor:
    value = mapping.get(key)
    if value is None:
        raise KeyError(f"{context} requires decoder output {key!r}")
    if not torch.is_tensor(value):
        raise TypeError(f"{context} requires tensor output {key!r}, got {type(value).__name__}")
    return value


def _mask_repeated_action_pairs(
    logits: torch.Tensor,
    *,
    target_pair: torch.Tensor,
    pair_mask: torch.Tensor,
    prev_token: torch.Tensor,
    strict_labels: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mask pairs that have already been emitted for the same action in this sample."""

    if logits.ndim != 3:
        raise ValueError(f"action-pair no-repeat expects [B,T,K] logits, got {tuple(logits.shape)}")
    bsz, steps, pair_dim = logits.shape
    masked = logits.clone()
    seen_bond = torch.zeros((bsz, pair_dim), device=logits.device, dtype=torch.bool)
    seen_stereo = torch.zeros((bsz, pair_dim), device=logits.device, dtype=torch.bool)
    blocked_count = logits.new_zeros(())
    violation_count = logits.new_zeros(())
    row_ids = torch.arange(bsz, device=logits.device)
    target = target_pair.to(device=logits.device).long().clamp(0, pair_dim - 1)
    valid = pair_mask.to(device=logits.device).bool()
    actions = prev_token.to(device=logits.device).long()
    for step in range(steps):
        step_valid = valid[:, step]
        if not bool(step_valid.any()):
            continue
        for action_token, seen in ((FLAT_TOKEN_BOND, seen_bond), (FLAT_TOKEN_STEREO, seen_stereo)):
            rows = step_valid & (actions[:, step] == int(action_token))
            if not bool(rows.any()):
                continue
            row_index = row_ids[rows]
            row_seen = seen[row_index]
            gold_pair = target[row_index, step]
            gold_blocked = row_seen.gather(1, gold_pair.view(-1, 1)).squeeze(1)
            if bool(gold_blocked.any()):
                violation_count = violation_count + gold_blocked.to(dtype=logits.dtype).sum()
                if strict_labels:
                    raise ValueError(
                        "product_ar_no_repeat_action_pair masked a gold label; "
                        "gold labels contain repeated (action,pair) entries"
                    )
            masked[row_index, step, :] = masked[row_index, step, :].masked_fill(row_seen, -1.0e9)
            blocked_count = blocked_count + row_seen.to(dtype=logits.dtype).sum()
            seen[row_index, gold_pair] = True
    return masked, blocked_count.detach(), violation_count.detach()


def _mask_repeated_action_atoms(
    logits: torch.Tensor,
    *,
    target_atom: torch.Tensor,
    atom_mask: torch.Tensor,
    prev_token: torch.Tensor,
    strict_labels: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mask atoms that have already been emitted for the same atom-level action."""

    if logits.ndim != 3:
        raise ValueError(f"action-atom no-repeat expects [B,T,N] logits, got {tuple(logits.shape)}")
    bsz, steps, num_atoms = logits.shape
    masked = logits.clone()
    seen_by_action = {
        int(FLAT_TOKEN_CHARGE): torch.zeros((bsz, num_atoms), device=logits.device, dtype=torch.bool),
        int(FLAT_TOKEN_CHIRAL): torch.zeros((bsz, num_atoms), device=logits.device, dtype=torch.bool),
        int(FLAT_TOKEN_DROP): torch.zeros((bsz, num_atoms), device=logits.device, dtype=torch.bool),
        int(FLAT_TOKEN_EXPLICIT_H): torch.zeros((bsz, num_atoms), device=logits.device, dtype=torch.bool),
    }
    blocked_count = logits.new_zeros(())
    violation_count = logits.new_zeros(())
    row_ids = torch.arange(bsz, device=logits.device)
    target = target_atom.to(device=logits.device).long().clamp(0, num_atoms - 1)
    valid = atom_mask.to(device=logits.device).bool()
    actions = prev_token.to(device=logits.device).long()
    for step in range(steps):
        step_valid = valid[:, step]
        if not bool(step_valid.any()):
            continue
        for action_token, seen in seen_by_action.items():
            rows = step_valid & (actions[:, step] == int(action_token))
            if not bool(rows.any()):
                continue
            row_index = row_ids[rows]
            row_seen = seen[row_index]
            gold_atom = target[row_index, step]
            gold_blocked = row_seen.gather(1, gold_atom.view(-1, 1)).squeeze(1)
            if bool(gold_blocked.any()):
                violation_count = violation_count + gold_blocked.to(dtype=logits.dtype).sum()
                if strict_labels:
                    raise ValueError(
                        "product_ar_no_repeat_action_atom masked a gold label; "
                        "gold labels contain repeated (action,atom) entries"
                    )
            masked[row_index, step, :] = masked[row_index, step, :].masked_fill(row_seen, -1.0e9)
            blocked_count = blocked_count + row_seen.to(dtype=logits.dtype).sum()
            seen[row_index, gold_atom] = True
    return masked, blocked_count.detach(), violation_count.detach()


def _compute_product_ar_flat_edit_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    cfg: dict[str, Any],
) -> dict[str, torch.Tensor]:
    for key in (
        "product_ar_flat_token_logits",
        "product_ar_flat_atom_pointer_logits",
    ):
        if key not in out:
            raise KeyError(f"missing AR decoder output {key!r}")
    for key in (
        "product_ar_flat_token_id",
        "product_ar_flat_atom",
        "product_ar_flat_is_atom",
        "product_ar_flat_valid_mask",
    ):
        if key not in batch:
            raise KeyError(f"missing flat Product AR teacher label {key!r}")

    token_logits = out["product_ar_flat_token_logits"]
    pointer_logits = out["product_ar_flat_atom_pointer_logits"]
    pair_logits = out.get("product_ar_flat_pair_pointer_logits")
    bsz, steps, _ = token_logits.shape
    device = token_logits.device
    target_token = batch["product_ar_flat_token_id"].to(device=device).long()[:, :steps]
    target_atom = batch["product_ar_flat_atom"].to(device=device).long()[:, :steps]
    if "product_ar_flat_pair" in batch:
        target_pair = batch["product_ar_flat_pair"].to(device=device).long()[:, :steps]
    else:
        target_pair = torch.zeros_like(target_atom)
    is_atom = batch["product_ar_flat_is_atom"].to(device=device).bool()[:, :steps]
    if "product_ar_flat_is_pair" in batch:
        is_pair = batch["product_ar_flat_is_pair"].to(device=device).bool()[:, :steps]
    else:
        is_pair = torch.zeros_like(is_atom)
    valid = batch["product_ar_flat_valid_mask"].to(device=device).bool()[:, :steps]
    if "product_ar_has_supervision" in batch:
        valid = valid & batch["product_ar_has_supervision"].to(device=device).bool().view(-1, 1)

    allowed = flat_allowed_token_mask_from_targets(target_token, is_atom | is_pair, valid)
    if not bool(cfg.get("product_ar_allow_drop", cfg.get("allow_product_ar_drop", True))):
        allowed[..., FLAT_TOKEN_DROP] = False
    masked_token_logits = token_logits.masked_fill(~allowed, -1.0e9)
    groups = flat_token_to_group(target_token)
    class_mask = valid & ~is_atom & ~is_pair
    action_mask = class_mask & (groups == FLAT_GROUP_ACTION)
    value_mask = class_mask & (groups != FLAT_GROUP_ACTION)
    pointer_mask = valid & is_atom
    pair_mask = valid & is_pair
    stop_mask = action_mask & (target_token == FLAT_TOKEN_STOP)
    edit_action_mask = action_mask & (target_token != FLAT_TOKEN_STOP)
    batch_value_as_head = batch.get("product_ar_value_as_head", False)
    if torch.is_tensor(batch_value_as_head):
        batch_value_as_head_bool = bool(batch_value_as_head.detach().bool().any().item())
    else:
        batch_value_as_head_bool = bool(batch_value_as_head)
    value_as_head = bool(cfg.get("product_ar_value_as_head", False) or batch_value_as_head_bool)
    order_agnostic = bool(cfg.get("product_ar_order_agnostic", False))
    stop_when_done = bool(cfg.get("product_ar_stop_when_done", False))

    def _weights_from_token_map(spec: Any, entries: tuple[tuple[int, tuple[str, ...]], ...]) -> torch.Tensor | None:
        if not isinstance(spec, dict):
            return None
        weights = token_logits.new_ones(target_token.shape)
        changed = False
        for token_id, names in entries:
            value = _entry_float(spec, names, 1.0)
            if abs(float(value) - 1.0) <= 1.0e-12:
                continue
            weights = torch.where(
                target_token == int(token_id),
                weights.new_full((), float(value)),
                weights,
            )
            changed = True
        return weights if changed else None

    def _weights_from_group_map(spec: Any, entries: tuple[tuple[int, tuple[str, ...]], ...]) -> torch.Tensor | None:
        if not isinstance(spec, dict):
            return None
        weights = token_logits.new_ones(target_token.shape)
        changed = False
        for group_id, names in entries:
            value = _entry_float(spec, names, 1.0)
            if abs(float(value) - 1.0) <= 1.0e-12:
                continue
            weights = torch.where(groups == int(group_id), weights.new_full((), float(value)), weights)
            changed = True
        return weights if changed else None

    prev_token = torch.zeros_like(target_token)
    if target_token.shape[1] > 1:
        prev_token[:, 1:] = target_token[:, :-1]

    def _weights_from_prev_action_map(
        spec: Any,
        entries: tuple[tuple[int, tuple[str, ...]], ...],
    ) -> torch.Tensor | None:
        if not isinstance(spec, dict):
            return None
        weights = token_logits.new_ones(target_token.shape)
        changed = False
        for token_id, names in entries:
            value = _entry_float(spec, names, 1.0)
            if abs(float(value) - 1.0) <= 1.0e-12:
                continue
            weights = torch.where(prev_token == int(token_id), weights.new_full((), float(value)), weights)
            changed = True
        return weights if changed else None

    action_loss_weights = _weights_from_token_map(
        cfg.get("product_ar_action_loss_weights", cfg.get("product_ar_flat_action_loss_weights")),
        (
            (FLAT_TOKEN_STOP, ("stop", "STOP")),
            (FLAT_TOKEN_BOND, ("bond", "BOND")),
            (FLAT_TOKEN_CHARGE, ("charge", "CHARGE")),
            (FLAT_TOKEN_CHIRAL, ("chiral", "chirality", "CHIRAL")),
            (FLAT_TOKEN_STEREO, ("stereo", "STEREO")),
            (FLAT_TOKEN_DROP, ("drop", "atom", "DROP")),
            (FLAT_TOKEN_EXPLICIT_H, ("explicit_h", "h", "H", "EXPLICIT_H")),
        ),
    )
    value_loss_weights = _weights_from_group_map(
        cfg.get("product_ar_value_loss_weights", cfg.get("product_ar_flat_value_loss_weights")),
        (
            (FLAT_GROUP_BOND_VALUE, ("bond", "BOND")),
            (FLAT_GROUP_CHARGE_VALUE, ("charge", "CHARGE")),
            (FLAT_GROUP_CHIRAL_VALUE, ("chiral", "chirality", "CHIRAL")),
            (FLAT_GROUP_STEREO_VALUE, ("stereo", "STEREO")),
            (FLAT_GROUP_ATOM_VALUE, ("atom", "drop", "ATOM")),
            (FLAT_GROUP_EXPLICIT_H_VALUE, ("explicit_h", "h", "H", "EXPLICIT_H")),
        ),
    )
    value_loss_weight_spec = cfg.get("product_ar_value_loss_weights", cfg.get("product_ar_flat_value_loss_weights"))
    atom_locus_loss_weights = _weights_from_prev_action_map(
        cfg.get("product_ar_atom_locus_loss_weights", cfg.get("product_ar_pointer_loss_weights")),
        (
            (FLAT_TOKEN_CHARGE, ("charge", "CHARGE")),
            (FLAT_TOKEN_CHIRAL, ("chiral", "chirality", "CHIRAL")),
            (FLAT_TOKEN_DROP, ("drop", "atom", "DROP")),
            (FLAT_TOKEN_EXPLICIT_H, ("explicit_h", "h", "H", "EXPLICIT_H")),
        ),
    )
    pair_locus_loss_weights = _weights_from_prev_action_map(
        cfg.get("product_ar_pair_locus_loss_weights"),
        (
            (FLAT_TOKEN_BOND, ("bond", "BOND")),
            (FLAT_TOKEN_STEREO, ("stereo", "STEREO")),
        ),
    )

    target_atom = target_atom.clamp(0, pointer_logits.shape[-1] - 1)
    if pair_logits is not None:
        target_pair = target_pair.clamp(0, pair_logits.shape[-1] - 1)
    lambda_pointer_dynamic = float(cfg.get("lambda_product_ar_pointer_dynamic_ce", 0.0) or 0.0)
    lambda_pair_dynamic = float(cfg.get("lambda_product_ar_pair_dynamic_ce", 0.0) or 0.0)
    pointer_dynamic_logits = out.get("product_ar_flat_atom_pointer_dynamic_logits")
    pointer_pair_bias_logits = out.get("product_ar_flat_atom_pointer_pair_bias_logits")
    pointer_atom_prior_logits = out.get(
        "product_ar_flat_atom_pointer_atom_prior_logits",
        out.get("product_ar_atom_locus_prior_logits"),
    )
    pair_dynamic_logits = out.get("product_ar_flat_pair_dynamic_logits")
    pair_static_logits = out.get("product_ar_flat_pair_static_logits")
    if pointer_dynamic_logits is not None:
        pointer_dynamic_logits = pointer_dynamic_logits.to(device=device, dtype=token_logits.dtype)
    if pointer_pair_bias_logits is not None:
        pointer_pair_bias_logits = pointer_pair_bias_logits.to(device=device, dtype=token_logits.dtype)
    if pointer_atom_prior_logits is not None:
        pointer_atom_prior_logits = pointer_atom_prior_logits.to(device=device, dtype=token_logits.dtype)
    if pair_dynamic_logits is not None:
        pair_dynamic_logits = pair_dynamic_logits.to(device=device, dtype=token_logits.dtype)
    if pair_static_logits is not None:
        pair_static_logits = pair_static_logits.to(device=device, dtype=token_logits.dtype)
    if lambda_pointer_dynamic != 0.0:
        pointer_dynamic_logits = _require_tensor(
            out,
            "product_ar_flat_atom_pointer_dynamic_logits",
            context="lambda_product_ar_pointer_dynamic_ce",
        ).to(device=device, dtype=token_logits.dtype)
    if lambda_pair_dynamic != 0.0:
        pair_dynamic_logits = _require_tensor(
            out,
            "product_ar_flat_pair_dynamic_logits",
            context="lambda_product_ar_pair_dynamic_ce",
        ).to(device=device, dtype=token_logits.dtype)
    rc_bias_used = token_logits.detach().new_zeros(())
    rc_bias_weight_metric = token_logits.detach().new_zeros(())
    rc_atom_bias_weight_metric = token_logits.detach().new_zeros(())
    rc_pair_bias_weight_metric = token_logits.detach().new_zeros(())
    rc_bias_weight = float(cfg.get("product_ar_rc_bias_weight", cfg.get("reaction_center_bias_weight", 0.0)) or 0.0)
    rc_atom_bias_weight = float(
        cfg.get(
            "product_ar_rc_atom_bias_weight",
            cfg.get("product_ar_rc_pointer_bias_weight", rc_bias_weight),
        )
        or 0.0
    )
    rc_pair_bias_weight = float(cfg.get("product_ar_rc_pair_bias_weight", rc_bias_weight) or 0.0)
    pointer_component_fusion = _component_fusion_enabled(
        cfg.get("product_ar_pointer_logit_fusion", cfg.get("product_ar_pointer_component_fusion", "raw_sum"))
    )
    pair_component_fusion = _component_fusion_enabled(
        cfg.get("product_ar_pair_logit_fusion", cfg.get("product_ar_pair_component_fusion", "raw_sum"))
    )
    pointer_dynamic_z_weight = float(cfg.get("product_ar_pointer_dynamic_z_weight", 1.0) or 0.0)
    pointer_static_z_weight = float(cfg.get("product_ar_pointer_static_z_weight", 1.0) or 0.0)
    default_atom_prior_z = 1.0 if pointer_atom_prior_logits is not None else 0.0
    pointer_atom_prior_z_weight = float(
        cfg.get(
            "product_ar_pointer_atom_prior_z_weight",
            cfg.get("product_ar_atom_locus_prior_z_weight", default_atom_prior_z),
        )
        or 0.0
    )
    pair_dynamic_z_weight = float(cfg.get("product_ar_pair_dynamic_z_weight", 1.0) or 0.0)
    pair_static_z_weight = float(cfg.get("product_ar_pair_static_z_weight", 1.0) or 0.0)
    rc_score: torch.Tensor | None = None
    atom_valid_bias: torch.Tensor | None = None
    rc_required = (
        rc_atom_bias_weight != 0.0
        or rc_pair_bias_weight != 0.0
        or (pointer_component_fusion and rc_atom_bias_weight != 0.0)
        or (pair_component_fusion and rc_pair_bias_weight != 0.0)
    )
    if rc_required:
        rc_logits_bias = out.get("product_rc_logits")
        if rc_logits_bias is None:
            raise KeyError("product_ar_rc_bias_weight != 0 requires product_rc_logits")
        rc_logits_bias = rc_logits_bias.to(device=device, dtype=token_logits.dtype)
        n_atoms = int(pointer_logits.shape[-1])
        if int(rc_logits_bias.shape[-1]) != n_atoms:
            raise ValueError(
                "product_ar_rc_bias_weight requires product_rc_logits and pointer logits to share atom dimension: "
                f"rc={tuple(rc_logits_bias.shape)} pointer={tuple(pointer_logits.shape)}"
            )
        score_mode = str(cfg.get("product_ar_rc_bias_score", "prob") or "prob").lower()
        if score_mode in {"logit", "logits", "raw"}:
            rc_score = rc_logits_bias.clamp(-8.0, 8.0)
        else:
            rc_score = torch.sigmoid(rc_logits_bias)
        atom_valid_src = batch.get("R_atom_mask", out.get("R_atom_mask"))
        if atom_valid_src is not None:
            atom_valid_bias = atom_valid_src.to(device=device).bool()[:, :n_atoms]
            rc_score = rc_score.masked_fill(~atom_valid_bias, 0.0)
        else:
            atom_valid_bias = pointer_logits.detach().new_ones((pointer_logits.shape[0], n_atoms), dtype=torch.bool)
    normalize_rc_bias = bool(cfg.get("product_ar_rc_bias_normalize", cfg.get("reaction_center_bias_normalize", False)))
    if pointer_component_fusion:
        pointer_dynamic_logits = _require_tensor(
            out,
            "product_ar_flat_atom_pointer_dynamic_logits",
            context="product_ar_pointer_logit_fusion=component_zscore",
        ).to(device=device, dtype=token_logits.dtype)
        if pointer_dynamic_logits.shape != pointer_logits.shape:
            raise ValueError(
                "pointer component fusion requires dynamic logits to match pointer logits: "
                f"pointer={tuple(pointer_logits.shape)} dynamic={tuple(pointer_dynamic_logits.shape)}"
            )
        if pointer_static_z_weight != 0.0:
            pointer_pair_bias_logits = _require_tensor(
                out,
                "product_ar_flat_atom_pointer_pair_bias_logits",
                context="product_ar_pointer_logit_fusion=component_zscore",
            ).to(device=device, dtype=token_logits.dtype)
            if pointer_pair_bias_logits.shape != pointer_logits.shape:
                raise ValueError(
                    "pointer component fusion requires pair-bias logits to match pointer logits when "
                    f"product_ar_pointer_static_z_weight != 0: pointer={tuple(pointer_logits.shape)} "
                    f"bias={tuple(pointer_pair_bias_logits.shape)}"
                )
        if atom_valid_bias is None:
            n_atoms = int(pointer_logits.shape[-1])
            atom_valid_src = batch.get("R_atom_mask", out.get("R_atom_mask"))
            if atom_valid_src is None:
                atom_valid_bias = pointer_logits.detach().new_ones((pointer_logits.shape[0], n_atoms), dtype=torch.bool)
            else:
                atom_valid_bias = atom_valid_src.to(device=device).bool()[:, :n_atoms]
        atom_bias_mask = atom_valid_bias.unsqueeze(1).expand_as(pointer_logits)
        pointer_parts = pointer_dynamic_z_weight * _masked_zscore_last(pointer_dynamic_logits, atom_bias_mask)
        if pointer_static_z_weight != 0.0:
            pointer_parts = pointer_parts + pointer_static_z_weight * _masked_zscore_last(
                pointer_pair_bias_logits,
                atom_bias_mask,
            )
        if pointer_atom_prior_z_weight != 0.0:
            pointer_atom_prior_logits = _require_tensor(
                out,
                "product_ar_atom_locus_prior_logits",
                context="product_ar_pointer_logit_fusion=component_zscore with atom prior",
            ).to(device=device, dtype=token_logits.dtype)
            if pointer_atom_prior_logits.ndim == 2:
                pointer_atom_prior_step = pointer_atom_prior_logits.unsqueeze(1).expand_as(pointer_logits)
            elif pointer_atom_prior_logits.shape == pointer_logits.shape:
                pointer_atom_prior_step = pointer_atom_prior_logits
            else:
                raise ValueError(
                    "pointer atom prior logits must be [B,N] or [B,T,N]: "
                    f"atom_prior={tuple(pointer_atom_prior_logits.shape)} pointer={tuple(pointer_logits.shape)}"
                )
            pointer_parts = pointer_parts + pointer_atom_prior_z_weight * _masked_zscore_last(
                pointer_atom_prior_step,
                atom_bias_mask,
            )
        if rc_atom_bias_weight != 0.0:
            if rc_score is None:
                raise KeyError("product_ar_pointer_logit_fusion with nonzero RC weight requires product_rc_logits")
            pointer_parts = pointer_parts + float(rc_atom_bias_weight) * _masked_zscore_last(
                rc_score.unsqueeze(1).expand_as(pointer_logits),
                atom_bias_mask,
            )
        pointer_logits = pointer_parts.masked_fill(~atom_bias_mask, -1.0e9)
    elif rc_atom_bias_weight != 0.0:
        if rc_score is None or atom_valid_bias is None:
            raise KeyError("product_ar_rc_atom_bias_weight != 0 requires product_rc_logits")
        if normalize_rc_bias:
            atom_bias_mask = atom_valid_bias.unsqueeze(1)
            pointer_base = _masked_zscore_last(pointer_logits, atom_bias_mask)
            pointer_rc = _masked_zscore_last(rc_score.unsqueeze(1).expand_as(pointer_logits), atom_bias_mask)
            pointer_logits = (pointer_base + float(rc_atom_bias_weight) * pointer_rc).masked_fill(
                ~atom_bias_mask,
                -1.0e9,
            )
        else:
            pointer_logits = pointer_logits + float(rc_atom_bias_weight) * rc_score.unsqueeze(1)
    if pair_component_fusion:
        if pair_logits is None:
            raise KeyError("product_ar_pair_logit_fusion=component_zscore requires product_ar_flat_pair_pointer_logits")
        pair_dynamic_logits = _require_tensor(
            out,
            "product_ar_flat_pair_dynamic_logits",
            context="product_ar_pair_logit_fusion=component_zscore",
        ).to(device=device, dtype=token_logits.dtype)
        pair_static_logits = _require_tensor(
            out,
            "product_ar_flat_pair_static_logits",
            context="product_ar_pair_logit_fusion=component_zscore",
        ).to(device=device, dtype=token_logits.dtype)
        if pair_dynamic_logits.shape != pair_logits.shape:
            raise ValueError(
                "pair component fusion requires dynamic logits to match pair logits: "
                f"pair={tuple(pair_logits.shape)} dynamic={tuple(pair_dynamic_logits.shape)}"
            )
        if pair_static_logits.ndim == 2:
            pair_static_step = pair_static_logits.unsqueeze(1).expand_as(pair_dynamic_logits)
        elif pair_static_logits.shape == pair_dynamic_logits.shape:
            pair_static_step = pair_static_logits
        else:
            raise ValueError(
                "pair component fusion requires static logits [B,K] or [B,T,K]: "
                f"static={tuple(pair_static_logits.shape)} pair={tuple(pair_logits.shape)}"
            )
        pair_valid = pair_logits > -1.0e8
        pair_parts = (
            pair_dynamic_z_weight * _masked_zscore_last(pair_dynamic_logits, pair_valid)
            + pair_static_z_weight * _masked_zscore_last(pair_static_step, pair_valid)
        )
        if rc_pair_bias_weight != 0.0:
            if rc_score is None:
                raise KeyError("product_ar_pair_logit_fusion with nonzero RC weight requires product_rc_logits")
            pair_mode = str(cfg.get("product_ar_rc_pair_bias_mode", "mean") or "mean").lower()
            pair_score = rc_score[:, :, None] + rc_score[:, None, :]
            if pair_mode in {"mean", "avg", "average"}:
                pair_score = 0.5 * pair_score
            pair_score_flat = pair_score.reshape(rc_score.shape[0], -1).unsqueeze(1).expand_as(pair_logits)
            pair_parts = pair_parts + float(rc_pair_bias_weight) * _masked_zscore_last(pair_score_flat, pair_valid)
        pair_logits = pair_parts.masked_fill(~pair_valid, -1.0e9)
    elif pair_logits is not None and rc_pair_bias_weight != 0.0:
        if rc_score is None:
            raise KeyError("product_ar_rc_pair_bias_weight != 0 requires product_rc_logits")
        pair_mode = str(cfg.get("product_ar_rc_pair_bias_mode", "mean") or "mean").lower()
        pair_score = rc_score[:, :, None] + rc_score[:, None, :]
        if pair_mode in {"mean", "avg", "average"}:
            pair_score = 0.5 * pair_score
        pair_score_flat = pair_score.reshape(rc_score.shape[0], -1).unsqueeze(1)
        if normalize_rc_bias:
            pair_valid = pair_logits > -1.0e8
            pair_base = _masked_zscore_last(pair_logits, pair_valid)
            pair_rc = _masked_zscore_last(pair_score_flat.expand_as(pair_logits), pair_valid)
            pair_logits = (pair_base + float(rc_pair_bias_weight) * pair_rc).masked_fill(~pair_valid, -1.0e9)
        else:
            pair_logits = pair_logits + float(rc_pair_bias_weight) * pair_score_flat
    if rc_required:
        rc_bias_used = token_logits.detach().new_tensor(1.0)
        rc_bias_weight_metric = token_logits.detach().new_tensor(float(max(rc_atom_bias_weight, rc_pair_bias_weight)))
        rc_atom_bias_weight_metric = token_logits.detach().new_tensor(float(rc_atom_bias_weight))
        rc_pair_bias_weight_metric = token_logits.detach().new_tensor(float(rc_pair_bias_weight))
    rc_gate_allowed_rate = token_logits.detach().new_zeros(())
    rc_gate_train_allowed_rate = token_logits.detach().new_zeros(())
    rc_gate_gold_recall = token_logits.detach().new_zeros(())
    rc_pair_gate_allowed_rate = token_logits.detach().new_zeros(())
    rc_pair_gate_gold_recall = token_logits.detach().new_zeros(())
    if bool(cfg.get("product_ar_rc_gating", cfg.get("reaction_center_gating", False))):
        rc_logits_gate = out.get("product_rc_logits")
        if rc_logits_gate is None:
            raise KeyError("product_ar_rc_gating=true requires product_rc_logits")
        rc_logits_gate = rc_logits_gate.to(device=device, dtype=token_logits.dtype)
        n_atoms = int(pointer_logits.shape[-1])
        if int(rc_logits_gate.shape[-1]) != n_atoms:
            raise ValueError(
                "product_ar_rc_gating requires product_rc_logits and pointer logits to share atom dimension: "
                f"rc={tuple(rc_logits_gate.shape)} pointer={tuple(pointer_logits.shape)}"
            )
        atom_valid_src = batch.get("R_atom_mask", out.get("R_atom_mask"))
        if atom_valid_src is None:
            atom_valid_gate = torch.ones((bsz, n_atoms), device=device, dtype=torch.bool)
        else:
            atom_valid_gate = atom_valid_src.to(device=device).bool()[:, :n_atoms]
        if "product_ar_has_supervision" in batch:
            atom_valid_gate = atom_valid_gate & batch["product_ar_has_supervision"].to(device=device).bool().view(-1, 1)
        topk = int(cfg.get("product_ar_rc_topk", cfg.get("decode_rc_topk", cfg.get("product_ar_rc_topk_metric_k", 16))) or 16)
        topk_eff = max(1, min(max(topk, 1), n_atoms))
        masked_rc = rc_logits_gate.detach().masked_fill(~atom_valid_gate, -1.0e9)
        top_idx = masked_rc.topk(topk_eff, dim=-1).indices
        rc_gate_mask = torch.zeros_like(atom_valid_gate)
        rc_gate_mask.scatter_(1, top_idx, True)
        rc_gate_mask = rc_gate_mask & atom_valid_gate

        row_index = torch.arange(bsz, device=device).view(-1, 1).expand_as(target_atom)
        gold_atom_mask = torch.zeros_like(atom_valid_gate)
        if bool(pointer_mask.any()):
            gold_atom_mask[row_index[pointer_mask], target_atom[pointer_mask]] = True
        if pair_logits is not None and bool(pair_mask.any()):
            pair_ai = (target_pair // n_atoms).clamp(0, n_atoms - 1)
            pair_aj = (target_pair % n_atoms).clamp(0, n_atoms - 1)
            row_pair = torch.arange(bsz, device=device).view(-1, 1).expand_as(target_pair)
            gold_atom_mask[row_pair[pair_mask], pair_ai[pair_mask]] = True
            gold_atom_mask[row_pair[pair_mask], pair_aj[pair_mask]] = True
        gold_atom_mask = gold_atom_mask & atom_valid_gate
        gold_atom_count = gold_atom_mask.sum().to(dtype=token_logits.dtype).clamp_min(1.0)
        rc_gate_gold_recall = (rc_gate_mask & gold_atom_mask).sum().to(dtype=token_logits.dtype) / gold_atom_count
        rc_gate_allowed_rate = rc_gate_mask.sum().to(dtype=token_logits.dtype) / atom_valid_gate.sum().to(
            dtype=token_logits.dtype
        ).clamp_min(1.0)
        train_gate_mask = rc_gate_mask
        if bool(cfg.get("product_ar_rc_gate_include_gold", True)):
            train_gate_mask = (train_gate_mask | gold_atom_mask) & atom_valid_gate
        rc_gate_train_allowed_rate = train_gate_mask.sum().to(dtype=token_logits.dtype) / atom_valid_gate.sum().to(
            dtype=token_logits.dtype
        ).clamp_min(1.0)
        pointer_logits = pointer_logits.masked_fill(~train_gate_mask.unsqueeze(1), -1.0e9)

        if pair_logits is not None:
            valid_pair = atom_valid_gate[:, :, None] & atom_valid_gate[:, None, :]
            mode = str(cfg.get("product_ar_rc_pair_mode", cfg.get("decode_rc_pair_mode", "both")) or "both").lower()
            if mode in {"either", "any", "one"}:
                pair_gate = rc_gate_mask[:, :, None] | rc_gate_mask[:, None, :]
                pair_train_gate = train_gate_mask[:, :, None] | train_gate_mask[:, None, :]
            else:
                pair_gate = rc_gate_mask[:, :, None] & rc_gate_mask[:, None, :]
                pair_train_gate = train_gate_mask[:, :, None] & train_gate_mask[:, None, :]
            pair_gate_flat = (pair_gate & valid_pair).reshape(bsz, n_atoms * n_atoms)
            pair_train_gate_flat = (pair_train_gate & valid_pair).reshape(bsz, n_atoms * n_atoms)
            gold_pair_mask = torch.zeros_like(pair_gate_flat)
            if bool(pair_mask.any()):
                row_pair = torch.arange(bsz, device=device).view(-1, 1).expand_as(target_pair)
                gold_pair_mask[row_pair[pair_mask], target_pair[pair_mask]] = True
            valid_pair_flat = valid_pair.reshape(bsz, n_atoms * n_atoms)
            gold_pair_mask = gold_pair_mask & valid_pair_flat
            gold_pair_count = gold_pair_mask.sum().to(dtype=token_logits.dtype).clamp_min(1.0)
            rc_pair_gate_gold_recall = (pair_gate_flat & gold_pair_mask).sum().to(dtype=token_logits.dtype) / gold_pair_count
            rc_pair_gate_allowed_rate = pair_gate_flat.sum().to(dtype=token_logits.dtype) / valid_pair_flat.sum().to(
                dtype=token_logits.dtype
            ).clamp_min(1.0)
            if bool(cfg.get("product_ar_rc_gate_include_gold", True)):
                pair_train_gate_flat = (pair_train_gate_flat | gold_pair_mask) & valid_pair_flat
            pair_logits = pair_logits.masked_fill(~pair_train_gate_flat.unsqueeze(1), -1.0e9)
    no_repeat_action_pair_used = token_logits.detach().new_zeros(())
    no_repeat_action_pair_blocked = token_logits.detach().new_zeros(())
    no_repeat_action_pair_label_violations = token_logits.detach().new_zeros(())
    no_repeat_action_atom_used = token_logits.detach().new_zeros(())
    no_repeat_action_atom_blocked = token_logits.detach().new_zeros(())
    no_repeat_action_atom_label_violations = token_logits.detach().new_zeros(())
    if bool(cfg.get("product_ar_no_repeat_action_atom", False)):
        strict_no_repeat_atom_labels = bool(cfg.get("product_ar_no_repeat_action_atom_strict_labels", True))
        pointer_logits, no_repeat_action_atom_blocked, no_repeat_action_atom_label_violations = _mask_repeated_action_atoms(
            pointer_logits,
            target_atom=target_atom,
            atom_mask=pointer_mask,
            prev_token=prev_token,
            strict_labels=strict_no_repeat_atom_labels,
        )
        if pointer_dynamic_logits is not None:
            pointer_dynamic_logits, _, _ = _mask_repeated_action_atoms(
                pointer_dynamic_logits,
                target_atom=target_atom,
                atom_mask=pointer_mask,
                prev_token=prev_token,
                strict_labels=strict_no_repeat_atom_labels,
            )
        no_repeat_action_atom_used = token_logits.detach().new_tensor(1.0)
    if bool(cfg.get("product_ar_no_repeat_action_pair", False)):
        if pair_logits is None:
            if bool(pair_mask.any()):
                raise KeyError("product_ar_no_repeat_action_pair=true requires product_ar_flat_pair_pointer_logits")
        else:
            strict_no_repeat_labels = bool(cfg.get("product_ar_no_repeat_action_pair_strict_labels", True))
            pair_logits, no_repeat_action_pair_blocked, no_repeat_action_pair_label_violations = _mask_repeated_action_pairs(
                pair_logits,
                target_pair=target_pair,
                pair_mask=pair_mask,
                prev_token=prev_token,
                strict_labels=strict_no_repeat_labels,
            )
            if pair_dynamic_logits is not None:
                pair_dynamic_logits, _, _ = _mask_repeated_action_pairs(
                    pair_dynamic_logits,
                    target_pair=target_pair,
                    pair_mask=pair_mask,
                    prev_token=prev_token,
                    strict_labels=strict_no_repeat_labels,
                )
            no_repeat_action_pair_used = token_logits.detach().new_tensor(1.0)

    def _compute_value_head_loss() -> tuple[torch.Tensor, torch.Tensor]:
        zero = token_logits.sum() * 0.0
        required = ("product_ar_flat_value_target", "product_ar_flat_value_action", "product_ar_flat_has_value")
        if not all(key in batch for key in required):
            raise KeyError("product_ar_value_as_head=true requires flat value-head teacher labels")
        value_target = batch["product_ar_flat_value_target"].to(device=device).long()[:, :steps]
        value_action = batch["product_ar_flat_value_action"].to(device=device).long()[:, :steps]
        has_value = batch["product_ar_flat_has_value"].to(device=device).bool()[:, :steps] & valid
        loss_sum = zero
        weight_sum = zero.detach().clone()
        correct_sum = zero.detach().clone()
        count_sum = zero.detach().clone()

        def _part(
            *,
            key: str,
            action_id: int,
            num_classes: int,
            names: tuple[str, ...],
        ) -> None:
            nonlocal loss_sum, weight_sum, correct_sum, count_sum
            mask = has_value & (value_action == int(action_id))
            if not bool(mask.any()):
                return
            logits = _require_tensor(out, key, context="product_ar_value_as_head=true").to(
                device=device,
                dtype=token_logits.dtype,
            )
            if logits.shape[:2] != target_token.shape:
                raise ValueError(f"{key} must have [B,T,C] shape matching flat labels, got {tuple(logits.shape)}")
            target = value_target.clamp(0, int(num_classes) - 1)
            if order_agnostic:
                target_sets = _remaining_same_action_value_target_sets(
                    target,
                    has_value,
                    value_action,
                    int(num_classes),
                )
                valid_mask = mask & target_sets.any(dim=-1)
                if not bool(valid_mask.any()):
                    return
                log_probs = F.log_softmax(logits.float(), dim=-1)
                positives = log_probs.masked_fill(~target_sets.to(device=device), -1.0e9)
                losses = -torch.logsumexp(positives, dim=-1)[valid_mask].to(dtype=token_logits.dtype)
                pred = logits.detach().argmax(dim=-1)
                correct = target_sets.to(device=device).gather(-1, pred.unsqueeze(-1)).squeeze(-1) & valid_mask
                correct_sum = correct_sum + correct[valid_mask].to(dtype=token_logits.dtype).sum().detach()
                count_sum = count_sum + valid_mask.to(dtype=token_logits.dtype).sum().detach()
            else:
                valid_mask = mask
                losses = F.cross_entropy(logits[valid_mask].float(), target[valid_mask], reduction="none").to(
                    dtype=token_logits.dtype
                )
                pred = logits.detach().argmax(dim=-1)
                correct_sum = correct_sum + pred[valid_mask].eq(target[valid_mask]).to(dtype=token_logits.dtype).sum().detach()
                count_sum = count_sum + valid_mask.to(dtype=token_logits.dtype).sum().detach()
            scalar_weight = _entry_float(value_loss_weight_spec, names, 1.0)
            weight = losses.new_full(losses.shape, float(scalar_weight)).clamp_min(0.0)
            loss_sum = loss_sum + (losses * weight).sum()
            weight_sum = weight_sum + weight.sum().detach()

        _part(
            key="product_ar_flat_bond_value_logits",
            action_id=AR_ACTION_BOND,
            num_classes=int(flat_token_offsets().charge - flat_token_offsets().bond),
            names=("bond", "BOND"),
        )
        _part(
            key="product_ar_flat_charge_value_logits",
            action_id=AR_ACTION_CHARGE,
            num_classes=int(flat_token_offsets().chiral - flat_token_offsets().charge),
            names=("charge", "CHARGE"),
        )
        _part(
            key="product_ar_flat_chiral_value_logits",
            action_id=AR_ACTION_CHIRAL,
            num_classes=int(flat_token_offsets().stereo - flat_token_offsets().chiral),
            names=("chiral", "chirality", "CHIRAL"),
        )
        _part(
            key="product_ar_flat_stereo_value_logits",
            action_id=AR_ACTION_STEREO,
            num_classes=int(flat_token_offsets().atom - flat_token_offsets().stereo),
            names=("stereo", "STEREO"),
        )
        _part(
            key="product_ar_flat_atom_value_logits",
            action_id=AR_ACTION_ATOM,
            num_classes=int(flat_token_offsets().explicit_h - flat_token_offsets().atom),
            names=("atom", "drop", "ATOM"),
        )
        _part(
            key="product_ar_flat_explicit_h_value_logits",
            action_id=AR_ACTION_EXPLICIT_H,
            num_classes=int(flat_token_offsets().vocab_size - flat_token_offsets().explicit_h),
            names=("explicit_h", "h", "H", "EXPLICIT_H"),
        )
        if float(count_sum.item()) <= 0.0:
            return zero, zero.detach()
        return loss_sum / weight_sum.clamp_min(1.0), correct_sum / count_sum.clamp_min(1.0)

    loss_token = _masked_cross_entropy(masked_token_logits, target_token, class_mask)
    if order_agnostic or stop_when_done:
        action_target_sets = _remaining_stage_action_target_sets(
            target_token,
            action_mask,
            int(masked_token_logits.shape[-1]),
        )
        loss_action = _masked_set_cross_entropy_weighted(
            masked_token_logits,
            action_target_sets,
            action_mask,
            action_loss_weights,
        )
    else:
        action_target_sets = None
        loss_action = _masked_cross_entropy_weighted(masked_token_logits, target_token, action_mask, action_loss_weights)
    loss_value = _masked_cross_entropy_weighted(masked_token_logits, target_token, value_mask, value_loss_weights)
    value_acc = _masked_accuracy(masked_token_logits, target_token, value_mask)
    if value_as_head:
        loss_value, value_acc = _compute_value_head_loss()
    if order_agnostic:
        atom_target_sets = _remaining_same_action_target_sets(
            target_atom,
            pointer_mask,
            prev_token,
            int(pointer_logits.shape[-1]),
        )
        loss_pointer = _masked_set_cross_entropy_weighted(
            pointer_logits,
            atom_target_sets,
            pointer_mask,
            atom_locus_loss_weights,
        )
        pointer_acc = _masked_set_accuracy(pointer_logits, atom_target_sets, pointer_mask)
    else:
        atom_target_sets = None
        loss_pointer = _masked_cross_entropy_weighted(pointer_logits, target_atom, pointer_mask, atom_locus_loss_weights)
        pointer_acc = _masked_accuracy(pointer_logits, target_atom, pointer_mask)
    loss_pointer_dynamic = loss_pointer * 0.0
    pointer_dynamic_acc = loss_pointer.detach() * 0.0
    if pointer_dynamic_logits is not None:
        if pointer_dynamic_logits.shape != pointer_logits.shape:
            raise ValueError(
                "product_ar_flat_atom_pointer_dynamic_logits must match pointer logits: "
                f"dynamic={tuple(pointer_dynamic_logits.shape)} pointer={tuple(pointer_logits.shape)}"
            )
        if order_agnostic and atom_target_sets is not None:
            loss_pointer_dynamic = _masked_set_cross_entropy_weighted(
                pointer_dynamic_logits,
                atom_target_sets,
                pointer_mask,
                atom_locus_loss_weights,
            )
            pointer_dynamic_acc = _masked_set_accuracy(pointer_dynamic_logits, atom_target_sets, pointer_mask)
        else:
            loss_pointer_dynamic = _masked_cross_entropy_weighted(
                pointer_dynamic_logits,
                target_atom,
                pointer_mask,
                atom_locus_loss_weights,
            )
            pointer_dynamic_acc = _masked_accuracy(pointer_dynamic_logits, target_atom, pointer_mask)
    if pair_logits is None:
        if bool(pair_mask.any()):
            raise KeyError("flat Product AR pair-token labels require product_ar_flat_pair_pointer_logits")
        loss_pair = loss_pointer * 0.0
        pair_acc = loss_pointer.detach() * 0.0
    else:
        if order_agnostic:
            pair_target_sets = _remaining_same_action_target_sets(
                target_pair,
                pair_mask,
                prev_token,
                int(pair_logits.shape[-1]),
            )
            loss_pair = _masked_set_cross_entropy_weighted(
                pair_logits,
                pair_target_sets,
                pair_mask,
                pair_locus_loss_weights,
            )
            pair_acc = _masked_set_accuracy(pair_logits, pair_target_sets, pair_mask)
        else:
            pair_target_sets = None
            loss_pair = _masked_cross_entropy_weighted(pair_logits, target_pair, pair_mask, pair_locus_loss_weights)
            pair_acc = _masked_accuracy(pair_logits, target_pair, pair_mask)
    loss_pair_dynamic = loss_pair * 0.0
    pair_dynamic_acc = loss_pair.detach() * 0.0
    if pair_dynamic_logits is not None:
        if pair_logits is not None and pair_dynamic_logits.shape != pair_logits.shape:
            raise ValueError(
                "product_ar_flat_pair_dynamic_logits must match pair logits: "
                f"dynamic={tuple(pair_dynamic_logits.shape)} pair={tuple(pair_logits.shape)}"
            )
        if order_agnostic and pair_logits is not None and pair_target_sets is not None:
            loss_pair_dynamic = _masked_set_cross_entropy_weighted(
                pair_dynamic_logits,
                pair_target_sets,
                pair_mask,
                pair_locus_loss_weights,
            )
            pair_dynamic_acc = _masked_set_accuracy(pair_dynamic_logits, pair_target_sets, pair_mask)
        else:
            loss_pair_dynamic = _masked_cross_entropy_weighted(
                pair_dynamic_logits,
                target_pair,
                pair_mask,
                pair_locus_loss_weights,
            )
            pair_dynamic_acc = _masked_accuracy(pair_dynamic_logits, target_pair, pair_mask)
    loss_stop = _masked_cross_entropy(masked_token_logits, target_token, stop_mask)

    token_acc = _masked_accuracy(masked_token_logits, target_token, class_mask)
    if action_target_sets is not None:
        action_acc = _masked_set_accuracy(masked_token_logits, action_target_sets, action_mask)
        edit_action_acc = _masked_set_accuracy(masked_token_logits, action_target_sets, edit_action_mask)
    else:
        action_acc = _masked_accuracy(masked_token_logits, target_token, action_mask)
        edit_action_acc = _masked_accuracy(masked_token_logits, target_token, edit_action_mask)
    stop_acc = _masked_accuracy(masked_token_logits, target_token, stop_mask)

    loss_fused_pair_action = loss_token * 0.0
    fused_pair_action_acc = loss_token.detach() * 0.0
    fused_pair_action_steps = loss_token.detach() * 0.0
    fused_pair_action_enabled = (
        float(cfg.get("lambda_product_ar_fused_pair_action", 0.0) or 0.0) > 0.0
        or bool(cfg.get("log_product_ar_fused_pair_action_metrics", False))
    )
    if fused_pair_action_enabled and pair_logits is not None and steps >= 3:
        action_ids = list(FLAT_ACTION_TOKENS)
        if not bool(cfg.get("product_ar_allow_drop", cfg.get("allow_product_ar_drop", True))):
            action_ids = [token_id for token_id in action_ids if int(token_id) != FLAT_TOKEN_DROP]

        def _fused_loss_for(
            *,
            action_token: int,
            value_start: int,
            value_end: int,
            value_group: int,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            current_mask = (
                action_mask[:, :-2]
                & (target_token[:, :-2] == int(action_token))
                & valid[:, 1:-1]
                & is_pair[:, 1:-1]
                & valid[:, 2:]
                & (flat_token_to_group(target_token[:, 2:]) == int(value_group))
            )
            if not bool(current_mask.any()):
                z = loss_token * 0.0
                return z, z.detach(), z.detach()
            action_at_t = masked_token_logits[:, :-2, :]
            value_at_t = token_logits[:, :-2, int(value_start) : int(value_end)]
            pair_at_t = pair_logits[:, :-2, :]
            selected_action = action_at_t[current_mask]
            selected_value = value_at_t[current_mask]
            selected_pair = pair_at_t[current_mask]
            gold_pair = target_pair[:, 1:-1][current_mask].clamp(0, selected_pair.shape[-1] - 1)
            gold_value = (target_token[:, 2:][current_mask] - int(value_start)).clamp(
                0,
                max(0, int(value_end) - int(value_start) - 1),
            )
            pair_value_scores = selected_pair.unsqueeze(-1) + selected_value.unsqueeze(1)
            pair_value_lse = torch.logsumexp(pair_value_scores.reshape(pair_value_scores.shape[0], -1), dim=-1)
            action_score = selected_action[:, int(action_token)]
            fused_lse = action_score + pair_value_lse
            other_action_ids = [token_id for token_id in action_ids if int(token_id) != int(action_token)]
            if other_action_ids:
                other_scores = selected_action[:, torch.tensor(other_action_ids, device=device, dtype=torch.long)]
                denom = torch.logsumexp(torch.cat([other_scores, fused_lse.unsqueeze(-1)], dim=-1), dim=-1)
                max_other = other_scores.max(dim=-1).values
            else:
                denom = fused_lse
                max_other = fused_lse.new_full(fused_lse.shape, -1.0e9)
            gold_score = (
                action_score
                + selected_pair.gather(1, gold_pair.view(-1, 1)).squeeze(1)
                + selected_value.gather(1, gold_value.view(-1, 1)).squeeze(1)
            )
            loss = (denom - gold_score).mean()
            max_pair_value = action_score + pair_value_scores.reshape(pair_value_scores.shape[0], -1).max(dim=-1).values
            acc = (gold_score >= torch.maximum(max_other, max_pair_value) - 1.0e-6).to(dtype=loss_token.dtype).mean()
            count = loss_token.detach().new_tensor(float(current_mask.sum().detach().item()))
            return loss, acc.detach(), count

        fused_parts: list[torch.Tensor] = []
        fused_acc_parts: list[torch.Tensor] = []
        fused_count_parts: list[torch.Tensor] = []
        bond_fused_loss, bond_fused_acc, bond_fused_count = _fused_loss_for(
            action_token=FLAT_TOKEN_BOND,
            value_start=int(flat_token_offsets().bond),
            value_end=int(flat_token_offsets().charge),
            value_group=FLAT_GROUP_BOND_VALUE,
        )
        if float(bond_fused_count.detach().item()) > 0:
            fused_parts.append(bond_fused_loss)
            fused_acc_parts.append(bond_fused_acc)
            fused_count_parts.append(bond_fused_count)
        if bool(cfg.get("product_ar_fused_pair_include_stereo", True)):
            offsets = flat_token_offsets()
            stereo_fused_loss, stereo_fused_acc, stereo_fused_count = _fused_loss_for(
                action_token=FLAT_TOKEN_STEREO,
                value_start=int(offsets.stereo),
                value_end=int(offsets.atom),
                value_group=FLAT_GROUP_STEREO_VALUE,
            )
            if float(stereo_fused_count.detach().item()) > 0:
                fused_parts.append(stereo_fused_loss)
                fused_acc_parts.append(stereo_fused_acc)
                fused_count_parts.append(stereo_fused_count)
        if fused_parts:
            loss_fused_pair_action = torch.stack(fused_parts).mean()
            weights = torch.stack(fused_count_parts).to(dtype=loss_token.dtype)
            fused_pair_action_acc = (torch.stack(fused_acc_parts).to(dtype=loss_token.dtype) * weights).sum() / weights.sum().clamp_min(1.0)
            fused_pair_action_steps = weights.sum().detach()

    loss_quality = loss_token * 0.0
    quality_acc = loss_token.detach() * 0.0
    if "product_ar_quality_target" in batch:
        quality_logits = out.get("product_ar_final_quality_logits", out.get("product_ar_quality_logits"))
        if quality_logits is None:
            raise KeyError("batch has product_ar_quality_target but decoder did not return quality logits")
        quality_target = batch["product_ar_quality_target"].to(device=quality_logits.device, dtype=quality_logits.dtype)
        if quality_target.ndim > quality_logits.ndim:
            quality_target = quality_target.reshape_as(quality_logits)
        if quality_target.shape != quality_logits.shape:
            quality_target = quality_target.reshape(-1)[: quality_logits.numel()].reshape_as(quality_logits)
        loss_quality = F.binary_cross_entropy_with_logits(quality_logits.float(), quality_target.float()).to(
            dtype=loss_token.dtype
        )
        quality_acc = ((quality_logits.detach().sigmoid() >= 0.5) == (quality_target >= 0.5)).to(
            dtype=loss_token.dtype
        ).mean()

    loss_rc = loss_token * 0.0
    rc_f1 = loss_token.detach() * 0.0
    rc_precision = loss_token.detach() * 0.0
    rc_recall = loss_token.detach() * 0.0
    rc_positive_rate = loss_token.detach() * 0.0
    rc_pred_rate = loss_token.detach() * 0.0
    rc_topk_recall = loss_token.detach() * 0.0
    rc_logits = out.get("product_rc_logits")
    if rc_logits is not None and all(
        key in batch
        for key in (
            "product_ar_action_type",
            "product_ar_atom_i",
            "product_ar_atom_j",
            "product_ar_valid_mask",
        )
    ):
        rc_logits = rc_logits.to(device=device, dtype=token_logits.dtype)
        n_atoms = int(rc_logits.shape[-1])
        atom_valid_src = batch.get("R_atom_mask", out.get("R_atom_mask"))
        if atom_valid_src is None:
            atom_valid = torch.ones_like(rc_logits, dtype=torch.bool)
        else:
            atom_valid = atom_valid_src.to(device=device).bool()[:, :n_atoms]
        if "product_ar_has_supervision" in batch:
            atom_valid = atom_valid & batch["product_ar_has_supervision"].to(device=device).bool().view(-1, 1)
        rc_target = torch.zeros_like(atom_valid, dtype=torch.bool)
        action = batch["product_ar_action_type"].to(device=device).long()
        atom_i = batch["product_ar_atom_i"].to(device=device).long().clamp(0, max(0, n_atoms - 1))
        atom_j = batch["product_ar_atom_j"].to(device=device).long().clamp(0, max(0, n_atoms - 1))
        ar_valid = batch["product_ar_valid_mask"].to(device=device).bool()
        if "product_ar_has_supervision" in batch:
            ar_valid = ar_valid & batch["product_ar_has_supervision"].to(device=device).bool().view(-1, 1)
        non_stop = ar_valid & (action != AR_ACTION_STOP)
        two_atom = non_stop & ((action == AR_ACTION_BOND) | (action == AR_ACTION_STEREO))
        rows = torch.arange(action.shape[0], device=device).view(-1, 1).expand_as(action)
        if bool(non_stop.any()):
            rc_target[rows[non_stop], atom_i[non_stop]] = True
        if bool(two_atom.any()):
            rc_target[rows[two_atom], atom_j[two_atom]] = True
        pos_weight = float(cfg.get("product_ar_rc_pos_weight", cfg.get("product_rc_pos_weight", 8.0)) or 1.0)
        rc_values = F.binary_cross_entropy_with_logits(rc_logits.float(), rc_target.float(), reduction="none")
        rc_weights = torch.where(
            rc_target,
            torch.full_like(rc_logits, pos_weight, dtype=rc_logits.dtype),
            torch.ones_like(rc_logits, dtype=rc_logits.dtype),
        )
        rc_weights = rc_weights * atom_valid.to(dtype=rc_logits.dtype)
        loss_rc = (rc_values.to(dtype=rc_logits.dtype) * rc_weights).sum() / rc_weights.sum().clamp_min(1.0)
        threshold = float(cfg.get("product_ar_rc_threshold", cfg.get("product_rc_threshold", 0.5)) or 0.5)
        rc_pred = torch.sigmoid(rc_logits.detach()) >= threshold
        rc_tp = (rc_pred & rc_target & atom_valid).sum().to(dtype=loss_token.dtype)
        rc_fp = (rc_pred & (~rc_target) & atom_valid).sum().to(dtype=loss_token.dtype)
        rc_fn = ((~rc_pred) & rc_target & atom_valid).sum().to(dtype=loss_token.dtype)
        rc_precision = _safe_div(rc_tp, rc_tp + rc_fp)
        rc_recall = _safe_div(rc_tp, rc_tp + rc_fn)
        rc_f1 = _safe_div(2.0 * rc_precision * rc_recall, rc_precision + rc_recall)
        rc_positive_rate = (rc_target & atom_valid).sum().to(dtype=loss_token.dtype) / atom_valid.sum().to(
            dtype=loss_token.dtype
        ).clamp_min(1.0)
        rc_pred_rate = (rc_pred & atom_valid).sum().to(dtype=loss_token.dtype) / atom_valid.sum().to(
            dtype=loss_token.dtype
        ).clamp_min(1.0)
        topk = int(cfg.get("product_ar_rc_topk_metric_k", cfg.get("decode_rc_topk", 16)) or 16)
        if topk > 0 and n_atoms > 0:
            topk_eff = max(1, min(topk, n_atoms))
            masked_rc = rc_logits.detach().masked_fill(~atom_valid, -1.0e9)
            top_idx = masked_rc.topk(topk_eff, dim=-1).indices
            top_mask = torch.zeros_like(atom_valid)
            top_mask.scatter_(1, top_idx, True)
            rc_topk_recall = (top_mask & rc_target & atom_valid).sum().to(dtype=loss_token.dtype) / (
                rc_target & atom_valid
            ).sum().to(dtype=loss_token.dtype).clamp_min(1.0)

    loss_component = loss_token * 0.0
    component_acc = loss_token.detach() * 0.0
    component_largest_acc = loss_token.detach() * 0.0
    component_non_largest_rate = loss_token.detach() * 0.0
    component_hard_acc = loss_token.detach() * 0.0
    component_valid_mean = loss_token.detach() * 0.0
    component_logits = out.get("product_component_logits")
    if component_logits is not None and all(
        key in batch for key in ("product_component_target", "product_component_valid_mask")
    ):
        component_logits = component_logits.to(device=device, dtype=token_logits.dtype)
        comp_valid = batch["product_component_valid_mask"].to(device=device).bool()[:, : component_logits.shape[1]]
        comp_target = batch["product_component_target"].to(device=device).long().clamp(
            0,
            max(0, component_logits.shape[1] - 1),
        )
        row_valid = comp_valid.any(dim=-1)
        if "product_ar_has_supervision" in batch:
            row_valid = row_valid & batch["product_ar_has_supervision"].to(device=device).bool()
        if bool(row_valid.any()):
            masked_comp_logits = component_logits.masked_fill(~comp_valid, -1.0e9)
            comp_ce = F.cross_entropy(masked_comp_logits[row_valid].float(), comp_target[row_valid], reduction="none")
            comp_ce = comp_ce.to(dtype=token_logits.dtype)
            target_is_largest = batch.get("product_component_target_is_largest")
            if target_is_largest is None:
                target_largest = torch.ones_like(comp_ce, dtype=torch.bool)
            else:
                target_largest = target_is_largest.to(device=device).bool()[row_valid]
            hard_weight = max(1.0, float(cfg.get("product_component_non_largest_weight", 1.0) or 1.0))
            comp_weight = torch.where(
                target_largest,
                torch.ones_like(comp_ce),
                torch.full_like(comp_ce, hard_weight),
            )
            loss_component = (comp_ce * comp_weight).sum() / comp_weight.sum().clamp_min(1.0)
            comp_pred = masked_comp_logits.detach().argmax(dim=-1)
            component_acc = comp_pred[row_valid].eq(comp_target[row_valid]).to(dtype=token_logits.dtype).mean()
            if "product_component_largest_idx" in batch:
                largest_idx = batch["product_component_largest_idx"].to(device=device).long().clamp(
                    0,
                    max(0, component_logits.shape[1] - 1),
                )
                component_largest_acc = largest_idx[row_valid].eq(comp_target[row_valid]).to(
                    dtype=token_logits.dtype
                ).mean()
            non_largest = ~target_largest
            component_non_largest_rate = non_largest.to(dtype=token_logits.dtype).mean()
            if bool(non_largest.any()):
                component_hard_acc = comp_pred[row_valid][non_largest].eq(comp_target[row_valid][non_largest]).to(
                    dtype=token_logits.dtype
                ).mean()
            component_valid_mean = comp_valid[row_valid].to(dtype=token_logits.dtype).sum(dim=-1).mean()

    loss_pair_prior = loss_token * 0.0
    loss_pair_prior_listwise = loss_token * 0.0
    pair_prior_f1 = loss_token.detach() * 0.0
    pair_prior_precision = loss_token.detach() * 0.0
    pair_prior_recall = loss_token.detach() * 0.0
    pair_prior_pos_rate = loss_token.detach() * 0.0
    pair_prior_pred_rate = loss_token.detach() * 0.0
    pair_prior_top1_acc = loss_token.detach() * 0.0
    pair_prior_topk_recall = loss_token.detach() * 0.0
    loss_atom_prior = loss_token * 0.0
    loss_atom_prior_listwise = loss_token * 0.0
    atom_prior_f1 = loss_token.detach() * 0.0
    atom_prior_precision = loss_token.detach() * 0.0
    atom_prior_recall = loss_token.detach() * 0.0
    atom_prior_pos_rate = loss_token.detach() * 0.0
    atom_prior_pred_rate = loss_token.detach() * 0.0
    atom_prior_top1_acc = loss_token.detach() * 0.0
    atom_prior_topk_recall = loss_token.detach() * 0.0
    pair_prior_logits = out.get("product_ar_pair_locus_prior_logits")
    if pair_prior_logits is not None and all(
        key in batch for key in ("product_ar_action_type", "product_ar_atom_i", "product_ar_atom_j", "product_ar_valid_mask")
    ):
        pair_prior_logits = pair_prior_logits.to(device=device, dtype=token_logits.dtype)
        n_atoms = int(round(float(pair_prior_logits.shape[-1]) ** 0.5))
        if n_atoms * n_atoms == int(pair_prior_logits.shape[-1]):
            atom_valid_src = batch.get("R_atom_mask", out.get("R_atom_mask"))
            if atom_valid_src is None:
                atom_valid_prior = torch.ones((bsz, n_atoms), device=device, dtype=torch.bool)
            else:
                atom_valid_prior = atom_valid_src.to(device=device).bool()[:, :n_atoms]
            valid_pair_prior = atom_valid_prior[:, :, None] & atom_valid_prior[:, None, :]
            upper_prior = torch.triu(torch.ones((n_atoms, n_atoms), device=device, dtype=torch.bool), diagonal=1)
            valid_pair_flat = (valid_pair_prior & upper_prior.view(1, n_atoms, n_atoms)).reshape(bsz, n_atoms * n_atoms)
            pair_target = torch.zeros_like(valid_pair_flat, dtype=token_logits.dtype)
            action_gold = batch["product_ar_action_type"].to(device=device).long()
            ai_gold = batch["product_ar_atom_i"].to(device=device).long().clamp(0, max(0, n_atoms - 1))
            aj_gold = batch["product_ar_atom_j"].to(device=device).long().clamp(0, max(0, n_atoms - 1))
            valid_gold = batch["product_ar_valid_mask"].to(device=device).bool()
            if "product_ar_has_supervision" in batch:
                valid_gold = valid_gold & batch["product_ar_has_supervision"].to(device=device).bool().view(-1, 1)
            pair_gold_mask = valid_gold & ((action_gold == AR_ACTION_BOND) | (action_gold == AR_ACTION_STEREO))
            rows = torch.arange(action_gold.shape[0], device=device).view(-1, 1).expand_as(action_gold)
            if bool(pair_gold_mask.any()):
                lo = torch.minimum(ai_gold, aj_gold)
                hi = torch.maximum(ai_gold, aj_gold)
                pair_idx = lo * n_atoms + hi
                pair_target[rows[pair_gold_mask], pair_idx[pair_gold_mask]] = 1.0
            pos_weight = float(cfg.get("product_ar_pair_prior_pos_weight", 32.0) or 1.0)
            prior_loss_values = F.binary_cross_entropy_with_logits(
                pair_prior_logits.float(),
                pair_target.float(),
                reduction="none",
                pos_weight=pair_prior_logits.new_tensor(float(pos_weight)).float(),
            ).to(dtype=token_logits.dtype)
            prior_weight = valid_pair_flat.to(dtype=token_logits.dtype)
            loss_pair_prior = (prior_loss_values * prior_weight).sum() / prior_weight.sum().clamp_min(1.0)
            threshold = float(cfg.get("product_ar_pair_prior_threshold", 0.5) or 0.5)
            pred = torch.sigmoid(pair_prior_logits.detach()) >= threshold
            target_bool = pair_target.bool()
            tp = (pred & target_bool & valid_pair_flat).sum().to(dtype=token_logits.dtype)
            fp = (pred & (~target_bool) & valid_pair_flat).sum().to(dtype=token_logits.dtype)
            fn = ((~pred) & target_bool & valid_pair_flat).sum().to(dtype=token_logits.dtype)
            pair_prior_precision = _safe_div(tp, tp + fp)
            pair_prior_recall = _safe_div(tp, tp + fn)
            pair_prior_f1 = _safe_div(2.0 * pair_prior_precision * pair_prior_recall, pair_prior_precision + pair_prior_recall)
            pair_prior_pos_rate = (target_bool & valid_pair_flat).sum().to(dtype=token_logits.dtype) / valid_pair_flat.sum().to(
                dtype=token_logits.dtype
            ).clamp_min(1.0)
            pair_prior_pred_rate = (pred & valid_pair_flat).sum().to(dtype=token_logits.dtype) / valid_pair_flat.sum().to(
                dtype=token_logits.dtype
            ).clamp_min(1.0)
            gold_pair_flat = target_bool & valid_pair_flat
            row_has_gold = gold_pair_flat.any(dim=-1)
            if bool(row_has_gold.any()):
                masked_prior = pair_prior_logits.float().masked_fill(~valid_pair_flat, -1.0e9)
                pos_prior = pair_prior_logits.float().masked_fill(~gold_pair_flat, -1.0e9)
                listwise = torch.logsumexp(masked_prior[row_has_gold], dim=-1) - torch.logsumexp(
                    pos_prior[row_has_gold],
                    dim=-1,
                )
                loss_pair_prior_listwise = listwise.to(dtype=token_logits.dtype).mean()
                top1_idx = masked_prior.detach().argmax(dim=-1)
                top1_gold = gold_pair_flat.gather(1, top1_idx.view(-1, 1)).squeeze(1)
                pair_prior_top1_acc = top1_gold[row_has_gold].to(dtype=token_logits.dtype).mean()
                topk = int(cfg.get("product_ar_pair_prior_topk", cfg.get("decode_pair_topk", 16)) or 16)
                topk_eff = max(1, min(int(topk), int(masked_prior.shape[-1])))
                top_idx = masked_prior.detach().topk(topk_eff, dim=-1).indices
                top_mask = torch.zeros_like(gold_pair_flat)
                top_mask.scatter_(1, top_idx, True)
                pair_prior_topk_recall = (top_mask & gold_pair_flat).sum().to(dtype=token_logits.dtype) / gold_pair_flat.sum().to(
                    dtype=token_logits.dtype
                ).clamp_min(1.0)

    atom_prior_logits = out.get("product_ar_atom_locus_prior_logits")
    if atom_prior_logits is not None and all(
        key in batch for key in ("product_ar_action_type", "product_ar_atom_i", "product_ar_valid_mask")
    ):
        atom_prior_logits = atom_prior_logits.to(device=device, dtype=token_logits.dtype)
        if atom_prior_logits.ndim == 3:
            atom_prior_logits = atom_prior_logits[:, 0, :]
        if atom_prior_logits.ndim != 2:
            raise ValueError(f"product_ar_atom_locus_prior_logits must be [B,N] or [B,T,N], got {tuple(atom_prior_logits.shape)}")
        n_atoms = int(atom_prior_logits.shape[-1])
        atom_valid_src = batch.get("R_atom_mask", out.get("R_atom_mask"))
        if atom_valid_src is None:
            valid_atom_prior = torch.ones((bsz, n_atoms), device=device, dtype=torch.bool)
        else:
            valid_atom_prior = atom_valid_src.to(device=device).bool()[:, :n_atoms]
        atom_target = torch.zeros_like(valid_atom_prior, dtype=token_logits.dtype)
        action_gold = batch["product_ar_action_type"].to(device=device).long()
        ai_gold = batch["product_ar_atom_i"].to(device=device).long().clamp(0, max(0, n_atoms - 1))
        valid_gold = batch["product_ar_valid_mask"].to(device=device).bool()
        if "product_ar_has_supervision" in batch:
            valid_gold = valid_gold & batch["product_ar_has_supervision"].to(device=device).bool().view(-1, 1)
        atom_gold_mask = valid_gold & (
            (action_gold == AR_ACTION_CHARGE)
            | (action_gold == AR_ACTION_CHIRAL)
            | (action_gold == AR_ACTION_ATOM)
            | (action_gold == AR_ACTION_EXPLICIT_H)
        )
        rows = torch.arange(action_gold.shape[0], device=device).view(-1, 1).expand_as(action_gold)
        if bool(atom_gold_mask.any()):
            atom_target[rows[atom_gold_mask], ai_gold[atom_gold_mask]] = 1.0
        pos_weight = float(cfg.get("product_ar_atom_prior_pos_weight", 16.0) or 1.0)
        atom_prior_loss_values = F.binary_cross_entropy_with_logits(
            atom_prior_logits.float(),
            atom_target.float(),
            reduction="none",
            pos_weight=atom_prior_logits.new_tensor(float(pos_weight)).float(),
        ).to(dtype=token_logits.dtype)
        atom_prior_weight = valid_atom_prior.to(dtype=token_logits.dtype)
        loss_atom_prior = (atom_prior_loss_values * atom_prior_weight).sum() / atom_prior_weight.sum().clamp_min(1.0)
        threshold = float(cfg.get("product_ar_atom_prior_threshold", 0.5) or 0.5)
        pred = torch.sigmoid(atom_prior_logits.detach()) >= threshold
        target_bool = atom_target.bool()
        tp = (pred & target_bool & valid_atom_prior).sum().to(dtype=token_logits.dtype)
        fp = (pred & (~target_bool) & valid_atom_prior).sum().to(dtype=token_logits.dtype)
        fn = ((~pred) & target_bool & valid_atom_prior).sum().to(dtype=token_logits.dtype)
        atom_prior_precision = _safe_div(tp, tp + fp)
        atom_prior_recall = _safe_div(tp, tp + fn)
        atom_prior_f1 = _safe_div(2.0 * atom_prior_precision * atom_prior_recall, atom_prior_precision + atom_prior_recall)
        atom_prior_pos_rate = (target_bool & valid_atom_prior).sum().to(dtype=token_logits.dtype) / valid_atom_prior.sum().to(
            dtype=token_logits.dtype
        ).clamp_min(1.0)
        atom_prior_pred_rate = (pred & valid_atom_prior).sum().to(dtype=token_logits.dtype) / valid_atom_prior.sum().to(
            dtype=token_logits.dtype
        ).clamp_min(1.0)
        gold_atom = target_bool & valid_atom_prior
        row_has_gold = gold_atom.any(dim=-1)
        if bool(row_has_gold.any()):
            masked_prior = atom_prior_logits.float().masked_fill(~valid_atom_prior, -1.0e9)
            pos_prior = atom_prior_logits.float().masked_fill(~gold_atom, -1.0e9)
            listwise = torch.logsumexp(masked_prior[row_has_gold], dim=-1) - torch.logsumexp(
                pos_prior[row_has_gold],
                dim=-1,
            )
            loss_atom_prior_listwise = listwise.to(dtype=token_logits.dtype).mean()
            top1_idx = masked_prior.detach().argmax(dim=-1)
            top1_gold = gold_atom.gather(1, top1_idx.view(-1, 1)).squeeze(1)
            atom_prior_top1_acc = top1_gold[row_has_gold].to(dtype=token_logits.dtype).mean()
            topk = int(cfg.get("product_ar_atom_prior_topk", cfg.get("decode_atom_topk", 16)) or 16)
            topk_eff = max(1, min(int(topk), int(masked_prior.shape[-1])))
            top_idx = masked_prior.detach().topk(topk_eff, dim=-1).indices
            top_mask = torch.zeros_like(gold_atom)
            top_mask.scatter_(1, top_idx, True)
            atom_prior_topk_recall = (top_mask & gold_atom).sum().to(dtype=token_logits.dtype) / gold_atom.sum().to(
                dtype=token_logits.dtype
            ).clamp_min(1.0)

    gold_counts: dict[str, torch.Tensor] = {}
    pred_counts: dict[str, torch.Tensor] = {}
    if "product_ar_action_type" in batch and "product_ar_valid_mask" in batch:
        action_gold = batch["product_ar_action_type"].to(device=device).long()
        valid_gold = batch["product_ar_valid_mask"].to(device=device).bool()
        if "product_ar_has_supervision" in batch:
            valid_gold = valid_gold & batch["product_ar_has_supervision"].to(device=device).bool().view(-1, 1)
        denom = token_logits.new_tensor(float(max(int(action_gold.shape[0]), 1)))
        for name, action_id in (
            ("bond", AR_ACTION_BOND),
            ("charge", AR_ACTION_CHARGE),
            ("chiral", AR_ACTION_CHIRAL),
            ("stereo", AR_ACTION_STEREO),
            ("drop", AR_ACTION_ATOM),
            ("explicit_h", AR_ACTION_EXPLICIT_H),
        ):
            gold_counts[name] = (valid_gold & (action_gold == int(action_id))).to(dtype=token_logits.dtype).sum() / denom
    pred_action_token = masked_token_logits.detach().argmax(dim=-1)
    denom = token_logits.new_tensor(float(max(int(bsz), 1)))
    for name, token_id in (
        ("stop", FLAT_TOKEN_STOP),
        ("bond", FLAT_TOKEN_BOND),
        ("charge", FLAT_TOKEN_CHARGE),
        ("chiral", FLAT_TOKEN_CHIRAL),
        ("stereo", FLAT_TOKEN_STEREO),
        ("drop", FLAT_TOKEN_DROP),
        ("explicit_h", FLAT_TOKEN_EXPLICIT_H),
    ):
        pred_counts[name] = (action_mask & (pred_action_token == int(token_id))).to(dtype=token_logits.dtype).sum() / denom

    lambda_action = float(cfg.get("lambda_product_ar_action", 1.0))
    lambda_locus = float(cfg.get("lambda_product_ar_locus", cfg.get("lambda_product_ar_pointer", 1.0)))
    lambda_pair_locus = float(cfg.get("lambda_product_ar_pair_locus", lambda_locus))
    lambda_atom_locus = float(cfg.get("lambda_product_ar_atom_locus", lambda_locus))
    lambda_value = float(cfg.get("lambda_product_ar_value", 1.0))
    lambda_stop = float(cfg.get("lambda_product_ar_stop", 0.0) or 0.0)
    lambda_quality = float(cfg.get("lambda_product_ar_quality", 0.0) or 0.0)
    lambda_rc = float(cfg.get("lambda_product_ar_rc_bce", cfg.get("lambda_product_rc_bce", 0.0)) or 0.0)
    lambda_component = float(cfg.get("lambda_product_component_ce", cfg.get("lambda_product_ar_component_ce", 0.0)) or 0.0)
    lambda_pair_prior = float(cfg.get("lambda_product_ar_pair_prior_bce", 0.0) or 0.0)
    lambda_pair_prior_listwise = float(cfg.get("lambda_product_ar_pair_prior_listwise", 0.0) or 0.0)
    lambda_atom_prior = float(cfg.get("lambda_product_ar_atom_prior_bce", 0.0) or 0.0)
    lambda_atom_prior_listwise = float(cfg.get("lambda_product_ar_atom_prior_listwise", 0.0) or 0.0)
    lambda_fused_pair_action = float(cfg.get("lambda_product_ar_fused_pair_action", 0.0) or 0.0)
    total = (
        lambda_action * loss_action
        + lambda_atom_locus * loss_pointer
        + lambda_pair_locus * loss_pair
        + lambda_pointer_dynamic * loss_pointer_dynamic
        + lambda_pair_dynamic * loss_pair_dynamic
        + lambda_value * loss_value
        + lambda_stop * loss_stop
        + lambda_quality * loss_quality
        + lambda_rc * loss_rc
        + lambda_component * loss_component
        + lambda_pair_prior * loss_pair_prior
        + lambda_pair_prior_listwise * loss_pair_prior_listwise
        + lambda_atom_prior * loss_atom_prior
        + lambda_atom_prior_listwise * loss_atom_prior_listwise
        + lambda_fused_pair_action * loss_fused_pair_action
    )

    valid_count = valid.to(dtype=loss_token.dtype).sum()
    class_count = class_mask.to(dtype=loss_token.dtype).sum()
    pointer_count = pointer_mask.to(dtype=loss_token.dtype).sum()
    pair_count = pair_mask.to(dtype=loss_token.dtype).sum()
    edit_count = edit_action_mask.to(dtype=loss_token.dtype).sum()
    flat_token_count_mean = loss_token.detach() * 0.0
    if "product_ar_flat_token_count" in batch:
        flat_token_count_mean = batch["product_ar_flat_token_count"].to(device=device, dtype=loss_token.dtype).float().mean()
    metrics = {
        "loss": total,
        "loss_product_ar_total": total,
        "loss_product_ar_flat_token_ce": loss_token,
        "loss_product_ar_flat_pointer_ce": loss_pointer,
        "loss_product_ar_flat_pair_ce": loss_pair,
        "loss_product_ar_pointer_dynamic_ce": loss_pointer_dynamic,
        "loss_product_ar_pair_dynamic_ce": loss_pair_dynamic,
        "loss_product_ar_action_ce": loss_action,
        "loss_product_ar_stop_ce": loss_stop,
        "loss_product_ar_pair_locus_ce": loss_pair,
        "loss_product_ar_atom_locus_ce": loss_pointer,
        "loss_product_ar_value_ce": loss_value,
        "loss_product_ar_quality_bce": loss_quality,
        "loss_product_ar_rc_bce": loss_rc,
        "loss_product_component_ce": loss_component,
        "loss_product_ar_pair_prior_bce": loss_pair_prior,
        "loss_product_ar_pair_prior_listwise": loss_pair_prior_listwise,
        "loss_product_ar_atom_prior_bce": loss_atom_prior,
        "loss_product_ar_atom_prior_listwise": loss_atom_prior_listwise,
        "loss_product_ar_fused_pair_action_ce": loss_fused_pair_action,
        "product_ar_flat_token_acc": token_acc.detach(),
        "product_ar_flat_pointer_acc": pointer_acc.detach(),
        "product_ar_flat_pair_acc": pair_acc.detach(),
        "product_ar_pointer_dynamic_acc": pointer_dynamic_acc.detach(),
        "product_ar_pair_dynamic_acc": pair_dynamic_acc.detach(),
        "product_ar_action_acc": action_acc.detach(),
        "product_ar_edit_action_acc": edit_action_acc.detach(),
        "product_ar_stop_acc": stop_acc.detach(),
        "product_ar_pair_locus_acc": pair_acc.detach(),
        "product_ar_atom_locus_acc": pointer_acc.detach(),
        "product_ar_value_acc": value_acc.detach(),
        "product_ar_value_as_head_used": loss_token.detach().new_tensor(1.0 if value_as_head else 0.0),
        "product_ar_order_agnostic_used": loss_token.detach().new_tensor(1.0 if order_agnostic else 0.0),
        "product_ar_stop_when_done_used": loss_token.detach().new_tensor(1.0 if stop_when_done else 0.0),
        "product_ar_flat_token_count_mean": flat_token_count_mean.detach(),
        "product_ar_quality_acc": quality_acc.detach(),
        "product_ar_rc_F1": rc_f1.detach(),
        "product_ar_rc_precision": rc_precision.detach(),
        "product_ar_rc_recall": rc_recall.detach(),
        "product_ar_rc_positive_rate": rc_positive_rate.detach(),
        "product_ar_rc_pred_rate": rc_pred_rate.detach(),
        "product_ar_rc_topk_recall": rc_topk_recall.detach(),
        "product_ar_rc_gate_allowed_rate": rc_gate_allowed_rate.detach(),
        "product_ar_rc_gate_train_allowed_rate": rc_gate_train_allowed_rate.detach(),
        "product_ar_rc_gate_gold_recall": rc_gate_gold_recall.detach(),
        "product_ar_rc_pair_gate_allowed_rate": rc_pair_gate_allowed_rate.detach(),
        "product_ar_rc_pair_gate_gold_recall": rc_pair_gate_gold_recall.detach(),
        "product_ar_rc_bias_used": rc_bias_used.detach(),
        "product_ar_rc_bias_weight": rc_bias_weight_metric.detach(),
        "product_ar_rc_atom_bias_weight": rc_atom_bias_weight_metric.detach(),
        "product_ar_rc_pair_bias_weight": rc_pair_bias_weight_metric.detach(),
        "product_ar_no_repeat_action_pair_used": no_repeat_action_pair_used.detach(),
        "product_ar_no_repeat_action_pair_blocked": no_repeat_action_pair_blocked.detach(),
        "product_ar_no_repeat_action_pair_label_violations": no_repeat_action_pair_label_violations.detach(),
        "product_ar_no_repeat_action_atom_used": no_repeat_action_atom_used.detach(),
        "product_ar_no_repeat_action_atom_blocked": no_repeat_action_atom_blocked.detach(),
        "product_ar_no_repeat_action_atom_label_violations": no_repeat_action_atom_label_violations.detach(),
        "product_component_acc": component_acc.detach(),
        "product_component_largest_baseline_acc": component_largest_acc.detach(),
        "product_component_non_largest_rate": component_non_largest_rate.detach(),
        "product_component_hard_acc": component_hard_acc.detach(),
        "product_component_valid_components_mean": component_valid_mean.detach(),
        "product_ar_pair_prior_F1": pair_prior_f1.detach(),
        "product_ar_pair_prior_precision": pair_prior_precision.detach(),
        "product_ar_pair_prior_recall": pair_prior_recall.detach(),
        "product_ar_pair_prior_positive_rate": pair_prior_pos_rate.detach(),
        "product_ar_pair_prior_pred_rate": pair_prior_pred_rate.detach(),
        "product_ar_pair_prior_top1_acc": pair_prior_top1_acc.detach(),
        "product_ar_pair_prior_topk_recall": pair_prior_topk_recall.detach(),
        "product_ar_atom_prior_F1": atom_prior_f1.detach(),
        "product_ar_atom_prior_precision": atom_prior_precision.detach(),
        "product_ar_atom_prior_recall": atom_prior_recall.detach(),
        "product_ar_atom_prior_positive_rate": atom_prior_pos_rate.detach(),
        "product_ar_atom_prior_pred_rate": atom_prior_pred_rate.detach(),
        "product_ar_atom_prior_top1_acc": atom_prior_top1_acc.detach(),
        "product_ar_atom_prior_topk_recall": atom_prior_topk_recall.detach(),
        "product_ar_fused_pair_action_acc": fused_pair_action_acc.detach(),
        "product_ar_fused_pair_action_steps": fused_pair_action_steps.detach(),
        "product_ar_pair_action_bias_used": out.get(
            "product_ar_pair_action_bias_used",
            loss_token.detach() * 0.0,
        ).detach(),
        "product_ar_pair_action_bias_mean": out.get(
            "product_ar_pair_action_bias_mean",
            loss_token.detach() * 0.0,
        ).detach(),
        "product_ar_valid_steps": valid_count.detach(),
        "product_ar_flat_token_steps": class_count.detach(),
        "product_ar_pointer_steps": pointer_count.detach(),
        "product_ar_pair_steps": pair_count.detach(),
        "product_ar_edit_steps": edit_count.detach(),
        "product_ar_scheduled_sampling_prob": out.get(
            "product_ar_scheduled_sampling_prob",
            loss_token.detach() * 0.0,
        ).detach(),
        "product_ts_guidance_used": out.get("product_ts_guidance_used", loss_token.detach() * 0.0).detach(),
    }
    for name, value in gold_counts.items():
        metrics[f"product_ar_gold_{name}_steps"] = value.detach()
    for name, value in pred_counts.items():
        metrics[f"product_ar_pred_{name}_steps"] = value.detach()
    if "product_ar_mapped_label_available" in batch:
        metrics["product_ar_mapped_label_available"] = batch["product_ar_mapped_label_available"].to(
            device=device,
            dtype=loss_token.dtype,
        ).mean().detach()
    if "product_ar_mapped_label_success" in batch:
        metrics["product_ar_mapped_label_success"] = batch["product_ar_mapped_label_success"].to(
            device=device,
            dtype=loss_token.dtype,
        ).mean().detach()
    return metrics


def compute_product_ar_edit_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    cfg: dict[str, Any] | None = None,
) -> dict[str, torch.Tensor]:
    cfg = cfg or {}
    if "product_ar_flat_token_logits" in out:
        return _compute_product_ar_flat_edit_loss(out, batch, cfg)
    required = (
        "product_ar_action_type_logits",
        "product_ar_pair_select_logits",
        "product_ar_atom_select_logits",
        "product_ar_bond_value_logits",
        "product_ar_charge_value_logits",
        "product_ar_chiral_value_logits",
        "product_ar_stereo_value_logits",
        "product_ar_atom_value_logits",
        "product_ar_explicit_h_value_logits",
    )
    for key in required:
        if key not in out:
            raise KeyError(f"missing AR decoder output {key!r}")
    for key in ("product_ar_action_type", "product_ar_atom_i", "product_ar_atom_j", "product_ar_value"):
        if key not in batch:
            raise KeyError(f"missing Product AR teacher label {key!r}")

    action_logits = out["product_ar_action_type_logits"]
    bsz, steps, _ = action_logits.shape
    device = action_logits.device
    target_action = batch["product_ar_action_type"].to(device=device).long()[:, :steps]
    atom_i = batch["product_ar_atom_i"].to(device=device).long()[:, :steps]
    atom_j = batch["product_ar_atom_j"].to(device=device).long()[:, :steps]
    target_value = batch["product_ar_value"].to(device=device).long()[:, :steps]
    valid = batch.get("product_ar_valid_mask")
    if valid is None:
        valid = torch.ones((bsz, steps), device=device, dtype=torch.bool)
    else:
        valid = valid.to(device=device).bool()[:, :steps]
    if "product_ar_has_supervision" in batch:
        valid = valid & batch["product_ar_has_supervision"].to(device=device).bool().view(-1, 1)

    loss_action = _masked_cross_entropy(action_logits, target_action, valid)
    action_acc = _masked_accuracy(action_logits, target_action, valid)
    stop_mask = valid & (target_action == AR_ACTION_STOP)
    edit_mask = valid & (target_action != AR_ACTION_STOP)
    stop_acc = _masked_accuracy(action_logits, target_action, stop_mask)
    edit_action_acc = _masked_accuracy(action_logits, target_action, edit_mask)

    n = int(out["product_ar_pair_select_logits"].shape[-1])
    ai = torch.minimum(atom_i.clamp(0, n - 1), atom_j.clamp(0, n - 1))
    aj = torch.maximum(atom_i.clamp(0, n - 1), atom_j.clamp(0, n - 1))
    target_pair = ai * n + aj
    rows = torch.arange(bsz * steps, device=device)
    upper = torch.triu(torch.ones((n, n), device=device, dtype=torch.bool), diagonal=1).view(1, 1, n, n)

    pair_action_mask = valid & ((target_action == AR_ACTION_BOND) | (target_action == AR_ACTION_STEREO))
    pair_logits = out["product_ar_pair_select_logits"][:, :steps].masked_fill(~upper, -1.0e9)
    pair_logits_flat = pair_logits.reshape(bsz, steps, n * n)
    loss_pair_locus = _masked_cross_entropy(pair_logits_flat, target_pair, pair_action_mask)
    pair_locus_acc = _masked_accuracy(pair_logits_flat, target_pair, pair_action_mask)

    atom_action_mask = valid & (
        (target_action == AR_ACTION_CHARGE)
        | (target_action == AR_ACTION_CHIRAL)
        | (target_action == AR_ACTION_ATOM)
        | (target_action == AR_ACTION_EXPLICIT_H)
    )
    target_atom = atom_i.clamp(0, n - 1)
    atom_logits = out["product_ar_atom_select_logits"][:, :steps]
    loss_atom_locus = _masked_cross_entropy(atom_logits, target_atom, atom_action_mask)
    atom_locus_acc = _masked_accuracy(atom_logits, target_atom, atom_action_mask)

    def _select_pair_value_logits(name: str) -> torch.Tensor:
        logits = out[name][:, :steps]
        classes = int(logits.shape[-1])
        return logits.reshape(bsz * steps, n * n, classes)[rows, target_pair.reshape(-1)].reshape(bsz, steps, classes)

    def _select_atom_value_logits(name: str) -> torch.Tensor:
        logits = out[name][:, :steps]
        classes = int(logits.shape[-1])
        return logits.reshape(bsz * steps, n, classes)[rows, target_atom.reshape(-1)].reshape(bsz, steps, classes)

    bond_mask = valid & (target_action == AR_ACTION_BOND)
    charge_mask = valid & (target_action == AR_ACTION_CHARGE)
    chiral_mask = valid & (target_action == AR_ACTION_CHIRAL)
    stereo_mask = valid & (target_action == AR_ACTION_STEREO)
    atom_mask = valid & (target_action == AR_ACTION_ATOM)
    explicit_h_mask = valid & (target_action == AR_ACTION_EXPLICIT_H)
    bond_value_logits = _select_pair_value_logits("product_ar_bond_value_logits")
    charge_value_logits = _select_atom_value_logits("product_ar_charge_value_logits")
    chiral_value_logits = _select_atom_value_logits("product_ar_chiral_value_logits")
    stereo_value_logits = _select_pair_value_logits("product_ar_stereo_value_logits")
    atom_value_logits = _select_atom_value_logits("product_ar_atom_value_logits")
    explicit_h_value_logits = _select_atom_value_logits("product_ar_explicit_h_value_logits")
    loss_bond_value = _masked_cross_entropy(bond_value_logits, target_value.clamp(0, bond_value_logits.shape[-1] - 1), bond_mask)
    loss_charge_value = _masked_cross_entropy(
        charge_value_logits,
        target_value.clamp(0, charge_value_logits.shape[-1] - 1),
        charge_mask,
    )
    loss_chiral_value = _masked_cross_entropy(
        chiral_value_logits,
        target_value.clamp(0, chiral_value_logits.shape[-1] - 1),
        chiral_mask,
    )
    loss_stereo_value = _masked_cross_entropy(
        stereo_value_logits,
        target_value.clamp(0, stereo_value_logits.shape[-1] - 1),
        stereo_mask,
    )
    loss_atom_value = _masked_cross_entropy(atom_value_logits, target_value.clamp(0, 1), atom_mask)
    loss_explicit_h_value = _masked_cross_entropy(
        explicit_h_value_logits,
        target_value.clamp(0, explicit_h_value_logits.shape[-1] - 1),
        explicit_h_mask,
    )
    value_losses = torch.stack(
        [loss_bond_value, loss_charge_value, loss_chiral_value, loss_stereo_value, loss_atom_value, loss_explicit_h_value]
    )
    loss_value = value_losses.mean()
    value_acc_parts = [
        _masked_accuracy(bond_value_logits, target_value.clamp(0, bond_value_logits.shape[-1] - 1), bond_mask),
        _masked_accuracy(charge_value_logits, target_value.clamp(0, charge_value_logits.shape[-1] - 1), charge_mask),
        _masked_accuracy(chiral_value_logits, target_value.clamp(0, chiral_value_logits.shape[-1] - 1), chiral_mask),
        _masked_accuracy(stereo_value_logits, target_value.clamp(0, stereo_value_logits.shape[-1] - 1), stereo_mask),
        _masked_accuracy(atom_value_logits, target_value.clamp(0, 1), atom_mask),
        _masked_accuracy(
            explicit_h_value_logits,
            target_value.clamp(0, explicit_h_value_logits.shape[-1] - 1),
            explicit_h_mask,
        ),
    ]
    value_acc = torch.stack(value_acc_parts).mean()

    loss_quality = loss_action * 0.0
    quality_acc = loss_action.detach() * 0.0
    if "product_ar_quality_target" in batch:
        quality_logits = out.get("product_ar_final_quality_logits", out.get("product_ar_quality_logits"))
        if quality_logits is None:
            raise KeyError("batch has product_ar_quality_target but decoder did not return quality logits")
        quality_target = batch["product_ar_quality_target"].to(device=quality_logits.device, dtype=quality_logits.dtype)
        if quality_target.ndim == 1:
            quality_target = quality_target[:, None].expand(-1, quality_logits.shape[-1])
        loss_quality = F.binary_cross_entropy_with_logits(quality_logits.float(), quality_target.float()).to(
            dtype=loss_action.dtype
        )
        quality_acc = ((quality_logits.detach().sigmoid() >= 0.5) == (quality_target >= 0.5)).to(
            dtype=loss_action.dtype
        ).mean()

    lambda_action = float(cfg.get("lambda_product_ar_action", 1.0))
    lambda_locus = float(cfg.get("lambda_product_ar_locus", 1.0))
    lambda_value = float(cfg.get("lambda_product_ar_value", 1.0))
    lambda_quality = float(cfg.get("lambda_product_ar_quality", 0.0) or 0.0)
    total = (
        lambda_action * loss_action
        + lambda_locus * (loss_pair_locus + loss_atom_locus)
        + lambda_value * loss_value
        + lambda_quality * loss_quality
    )
    valid_count = valid.to(dtype=loss_action.dtype).sum()
    edit_count = edit_mask.to(dtype=loss_action.dtype).sum()
    pair_count = pair_action_mask.to(dtype=loss_action.dtype).sum()
    atom_count = atom_action_mask.to(dtype=loss_action.dtype).sum()
    metrics = {
        "loss": total,
        "loss_product_ar_total": total,
        "loss_product_ar_action_ce": loss_action,
        "loss_product_ar_pair_locus_ce": loss_pair_locus,
        "loss_product_ar_atom_locus_ce": loss_atom_locus,
        "loss_product_ar_value_ce": loss_value,
        "loss_product_ar_bond_value_ce": loss_bond_value,
        "loss_product_ar_charge_value_ce": loss_charge_value,
        "loss_product_ar_chiral_value_ce": loss_chiral_value,
        "loss_product_ar_stereo_value_ce": loss_stereo_value,
        "loss_product_ar_atom_value_ce": loss_atom_value,
        "loss_product_ar_explicit_h_value_ce": loss_explicit_h_value,
        "loss_product_ar_quality_bce": loss_quality,
        "product_ar_action_acc": action_acc.detach(),
        "product_ar_edit_action_acc": edit_action_acc.detach(),
        "product_ar_stop_acc": stop_acc.detach(),
        "product_ar_pair_locus_acc": pair_locus_acc.detach(),
        "product_ar_atom_locus_acc": atom_locus_acc.detach(),
        "product_ar_value_acc": value_acc.detach(),
        "product_ar_quality_acc": quality_acc.detach(),
        "product_ar_valid_steps": valid_count.detach(),
        "product_ar_edit_steps": edit_count.detach(),
        "product_ar_pair_steps": pair_count.detach(),
        "product_ar_atom_steps": atom_count.detach(),
        "product_ar_explicit_h_steps": explicit_h_mask.to(dtype=loss_action.dtype).sum().detach(),
        "product_ts_guidance_used": out.get("product_ts_guidance_used", loss_action.detach() * 0.0).detach(),
    }
    if "product_ar_mapped_label_available" in batch:
        metrics["product_ar_mapped_label_available"] = batch["product_ar_mapped_label_available"].to(
            device=device,
            dtype=loss_action.dtype,
        ).mean().detach()
    if "product_ar_mapped_label_success" in batch:
        metrics["product_ar_mapped_label_success"] = batch["product_ar_mapped_label_success"].to(
            device=device,
            dtype=loss_action.dtype,
        ).mean().detach()
    return metrics


def _binary_pair_loss_with_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    loss_type: str = "bce",
    gamma_pos: float = 0.0,
    gamma_neg: float = 0.0,
    pos_weight: float = 1.0,
) -> torch.Tensor:
    values = F.binary_cross_entropy_with_logits(
        logits.float(),
        target.to(dtype=torch.float32),
        reduction="none",
    ).to(dtype=logits.dtype)
    if pos_weight != 1.0:
        values = torch.where(target.bool(), values * float(pos_weight), values)
    kind = str(loss_type or "bce").lower()
    if kind in {"bce", "binary_cross_entropy"}:
        return values
    prob = torch.sigmoid(logits.float()).to(dtype=logits.dtype).clamp(1.0e-6, 1.0 - 1.0e-6)
    pt = torch.where(target.bool(), prob, 1.0 - prob)
    if kind in {"focal", "binary_focal"}:
        gamma = float(gamma_pos if gamma_pos > 0.0 else gamma_neg)
        return values * (1.0 - pt).pow(gamma)
    if kind in {"asymmetric_focal", "asym_focal", "asymmetric"}:
        gamma = torch.where(
            target.bool(),
            logits.new_full(logits.shape, float(gamma_pos)),
            logits.new_full(logits.shape, float(gamma_neg)),
        )
        return values * (1.0 - pt).pow(gamma)
    raise ValueError(f"unsupported binary Product change loss type: {loss_type}")


def _reduce_binary_change_loss(
    values: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
    *,
    balance: bool = False,
    positive_loss_weight: float = 1.0,
    negative_loss_weight: float = 1.0,
) -> torch.Tensor:
    if values.numel() == 0:
        return values.sum() * 0.0
    weights = weights.to(device=values.device, dtype=values.dtype)
    if not bool(balance):
        return (values * weights).sum() / weights.sum().clamp_min(1.0)
    target_bool = target.bool()
    pos = target_bool
    neg = ~target_bool
    zero = values.sum() * 0.0
    pos_loss = (values[pos] * weights[pos]).sum() / weights[pos].sum().clamp_min(1.0) if bool(pos.any()) else zero
    neg_loss = (values[neg] * weights[neg]).sum() / weights[neg].sum().clamp_min(1.0) if bool(neg.any()) else zero
    return float(positive_loss_weight) * pos_loss + float(negative_loss_weight) * neg_loss


def _select_topk_mask(scores: torch.Tensor, eligible: torch.Tensor, k: int) -> torch.Tensor:
    if k <= 0 or scores.numel() == 0:
        return torch.zeros_like(eligible, dtype=torch.bool)
    flat_scores = scores.masked_fill(~eligible, -1.0e9).flatten(1)
    k_eff = min(int(k), flat_scores.shape[1])
    if k_eff <= 0:
        return torch.zeros_like(eligible, dtype=torch.bool)
    values, indices = torch.topk(flat_scores, k=k_eff, dim=1)
    selected = torch.zeros_like(flat_scores, dtype=torch.bool)
    selected.scatter_(1, indices, values > -1.0e8)
    return selected.view_as(eligible)


def _ranking_loss(
    scores: torch.Tensor,
    positives: torch.Tensor,
    negatives: torch.Tensor,
    *,
    margin: float,
) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    for bidx in range(scores.shape[0]):
        pos = scores[bidx][positives[bidx]]
        neg = scores[bidx][negatives[bidx]]
        if pos.numel() == 0 or neg.numel() == 0:
            continue
        losses.append(torch.relu(float(margin) - pos[:, None] + neg[None, :]).mean())
    if not losses:
        return scores.sum() * 0.0
    return torch.stack(losses).mean()


def _editset_ranking_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    r_bond: torch.Tensor,
    true_changed: torch.Tensor,
    valid: torch.Tensor,
    *,
    margin: float,
    max_k: int,
) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    class_idx = torch.arange(logits.shape[-1], device=logits.device).view(1, 1, 1, -1)
    same_logit = logits.gather(-1, r_bond.unsqueeze(-1)).squeeze(-1)
    target_logit = logits.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    target_margin = target_logit - same_logit
    change_logit = torch.logsumexp(logits.masked_fill(class_idx == r_bond.unsqueeze(-1), -1.0e9), dim=-1) - same_logit
    for bidx in range(logits.shape[0]):
        gold_mask = true_changed[bidx] & valid[bidx]
        k = int(gold_mask.sum().clamp_min(0).item())
        if k <= 0:
            continue
        k = min(k, max(1, int(max_k)))
        gold_scores = target_margin[bidx][gold_mask]
        if gold_scores.numel() > k:
            gold_score = torch.topk(gold_scores, k=k, largest=False).values.sum()
        else:
            gold_score = gold_scores.sum()
        negative_mask = valid[bidx] & ~true_changed[bidx]
        neg_scores = change_logit[bidx][negative_mask]
        if neg_scores.numel() == 0:
            continue
        neg_score = torch.topk(neg_scores, k=min(k, int(neg_scores.numel()))).values.sum()
        losses.append(torch.relu(float(margin) - gold_score + neg_score))
    if not losses:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()


def _pool_coverage_loss(
    gold_score: torch.Tensor,
    candidate_score: torch.Tensor,
    gold_mask: torch.Tensor,
    candidate_mask: torch.Tensor,
    valid: torch.Tensor,
    *,
    k_values: tuple[int, ...],
    margin: float,
    prefix: str,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Push every gold edit pair above the top-K non-gold candidate cutoff."""
    zero = gold_score.sum() * 0.0
    losses: list[torch.Tensor] = []
    metrics: dict[str, list[torch.Tensor]] = {}
    rank_chunks: list[torch.Tensor] = []
    k_values = tuple(max(1, int(k)) for k in k_values if int(k) > 0)
    if not k_values:
        return zero, {}
    for bidx in range(gold_score.shape[0]):
        gold = gold_mask[bidx] & valid[bidx]
        if not bool(gold.any()):
            continue
        candidates = candidate_mask[bidx] & valid[bidx] & ~gold
        gold_vals = gold_score[bidx][gold]
        cand_vals = candidate_score[bidx][candidates]
        if cand_vals.numel() == 0:
            rank = torch.ones_like(gold_vals.detach(), dtype=gold_score.dtype)
            rank_chunks.append(rank)
            for k in k_values:
                metrics.setdefault(f"{prefix}_gold_pair_recall_top{k}", []).append(gold_vals.new_tensor(1.0))
                metrics.setdefault(f"{prefix}_all_gold_in_top{k}", []).append(gold_vals.new_tensor(1.0))
            losses.append(zero)
            continue
        rank = 1.0 + (cand_vals.detach().view(1, -1) > gold_vals.detach().view(-1, 1)).sum(dim=1).to(dtype=gold_score.dtype)
        rank_chunks.append(rank)
        for k in k_values:
            kk = min(int(k), int(cand_vals.numel()))
            cutoff = torch.topk(cand_vals, k=kk, largest=True).values[-1]
            losses.append(F.softplus(cutoff - gold_vals + float(margin)).mean())
            hit = rank <= float(k)
            metrics.setdefault(f"{prefix}_gold_pair_recall_top{k}", []).append(hit.to(dtype=gold_score.dtype).mean())
            metrics.setdefault(f"{prefix}_all_gold_in_top{k}", []).append(hit.all().to(dtype=gold_score.dtype))
    if not losses:
        out = {f"{prefix}_gold_pair_recall_top{k}": zero.detach() for k in k_values}
        out.update({f"{prefix}_all_gold_in_top{k}": zero.detach() for k in k_values})
        out[f"{prefix}_gold_pair_rank_p95"] = zero.detach()
        return zero, out
    loss = torch.stack(losses).mean()
    out_metrics = {key: torch.stack(values).mean().detach() for key, values in metrics.items() if values}
    if rank_chunks:
        ranks = torch.cat(rank_chunks)
        out_metrics[f"{prefix}_gold_pair_rank_p95"] = torch.quantile(ranks.float(), 0.95).to(device=gold_score.device, dtype=gold_score.dtype).detach()
    else:
        out_metrics[f"{prefix}_gold_pair_rank_p95"] = zero.detach()
    return loss, out_metrics


def _gold_pair_hard_negative_nll_loss(
    score: torch.Tensor,
    gold_mask: torch.Tensor,
    candidate_mask: torch.Tensor,
    valid: torch.Tensor,
    *,
    num_negatives: int,
    temperature: float,
    prefix: str,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Per-gold hard-negative CE that directly optimizes pair-pool recall.

    `_pool_coverage_loss` is a margin surrogate against the top-k cutoff. This
    loss is stricter at the pair level: every gold pair must beat the hard
    negative pool independently, so one easy gold pair cannot hide a missed one.
    """
    zero = score.sum() * 0.0
    losses: list[torch.Tensor] = []
    ranks: list[torch.Tensor] = []
    top1_hits: list[torch.Tensor] = []
    temp = max(float(temperature), 1.0e-3)
    nneg = max(1, int(num_negatives))
    for bidx in range(score.shape[0]):
        gold = gold_mask[bidx] & valid[bidx]
        if not bool(gold.any()):
            continue
        neg = candidate_mask[bidx] & valid[bidx] & ~gold
        gold_vals = score[bidx][gold]
        neg_vals = score[bidx][neg]
        if neg_vals.numel() == 0:
            losses.append(zero)
            ranks.append(torch.ones_like(gold_vals.detach(), dtype=score.dtype))
            top1_hits.append(gold_vals.new_ones(gold_vals.shape))
            continue
        hard_neg = torch.topk(neg_vals, k=min(nneg, int(neg_vals.numel())), largest=True).values
        denom = torch.logsumexp(
            torch.cat(
                [
                    gold_vals.view(-1, 1),
                    hard_neg.view(1, -1).expand(gold_vals.numel(), -1),
                ],
                dim=1,
            )
            / temp,
            dim=1,
        )
        losses.append((denom - gold_vals / temp).mean())
        rank = 1.0 + (neg_vals.detach().view(1, -1) > gold_vals.detach().view(-1, 1)).sum(dim=1).to(dtype=score.dtype)
        ranks.append(rank)
        top1_hits.append((rank <= 1.0).to(dtype=score.dtype))
    if not losses:
        return zero, {
            f"{prefix}_hardnll_gold_pair_rank_mean": zero.detach(),
            f"{prefix}_hardnll_gold_pair_rank_p95": zero.detach(),
            f"{prefix}_hardnll_gold_pair_top1_rate": zero.detach(),
        }
    rank_t = torch.cat(ranks) if ranks else score.new_zeros((0,))
    top1_t = torch.cat(top1_hits) if top1_hits else score.new_zeros((0,))
    metrics = {
        f"{prefix}_hardnll_gold_pair_rank_mean": rank_t.float().mean().to(device=score.device, dtype=score.dtype).detach(),
        f"{prefix}_hardnll_gold_pair_rank_p95": torch.quantile(rank_t.float(), 0.95).to(
            device=score.device, dtype=score.dtype
        ).detach(),
        f"{prefix}_hardnll_gold_pair_top1_rate": top1_t.mean().detach(),
    }
    return torch.stack(losses).mean(), metrics


def _topcount_coverage_loss(
    gold_score: torch.Tensor,
    candidate_score: torch.Tensor,
    gold_mask: torch.Tensor,
    candidate_mask: torch.Tensor,
    valid: torch.Tensor,
    *,
    margin: float,
    prefix: str,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Push gold edit pairs into the same top-count budget used by greedy decode."""
    zero = gold_score.sum() * 0.0
    losses: list[torch.Tensor] = []
    recall_values: list[torch.Tensor] = []
    all_values: list[torch.Tensor] = []
    rank_chunks: list[torch.Tensor] = []
    for bidx in range(gold_score.shape[0]):
        gold = gold_mask[bidx] & valid[bidx]
        if not bool(gold.any()):
            continue
        candidates = candidate_mask[bidx] & valid[bidx] & ~gold
        gold_vals = gold_score[bidx][gold]
        cand_vals = candidate_score[bidx][candidates]
        if cand_vals.numel() == 0:
            rank = torch.ones_like(gold_vals.detach(), dtype=gold_score.dtype)
            rank_chunks.append(rank)
            recall_values.append(gold_vals.new_tensor(1.0))
            all_values.append(gold_vals.new_tensor(1.0))
            losses.append(zero)
            continue
        budget = max(1, int(gold_vals.numel()))
        rank = 1.0 + (cand_vals.detach().view(1, -1) > gold_vals.detach().view(-1, 1)).sum(dim=1).to(dtype=gold_score.dtype)
        rank_chunks.append(rank)
        hit = rank <= float(budget)
        recall_values.append(hit.to(dtype=gold_score.dtype).mean())
        all_values.append(hit.all().to(dtype=gold_score.dtype))
        kk = min(budget, int(cand_vals.numel()))
        cutoff = torch.topk(cand_vals, k=kk, largest=True).values[-1]
        losses.append(F.softplus(cutoff - gold_vals + float(margin)).mean())
    if not losses:
        return zero, {
            f"{prefix}_gold_pair_recall_topcount": zero.detach(),
            f"{prefix}_all_gold_in_topcount": zero.detach(),
            f"{prefix}_gold_pair_rank_p95": zero.detach(),
        }
    metrics = {
        f"{prefix}_gold_pair_recall_topcount": torch.stack(recall_values).mean().detach(),
        f"{prefix}_all_gold_in_topcount": torch.stack(all_values).mean().detach(),
    }
    if rank_chunks:
        ranks = torch.cat(rank_chunks)
        metrics[f"{prefix}_gold_pair_rank_p95"] = torch.quantile(ranks.float(), 0.95).to(
            device=gold_score.device, dtype=gold_score.dtype
        ).detach()
    else:
        metrics[f"{prefix}_gold_pair_rank_p95"] = zero.detach()
    return torch.stack(losses).mean(), metrics


def _fuse_edit_action_logits(
    bond_logits: torch.Tensor,
    action_logits: torch.Tensor,
    r_bond: torch.Tensor,
    *,
    weight: float,
) -> torch.Tensor:
    if float(weight) == 0.0:
        return bond_logits
    class_idx = torch.arange(bond_logits.shape[-1], device=bond_logits.device).view(1, 1, 1, -1)
    r_idx = r_bond.long().clamp(0, bond_logits.shape[-1] - 1)
    same_class = class_idx == r_idx.unsqueeze(-1)
    no_reactant_bond = r_idx == 0
    action = action_logits.to(device=bond_logits.device, dtype=bond_logits.dtype)
    if action.shape[-1] < 4:
        raise ValueError("product_edit_action_logits must have 4 classes: unchanged, formed, broken, order")
    unchanged = action[..., 0].unsqueeze(-1)
    formed = action[..., 1].unsqueeze(-1)
    broken = action[..., 2].unsqueeze(-1)
    order = action[..., 3].unsqueeze(-1)
    bias = torch.zeros_like(bond_logits)
    bias = torch.where(same_class, unchanged, bias)
    bias = torch.where(no_reactant_bond.unsqueeze(-1) & (class_idx > 0), formed, bias)
    bias = torch.where((~no_reactant_bond).unsqueeze(-1) & (class_idx == 0), broken, bias)
    bias = torch.where((~no_reactant_bond).unsqueeze(-1) & (class_idx > 0) & ~same_class, order, bias)
    return bond_logits + float(weight) * bias


def _best_changed_class(logits: torch.Tensor, r_bond: torch.Tensor, action: str) -> torch.Tensor:
    class_idx = torch.arange(logits.shape[-1], device=logits.device).view(1, 1, 1, -1)
    if action == "formed":
        masked = logits.masked_fill(class_idx == 0, -1.0e9)
    elif action == "order":
        r_idx = r_bond.long().clamp(0, logits.shape[-1] - 1)
        masked = logits.masked_fill((class_idx == 0) | (class_idx == r_idx.unsqueeze(-1)), -1.0e9)
    else:
        return torch.zeros_like(r_bond, dtype=torch.long)
    pred = masked.argmax(dim=-1)
    if action == "formed":
        return pred.clamp_min(1)
    fallback = torch.where(r_bond.long().clamp_min(0) == 1, pred.new_full(pred.shape, 2), pred.new_full(pred.shape, 1))
    return torch.where(pred == 0, fallback.clamp(1, logits.shape[-1] - 1), pred)


def _apply_topk_lane(
    pred: torch.Tensor,
    score: torch.Tensor,
    valid: torch.Tensor,
    classes: torch.Tensor,
    k: int,
    *,
    used: torch.Tensor | None = None,
) -> torch.Tensor:
    if k <= 0:
        return pred
    eligible = valid.clone()
    if used is not None:
        eligible = eligible & ~used
    idx = eligible.flatten().nonzero(as_tuple=False).flatten()
    if idx.numel() == 0:
        return pred
    take = min(int(k), int(idx.numel()))
    selected = idx[torch.topk(score.flatten()[idx], k=take, largest=True).indices]
    flat_pred = pred.flatten()
    flat_classes = classes.flatten()
    flat_pred[selected] = flat_classes[selected]
    return flat_pred.view_as(pred)


def _decode_editset_matrix(
    logits: torch.Tensor,
    action_logits: torch.Tensor,
    typed_count: torch.Tensor,
    target: torch.Tensor,
    r_bond: torch.Tensor,
    valid: torch.Tensor,
    *,
    use_target_counts: bool,
    formed_score: torch.Tensor | None = None,
    broken_score: torch.Tensor | None = None,
    order_score: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode a target-free typed edit set from dense action logits."""
    if formed_score is None:
        formed_score = action_logits[..., 1] - action_logits[..., 0]
    if broken_score is None:
        broken_score = action_logits[..., 2] - action_logits[..., 0]
    if order_score is None:
        order_score = action_logits[..., 3] - action_logits[..., 0]
    formed_class = _best_changed_class(logits, r_bond, "formed")
    order_class = _best_changed_class(logits, r_bond, "order")
    pred_rows: list[torch.Tensor] = []
    pairset_rows: list[torch.Tensor] = []
    true_formed = (r_bond == 0) & (target > 0) & valid
    true_broken = (r_bond > 0) & (target == 0) & valid
    true_order = (r_bond > 0) & (target > 0) & (target != r_bond) & valid
    for bidx in range(logits.shape[0]):
        pred = r_bond[bidx].clone()
        used = torch.zeros_like(valid[bidx], dtype=torch.bool)
        if use_target_counts:
            kf = int(true_formed[bidx].sum().item())
            kb = int(true_broken[bidx].sum().item())
            ko = int(true_order[bidx].sum().item())
        else:
            kf = int(typed_count[bidx, 0].item())
            kb = int(typed_count[bidx, 1].item())
            ko = int(typed_count[bidx, 2].item())
        formed_valid = valid[bidx] & (r_bond[bidx] == 0)
        pred = _apply_topk_lane(pred, formed_score[bidx], formed_valid, formed_class[bidx], kf)
        used = used | ((pred != r_bond[bidx]) & formed_valid)
        broken_valid = valid[bidx] & (r_bond[bidx] > 0)
        pred = _apply_topk_lane(pred, broken_score[bidx], broken_valid, torch.zeros_like(pred), kb, used=used)
        used = used | ((pred != r_bond[bidx]) & broken_valid)
        order_valid = valid[bidx] & (r_bond[bidx] > 0)
        pred = _apply_topk_lane(pred, order_score[bidx], order_valid, order_class[bidx], ko, used=used)
        pred_rows.append(pred)
        pairset_rows.append((pred != r_bond[bidx]) & valid[bidx])
    return torch.stack(pred_rows, dim=0), torch.stack(pairset_rows, dim=0)


def _score_decoded_editset(
    pred: torch.Tensor,
    r_bond: torch.Tensor,
    valid: torch.Tensor,
    formed_score: torch.Tensor,
    broken_score: torch.Tensor,
    order_score: torch.Tensor,
    *,
    score_mode: str = "sum",
    edit_penalty: float = 0.0,
    lane_weights: tuple[float, float, float] | None = None,
) -> torch.Tensor:
    formed_sel = (pred > 0) & (r_bond == 0) & valid
    broken_sel = (pred == 0) & (r_bond > 0) & valid
    order_sel = (pred > 0) & (r_bond > 0) & (pred != r_bond) & valid
    formed_sum = formed_score[formed_sel].sum()
    broken_sum = broken_score[broken_sel].sum()
    order_sum = order_score[order_sel].sum()
    if lane_weights is None:
        formed_w, broken_w, order_w = 1.0, 1.0, 1.0
    else:
        formed_w, broken_w, order_w = lane_weights
    score = float(formed_w) * formed_sum + float(broken_w) * broken_sum + float(order_w) * order_sum
    selected_count = (
        formed_sel.sum().to(dtype=score.dtype)
        + broken_sel.sum().to(dtype=score.dtype)
        + order_sel.sum().to(dtype=score.dtype)
    )
    mode = str(score_mode or "sum").lower()
    if mode in {"mean", "avg", "average"}:
        score = score / selected_count.clamp_min(1.0)
    elif mode in {"sqrt", "sqrt_norm", "sum_sqrt"}:
        score = score / selected_count.clamp_min(1.0).sqrt()
    elif mode in {"log", "log_norm", "sum_log"}:
        score = score / torch.log1p(selected_count).clamp_min(1.0)
    if float(edit_penalty) != 0.0:
        score = score - float(edit_penalty) * selected_count
    return score


def _decode_editset_matrix_count_window(
    logits: torch.Tensor,
    action_logits: torch.Tensor,
    base_counts: torch.Tensor,
    count_logits: torch.Tensor,
    target: torch.Tensor,
    r_bond: torch.Tensor,
    valid: torch.Tensor,
    *,
    formed_score: torch.Tensor,
    broken_score: torch.Tensor,
    order_score: torch.Tensor,
    window: int,
    top_classes: int,
    count_logprob_weight: float,
    score_mode: str = "sum",
    edit_penalty: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Try a small target-free typed-count window and choose by count+lane score."""
    count_logprob = F.log_softmax(count_logits.float(), dim=-1).to(dtype=logits.dtype)
    max_count = int(count_logits.shape[-1]) - 1
    pred_rows: list[torch.Tensor] = []
    pairset_rows: list[torch.Tensor] = []
    count_rows: list[torch.Tensor] = []
    for bidx in range(logits.shape[0]):
        lane_candidates: list[list[int]] = []
        for lane_idx in range(3):
            values = {int(base_counts[bidx, lane_idx].item())}
            base = int(base_counts[bidx, lane_idx].item())
            for delta in range(-int(window), int(window) + 1):
                values.add(max(0, min(max_count, base + delta)))
            if top_classes > 0:
                k = min(int(top_classes), max_count + 1)
                for value in torch.topk(count_logits[bidx, lane_idx], k=k, largest=True).indices.tolist():
                    values.add(max(0, min(max_count, int(value))))
            lane_candidates.append(sorted(values))

        best_score: torch.Tensor | None = None
        best_pred: torch.Tensor | None = None
        best_pairset: torch.Tensor | None = None
        best_counts: torch.Tensor | None = None
        for kf in lane_candidates[0]:
            for kb in lane_candidates[1]:
                for ko in lane_candidates[2]:
                    counts = torch.tensor([[kf, kb, ko]], device=logits.device, dtype=torch.long)
                    decoded, pairset = _decode_editset_matrix(
                        logits[bidx : bidx + 1],
                        action_logits[bidx : bidx + 1],
                        counts,
                        target[bidx : bidx + 1],
                        r_bond[bidx : bidx + 1],
                        valid[bidx : bidx + 1],
                        use_target_counts=False,
                        formed_score=formed_score[bidx : bidx + 1],
                        broken_score=broken_score[bidx : bidx + 1],
                        order_score=order_score[bidx : bidx + 1],
                    )
                    score = _score_decoded_editset(
                        decoded[0],
                        r_bond[bidx],
                        valid[bidx],
                        formed_score[bidx],
                        broken_score[bidx],
                        order_score[bidx],
                        score_mode=score_mode,
                        edit_penalty=edit_penalty,
                    )
                    if count_logprob_weight != 0.0:
                        score = score + float(count_logprob_weight) * (
                            count_logprob[bidx, 0, kf] + count_logprob[bidx, 1, kb] + count_logprob[bidx, 2, ko]
                        )
                    if best_score is None or bool((score > best_score).item()):
                        best_score = score
                        best_pred = decoded[0]
                        best_pairset = pairset[0]
                        best_counts = counts[0]
        assert best_pred is not None and best_pairset is not None and best_counts is not None
        pred_rows.append(best_pred)
        pairset_rows.append(best_pairset)
        count_rows.append(best_counts)
    return torch.stack(pred_rows, dim=0), torch.stack(pairset_rows, dim=0), torch.stack(count_rows, dim=0)


def _parse_count_budget_triples(raw: Any) -> list[tuple[int, int, int]]:
    if raw is None:
        return []
    if isinstance(raw, str):
        triples: list[tuple[int, int, int]] = []
        for chunk in raw.split(";"):
            part = chunk.strip()
            if not part:
                continue
            vals = [int(float(v.strip())) for v in part.split(",") if v.strip()]
            if len(vals) != 3:
                continue
            triples.append((max(0, vals[0]), max(0, vals[1]), max(0, vals[2])))
        return triples
    triples = []
    for item in raw:
        vals = list(item)
        if len(vals) != 3:
            continue
        triples.append((max(0, int(vals[0])), max(0, int(vals[1])), max(0, int(vals[2]))))
    return triples


def _parse_int_values(raw: Any, default: tuple[int, ...]) -> tuple[int, ...]:
    if raw is None:
        return default
    if isinstance(raw, str):
        parts = [part.strip() for part in raw.replace(";", ",").split(",")]
    else:
        try:
            parts = list(raw)
        except TypeError:
            parts = [raw]
    values: list[int] = []
    for part in parts:
        if part is None or part == "":
            continue
        try:
            value = int(float(part))
        except (TypeError, ValueError):
            continue
        if value > 0:
            values.append(value)
    if not values:
        return default
    return tuple(sorted(set(values)))


def _parse_candidate_score_grid(raw: Any) -> list[tuple[str, float, float, float, float, float, float, float]]:
    """Parse target-free rerank specs.

    Format:
      mode,count_w,edit_penalty,variant_penalty[,formed_w,broken_w,order_w[,class_w]]

    The optional lane weights are selector-only diagnostics. Omitting them
    preserves the historical equal-lane scoring.
    """
    if raw is None:
        return []
    chunks = raw.split(";") if isinstance(raw, str) else list(raw)
    specs: list[tuple[str, float, float, float, float, float, float, float]] = []
    for chunk in chunks:
        if isinstance(chunk, str):
            part = chunk.strip()
            if not part:
                continue
            vals = [v.strip() for v in part.replace(":", ",").split(",")]
        else:
            vals = list(chunk)
        if not vals:
            continue
        mode = str(vals[0] or "sum").strip().lower()
        try:
            count_w = float(vals[1]) if len(vals) > 1 else 0.0
            edit_pen = float(vals[2]) if len(vals) > 2 else 0.0
            variant_pen = float(vals[3]) if len(vals) > 3 else 0.0
            formed_w = float(vals[4]) if len(vals) > 4 else 1.0
            broken_w = float(vals[5]) if len(vals) > 5 else 1.0
            order_w = float(vals[6]) if len(vals) > 6 else 1.0
            class_w = float(vals[7]) if len(vals) > 7 else 0.0
        except (TypeError, ValueError):
            continue
        specs.append((mode, count_w, edit_pen, variant_pen, formed_w, broken_w, order_w, class_w))
    return specs


def _candidate_set_exact_first_loss(
    logits: torch.Tensor,
    action_logits: torch.Tensor,
    count_logits: torch.Tensor | None,
    base_counts: torch.Tensor,
    expected_counts: torch.Tensor | None,
    true_counts: torch.Tensor,
    target: torch.Tensor,
    r_bond: torch.Tensor,
    valid: torch.Tensor,
    true_changed: torch.Tensor,
    formed_score: torch.Tensor,
    broken_score: torch.Tensor,
    order_score: torch.Tensor,
    cfg: dict[str, Any],
) -> dict[str, torch.Tensor]:
    zero = logits.sum() * 0.0
    metrics: dict[str, torch.Tensor] = {
        "loss_product_editset_candidate_set_exact": zero,
        "product_editset_candidate_set_top1_exact_match": zero.detach(),
        "product_editset_candidate_set_top5_exact_match": zero.detach(),
        "product_editset_candidate_set_top16_exact_match": zero.detach(),
        "product_editset_candidate_set_top32_exact_match": zero.detach(),
        "product_editset_candidate_set_oracle_exact_match": zero.detach(),
        "product_editset_candidate_set_pairset_oracle_exact_match": zero.detach(),
        "product_editset_candidate_set_count_oracle_exact_match": zero.detach(),
        "product_editset_candidate_set_num_candidates_mean": zero.detach(),
        "product_editset_candidate_set_decoded_seen_mean": zero.detach(),
        "product_editset_candidate_set_decoded_cap_hit_rate": zero.detach(),
        "product_editset_candidate_set_unique_fraction_mean": zero.detach(),
        "product_editset_candidate_set_best_exact_rank_present_mean": zero.detach(),
        "product_editset_candidate_set_best_exact_rank_missing_as_cap_mean": zero.detach(),
        "product_editset_candidate_set_best_pairset_rank_present_mean": zero.detach(),
        "product_editset_candidate_set_best_pairset_rank_missing_as_cap_mean": zero.detach(),
        "product_editset_candidate_set_positive_rate": zero.detach(),
        "product_editset_candidate_set_scoregrid_best_top1_exact_match": zero.detach(),
        "product_editset_candidate_set_scoregrid_best_top5_exact_match": zero.detach(),
        "product_editset_candidate_set_scoregrid_best_index": zero.detach() - 1.0,
        "product_editset_candidate_set_scoregrid_best_minus_primary_top1": zero.detach(),
    }
    should_run = (
        float(cfg.get("lambda_product_editset_candidate_set_exact", 0.0) or 0.0) > 0.0
        or bool(cfg.get("log_product_editset_candidate_set_metrics", False))
    )
    if not should_run:
        return metrics

    max_count = int(count_logits.shape[-1] - 1) if count_logits is not None else int(
        cfg.get("product_editset_decode_max_count", 16) or 16
    )
    count_logprob = None
    if count_logits is not None:
        count_logprob = F.log_softmax(count_logits.float(), dim=-1).to(dtype=logits.dtype)
    window = int(cfg.get("product_editset_candidate_set_count_window", 1) or 0)
    top_classes = int(cfg.get("product_editset_candidate_set_count_top_classes", 2) or 0)
    max_candidates = max(1, int(cfg.get("product_editset_candidate_set_max_candidates", 96) or 96))
    count_logprob_weight = float(cfg.get("product_editset_candidate_set_count_logprob_weight", 0.5) or 0.0)
    pairset_weight = float(cfg.get("product_editset_candidate_set_pairset_fallback_weight", 0.5) or 0.0)
    score_mode = str(cfg.get("product_editset_candidate_set_score_mode", "sum") or "sum")
    edit_penalty = float(cfg.get("product_editset_candidate_set_edit_penalty", 0.0) or 0.0)
    variant_penalty = float(cfg.get("product_editset_candidate_set_variant_penalty", 0.0) or 0.0)
    formed_score_weight = float(cfg.get("product_editset_candidate_set_formed_score_weight", 1.0) or 1.0)
    broken_score_weight = float(cfg.get("product_editset_candidate_set_broken_score_weight", 1.0) or 1.0)
    order_score_weight = float(cfg.get("product_editset_candidate_set_order_score_weight", 1.0) or 1.0)
    class_logit_weight = float(cfg.get("product_editset_candidate_set_class_logit_weight", 0.0) or 0.0)
    score_grid_specs = _parse_candidate_score_grid(cfg.get("product_editset_candidate_set_score_grid"))
    topk_exact_values = _parse_int_values(
        cfg.get("product_editset_candidate_set_topk_exact_values"),
        (16, 32),
    )
    formed_beam_width = max(1, int(cfg.get("product_editset_candidate_set_formed_beam_width", 1) or 1))
    formed_beam_pool_k = max(
        formed_beam_width,
        int(cfg.get("product_editset_candidate_set_formed_beam_pool_k", formed_beam_width) or formed_beam_width),
    )
    lane_combo_max_enumerate = max(
        1,
        int(cfg.get("product_editset_candidate_set_lane_combo_max_enumerate", 2048) or 2048),
    )
    default_lane_combo_width = max(
        0,
        int(cfg.get("product_editset_candidate_set_lane_combo_width", 0) or 0),
    )
    formed_lane_combo_width = max(
        0,
        int(cfg.get("product_editset_candidate_set_formed_lane_combo_width", default_lane_combo_width) or 0),
    )
    broken_beam_width = max(1, int(cfg.get("product_editset_candidate_set_broken_beam_width", 1) or 1))
    broken_beam_pool_k = max(
        broken_beam_width,
        int(cfg.get("product_editset_candidate_set_broken_beam_pool_k", broken_beam_width) or broken_beam_width),
    )
    broken_lane_combo_width = max(
        0,
        int(cfg.get("product_editset_candidate_set_broken_lane_combo_width", default_lane_combo_width) or 0),
    )
    order_beam_width = max(1, int(cfg.get("product_editset_candidate_set_order_beam_width", 1) or 1))
    order_beam_pool_k = max(
        order_beam_width,
        int(cfg.get("product_editset_candidate_set_order_beam_pool_k", order_beam_width) or order_beam_width),
    )
    order_lane_combo_width = max(
        0,
        int(cfg.get("product_editset_candidate_set_order_lane_combo_width", default_lane_combo_width) or 0),
    )
    multi_lane_beam = (
        broken_beam_width > 1
        or order_beam_width > 1
        or formed_lane_combo_width > 0
        or broken_lane_combo_width > 0
        or order_lane_combo_width > 0
    )
    max_decoded_candidates = int(cfg.get("product_editset_candidate_set_max_decoded_candidates", 0) or 0)
    class_variant_width = max(1, int(cfg.get("product_editset_candidate_set_class_variant_width", 1) or 1))
    class_variant_max_extra = max(
        0,
        int(cfg.get("product_editset_candidate_set_class_variant_max_extra", class_variant_width - 1) or 0),
    )
    class_variant_combo_width = max(
        1,
        int(cfg.get("product_editset_candidate_set_class_variant_combo_width", 1) or 1),
    )
    class_variant_alt_per_pair = max(
        1,
        int(cfg.get("product_editset_candidate_set_class_variant_alt_per_pair", 1) or 1),
    )
    class_variant_combo_pool = max(
        1,
        int(cfg.get("product_editset_candidate_set_class_variant_combo_pool", 6) or 6),
    )
    class_variant_combo_reserved = max(
        0,
        int(cfg.get("product_editset_candidate_set_class_variant_combo_reserved", 0) or 0),
    )
    class_variant_sort_mode = str(
        cfg.get("product_editset_candidate_set_class_variant_sort_mode", "combo_first") or "combo_first"
    ).lower()
    fixed_budgets = _parse_count_budget_triples(
        cfg.get("product_editset_candidate_set_fixed_budgets", "0,0,0;1,0,0;0,1,0;0,0,1;1,1,0;1,0,1;0,1,1;1,1,1;2,1,1;1,2,1;1,1,2")
    )

    losses: list[torch.Tensor] = []
    top1_hits: list[torch.Tensor] = []
    top5_hits: list[torch.Tensor] = []
    topk_hits: dict[int, list[torch.Tensor]] = {int(k): [] for k in topk_exact_values if int(k) not in {1, 5}}
    exact_oracles: list[torch.Tensor] = []
    pairset_oracles: list[torch.Tensor] = []
    count_oracles: list[torch.Tensor] = []
    num_candidates: list[torch.Tensor] = []
    decoded_seen_values: list[torch.Tensor] = []
    cap_hit_values: list[torch.Tensor] = []
    unique_fraction_values: list[torch.Tensor] = []
    exact_rank_present_values: list[torch.Tensor] = []
    exact_rank_missing_as_cap_values: list[torch.Tensor] = []
    pairset_rank_present_values: list[torch.Tensor] = []
    pairset_rank_missing_as_cap_values: list[torch.Tensor] = []
    positive_rates: list[torch.Tensor] = []
    grid_top1_hits: list[list[torch.Tensor]] = [[] for _ in score_grid_specs]
    grid_top5_hits: list[list[torch.Tensor]] = [[] for _ in score_grid_specs]
    true_pairset = true_changed & valid

    for bidx in range(logits.shape[0]):
        values: set[tuple[int, int, int]] = set()

        def add_counts(counts: torch.Tensor | tuple[int, int, int] | list[int]) -> None:
            if isinstance(counts, torch.Tensor):
                vals = [int(v) for v in counts.detach().long().view(-1).tolist()[:3]]
            else:
                vals = [int(v) for v in list(counts)[:3]]
            if len(vals) != 3:
                return
            values.add(tuple(max(0, min(max_count, int(v))) for v in vals))

        add_counts(base_counts[bidx])
        if expected_counts is not None:
            add_counts(torch.round(expected_counts[bidx]).long())
        if fixed_budgets:
            for item in fixed_budgets:
                add_counts(item)
        if count_logits is not None and top_classes > 0:
            k = min(top_classes, max_count + 1)
            lane_vals: list[list[int]] = []
            for lane_idx in range(3):
                base = int(base_counts[bidx, lane_idx].detach().long().item())
                vals = {max(0, min(max_count, base + delta)) for delta in range(-window, window + 1)}
                vals.update(int(v) for v in torch.topk(count_logits[bidx, lane_idx], k=k).indices.detach().cpu().tolist())
                lane_vals.append(sorted(max(0, min(max_count, int(v))) for v in vals))
            for kf in lane_vals[0]:
                for kb in lane_vals[1]:
                    for ko in lane_vals[2]:
                        add_counts((kf, kb, ko))
        elif window > 0:
            lane_vals = []
            for lane_idx in range(3):
                base = int(base_counts[bidx, lane_idx].detach().long().item())
                lane_vals.append([max(0, min(max_count, base + delta)) for delta in range(-window, window + 1)])
            for kf in lane_vals[0]:
                for kb in lane_vals[1]:
                    for ko in lane_vals[2]:
                        add_counts((kf, kb, ko))

        count_list = sorted(values)
        if len(count_list) > max_candidates and count_logprob is not None:
            def budget_logprob(item: tuple[int, int, int]) -> float:
                return float(
                    (
                        count_logprob[bidx, 0, item[0]]
                        + count_logprob[bidx, 1, item[1]]
                        + count_logprob[bidx, 2, item[2]]
                    )
                    .detach()
                    .item()
                )

            count_list = sorted(count_list, key=budget_logprob, reverse=True)[:max_candidates]
        elif len(count_list) > max_candidates:
            count_list = count_list[:max_candidates]

        scores: list[torch.Tensor] = []
        lane_score_values: list[torch.Tensor] = []
        formed_lane_score_values: list[torch.Tensor] = []
        broken_lane_score_values: list[torch.Tensor] = []
        order_lane_score_values: list[torch.Tensor] = []
        class_score_values: list[torch.Tensor] = []
        count_logprob_values: list[torch.Tensor] = []
        selected_count_values: list[torch.Tensor] = []
        variant_rank_values: list[torch.Tensor] = []
        exact_labels: list[torch.Tensor] = []
        pairset_labels: list[torch.Tensor] = []
        count_labels: list[torch.Tensor] = []
        decoded_seen = 0
        seen_decoded: set[tuple[tuple[int, int], ...]] = set()

        def formed_variants(kf: int) -> list[tuple[int, torch.Tensor | None]]:
            if formed_beam_width <= 1 or kf <= 0:
                return [(0, None)]
            eligible = (valid[bidx] & (r_bond[bidx] == 0)).flatten().nonzero(as_tuple=False).flatten()
            if eligible.numel() == 0:
                return [(0, None)]
            pool_k = min(int(eligible.numel()), max(int(kf), int(formed_beam_pool_k), int(kf + formed_beam_width - 1)))
            ranked = eligible[torch.topk(formed_score[bidx].flatten()[eligible], k=pool_k, largest=True).indices]
            variants: list[tuple[int, torch.Tensor | None]] = [(0, None)]
            seen: set[tuple[int, ...]] = set()

            def add(sel: torch.Tensor) -> None:
                if sel.numel() != kf:
                    return
                key = tuple(sorted(int(x) for x in sel.detach().cpu().tolist()))
                if key in seen:
                    return
                seen.add(key)
                variants.append((len(variants), sel))

            add(ranked[:kf])
            for offset in range(1, formed_beam_width):
                if offset + kf <= ranked.numel():
                    add(ranked[offset : offset + kf])
                repl_idx = kf - 1 + offset
                if repl_idx < ranked.numel():
                    if kf == 1:
                        add(ranked[repl_idx : repl_idx + 1])
                    else:
                        add(torch.cat([ranked[: kf - 1], ranked[repl_idx : repl_idx + 1]], dim=0))
                if len(variants) >= formed_beam_width:
                    break
            return variants[:formed_beam_width]

        def _selected_mask(selected: torch.Tensor | None) -> torch.Tensor:
            mask = torch.zeros_like(valid[bidx], dtype=torch.bool).flatten()
            if selected is not None and selected.numel() > 0:
                mask[selected] = True
            return mask.view_as(valid[bidx])

        def lane_variants(
            k: int,
            score: torch.Tensor,
            eligible_mask: torch.Tensor,
            width: int,
            pool_k_cfg: int,
            *,
            exclude: torch.Tensor | None = None,
            combo_width: int = 0,
        ) -> list[tuple[int, torch.Tensor]]:
            empty = torch.empty(0, device=logits.device, dtype=torch.long)
            if k <= 0:
                return [(0, empty)]
            eligible_mask = eligible_mask.clone()
            if exclude is not None:
                eligible_mask = eligible_mask & ~exclude
            eligible = eligible_mask.flatten().nonzero(as_tuple=False).flatten()
            if eligible.numel() == 0:
                return [(0, empty)]
            take = min(int(k), int(eligible.numel()))
            pool_k = min(
                int(eligible.numel()),
                max(take, int(pool_k_cfg), int(take + max(1, width) - 1)),
            )
            ranked = eligible[torch.topk(score.flatten()[eligible], k=pool_k, largest=True).indices]
            variants: list[tuple[int, torch.Tensor]] = []
            seen: set[tuple[int, ...]] = set()

            def add(sel: torch.Tensor) -> None:
                if sel.numel() == 0:
                    key: tuple[int, ...] = ()
                else:
                    key = tuple(sorted(int(x) for x in sel.detach().cpu().tolist()))
                if key in seen:
                    return
                seen.add(key)
                variants.append((len(variants), sel))

            add(ranked[:take])
            for offset in range(1, max(1, width)):
                if offset + take <= ranked.numel():
                    add(ranked[offset : offset + take])
                repl_idx = take - 1 + offset
                if repl_idx < ranked.numel():
                    if take == 1:
                        add(ranked[repl_idx : repl_idx + 1])
                    else:
                        add(torch.cat([ranked[: take - 1], ranked[repl_idx : repl_idx + 1]], dim=0))
                if len(variants) >= width:
                    break
            if combo_width > 0 and take > 1 and ranked.numel() > take:
                combo_pool = ranked[: min(int(ranked.numel()), max(int(pool_k_cfg), int(take)))]
                pool_ids = [int(x) for x in combo_pool.detach().cpu().tolist()]
                combo_candidates: list[tuple[float, tuple[int, ...]]] = []
                flat_score = score.flatten()
                for combo_idx, combo in enumerate(itertools.combinations(pool_ids, take)):
                    if combo_idx >= lane_combo_max_enumerate:
                        break
                    key = tuple(sorted(int(x) for x in combo))
                    if key in seen:
                        continue
                    combo_score = float(sum(float(flat_score[idx].detach().item()) for idx in key))
                    combo_candidates.append((combo_score, key))
                combo_candidates.sort(key=lambda item: item[0], reverse=True)
                for _combo_score, key in combo_candidates[:combo_width]:
                    add(torch.tensor(key, device=logits.device, dtype=torch.long))
            limit = max(1, width) + max(0, combo_width)
            return variants[:limit] if variants else [(0, empty)]

        def decode_for_counts(
            counts_tuple: tuple[int, int, int],
            formed_selected: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            counts_t = torch.tensor([counts_tuple], device=logits.device, dtype=torch.long)
            if formed_selected is None:
                decoded, pairset = _decode_editset_matrix(
                    logits[bidx : bidx + 1],
                    action_logits[bidx : bidx + 1],
                    counts_t,
                    target[bidx : bidx + 1],
                    r_bond[bidx : bidx + 1],
                    valid[bidx : bidx + 1],
                    use_target_counts=False,
                    formed_score=formed_score[bidx : bidx + 1],
                    broken_score=broken_score[bidx : bidx + 1],
                    order_score=order_score[bidx : bidx + 1],
                )
                return decoded[0], pairset[0]

            pred = r_bond[bidx].clone()
            flat_pred = pred.flatten()
            formed_class = _best_changed_class(
                logits[bidx : bidx + 1],
                r_bond[bidx : bidx + 1],
                "formed",
            )[0].flatten()
            flat_pred[formed_selected] = formed_class[formed_selected]
            pred = flat_pred.view_as(pred)
            used = (pred != r_bond[bidx]) & valid[bidx]
            kb = int(counts_tuple[1])
            ko = int(counts_tuple[2])
            broken_valid = valid[bidx] & (r_bond[bidx] > 0)
            pred = _apply_topk_lane(
                pred,
                broken_score[bidx],
                broken_valid,
                torch.zeros_like(pred),
                kb,
                used=used,
            )
            used = used | ((pred != r_bond[bidx]) & broken_valid)
            order_valid = valid[bidx] & (r_bond[bidx] > 0)
            order_class = _best_changed_class(
                logits[bidx : bidx + 1],
                r_bond[bidx : bidx + 1],
                "order",
            )[0]
            pred = _apply_topk_lane(
                pred,
                order_score[bidx],
                order_valid,
                order_class,
                ko,
                used=used,
            )
            return pred, (pred != r_bond[bidx]) & valid[bidx]

        def decode_for_counts_explicit(
            counts_tuple: tuple[int, int, int],
            formed_selected: torch.Tensor,
            broken_selected: torch.Tensor,
            order_selected: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            del counts_tuple
            pred = r_bond[bidx].clone()
            flat_pred = pred.flatten()
            if formed_selected.numel() > 0:
                formed_class = _best_changed_class(
                    logits[bidx : bidx + 1],
                    r_bond[bidx : bidx + 1],
                    "formed",
                )[0].flatten()
                flat_pred[formed_selected] = formed_class[formed_selected]
            if broken_selected.numel() > 0:
                flat_pred[broken_selected] = 0
            if order_selected.numel() > 0:
                order_class = _best_changed_class(
                    logits[bidx : bidx + 1],
                    r_bond[bidx : bidx + 1],
                    "order",
                )[0].flatten()
                flat_pred[order_selected] = order_class[order_selected]
            pred = flat_pred.view_as(pred)
            return pred, (pred != r_bond[bidx]) & valid[bidx]

        def add_decoded_candidate(
            counts_tuple: tuple[int, int, int],
            variant_rank: int,
            decoded_one: torch.Tensor,
            pairset_one: torch.Tensor,
        ) -> None:
            nonlocal decoded_seen
            changed_flat = ((decoded_one != r_bond[bidx]) & valid[bidx]).flatten()
            changed_idx = changed_flat.nonzero(as_tuple=False).flatten()
            flat_pred = decoded_one.flatten()
            decoded_key = tuple(
                (int(idx), int(flat_pred[idx].detach().long().item()))
                for idx in changed_idx.detach().cpu().tolist()
            )
            if decoded_key in seen_decoded:
                decoded_seen += 1
                return
            seen_decoded.add(decoded_key)
            lane_score = _score_decoded_editset(
                decoded_one,
                r_bond[bidx],
                valid[bidx],
                formed_score[bidx],
                broken_score[bidx],
                order_score[bidx],
                score_mode=score_mode,
                edit_penalty=0.0,
                lane_weights=(formed_score_weight, broken_score_weight, order_score_weight),
            )
            formed_sel = (decoded_one > 0) & (r_bond[bidx] == 0) & valid[bidx]
            broken_sel = (decoded_one == 0) & (r_bond[bidx] > 0) & valid[bidx]
            order_sel = (decoded_one > 0) & (r_bond[bidx] > 0) & (decoded_one != r_bond[bidx]) & valid[bidx]
            formed_lane_score = formed_score[bidx][formed_sel].sum()
            broken_lane_score = broken_score[bidx][broken_sel].sum()
            order_lane_score = order_score[bidx][order_sel].sum()
            selected_count = changed_flat.sum().to(dtype=lane_score.dtype)
            if changed_idx.numel() > 0:
                flat_logits = logits[bidx].reshape(-1, logits.shape[-1])
                flat_classes = decoded_one.flatten().long().clamp(0, logits.shape[-1] - 1)
                class_score = flat_logits[changed_idx, flat_classes[changed_idx]].sum()
            else:
                class_score = lane_score.new_zeros(())
            score = lane_score
            mode = str(score_mode or "sum").lower()
            if mode in {"mean", "avg", "average"}:
                score = lane_score / selected_count.clamp_min(1.0)
            elif mode in {"sqrt", "sqrt_norm", "sum_sqrt"}:
                score = lane_score / selected_count.clamp_min(1.0).sqrt()
            elif mode in {"log", "log_norm", "sum_log"}:
                score = lane_score / torch.log1p(selected_count).clamp_min(1.0)
            if edit_penalty != 0.0:
                score = score - edit_penalty * selected_count
            if class_logit_weight != 0.0:
                score = score + class_logit_weight * class_score
            if variant_penalty != 0.0:
                score = score - variant_penalty * score.new_tensor(float(variant_rank))
            count_lp = score.new_zeros(())
            if count_logprob is not None and count_logprob_weight != 0.0:
                count_lp = (
                    count_logprob[bidx, 0, counts_tuple[0]]
                    + count_logprob[bidx, 1, counts_tuple[1]]
                    + count_logprob[bidx, 2, counts_tuple[2]]
                )
                score = score + count_logprob_weight * count_lp
            exact = ((decoded_one == target[bidx]) | ~valid[bidx]).flatten().all()
            pairset_exact = (pairset_one == true_pairset[bidx]).flatten().all()
            count_exact = bool(
                torch.equal(
                    torch.tensor(counts_tuple, device=logits.device, dtype=torch.long),
                    true_counts[bidx].long().clamp(0, max_count),
                )
            )
            scores.append(score)
            lane_score_values.append(lane_score)
            formed_lane_score_values.append(formed_lane_score)
            broken_lane_score_values.append(broken_lane_score)
            order_lane_score_values.append(order_lane_score)
            class_score_values.append(class_score)
            count_logprob_values.append(count_lp)
            selected_count_values.append(selected_count)
            variant_rank_values.append(score.new_tensor(float(variant_rank)))
            exact_labels.append(exact.to(dtype=logits.dtype))
            pairset_labels.append(pairset_exact.to(dtype=logits.dtype))
            count_labels.append(score.new_tensor(float(count_exact)))
            decoded_seen += 1

        def class_variant_candidates(decoded_one: torch.Tensor, max_extra: int) -> list[tuple[int, torch.Tensor]]:
            if max_extra <= 0:
                return []
            pred_flat = decoded_one.flatten()
            r_flat = r_bond[bidx].flatten().long()
            valid_flat = valid[bidx].flatten()
            changed_idx = ((decoded_one != r_bond[bidx]) & valid[bidx]).flatten().nonzero(as_tuple=False).flatten()
            if changed_idx.numel() == 0:
                return []
            flat_logits = logits[bidx].reshape(-1, logits.shape[-1]).float()
            proposal_groups: list[list[tuple[float, int, int]]] = []
            class_ids = torch.arange(logits.shape[-1], device=logits.device)
            for idx_t in changed_idx:
                idx = int(idx_t.detach().item())
                if not bool(valid_flat[idx].item()):
                    continue
                current = int(pred_flat[idx].detach().long().item())
                r_cls = int(r_flat[idx].detach().item())
                if current == 0:
                    continue
                allowed = torch.ones((logits.shape[-1],), device=logits.device, dtype=torch.bool)
                if r_cls == 0:
                    allowed[0] = False
                else:
                    allowed[r_cls] = False
                allowed[current] = False
                allowed_idx = class_ids[allowed]
                if allowed_idx.numel() == 0:
                    continue
                ranked = allowed_idx[torch.argsort(flat_logits[idx, allowed_idx], descending=True)]
                group: list[tuple[float, int, int]] = []
                for alt_t in ranked[: min(class_variant_alt_per_pair, int(ranked.numel()))]:
                    alt = int(alt_t.detach().item())
                    delta = float((flat_logits[idx, alt] - flat_logits[idx, current]).detach().item())
                    group.append((delta, idx, alt))
                if group:
                    proposal_groups.append(group)
            proposal_groups.sort(key=lambda group: group[0][0], reverse=True)
            proposal_groups = proposal_groups[:class_variant_combo_pool]
            raw_singles: list[tuple[float, tuple[tuple[int, int], ...]]] = []
            raw_combos: list[tuple[float, tuple[tuple[int, int], ...]]] = []
            for group in proposal_groups:
                for delta, idx, alt in group:
                    raw_singles.append((delta, ((idx, alt),)))
            max_combo = min(class_variant_combo_width, len(proposal_groups))
            for combo_size in range(2, max_combo + 1):
                for group_combo in itertools.combinations(proposal_groups, combo_size):
                    for choice in itertools.product(*group_combo):
                        idxs = [item[1] for item in choice]
                        if len(set(idxs)) != len(idxs):
                            continue
                        score = sum(item[0] for item in choice)
                        updates = tuple(sorted((item[1], item[2]) for item in choice))
                        raw_combos.append((score, updates))

            def sort_variants(
                items: list[tuple[float, tuple[tuple[int, int], ...]]]
            ) -> list[tuple[float, tuple[tuple[int, int], ...]]]:
                if class_variant_sort_mode in {"score_first", "score", "logit"}:
                    return sorted(items, key=lambda item: (item[0], -len(item[1])), reverse=True)
                if class_variant_sort_mode in {"small_first", "single_first"}:
                    return sorted(items, key=lambda item: (-len(item[1]), item[0]), reverse=True)
                return sorted(items, key=lambda item: (len(item[1]), item[0]), reverse=True)

            raw_variants: list[tuple[float, tuple[tuple[int, int], ...]]]
            if class_variant_combo_reserved > 0 and raw_combos:
                ranked_singles = sort_variants(raw_singles)
                ranked_combos = sort_variants(raw_combos)
                reserve = min(class_variant_combo_reserved, class_variant_max_extra, len(ranked_combos))
                selected_raw: list[tuple[float, tuple[tuple[int, int], ...]]] = []
                selected_keys: set[tuple[tuple[int, int], ...]] = set()

                def reserve_add(item: tuple[float, tuple[tuple[int, int], ...]]) -> None:
                    if item[1] in selected_keys or len(selected_raw) >= class_variant_max_extra:
                        return
                    selected_keys.add(item[1])
                    selected_raw.append(item)

                for item in ranked_singles[: max(0, class_variant_max_extra - reserve)]:
                    reserve_add(item)
                for item in ranked_combos[:reserve]:
                    reserve_add(item)
                for item in sort_variants(ranked_singles + ranked_combos):
                    if len(selected_raw) >= class_variant_max_extra:
                        break
                    reserve_add(item)
                raw_variants = sort_variants(selected_raw)
            else:
                raw_variants = sort_variants(raw_singles + raw_combos)
            variants: list[tuple[int, torch.Tensor]] = []
            seen_updates: set[tuple[tuple[int, int], ...]] = set()
            for _score, updates in raw_variants:
                if updates in seen_updates:
                    continue
                seen_updates.add(updates)
                variant = decoded_one.clone()
                flat_variant = variant.flatten()
                for idx, alt in updates:
                    flat_variant[idx] = int(alt)
                variants.append((len(variants) + 1, variant))
                if len(variants) >= max_extra:
                    break
            return variants

        def add_decoded_with_class_variants(
            counts_tuple: tuple[int, int, int],
            variant_rank: int,
            decoded_one: torch.Tensor,
            pairset_one: torch.Tensor,
        ) -> None:
            add_decoded_candidate(counts_tuple, variant_rank, decoded_one, pairset_one)
            if class_variant_max_extra <= 0:
                return
            for class_rank, class_decoded in class_variant_candidates(decoded_one, class_variant_max_extra):
                if max_decoded_candidates > 0 and decoded_seen >= max_decoded_candidates:
                    break
                add_decoded_candidate(
                    counts_tuple,
                    variant_rank + class_rank,
                    class_decoded,
                    (class_decoded != r_bond[bidx]) & valid[bidx],
                )

        for counts_tuple in count_list:
            if multi_lane_beam:
                formed_valid = valid[bidx] & (r_bond[bidx] == 0)
                broken_valid = valid[bidx] & (r_bond[bidx] > 0)
                order_valid = valid[bidx] & (r_bond[bidx] > 0)
                formed_vars = lane_variants(
                    int(counts_tuple[0]),
                    formed_score[bidx],
                    formed_valid,
                    formed_beam_width,
                    formed_beam_pool_k,
                    combo_width=formed_lane_combo_width,
                )
                for formed_rank, formed_selected in formed_vars:
                    if max_decoded_candidates > 0 and decoded_seen >= max_decoded_candidates:
                        break
                    used_after_formed = _selected_mask(formed_selected)
                    broken_vars = lane_variants(
                        int(counts_tuple[1]),
                        broken_score[bidx],
                        broken_valid,
                        broken_beam_width,
                        broken_beam_pool_k,
                        exclude=used_after_formed,
                        combo_width=broken_lane_combo_width,
                    )
                    for broken_rank, broken_selected in broken_vars:
                        if max_decoded_candidates > 0 and decoded_seen >= max_decoded_candidates:
                            break
                        used_after_broken = used_after_formed | _selected_mask(broken_selected)
                        order_vars = lane_variants(
                            int(counts_tuple[2]),
                            order_score[bidx],
                            order_valid,
                            order_beam_width,
                            order_beam_pool_k,
                            exclude=used_after_broken,
                            combo_width=order_lane_combo_width,
                        )
                        for order_rank, order_selected in order_vars:
                            if max_decoded_candidates > 0 and decoded_seen >= max_decoded_candidates:
                                break
                            decoded_one, pairset_one = decode_for_counts_explicit(
                                counts_tuple,
                                formed_selected,
                                broken_selected,
                                order_selected,
                            )
                            add_decoded_with_class_variants(
                                counts_tuple,
                                formed_rank + broken_rank + order_rank,
                                decoded_one,
                                pairset_one,
                            )
                    if max_decoded_candidates > 0 and decoded_seen >= max_decoded_candidates:
                        break
            else:
                for variant_rank, formed_selected in formed_variants(int(counts_tuple[0])):
                    if max_decoded_candidates > 0 and decoded_seen >= max_decoded_candidates:
                        break
                    decoded_one, pairset_one = decode_for_counts(counts_tuple, formed_selected)
                    add_decoded_with_class_variants(counts_tuple, variant_rank, decoded_one, pairset_one)
            if max_decoded_candidates > 0 and decoded_seen >= max_decoded_candidates:
                break

        if not scores:
            continue
        score_t = torch.stack(scores)
        lane_score_t = torch.stack(lane_score_values)
        formed_lane_score_t = torch.stack(formed_lane_score_values)
        broken_lane_score_t = torch.stack(broken_lane_score_values)
        order_lane_score_t = torch.stack(order_lane_score_values)
        class_score_t = torch.stack(class_score_values)
        count_lp_t = torch.stack(count_logprob_values)
        selected_count_t = torch.stack(selected_count_values)
        variant_rank_t = torch.stack(variant_rank_values)
        exact_t = torch.stack(exact_labels).to(dtype=torch.bool)
        pairset_t = torch.stack(pairset_labels).to(dtype=torch.bool)
        count_t = torch.stack(count_labels).to(dtype=torch.bool)
        ranked_idx = torch.argsort(score_t.detach(), descending=True)
        rank_pos = torch.empty_like(ranked_idx)
        rank_pos[ranked_idx] = torch.arange(ranked_idx.numel(), device=ranked_idx.device, dtype=ranked_idx.dtype)
        top_idx = int(ranked_idx[0].item())
        top5_idx = ranked_idx[: min(5, int(ranked_idx.numel()))]
        top1_hits.append(exact_t[top_idx].to(dtype=logits.dtype))
        top5_hits.append(exact_t[top5_idx].any().to(dtype=logits.dtype))
        for k, hits in topk_hits.items():
            topk_idx = ranked_idx[: min(int(k), int(ranked_idx.numel()))]
            hits.append(exact_t[topk_idx].any().to(dtype=logits.dtype))
        exact_oracles.append(exact_t.any().to(dtype=logits.dtype))
        pairset_oracles.append(pairset_t.any().to(dtype=logits.dtype))
        count_oracles.append(count_t.any().to(dtype=logits.dtype))
        num_candidates.append(score_t.new_tensor(float(score_t.numel())))
        decoded_seen_t = score_t.new_tensor(float(max(1, decoded_seen)))
        decoded_seen_values.append(decoded_seen_t)
        cap_hit_values.append(score_t.new_tensor(float(max_decoded_candidates > 0 and decoded_seen >= max_decoded_candidates)))
        unique_fraction_values.append(score_t.new_tensor(float(score_t.numel())) / decoded_seen_t)
        missing_rank = score_t.new_tensor(float(score_t.numel() + 1))
        if bool(exact_t.any()):
            exact_rank = rank_pos[exact_t].min().to(dtype=score_t.dtype) + 1.0
            exact_rank_present_values.append(exact_rank)
            exact_rank_missing_as_cap_values.append(exact_rank)
        else:
            exact_rank_missing_as_cap_values.append(missing_rank)
        if bool(pairset_t.any()):
            pairset_rank = rank_pos[pairset_t].min().to(dtype=score_t.dtype) + 1.0
            pairset_rank_present_values.append(pairset_rank)
            pairset_rank_missing_as_cap_values.append(pairset_rank)
        else:
            pairset_rank_missing_as_cap_values.append(missing_rank)
        positive_rates.append(exact_t.to(dtype=logits.dtype).mean())
        for grid_idx, (
            grid_mode,
            grid_count_w,
            grid_edit_pen,
            grid_variant_pen,
            grid_formed_w,
            grid_broken_w,
            grid_order_w,
            grid_class_w,
        ) in enumerate(score_grid_specs):
            grid_score = (
                float(grid_formed_w) * formed_lane_score_t
                + float(grid_broken_w) * broken_lane_score_t
                + float(grid_order_w) * order_lane_score_t
            )
            if grid_mode in {"mean", "avg", "average"}:
                grid_score = grid_score / selected_count_t.clamp_min(1.0)
            elif grid_mode in {"sqrt", "sqrt_norm", "sum_sqrt"}:
                grid_score = grid_score / selected_count_t.clamp_min(1.0).sqrt()
            elif grid_mode in {"log", "log_norm", "sum_log"}:
                grid_score = grid_score / torch.log1p(selected_count_t).clamp_min(1.0)
            if grid_count_w != 0.0:
                grid_score = grid_score + float(grid_count_w) * count_lp_t
            if grid_class_w != 0.0:
                grid_score = grid_score + float(grid_class_w) * class_score_t
            if grid_edit_pen != 0.0:
                grid_score = grid_score - float(grid_edit_pen) * selected_count_t
            if grid_variant_pen != 0.0:
                grid_score = grid_score - float(grid_variant_pen) * variant_rank_t
            grid_ranked_idx = torch.argsort(grid_score.detach(), descending=True)
            grid_top_idx = int(grid_ranked_idx[0].item())
            grid_top5_idx = grid_ranked_idx[: min(5, int(grid_ranked_idx.numel()))]
            grid_top1_hits[grid_idx].append(exact_t[grid_top_idx].to(dtype=logits.dtype))
            grid_top5_hits[grid_idx].append(exact_t[grid_top5_idx].any().to(dtype=logits.dtype))
        denom = torch.logsumexp(score_t, dim=0)
        if bool(exact_t.any()):
            losses.append(denom - torch.logsumexp(score_t[exact_t], dim=0))
        elif pairset_weight > 0.0 and bool(pairset_t.any()):
            losses.append(pairset_weight * (denom - torch.logsumexp(score_t[pairset_t], dim=0)))

    if losses:
        metrics["loss_product_editset_candidate_set_exact"] = torch.stack(losses).mean()
    if top1_hits:
        metrics["product_editset_candidate_set_top1_exact_match"] = torch.stack(top1_hits).mean().detach()
        metrics["product_editset_candidate_set_top5_exact_match"] = torch.stack(top5_hits).mean().detach()
        for k, hits in topk_hits.items():
            if hits:
                metrics[f"product_editset_candidate_set_top{k}_exact_match"] = torch.stack(hits).mean().detach()
        metrics["product_editset_candidate_set_oracle_exact_match"] = torch.stack(exact_oracles).mean().detach()
        metrics["product_editset_candidate_set_pairset_oracle_exact_match"] = torch.stack(pairset_oracles).mean().detach()
        metrics["product_editset_candidate_set_count_oracle_exact_match"] = torch.stack(count_oracles).mean().detach()
        metrics["product_editset_candidate_set_num_candidates_mean"] = torch.stack(num_candidates).mean().detach()
        metrics["product_editset_candidate_set_decoded_seen_mean"] = torch.stack(decoded_seen_values).mean().detach()
        metrics["product_editset_candidate_set_decoded_cap_hit_rate"] = torch.stack(cap_hit_values).mean().detach()
        metrics["product_editset_candidate_set_unique_fraction_mean"] = torch.stack(unique_fraction_values).mean().detach()
        if exact_rank_present_values:
            metrics["product_editset_candidate_set_best_exact_rank_present_mean"] = (
                torch.stack(exact_rank_present_values).mean().detach()
            )
        metrics["product_editset_candidate_set_best_exact_rank_missing_as_cap_mean"] = (
            torch.stack(exact_rank_missing_as_cap_values).mean().detach()
        )
        if pairset_rank_present_values:
            metrics["product_editset_candidate_set_best_pairset_rank_present_mean"] = (
                torch.stack(pairset_rank_present_values).mean().detach()
            )
        metrics["product_editset_candidate_set_best_pairset_rank_missing_as_cap_mean"] = (
            torch.stack(pairset_rank_missing_as_cap_values).mean().detach()
        )
        metrics["product_editset_candidate_set_positive_rate"] = torch.stack(positive_rates).mean().detach()
        best_grid_idx: int | None = None
        best_grid_top1: torch.Tensor | None = None
        best_grid_top5: torch.Tensor | None = None
        for grid_idx, hits in enumerate(grid_top1_hits):
            if not hits:
                continue
            grid_top1 = torch.stack(hits).mean().detach()
            grid_top5 = torch.stack(grid_top5_hits[grid_idx]).mean().detach()
            metrics[f"product_editset_candidate_set_scoregrid{grid_idx}_top1_exact_match"] = grid_top1
            metrics[f"product_editset_candidate_set_scoregrid{grid_idx}_top5_exact_match"] = grid_top5
            if best_grid_top1 is None or float(grid_top1.detach().item()) > float(best_grid_top1.detach().item()):
                best_grid_idx = grid_idx
                best_grid_top1 = grid_top1
                best_grid_top5 = grid_top5
        if best_grid_top1 is not None and best_grid_idx is not None:
            metrics["product_editset_candidate_set_scoregrid_best_top1_exact_match"] = best_grid_top1
            metrics["product_editset_candidate_set_scoregrid_best_top5_exact_match"] = best_grid_top5  # type: ignore[assignment]
            metrics["product_editset_candidate_set_scoregrid_best_index"] = zero.detach().new_tensor(float(best_grid_idx))
            metrics["product_editset_candidate_set_scoregrid_best_minus_primary_top1"] = (
                best_grid_top1 - metrics["product_editset_candidate_set_top1_exact_match"]
            ).detach()
    return metrics


def _product_editset_decoder_loss(
    out: dict[str, torch.Tensor],
    *,
    logits: torch.Tensor,
    target: torch.Tensor,
    r_bond: torch.Tensor,
    valid: torch.Tensor,
    action_target: torch.Tensor,
    true_changed: torch.Tensor,
    formed: torch.Tensor,
    broken: torch.Tensor,
    order_changed: torch.Tensor,
    product_typed_count_pred: torch.Tensor | None = None,
    main_change_score: torch.Tensor | None = None,
    cfg: dict[str, Any],
) -> dict[str, torch.Tensor]:
    action_logits = out.get("product_editset_action_logits")
    count_logits = out.get("product_editset_typed_count_logits")
    zero = logits.sum() * 0.0
    metrics: dict[str, torch.Tensor] = {
        "loss_product_editset_action_ce": zero,
        "loss_product_editset_typed_count_ce": zero,
        "loss_product_editset_typed_count_expectation": zero,
        "loss_product_editset_typed_count_asym_expectation": zero,
        "loss_product_editset_pair_set_count_ce": zero,
        "loss_product_editset_pair_set_count_expectation": zero,
        "loss_product_editset_pair_set_count_asym_expectation": zero,
        "loss_product_editset_pair_coverage": zero,
        "loss_product_editset_typed_pair_coverage": zero,
        "loss_product_editset_topcount_pair_coverage": zero,
        "loss_product_editset_typed_topcount_pair_coverage": zero,
        "loss_product_editset_gold_pair_nll": zero,
        "loss_product_editset_typed_gold_pair_nll": zero,
        "loss_product_editset_listwise": zero,
        "loss_product_editset_candidate_set_exact": zero,
        "product_editset_action_acc": zero.detach(),
        "product_editset_action_changed_acc": zero.detach(),
        "product_editset_typed_count_mae": zero.detach(),
        "product_editset_typed_count_pred_mean": zero.detach(),
        "product_editset_typed_count_expected_mae": zero.detach(),
        "product_editset_typed_count_expected_mean": zero.detach(),
        "product_editset_typed_count_true_mean": zero.detach(),
        "product_editset_pair_set_count_mae": zero.detach(),
        "product_editset_pair_set_count_pred_mean": zero.detach(),
        "product_editset_pair_set_count_expected_mae": zero.detach(),
        "product_editset_pair_set_count_expected_mean": zero.detach(),
        "product_editset_decode_typed_count_pred_mean": zero.detach(),
        "product_editset_decode_count_fallback_rate": zero.detach(),
        "product_editset_top1_exact_match": zero.detach(),
        "product_editset_top1_count_window_exact_match": zero.detach(),
        "product_editset_count_window_decode_typed_count_pred_mean": zero.detach(),
        "product_editset_oracle_count_exact_match": zero.detach(),
        "product_editset_pairset_oracle_exact_match": zero.detach(),
        "product_editset_listwise_margin": zero.detach(),
        "product_editset_candidate_set_top1_exact_match": zero.detach(),
        "product_editset_candidate_set_top5_exact_match": zero.detach(),
        "product_editset_candidate_set_oracle_exact_match": zero.detach(),
        "product_editset_candidate_set_pairset_oracle_exact_match": zero.detach(),
        "product_editset_candidate_set_count_oracle_exact_match": zero.detach(),
        "product_editset_candidate_set_num_candidates_mean": zero.detach(),
        "product_editset_candidate_set_positive_rate": zero.detach(),
    }
    if action_logits is None:
        return metrics

    action_logits_t = action_logits.to(device=logits.device, dtype=logits.dtype)
    score_source = str(cfg.get("product_editset_pair_score_source", "action") or "action").lower()
    lane_score_source = str(cfg.get("product_editset_lane_score_source", "action") or "action").lower()
    main_change_score_t = None
    if main_change_score is not None:
        main_change_score_t = main_change_score.to(device=logits.device, dtype=logits.dtype)
    decoder_score = out.get("product_editset_pair_score")
    pair_score_anchor = zero
    if decoder_score is not None and score_source not in {"pair", "pair_head", "decoder", "decoder_pair"}:
        pair_score_anchor = decoder_score.to(device=logits.device, dtype=logits.dtype).sum() * 0.0
    if main_change_score_t is not None and score_source in {"main_change", "change", "change_logit", "product_change", "main"}:
        decoder_score_t = main_change_score_t
    elif main_change_score_t is not None and score_source in {"action_plus_main_change", "main_change_plus_action", "action_main", "main_action"}:
        main_weight = float(cfg.get("product_editset_main_change_pair_weight", 1.0) or 1.0)
        decoder_score_t = torch.logsumexp(action_logits_t[..., 1:4], dim=-1) - action_logits_t[..., 0]
        decoder_score_t = decoder_score_t + main_weight * main_change_score_t
    elif decoder_score is None or score_source in {"action", "action_logits", "lane"}:
        decoder_score_t = torch.logsumexp(action_logits_t[..., 1:4], dim=-1) - action_logits_t[..., 0]
    else:
        decoder_score_t = decoder_score.to(device=logits.device, dtype=logits.dtype)
    formed_score = action_logits_t[..., 1] - action_logits_t[..., 0]
    broken_score = action_logits_t[..., 2] - action_logits_t[..., 0]
    order_score = action_logits_t[..., 3] - action_logits_t[..., 0]
    if main_change_score_t is not None and lane_score_source in {
        "action_plus_main_change",
        "main_change_plus_action",
        "action_main",
        "main_action",
    }:
        lane_weight = float(cfg.get("product_editset_main_change_lane_weight", 1.0) or 1.0)
        formed_score = formed_score + lane_weight * main_change_score_t
        broken_score = broken_score + lane_weight * main_change_score_t
        order_score = order_score + lane_weight * main_change_score_t
    elif main_change_score_t is not None and lane_score_source in {"main_change", "change", "change_logit", "product_change", "main"}:
        formed_score = main_change_score_t
        broken_score = main_change_score_t
        order_score = main_change_score_t

    if float(cfg.get("lambda_product_editset_action_ce", 0.0) or 0.0) > 0.0:
        class_weights_cfg = cfg.get("product_editset_action_class_weights", cfg.get("edit_action_class_weights", None))
        class_weights = None
        if class_weights_cfg is not None:
            class_weights = torch.as_tensor(class_weights_cfg, device=logits.device, dtype=logits.dtype)
            if class_weights.numel() != action_logits_t.shape[-1]:
                raise ValueError("product_editset_action_class_weights must match decoder action classes")
        action_ce = F.cross_entropy(
            action_logits_t[valid].float(),
            action_target[valid].long(),
            weight=class_weights.float() if class_weights is not None else None,
            reduction="none",
        ).to(dtype=logits.dtype)
        pair_weights = torch.ones_like(action_ce)
        changed_weight = float(cfg.get("product_editset_action_changed_weight", 1.0) or 1.0)
        if changed_weight != 1.0:
            pair_weights = torch.where(true_changed[valid], pair_weights.new_full((), changed_weight), pair_weights)
        metrics["loss_product_editset_action_ce"] = (action_ce * pair_weights).sum() / pair_weights.sum().clamp_min(1.0) + pair_score_anchor

    action_pred = action_logits_t.argmax(dim=-1)
    metrics["product_editset_action_acc"] = ((action_pred == action_target) & valid).sum().to(dtype=logits.dtype) / valid.sum().to(dtype=logits.dtype).clamp_min(1.0)
    changed_valid = true_changed & valid
    metrics["product_editset_action_changed_acc"] = (
        ((action_pred == action_target) & changed_valid).sum().to(dtype=logits.dtype)
        / changed_valid.sum().to(dtype=logits.dtype).clamp_min(1.0)
    )

    k_raw = cfg.get("product_editset_pool_k_values", cfg.get("pool_coverage_k_values", (64, 128)))
    if isinstance(k_raw, (int, float)):
        k_values = (int(k_raw),)
    else:
        k_values = tuple(int(v) for v in k_raw)
    typed_specs = (
        ("formed", formed_score, formed, valid & (r_bond == 0)),
        ("broken", broken_score, broken, valid & (r_bond > 0)),
        ("order", order_score, order_changed, valid & (r_bond > 0)),
    )
    if k_values and (
        float(cfg.get("lambda_product_editset_pair_coverage", 0.0) or 0.0) > 0.0
        or float(cfg.get("lambda_product_editset_typed_pair_coverage", 0.0) or 0.0) > 0.0
        or float(cfg.get("lambda_product_editset_topcount_pair_coverage", 0.0) or 0.0) > 0.0
        or float(cfg.get("lambda_product_editset_typed_topcount_pair_coverage", 0.0) or 0.0) > 0.0
        or bool(cfg.get("log_product_editset_coverage_metrics", False))
        or bool(cfg.get("log_product_editset_topcount_metrics", False))
    ):
        coverage_loss, coverage_metrics = _pool_coverage_loss(
            decoder_score_t,
            decoder_score_t,
            true_changed,
            valid,
            valid,
            k_values=k_values,
            margin=float(cfg.get("product_editset_pair_coverage_margin", cfg.get("pool_coverage_margin", 0.5)) or 0.5),
            prefix="product_editset_pool",
        )
        metrics["loss_product_editset_pair_coverage"] = coverage_loss
        metrics.update(coverage_metrics)
        typed_losses: list[torch.Tensor] = []
        typed_lane_weights = _three_lane_weights(
            cfg,
            "product_editset_typed_pair_coverage_lane_weights",
            device=logits.device,
            dtype=logits.dtype,
        )
        for name, lane_score, lane_gold, lane_valid in typed_specs:
            lane_loss, lane_metrics = _pool_coverage_loss(
                lane_score,
                lane_score,
                lane_gold,
                lane_valid,
                valid,
                k_values=k_values,
                margin=float(cfg.get("product_editset_typed_pair_coverage_margin", cfg.get("product_editset_pair_coverage_margin", 0.5)) or 0.5),
                prefix=f"product_editset_typed_{name}",
            )
            typed_losses.append(lane_loss)
            metrics.update(lane_metrics)
        if typed_losses:
            metrics["loss_product_editset_typed_pair_coverage"] = _weighted_mean_losses(typed_losses, typed_lane_weights)
        if (
            float(cfg.get("lambda_product_editset_topcount_pair_coverage", 0.0) or 0.0) > 0.0
            or bool(cfg.get("log_product_editset_topcount_metrics", False))
        ):
            topcount_loss, topcount_metrics = _topcount_coverage_loss(
                decoder_score_t,
                decoder_score_t,
                true_changed,
                valid,
                valid,
                margin=float(
                    cfg.get(
                        "product_editset_topcount_pair_coverage_margin",
                        cfg.get("product_editset_pair_coverage_margin", 0.5),
                    )
                    or 0.5
                ),
                prefix="product_editset_topcount",
            )
            metrics["loss_product_editset_topcount_pair_coverage"] = topcount_loss
            metrics.update(topcount_metrics)
        if (
            float(cfg.get("lambda_product_editset_typed_topcount_pair_coverage", 0.0) or 0.0) > 0.0
            or bool(cfg.get("log_product_editset_topcount_metrics", False))
        ):
            typed_topcount_losses: list[torch.Tensor] = []
            typed_topcount_lane_weights = _three_lane_weights(
                cfg,
                "product_editset_typed_topcount_pair_coverage_lane_weights",
                device=logits.device,
                dtype=logits.dtype,
            )
            for name, lane_score, lane_gold, lane_valid in typed_specs:
                lane_loss, lane_metrics = _topcount_coverage_loss(
                    lane_score,
                    lane_score,
                    lane_gold,
                    lane_valid,
                    valid,
                    margin=float(
                        cfg.get(
                            "product_editset_typed_topcount_pair_coverage_margin",
                            cfg.get("product_editset_topcount_pair_coverage_margin", 0.5),
                        )
                        or 0.5
                    ),
                    prefix=f"product_editset_typed_{name}_topcount",
                )
                typed_topcount_losses.append(lane_loss)
                metrics.update(lane_metrics)
            if typed_topcount_losses:
                metrics["loss_product_editset_typed_topcount_pair_coverage"] = _weighted_mean_losses(
                    typed_topcount_losses,
                    typed_topcount_lane_weights,
                )
    if (
        float(cfg.get("lambda_product_editset_gold_pair_nll", 0.0) or 0.0) > 0.0
        or float(cfg.get("lambda_product_editset_typed_gold_pair_nll", 0.0) or 0.0) > 0.0
        or bool(cfg.get("log_product_editset_gold_pair_nll_metrics", False))
    ):
        nll_negatives = int(cfg.get("product_editset_gold_pair_nll_negatives", 64) or 64)
        nll_temperature = float(cfg.get("product_editset_gold_pair_nll_temperature", 1.0) or 1.0)
        nll_loss, nll_metrics = _gold_pair_hard_negative_nll_loss(
            decoder_score_t,
            true_changed,
            valid,
            valid,
            num_negatives=nll_negatives,
            temperature=nll_temperature,
            prefix="product_editset_pool",
        )
        metrics["loss_product_editset_gold_pair_nll"] = nll_loss
        metrics.update(nll_metrics)
        typed_nll_losses: list[torch.Tensor] = []
        typed_nll_lane_weights = _three_lane_weights(
            cfg,
            "product_editset_typed_gold_pair_nll_lane_weights",
            device=logits.device,
            dtype=logits.dtype,
        )
        for name, lane_score, lane_gold, lane_valid in typed_specs:
            lane_loss, lane_metrics = _gold_pair_hard_negative_nll_loss(
                lane_score,
                lane_gold,
                lane_valid,
                valid,
                num_negatives=nll_negatives,
                temperature=nll_temperature,
                prefix=f"product_editset_typed_{name}",
            )
            typed_nll_losses.append(lane_loss)
            metrics.update(lane_metrics)
        if typed_nll_losses:
            metrics["loss_product_editset_typed_gold_pair_nll"] = _weighted_mean_losses(
                typed_nll_losses,
                typed_nll_lane_weights,
            )

    true_counts = torch.stack(
        [
            (formed & valid).flatten(1).sum(dim=1),
            (broken & valid).flatten(1).sum(dim=1),
            (order_changed & valid).flatten(1).sum(dim=1),
        ],
        dim=-1,
    ).to(dtype=logits.dtype)
    pair_set_count_logits = out.get("product_editset_pair_set_count_logits")
    pair_set_pred_counts = None
    pair_set_expected_counts = None
    if pair_set_count_logits is not None:
        pair_set_count_logits_t = pair_set_count_logits.to(device=logits.device, dtype=logits.dtype)
        pair_set_max_count = int(pair_set_count_logits_t.shape[-1]) - 1
        pair_set_pred_counts = pair_set_count_logits_t.argmax(dim=-1).long()
        pair_set_count_target = true_counts.long().clamp(0, pair_set_max_count)
        pair_set_true_counts = pair_set_count_target.to(dtype=logits.dtype)
        pair_set_count_bins = torch.arange(pair_set_max_count + 1, device=logits.device, dtype=logits.dtype)
        pair_set_count_probs = torch.softmax(pair_set_count_logits_t.float(), dim=-1).to(dtype=logits.dtype)
        pair_set_expected_counts = (pair_set_count_probs * pair_set_count_bins).sum(dim=-1)
        metrics["product_editset_pair_set_count_mae"] = (
            pair_set_pred_counts.to(dtype=logits.dtype) - pair_set_true_counts
        ).abs().sum(dim=-1).mean().detach()
        metrics["product_editset_pair_set_count_pred_mean"] = pair_set_pred_counts.to(dtype=logits.dtype).sum(dim=-1).mean().detach()
        metrics["product_editset_pair_set_count_expected_mae"] = (
            pair_set_expected_counts - pair_set_true_counts
        ).abs().sum(dim=-1).mean().detach()
        metrics["product_editset_pair_set_count_expected_mean"] = pair_set_expected_counts.sum(dim=-1).mean().detach()
        if float(cfg.get("lambda_product_editset_pair_set_count_ce", 0.0) or 0.0) > 0.0:
            pair_set_count_ce = F.cross_entropy(
                pair_set_count_logits_t.reshape(-1, pair_set_count_logits_t.shape[-1]).float(),
                pair_set_count_target.reshape(-1),
                reduction="none",
            ).to(dtype=logits.dtype)
            if bool(cfg.get("product_editset_pair_set_count_ce_weight_by_count", False)):
                target_f = pair_set_count_target.to(dtype=logits.dtype)
                weight = target_f.new_full(
                    target_f.shape,
                    float(cfg.get("product_editset_pair_set_count_ce_weight_base", 1.0) or 1.0),
                )
                slope = float(cfg.get("product_editset_pair_set_count_ce_weight_slope", 0.0) or 0.0)
                if slope != 0.0:
                    weight = weight + slope * target_f
                max_weight = cfg.get("product_editset_pair_set_count_ce_weight_max", None)
                if max_weight is not None:
                    weight = weight.clamp_max(float(max_weight))
                lane_weights_cfg = cfg.get("product_editset_pair_set_count_ce_lane_weights", None)
                if lane_weights_cfg is not None:
                    lane_weights = torch.as_tensor(lane_weights_cfg, device=logits.device, dtype=logits.dtype)
                    if lane_weights.numel() != 3:
                        raise ValueError("product_editset_pair_set_count_ce_lane_weights must have 3 values")
                    weight = weight * lane_weights.view(1, 3)
                flat_weight = weight.reshape(-1).detach()
                metrics["loss_product_editset_pair_set_count_ce"] = (
                    pair_set_count_ce * flat_weight
                ).sum() / flat_weight.sum().clamp_min(1.0)
            else:
                metrics["loss_product_editset_pair_set_count_ce"] = pair_set_count_ce.mean()
        if float(cfg.get("lambda_product_editset_pair_set_count_expectation", 0.0) or 0.0) > 0.0:
            metrics["loss_product_editset_pair_set_count_expectation"] = F.smooth_l1_loss(
                pair_set_expected_counts,
                pair_set_true_counts,
                reduction="mean",
            ).to(dtype=logits.dtype)
        if float(cfg.get("lambda_product_editset_pair_set_count_asym_expectation", 0.0) or 0.0) > 0.0:
            target_counts = pair_set_true_counts.unsqueeze(-1)
            bin_view = pair_set_count_bins.view(1, 1, -1)
            under_dist = torch.relu(target_counts - bin_view)
            over_dist = torch.relu(bin_view - target_counts)
            under_weight = float(cfg.get("product_editset_pair_set_count_under_weight", 2.0) or 2.0)
            over_weight = float(cfg.get("product_editset_pair_set_count_over_weight", 0.5) or 0.5)
            metrics["loss_product_editset_pair_set_count_asym_expectation"] = (
                pair_set_count_probs * (under_weight * under_dist + over_weight * over_dist)
            ).sum(dim=-1).mean()
    if count_logits is not None:
        count_logits_t = count_logits.to(device=logits.device, dtype=logits.dtype)
        max_count = int(count_logits_t.shape[-1]) - 1
        count_target = true_counts.long().clamp(0, max_count)
        count_bins = torch.arange(max_count + 1, device=logits.device, dtype=logits.dtype)
        count_probs = torch.softmax(count_logits_t.float(), dim=-1).to(dtype=logits.dtype)
        expected_counts = (count_probs * count_bins).sum(dim=-1)
        if float(cfg.get("lambda_product_editset_typed_count_ce", 0.0) or 0.0) > 0.0:
            count_ce = F.cross_entropy(
                count_logits_t.reshape(-1, count_logits_t.shape[-1]).float(),
                count_target.reshape(-1),
                reduction="none",
            ).to(dtype=logits.dtype)
            if bool(cfg.get("product_editset_typed_count_ce_weight_by_count", False)):
                count_target_f = count_target.to(dtype=logits.dtype)
                count_weight = count_target_f.new_full(count_target_f.shape, float(cfg.get("product_editset_typed_count_ce_weight_base", 1.0) or 1.0))
                slope = float(cfg.get("product_editset_typed_count_ce_weight_slope", 0.0) or 0.0)
                if slope != 0.0:
                    count_weight = count_weight + slope * count_target_f
                power = float(cfg.get("product_editset_typed_count_ce_weight_power", 1.0) or 1.0)
                if power != 1.0:
                    count_weight = count_weight.clamp_min(0.0).pow(power)
                max_weight = cfg.get("product_editset_typed_count_ce_weight_max", None)
                if max_weight is not None:
                    count_weight = count_weight.clamp_max(float(max_weight))
                lane_weights_cfg = cfg.get("product_editset_typed_count_ce_lane_weights", None)
                if lane_weights_cfg is not None:
                    lane_weights = torch.as_tensor(lane_weights_cfg, device=logits.device, dtype=logits.dtype)
                    if lane_weights.numel() != 3:
                        raise ValueError("product_editset_typed_count_ce_lane_weights must have 3 values")
                    count_weight = count_weight * lane_weights.view(1, 3)
                flat_weight = count_weight.reshape(-1).detach()
                metrics["loss_product_editset_typed_count_ce"] = (count_ce * flat_weight).sum() / flat_weight.sum().clamp_min(1.0)
            else:
                metrics["loss_product_editset_typed_count_ce"] = count_ce.mean()
        if float(cfg.get("lambda_product_editset_typed_count_expectation", 0.0) or 0.0) > 0.0:
            metrics["loss_product_editset_typed_count_expectation"] = F.smooth_l1_loss(
                expected_counts,
                true_counts.clamp(0, max_count),
                reduction="mean",
            ).to(dtype=logits.dtype)
        if float(cfg.get("lambda_product_editset_typed_count_asym_expectation", 0.0) or 0.0) > 0.0:
            target_counts = true_counts.clamp(0, max_count).unsqueeze(-1)
            bin_view = count_bins.view(1, 1, -1)
            under_dist = torch.relu(target_counts - bin_view)
            over_dist = torch.relu(bin_view - target_counts)
            under_weight = float(cfg.get("product_editset_typed_count_under_weight", 2.0) or 2.0)
            over_weight = float(cfg.get("product_editset_typed_count_over_weight", 0.5) or 0.5)
            metrics["loss_product_editset_typed_count_asym_expectation"] = (
                count_probs * (under_weight * under_dist + over_weight * over_dist)
            ).sum(dim=-1).mean()
        pred_counts = count_logits_t.argmax(dim=-1).long()
        metrics["product_editset_typed_count_mae"] = (pred_counts.to(dtype=logits.dtype) - true_counts).abs().sum(dim=-1).mean().detach()
        metrics["product_editset_typed_count_pred_mean"] = pred_counts.to(dtype=logits.dtype).sum(dim=-1).mean().detach()
        metrics["product_editset_typed_count_expected_mae"] = (expected_counts - true_counts).abs().sum(dim=-1).mean().detach()
        metrics["product_editset_typed_count_expected_mean"] = expected_counts.sum(dim=-1).mean().detach()
    else:
        pred_counts = true_counts.long().clamp(0, int(cfg.get("product_editset_decode_max_count", 16) or 16))
        expected_counts = pred_counts.to(dtype=logits.dtype)
    metrics["product_editset_typed_count_true_mean"] = true_counts.sum(dim=-1).mean().detach()

    decode_count_source = str(cfg.get("product_editset_decode_count_source", "decoder") or "decoder").lower()
    decode_counts = pred_counts
    fallback_rate = zero.detach()
    decode_max = int(count_logits.shape[-1] - 1) if count_logits is not None else int(cfg.get("product_editset_decode_max_count", 16) or 16)
    if decode_count_source in {"decoder_expected", "expected", "count_expected", "soft"} and count_logits is not None:
        decode_counts = torch.round(expected_counts).long().clamp(0, decode_max)
    elif decode_count_source in {"pair_set", "pairset", "pair_set_argmax", "pairset_argmax"} and pair_set_pred_counts is not None:
        decode_counts = pair_set_pred_counts.to(device=logits.device).long().clamp(0, decode_max)
    elif decode_count_source in {"pair_set_expected", "pairset_expected"} and pair_set_expected_counts is not None:
        decode_counts = torch.round(pair_set_expected_counts).long().clamp(0, decode_max)
    elif decode_count_source in {"product_typed_head", "typed_head", "product_typed", "main_typed_head"} and product_typed_count_pred is not None:
        decode_counts = torch.round(product_typed_count_pred.to(device=logits.device, dtype=logits.dtype)).long().clamp(0, decode_max)
    elif decode_count_source in {
        "decoder_or_product_typed_head",
        "decoder_product_typed_fallback",
        "hybrid_product_typed_head",
        "hybrid",
    } and product_typed_count_pred is not None:
        product_counts = torch.round(product_typed_count_pred.to(device=logits.device, dtype=logits.dtype)).long().clamp(0, decode_max)
        decoder_total = pred_counts.to(device=logits.device).sum(dim=-1)
        product_total = product_counts.sum(dim=-1)
        max_decoder_total = int(cfg.get("product_editset_decode_fallback_max_decoder_total_count", 2) or 2)
        min_product_total = int(
            cfg.get("product_editset_decode_fallback_min_product_total_count", max_decoder_total + 1)
            or (max_decoder_total + 1)
        )
        min_delta = int(cfg.get("product_editset_decode_fallback_min_delta", 1) or 1)
        max_product_total_cfg = cfg.get("product_editset_decode_fallback_max_product_total_count", None)
        if max_product_total_cfg is None:
            product_allowed = torch.ones_like(product_total, dtype=torch.bool)
        else:
            product_allowed = product_total <= int(max_product_total_cfg)
        fallback_mask = (
            (decoder_total <= max_decoder_total)
            & (product_total >= min_product_total)
            & (product_total >= decoder_total + min_delta)
            & product_allowed
        )
        decode_counts = torch.where(fallback_mask.unsqueeze(-1), product_counts, pred_counts)
        fallback_rate = fallback_mask.to(dtype=logits.dtype).mean().detach()
    elif decode_count_source in {"oracle", "target"}:
        decode_counts = true_counts.long().clamp(0, decode_max)
    metrics["product_editset_decode_typed_count_pred_mean"] = decode_counts.to(dtype=logits.dtype).sum(dim=-1).mean().detach()
    metrics["product_editset_decode_count_fallback_rate"] = fallback_rate

    list_losses: list[torch.Tensor] = []
    margins: list[torch.Tensor] = []
    listwise_margin = float(cfg.get("product_editset_listwise_margin", 0.5) or 0.5)
    for bidx in range(logits.shape[0]):
        gold_score = (
            formed_score[bidx][formed[bidx] & valid[bidx]].sum()
            + broken_score[bidx][broken[bidx] & valid[bidx]].sum()
            + order_score[bidx][order_changed[bidx] & valid[bidx]].sum()
        )
        neg_score = gold_score * 0.0
        has_any = False
        lanes = (
            (formed_score, formed, valid & (r_bond == 0)),
            (broken_score, broken, valid & (r_bond > 0)),
            (order_score, order_changed, valid & (r_bond > 0)),
        )
        for lane_score, lane_gold, lane_valid in lanes:
            k = int((lane_gold[bidx] & valid[bidx]).sum().item())
            if k <= 0:
                continue
            neg_mask = lane_valid[bidx] & ~true_changed[bidx]
            neg_vals = lane_score[bidx][neg_mask]
            if neg_vals.numel() == 0:
                continue
            neg_score = neg_score + torch.topk(neg_vals, k=min(k, int(neg_vals.numel())), largest=True).values.sum()
            has_any = True
        if has_any:
            margins.append((gold_score - neg_score).detach())
            list_losses.append(F.softplus(neg_score - gold_score + listwise_margin))
    if list_losses:
        metrics["loss_product_editset_listwise"] = torch.stack(list_losses).mean()
        metrics["product_editset_listwise_margin"] = torch.stack(margins).mean().to(dtype=logits.dtype).detach()

    candidate_set_metrics = _candidate_set_exact_first_loss(
        logits,
        action_logits_t,
        count_logits_t if count_logits is not None else None,
        decode_counts,
        expected_counts if count_logits is not None else None,
        true_counts,
        target,
        r_bond,
        valid,
        true_changed,
        formed_score,
        broken_score,
        order_score,
        cfg,
    )
    metrics.update(candidate_set_metrics)

    if bool(cfg.get("log_product_editset_decode_metrics", True)):
        decoded, decoded_pairset = _decode_editset_matrix(
            logits,
            action_logits_t,
            decode_counts,
            target,
            r_bond,
            valid,
            use_target_counts=False,
            formed_score=formed_score,
            broken_score=broken_score,
            order_score=order_score,
        )
        oracle_decoded, oracle_pairset = _decode_editset_matrix(
            logits,
            action_logits_t,
            true_counts.long(),
            target,
            r_bond,
            valid,
            use_target_counts=True,
            formed_score=formed_score,
            broken_score=broken_score,
            order_score=order_score,
        )
        metrics["product_editset_top1_exact_match"] = (
            ((decoded == target) | ~valid).flatten(1).all(dim=1).to(dtype=logits.dtype)
        ).mean().detach()
        if count_logits is not None and bool(cfg.get("product_editset_count_window_decode", False)):
            window_decoded, _, window_counts = _decode_editset_matrix_count_window(
                logits,
                action_logits_t,
                decode_counts,
                count_logits_t,
                target,
                r_bond,
                valid,
                formed_score=formed_score,
                broken_score=broken_score,
                order_score=order_score,
                window=int(cfg.get("product_editset_count_window", 1) or 1),
                top_classes=int(cfg.get("product_editset_count_window_top_classes", 2) or 2),
                count_logprob_weight=float(cfg.get("product_editset_count_window_count_logprob_weight", 1.0) or 0.0),
                score_mode=str(cfg.get("product_editset_count_window_score_mode", "sum") or "sum"),
                edit_penalty=float(cfg.get("product_editset_count_window_edit_penalty", 0.0) or 0.0),
            )
            metrics["product_editset_top1_count_window_exact_match"] = (
                ((window_decoded == target) | ~valid).flatten(1).all(dim=1).to(dtype=logits.dtype)
            ).mean().detach()
            metrics["product_editset_count_window_decode_typed_count_pred_mean"] = (
                window_counts.to(dtype=logits.dtype).sum(dim=-1).mean().detach()
            )
        metrics["product_editset_oracle_count_exact_match"] = (
            ((oracle_decoded == target) | ~valid).flatten(1).all(dim=1).to(dtype=logits.dtype)
        ).mean().detach()
        metrics["product_editset_pairset_oracle_exact_match"] = (
            (oracle_pairset == (true_changed & valid)).flatten(1).all(dim=1).to(dtype=logits.dtype)
        ).mean().detach()
    return metrics


def _dense_oracle_set_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    r_bond: torch.Tensor,
    true_changed: torch.Tensor,
    valid: torch.Tensor,
    *,
    margin: float,
    class_margin: float,
    max_k: int,
    pool_k: int,
    reduction: str = "mean",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    class_idx = torch.arange(logits.shape[-1], device=logits.device).view(1, 1, 1, -1)
    same_logit = logits.gather(-1, r_bond.unsqueeze(-1)).squeeze(-1)
    target_logit = logits.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    other_change_logit = torch.logsumexp(logits.masked_fill(class_idx == r_bond.unsqueeze(-1), -1.0e9), dim=-1)
    best_change_margin = other_change_logit - same_logit
    gold_margin = target_logit - same_logit
    wrong_class_logit = torch.max(
        logits.masked_fill(class_idx == target.unsqueeze(-1), -1.0e9),
        dim=-1,
    ).values
    set_losses: list[torch.Tensor] = []
    class_losses: list[torch.Tensor] = []
    proxy_hits: list[torch.Tensor] = []
    pool_hits: list[torch.Tensor] = []
    class_hits: list[torch.Tensor] = []
    use_mean = str(reduction or "mean").lower() in {"mean", "avg", "average"}
    for bidx in range(logits.shape[0]):
        gold_mask = true_changed[bidx] & valid[bidx]
        k_true = int(gold_mask.sum().item())
        if k_true <= 0:
            continue
        k = min(k_true, max(1, int(max_k)))
        gold_scores = gold_margin[bidx][gold_mask]
        if gold_scores.numel() > k:
            gold_selected = torch.topk(gold_scores, k=k, largest=False).values
        else:
            gold_selected = gold_scores
        gold_score = gold_selected.mean() if use_mean else gold_selected.sum()
        neg_mask = valid[bidx] & ~true_changed[bidx]
        neg_scores = best_change_margin[bidx][neg_mask]
        if neg_scores.numel() == 0:
            continue
        neg_selected = torch.topk(neg_scores, k=min(k, int(neg_scores.numel()))).values
        neg_score = neg_selected.mean() if use_mean else neg_selected.sum()
        set_losses.append(F.softplus(neg_score - gold_score + float(margin)))

        wrong_gold = wrong_class_logit[bidx][gold_mask]
        class_values = F.softplus(wrong_gold - target_logit[bidx][gold_mask] + float(class_margin))
        class_losses.append(class_values.mean())
        class_ok = (target_logit[bidx][gold_mask] > wrong_gold + float(class_margin)).all()
        proxy_hits.append(((gold_score > neg_score) & class_ok).to(dtype=logits.dtype))
        class_hits.append(class_ok.to(dtype=logits.dtype))

        pool_size = min(max(1, int(pool_k)), int(valid[bidx].sum().item()))
        flat_scores = best_change_margin[bidx].masked_fill(~valid[bidx], -1.0e9).flatten()
        top_values, top_indices = torch.topk(flat_scores, k=pool_size)
        selected_flat = torch.zeros_like(flat_scores, dtype=torch.bool)
        selected_flat.scatter_(0, top_indices, top_values > -1.0e8)
        pool_ok = (gold_mask.flatten() & ~selected_flat).sum() == 0
        pool_hits.append((pool_ok & class_ok).to(dtype=logits.dtype))
    zero = logits.sum() * 0.0
    if not set_losses:
        return zero, zero, zero, zero, zero
    return (
        torch.stack(set_losses).mean(),
        torch.stack(class_losses).mean() if class_losses else zero,
        torch.stack(proxy_hits).mean() if proxy_hits else zero,
        torch.stack(pool_hits).mean() if pool_hits else zero,
        torch.stack(class_hits).mean() if class_hits else zero,
    )


def _topk_change_metrics(
    change_prob: torch.Tensor,
    pred_if_changed: torch.Tensor,
    target: torch.Tensor,
    r_bond: torch.Tensor,
    true_changed: torch.Tensor,
    valid: torch.Tensor,
    *,
    k_values: tuple[int, ...] = (4, 8, 16, 32),
) -> dict[str, torch.Tensor]:
    metrics: dict[str, torch.Tensor] = {}
    true_count = (true_changed & valid).sum().to(dtype=change_prob.dtype)
    flat_scores = change_prob.masked_fill(~valid, -1.0e9).flatten(1)
    valid_flat = valid.flatten(1)
    true_flat = true_changed.flatten(1)
    for k in k_values:
        if k <= 0:
            continue
        k_eff = min(int(k), flat_scores.shape[1])
        values, indices = torch.topk(flat_scores, k=k_eff, dim=1)
        selected_flat = torch.zeros_like(flat_scores, dtype=torch.bool)
        selected_flat.scatter_(1, indices, values > -1.0e8)
        selected_flat = selected_flat & valid_flat
        selected = selected_flat.view_as(valid)
        tp = (selected_flat & true_flat).sum().to(dtype=change_prob.dtype)
        pred_count = selected_flat.sum().to(dtype=change_prob.dtype)
        precision = _safe_div(tp, pred_count)
        recall = _safe_div(tp, true_count)
        f1 = _safe_div(2.0 * precision * recall, precision + recall)
        pred_topk = torch.where(selected, pred_if_changed, r_bond)
        true_formed = true_changed & (r_bond == 0) & (target > 0) & valid
        true_broken = true_changed & (r_bond > 0) & (target == 0) & valid
        true_order = true_changed & (r_bond > 0) & (target > 0) & valid
        pred_formed = selected & (r_bond == 0) & (pred_if_changed > 0) & valid
        pred_broken = selected & (r_bond > 0) & (pred_if_changed == 0) & valid
        pred_order = selected & (r_bond > 0) & (pred_if_changed > 0) & (pred_if_changed != r_bond) & valid
        formed_tp = pred_formed & true_formed & (pred_if_changed == target)
        broken_tp = pred_broken & true_broken
        order_tp = pred_order & true_order & (pred_if_changed == target)
        exact = (((pred_topk == target) | ~valid).flatten(1).all(dim=1).to(dtype=change_prob.dtype)).mean()
        pred_changed_count = selected.flatten(1).sum(dim=1).to(dtype=change_prob.dtype)
        true_changed_count = (true_changed & valid).flatten(1).sum(dim=1).to(dtype=change_prob.dtype)
        prefix = f"topk_k{k}"
        metrics[f"{prefix}_precision"] = precision
        metrics[f"{prefix}_recall"] = recall
        metrics[f"{prefix}_F1"] = f1
        metrics[f"{prefix}_matrix_exact_match"] = exact
        metrics[f"{prefix}_change_count_mae"] = (pred_changed_count - true_changed_count).abs().mean()
        metrics[f"{prefix}_formed_precision"] = _safe_div(
            formed_tp.sum().to(dtype=change_prob.dtype),
            pred_formed.sum().to(dtype=change_prob.dtype),
        )
        metrics[f"{prefix}_formed_recall"] = _safe_div(
            formed_tp.sum().to(dtype=change_prob.dtype),
            true_formed.sum().to(dtype=change_prob.dtype),
        )
        metrics[f"{prefix}_broken_precision"] = _safe_div(
            broken_tp.sum().to(dtype=change_prob.dtype),
            pred_broken.sum().to(dtype=change_prob.dtype),
        )
        metrics[f"{prefix}_broken_recall"] = _safe_div(
            broken_tp.sum().to(dtype=change_prob.dtype),
            true_broken.sum().to(dtype=change_prob.dtype),
        )
        metrics[f"{prefix}_order_precision"] = _safe_div(
            order_tp.sum().to(dtype=change_prob.dtype),
            pred_order.sum().to(dtype=change_prob.dtype),
        )
        metrics[f"{prefix}_order_recall"] = _safe_div(
            order_tp.sum().to(dtype=change_prob.dtype),
            true_order.sum().to(dtype=change_prob.dtype),
        )
    return metrics


def _variable_topk_change_metrics(
    change_prob: torch.Tensor,
    pred_if_changed: torch.Tensor,
    target: torch.Tensor,
    r_bond: torch.Tensor,
    true_changed: torch.Tensor,
    valid: torch.Tensor,
    k_per_sample: torch.Tensor,
    *,
    prefix: str = "adaptive_k",
) -> dict[str, torch.Tensor]:
    metrics: dict[str, torch.Tensor] = {}
    if change_prob.numel() == 0:
        return metrics
    flat_scores = change_prob.masked_fill(~valid, -1.0e9).flatten(1)
    valid_flat = valid.flatten(1)
    true_flat = true_changed.flatten(1)
    max_k = int(k_per_sample.detach().max().clamp_min(0).item()) if k_per_sample.numel() else 0
    max_k = min(max_k, flat_scores.shape[1])
    if max_k <= 0:
        selected_flat = torch.zeros_like(flat_scores, dtype=torch.bool)
    else:
        values, indices = torch.topk(flat_scores, k=max_k, dim=1)
        rank_selected = torch.arange(max_k, device=flat_scores.device).view(1, max_k) < k_per_sample.long().clamp_min(0).view(-1, 1)
        selected_flat = torch.zeros_like(flat_scores, dtype=torch.bool)
        selected_flat.scatter_(1, indices, rank_selected & (values > -1.0e8))
    selected_flat = selected_flat & valid_flat
    selected = selected_flat.view_as(valid)
    tp = (selected_flat & true_flat).sum().to(dtype=change_prob.dtype)
    pred_count = selected_flat.sum().to(dtype=change_prob.dtype)
    true_count = (true_flat & valid_flat).sum().to(dtype=change_prob.dtype)
    precision = _safe_div(tp, pred_count)
    recall = _safe_div(tp, true_count)
    f1 = _safe_div(2.0 * precision * recall, precision + recall)
    pred_matrix = torch.where(selected, pred_if_changed, r_bond)
    exact = (((pred_matrix == target) | ~valid).flatten(1).all(dim=1).to(dtype=change_prob.dtype)).mean()
    pred_changed_count = selected.flatten(1).sum(dim=1).to(dtype=change_prob.dtype)
    true_changed_count = (true_changed & valid).flatten(1).sum(dim=1).to(dtype=change_prob.dtype)
    true_formed = true_changed & (r_bond == 0) & (target > 0) & valid
    true_broken = true_changed & (r_bond > 0) & (target == 0) & valid
    true_order = true_changed & (r_bond > 0) & (target > 0) & valid
    pred_formed = selected & (r_bond == 0) & (pred_if_changed > 0) & valid
    pred_broken = selected & (r_bond > 0) & (pred_if_changed == 0) & valid
    pred_order = selected & (r_bond > 0) & (pred_if_changed > 0) & (pred_if_changed != r_bond) & valid
    formed_tp = pred_formed & true_formed & (pred_if_changed == target)
    broken_tp = pred_broken & true_broken
    order_tp = pred_order & true_order & (pred_if_changed == target)
    metrics[f"{prefix}_precision"] = precision
    metrics[f"{prefix}_recall"] = recall
    metrics[f"{prefix}_F1"] = f1
    metrics[f"{prefix}_matrix_exact_match"] = exact
    metrics[f"{prefix}_change_count_mae"] = (pred_changed_count - true_changed_count).abs().mean()
    metrics[f"{prefix}_mean_k"] = k_per_sample.to(dtype=change_prob.dtype).mean()
    metrics[f"{prefix}_formed_precision"] = _safe_div(
        formed_tp.sum().to(dtype=change_prob.dtype),
        pred_formed.sum().to(dtype=change_prob.dtype),
    )
    metrics[f"{prefix}_formed_recall"] = _safe_div(
        formed_tp.sum().to(dtype=change_prob.dtype),
        true_formed.sum().to(dtype=change_prob.dtype),
    )
    metrics[f"{prefix}_broken_precision"] = _safe_div(
        broken_tp.sum().to(dtype=change_prob.dtype),
        pred_broken.sum().to(dtype=change_prob.dtype),
    )
    metrics[f"{prefix}_broken_recall"] = _safe_div(
        broken_tp.sum().to(dtype=change_prob.dtype),
        true_broken.sum().to(dtype=change_prob.dtype),
    )
    metrics[f"{prefix}_order_precision"] = _safe_div(
        order_tp.sum().to(dtype=change_prob.dtype),
        pred_order.sum().to(dtype=change_prob.dtype),
    )
    metrics[f"{prefix}_order_recall"] = _safe_div(
        order_tp.sum().to(dtype=change_prob.dtype),
        true_order.sum().to(dtype=change_prob.dtype),
    )
    return metrics


def _typed_variable_topk_change_metrics(
    change_prob: torch.Tensor,
    pred_if_changed: torch.Tensor,
    target: torch.Tensor,
    r_bond: torch.Tensor,
    true_changed: torch.Tensor,
    valid: torch.Tensor,
    k_formed: torch.Tensor,
    k_broken: torch.Tensor,
    k_order: torch.Tensor,
    *,
    prefix: str = "typed_adaptive_k",
) -> dict[str, torch.Tensor]:
    metrics: dict[str, torch.Tensor] = {}
    if change_prob.numel() == 0:
        return metrics
    flat_scores = change_prob.flatten(1)
    valid_flat = valid.flatten(1)

    def _select(candidate: torch.Tensor, k_per_sample: torch.Tensor) -> torch.Tensor:
        candidate_flat = candidate.flatten(1) & valid_flat
        masked_scores = flat_scores.masked_fill(~candidate_flat, -1.0e9)
        max_k = int(k_per_sample.detach().max().clamp_min(0).item()) if k_per_sample.numel() else 0
        max_k = min(max_k, masked_scores.shape[1])
        selected_flat = torch.zeros_like(candidate_flat, dtype=torch.bool)
        if max_k > 0:
            values, indices = torch.topk(masked_scores, k=max_k, dim=1)
            rank_selected = torch.arange(max_k, device=masked_scores.device).view(1, max_k) < k_per_sample.long().clamp_min(0).view(-1, 1)
            selected_flat.scatter_(1, indices, rank_selected & (values > -1.0e8))
        return selected_flat & candidate_flat

    formed_candidate = valid & (r_bond == 0) & (pred_if_changed > 0)
    broken_candidate = valid & (r_bond > 0) & (pred_if_changed == 0)
    order_candidate = valid & (r_bond > 0) & (pred_if_changed > 0) & (pred_if_changed != r_bond)
    selected_flat = (
        _select(formed_candidate, k_formed)
        | _select(broken_candidate, k_broken)
        | _select(order_candidate, k_order)
    )
    selected_flat = selected_flat & valid_flat
    selected = selected_flat.view_as(valid)
    true_flat = true_changed.flatten(1)
    tp = (selected_flat & true_flat).sum().to(dtype=change_prob.dtype)
    pred_count = selected_flat.sum().to(dtype=change_prob.dtype)
    true_count = (true_flat & valid_flat).sum().to(dtype=change_prob.dtype)
    precision = _safe_div(tp, pred_count)
    recall = _safe_div(tp, true_count)
    f1 = _safe_div(2.0 * precision * recall, precision + recall)
    pred_matrix = torch.where(selected, pred_if_changed, r_bond)
    exact = (((pred_matrix == target) | ~valid).flatten(1).all(dim=1).to(dtype=change_prob.dtype)).mean()
    pred_changed_count = selected.flatten(1).sum(dim=1).to(dtype=change_prob.dtype)
    true_changed_count = (true_changed & valid).flatten(1).sum(dim=1).to(dtype=change_prob.dtype)
    true_formed = true_changed & (r_bond == 0) & (target > 0) & valid
    true_broken = true_changed & (r_bond > 0) & (target == 0) & valid
    true_order = true_changed & (r_bond > 0) & (target > 0) & valid
    pred_formed = selected & (r_bond == 0) & (pred_if_changed > 0) & valid
    pred_broken = selected & (r_bond > 0) & (pred_if_changed == 0) & valid
    pred_order = selected & (r_bond > 0) & (pred_if_changed > 0) & (pred_if_changed != r_bond) & valid
    formed_tp = pred_formed & true_formed & (pred_if_changed == target)
    broken_tp = pred_broken & true_broken
    order_tp = pred_order & true_order & (pred_if_changed == target)
    typed_k_sum = (
        k_formed.to(dtype=change_prob.dtype)
        + k_broken.to(dtype=change_prob.dtype)
        + k_order.to(dtype=change_prob.dtype)
    )
    metrics[f"{prefix}_precision"] = precision
    metrics[f"{prefix}_recall"] = recall
    metrics[f"{prefix}_F1"] = f1
    metrics[f"{prefix}_matrix_exact_match"] = exact
    metrics[f"{prefix}_change_count_mae"] = (pred_changed_count - true_changed_count).abs().mean()
    metrics[f"{prefix}_mean_k"] = typed_k_sum.mean()
    metrics[f"{prefix}_formed_mean_k"] = k_formed.to(dtype=change_prob.dtype).mean()
    metrics[f"{prefix}_broken_mean_k"] = k_broken.to(dtype=change_prob.dtype).mean()
    metrics[f"{prefix}_order_mean_k"] = k_order.to(dtype=change_prob.dtype).mean()
    metrics[f"{prefix}_formed_precision"] = _safe_div(
        formed_tp.sum().to(dtype=change_prob.dtype),
        pred_formed.sum().to(dtype=change_prob.dtype),
    )
    metrics[f"{prefix}_formed_recall"] = _safe_div(
        formed_tp.sum().to(dtype=change_prob.dtype),
        true_formed.sum().to(dtype=change_prob.dtype),
    )
    metrics[f"{prefix}_broken_precision"] = _safe_div(
        broken_tp.sum().to(dtype=change_prob.dtype),
        pred_broken.sum().to(dtype=change_prob.dtype),
    )
    metrics[f"{prefix}_broken_recall"] = _safe_div(
        broken_tp.sum().to(dtype=change_prob.dtype),
        true_broken.sum().to(dtype=change_prob.dtype),
    )
    metrics[f"{prefix}_order_precision"] = _safe_div(
        order_tp.sum().to(dtype=change_prob.dtype),
        pred_order.sum().to(dtype=change_prob.dtype),
    )
    metrics[f"{prefix}_order_recall"] = _safe_div(
        order_tp.sum().to(dtype=change_prob.dtype),
        true_order.sum().to(dtype=change_prob.dtype),
    )
    return metrics


def _bond_order_values(num_classes: int, cfg: dict[str, Any], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    values = cfg.get("bond_order_values", None)
    if values is None:
        base = [0.0, 1.0, 2.0, 3.0, 1.5]
        if num_classes > len(base):
            base.extend(float(i) for i in range(len(base), num_classes))
        values = base[:num_classes]
    out = torch.as_tensor(values, device=device, dtype=dtype)
    if out.numel() != num_classes:
        raise ValueError(f"bond_order_values must have {num_classes} entries")
    return out


def _default_max_valence_by_atomic_number() -> dict[int, float]:
    # Conservative upper bounds used only as soft decoder penalties.
    return {
        1: 1.0,
        5: 4.0,
        6: 4.0,
        7: 4.0,
        8: 3.0,
        9: 1.0,
        14: 4.0,
        15: 5.0,
        16: 6.0,
        17: 1.0,
        35: 1.0,
        53: 1.0,
    }


def _max_valence_tensor(
    atomic_number: torch.Tensor | None,
    cfg: dict[str, Any],
    *,
    n_atoms: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    default = float(cfg.get("edit_set_default_max_valence", 8.0) or 8.0)
    out = torch.full((n_atoms,), default, dtype=dtype)
    if atomic_number is None:
        return out
    table = _default_max_valence_by_atomic_number()
    table.update({int(k): float(v) for k, v in (cfg.get("edit_set_max_valence_by_atomic_number", {}) or {}).items()})
    z = atomic_number.long().view(-1)
    for idx in range(min(int(z.numel()), n_atoms)):
        value = table.get(int(z[idx].item()))
        if value is not None:
            out[idx] = float(value)
    return out


def _edit_set_metrics(
    change_score: torch.Tensor,
    pred_if_changed: torch.Tensor,
    target: torch.Tensor,
    r_bond: torch.Tensor,
    true_changed: torch.Tensor,
    valid: torch.Tensor,
    k_per_sample: torch.Tensor,
    cfg: dict[str, Any],
    *,
    logits: torch.Tensor | None = None,
    order_values: torch.Tensor | None = None,
    degree_pred: torch.Tensor | None = None,
    product_rc_logits: torch.Tensor | None = None,
    atomic_number: torch.Tensor | None = None,
    d_r: torch.Tensor | None = None,
    d_ts_guide: torch.Tensor | None = None,
    distance_scale: float = 10.0,
    count_pred: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    if not bool(cfg.get("edit_set_metrics", False)):
        return {}
    device = change_score.device
    dtype = change_score.dtype
    pool_size = int(cfg.get("edit_set_pool_size", 16) or 16)
    topn = int(cfg.get("edit_set_topn", 16) or 16)
    max_combos = int(cfg.get("edit_set_max_combos", 4096) or 4096)
    constrained = bool(cfg.get("edit_set_constrained", False))
    exact_top1 = []
    exact_topn = []
    oracle_possible = []
    avg_candidates = []
    flat_score = change_score.detach().flatten(1).float().cpu()
    flat_pred = pred_if_changed.detach().flatten(1).cpu()
    flat_target = target.detach().flatten(1).cpu()
    flat_r = r_bond.detach().flatten(1).cpu()
    flat_true = true_changed.detach().flatten(1).cpu()
    flat_valid = valid.detach().flatten(1).cpu()
    k_cpu = k_per_sample.detach().long().cpu()
    n_atoms = int(target.shape[-1])

    flat_class_score = flat_score
    if logits is not None:
        logits_cpu = logits.detach().float().cpu()
        pred_cpu = pred_if_changed.detach().long().cpu()
        r_cpu = r_bond.detach().long().cpu()
        selected_logit = logits_cpu.gather(-1, pred_cpu.unsqueeze(-1)).squeeze(-1)
        same_logit = logits_cpu.gather(-1, r_cpu.unsqueeze(-1)).squeeze(-1)
        flat_class_score = (selected_logit - same_logit).flatten(1)
    flat_change_logprob = F.logsigmoid(flat_score)
    flat_nochange_logprob = F.logsigmoid(-flat_score)

    order_values_cpu = None if order_values is None else order_values.detach().float().cpu()
    degree_cpu = None if degree_pred is None else degree_pred.detach().float().cpu()
    rc_prob_cpu = None
    if product_rc_logits is not None:
        rc_prob_cpu = torch.sigmoid(product_rc_logits.detach().float()).cpu()
    atomic_cpu = None if atomic_number is None else atomic_number.detach().long().cpu()
    d_delta_cpu = None
    if d_r is not None and d_ts_guide is not None:
        d_delta_cpu = ((d_ts_guide.detach().float() - d_r.detach().float()) * float(distance_scale)).flatten(1).cpu()
    count_pred_cpu = count_pred.detach().float().cpu() if count_pred is not None else k_cpu.float()

    constrained_exact_top1: list[float] = []
    constrained_exact_topn: list[float] = []
    constrained_precision: list[float] = []
    constrained_recall: list[float] = []
    constrained_f1: list[float] = []
    constrained_count_mae: list[float] = []
    constrained_valence_violation: list[float] = []
    constrained_avg_k: list[float] = []
    constrained_avg_candidates: list[float] = []
    constrained_gold_count_in_search: list[float] = []
    constrained_pool_gold_pairs: list[float] = []

    for bidx in range(flat_score.shape[0]):
        valid_idx = torch.nonzero(flat_valid[bidx], as_tuple=False).flatten()
        true_idx = set(torch.nonzero(flat_true[bidx] & flat_valid[bidx], as_tuple=False).flatten().tolist())
        if valid_idx.numel() == 0:
            exact_top1.append(0.0)
            exact_topn.append(0.0)
            oracle_possible.append(0.0)
            avg_candidates.append(0.0)
            if constrained:
                constrained_exact_top1.append(0.0)
                constrained_exact_topn.append(0.0)
                constrained_precision.append(0.0)
                constrained_recall.append(0.0)
                constrained_f1.append(0.0)
                constrained_count_mae.append(float(len(true_idx)))
                constrained_valence_violation.append(0.0)
                constrained_avg_k.append(0.0)
                constrained_avg_candidates.append(0.0)
                constrained_gold_count_in_search.append(0.0)
                constrained_pool_gold_pairs.append(0.0)
            continue
        scores = flat_score[bidx, valid_idx]
        take = min(pool_size, int(valid_idx.numel()))
        _, order = torch.topk(scores, k=take)
        pool = valid_idx[order].tolist()
        pool_nochange_logprob = float(flat_nochange_logprob[bidx, pool].sum().item()) if pool else 0.0
        k = int(k_cpu[bidx].item())
        k = max(0, min(k, len(pool)))
        candidates: list[tuple[float, tuple[int, ...]]] = []
        if k == 0:
            candidates = [(0.0, tuple())]
        else:
            combo_iter = itertools.combinations(pool, k)
            for combo_idx, combo in enumerate(combo_iter):
                if combo_idx >= max_combos:
                    break
                score = float(flat_score[bidx, list(combo)].sum().item())
                candidates.append((score, tuple(combo)))
        if not candidates:
            candidates = [(0.0, tuple(pool[:k]))]
        candidates.sort(key=lambda item: item[0], reverse=True)
        avg_candidates.append(float(len(candidates)))

        def is_exact(combo: tuple[int, ...]) -> bool:
            selected = set(combo)
            if selected != true_idx:
                return False
            if not selected:
                return len(true_idx) == 0
            sel = list(selected)
            return bool(torch.all(flat_pred[bidx, sel] == flat_target[bidx, sel]).item())

        exact_top1.append(1.0 if is_exact(candidates[0][1]) else 0.0)
        exact_topn.append(1.0 if any(is_exact(combo) for _, combo in candidates[:topn]) else 0.0)
        pool_set = set(pool)
        possible = true_idx.issubset(pool_set)
        if possible and true_idx:
            sel = list(true_idx)
            possible = bool(torch.all(flat_pred[bidx, sel] == flat_target[bidx, sel]).item())
        oracle_possible.append(1.0 if possible else 0.0)

        if not constrained:
            continue

        base_count = float(count_pred_cpu[bidx].item()) if count_pred_cpu is not None else float(k_cpu[bidx].item())
        count_window = int(cfg.get("edit_set_count_window", 2) or 0)
        min_k = int(cfg.get("edit_set_min_k", 0) or 0)
        max_k_cfg = int(cfg.get("edit_set_max_k", max(pool_size, 1)) or max(pool_size, 1))
        center_k = int(round(base_count))
        k_values_cfg = cfg.get("edit_set_count_values", None)
        if k_values_cfg is not None:
            k_values = {int(v) for v in k_values_cfg}
        else:
            k_values = set(range(center_k - count_window, center_k + count_window + 1))
            if bool(cfg.get("edit_set_always_include_zero", True)):
                k_values.add(0)
        k_values = {max(0, min(int(kv), len(pool), max_k_cfg)) for kv in k_values if int(kv) >= min_k}
        if not k_values:
            k_values = {max(0, min(center_k, len(pool), max_k_cfg))}
        true_count = len(true_idx)
        constrained_gold_count_in_search.append(1.0 if true_count in k_values else 0.0)
        constrained_pool_gold_pairs.append(1.0 if true_idx.issubset(set(pool)) else 0.0)

        reactant_valence = torch.zeros((n_atoms,), dtype=torch.float32)
        max_valence = _max_valence_tensor(
            None if atomic_cpu is None else atomic_cpu[bidx],
            cfg,
            n_atoms=n_atoms,
            dtype=torch.float32,
        )
        if order_values_cpu is not None:
            r_classes = flat_r[bidx].long().clamp(0, int(order_values_cpu.numel()) - 1)
            r_order = order_values_cpu[r_classes]
            for idx_flat in torch.nonzero(flat_valid[bidx], as_tuple=False).flatten().tolist():
                i = int(idx_flat) // n_atoms
                j = int(idx_flat) % n_atoms
                val = float(r_order[idx_flat].item())
                reactant_valence[i] += val
                reactant_valence[j] += val
            pred_classes = flat_pred[bidx].long().clamp(0, int(order_values_cpu.numel()) - 1)
            pred_order = order_values_cpu[pred_classes]
            delta_order = pred_order - r_order
        else:
            delta_order = torch.zeros_like(flat_score[bidx])

        degree_ref = None
        if degree_cpu is not None:
            degree_ref = degree_cpu[bidx].view(-1)[:n_atoms]
        rc_ref = None
        if rc_prob_cpu is not None:
            rc_ref = rc_prob_cpu[bidx].view(-1)[:n_atoms]

        count_penalty = float(cfg.get("edit_set_count_penalty", 0.25) or 0.0)
        degree_penalty = float(cfg.get("edit_set_degree_penalty", 0.10) or 0.0)
        valence_penalty = float(cfg.get("edit_set_valence_penalty", 0.50) or 0.0)
        rc_bonus = float(cfg.get("edit_set_rc_bonus", 0.10) or 0.0)
        rc_uncovered_penalty = float(cfg.get("edit_set_rc_uncovered_penalty", 0.05) or 0.0)
        rc_threshold = float(cfg.get("edit_set_rc_threshold", 0.5) or 0.5)
        ts_delta_weight = float(cfg.get("edit_set_ts_delta_weight", 0.0) or 0.0)
        class_score_weight = float(cfg.get("edit_set_class_score_weight", 1.0) or 0.0)
        change_logprob_weight = float(cfg.get("edit_set_change_logprob_weight", 0.0) or 0.0)
        unselected_logprob_weight = float(cfg.get("edit_set_unselected_logprob_weight", 0.0) or 0.0)
        beam_size = int(cfg.get("edit_set_beam_size", 0) or 0)

        def candidate_score(combo: tuple[int, ...]) -> tuple[float, float]:
            score = 0.0
            degree_delta = torch.zeros((n_atoms,), dtype=torch.float32)
            touched = torch.zeros((n_atoms,), dtype=torch.bool)
            valence_violation = 0.0
            if combo:
                combo_list = list(combo)
                if class_score_weight:
                    score += class_score_weight * float(flat_class_score[bidx, combo_list].sum().item())
                if change_logprob_weight:
                    score += change_logprob_weight * float(flat_change_logprob[bidx, combo_list].sum().item())
                if unselected_logprob_weight:
                    score += unselected_logprob_weight * (
                        pool_nochange_logprob - float(flat_nochange_logprob[bidx, combo_list].sum().item())
                    )
                for idx_flat in combo_list:
                    i = int(idx_flat) // n_atoms
                    j = int(idx_flat) % n_atoms
                    delta = float(delta_order[idx_flat].item())
                    degree_delta[i] += delta
                    degree_delta[j] += delta
                    touched[i] = True
                    touched[j] = True
                    if rc_ref is not None and rc_bonus:
                        score += rc_bonus * 0.5 * float(rc_ref[i].item() + rc_ref[j].item())
                    if d_delta_cpu is not None and ts_delta_weight:
                        r_cls = int(flat_r[bidx, idx_flat].item())
                        p_cls = int(flat_pred[bidx, idx_flat].item())
                        delta_dist = float(d_delta_cpu[bidx, idx_flat].item())
                        if r_cls == 0 and p_cls > 0:
                            score += ts_delta_weight * (-delta_dist)
                        elif r_cls > 0 and p_cls == 0:
                            score += ts_delta_weight * delta_dist
                        elif r_cls > 0 and p_cls > 0 and r_cls != p_cls:
                            score += ts_delta_weight * abs(delta_dist)
            elif unselected_logprob_weight:
                score += unselected_logprob_weight * pool_nochange_logprob
            if count_penalty:
                score -= count_penalty * abs(float(len(combo)) - base_count)
            if degree_ref is not None and degree_penalty:
                score -= degree_penalty * float((degree_delta - degree_ref).abs().mean().item())
            if valence_penalty:
                final_valence = reactant_valence + degree_delta
                overflow = torch.relu(final_valence - max_valence)
                underflow = torch.relu(-final_valence)
                valence_violation = float((overflow + underflow).sum().item())
                score -= valence_penalty * valence_violation
            if rc_ref is not None and rc_uncovered_penalty:
                uncovered = (rc_ref > rc_threshold) & ~touched
                if bool(uncovered.any()):
                    score -= rc_uncovered_penalty * float(rc_ref[uncovered].sum().item())
            return score, valence_violation

        constrained_candidates: list[tuple[float, tuple[int, ...], float]] = []
        combo_budget = max(1, max_combos)
        if beam_size > 0:
            max_k_search = max(k_values) if k_values else 0
            states: list[tuple[float, tuple[int, ...]]] = [(0.0, tuple())]
            for idx_flat in pool:
                pair_base = float(flat_class_score[bidx, idx_flat].item())
                expanded = list(states)
                for partial_score, combo in states:
                    if len(combo) < max_k_search:
                        expanded.append((partial_score + pair_base, combo + (idx_flat,)))
                expanded.sort(key=lambda item: item[0], reverse=True)
                states = expanded[: max(1, beam_size)]
            seen_combos: set[tuple[int, ...]] = set()
            for _, combo in states:
                if len(combo) not in k_values or combo in seen_combos:
                    continue
                seen_combos.add(combo)
                score, violation = candidate_score(combo)
                constrained_candidates.append((score, combo, violation))
                if len(constrained_candidates) >= combo_budget:
                    break
            if 0 in k_values and tuple() not in seen_combos and len(constrained_candidates) < combo_budget:
                score, violation = candidate_score(tuple())
                constrained_candidates.append((score, tuple(), violation))
        else:
            for k_value in sorted(k_values):
                if k_value == 0:
                    score, violation = candidate_score(tuple())
                    constrained_candidates.append((score, tuple(), violation))
                    continue
                for combo_idx, combo in enumerate(itertools.combinations(pool, int(k_value))):
                    if combo_idx >= combo_budget or len(constrained_candidates) >= combo_budget:
                        break
                    score, violation = candidate_score(tuple(combo))
                    constrained_candidates.append((score, tuple(combo), violation))
                if len(constrained_candidates) >= combo_budget:
                    break
        if not constrained_candidates:
            score, violation = candidate_score(tuple(pool[: max(0, min(center_k, len(pool)))]))
            constrained_candidates.append((score, tuple(pool[: max(0, min(center_k, len(pool)))]), violation))
        constrained_candidates.sort(key=lambda item: item[0], reverse=True)
        constrained_avg_candidates.append(float(len(constrained_candidates)))

        best_combo = constrained_candidates[0][1]
        best_selected = set(best_combo)
        tp = len(best_selected & true_idx)
        pred_count = len(best_selected)
        precision = float(tp) / float(pred_count) if pred_count > 0 else (1.0 if true_count == 0 else 0.0)
        recall = float(tp) / float(true_count) if true_count > 0 else 1.0
        f1 = 0.0 if precision + recall <= 0.0 else 2.0 * precision * recall / (precision + recall)
        constrained_precision.append(precision)
        constrained_recall.append(recall)
        constrained_f1.append(f1)
        constrained_count_mae.append(abs(float(pred_count) - float(true_count)))
        constrained_valence_violation.append(float(constrained_candidates[0][2]))
        constrained_avg_k.append(float(pred_count))
        constrained_exact_top1.append(1.0 if is_exact(best_combo) else 0.0)
        constrained_exact_topn.append(1.0 if any(is_exact(combo) for _, combo, _ in constrained_candidates[:topn]) else 0.0)
    out = {
        "editset_top1_exact_match": torch.tensor(exact_top1, device=device, dtype=dtype).mean(),
        "editset_topn_exact_match": torch.tensor(exact_topn, device=device, dtype=dtype).mean(),
        f"editset_top{topn}_exact_match": torch.tensor(exact_topn, device=device, dtype=dtype).mean(),
        "editset_pool_oracle_exact_possible": torch.tensor(oracle_possible, device=device, dtype=dtype).mean(),
        "editset_num_candidates_mean": torch.tensor(avg_candidates, device=device, dtype=dtype).mean(),
    }
    if constrained:
        out.update(
            {
                "editset_constrained_top1_exact_match": torch.tensor(constrained_exact_top1, device=device, dtype=dtype).mean(),
                "editset_constrained_topn_exact_match": torch.tensor(constrained_exact_topn, device=device, dtype=dtype).mean(),
                f"editset_constrained_top{topn}_exact_match": torch.tensor(
                    constrained_exact_topn, device=device, dtype=dtype
                ).mean(),
                "editset_constrained_change_precision": torch.tensor(constrained_precision, device=device, dtype=dtype).mean(),
                "editset_constrained_change_recall": torch.tensor(constrained_recall, device=device, dtype=dtype).mean(),
                "editset_constrained_change_F1": torch.tensor(constrained_f1, device=device, dtype=dtype).mean(),
                "editset_constrained_change_count_mae": torch.tensor(constrained_count_mae, device=device, dtype=dtype).mean(),
                "editset_constrained_valence_violation": torch.tensor(
                    constrained_valence_violation, device=device, dtype=dtype
                ).mean(),
                "editset_constrained_mean_k": torch.tensor(constrained_avg_k, device=device, dtype=dtype).mean(),
                "editset_constrained_num_candidates_mean": torch.tensor(
                    constrained_avg_candidates, device=device, dtype=dtype
                ).mean(),
                "editset_constrained_gold_count_in_search": torch.tensor(
                    constrained_gold_count_in_search, device=device, dtype=dtype
                ).mean(),
                "editset_constrained_pool_gold_pairs": torch.tensor(
                    constrained_pool_gold_pairs, device=device, dtype=dtype
                ).mean(),
            }
        )
    return out



def compute_product_bond_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    cfg: dict[str, Any] | None = None,
) -> dict[str, torch.Tensor]:
    cfg = cfg or {}
    compute_diagnostics = not bool(cfg.get("skip_diagnostics", cfg.get("loss_only", False)))
    logits = out["product_bond_logits"]
    if "has_product_bond" in batch:
        product_rows = batch["has_product_bond"].to(device=logits.device).bool()
        if not bool(product_rows.any()):
            zero = logits.sum() * 0.0
            return {"loss": zero, "loss_product_bond_total": zero, "loss_bond_ce": zero, "change_F1": zero}
        if not bool(product_rows.all()):
            bsz = int(logits.shape[0])

            def _select_batch_rows(value: Any) -> Any:
                if isinstance(value, torch.Tensor) and value.ndim > 0 and int(value.shape[0]) == bsz:
                    return value.to(device=logits.device)[product_rows]
                return value

            out = {key: _select_batch_rows(value) for key, value in out.items()}
            batch = {key: _select_batch_rows(value) for key, value in batch.items()}
            logits = out["product_bond_logits"]
    target = batch["P_bond_type_matrix"].to(device=logits.device).long().clamp(0, logits.shape[-1] - 1)
    atom_mask = batch["R_atom_mask"].to(device=logits.device).bool()
    valid = make_offdiag_mask(atom_mask)
    if "bond_valid_mask" in batch:
        valid = valid & batch["bond_valid_mask"].to(device=logits.device).bool()
    pair_valid_full = valid
    n = int(valid.shape[-1])
    upper = torch.triu(torch.ones((n, n), device=logits.device, dtype=torch.bool), diagonal=1).view(1, n, n)
    valid = valid & upper
    if not bool(valid.any()):
        zero = logits.sum() * 0.0
        return {"loss": zero, "loss_product_bond_total": zero, "loss_bond_ce": zero, "change_F1": zero}

    r_bond = batch.get("R_bond_type_matrix")
    r_bond_t = torch.zeros_like(target) if r_bond is None else r_bond.to(device=logits.device).long().clamp(0, logits.shape[-1] - 1)
    changed = target != r_bond_t
    formed = (r_bond_t == 0) & (target > 0)
    broken = (r_bond_t > 0) & (target == 0)
    order_changed = (r_bond_t > 0) & (target > 0) & changed
    action_target = torch.zeros_like(target)
    action_target = torch.where(formed, action_target.new_full((), 1), action_target)
    action_target = torch.where(broken, action_target.new_full((), 2), action_target)
    action_target = torch.where(order_changed, action_target.new_full((), 3), action_target)
    action_logits = out.get("product_edit_action_logits")
    if action_logits is not None:
        logits = _fuse_edit_action_logits(
            logits,
            action_logits,
            r_bond_t,
            weight=float(cfg.get("edit_action_fusion_weight", 0.0) or 0.0),
        )
    changed_full = changed & pair_valid_full
    product_rc_target = changed_full.any(dim=1) | changed_full.any(dim=2)
    if "formal_charge" in batch and "product_formal_charge" in batch:
        r_charge_for_rc = batch["formal_charge"].to(device=logits.device).long()
        p_charge_for_rc = batch["product_formal_charge"].to(device=logits.device).long()
        product_rc_target = product_rc_target | ((r_charge_for_rc != p_charge_for_rc) & atom_mask)
    flat_logits = logits[valid]
    flat_target = target[valid]
    class_weights_cfg = cfg.get("class_weights", None)
    class_weights = None
    if class_weights_cfg is not None:
        class_weights = torch.as_tensor(class_weights_cfg, device=logits.device, dtype=logits.dtype)
        if class_weights.numel() != logits.shape[-1]:
            raise ValueError(f"product bond class_weights must have {logits.shape[-1]} values")
    ce = F.cross_entropy(
        flat_logits.float(),
        flat_target,
        weight=class_weights.float() if class_weights is not None else None,
        reduction="none",
    )
    focal_gamma = float(cfg.get("focal_gamma", 0.0) or 0.0)
    if focal_gamma > 0.0:
        pt = torch.softmax(flat_logits.float(), dim=-1).gather(1, flat_target.view(-1, 1)).squeeze(1).clamp(1.0e-6, 1.0)
        ce = ce * (1.0 - pt).pow(focal_gamma)

    weights = torch.ones_like(target, device=logits.device, dtype=logits.dtype)
    change_weight = float(cfg.get("change_pair_weight", 1.0) or 1.0)
    reactant_bond_weight = float(cfg.get("reactant_bond_weight", 1.0) or 1.0)
    formed_weight = float(cfg.get("formed_pair_weight", change_weight) or change_weight)
    broken_weight = float(cfg.get("broken_pair_weight", change_weight) or change_weight)
    weights = torch.where(changed, torch.maximum(weights, weights.new_full((), change_weight)), weights)
    weights = torch.where(r_bond_t > 0, torch.maximum(weights, weights.new_full((), reactant_bond_weight)), weights)
    weights = torch.where(formed, torch.maximum(weights, weights.new_full((), formed_weight)), weights)
    weights = torch.where(broken, torch.maximum(weights, weights.new_full((), broken_weight)), weights)
    flat_weights = weights[valid]
    weighted_ce = ce.to(dtype=flat_weights.dtype) * flat_weights
    if bool(cfg.get("balance_changed_pairs", False)):
        flat_changed = changed[valid]
        pos_loss = weighted_ce[flat_changed].sum() / flat_weights[flat_changed].sum().clamp_min(1.0)
        neg_loss = weighted_ce[~flat_changed].sum() / flat_weights[~flat_changed].sum().clamp_min(1.0)
        loss_ce = (
            float(cfg.get("changed_loss_weight", 1.0)) * pos_loss
            + float(cfg.get("unchanged_loss_weight", 0.25)) * neg_loss
        )
    else:
        loss_ce = weighted_ce.sum() / flat_weights.sum().clamp_min(1.0)

    pred = logits.argmax(dim=-1)
    probs = torch.softmax(logits.float(), dim=-1).to(dtype=logits.dtype)
    loss_product_delta_action = loss_ce * 0.0
    product_delta_action_acc = loss_ce * 0.0
    product_delta_action_changed_acc = loss_ce * 0.0
    product_delta_action_edit_precision = loss_ce * 0.0
    product_delta_action_edit_recall = loss_ce * 0.0
    product_delta_action_edit_f1 = loss_ce * 0.0
    product_delta_action_target_edit_rate = loss_ce * 0.0
    product_delta_action_pred_edit_rate = loss_ce * 0.0
    delta_logits = out.get("product_delta_logits")
    if delta_logits is not None:
        delta_logits = delta_logits.to(device=logits.device, dtype=logits.dtype)
        delta_classes = int(delta_logits.shape[-1])
        delta_target = torch.where(target == r_bond_t, torch.zeros_like(target), target + 1).clamp(0, delta_classes - 1)
        flat_delta_logits = delta_logits[valid]
        flat_delta_target = delta_target[valid]
        delta_class_weights_cfg = cfg.get("product_delta_action_class_weights", cfg.get("delta_action_class_weights", None))
        delta_class_weights = None
        if delta_class_weights_cfg is not None:
            delta_class_weights = torch.as_tensor(delta_class_weights_cfg, device=logits.device, dtype=logits.dtype)
            if delta_class_weights.numel() != delta_classes:
                raise ValueError(f"product_delta_action_class_weights must have {delta_classes} values")
        delta_ce = F.cross_entropy(
            flat_delta_logits.float(),
            flat_delta_target,
            weight=delta_class_weights.float() if delta_class_weights is not None else None,
            reduction="none",
        ).to(dtype=logits.dtype)
        target_edit_flat = flat_delta_target > 0
        delta_weights = torch.where(
            target_edit_flat,
            delta_ce.new_full(delta_ce.shape, float(cfg.get("product_delta_action_edit_weight", cfg.get("change_pair_weight", 1.0)) or 1.0)),
            delta_ce.new_full(delta_ce.shape, float(cfg.get("product_delta_action_keep_weight", 1.0) or 1.0)),
        )
        if bool(cfg.get("balance_product_delta_action", False)):
            edit_loss = (delta_ce[target_edit_flat] * delta_weights[target_edit_flat]).sum() / delta_weights[target_edit_flat].sum().clamp_min(1.0)
            keep_loss = (delta_ce[~target_edit_flat] * delta_weights[~target_edit_flat]).sum() / delta_weights[~target_edit_flat].sum().clamp_min(1.0)
            loss_product_delta_action = (
                float(cfg.get("product_delta_action_edit_loss_weight", 1.0) or 1.0) * edit_loss
                + float(cfg.get("product_delta_action_keep_loss_weight", 0.25) or 0.25) * keep_loss
            )
        else:
            loss_product_delta_action = (delta_ce * delta_weights).sum() / delta_weights.sum().clamp_min(1.0)
        delta_pred = delta_logits.argmax(dim=-1)
        delta_target_edit = (delta_target > 0) & valid
        delta_pred_edit = (delta_pred > 0) & valid
        product_delta_action_acc = ((delta_pred == delta_target) & valid).sum().to(dtype=logits.dtype) / valid.sum().to(dtype=logits.dtype).clamp_min(1.0)
        product_delta_action_changed_acc = (
            ((delta_pred == delta_target) & delta_target_edit).sum().to(dtype=logits.dtype)
            / delta_target_edit.sum().to(dtype=logits.dtype).clamp_min(1.0)
        )
        delta_tp = (delta_pred_edit & delta_target_edit).sum().to(dtype=logits.dtype)
        delta_fp = (delta_pred_edit & ~delta_target_edit & valid).sum().to(dtype=logits.dtype)
        delta_fn = (~delta_pred_edit & delta_target_edit).sum().to(dtype=logits.dtype)
        product_delta_action_edit_precision = _safe_div(delta_tp, delta_tp + delta_fp)
        product_delta_action_edit_recall = _safe_div(delta_tp, delta_tp + delta_fn)
        product_delta_action_edit_f1 = _safe_div(
            2.0 * product_delta_action_edit_precision * product_delta_action_edit_recall,
            product_delta_action_edit_precision + product_delta_action_edit_recall,
        )
        product_delta_action_target_edit_rate = delta_target_edit.sum().to(dtype=logits.dtype) / valid.sum().to(dtype=logits.dtype).clamp_min(1.0)
        product_delta_action_pred_edit_rate = delta_pred_edit.sum().to(dtype=logits.dtype) / valid.sum().to(dtype=logits.dtype).clamp_min(1.0)
    same_prob = probs.gather(-1, r_bond_t.unsqueeze(-1)).squeeze(-1)
    same_logit = logits.gather(-1, r_bond_t.unsqueeze(-1)).squeeze(-1)
    class_idx_for_change = torch.arange(logits.shape[-1], device=logits.device).view(1, 1, 1, -1)
    other_logits = logits.masked_fill(class_idx_for_change == r_bond_t.unsqueeze(-1), -1.0e9)
    bond_change_logit = torch.logsumexp(other_logits, dim=-1) - same_logit
    change_class_logits = logits.masked_fill(class_idx_for_change == r_bond_t.unsqueeze(-1), -1.0e9)
    pred_if_changed = change_class_logits.argmax(dim=-1)
    explicit_change_logits = out.get("product_change_logits")
    change_score_source = str(cfg.get("change_score_source", cfg.get("change_logit_source", "bond")) or "bond").lower()
    change_score_explicit_used = logits.new_tensor(0.0)
    change_score_action_used = logits.new_tensor(0.0)
    if explicit_change_logits is not None and change_score_source in {"explicit", "head", "product_change_head"}:
        change_logit = explicit_change_logits.to(device=logits.device, dtype=logits.dtype)
        change_score_explicit_used = logits.new_tensor(1.0)
    elif explicit_change_logits is not None and change_score_source in {
        "blend",
        "mixed",
        "bond_plus_head",
        "blend_action",
        "bond_plus_action",
        "blend_head_action",
        "bond_plus_head_plus_action",
    }:
        explicit_logit = explicit_change_logits.to(device=logits.device, dtype=logits.dtype)
        explicit_weight = float(cfg.get("explicit_change_logit_weight", 0.5) or 0.5)
        explicit_weight = max(0.0, min(1.0, explicit_weight))
        change_logit = (1.0 - explicit_weight) * bond_change_logit + explicit_weight * explicit_logit
        change_score_explicit_used = logits.new_tensor(explicit_weight)
    else:
        change_logit = bond_change_logit
    if action_logits is not None:
        action_logits_t_for_score = action_logits.to(device=logits.device, dtype=logits.dtype)
        if action_logits_t_for_score.shape[-1] >= 4:
            action_change_logit = torch.logsumexp(action_logits_t_for_score[..., 1:4], dim=-1) - action_logits_t_for_score[..., 0]
            if change_score_source in {"action", "edit_action", "action_head"}:
                change_logit = action_change_logit
                change_score_action_used = logits.new_tensor(1.0)
            else:
                action_weight = float(cfg.get("edit_action_change_logit_weight", cfg.get("action_change_logit_weight", 0.0)) or 0.0)
                if change_score_source in {
                    "blend_action",
                    "bond_plus_action",
                    "blend_head_action",
                    "bond_plus_head_plus_action",
                } and action_weight <= 0.0:
                    action_weight = 0.25
                action_weight = max(0.0, min(1.0, action_weight))
                if action_weight > 0.0:
                    change_logit = (1.0 - action_weight) * change_logit + action_weight * action_change_logit
                    change_score_action_used = logits.new_tensor(action_weight)
    change_prob = torch.sigmoid(change_logit.float()).to(dtype=logits.dtype).clamp(0.0, 1.0)

    loss_candidate_ce = loss_ce * 0.0
    loss_candidate_change = loss_ce * 0.0
    loss_pair_ranking = loss_ce * 0.0
    loss_editset_ranking = loss_ce * 0.0
    loss_formed_change = loss_ce * 0.0
    loss_formed_type = loss_ce * 0.0
    loss_explicit_change = loss_ce * 0.0
    loss_edit_action = loss_ce * 0.0
    loss_pool_coverage = loss_ce * 0.0
    loss_typed_pool_coverage = loss_ce * 0.0
    pool_coverage_metrics: dict[str, torch.Tensor] = {}
    edit_action_acc = loss_ce * 0.0
    edit_action_formed_precision = loss_ce * 0.0
    edit_action_formed_recall = loss_ce * 0.0
    edit_action_pred_formed_rate = loss_ce * 0.0
    loss_dense_oracle_set = loss_ce * 0.0
    loss_dense_oracle_class = loss_ce * 0.0
    dense_oracle_set_proxy = loss_ce * 0.0
    dense_pair_pool_oracle = loss_ce * 0.0
    dense_oracle_class_ok = loss_ce * 0.0
    candidate_pair_rate = loss_ce * 0.0
    candidate_positive_rate = loss_ce * 0.0
    hard_negative_rate = loss_ce * 0.0
    candidate_recall = loss_ce * 0.0
    hard_negatives = torch.zeros_like(valid, dtype=torch.bool)
    selected_candidate_pairs = torch.zeros_like(valid, dtype=torch.bool)
    if bool(cfg.get("use_candidate_pair_loss", False)):
        rc_pair_mode = str(cfg.get("candidate_pair_mode", "target_rc_any")).lower()
        rc_any = product_rc_target[:, :, None] | product_rc_target[:, None, :]
        rc_both = product_rc_target[:, :, None] & product_rc_target[:, None, :]
        if rc_pair_mode in {"target_rc_both", "rc_both", "both"}:
            candidate_base = valid & rc_both
        elif rc_pair_mode in {"target_rc_any", "rc_any", "any"}:
            candidate_base = valid & rc_any
        else:
            candidate_base = valid
        if bool(cfg.get("candidate_include_reactant_bonds", True)):
            candidate_base = candidate_base | (valid & (r_bond_t > 0))
        if bool(cfg.get("candidate_include_all_positive", True)):
            candidate_base = candidate_base | (valid & changed)
        negative_base = candidate_base & ~changed
        hard_negatives = _select_topk_mask(
            change_prob.detach(),
            negative_base,
            int(cfg.get("hard_negative_pairs_per_sample", 64) or 0),
        )
        selected_candidate_pairs = (changed & valid) | hard_negatives
        candidate_pair_rate = selected_candidate_pairs.sum().to(dtype=logits.dtype) / valid.sum().to(dtype=logits.dtype).clamp_min(1.0)
        candidate_positive_rate = (changed & selected_candidate_pairs).sum().to(dtype=logits.dtype) / selected_candidate_pairs.sum().to(dtype=logits.dtype).clamp_min(1.0)
        hard_negative_rate = hard_negatives.sum().to(dtype=logits.dtype) / valid.sum().to(dtype=logits.dtype).clamp_min(1.0)
        candidate_recall = (changed & selected_candidate_pairs).sum().to(dtype=logits.dtype) / (changed & valid).sum().to(dtype=logits.dtype).clamp_min(1.0)
        if bool(selected_candidate_pairs.any()):
            candidate_ce_values = F.cross_entropy(
                logits[selected_candidate_pairs].float(),
                target[selected_candidate_pairs],
                weight=class_weights.float() if class_weights is not None else None,
                reduction="none",
            ).to(dtype=logits.dtype)
            candidate_weights = torch.where(
                changed[selected_candidate_pairs],
                logits.new_full(candidate_ce_values.shape, float(cfg.get("candidate_positive_weight", 4.0))),
                logits.new_full(candidate_ce_values.shape, float(cfg.get("candidate_negative_weight", 1.0))),
            )
            loss_candidate_ce = (candidate_ce_values * candidate_weights).sum() / candidate_weights.sum().clamp_min(1.0)
            candidate_change_values = _binary_pair_loss_with_logits(
                change_logit[selected_candidate_pairs],
                changed[selected_candidate_pairs],
                loss_type=str(cfg.get("candidate_change_loss_type", cfg.get("change_loss_type", "asymmetric_focal"))),
                gamma_pos=float(cfg.get("candidate_focal_gamma_pos", cfg.get("focal_gamma_pos", 0.0)) or 0.0),
                gamma_neg=float(cfg.get("candidate_focal_gamma_neg", cfg.get("focal_gamma_neg", 3.0)) or 0.0),
                pos_weight=float(cfg.get("candidate_change_pos_weight", 1.0) or 1.0),
            )
            loss_candidate_change = _reduce_binary_change_loss(
                candidate_change_values,
                changed[selected_candidate_pairs],
                candidate_weights,
                balance=bool(cfg.get("balance_candidate_change_bce", cfg.get("balance_change_bce", False))),
                positive_loss_weight=float(cfg.get("candidate_change_positive_loss_weight", 1.0) or 1.0),
                negative_loss_weight=float(cfg.get("candidate_change_negative_loss_weight", 1.0) or 1.0),
            )
        if float(cfg.get("lambda_pair_ranking", 0.0) or 0.0) > 0.0:
            loss_pair_ranking = _ranking_loss(
                change_logit,
                changed & valid,
                hard_negatives,
                margin=float(cfg.get("pair_ranking_margin", 1.0)),
            )
    if float(cfg.get("lambda_editset_ranking", 0.0) or 0.0) > 0.0:
        loss_editset_ranking = _editset_ranking_loss(
            logits,
            target,
            r_bond_t,
            changed,
            valid,
            margin=float(cfg.get("editset_ranking_margin", 1.0) or 1.0),
            max_k=int(cfg.get("editset_ranking_max_k", 12) or 12),
        )
    pool_k_raw = cfg.get("pool_coverage_k_values", cfg.get("pool_coverage_k", ()))
    if isinstance(pool_k_raw, int):
        pool_k_values = (int(pool_k_raw),)
    elif isinstance(pool_k_raw, str):
        pool_k_values = tuple(int(part.strip()) for part in pool_k_raw.split(",") if part.strip())
    else:
        pool_k_values = tuple(int(value) for value in pool_k_raw) if pool_k_raw else ()
    use_pool_coverage = (
        float(cfg.get("lambda_pool_coverage", 0.0) or 0.0) > 0.0
        or float(cfg.get("lambda_typed_pool_coverage", 0.0) or 0.0) > 0.0
        or bool(cfg.get("log_pool_coverage_metrics", False))
    )
    if use_pool_coverage and pool_k_values:
        target_logit = logits.gather(-1, target.unsqueeze(-1)).squeeze(-1)
        target_margin = target_logit - same_logit
        loss_pool_coverage, pool_coverage_metrics = _pool_coverage_loss(
            target_margin,
            change_logit,
            changed,
            valid,
            valid,
            k_values=pool_k_values,
            margin=float(cfg.get("pool_coverage_margin", 0.5) or 0.5),
            prefix="pool",
        )
        if float(cfg.get("lambda_typed_pool_coverage", 0.0) or 0.0) > 0.0 or bool(cfg.get("log_typed_pool_coverage_metrics", False)):
            formed_score = torch.logsumexp(logits[..., 1:].float(), dim=-1).to(dtype=logits.dtype) - logits[..., 0]
            broken_score = logits[..., 0] - same_logit
            order_class_mask = (class_idx_for_change > 0) & (class_idx_for_change != r_bond_t.unsqueeze(-1))
            order_score = (
                torch.logsumexp(logits.masked_fill(~order_class_mask, -1.0e9).float(), dim=-1).to(dtype=logits.dtype)
                - same_logit
            )
            typed_losses: list[torch.Tensor] = []
            for lane_name, lane_score, lane_gold, lane_candidates in (
                ("typed_formed", formed_score, formed, r_bond_t == 0),
                ("typed_broken", broken_score, broken, r_bond_t > 0),
                ("typed_order", order_score, order_changed, r_bond_t > 0),
            ):
                lane_loss, lane_metrics = _pool_coverage_loss(
                    target_margin,
                    lane_score,
                    lane_gold,
                    lane_candidates,
                    valid,
                    k_values=pool_k_values,
                    margin=float(cfg.get("typed_pool_coverage_margin", cfg.get("pool_coverage_margin", 0.5)) or 0.5),
                    prefix=lane_name,
                )
                typed_losses.append(lane_loss)
                pool_coverage_metrics.update(lane_metrics)
            if typed_losses:
                loss_typed_pool_coverage = torch.stack(typed_losses).mean()
    lambda_formed_change = float(cfg.get("lambda_formed_change_bce", 0.0) or 0.0)
    lambda_formed_type = float(cfg.get("lambda_formed_type_ce", 0.0) or 0.0)
    no_reactant_bond = valid & (r_bond_t == 0)
    if lambda_formed_change > 0.0 and bool(no_reactant_bond.any()):
        formed_logits = torch.logsumexp(logits[..., 1:].float(), dim=-1) - logits[..., 0].float()
        formed_values = _binary_pair_loss_with_logits(
            formed_logits[no_reactant_bond],
            formed[no_reactant_bond],
            loss_type=str(cfg.get("formed_change_loss_type", cfg.get("change_loss_type", "asymmetric_focal"))),
            gamma_pos=float(cfg.get("formed_focal_gamma_pos", cfg.get("focal_gamma_pos", 0.0)) or 0.0),
            gamma_neg=float(cfg.get("formed_focal_gamma_neg", cfg.get("focal_gamma_neg", 4.0)) or 0.0),
            pos_weight=float(cfg.get("formed_change_pos_weight", cfg.get("change_bce_pos_weight", 1.0)) or 1.0),
        )
        formed_weights = torch.where(
            formed[no_reactant_bond],
            logits.new_full(formed_values.shape, float(cfg.get("formed_positive_weight", formed_weight))),
            logits.new_full(formed_values.shape, float(cfg.get("formed_negative_weight", 1.0))),
        )
        loss_formed_change = (formed_values.to(dtype=logits.dtype) * formed_weights).sum() / formed_weights.sum().clamp_min(1.0)
    if lambda_formed_type > 0.0 and bool((formed & valid).any()):
        formed_type_values = F.cross_entropy(
            logits[formed & valid].float(),
            target[formed & valid],
            weight=class_weights.float() if class_weights is not None else None,
            reduction="none",
        ).to(dtype=logits.dtype)
        loss_formed_type = formed_type_values.mean()
    lambda_edit_action = float(cfg.get("lambda_edit_action_ce", 0.0) or 0.0)
    if action_logits is not None:
        action_logits_t = action_logits.to(device=logits.device, dtype=logits.dtype)
        action_weight_cfg = cfg.get("edit_action_class_weights", None)
        action_class_weights = None
        if action_weight_cfg is not None:
            action_class_weights = torch.as_tensor(action_weight_cfg, device=logits.device, dtype=logits.dtype)
            if action_class_weights.numel() != action_logits_t.shape[-1]:
                raise ValueError(f"edit_action_class_weights must have {action_logits_t.shape[-1]} values")
        if lambda_edit_action > 0.0:
            action_ce = F.cross_entropy(
                action_logits_t[valid].float(),
                action_target[valid],
                weight=action_class_weights.float() if action_class_weights is not None else None,
                reduction="none",
            ).to(dtype=logits.dtype)
            action_pair_weights = torch.ones_like(action_ce)
            action_changed_weight = float(cfg.get("edit_action_changed_weight", 1.0) or 1.0)
            if action_changed_weight != 1.0:
                action_pair_weights = torch.where(changed[valid], action_pair_weights.new_full((), action_changed_weight), action_pair_weights)
            loss_edit_action = (action_ce * action_pair_weights).sum() / action_pair_weights.sum().clamp_min(1.0)
        action_pred = action_logits_t.argmax(dim=-1)
        edit_action_acc = ((action_pred == action_target) & valid).sum().to(dtype=logits.dtype) / valid.sum().to(dtype=logits.dtype).clamp_min(1.0)
        action_pred_formed = action_pred == 1
        edit_action_pred_formed_rate = (action_pred_formed & valid).sum().to(dtype=logits.dtype) / valid.sum().to(dtype=logits.dtype).clamp_min(1.0)
        edit_action_formed_precision = _safe_div(
            (action_pred_formed & formed & valid).sum().to(dtype=logits.dtype),
            (action_pred_formed & valid).sum().to(dtype=logits.dtype),
        )
        edit_action_formed_recall = _safe_div(
            (action_pred_formed & formed & valid).sum().to(dtype=logits.dtype),
            (formed & valid).sum().to(dtype=logits.dtype),
        )
    lambda_dense_oracle_set = float(cfg.get("lambda_dense_oracle_set", 0.0) or 0.0)
    lambda_dense_oracle_class = float(cfg.get("lambda_dense_oracle_class", 0.0) or 0.0)
    if lambda_dense_oracle_set > 0.0 or lambda_dense_oracle_class > 0.0 or bool(cfg.get("dense_oracle_set_metrics", False)):
        (
            loss_dense_oracle_set,
            loss_dense_oracle_class,
            dense_oracle_set_proxy,
            dense_pair_pool_oracle,
            dense_oracle_class_ok,
        ) = _dense_oracle_set_loss(
            logits,
            target,
            r_bond_t,
            changed,
            valid,
            margin=float(cfg.get("dense_oracle_set_margin", 1.0) or 1.0),
            class_margin=float(cfg.get("dense_oracle_class_margin", 0.5) or 0.5),
            max_k=int(cfg.get("dense_oracle_set_max_k", cfg.get("editset_ranking_max_k", 12)) or 12),
            pool_k=int(cfg.get("dense_oracle_pair_pool_k", 128) or 128),
            reduction=str(cfg.get("dense_oracle_set_reduction", "mean")),
        )

    pred_changed = pred != r_bond_t
    true_changed = changed
    valid_f = valid
    tp = (pred_changed & true_changed & valid_f).sum().to(dtype=logits.dtype)
    fp = (pred_changed & ~true_changed & valid_f).sum().to(dtype=logits.dtype)
    fn = (~pred_changed & true_changed & valid_f).sum().to(dtype=logits.dtype)
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    change_f1 = _safe_div(2.0 * precision * recall, precision + recall)
    formed_recall = _safe_div(((pred > 0) & formed & valid_f).sum().to(dtype=logits.dtype), (formed & valid_f).sum().to(dtype=logits.dtype))
    broken_recall = _safe_div(((pred == 0) & broken & valid_f).sum().to(dtype=logits.dtype), (broken & valid_f).sum().to(dtype=logits.dtype))
    order_recall = _safe_div(((pred == target) & order_changed & valid_f).sum().to(dtype=logits.dtype), (order_changed & valid_f).sum().to(dtype=logits.dtype))
    acc = ((pred == target) & valid_f).sum().to(dtype=logits.dtype) / valid_f.sum().to(dtype=logits.dtype).clamp_min(1.0)
    pred_formed = (r_bond_t == 0) & (pred > 0)
    pred_broken = (r_bond_t > 0) & (pred == 0)
    pred_order_change = (r_bond_t > 0) & (pred > 0) & (pred != r_bond_t)
    formed_precision = _safe_div(
        (pred_formed & formed & valid_f).sum().to(dtype=logits.dtype),
        (pred_formed & valid_f).sum().to(dtype=logits.dtype),
    )
    broken_precision = _safe_div(
        (pred_broken & broken & valid_f).sum().to(dtype=logits.dtype),
        (pred_broken & valid_f).sum().to(dtype=logits.dtype),
    )
    order_precision = _safe_div(
        ((pred == target) & pred_order_change & order_changed & valid_f).sum().to(dtype=logits.dtype),
        (pred_order_change & valid_f).sum().to(dtype=logits.dtype),
    )
    matrix_exact_match_argmax = (((pred == target) | ~valid_f).flatten(1).all(dim=1).to(dtype=logits.dtype)).mean()
    pred_changed_count = (pred_changed & valid_f).flatten(1).sum(dim=1).to(dtype=logits.dtype)
    true_changed_count = (true_changed & valid_f).flatten(1).sum(dim=1).to(dtype=logits.dtype)
    change_count_mae = (pred_changed_count - true_changed_count).abs().mean()
    thresholds = cfg.get("change_thresholds", (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)) if compute_diagnostics else ()
    best_threshold = logits.new_tensor(0.5)
    best_precision = logits.new_tensor(0.0)
    best_recall = logits.new_tensor(0.0)
    best_f1 = logits.new_tensor(0.0)
    matrix_exact_match_threshold_best = logits.new_tensor(0.0)
    change_count_mae_threshold_best = change_count_mae
    matrix_exact_match_threshold_exact_best = logits.new_tensor(0.0)
    change_F1_threshold_exact_best = logits.new_tensor(0.0)
    change_precision_threshold_exact_best = logits.new_tensor(0.0)
    change_recall_threshold_exact_best = logits.new_tensor(0.0)
    change_threshold_exact_best = logits.new_tensor(0.5)
    change_count_mae_threshold_exact_best = change_count_mae
    formed_precision_threshold_best = logits.new_tensor(0.0)
    formed_recall_threshold_best = logits.new_tensor(0.0)
    broken_precision_threshold_best = logits.new_tensor(0.0)
    broken_recall_threshold_best = logits.new_tensor(0.0)
    order_precision_threshold_best = logits.new_tensor(0.0)
    order_recall_threshold_best = logits.new_tensor(0.0)
    if thresholds:
        threshold_t = torch.as_tensor(list(thresholds), device=logits.device, dtype=change_prob.dtype)
        pred_changed_t = change_prob.unsqueeze(0) >= threshold_t.view(-1, 1, 1, 1)
        true_t = true_changed.unsqueeze(0)
        valid_t = valid_f.unsqueeze(0)
        tp_t = (pred_changed_t & true_t & valid_t).flatten(1).sum(dim=1).to(dtype=logits.dtype)
        fp_t = (pred_changed_t & ~true_t & valid_t).flatten(1).sum(dim=1).to(dtype=logits.dtype)
        fn_t = (~pred_changed_t & true_t & valid_t).flatten(1).sum(dim=1).to(dtype=logits.dtype)
        precision_t = _safe_div(tp_t, tp_t + fp_t)
        recall_t = _safe_div(tp_t, tp_t + fn_t)
        f1_t = _safe_div(2.0 * precision_t * recall_t, precision_t + recall_t)
        best_idx = torch.argmax(f1_t)
        best_f1 = f1_t[best_idx]
        best_precision = precision_t[best_idx]
        best_recall = recall_t[best_idx]
        best_threshold = threshold_t[best_idx].to(dtype=logits.dtype)
        pred_threshold_t = torch.where(pred_changed_t, pred_if_changed.unsqueeze(0), r_bond_t.unsqueeze(0))
        exact_t = (((pred_threshold_t == target.unsqueeze(0)) | ~valid_t).flatten(2).all(dim=2).to(dtype=logits.dtype)).mean(dim=1)
        matrix_exact_match_threshold_best = exact_t[best_idx]
        pred_count_t = (pred_changed_t & valid_t).flatten(2).sum(dim=2).to(dtype=logits.dtype)
        count_mae_t = (pred_count_t - true_changed_count.unsqueeze(0)).abs().mean(dim=1)
        change_count_mae_threshold_best = count_mae_t[best_idx]
        exact_tie_score = f1_t * 1.0e-6 - count_mae_t.to(dtype=f1_t.dtype) * 1.0e-9
        exact_idx = torch.argmax(exact_t.to(dtype=f1_t.dtype) + exact_tie_score)
        matrix_exact_match_threshold_exact_best = exact_t[exact_idx]
        change_F1_threshold_exact_best = f1_t[exact_idx]
        change_precision_threshold_exact_best = precision_t[exact_idx]
        change_recall_threshold_exact_best = recall_t[exact_idx]
        change_threshold_exact_best = threshold_t[exact_idx].to(dtype=logits.dtype)
        change_count_mae_threshold_exact_best = count_mae_t[exact_idx]
        pred_changed_best = pred_changed_t[best_idx]
        true_formed = true_changed & (r_bond_t == 0) & (target > 0) & valid_f
        true_broken = true_changed & (r_bond_t > 0) & (target == 0) & valid_f
        true_order = order_changed & valid_f
        pred_formed_best = pred_changed_best & (r_bond_t == 0) & (pred_if_changed > 0) & valid_f
        pred_broken_best = pred_changed_best & (r_bond_t > 0) & (pred_if_changed == 0) & valid_f
        pred_order_best = (
            pred_changed_best
            & (r_bond_t > 0)
            & (pred_if_changed > 0)
            & (pred_if_changed != r_bond_t)
            & valid_f
        )
        formed_tp_best = pred_formed_best & true_formed & (pred_if_changed == target)
        broken_tp_best = pred_broken_best & true_broken
        order_tp_best = pred_order_best & true_order & (pred_if_changed == target)
        formed_precision_threshold_best = _safe_div(
            formed_tp_best.sum().to(dtype=logits.dtype),
            pred_formed_best.sum().to(dtype=logits.dtype),
        )
        formed_recall_threshold_best = _safe_div(
            formed_tp_best.sum().to(dtype=logits.dtype),
            true_formed.sum().to(dtype=logits.dtype),
        )
        broken_precision_threshold_best = _safe_div(
            broken_tp_best.sum().to(dtype=logits.dtype),
            pred_broken_best.sum().to(dtype=logits.dtype),
        )
        broken_recall_threshold_best = _safe_div(
            broken_tp_best.sum().to(dtype=logits.dtype),
            true_broken.sum().to(dtype=logits.dtype),
        )
        order_precision_threshold_best = _safe_div(
            order_tp_best.sum().to(dtype=logits.dtype),
            pred_order_best.sum().to(dtype=logits.dtype),
        )
        order_recall_threshold_best = _safe_div(
            order_tp_best.sum().to(dtype=logits.dtype),
            true_order.sum().to(dtype=logits.dtype),
        )
    topk_values = tuple(int(v) for v in cfg.get("topk_change_values", (4, 8, 16, 32))) if compute_diagnostics else ()
    topk_metrics = (
        _topk_change_metrics(
            change_prob,
            pred_if_changed,
            target,
            r_bond_t,
            true_changed,
            valid_f,
            k_values=topk_values,
        )
        if topk_values
        else {}
    )

    true_changed_count = (true_changed & valid_f).flatten(1).sum(dim=1).to(dtype=logits.dtype)
    loss_product_change_count = loss_ce * 0.0
    loss_product_typed_change_count = loss_ce * 0.0
    loss_count_budget = loss_ce * 0.0
    loss_typed_count_budget = loss_ce * 0.0
    product_change_count_mae = loss_ce * 0.0
    product_count_budget_hit_rate = loss_ce * 0.0
    product_change_count_pred_mean = loss_ce * 0.0
    product_change_count_true_mean = true_changed_count.mean()
    true_formed_count = (formed & valid_f).flatten(1).sum(dim=1).to(dtype=logits.dtype)
    true_broken_count = (broken & valid_f).flatten(1).sum(dim=1).to(dtype=logits.dtype)
    true_order_count = (order_changed & valid_f).flatten(1).sum(dim=1).to(dtype=logits.dtype)
    true_typed_count = torch.stack([true_formed_count, true_broken_count, true_order_count], dim=-1)
    product_typed_change_count_mae = loss_ce * 0.0
    product_typed_formed_count_mae = loss_ce * 0.0
    product_typed_broken_count_mae = loss_ce * 0.0
    product_typed_order_count_mae = loss_ce * 0.0
    product_typed_count_budget_hit_rate = loss_ce * 0.0
    product_typed_change_count_pred_mean = loss_ce * 0.0
    product_typed_change_count_true_mean = true_typed_count.sum(dim=-1).mean()
    typed_count_pred: torch.Tensor | None = None
    count_fallback = (change_prob * valid_f.to(dtype=change_prob.dtype)).flatten(1).sum(dim=1)
    count_source = str(cfg.get("adaptive_k_count_source", "head_or_expected")).lower()
    if "product_change_count_logit" in out:
        count_logit = out["product_change_count_logit"].to(device=logits.device, dtype=logits.dtype)
        count_target = torch.log1p(true_changed_count).to(dtype=logits.dtype)
        product_change_count_pred = torch.expm1(count_logit.float()).to(dtype=logits.dtype).clamp_min(0.0)
        product_change_count_mae = (product_change_count_pred - true_changed_count).abs().mean()
        product_change_count_pred_mean = product_change_count_pred.mean()
        if float(cfg.get("lambda_product_change_count", 0.0) or 0.0) > 0.0:
            loss_product_change_count = F.smooth_l1_loss(count_logit.float(), count_target.float(), reduction="mean").to(dtype=logits.dtype)
    else:
        product_change_count_pred = count_fallback.to(dtype=logits.dtype)
        product_change_count_mae = (product_change_count_pred - true_changed_count).abs().mean()
        product_change_count_pred_mean = product_change_count_pred.mean()
    count_budget_window = float(cfg.get("count_budget_window", cfg.get("editset_count_window", 2.0)) or 2.0)
    count_budget_margin = float(cfg.get("count_budget_margin", 0.0) or 0.0)
    count_budget_abs = (product_change_count_pred - true_changed_count).abs()
    product_count_budget_hit_rate = (count_budget_abs <= count_budget_window).to(dtype=logits.dtype).mean()
    if float(cfg.get("lambda_count_budget", 0.0) or 0.0) > 0.0:
        count_budget_excess = torch.relu(count_budget_abs - count_budget_window + count_budget_margin)
        count_budget_weight = torch.where(
            product_change_count_pred < true_changed_count,
            logits.new_full(count_budget_excess.shape, float(cfg.get("count_budget_under_weight", 2.0) or 2.0)),
            torch.ones_like(count_budget_excess),
        )
        loss_count_budget = (count_budget_excess.pow(2) * count_budget_weight).mean()
    if "product_typed_change_count_logit" in out:
        typed_count_logit = out["product_typed_change_count_logit"].to(device=logits.device, dtype=logits.dtype)
        typed_count_target = torch.log1p(true_typed_count).to(dtype=logits.dtype)
        typed_count_pred = torch.expm1(typed_count_logit.float()).to(dtype=logits.dtype).clamp_min(0.0)
        typed_abs = (typed_count_pred - true_typed_count).abs()
        product_typed_change_count_mae = typed_abs.sum(dim=-1).mean()
        product_typed_formed_count_mae = typed_abs[:, 0].mean()
        product_typed_broken_count_mae = typed_abs[:, 1].mean()
        product_typed_order_count_mae = typed_abs[:, 2].mean()
        product_typed_change_count_pred_mean = typed_count_pred.sum(dim=-1).mean()
        if float(cfg.get("lambda_product_typed_change_count", 0.0) or 0.0) > 0.0:
            loss_product_typed_change_count = F.smooth_l1_loss(
                typed_count_logit.float(),
                typed_count_target.float(),
                reduction="mean",
            ).to(dtype=logits.dtype)
    if typed_count_pred is not None:
        typed_budget_window = float(cfg.get("typed_count_budget_window", 1.0) or 1.0)
        typed_budget_margin = float(cfg.get("typed_count_budget_margin", 0.0) or 0.0)
        typed_budget_abs = (typed_count_pred - true_typed_count).abs()
        product_typed_count_budget_hit_rate = (typed_budget_abs <= typed_budget_window).to(dtype=logits.dtype).mean()
        if float(cfg.get("lambda_typed_count_budget", 0.0) or 0.0) > 0.0:
            typed_budget_excess = torch.relu(typed_budget_abs - typed_budget_window + typed_budget_margin)
            typed_budget_weight = torch.where(
                typed_count_pred < true_typed_count,
                logits.new_full(typed_budget_excess.shape, float(cfg.get("typed_count_budget_under_weight", 2.0) or 2.0)),
                torch.ones_like(typed_budget_excess),
            )
            loss_typed_count_budget = (typed_budget_excess.pow(2) * typed_budget_weight).mean()
    if count_source in {"expected", "prob_sum", "sum_prob"}:
        adaptive_count = count_fallback
    elif count_source in {"oracle", "target"}:
        adaptive_count = true_changed_count
    else:
        adaptive_count = product_change_count_pred
    adaptive_min_k = int(cfg.get("adaptive_k_min", 4) or 0)
    adaptive_max_k = int(cfg.get("adaptive_k_max", 32) or 32)
    extra_adaptive_metrics: dict[str, torch.Tensor] = {}
    adaptive_metrics: dict[str, torch.Tensor] = {}
    adaptive_k = torch.round(adaptive_count).long().clamp(adaptive_min_k, adaptive_max_k)
    adaptive_k = torch.minimum(adaptive_k, valid_f.flatten(1).sum(dim=1).long())
    if compute_diagnostics:
        adaptive_metrics = _variable_topk_change_metrics(
            change_prob,
            pred_if_changed,
            target,
            r_bond_t,
            true_changed,
            valid_f,
            adaptive_k,
            prefix="adaptive_k",
        )
        if bool(cfg.get("log_adaptive_count_sources", False)):
            expected_k = torch.round(count_fallback).long().clamp(adaptive_min_k, adaptive_max_k)
            expected_k = torch.minimum(expected_k, valid_f.flatten(1).sum(dim=1).long())
            extra_adaptive_metrics.update(
                _variable_topk_change_metrics(
                    change_prob,
                    pred_if_changed,
                    target,
                    r_bond_t,
                    true_changed,
                    valid_f,
                    expected_k,
                    prefix="adaptive_expected_k",
                )
            )
            if "product_change_count_logit" in out:
                head_k = torch.round(product_change_count_pred).long().clamp(adaptive_min_k, adaptive_max_k)
                head_k = torch.minimum(head_k, valid_f.flatten(1).sum(dim=1).long())
                extra_adaptive_metrics.update(
                    _variable_topk_change_metrics(
                        change_prob,
                        pred_if_changed,
                        target,
                        r_bond_t,
                        true_changed,
                        valid_f,
                        head_k,
                        prefix="adaptive_head_k",
                    )
                )
    if compute_diagnostics and bool(cfg.get("typed_adaptive_k", False)):
        typed_count_source = str(cfg.get("typed_adaptive_count_source", "head") or "head").lower()
        if typed_count_source in {"oracle", "target"}:
            typed_count_for_decode = true_typed_count
        elif typed_count_pred is not None:
            typed_count_for_decode = typed_count_pred
        else:
            typed_count_for_decode = None
        typed_min_k = int(cfg.get("typed_adaptive_min_k", 0) or 0)
        typed_max_k = int(cfg.get("typed_adaptive_max_k", adaptive_max_k) or adaptive_max_k)
        valid_count = valid_f.flatten(1).sum(dim=1).long().view(-1, 1)
        if typed_count_for_decode is not None:
            typed_k = torch.round(typed_count_for_decode).long().clamp(typed_min_k, typed_max_k)
            typed_k = torch.minimum(typed_k, valid_count)
            extra_adaptive_metrics.update(
                _typed_variable_topk_change_metrics(
                    change_prob,
                    pred_if_changed,
                    target,
                    r_bond_t,
                    true_changed,
                    valid_f,
                    typed_k[:, 0],
                    typed_k[:, 1],
                    typed_k[:, 2],
                    prefix="typed_adaptive_k",
                )
            )
        if bool(cfg.get("log_typed_oracle_k", False)):
            oracle_typed_k = true_typed_count.long().clamp(typed_min_k, typed_max_k)
            oracle_typed_k = torch.minimum(oracle_typed_k, valid_count)
            extra_adaptive_metrics.update(
                _typed_variable_topk_change_metrics(
                    change_prob,
                    pred_if_changed,
                    target,
                    r_bond_t,
                    true_changed,
                    valid_f,
                    oracle_typed_k[:, 0],
                    oracle_typed_k[:, 1],
                    oracle_typed_k[:, 2],
                    prefix="typed_oracle_k",
                )
            )

    order_values = _bond_order_values(logits.shape[-1], cfg, logits.device, logits.dtype)
    expected_order = (probs * order_values.view(1, 1, 1, -1)).sum(dim=-1)
    reactant_order = order_values[r_bond_t]
    target_order = order_values[target]
    pair_degree_delta_pred = ((expected_order - reactant_order) * pair_valid_full.to(dtype=logits.dtype)).sum(dim=-1)
    degree_delta_target = ((target_order - reactant_order) * pair_valid_full.to(dtype=logits.dtype)).sum(dim=-1)
    loss_product_degree = loss_ce * 0.0
    loss_degree_consistency = loss_ce * 0.0
    degree_change_mae = (pair_degree_delta_pred - degree_delta_target).abs()[atom_mask].mean()
    degree_consistency_mae = loss_ce * 0.0
    degree_consistency_violation_rate = loss_ce * 0.0
    if "product_degree_change" in out:
        degree_pred = out["product_degree_change"].to(device=logits.device, dtype=logits.dtype)
        atom_valid = atom_mask & torch.isfinite(degree_pred)
        if float(cfg.get("lambda_product_degree_change", 0.0) or 0.0) > 0.0:
            loss_product_degree = F.smooth_l1_loss(
                degree_pred[atom_valid].float(),
                degree_delta_target[atom_valid].float(),
                reduction="mean",
            ).to(dtype=logits.dtype)
        if float(cfg.get("lambda_degree_consistency", 0.0) or 0.0) > 0.0:
            loss_degree_consistency = F.smooth_l1_loss(
                pair_degree_delta_pred[atom_valid].float(),
                degree_pred[atom_valid].float(),
                reduction="mean",
            ).to(dtype=logits.dtype)
        degree_change_mae = (degree_pred[atom_valid] - degree_delta_target[atom_valid]).abs().mean()
        degree_consistency = (pair_degree_delta_pred[atom_valid] - degree_pred[atom_valid]).abs()
        degree_consistency_mae = degree_consistency.mean()
        degree_consistency_violation_rate = (
            degree_consistency > float(cfg.get("degree_consistency_violation_A", 0.75))
        ).to(dtype=logits.dtype).mean()
    editset_metrics = (
        _edit_set_metrics(
            change_logit,
            pred_if_changed,
            target,
            r_bond_t,
            true_changed,
            valid_f,
            adaptive_k,
            cfg,
            logits=logits,
            order_values=order_values,
            degree_pred=out.get("product_degree_change"),
            product_rc_logits=out.get("product_rc_logits"),
            atomic_number=batch.get("atomic_number"),
            d_r=batch.get("D_R"),
            d_ts_guide=batch.get("D_TS_GUIDE", out.get("product_ts_guidance_distance")),
            distance_scale=float(cfg.get("distance_scale", 10.0) or 10.0),
            count_pred=product_change_count_pred,
        )
        if compute_diagnostics
        else {}
    )
    product_editset_metrics = _product_editset_decoder_loss(
        out,
        logits=logits,
        target=target,
        r_bond=r_bond_t,
        valid=valid_f,
        action_target=action_target,
        true_changed=true_changed,
        formed=formed,
        broken=broken,
        order_changed=order_changed,
        product_typed_count_pred=typed_count_pred,
        main_change_score=change_logit,
        cfg=cfg,
    )

    loss_change = loss_ce * 0.0
    lambda_change = float(cfg.get("lambda_change_bce", 0.0) or 0.0)
    if lambda_change > 0.0:
        bce_values = _binary_pair_loss_with_logits(
            change_logit[valid],
            true_changed[valid],
            loss_type=str(cfg.get("change_loss_type", "bce")),
            gamma_pos=float(cfg.get("focal_gamma_pos", 0.0) or 0.0),
            gamma_neg=float(cfg.get("focal_gamma_neg", cfg.get("focal_gamma", 0.0)) or 0.0),
            pos_weight=float(cfg.get("change_bce_pos_weight", 1.0) or 1.0),
        )
        loss_change = _reduce_binary_change_loss(
            bce_values,
            true_changed[valid],
            flat_weights,
            balance=bool(cfg.get("balance_change_bce", False)),
            positive_loss_weight=float(cfg.get("change_bce_positive_loss_weight", 1.0) or 1.0),
            negative_loss_weight=float(cfg.get("change_bce_negative_loss_weight", 1.0) or 1.0),
        )
    lambda_explicit_change = float(cfg.get("lambda_explicit_change_bce", 0.0) or 0.0)
    if lambda_explicit_change > 0.0 and explicit_change_logits is not None:
        explicit_values = _binary_pair_loss_with_logits(
            explicit_change_logits.to(device=logits.device, dtype=logits.dtype)[valid],
            true_changed[valid],
            loss_type=str(cfg.get("explicit_change_loss_type", cfg.get("change_loss_type", "asymmetric_focal"))),
            gamma_pos=float(cfg.get("explicit_change_focal_gamma_pos", cfg.get("focal_gamma_pos", 0.0)) or 0.0),
            gamma_neg=float(cfg.get("explicit_change_focal_gamma_neg", cfg.get("focal_gamma_neg", 4.0)) or 0.0),
            pos_weight=float(cfg.get("explicit_change_pos_weight", cfg.get("change_bce_pos_weight", 1.0)) or 1.0),
        )
        loss_explicit_change = _reduce_binary_change_loss(
            explicit_values,
            true_changed[valid],
            flat_weights,
            balance=bool(cfg.get("balance_explicit_change_bce", cfg.get("balance_change_bce", False))),
            positive_loss_weight=float(cfg.get("explicit_change_positive_loss_weight", 1.0) or 1.0),
            negative_loss_weight=float(cfg.get("explicit_change_negative_loss_weight", 1.0) or 1.0),
        )

    loss_product_rc = loss_ce * 0.0
    product_rc_f1 = loss_ce * 0.0
    product_rc_acc = loss_ce * 0.0
    product_rc_balanced_acc = loss_ce * 0.0
    product_rc_precision = loss_ce * 0.0
    product_rc_recall = loss_ce * 0.0
    product_rc_positive_rate = loss_ce * 0.0
    product_rc_pred_rate = loss_ce * 0.0
    lambda_product_rc = float(cfg.get("lambda_product_rc_bce", cfg.get("lambda_product_reaction_center_bce", 0.0)) or 0.0)
    if lambda_product_rc > 0.0 and "product_rc_logits" in out:
        rc_target = product_rc_target
        rc_logits = out["product_rc_logits"].to(device=logits.device, dtype=logits.dtype)
        atom_valid = atom_mask & torch.isfinite(rc_logits)
        rc_values = F.binary_cross_entropy_with_logits(
            rc_logits[atom_valid].float(),
            rc_target[atom_valid].to(dtype=torch.float32),
            reduction="none",
        )
        rc_weights = torch.ones_like(rc_values, dtype=logits.dtype)
        pos_weight = float(cfg.get("product_rc_pos_weight", cfg.get("reaction_center_pos_weight", 8.0)) or 1.0)
        rc_weights = torch.where(rc_target[atom_valid], rc_weights.new_full((), pos_weight), rc_weights)
        loss_product_rc = (rc_values.to(dtype=logits.dtype) * rc_weights).sum() / rc_weights.sum().clamp_min(1.0)
        rc_prob = torch.sigmoid(rc_logits)
        rc_pred = rc_prob >= float(cfg.get("product_rc_threshold", 0.5))
        rc_tp = (rc_pred & rc_target & atom_valid).sum().to(dtype=logits.dtype)
        rc_fp = (rc_pred & ~rc_target & atom_valid).sum().to(dtype=logits.dtype)
        rc_fn = (~rc_pred & rc_target & atom_valid).sum().to(dtype=logits.dtype)
        rc_tn = (~rc_pred & ~rc_target & atom_valid).sum().to(dtype=logits.dtype)
        rc_total = atom_valid.sum().to(dtype=logits.dtype).clamp_min(1.0)
        product_rc_precision = _safe_div(rc_tp, rc_tp + rc_fp)
        product_rc_recall = _safe_div(rc_tp, rc_tp + rc_fn)
        product_rc_specificity = _safe_div(rc_tn, rc_tn + rc_fp)
        product_rc_acc = (rc_tp + rc_tn) / rc_total
        product_rc_balanced_acc = 0.5 * (product_rc_recall + product_rc_specificity)
        product_rc_f1 = _safe_div(2.0 * product_rc_precision * product_rc_recall, product_rc_precision + product_rc_recall)
        product_rc_positive_rate = (rc_target & atom_valid).sum().to(dtype=logits.dtype) / atom_valid.sum().to(dtype=logits.dtype).clamp_min(1.0)
        product_rc_pred_rate = (rc_pred & atom_valid).sum().to(dtype=logits.dtype) / atom_valid.sum().to(dtype=logits.dtype).clamp_min(1.0)

    loss_product_charge = loss_ce * 0.0
    product_charge_acc = loss_ce * 0.0
    product_charge_changed_acc = loss_ce * 0.0
    product_charge_mae = loss_ce * 0.0
    lambda_product_charge = float(cfg.get("lambda_product_charge_ce", 0.0) or 0.0)
    if lambda_product_charge > 0.0 and "product_charge_logits" in out and "product_formal_charge" in batch:
        charge_logits = out["product_charge_logits"].to(device=logits.device)
        charge_min = int(cfg.get("product_charge_min", -4))
        charge_max = int(cfg.get("product_charge_max", charge_min + charge_logits.shape[-1] - 1))
        if charge_logits.shape[-1] != charge_max - charge_min + 1:
            charge_max = charge_min + charge_logits.shape[-1] - 1
        p_charge_raw = batch["product_formal_charge"].to(device=logits.device).long().clamp(charge_min, charge_max)
        p_charge_target = (p_charge_raw - charge_min).long()
        atom_valid = atom_mask
        ce_charge = F.cross_entropy(charge_logits[atom_valid].float(), p_charge_target[atom_valid], reduction="none")
        charge_weights = torch.ones_like(ce_charge, dtype=logits.dtype)
        if "formal_charge" in batch:
            r_charge = batch["formal_charge"].to(device=logits.device).long().clamp(charge_min, charge_max)
            charge_changed = (r_charge != p_charge_raw) & atom_valid
            charge_weights = torch.where(charge_changed[atom_valid], charge_weights.new_full((), float(cfg.get("product_charge_change_weight", 5.0))), charge_weights)
        else:
            charge_changed = torch.zeros_like(atom_valid)
        loss_product_charge = (ce_charge.to(dtype=logits.dtype) * charge_weights).sum() / charge_weights.sum().clamp_min(1.0)
        charge_pred_idx = charge_logits.argmax(dim=-1)
        charge_pred = charge_pred_idx + charge_min
        product_charge_acc = ((charge_pred == p_charge_raw) & atom_valid).sum().to(dtype=logits.dtype) / atom_valid.sum().to(dtype=logits.dtype).clamp_min(1.0)
        changed_count = (charge_changed & atom_valid).sum().to(dtype=logits.dtype)
        product_charge_changed_acc = ((charge_pred == p_charge_raw) & charge_changed & atom_valid).sum().to(dtype=logits.dtype) / changed_count.clamp_min(1.0)
        product_charge_mae = ((charge_pred - p_charge_raw).abs().to(dtype=logits.dtype) * atom_valid.to(dtype=logits.dtype)).sum() / atom_valid.sum().to(dtype=logits.dtype).clamp_min(1.0)

    loss_product_quality_score = loss_ce * 0.0
    loss_product_quality_exact = loss_ce * 0.0
    loss_product_pair_quality = loss_ce * 0.0
    product_quality_score_mae = loss_ce * 0.0
    product_quality_score_pred_mean = loss_ce * 0.0
    product_quality_score_target_mean = loss_ce * 0.0
    product_quality_exact_pred_mean = loss_ce * 0.0
    product_quality_exact_target_rate = matrix_exact_match_argmax.detach()
    product_pair_quality_acc = loss_ce * 0.0
    product_pair_quality_changed_acc = loss_ce * 0.0
    product_pair_quality_pred_mean = loss_ce * 0.0
    product_pair_quality_target_mean = loss_ce * 0.0
    quality_changed_weight = float(cfg.get("product_quality_changed_weight", cfg.get("change_pair_weight", 10.0)) or 1.0)
    quality_unchanged_weight = float(cfg.get("product_quality_unchanged_weight", 0.25) or 0.25)
    pair_correct_bool = pred == target
    pair_correct = pair_correct_bool.to(dtype=logits.dtype)
    quality_pair_weights_full = torch.where(
        true_changed,
        logits.new_full(target.shape, quality_changed_weight),
        logits.new_full(target.shape, quality_unchanged_weight),
    )
    quality_pair_weights_full = quality_pair_weights_full * valid_f.to(dtype=logits.dtype)
    per_sample_quality_target = (
        (pair_correct * quality_pair_weights_full).flatten(1).sum(dim=1)
        / quality_pair_weights_full.flatten(1).sum(dim=1).clamp_min(1.0)
    ).detach()
    exact_target = (((pred == target) | ~valid_f).flatten(1).all(dim=1)).to(dtype=logits.dtype).detach()
    product_quality_score_target_mean = per_sample_quality_target.mean()
    product_quality_exact_target_rate = exact_target.mean()
    pair_quality_logit = out.get("product_pair_quality_logit")
    if pair_quality_logit is not None and bool(valid_f.any()):
        q_pair_logit = pair_quality_logit.to(device=logits.device, dtype=logits.dtype)
        pair_quality_values = F.binary_cross_entropy_with_logits(
            q_pair_logit[valid_f].float(),
            pair_correct_bool[valid_f].to(dtype=torch.float32),
            reduction="none",
        ).to(dtype=logits.dtype)
        pair_quality_weights = torch.where(
            true_changed[valid_f],
            logits.new_full(pair_quality_values.shape, quality_changed_weight),
            logits.new_full(pair_quality_values.shape, quality_unchanged_weight),
        )
        loss_product_pair_quality = (pair_quality_values * pair_quality_weights).sum() / pair_quality_weights.sum().clamp_min(1.0)
        pair_quality_prob = torch.sigmoid(q_pair_logit.float()).to(dtype=logits.dtype)
        pair_quality_pred = pair_quality_prob >= float(cfg.get("product_pair_quality_threshold", 0.5))
        product_pair_quality_acc = ((pair_quality_pred == pair_correct_bool) & valid_f).sum().to(dtype=logits.dtype) / valid_f.sum().to(dtype=logits.dtype).clamp_min(1.0)
        changed_valid = true_changed & valid_f
        product_pair_quality_changed_acc = (
            ((pair_quality_pred == pair_correct_bool) & changed_valid).sum().to(dtype=logits.dtype)
            / changed_valid.sum().to(dtype=logits.dtype).clamp_min(1.0)
        )
        product_pair_quality_pred_mean = (pair_quality_prob * valid_f.to(dtype=logits.dtype)).sum() / valid_f.sum().to(dtype=logits.dtype).clamp_min(1.0)
        product_pair_quality_target_mean = (pair_correct * valid_f.to(dtype=logits.dtype)).sum() / valid_f.sum().to(dtype=logits.dtype).clamp_min(1.0)
    product_quality_score_logit = out.get("product_quality_score_logit")
    if product_quality_score_logit is None and "product_quality_logits" in out:
        product_quality_score_logit = out["product_quality_logits"][..., 0]
    if product_quality_score_logit is not None:
        score_logit = product_quality_score_logit.to(device=logits.device, dtype=logits.dtype).view(-1)
        score_pred = torch.sigmoid(score_logit.float()).to(dtype=logits.dtype)
        score_loss_values = F.smooth_l1_loss(
            score_pred.float(),
            per_sample_quality_target.float(),
            reduction="none",
        ).to(dtype=logits.dtype)
        loss_product_quality_score = score_loss_values.mean()
        product_quality_score_mae = (score_pred - per_sample_quality_target).abs().mean()
        product_quality_score_pred_mean = score_pred.mean()
    product_quality_exact_logit = out.get("product_quality_exact_logit")
    if product_quality_exact_logit is None and "product_quality_logits" in out:
        product_quality_exact_logit = out["product_quality_logits"][..., 1]
    if product_quality_exact_logit is not None:
        exact_logit = product_quality_exact_logit.to(device=logits.device, dtype=logits.dtype).view(-1)
        exact_values = F.binary_cross_entropy_with_logits(
            exact_logit.float(),
            exact_target.float(),
            reduction="none",
        ).to(dtype=logits.dtype)
        exact_weights = torch.where(
            exact_target > 0.5,
            logits.new_full(exact_values.shape, float(cfg.get("product_quality_exact_pos_weight", 5.0) or 5.0)),
            torch.ones_like(exact_values),
        )
        loss_product_quality_exact = (exact_values * exact_weights).sum() / exact_weights.sum().clamp_min(1.0)
        product_quality_exact_pred_mean = torch.sigmoid(exact_logit.float()).to(dtype=logits.dtype).mean()

    total_unscaled = (
        float(cfg.get("lambda_bond_ce", 1.0)) * loss_ce
        + lambda_change * loss_change
        + float(cfg.get("lambda_candidate_bond_ce", 0.0) or 0.0) * loss_candidate_ce
        + float(cfg.get("lambda_candidate_change_bce", 0.0) or 0.0) * loss_candidate_change
        + float(cfg.get("lambda_pair_ranking", 0.0) or 0.0) * loss_pair_ranking
        + float(cfg.get("lambda_editset_ranking", 0.0) or 0.0) * loss_editset_ranking
        + float(cfg.get("lambda_pool_coverage", 0.0) or 0.0) * loss_pool_coverage
        + float(cfg.get("lambda_typed_pool_coverage", 0.0) or 0.0) * loss_typed_pool_coverage
        + float(cfg.get("lambda_product_editset_action_ce", 0.0) or 0.0)
        * product_editset_metrics["loss_product_editset_action_ce"]
        + float(cfg.get("lambda_product_editset_typed_count_ce", 0.0) or 0.0)
        * product_editset_metrics["loss_product_editset_typed_count_ce"]
        + float(cfg.get("lambda_product_editset_typed_count_expectation", 0.0) or 0.0)
        * product_editset_metrics["loss_product_editset_typed_count_expectation"]
        + float(cfg.get("lambda_product_editset_typed_count_asym_expectation", 0.0) or 0.0)
        * product_editset_metrics["loss_product_editset_typed_count_asym_expectation"]
        + float(cfg.get("lambda_product_editset_pair_set_count_ce", 0.0) or 0.0)
        * product_editset_metrics["loss_product_editset_pair_set_count_ce"]
        + float(cfg.get("lambda_product_editset_pair_set_count_expectation", 0.0) or 0.0)
        * product_editset_metrics["loss_product_editset_pair_set_count_expectation"]
        + float(cfg.get("lambda_product_editset_pair_set_count_asym_expectation", 0.0) or 0.0)
        * product_editset_metrics["loss_product_editset_pair_set_count_asym_expectation"]
        + float(cfg.get("lambda_product_editset_pair_coverage", 0.0) or 0.0)
        * product_editset_metrics["loss_product_editset_pair_coverage"]
        + float(cfg.get("lambda_product_editset_typed_pair_coverage", 0.0) or 0.0)
        * product_editset_metrics["loss_product_editset_typed_pair_coverage"]
        + float(cfg.get("lambda_product_editset_topcount_pair_coverage", 0.0) or 0.0)
        * product_editset_metrics["loss_product_editset_topcount_pair_coverage"]
        + float(cfg.get("lambda_product_editset_typed_topcount_pair_coverage", 0.0) or 0.0)
        * product_editset_metrics["loss_product_editset_typed_topcount_pair_coverage"]
        + float(cfg.get("lambda_product_editset_gold_pair_nll", 0.0) or 0.0)
        * product_editset_metrics["loss_product_editset_gold_pair_nll"]
        + float(cfg.get("lambda_product_editset_typed_gold_pair_nll", 0.0) or 0.0)
        * product_editset_metrics["loss_product_editset_typed_gold_pair_nll"]
        + float(cfg.get("lambda_product_editset_listwise", 0.0) or 0.0)
        * product_editset_metrics["loss_product_editset_listwise"]
        + float(cfg.get("lambda_product_editset_candidate_set_exact", 0.0) or 0.0)
        * product_editset_metrics["loss_product_editset_candidate_set_exact"]
        + lambda_formed_change * loss_formed_change
        + lambda_formed_type * loss_formed_type
        + lambda_explicit_change * loss_explicit_change
        + float(cfg.get("lambda_edit_action_ce", 0.0) or 0.0) * loss_edit_action
        + lambda_dense_oracle_set * loss_dense_oracle_set
        + lambda_dense_oracle_class * loss_dense_oracle_class
        + lambda_product_rc * loss_product_rc
        + lambda_product_charge * loss_product_charge
        + float(cfg.get("lambda_product_change_count", 0.0) or 0.0) * loss_product_change_count
        + float(cfg.get("lambda_product_typed_change_count", 0.0) or 0.0) * loss_product_typed_change_count
        + float(cfg.get("lambda_count_budget", 0.0) or 0.0) * loss_count_budget
        + float(cfg.get("lambda_typed_count_budget", 0.0) or 0.0) * loss_typed_count_budget
        + float(cfg.get("lambda_product_degree_change", 0.0) or 0.0) * loss_product_degree
        + float(cfg.get("lambda_degree_consistency", 0.0) or 0.0) * loss_degree_consistency
        + float(cfg.get("lambda_product_quality_score", 0.0) or 0.0) * loss_product_quality_score
        + float(cfg.get("lambda_product_quality_exact", 0.0) or 0.0) * loss_product_quality_exact
        + float(cfg.get("lambda_product_pair_quality", 0.0) or 0.0) * loss_product_pair_quality
        + float(cfg.get("lambda_product_delta_action_ce", 0.0) or 0.0) * loss_product_delta_action
    )
    total = float(cfg.get("lambda_product_bond", 1.0) or 1.0) * total_unscaled
    return {
        "loss": total,
        "loss_product_bond_total": total_unscaled.detach(),
        "loss_bond_ce": loss_ce,
        "loss_change_bce": loss_change,
        "loss_candidate_bond_ce": loss_candidate_ce,
        "loss_candidate_change_bce": loss_candidate_change,
        "loss_pair_ranking": loss_pair_ranking,
        "loss_editset_ranking": loss_editset_ranking,
        "loss_pool_coverage": loss_pool_coverage,
        "loss_typed_pool_coverage": loss_typed_pool_coverage,
        **product_editset_metrics,
        "loss_formed_change_bce": loss_formed_change,
        "loss_formed_type_ce": loss_formed_type,
        "loss_explicit_change_bce": loss_explicit_change,
        "change_score_explicit_used": change_score_explicit_used.detach(),
        "change_score_action_used": change_score_action_used.detach(),
        **pool_coverage_metrics,
        "loss_edit_action_ce": loss_edit_action,
        "edit_action_acc": edit_action_acc.detach(),
        "edit_action_formed_precision": edit_action_formed_precision.detach(),
        "edit_action_formed_recall": edit_action_formed_recall.detach(),
        "edit_action_pred_formed_rate": edit_action_pred_formed_rate.detach(),
        "loss_dense_oracle_set": loss_dense_oracle_set,
        "loss_dense_oracle_class": loss_dense_oracle_class,
        "dense_oracle_set_proxy": dense_oracle_set_proxy.detach(),
        "dense_pair_pool_oracle": dense_pair_pool_oracle.detach(),
        "dense_oracle_class_ok": dense_oracle_class_ok.detach(),
        "candidate_pair_rate": candidate_pair_rate.detach(),
        "candidate_positive_rate": candidate_positive_rate.detach(),
        "hard_negative_rate": hard_negative_rate.detach(),
        "candidate_recall": candidate_recall.detach(),
        "loss_product_rc_bce": loss_product_rc,
        "product_rc_F1": product_rc_f1.detach(),
        "product_rc_acc": product_rc_acc.detach(),
        "product_rc_balanced_acc": product_rc_balanced_acc.detach(),
        "product_rc_precision": product_rc_precision.detach(),
        "product_rc_recall": product_rc_recall.detach(),
        "product_rc_positive_rate": product_rc_positive_rate.detach(),
        "product_rc_pred_rate": product_rc_pred_rate.detach(),
        "loss_product_charge_ce": loss_product_charge,
        "product_charge_acc": product_charge_acc.detach(),
        "product_charge_changed_acc": product_charge_changed_acc.detach(),
        "product_charge_mae": product_charge_mae.detach(),
        "loss_product_change_count": loss_product_change_count,
        "loss_count_budget": loss_count_budget,
        "product_change_count_mae": product_change_count_mae.detach(),
        "product_count_budget_hit_rate": product_count_budget_hit_rate.detach(),
        "product_change_count_pred_mean": product_change_count_pred_mean.detach(),
        "product_change_count_true_mean": product_change_count_true_mean.detach(),
        "loss_product_typed_change_count": loss_product_typed_change_count,
        "loss_typed_count_budget": loss_typed_count_budget,
        "product_typed_change_count_mae": product_typed_change_count_mae.detach(),
        "product_typed_count_budget_hit_rate": product_typed_count_budget_hit_rate.detach(),
        "product_typed_formed_count_mae": product_typed_formed_count_mae.detach(),
        "product_typed_broken_count_mae": product_typed_broken_count_mae.detach(),
        "product_typed_order_count_mae": product_typed_order_count_mae.detach(),
        "product_typed_change_count_pred_mean": product_typed_change_count_pred_mean.detach(),
        "product_typed_change_count_true_mean": product_typed_change_count_true_mean.detach(),
        "loss_product_degree_change": loss_product_degree,
        "loss_degree_consistency": loss_degree_consistency,
        "loss_product_quality_score": loss_product_quality_score,
        "loss_product_quality_exact": loss_product_quality_exact,
        "loss_product_pair_quality": loss_product_pair_quality,
        "loss_product_delta_action_ce": loss_product_delta_action,
        "product_delta_action_acc": product_delta_action_acc.detach(),
        "product_delta_action_changed_acc": product_delta_action_changed_acc.detach(),
        "product_delta_action_edit_precision": product_delta_action_edit_precision.detach(),
        "product_delta_action_edit_recall": product_delta_action_edit_recall.detach(),
        "product_delta_action_edit_F1": product_delta_action_edit_f1.detach(),
        "product_delta_action_target_edit_rate": product_delta_action_target_edit_rate.detach(),
        "product_delta_action_pred_edit_rate": product_delta_action_pred_edit_rate.detach(),
        "product_quality_score_mae": product_quality_score_mae.detach(),
        "product_quality_score_pred_mean": product_quality_score_pred_mean.detach(),
        "product_quality_score_target_mean": product_quality_score_target_mean.detach(),
        "product_quality_exact_pred_mean": product_quality_exact_pred_mean.detach(),
        "product_quality_exact_target_rate": product_quality_exact_target_rate.detach(),
        "product_pair_quality_acc": product_pair_quality_acc.detach(),
        "product_pair_quality_changed_acc": product_pair_quality_changed_acc.detach(),
        "product_pair_quality_pred_mean": product_pair_quality_pred_mean.detach(),
        "product_pair_quality_target_mean": product_pair_quality_target_mean.detach(),
        "degree_change_mae": degree_change_mae.detach(),
        "degree_consistency_mae": degree_consistency_mae.detach(),
        "degree_consistency_violation_rate": degree_consistency_violation_rate.detach(),
        "bond_acc": acc.detach(),
        "change_F1": change_f1.detach(),
        "change_precision": precision.detach(),
        "change_recall": recall.detach(),
        "change_tp": tp.detach(),
        "change_fp": fp.detach(),
        "change_fn": fn.detach(),
        "change_F1_threshold_best": best_f1.detach(),
        "change_precision_threshold_best": best_precision.detach(),
        "change_recall_threshold_best": best_recall.detach(),
        "change_threshold_best": best_threshold.detach(),
        "matrix_exact_match_argmax": matrix_exact_match_argmax.detach(),
        "matrix_exact_match_threshold_best": matrix_exact_match_threshold_best.detach(),
        "matrix_exact_match_threshold_exact_best": matrix_exact_match_threshold_exact_best.detach(),
        "change_F1_threshold_exact_best": change_F1_threshold_exact_best.detach(),
        "change_precision_threshold_exact_best": change_precision_threshold_exact_best.detach(),
        "change_recall_threshold_exact_best": change_recall_threshold_exact_best.detach(),
        "change_threshold_exact_best": change_threshold_exact_best.detach(),
        "change_count_mae": change_count_mae.detach(),
        "change_count_mae_threshold_best": change_count_mae_threshold_best.detach(),
        "change_count_mae_threshold_exact_best": change_count_mae_threshold_exact_best.detach(),
        "formed_precision_threshold_best": formed_precision_threshold_best.detach(),
        "formed_recall_threshold_best": formed_recall_threshold_best.detach(),
        "broken_precision_threshold_best": broken_precision_threshold_best.detach(),
        "broken_recall_threshold_best": broken_recall_threshold_best.detach(),
        "order_precision_threshold_best": order_precision_threshold_best.detach(),
        "order_recall_threshold_best": order_recall_threshold_best.detach(),
        "formed_recall": formed_recall.detach(),
        "formed_precision": formed_precision.detach(),
        "broken_recall": broken_recall.detach(),
        "broken_precision": broken_precision.detach(),
        "order_change_recall": order_recall.detach(),
        "order_change_precision": order_precision.detach(),
        "change_positive_rate": (true_changed & valid_f).sum().to(dtype=logits.dtype) / valid_f.sum().to(dtype=logits.dtype).clamp_min(1.0),
        "pred_changed_rate": (pred_changed & valid_f).sum().to(dtype=logits.dtype) / valid_f.sum().to(dtype=logits.dtype).clamp_min(1.0),
        "pred_formed_rate": (pred_formed & valid_f).sum().to(dtype=logits.dtype) / valid_f.sum().to(dtype=logits.dtype).clamp_min(1.0),
        "pred_broken_rate": (pred_broken & valid_f).sum().to(dtype=logits.dtype) / valid_f.sum().to(dtype=logits.dtype).clamp_min(1.0),
        "pred_order_change_rate": (pred_order_change & valid_f).sum().to(dtype=logits.dtype) / valid_f.sum().to(dtype=logits.dtype).clamp_min(1.0),
        "pred_bond_rate": ((pred > 0) & valid_f).sum().to(dtype=logits.dtype) / valid_f.sum().to(dtype=logits.dtype).clamp_min(1.0),
        "target_bond_rate": ((target > 0) & valid_f).sum().to(dtype=logits.dtype) / valid_f.sum().to(dtype=logits.dtype).clamp_min(1.0),
        "formed_pair_count": (formed & valid_f).sum().to(dtype=logits.dtype),
        "broken_pair_count": (broken & valid_f).sum().to(dtype=logits.dtype),
        "valid_pair_count": valid_f.sum().to(dtype=logits.dtype),
        **{key: value.detach() for key, value in topk_metrics.items()},
        **{key: value.detach() for key, value in adaptive_metrics.items()},
        **{key: value.detach() for key, value in extra_adaptive_metrics.items()},
        **{key: value.detach() for key, value in editset_metrics.items()},
    }


def product_bond_geometry_consistency_loss(
    d_hat: torch.Tensor,
    r_bond: torch.Tensor,
    product_bond_logits: torch.Tensor,
    mask: torch.Tensor,
    cfg: dict[str, Any] | None = None,
    *,
    distance_scale: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    cfg = cfg or {}
    probs = torch.softmax(product_bond_logits.float(), dim=-1).to(dtype=d_hat.dtype)
    probs = 0.5 * (probs + probs.transpose(1, 2))
    r_idx = r_bond.to(device=d_hat.device).long().clamp(0, probs.shape[-1] - 1)
    bond_prob = probs[..., 1:].sum(dim=-1)
    no_bond_prob = probs[..., 0]
    current_prob = probs.gather(-1, r_idx.unsqueeze(-1)).squeeze(-1)
    reactant_bonded = r_idx > 0
    formed_weight = torch.where(r_idx == 0, bond_prob, torch.zeros_like(bond_prob))
    broken_weight = torch.where(reactant_bonded, no_bond_prob, torch.zeros_like(no_bond_prob))
    order_weight = torch.where(
        reactant_bonded,
        (1.0 - no_bond_prob - current_prob).clamp(0.0, 1.0),
        torch.zeros_like(no_bond_prob),
    )
    d_a = d_hat * float(distance_scale)
    formed_hinge = torch.relu(d_a - float(cfg.get("bond_formed_max_A", 2.4)))
    broken_hinge = torch.relu(float(cfg.get("bond_broken_min_A", 1.8)) - d_a)
    order_hinge = torch.relu(d_a - float(cfg.get("bond_order_change_max_A", 2.4)))

    def reduce_weighted(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        w = weights.to(dtype=values.dtype) * mask.to(dtype=values.dtype)
        return (values * w).sum() / w.sum().clamp_min(1.0)

    formed_loss = reduce_weighted(formed_hinge, formed_weight)
    broken_loss = reduce_weighted(broken_hinge, broken_weight)
    order_loss = reduce_weighted(order_hinge, order_weight)
    total = formed_loss + broken_loss + 0.5 * order_loss
    valid = mask.to(dtype=d_hat.dtype)
    return total, {
        "loss_product_bond_geometry": total,
        "product_bond_geom_formed_hinge_A": formed_loss.detach(),
        "product_bond_geom_broken_hinge_A": broken_loss.detach(),
        "product_bond_geom_order_hinge_A": order_loss.detach(),
        "product_bond_geom_pred_changed_rate": (((formed_weight + broken_weight + order_weight) > 0.5).to(dtype=d_hat.dtype) * valid).sum()
        / valid.sum().clamp_min(1.0),
    }


def compute_product_geometry_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    cfg: dict[str, Any] | None = None,
    *,
    distance_scale: float,
) -> dict[str, torch.Tensor]:
    cfg = cfg or {}
    target = batch["D_P"].to(device=out["D_hat_P"].device, dtype=out["D_hat_P"].dtype)
    atom_mask = batch["R_atom_mask"].to(device=target.device).bool()
    mask = make_offdiag_mask(atom_mask)
    if "bond_valid_mask" in batch:
        mask = mask & batch["bond_valid_mask"].to(device=target.device).bool()
    per_molecule = bool(cfg.get("product_per_molecule", cfg.get("per_molecule", False)))
    rec_values = reconstruction_loss_values(out["D_hat_P"], target, cfg, distance_scale=distance_scale)
    loss_rec = reduce_pair_loss(rec_values, mask, per_molecule=per_molecule)
    delta_values = (out["product_delta_hat_0"] - out["product_delta_true"]).pow(2)
    loss_delta = reduce_pair_loss(delta_values, mask, per_molecule=per_molecule)
    ddpm_values = (out["eps_hat_P"] - out["eps_P"]).pow(2)
    loss_ddpm = reduce_pair_loss(ddpm_values, mask, per_molecule=per_molecule)
    loss_lddt = smooth_lddt_loss(
        out["D_hat_P"],
        target,
        mask,
        cfg,
        distance_scale=distance_scale,
        per_molecule=per_molecule,
    )
    loss_bond_geom = rec_values.sum() * 0.0
    bond_geom_metrics: dict[str, torch.Tensor] = {
        "loss_product_bond_geometry": loss_bond_geom,
        "product_bond_geom_formed_hinge_A": loss_bond_geom.detach(),
        "product_bond_geom_broken_hinge_A": loss_bond_geom.detach(),
        "product_bond_geom_order_hinge_A": loss_bond_geom.detach(),
        "product_bond_geom_pred_changed_rate": loss_bond_geom.detach(),
    }
    if "product_bond_logits" in out and "R_bond_type_matrix" in batch:
        loss_bond_geom, bond_geom_metrics = product_bond_geometry_consistency_loss(
            out["D_hat_P"],
            batch["R_bond_type_matrix"],
            out["product_bond_logits"],
            mask,
            cfg,
            distance_scale=distance_scale,
        )
    lambda_rec = float(cfg.get("lambda_product_rec", 1.0))
    lambda_delta = float(cfg.get("lambda_product_delta", 1.0))
    lambda_ddpm = float(cfg.get("lambda_product_ddpm", 0.05))
    lambda_lddt = float(cfg.get("lambda_product_lddt", 1.0))
    lambda_bond_geom = float(cfg.get("lambda_product_bond_geometry", 0.0))
    total = (
        lambda_rec * loss_rec
        + lambda_delta * loss_delta
        + lambda_ddpm * loss_ddpm
        + lambda_lddt * loss_lddt
        + lambda_bond_geom * loss_bond_geom
    )
    mse_model = reduce_pair_loss((out["D_hat_P"] - target).pow(2), mask, per_molecule=per_molecule)
    mse_reactant = reduce_pair_loss((batch["D_R"].to(device=target.device, dtype=target.dtype) - target).pow(2), mask, per_molecule=per_molecule)
    mae_model = reduce_pair_loss((out["D_hat_P"] - target).abs() * float(distance_scale), mask, per_molecule=per_molecule)
    return {
        "loss": total,
        "loss_product_rec": loss_rec,
        "loss_product_delta": loss_delta,
        "loss_product_ddpm": loss_ddpm,
        "loss_product_lddt": loss_lddt,
        **bond_geom_metrics,
        "product_dist_mae_A": mae_model.detach(),
        "product_dist_rmse_A": mse_model.clamp_min(0.0).sqrt().detach() * float(distance_scale),
        "product_reactant_copy_rmse_A": mse_reactant.clamp_min(0.0).sqrt().detach() * float(distance_scale),
        "product_model_minus_reactant_copy_rmse_A": (mse_model.clamp_min(0.0).sqrt() - mse_reactant.clamp_min(0.0).sqrt()).detach()
        * float(distance_scale),
        "product_symmetry_error": out.get("product_symmetry_error", out["D_hat_P"].sum() * 0.0).detach(),
        "product_bond_condition_used": out.get("product_bond_condition_used", out["D_hat_P"].sum() * 0.0).detach(),
    }
