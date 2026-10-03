from __future__ import annotations

import math
from typing import Any

import torch
import torch.distributed as dist
from torch.nn import functional as F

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
    is_flow_matching = False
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
    process_pair_weights = (component_pair_weights)
    process_values = (
        ((out["eps_hat_T"] - out["eps_T"]).pow(2))
    )
    loss_process = reduce_pair_loss(
        process_values,
        diffusion_mask,
        weights=process_pair_weights,
        per_molecule=bool(cfg.get("ddpm_per_molecule", per_molecule)),
        sample_weights=ddpm_sample_weights,
    )
    loss_ddpm = (loss_process)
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
    lambda_cutoff = float(cfg.get("lambda_ts_rec_cutoff", cfg.get("lambda_rec_cutoff", 0.0)) or 0.0)
    lambda_inactive_anchor = float(cfg.get("lambda_ts_inactive_anchor", 0.0) or 0.0)
    lambda_rc = float(cfg.get("lambda_rc", cfg.get("lambda_reaction_center", 0.0)) or 0.0)
    lambda_delta = float(cfg.get("lambda_delta", cfg.get("lambda_ts_delta", 0.0)) or 0.0)
    lambda_lddt = float(cfg.get("lambda_lddt", 0.0) or 0.0)
    lambda_quality = float(cfg.get("lambda_quality", 0.0) or 0.0)
    lambda_coord = float(cfg.get("lambda_coord", 0.0) or 0.0)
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
    _trace("feasibility_bce_done")
    _trace("contrastive_start")
    _trace("contrastive_done")
    one_shot_bond = compute_one_shot_bond_losses(out)
    path_corrector = compute_path_corrector_losses(out, cfg)
    total = (
        ((
        lambda_ddpm * loss_ddpm
        + float(rec_weight) * loss_rec
        + lambda_delta * loss_delta
        + lambda_lddt * loss_lddt
        + lambda_quality * loss_quality
        + lambda_coord * loss_coord
        + lambda_enzyme_condition_aux * loss_enzyme_condition_aux
        + lambda_cutoff * cutoff_loss
        + lambda_inactive_anchor * inactive_anchor_loss
        + lambda_rc * loss_rc_bce
        + lambda_one_shot_bond_ce * one_shot_bond['loss_one_shot_bond_ce']
        + lambda_path_return * path_corrector['loss_path_corrector_return']
        + lambda_path_tangent * path_corrector['loss_path_corrector_tangent']
        + lambda_path_synthetic_return * path_corrector['loss_path_corrector_synthetic_return']
        + lambda_path_synthetic_tangent * path_corrector['loss_path_corrector_synthetic_tangent']
        + lambda_path_fixed * path_corrector['loss_path_corrector_fixed_point']
        + lambda_path_progress * path_corrector['loss_path_corrector_signed_progress']
        + lambda_path_peak_distance * path_corrector['loss_path_corrector_peak_distance']
        + lambda_path_energy_gap * path_corrector['loss_path_corrector_energy_gap']
        + lambda_path_energy_slope * path_corrector['loss_path_corrector_energy_slope']
        + lambda_path_peak_sharpness * path_corrector['loss_path_corrector_peak_sharpness']
        + lambda_path_profile_confidence * path_corrector['loss_path_corrector_profile_confidence']
        + lambda_path_tangent_basis * path_corrector['loss_path_corrector_tangent_basis']
        + lambda_path_tangent_amplitude * path_corrector['loss_path_corrector_tangent_amplitude']
        + lambda_path_gate_regularization * path_corrector['loss_path_corrector_gate_regularization']
        + lambda_path_gram * loss_path_gram
    ))
    )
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
        "loss_ts_ddpm": loss_ddpm,
        "loss_ts_rec": loss_rec,
        "loss_delta": loss_delta,
        "loss_lddt": loss_lddt,
        "loss_quality": loss_quality,
        "loss_enzyme_condition_aux": loss_enzyme_condition_aux,
        "enzyme_condition_aux_acc": enzyme_condition_aux_acc,
        "has_enzyme_rate": has_enzyme_rate,
        "loss_coord": loss_coord,
        "loss_path_corrector_gram": loss_path_gram,
        "path_corrector_gram_error": path_gram_error,
        "loss_ts_rec_cutoff": cutoff_loss,
        "loss_ts_inactive_anchor": inactive_anchor_loss,
        "loss_rc_bce": loss_rc_bce,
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
        **one_shot_bond,
        **path_corrector,
    }
