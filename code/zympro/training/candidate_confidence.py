from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from typing import Any

import numpy as np
import torch

from zympro.models.q15_model import ZymProModel
from zympro.models.symmetry import make_offdiag_mask, sample_symmetric_noise, symmetrize_zero_diagonal
from zympro.training.data import pairwise_distance
from zympro.training.losses import smooth_lddt_score_per_sample
from zympro.training.ts_quality_features import build_pair_quality_extra_scalars


_RMCD_CANDIDATE_CONDITION_SCALARS = frozenset(
    {
        "atomic_number",
        "formal_charge",
        "atom_map",
        "has_enzyme",
        "enzyme_label_hash",
    }
)
_RMCD_FORBIDDEN_CANDIDATE_KEYS = frozenset(
    {
        "D_P",
        "D_TS",
        "P_xyz",
        "P_bond_type_matrix",
        "TS_xyz",
        "reaction_mode_target",
        "mapped_reaction_smiles",
        "products_mapped",
    }
)


def parse_int_list(value: str | list[int] | tuple[int, ...] | None, default: list[int]) -> list[int]:
    if value is None:
        return list(default)
    if isinstance(value, (list, tuple)):
        return [int(x) for x in value]
    items = [part.strip() for part in str(value).split(",") if part.strip()]
    return [int(x) for x in items] if items else list(default)


def tensor_signature(value: np.ndarray, *, decimals: int = 3) -> str:
    arr = np.asarray(value, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=999.0, posinf=999.0, neginf=-999.0)
    rounded = np.round(arr, int(decimals)).astype(np.float32, copy=False)
    digest = hashlib.sha1(rounded.tobytes()).hexdigest()[:16]
    return f"tensor:{rounded.shape}:{digest}"


def _per_sample_pair_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    valid = mask.to(device=values.device, dtype=values.dtype)
    while valid.ndim < values.ndim:
        valid = valid.unsqueeze(-1)
    dims = tuple(range(1, values.ndim))
    denom = valid.sum(dim=dims).clamp_min(1.0)
    return (values * valid).sum(dim=dims) / denom


def _aggregate_trials(values: torch.Tensor, *, mode: str, temperature: float) -> torch.Tensor:
    mode = str(mode or "mean").lower()
    if values.ndim == 1:
        values = values.unsqueeze(0)
    if mode == "mean":
        return values.mean(dim=0)
    if mode == "logsumexp":
        temp = max(float(temperature), 1.0e-8)
        return -temp * (torch.logsumexp(-values / temp, dim=0) - math.log(max(values.shape[0], 1)))
    raise ValueError(f"unsupported confidence score aggregation: {mode}")


def _relative_probabilities(pseudo_nll: np.ndarray, *, temperature: float) -> np.ndarray:
    losses = np.asarray(pseudo_nll, dtype=np.float64)
    if losses.size == 0:
        return losses.astype(np.float32)
    temp = max(float(temperature), 1.0e-8)
    logits = -losses / temp
    logits = logits - np.nanmax(logits)
    probs = np.exp(np.nan_to_num(logits, nan=-1.0e9, neginf=-1.0e9, posinf=0.0))
    denom = probs.sum()
    if not np.isfinite(denom) or denom <= 0.0:
        return np.full_like(losses, 1.0 / max(losses.size, 1), dtype=np.float32)
    return (probs / denom).astype(np.float32)


def _sample_frequencies_from_signatures(signatures: list[str]) -> list[float]:
    counts: dict[str, int] = defaultdict(int)
    for signature in signatures:
        counts[signature] += 1
    total = max(len(signatures), 1)
    return [float(counts[signature]) / float(total) for signature in signatures]


def _symmetrize_candidate_stack(x: torch.Tensor) -> torch.Tensor:
    if x.ndim != 4 or x.shape[-1] != x.shape[-2]:
        raise ValueError(f"expected [K,B,N,N] candidate stack, got {tuple(x.shape)}")
    out = 0.5 * (x + x.transpose(-1, -2))
    n = int(out.shape[-1])
    eye = torch.eye(n, device=out.device, dtype=torch.bool).view(1, 1, n, n)
    return out.masked_fill(eye, 0.0)


def _rmcd_candidate_condition(batch: dict[str, Any]) -> dict[str, Any]:
    """Build the explicit enzyme+reactant-only condition for RMCD scoring."""
    condition = {
        key: value
        for key, value in batch.items()
        if str(key).startswith("R_")
        or str(key).startswith("E_")
        or key in {"D_R", "D_RE"}
        or key in _RMCD_CANDIDATE_CONDITION_SCALARS
    }
    leaked = [
        str(key)
        for key in condition
        if key in _RMCD_FORBIDDEN_CANDIDATE_KEYS
        or str(key).startswith("P_")
        or str(key).startswith("product_")
    ]
    if leaked:
        raise RuntimeError(f"RMCD candidate scoring leaked target/oracle keys: {sorted(leaked)}")
    required = {"D_R", "R_atom_mask", "R_bond_type_matrix"}
    missing = sorted(required.difference(condition))
    if missing:
        raise KeyError(f"RMCD candidate scoring condition is missing {missing}")
    return condition


def _validate_candidate_reaction_modes(
    candidate_reaction_modes: torch.Tensor,
    *,
    candidate_shape: torch.Size,
    valid_mask: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    if not isinstance(candidate_reaction_modes, torch.Tensor):
        raise TypeError("candidate_reaction_modes must be a torch.Tensor")
    if candidate_reaction_modes.shape != candidate_shape:
        raise ValueError(
            "candidate_reaction_modes must match candidate distances [K,B,N,N]: "
            f"expected {tuple(candidate_shape)}, got {tuple(candidate_reaction_modes.shape)}"
        )
    if (
        candidate_reaction_modes.dtype == torch.bool
        or candidate_reaction_modes.dtype.is_floating_point
        or candidate_reaction_modes.dtype.is_complex
    ):
        raise TypeError(
            "candidate_reaction_modes must contain integer clean actions, "
            f"got {candidate_reaction_modes.dtype}"
        )
    modes = candidate_reaction_modes.to(device=device, dtype=torch.long)
    if modes.numel() and (torch.any(modes < 0) or torch.any(modes > 5)):
        raise ValueError("candidate_reaction_modes must contain only the six clean actions [0, 5]")
    if not torch.equal(modes, modes.transpose(-1, -2)):
        raise ValueError("candidate_reaction_modes must be symmetric")
    expanded_valid = valid_mask.unsqueeze(0).expand_as(modes)
    if torch.any(modes.masked_select(~expanded_valid) != 0):
        raise ValueError("candidate_reaction_modes must be KEEP on diagonal and padded pairs")
    return modes


def _sparse_reaction_mode_actions(mode_matrix: np.ndarray | torch.Tensor) -> list[list[int]]:
    if isinstance(mode_matrix, torch.Tensor):
        mode = mode_matrix.detach().cpu().numpy()
    else:
        mode = np.asarray(mode_matrix)
    if mode.ndim != 2 or mode.shape[0] != mode.shape[1]:
        raise ValueError(f"reaction-mode payload matrix must be square, got {mode.shape}")
    if not np.issubdtype(mode.dtype, np.integer):
        raise TypeError(f"reaction-mode payload matrix must be integer, got {mode.dtype}")
    if np.any(mode < 0) or np.any(mode > 5):
        raise ValueError("reaction-mode payload contains an action outside [0, 5]")
    if not np.array_equal(mode, mode.T):
        raise ValueError("reaction-mode payload matrix must be symmetric")
    rows, cols = np.nonzero(np.triu(mode != 0, k=1))
    return [[int(i), int(j), int(mode[i, j])] for i, j in zip(rows.tolist(), cols.tolist())]


def _quality_head_scores(
    model: ZymProModel,
    out: dict[str, torch.Tensor],
    memory: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor] | None = None,
    candidate_d: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return per-sample quality-head sigmoid scores and raw logits, if enabled."""
    pair_head = getattr(model, "pair_quality_head", None)
    if pair_head is not None and batch is not None and "H_T" in out and "T_hat_0" in out and "D_R" in batch:
        pair_candidate = candidate_d if candidate_d is not None else out["T_hat_0"]
        logit = pair_head(
            out["H_T"],
            pair_candidate,
            batch["D_R"],
            memory["R_atom_mask"],
            distance_scale_A=float(getattr(model, "distance_scale_A", 10.0)),
            extra_scalar_features=build_pair_quality_extra_scalars(
                out,
                pair_candidate,
                batch["D_R"],
                memory["R_atom_mask"],
                distance_scale_A=float(getattr(model, "distance_scale_A", 10.0)),
                include_edm_stats=True,
            ),
        )
        return logit.sigmoid(), logit
    head = getattr(model, "quality_head", None)
    h = out.get("R_TS_final")
    if head is None or h is None:
        return None
    weights = memory["R_atom_mask"].to(device=h.device, dtype=h.dtype)
    pooled = (h * weights.unsqueeze(-1)).sum(dim=1) / weights.sum(dim=1, keepdim=True).clamp_min(1.0)
    logit = head(pooled).squeeze(-1)
    return logit.sigmoid(), logit


def cluster_ts_candidates(
    candidate_distances_A: np.ndarray,
    *,
    probabilities: np.ndarray,
    threshold_A: float = 0.75,
) -> list[dict[str, Any]]:
    """Greedy TS clustering by pair-distance RMSE in Angstrom."""
    distances = np.asarray(candidate_distances_A, dtype=np.float32)
    k = int(distances.shape[0])
    assigned = np.zeros((k,), dtype=bool)
    clusters: list[dict[str, Any]] = []
    for seed_idx in range(k):
        if assigned[seed_idx]:
            continue
        members = [seed_idx]
        assigned[seed_idx] = True
        seed = distances[seed_idx]
        n = seed.shape[0]
        mask = ~np.eye(n, dtype=bool)
        for cand_idx in range(seed_idx + 1, k):
            if assigned[cand_idx]:
                continue
            diff = distances[cand_idx][mask] - seed[mask]
            rmse = float(math.sqrt(float(np.mean(diff**2)))) if diff.size else 0.0
            if rmse <= float(threshold_A):
                assigned[cand_idx] = True
                members.append(cand_idx)
        clusters.append(
            {
                "cluster_id": len(clusters),
                "representative_candidate_id": int(seed_idx),
                "members": [int(x) for x in members],
                "probability": float(np.asarray(probabilities, dtype=np.float64)[members].sum()),
                "sample_frequency": float(len(members)) / float(max(k, 1)),
            }
        )
    clusters.sort(key=lambda item: float(item["probability"]), reverse=True)
    return clusters


@torch.no_grad()
def score_ts_candidate_set(
    model: ZymProModel,
    batch: dict[str, Any],
    candidate_distances: torch.Tensor,
    *,
    candidate_reaction_modes: torch.Tensor | None = None,
    timesteps: list[int],
    repeats: int,
    seed: int,
    distance_scale: float,
    aggregation: str = "mean",
    temperature: float = 1.0,
    rec_weight: float = 1.0,
    delta_weight: float = 1.0,
    lddt_weight: float = 1.0,
    ddpm_weight: float = 0.05,
    quality_weight: float = 0.0,
    lddt_cutoff_A: float = 15.0,
    cluster_threshold_A: float = 0.75,
) -> list[dict[str, Any]]:
    """Score generated TS candidates by repeated noising and denoising loss.

    `candidate_distances` is `[K, B, N, N]` in the same normalized distance
    units as `batch["D_R"]`.  RMCD additionally requires six-state clean
    `candidate_reaction_modes` with the same `[K, B, N, N]` shape.
    """
    if candidate_distances.ndim != 4:
        raise ValueError(f"expected [K,B,N,N] candidate distances, got {tuple(candidate_distances.shape)}")
    base = model.module if hasattr(model, "module") else model
    base.eval()
    if bool(getattr(base, "use_ts_flow_matching", False)):
        raise ValueError(
            "score_ts_candidate_set implements DDPM repeated-noising confidence only; "
            "it must not be used to score Conditional Flow Matching candidates"
        )
    use_rmcd = bool(getattr(base, "use_reaction_mode_diffusion", False))
    if use_rmcd and bool(getattr(base, "use_zero_gap_ts_process", False)):
        raise ValueError("RMCD candidate confidence requires the standard Gaussian DDPM process")
    if use_rmcd:
        condition = _rmcd_candidate_condition(batch)
        device = condition["D_R"].device
        candidate_dtype = condition["D_R"].dtype
    else:
        condition = batch
        device = batch["D_TS"].device
        candidate_dtype = batch["D_TS"].dtype
    base.scheduler.to(device)
    candidates = _symmetrize_candidate_stack(candidate_distances.to(device=device, dtype=candidate_dtype))
    num_candidates, batch_size = int(candidates.shape[0]), int(candidates.shape[1])
    reference_shape = condition["D_R"].shape if use_rmcd else batch["D_TS"].shape
    if tuple(candidates.shape[1:]) != tuple(reference_shape):
        raise ValueError(
            "candidate distances must match the conditioning batch/atom dimensions: "
            f"{tuple(candidates.shape[1:])} vs {tuple(reference_shape)}"
        )
    if use_rmcd:
        feature_batch = base.reactant_feature_batch(condition)
        # A feature encoder may only enrich reactant-prefixed fields; enforce
        # the product-free contract again before model invocation.
        scoring_batch = _rmcd_candidate_condition(feature_batch)
    else:
        scoring_batch = condition
    pair_mask = make_offdiag_mask(scoring_batch["R_atom_mask"])
    memory = base.memory(scoring_batch)
    reaction_mode_valid_mask = None
    reaction_modes = None
    if use_rmcd:
        reaction_mode_valid_mask = base.reaction_mode_pair_mask(scoring_batch).to(device=device).bool()
        if reaction_mode_valid_mask.shape != candidates.shape[1:]:
            raise ValueError(
                "RMCD reaction-mode valid mask shape mismatch: "
                f"{tuple(reaction_mode_valid_mask.shape)} vs {tuple(candidates.shape[1:])}"
            )
        if candidate_reaction_modes is None:
            raise ValueError(
                "RMCD candidate confidence requires generated candidate_reaction_modes [K,B,N,N]"
            )
        reaction_modes = _validate_candidate_reaction_modes(
            candidate_reaction_modes,
            candidate_shape=candidates.shape,
            valid_mask=reaction_mode_valid_mask,
            device=device,
        )
    max_t = int(base.scheduler.num_timesteps) - 1
    clipped_timesteps = [max(0, min(int(t), max_t)) for t in timesteps]
    if not clipped_timesteps:
        clipped_timesteps = [max_t // 2]
    num_trials = max(1, int(repeats)) * len(clipped_timesteps)
    pseudo_nll = torch.zeros((num_candidates, batch_size), device=device, dtype=torch.float32)
    component_totals = {
        "rec_mse_A2": torch.zeros_like(pseudo_nll),
        "delta_mse": torch.zeros_like(pseudo_nll),
        "smooth_lddt_loss": torch.zeros_like(pseudo_nll),
        "ddpm_mse": torch.zeros_like(pseudo_nll),
        "rec_mae_A": torch.zeros_like(pseudo_nll),
        "quality_score": torch.zeros_like(pseudo_nll),
        "quality_logit": torch.zeros_like(pseudo_nll),
    }
    cfg = {"lddt_cutoff_A": float(lddt_cutoff_A)}
    for cand_idx in range(num_candidates):
        cand = candidates[cand_idx]
        if use_rmcd:
            cand_batch = scoring_batch
            diffusion_x0 = (cand - scoring_batch["D_R"]) / float(base.residual_scale_norm)
            if str(getattr(base, "ts_geometry_scope", "")).lower() in {
                "intra_component",
                "intra-component",
                "component",
            }:
                if "R_same_component_pair_mask" not in scoring_batch:
                    raise KeyError(
                        "RMCD candidate scoring with intra-component geometry requires "
                        "R_same_component_pair_mask"
                    )
                same_component = scoring_batch["R_same_component_pair_mask"].to(device=device).bool()
                diffusion_x0 = torch.where(
                    same_component,
                    diffusion_x0,
                    torch.zeros_like(diffusion_x0),
                )
            diffusion_x0 = symmetrize_zero_diagonal(diffusion_x0)
            clean_mode = reaction_modes[cand_idx]
        else:
            cand_batch = dict(batch)
            cand_batch["D_TS"] = cand
            diffusion_x0 = base.diffusion_target(cand_batch)
            clean_mode = None
        trial_losses: list[torch.Tensor] = []
        trial_components: dict[str, list[torch.Tensor]] = defaultdict(list)
        for repeat_idx in range(max(1, int(repeats))):
            for t_value in clipped_timesteps:
                t = torch.full((batch_size,), int(t_value), device=device, dtype=torch.long)
                gen = torch.Generator(device=device)
                gen.manual_seed(int(seed) + cand_idx * 1_000_003 + repeat_idx * 10_007 + int(t_value) * 97)
                eps = sample_symmetric_noise(tuple(cand.shape), device=device, dtype=cand.dtype, generator=gen)
                xt = base.scheduler.q_sample(diffusion_x0, t, eps)
                if use_rmcd:
                    mode_state, _ = base.scheduler.q_sample_reaction_modes(
                        clean_mode,
                        t,
                        valid_mask=reaction_mode_valid_mask,
                        generator=gen,
                    )
                    first_out = base.denoise_ts_state(
                        cand_batch,
                        memory=memory,
                        t_t=xt,
                        t=t,
                        self_condition=None,
                        reaction_mode_state=mode_state,
                        reaction_mode_self_condition=None,
                    )
                    out = base.denoise_ts_state(
                        cand_batch,
                        memory=memory,
                        t_t=xt,
                        t=t,
                        self_condition=first_out["diffusion_x0_hat"].detach(),
                        reaction_mode_state=mode_state,
                        reaction_mode_self_condition=first_out[
                            "reaction_mode_posterior"
                        ].detach(),
                    )
                else:
                    out = base.denoise_ts_state(
                        cand_batch,
                        memory=memory,
                        t_t=xt,
                        t=t,
                        self_condition=None,
                    )
                rec_values = (out["T_hat_0"] - cand).pow(2) * float(distance_scale) ** 2
                rec_mse = _per_sample_pair_mean(rec_values, pair_mask)
                rec_mae = _per_sample_pair_mean((out["T_hat_0"] - cand).abs() * float(distance_scale), pair_mask)
                delta_mse = torch.zeros_like(rec_mse)
                if "delta_hat_0" in out:
                    delta_mse = _per_sample_pair_mean((out["delta_hat_0"] - diffusion_x0).pow(2), pair_mask)
                ddpm_mse = _per_sample_pair_mean((out["eps_hat_T"] - eps).pow(2), pair_mask)
                lddt_score = smooth_lddt_score_per_sample(
                    out["T_hat_0"],
                    cand,
                    pair_mask,
                    cfg,
                    distance_scale=float(distance_scale),
                )
                lddt_loss = 1.0 - lddt_score
                quality_scores = _quality_head_scores(
                    base,
                    out,
                    memory,
                    scoring_batch if use_rmcd else batch,
                    candidate_d=cand,
                )
                if quality_scores is None:
                    quality_score = torch.full_like(rec_mse, float("nan"))
                    quality_logit = torch.full_like(rec_mse, float("nan"))
                    quality_penalty = torch.zeros_like(rec_mse)
                else:
                    quality_score, quality_logit = quality_scores
                    quality_penalty = 1.0 - quality_score
                total = (
                    float(rec_weight) * rec_mse
                    + float(delta_weight) * delta_mse
                    + float(lddt_weight) * lddt_loss
                    + float(ddpm_weight) * ddpm_mse
                    + float(quality_weight) * quality_penalty
                )
                trial_losses.append(total)
                trial_components["rec_mse_A2"].append(rec_mse)
                trial_components["delta_mse"].append(delta_mse)
                trial_components["smooth_lddt_loss"].append(lddt_loss)
                trial_components["ddpm_mse"].append(ddpm_mse)
                trial_components["rec_mae_A"].append(rec_mae)
                trial_components["quality_score"].append(quality_score)
                trial_components["quality_logit"].append(quality_logit)
        loss_stack = torch.stack(trial_losses, dim=0)
        pseudo_nll[cand_idx] = _aggregate_trials(loss_stack, mode=aggregation, temperature=temperature)
        for name, values in trial_components.items():
            component_totals[name][cand_idx] = torch.stack(values, dim=0).mean(dim=0)

    pseudo_np = pseudo_nll.detach().cpu().numpy()
    components_np = {name: value.detach().cpu().numpy() for name, value in component_totals.items()}
    candidates_np = candidates.detach().cpu().numpy()
    reaction_modes_np = reaction_modes.detach().cpu().numpy() if reaction_modes is not None else None
    outputs: list[dict[str, Any]] = []
    for batch_idx in range(batch_size):
        losses = pseudo_np[:, batch_idx]
        probs = _relative_probabilities(losses, temperature=temperature)
        signatures = [tensor_signature(candidates_np[cand_idx, batch_idx]) for cand_idx in range(num_candidates)]
        sample_freqs = _sample_frequencies_from_signatures(signatures)
        ts_candidates = []
        for cand_idx in range(num_candidates):
            score = -float(losses[cand_idx])
            quality_score = float(components_np["quality_score"][cand_idx, batch_idx])
            quality_logit = float(components_np["quality_logit"][cand_idx, batch_idx])
            candidate_row = {
                "candidate_id": int(cand_idx),
                "score": score,
                "pseudo_nll": float(losses[cand_idx]),
                "quality_score": quality_score,
                "quality_logit": quality_logit,
                "quality_pseudo_nll": (
                    float(1.0 - quality_score) if np.isfinite(quality_score) else float("inf")
                ),
                "quality_logit_pseudo_nll": (
                    float(-quality_logit) if np.isfinite(quality_logit) else float("inf")
                ),
                "relative_probability": float(probs[cand_idx]),
                "sample_frequency": float(sample_freqs[cand_idx]),
                "signature": signatures[cand_idx],
                "component_losses": {
                    name: float(values[cand_idx, batch_idx]) for name, values in components_np.items()
                },
            }
            if reaction_modes_np is not None:
                candidate_mode = reaction_modes_np[cand_idx, batch_idx]
                candidate_row["reaction_mode_signature"] = tensor_signature(
                    candidate_mode,
                    decimals=0,
                )
                candidate_row["reaction_mode_actions"] = _sparse_reaction_mode_actions(candidate_mode)
            ts_candidates.append(candidate_row)
        ts_clusters = cluster_ts_candidates(
            candidates_np[:, batch_idx] * float(distance_scale),
            probabilities=probs,
            threshold_A=float(cluster_threshold_A),
        )
        outputs.append(
            {
                "num_score_trials": int(num_trials),
                "score_aggregation": str(aggregation),
                "score_temperature": float(temperature),
                "ts_candidates": ts_candidates,
                "ts_clusters": ts_clusters,
            }
        )
    return outputs


def _product_distance_from_xyz(candidate: dict[str, Any]) -> np.ndarray | None:
    xyz = candidate.get("X_P")
    if xyz is None:
        return None
    xyz_np = np.asarray(xyz, dtype=np.float32)
    if xyz_np.ndim != 2 or xyz_np.shape[-1] != 3 or not np.isfinite(xyz_np).any():
        return None
    return pairwise_distance(xyz_np)


def _product_candidate_key(candidate: dict[str, Any]) -> str:
    for key in ("product_key", "canonical_smiles", "smiles", "signature"):
        value = candidate.get(key)
        if value:
            return str(value)
    if candidate.get("M_P") is not None:
        return tensor_signature(np.asarray(candidate["M_P"], dtype=np.float32), decimals=0)
    if candidate.get("D_P") is not None:
        return tensor_signature(np.asarray(candidate["D_P"], dtype=np.float32), decimals=2)
    if candidate.get("X_P") is not None:
        return tensor_signature(np.asarray(candidate["X_P"], dtype=np.float32), decimals=2)
    return "product:missing"


def score_product_candidate_list(
    candidates: list[dict[str, Any]],
    *,
    temperature: float = 1.0,
    timesteps: list[int] | None = None,
    repeats: int = 1,
    aggregation: str = "mean",
    atom_weight: float = 1.0,
    distance_weight: float = 1.0,
    pair_state_weight: float = 1.0,
    ts_guidance_distance_A: np.ndarray | None = None,
    ts_guidance_weight: float = 0.0,
) -> dict[str, Any]:
    """Score product candidates with a proxy interface.

    The current zympro repo has no implemented product denoiser. Until one exists,
    this uses a tensor self-consistency proxy: coordinate-derived distances must
    match `D_P`, and product pair-state tensors should be symmetric. The output
    explicitly marks `proxy_mode` so callers do not confuse it with likelihood.
    """
    if not candidates:
        return {
            "product_candidates": [],
            "product_groups": [],
            "product_scoring_status": "no_product_candidates",
            "product_proxy_mode": "none",
            "num_product_score_trials": 0,
        }
    clipped_timesteps = [int(t) for t in (timesteps or [0])]
    num_trials = max(1, int(repeats)) * max(1, len(clipped_timesteps))
    pseudo_nll: list[float] = []
    rows: list[dict[str, Any]] = []
    keys = [_product_candidate_key(candidate) for candidate in candidates]
    freqs = _sample_frequencies_from_signatures(keys)
    for idx, candidate in enumerate(candidates):
        d_p = candidate.get("D_P")
        d_np = None if d_p is None else np.asarray(d_p, dtype=np.float32)
        if d_np is not None:
            d_np = 0.5 * (d_np + d_np.T)
            np.fill_diagonal(d_np, 0.0)
        xyz_distance = _product_distance_from_xyz(candidate)
        atom_loss = 0.0
        xyz = candidate.get("X_P")
        if xyz is not None:
            xyz_np = np.asarray(xyz, dtype=np.float32)
            atom_loss = float(np.mean(~np.isfinite(xyz_np))) if xyz_np.size else 1.0
        distance_loss = 0.0
        distance_symmetry_loss = 0.0
        if d_np is not None:
            raw_d = np.asarray(d_p, dtype=np.float32)
            distance_symmetry_loss = float(np.mean(np.abs(raw_d - raw_d.T))) if raw_d.size else 0.0
            if xyz_distance is not None and xyz_distance.shape == d_np.shape:
                mask = ~np.eye(d_np.shape[0], dtype=bool)
                diff = xyz_distance[mask] - d_np[mask]
                distance_loss = float(np.mean(diff**2)) if diff.size else 0.0
        pair_state_loss = 0.0
        if candidate.get("M_P") is not None:
            m = np.asarray(candidate["M_P"], dtype=np.float32)
            if m.ndim >= 2 and m.shape[0] == m.shape[1]:
                pair_state_loss = float(np.mean(np.abs(m - np.swapaxes(m, 0, 1))))
        ts_guidance_loss = 0.0
        if ts_guidance_distance_A is not None and d_np is not None and ts_guidance_distance_A.shape == d_np.shape:
            mask = ~np.eye(d_np.shape[0], dtype=bool)
            diff = d_np[mask] - np.asarray(ts_guidance_distance_A, dtype=np.float32)[mask]
            ts_guidance_loss = float(np.mean(diff**2)) if diff.size else 0.0
        total = (
            float(atom_weight) * atom_loss
            + float(distance_weight) * distance_loss
            + float(pair_state_weight) * pair_state_loss
            + float(ts_guidance_weight) * ts_guidance_loss
            + 0.1 * distance_symmetry_loss
        )
        pseudo_nll.append(float(total))
        rows.append(
            {
                "candidate_id": int(candidate.get("candidate_id", idx)),
                "product_key": keys[idx],
                "score": -float(total),
                "pseudo_nll": float(total),
                "sample_frequency": float(freqs[idx]),
                "component_losses": {
                    "atom_loss": float(atom_loss),
                    "distance_loss_A2": float(distance_loss),
                    "distance_symmetry_loss_A": float(distance_symmetry_loss),
                    "pair_state_loss": float(pair_state_loss),
                    "ts_guidance_distance_loss_A2": float(ts_guidance_loss),
                },
                "proxy_mode": "tensor_self_consistency_no_product_denoiser",
            }
        )
    probs = _relative_probabilities(np.asarray(pseudo_nll, dtype=np.float32), temperature=temperature)
    for idx, prob in enumerate(probs.tolist()):
        rows[idx]["relative_probability"] = float(prob)
    group_members: dict[str, list[int]] = defaultdict(list)
    for idx, key in enumerate(keys):
        group_members[key].append(idx)
    product_groups = []
    for key, members in group_members.items():
        product_groups.append(
            {
                "product_key": key,
                "probability": float(np.asarray(probs, dtype=np.float64)[members].sum()),
                "sample_frequency": float(len(members)) / float(max(len(candidates), 1)),
                "members": [int(rows[idx]["candidate_id"]) for idx in members],
            }
        )
    product_groups.sort(key=lambda item: float(item["probability"]), reverse=True)
    return {
        "product_candidates": rows,
        "product_groups": product_groups,
        "product_scoring_status": "proxy_no_product_denoiser",
        "product_proxy_mode": "tensor_self_consistency_no_product_denoiser",
        "product_score_aggregation": str(aggregation),
        "product_score_timesteps": clipped_timesteps,
        "product_score_repeats": max(1, int(repeats)),
        "num_product_score_trials": int(num_trials),
    }


def build_candidate_confidence_payload(
    *,
    condition_id: str,
    ts_score: dict[str, Any] | None,
    product_score: dict[str, Any] | None,
    num_candidates: int,
    candidate_reaction_modes: np.ndarray | torch.Tensor | None = None,
) -> dict[str, Any]:
    ts_score = ts_score or {"ts_candidates": [], "ts_clusters": []}
    product_score = product_score or {"product_candidates": [], "product_groups": []}
    ts_candidates = [dict(candidate) for candidate in ts_score.get("ts_candidates", [])]
    if candidate_reaction_modes is not None:
        if isinstance(candidate_reaction_modes, torch.Tensor):
            payload_modes = candidate_reaction_modes.detach().cpu().numpy()
        else:
            payload_modes = np.asarray(candidate_reaction_modes)
        if payload_modes.ndim == 4 and payload_modes.shape[1] == 1:
            payload_modes = payload_modes[:, 0]
        if payload_modes.ndim != 3 or payload_modes.shape[1] != payload_modes.shape[2]:
            raise ValueError(
                "candidate_reaction_modes for one confidence payload must have shape "
                f"[K,N,N] (or [K,1,N,N]), got {payload_modes.shape}"
            )
        if payload_modes.shape[0] != int(num_candidates):
            raise ValueError(
                "candidate_reaction_modes candidate count mismatch: "
                f"{payload_modes.shape[0]} vs {int(num_candidates)}"
            )
        for candidate in ts_candidates:
            candidate_id = int(candidate.get("candidate_id", -1))
            if not 0 <= candidate_id < payload_modes.shape[0]:
                raise ValueError(f"invalid TS candidate_id for reaction modes: {candidate_id}")
            mode = payload_modes[candidate_id]
            candidate["reaction_mode_signature"] = tensor_signature(mode, decimals=0)
            candidate["reaction_mode_actions"] = _sparse_reaction_mode_actions(mode)
    return {
        "condition_id": condition_id,
        "num_candidates": int(num_candidates),
        "confidence_note": "relative probabilities are diffusion-proxy scores, not calibrated likelihoods",
        "ts_candidates": ts_candidates,
        "ts_clusters": ts_score.get("ts_clusters", []),
        "product_candidates": product_score.get("product_candidates", []),
        "product_groups": product_score.get("product_groups", []),
        "metadata": {
            key: value
            for source in (ts_score, product_score)
            for key, value in source.items()
            if key not in {"ts_candidates", "ts_clusters", "product_candidates", "product_groups"}
        },
    }
