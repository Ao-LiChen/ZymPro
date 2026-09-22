from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.utils.data import DataLoader, Subset

from zympro.models.q15_model import (
    PATH_CORRECTOR_PER_SAMPLE_DIAGNOSTIC_KEYS,
    ZymProModel,
    aggregate_path_corrector_sampling_chain,
)
from zympro.models.symmetry import make_offdiag_mask, sample_symmetric_noise, symmetrize_zero_diagonal
from zympro.training.candidate_confidence import (
    build_candidate_confidence_payload,
    parse_int_list,
    score_product_candidate_list,
    score_ts_candidate_set,
)
from zympro.training.data import (
    Q15Stage1Dataset,
    pairwise_distance,
    q15_stage1_collate,
    strip_rmcd_product_free_batch,
    validate_rmcd_product_free_batch,
)
from zympro.training.selector_meta import apply_selector_meta, load_selector_meta
from zympro.training.rmcd_metrics import (
    RMCDModeMetricAccumulator,
    clean_action_classification_report,
)
from zympro.training.train_ts import infer_dims, split_indices, to_device


PRODUCT_RUNTIME_MODEL_KEYS = {
    "load_encoder_from",
    "load_product_bond_from",
    "load_product_bond_skip_prefixes",
    "load_frozen_prefix_from",
    "load_frozen_prefixes",
    "freeze_shared_encoder",
    "freeze_ts_branch",
    "freeze_unused_ts_final_pair_to_atom",
    "freeze_product_encoder_noise_head",
    "freeze_product_ar_quality_head",
    "freeze_product_bond_head",
    "product_head_warmup_steps",
    "product_encoder_warmup_mode",
    "unfreeze_encoder_after_warmup",
    "encoder_finetune_lr_mult",
    "reload_encoder_after_resume",
    "reload_encoder_prefixes",
    "product_param_lr_multipliers",
    "product_smiles_tokenizer",
    "train_product_parameter_prefixes",
    "unfreeze_unimol2",
    "unimol2_lr_mult",
}

COORD_HEAD_RECOVERY_MODES = {"coord_head", "coord", "x_hat", "x_hat_ts"}
PATH_CORRECTOR_SAMPLING_PAYLOAD_KEYS = (
    "path_corrector_chain_nfe",
    "path_corrector_self_condition_prepass_nfe",
    "path_corrector_total_nfe",
    "path_corrector_gamma",
    "path_corrector_gate_high",
    "path_corrector_gate_mid",
    "path_corrector_gate_low",
    "path_corrector_gate_high_timestep",
    "path_corrector_gate_mid_timestep",
    "path_corrector_gate_low_timestep",
    "path_corrector_raw_rms_A",
    "path_corrector_clamped_rms_A",
    "path_corrector_applied_rms_A",
    "path_corrector_trust_scale",
)
PATH_CORRECTOR_INTEGER_DIAGNOSTIC_KEYS = frozenset(
    {
        "path_corrector_chain_nfe",
        "path_corrector_self_condition_prepass_nfe",
        "path_corrector_total_nfe",
        "path_corrector_gate_high_timestep",
        "path_corrector_gate_mid_timestep",
        "path_corrector_gate_low_timestep",
    }
)
RMCD_FORBIDDEN_INFERENCE_KEYS = frozenset(
    {
        "P_bond_type_matrix",
        "D_P",
        "P_xyz",
        "product_atom_map",
        "product_formal_charge",
        "products_mapped",
        "mapped_reaction_smiles",
        "product_smiles_source_mapped",
        "product_smiles_cached_target",
        "TS_xyz",
        "D_TS",
        "reaction_mode_target",
    }
)
RMCD_INFERENCE_ALLOWED_KEYS = frozenset(
    {
        "R_atom_rep",
        "R_pair_rep",
        "R_atom_mask",
        "R_bond_type_matrix",
        "E_res_rep",
        "E_pair_rep",
        "E_pocket_mask",
        "D_R",
        "D_RE",
        "atomic_number",
        "formal_charge",
        "atom_map",
        "has_enzyme",
        "enzyme_label_hash",
        # Exact raw Uni-Mol2 inputs used only when that reactant encoder is
        # explicitly enabled.  No wildcard is allowed at this boundary.
        "R_unimol2_src_token",
        "R_unimol2_src_pos",
        "R_unimol2_atom_feat",
        "R_unimol2_atom_mask",
        "R_unimol2_edge_feat",
        "R_unimol2_shortest_path",
        "R_unimol2_degree",
        "R_unimol2_pair_type",
        "R_unimol2_attn_bias",
        "R_unimol2_raw_available",
    }
)
RMCD_INFERENCE_KNOWN_DROPPED_PREFIXED_KEYS = frozenset(
    {
        # Reactant-side coordinates/graph metadata are retained in the raw
        # evaluation batch for coordinate recovery and reporting, but are not
        # model condition inputs.
        "R_xyz",
        "R_node_attr",
        "R_shortest_path_matrix",
        "R_atom_axis_source_map",
        "R_atom_axis_target_map",
        "R_atom_axis_permutation",
        "R_atom_axis_inverse_permutation",
        "R_atom_axis_reordered",
        "R_atom_axis_alignment_status",
        "R_atom_axis_alignment_reason",
        "R_atom_mass",
        "R_component_atom_count",
        "R_component_atom_count_pair_weight",
        "R_component_atom_mask",
        "R_component_count",
        "R_component_id",
        "R_component_mass",
        "R_component_pair_weight",
        "R_intra_component_pair_count",
        "R_same_component_pair_mask",
        "R_unimol2_raw_feature_path",
        "E_coords",
    }
)


def _rmcd_option_enabled(value: Any) -> bool:
    """Interpret config/CLI values without treating explicit ``off`` as enabled."""
    if value is None or value is False:
        return False
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value) != 0.0
    if isinstance(value, str):
        return value.strip().lower() not in {"", "0", "false", "none", "off", "disabled"}
    return True


def validate_rmcd_locked_evaluation(args: argparse.Namespace, train_cfg: dict[str, Any]) -> None:
    """Fail closed when an RMCD locked evaluation could use target-side signals."""
    selector = str(getattr(args, "selector", "geometry") or "geometry").strip().lower()
    if selector == "meta":
        raise ValueError("RMCD locked evaluation forbids selector=meta (oracle-trained selector)")
    if getattr(args, "selector_meta_path", None) is not None:
        raise ValueError("RMCD locked evaluation forbids --selector-meta-path")
    if bool(getattr(args, "include_reference_candidates", False)):
        raise ValueError("RMCD locked evaluation forbids reference candidates")
    if bool(getattr(args, "score_product_candidates", False)):
        raise ValueError("RMCD locked evaluation forbids Product candidate scoring")

    product_eval_paths = {
        "--product-bond-config": getattr(args, "product_bond_config", None),
        "--product-bond-feature-config": getattr(args, "product_bond_feature_config", None),
        "--product-bond-checkpoint": getattr(args, "product_bond_checkpoint", None),
    }
    enabled_product_paths = sorted(
        name for name, value in product_eval_paths.items() if value is not None
    )
    if enabled_product_paths:
        raise ValueError(
            "RMCD locked evaluation forbids Product-side evaluator inputs: "
            + ", ".join(enabled_product_paths)
        )
    if float(getattr(args, "selector_bond_consistency_weight", 0.0) or 0.0) != 0.0:
        raise ValueError(
            "RMCD locked evaluation requires --selector-bond-consistency-weight 0"
        )
    if bool(getattr(args, "drop_cross_geometry", False)):
        raise ValueError(
            "RMCD locked evaluation forbids --drop-cross-geometry; normal "
            "enzyme-reactant D_RE conditioning must remain available"
        )
    if bool(getattr(args, "force_full_enzyme_mask", False)):
        raise ValueError(
            "RMCD locked evaluation forbids --force-full-enzyme-mask; the "
            "configured enzyme pocket mask must remain unchanged"
        )
    if float(getattr(args, "product_ts_guidance_weight", 0.0) or 0.0) != 0.0:
        raise ValueError("RMCD locked evaluation forbids Product-to-TS guidance")

    configured_selector = str(
        train_cfg.get("inference_eval_selector", "geometry") or "geometry"
    ).strip().lower()
    if configured_selector == "meta":
        raise ValueError(
            "RMCD locked evaluation config forbids train.inference_eval_selector=meta"
        )
    if bool(train_cfg.get("inference_eval_negative_feasibility_gate", False)):
        raise ValueError("RMCD locked evaluation forbids the negative feasibility gate")
    gate_mode = str(
        train_cfg.get("inference_eval_negative_feasibility_gate_mode", "off") or "off"
    ).strip().lower()
    if gate_mode not in {"", "0", "false", "none", "off", "disabled"}:
        raise ValueError(
            "RMCD locked evaluation requires "
            "train.inference_eval_negative_feasibility_gate_mode=off"
        )
    if float(train_cfg.get("inference_eval_feasibility_gate_threshold", 0.0) or 0.0) != 0.0:
        raise ValueError("RMCD locked evaluation forbids a feasibility-gate threshold")

    # Future config keys must also fail closed instead of silently activating a
    # newly-added oracle/reference/Product selector or gate.
    for raw_key, value in train_cfg.items():
        key = str(raw_key).strip().lower()
        if not key.startswith("inference_eval_") or not _rmcd_option_enabled(value):
            continue
        if "oracle" in key and ("gate" in key or "selector" in key):
            raise ValueError(f"RMCD locked evaluation forbids train.{raw_key}")
        if (
            ("reference" in key or "product" in key)
            and ("candidate" in key or "selector" in key or "guidance" in key)
        ):
            raise ValueError(f"RMCD locked evaluation forbids train.{raw_key}")


def resolve_standalone_ts_input_controls(
    *,
    split: str,
    explicit_drop_cross_geometry: bool,
    explicit_force_full_enzyme_mask: bool,
    model_drop_cross_geometry: bool,
    ts_ec_cfg: dict[str, Any],
) -> tuple[bool, bool]:
    """Resolve controls without applying settings from a disabled EC wrapper.

    ``model.ts_drop_cross_geometry`` is a fallback consumed only when
    ``train_ts`` wraps a split in ``TSContrastiveECNegativeGroupDataset``.
    The controls under ``ts_ec_negatives`` describe the same optional wrapper.
    When that wrapper is inactive, they must not turn normal standalone
    positive evaluation into an enzyme-geometry ablation.
    """

    split_name = str(split).strip().lower()
    if split_name not in {"train", "val", "test"}:
        raise ValueError(f"unsupported standalone TS evaluation split: {split!r}")
    ec_enabled = bool(ts_ec_cfg.get("enabled", False))
    split_enabled = bool(
        ec_enabled
        and (
            split_name == "train"
            or (split_name == "val" and bool(ts_ec_cfg.get("eval_enabled", False)))
            or (split_name == "test" and bool(ts_ec_cfg.get("test_enabled", False)))
        )
    )
    inherited_drop = bool(
        split_enabled
        and ts_ec_cfg.get("drop_cross_geometry", model_drop_cross_geometry)
    )
    inherited_full_mask = bool(
        split_enabled
        and ts_ec_cfg.get("force_full_enzyme_mask", True)
    )
    return (
        bool(explicit_drop_cross_geometry) or inherited_drop,
        bool(explicit_force_full_enzyme_mask) or inherited_full_mask,
    )


def stable_rmcd_candidate_seed(base_seed: int, work_id: int, candidate_index: int) -> int:
    """Return a process/layout-independent seed for one work/candidate pair."""
    if int(candidate_index) < 0:
        raise ValueError("candidate_index must be non-negative")
    payload = (
        f"zympro-rmcd-locked-v1:{int(base_seed)}:{int(work_id)}:{int(candidate_index)}"
    ).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False) & ((1 << 63) - 1)


def load_optional_ts_coordinates(
    ts_feature_dir: str | Path,
    work_id: int,
    num_atoms: int,
) -> tuple[np.ndarray, bool]:
    """Load a target TS if present; represent a missing target explicitly by NaNs."""
    num_atoms = int(num_atoms)
    if num_atoms < 0:
        raise ValueError("num_atoms must be non-negative")
    missing = np.full((num_atoms, 3), np.nan, dtype=np.float32)
    ts_path = Path(ts_feature_dir) / f"{int(work_id)}.npz"
    if not ts_path.is_file():
        return missing, False
    with np.load(ts_path, allow_pickle=False) as payload:
        if "ts_xyz" not in payload:
            raise KeyError(f"TS feature archive has no ts_xyz array: {ts_path}")
        ts_xyz = np.asarray(payload["ts_xyz"], dtype=np.float32)
    if ts_xyz.ndim != 2 or ts_xyz.shape[1] != 3 or ts_xyz.shape[0] < num_atoms:
        raise ValueError(
            f"invalid ts_xyz shape for work_id={int(work_id)}: "
            f"expected at least ({num_atoms}, 3), got {tuple(ts_xyz.shape)}"
        )
    return ts_xyz[:num_atoms], True


def coord_head_recovery_requested(mode: str | None) -> bool:
    return str(mode or "").lower() in COORD_HEAD_RECOVERY_MODES


def rmcd_inference_condition(batch: dict[str, Any]) -> dict[str, Any]:
    """Build the hard product-free enzyme+reactant condition used by RMCD."""
    product_free = strip_rmcd_product_free_batch(batch)
    validate_rmcd_product_free_batch(product_free)
    unexpected_prefixed = sorted(
        str(key)
        for key in product_free
        if (
            str(key).startswith("R_")
            or str(key).startswith("E_")
        )
        and str(key) not in RMCD_INFERENCE_ALLOWED_KEYS
        and str(key) not in RMCD_INFERENCE_KNOWN_DROPPED_PREFIXED_KEYS
    )
    if unexpected_prefixed:
        raise RuntimeError(
            "RMCD inference condition contains an unrecognized reactant/enzyme "
            f"field: {unexpected_prefixed}"
        )
    condition = {
        key: value
        for key, value in product_free.items()
        if str(key) in RMCD_INFERENCE_ALLOWED_KEYS
    }
    leaked = RMCD_FORBIDDEN_INFERENCE_KEYS.intersection(condition)
    if leaked:
        raise RuntimeError(f"RMCD inference condition leaked training targets: {sorted(leaked)}")
    required = {
        "R_atom_rep",
        "R_pair_rep",
        "R_atom_mask",
        "R_bond_type_matrix",
        "E_res_rep",
        "E_pair_rep",
        "E_pocket_mask",
        "D_R",
        "D_RE",
    }
    missing = sorted(required.difference(condition))
    if missing:
        raise KeyError(f"RMCD product-free inference condition is missing {missing}")
    return condition


def one_shot_chemical_validity_counts(
    predicted_actions: torch.Tensor,
    valid_pair_mask: torch.Tensor,
    raw_batch: dict[str, Any],
) -> dict[str, Any]:
    """Apply each predicted edit set to mapped reactants and RDKit-sanitize it."""
    from zympro.models.product_ar_edit_decoder import AR_ACTION_BOND
    from zympro.training.product_edit_ops import (
        ProductEdit,
        canonical_product_smiles_from_edits,
    )

    actions = predicted_actions.detach().to(device="cpu", dtype=torch.long)
    valid = valid_pair_mask.detach().to(device="cpu").bool()
    if actions.ndim != 3 or tuple(valid.shape) != tuple(actions.shape):
        raise ValueError(
            "one-shot chemical validity expects matching [B,N,N] action/mask tensors"
        )
    reactants = raw_batch.get("reactants_mapped")
    atom_maps = raw_batch.get("atom_map")
    atom_mask = raw_batch.get("R_atom_mask")
    if not isinstance(reactants, (list, tuple)) or len(reactants) != actions.shape[0]:
        raise RuntimeError(
            "locked one-shot chemical validity requires one reactants_mapped string per row"
        )
    if not torch.is_tensor(atom_maps) or not torch.is_tensor(atom_mask):
        raise RuntimeError(
            "locked one-shot chemical validity requires atom_map and R_atom_mask"
        )
    atom_maps = atom_maps.detach().to(device="cpu", dtype=torch.long)
    atom_mask = atom_mask.detach().to(device="cpu").bool()
    if atom_maps.shape != atom_mask.shape or atom_maps.shape[0] != actions.shape[0]:
        raise ValueError("atom_map/R_atom_mask shapes do not match one-shot actions")

    attempted = 0
    valid_count = 0
    predicted_edit_count = 0
    failure_reasons: dict[str, int] = {}
    per_molecule: list[bool] = []
    for batch_idx, reactants_mapped in enumerate(reactants):
        reactant_text = str(reactants_mapped or "").strip()
        if not reactant_text:
            raise RuntimeError(
                "locked one-shot chemical validity found an empty reactants_mapped string"
            )
        active_maps = atom_maps[batch_idx][atom_mask[batch_idx]].tolist()
        if not active_maps or any(int(value) <= 0 for value in active_maps):
            raise RuntimeError(
                "locked one-shot chemical validity requires positive atom maps "
                f"for every active reactant atom (row={batch_idx})"
            )
        if len(set(int(value) for value in active_maps)) != len(active_maps):
            raise RuntimeError(
                "locked one-shot chemical validity found duplicate active atom maps "
                f"(row={batch_idx})"
            )
        n_atoms = len(active_maps)
        edits: list[ProductEdit] = []
        for atom_i in range(n_atoms):
            for atom_j in range(atom_i + 1, n_atoms):
                if not bool(valid[batch_idx, atom_i, atom_j]):
                    continue
                action = int(actions[batch_idx, atom_i, atom_j].item())
                if action == 0:
                    continue
                if action < 1 or action > 5:
                    raise ValueError(
                        f"one-shot predicted action outside clean [0,5]: {action}"
                    )
                edits.append(
                    ProductEdit(
                        action_type=int(AR_ACTION_BOND),
                        atom_map_i=int(active_maps[atom_i]),
                        atom_map_j=int(active_maps[atom_j]),
                        value=int(action - 1),
                    )
                )
        attempted += 1
        predicted_edit_count += len(edits)
        try:
            canonical_product_smiles_from_edits(
                reactant_text,
                edits,
            )
        except Exception as exc:
            reason = type(exc).__name__
            failure_reasons[reason] = failure_reasons.get(reason, 0) + 1
            per_molecule.append(False)
        else:
            valid_count += 1
            per_molecule.append(True)
    return {
        "attempted_count": int(attempted),
        "valid_count": int(valid_count),
        "invalid_count": int(attempted - valid_count),
        "predicted_edit_count": int(predicted_edit_count),
        "failure_reasons": failure_reasons,
        "per_molecule": per_molecule,
    }


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def classical_mds(distance: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Recover 3D coordinates from a distance matrix with classical MDS."""
    d = np.asarray(distance, dtype=np.float64)
    n = d.shape[0]
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32)
    d = np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)
    d = 0.5 * (d + d.T)
    np.fill_diagonal(d, 0.0)
    j = np.eye(n) - np.ones((n, n), dtype=np.float64) / max(n, 1)
    gram = -0.5 * j @ (d**2) @ j
    vals, vecs = np.linalg.eigh(np.nan_to_num(0.5 * (gram + gram.T), nan=0.0, posinf=0.0, neginf=0.0))
    order = np.argsort(vals)[::-1][:3]
    vals = np.clip(vals[order], 0.0, None)
    vecs = vecs[:, order]
    coords = vecs * np.sqrt(vals + eps)
    if coords.shape[1] < 3:
        coords = np.pad(coords, ((0, 0), (0, 3 - coords.shape[1])))
    return coords.astype(np.float32)


def mds_project_distance(distance: np.ndarray) -> tuple[np.ndarray, float]:
    coords = classical_mds(distance)
    projected = pairwise_distance(coords)
    mask = ~np.eye(projected.shape[0], dtype=bool)
    stress = float(np.mean(np.abs(projected[mask] - np.asarray(distance)[mask]))) if mask.any() else 0.0
    return projected.astype(np.float32), stress


def project_distance(distance: np.ndarray, mode: str, blend: float = 1.0) -> tuple[np.ndarray, float]:
    mode = str(mode or "none").lower()
    if mode in {"none", "off", "false"}:
        return np.asarray(distance, dtype=np.float32), 0.0
    if mode in {"mds", "edm", "rank3"}:
        projected, stress = mds_project_distance(distance)
        blend = min(max(float(blend), 0.0), 1.0)
        out = (1.0 - blend) * np.asarray(distance, dtype=np.float32) + blend * projected
        out = 0.5 * (out + out.T)
        np.fill_diagonal(out, 0.0)
        return out.astype(np.float32), stress
    raise ValueError(f"unsupported distance projection: {mode}")


def reactant_refine_coords(
    distance: np.ndarray,
    reactant_xyz: np.ndarray | None,
    *,
    bond_matrix: np.ndarray | None = None,
    steps: int = 150,
    lr: float = 0.03,
    near_cutoff_A: float = 6.0,
) -> tuple[np.ndarray, float]:
    d = np.asarray(distance, dtype=np.float32)
    n = int(d.shape[0])
    init = None if reactant_xyz is None else np.asarray(reactant_xyz, dtype=np.float32)[:n]
    if init is None or init.shape != (n, 3) or not np.isfinite(init).all():
        init = classical_mds(d)
    device = torch.device("cpu")
    mask_np = ~np.eye(n, dtype=bool)
    weights_np = np.ones((n, n), dtype=np.float32)
    weights_np[d <= float(near_cutoff_A)] = 4.0
    if bond_matrix is not None:
        weights_np[np.asarray(bond_matrix)[:n, :n] > 0] = 8.0
    weights_np = weights_np * mask_np.astype(np.float32)
    weights = torch.from_numpy(weights_np).to(device=device)
    if weights.sum().item() <= 0:
        return init.astype(np.float32), 0.0
    target = torch.from_numpy(d).to(device=device, dtype=torch.float32)
    init_t = torch.as_tensor(init, device=device, dtype=torch.float32)
    with torch.enable_grad():
        coords = torch.tensor(init, device=device, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([coords], lr=float(lr))
        last = torch.tensor(0.0)
        for _ in range(max(0, int(steps))):
            opt.zero_grad(set_to_none=True)
            pred = torch.cdist(coords, coords)
            stress = ((pred - target).pow(2) * weights).sum() / weights.sum().clamp_min(1.0)
            center_penalty = (coords.mean(dim=0) - init_t.mean(dim=0)).pow(2).mean()
            loss = stress + 0.01 * center_penalty
            loss.backward()
            opt.step()
            last = stress.detach()
        refined = coords.detach().cpu().numpy().astype(np.float32)
    return refined, float(last.clamp_min(0.0).sqrt().item())


def recover_pred_coords(
    pred_d: np.ndarray,
    *,
    coord_recovery: str,
    reactant_xyz: np.ndarray | None = None,
    bond_matrix: np.ndarray | None = None,
    refine_steps: int = 150,
    refine_lr: float = 0.03,
) -> tuple[np.ndarray, dict[str, float]]:
    mode = str(coord_recovery or "mds").lower()
    if mode == "mds":
        return classical_mds(pred_d), {}
    if mode == "reactant_refine":
        coords, stress = reactant_refine_coords(
            pred_d,
            reactant_xyz,
            bond_matrix=bond_matrix,
            steps=refine_steps,
            lr=refine_lr,
        )
        return coords, {"reactant_refine_stress_A": stress}
    if coord_head_recovery_requested(mode):
        # This function only recovers coordinates from a distance matrix. Callers that
        # have coord-head outputs should use those directly; otherwise keep eval alive
        # with the previous recovery path.
        fallback = "reactant_refine" if reactant_xyz is not None else "mds"
        coords, parts = recover_pred_coords(
            pred_d,
            coord_recovery=fallback,
            reactant_xyz=reactant_xyz,
            bond_matrix=bond_matrix,
            refine_steps=refine_steps,
            refine_lr=refine_lr,
        )
        return coords, {**parts, "coord_head_fallback_used": 1.0}
    raise ValueError(f"unsupported coord recovery: {coord_recovery}")


def geometry_rerank_score(
    pred_d: np.ndarray,
    *,
    reactant_d: np.ndarray | None = None,
    bond_matrix: np.ndarray | None = None,
    reaction_mode_actions: np.ndarray | None = None,
    reaction_mode_weight: float = 1.0,
    formed_max_A: float = 2.4,
    broken_min_A: float = 1.8,
    local_cutoff_A: float = 2.4,
    clash_min_A: float = 1.2,
    clash_weight: float = 1.0,
) -> tuple[float, dict[str, float]]:
    pred_d = np.asarray(pred_d, dtype=np.float64)
    projected, stress = mds_project_distance(pred_d)
    score = float(stress)
    parts: dict[str, float] = {"mds_stress_A": float(stress)}
    mask = ~np.eye(pred_d.shape[0], dtype=bool)
    edited = np.zeros_like(mask)
    mode_actions = None
    if reaction_mode_actions is not None:
        mode_actions = np.asarray(reaction_mode_actions, dtype=np.int64)[: pred_d.shape[0], : pred_d.shape[1]]
        if mode_actions.shape != pred_d.shape:
            raise ValueError(
                "reaction_mode_actions must match pred_d: "
                f"{mode_actions.shape} vs {pred_d.shape}"
            )
        edited = (mode_actions != 0) & mask
    if reactant_d is not None:
        r = np.asarray(reactant_d, dtype=np.float64)
        local = mask & ~edited & np.isfinite(r) & (r <= float(local_cutoff_A))
        if local.any():
            local_mae = float(np.mean(np.abs(pred_d[local] - r[local])))
            parts["reactant_local_mae_A"] = local_mae
            score += 0.25 * local_mae
    if bond_matrix is not None:
        bonds = np.asarray(bond_matrix) > 0
        bonds = bonds & mask & ~edited
        if bonds.any():
            # Most covalent heavy-atom distances should remain short; use a soft
            # hinge instead of forcing exact reactant geometry at reacting bonds.
            bond_penalty = float(np.mean(np.maximum(pred_d[bonds] - float(local_cutoff_A), 0.0)))
            parts["bond_hinge_A"] = bond_penalty
            score += 0.5 * bond_penalty
    upper = np.triu(mask, k=1) & np.isfinite(pred_d)
    bonded_or_forming = np.zeros_like(upper)
    if bond_matrix is not None:
        bonded_or_forming |= np.asarray(bond_matrix) > 0
    if mode_actions is not None:
        bonded_or_forming = (bonded_or_forming & ~edited) | (mode_actions >= 2)
    clash_pairs = upper & ~bonded_or_forming
    clash_penalty = (
        float(np.mean(np.maximum(float(clash_min_A) - pred_d[clash_pairs], 0.0)))
        if clash_pairs.any()
        else 0.0
    )
    parts["clash_hinge_A"] = clash_penalty
    parts["clash_pair_count"] = float(clash_pairs.sum())
    score += float(clash_weight) * clash_penalty
    if mode_actions is not None and bond_matrix is not None:
        reactant_bonds = np.asarray(bond_matrix, dtype=np.int64)[: pred_d.shape[0], : pred_d.shape[1]]
        forming = upper & (reactant_bonds == 0) & (mode_actions >= 2)
        breaking = upper & (reactant_bonds > 0) & (mode_actions == 1)
        forming_hinge = (
            float(np.mean(np.maximum(pred_d[forming] - float(formed_max_A), 0.0)))
            if forming.any()
            else 0.0
        )
        breaking_hinge = (
            float(np.mean(np.maximum(float(broken_min_A) - pred_d[breaking], 0.0)))
            if breaking.any()
            else 0.0
        )
        mode_violation = forming_hinge + breaking_hinge
        parts.update(
            {
                "reaction_mode_consistency_A": float(mode_violation),
                "reaction_mode_forming_hinge_A": float(forming_hinge),
                "reaction_mode_breaking_hinge_A": float(breaking_hinge),
                "reaction_mode_edit_count": float((upper & edited).sum()),
            }
        )
        score += float(reaction_mode_weight) * mode_violation
    return score, parts


def product_bond_consistency_score(
    pred_d: np.ndarray,
    *,
    reactant_bonds: np.ndarray,
    product_bond_probs: np.ndarray,
    formed_max_A: float = 2.4,
    broken_min_A: float = 1.8,
    order_change_max_A: float = 2.4,
) -> tuple[float, dict[str, float]]:
    """Target-free TS candidate score from predicted Product bond probabilities.

    The Product bond head sees only reactant/enzyme inputs. This function uses
    its predicted product-bond probabilities to prefer TS distance candidates
    where likely forming bonds are not too long and likely broken bonds are not
    implausibly short. It never reads true product bonds.
    """
    d = np.asarray(pred_d, dtype=np.float64)
    r = np.asarray(reactant_bonds)[: d.shape[0], : d.shape[1]]
    probs = np.asarray(product_bond_probs, dtype=np.float64)[: d.shape[0], : d.shape[1], :]
    if d.ndim != 2 or probs.ndim != 3 or probs.shape[:2] != d.shape or probs.shape[-1] < 2:
        return 0.0, {
            "product_bond_consistency_A": 0.0,
            "product_bond_available": 0.0,
        }
    n = int(d.shape[0])
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    finite = mask & np.isfinite(d)
    if not finite.any():
        return 0.0, {
            "product_bond_consistency_A": 0.0,
            "product_bond_available": 1.0,
        }
    probs = np.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
    probs = 0.5 * (probs + np.swapaxes(probs, 0, 1))
    denom = probs.sum(axis=-1, keepdims=True)
    probs = probs / np.clip(denom, 1.0e-8, None)
    r_idx = np.clip(r.astype(np.int64, copy=False), 0, probs.shape[-1] - 1)
    bond_prob = probs[..., 1:].sum(axis=-1)
    no_bond_prob = probs[..., 0]
    reactant_bonded = r_idx > 0
    reactant_unbonded = r_idx == 0
    formed_weight = np.where(reactant_unbonded, bond_prob, 0.0)
    broken_weight = np.where(reactant_bonded, no_bond_prob, 0.0)
    current_class_prob = np.take_along_axis(probs, r_idx[..., None], axis=-1)[..., 0]
    order_weight = np.where(reactant_bonded, np.clip(1.0 - no_bond_prob - current_class_prob, 0.0, 1.0), 0.0)
    formed_hinge = np.maximum(d - float(formed_max_A), 0.0)
    broken_hinge = np.maximum(float(broken_min_A) - d, 0.0)
    order_hinge = np.maximum(d - float(order_change_max_A), 0.0)

    def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
        w = np.where(finite, weights, 0.0)
        total = float(w.sum())
        if total <= 1.0e-8:
            return 0.0
        return float((values * w).sum() / total)

    formed_loss = weighted_mean(formed_hinge, formed_weight)
    broken_loss = weighted_mean(broken_hinge, broken_weight)
    order_loss = weighted_mean(order_hinge, order_weight)
    total_weight = float(np.where(finite, formed_weight + broken_weight + order_weight, 0.0).sum())
    score = formed_loss + broken_loss + 0.5 * order_loss
    hard_changed = np.where(finite, formed_weight + broken_weight + order_weight, 0.0) > 0.5
    parts = {
        "product_bond_consistency_A": float(score),
        "product_bond_formed_hinge_A": float(formed_loss),
        "product_bond_broken_hinge_A": float(broken_loss),
        "product_bond_order_hinge_A": float(order_loss),
        "product_bond_change_weight_sum": float(total_weight),
        "product_bond_pred_changed_rate": float(hard_changed.sum() / max(int(finite.sum()), 1)),
        "product_bond_pred_formed_rate": float(((formed_weight > 0.5) & finite).sum() / max(int(finite.sum()), 1)),
        "product_bond_pred_broken_rate": float(((broken_weight > 0.5) & finite).sum() / max(int(finite.sum()), 1)),
        "product_bond_available": 1.0,
    }
    return float(score), parts


def product_model_cfg_for_eval(product_cfg: dict[str, Any], data_cfg: dict[str, Any]) -> dict[str, Any]:
    model_cfg = {
        key: value
        for key, value in dict(product_cfg.get("model", {})).items()
        if key not in PRODUCT_RUNTIME_MODEL_KEYS
    }
    model_cfg["use_product_bond_head"] = True
    if "distance_scale_A" not in model_cfg:
        model_cfg["distance_scale_A"] = float(data_cfg.get("distance_scale", 10.0))
    if "residual_target_scale_A" not in model_cfg and "residual_target_scale_A" in data_cfg:
        model_cfg["residual_target_scale_A"] = float(data_cfg["residual_target_scale_A"])
    return model_cfg


def product_bond_eval_cfgs(
    product_cfg: dict[str, Any],
    feature_cfg: dict[str, Any],
    fallback_data_cfg: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    data_cfg = dict(feature_cfg.get("data", fallback_data_cfg))
    model_cfg = product_model_cfg_for_eval(product_cfg, data_cfg)
    product_section = dict(product_cfg.get("product", {}))
    source_name = str(product_section.get("ts_guide_source", "")).lower()
    if product_section.get("ts_guide_cache_dir") or source_name in {"cache", "cached", "precomputed"}:
        cache_dir = str(product_section.get("ts_guide_cache_dir", data_cfg.get("ts_guidance_cache_dir", "")) or "")
        if source_name in {"cache", "cached", "precomputed"} and not cache_dir:
            raise ValueError("product.ts_guide_source=cache requires product.ts_guide_cache_dir or data.ts_guidance_cache_dir")
        data_cfg["ts_guidance_cache_dir"] = cache_dir
        data_cfg["ts_guidance_cache_key"] = str(
            product_section.get("ts_guide_cache_key", data_cfg.get("ts_guidance_cache_key", "D_hat_TS"))
        )
        data_cfg["ts_guidance_cache_required"] = bool(
            product_section.get("ts_guide_cache_required", source_name in {"cache", "cached", "precomputed"})
        )
    if product_section:
        model_cfg["product_ts_guide_mode"] = str(product_section.get("ts_guide_mode", "static_pair_bias"))
        model_cfg["product_ts_guide_detach"] = bool(
            product_section.get("ts_guide_detach", model_cfg.get("product_ts_guide_detach", True))
        )
        model_cfg["product_ts_guide_activation_checkpoint"] = bool(
            product_section.get(
                "ts_guide_activation_checkpoint",
                model_cfg.get("product_ts_guide_activation_checkpoint", False),
            )
        )
        model_cfg["product_ts_guide_num_rbf"] = int(product_section.get("ts_guide_num_rbf", 32))
        model_cfg["product_ts_guide_cutoff_A"] = float(
            product_section.get("ts_guide_cutoff_A", data_cfg.get("max_ts_distance", 40.0))
        )
        model_cfg["product_ts_reactant_delta_bias"] = bool(
            product_section.get("ts_reactant_delta_bias", model_cfg.get("product_ts_reactant_delta_bias", False))
        )
        model_cfg["product_ts_delta_num_rbf"] = int(
            product_section.get("ts_delta_num_rbf", model_cfg.get("product_ts_delta_num_rbf", 32))
        )
        model_cfg["product_ts_delta_cutoff_A"] = float(
            product_section.get("ts_delta_cutoff_A", model_cfg.get("product_ts_delta_cutoff_A", 10.0))
        )
        model_cfg["product_ts_delta_abs"] = bool(
            product_section.get("ts_delta_abs", model_cfg.get("product_ts_delta_abs", False))
        )
    return data_cfg, model_cfg


def load_state_dict_skip_shape_mismatch(
    model: torch.nn.Module,
    state_dict: dict[str, torch.Tensor],
) -> tuple[list[str], list[str], list[tuple[str, tuple[int, ...], tuple[int, ...]]]]:
    current = model.state_dict()
    filtered: dict[str, torch.Tensor] = {}
    skipped: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []
    unexpected: list[str] = []
    for key, value in state_dict.items():
        if key not in current:
            unexpected.append(key)
            continue
        target = current[key]
        if tuple(value.shape) != tuple(target.shape):
            skipped.append((key, tuple(value.shape), tuple(target.shape)))
            continue
        filtered[key] = value
    missing, load_unexpected = model.load_state_dict(filtered, strict=False)
    unexpected.extend(load_unexpected)
    return list(missing), unexpected, skipped


def _normalized_ranks(values: list[float]) -> list[float]:
    arr = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(arr)
    ranks = np.ones_like(arr, dtype=np.float64)
    if not finite.any():
        return ranks.tolist()
    finite_idx = np.where(finite)[0]
    ordered = finite_idx[np.argsort(arr[finite_idx], kind="mergesort")]
    denom = max(len(ordered) - 1, 1)
    for rank, idx in enumerate(ordered):
        ranks[idx] = float(rank) / float(denom)
    ranks[~finite] = 1.0
    return ranks.tolist()


def _finite_value_range(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(arr)
    if not finite.any():
        return 0.0
    return float(arr[finite].max() - arr[finite].min())


def apply_candidate_selector(
    candidate_scores: list[dict[str, Any]],
    confidence_items: list[dict[str, Any]] | None,
    *,
    selector: str,
    geometry_weight: float,
    confidence_weight: float,
    quality_weight: float = 0.0,
    quality_flatness_epsilon: float = 0.0,
    quality_use_logit: bool = False,
) -> tuple[int, list[dict[str, Any]]]:
    """Attach target-free selector scores and return the selected candidate id."""
    mode = str(selector or "geometry").lower()
    confidence_by_id = {
        int(item.get("candidate_id", idx)): item for idx, item in enumerate(confidence_items or [])
    }
    geometry_values = [float(item.get("geometry_score", item.get("score", float("inf")))) for item in candidate_scores]
    confidence_values = [
        float(confidence_by_id.get(int(item.get("candidate_idx", idx)), {}).get("pseudo_nll", float("inf")))
        for idx, item in enumerate(candidate_scores)
    ]
    quality_values = []
    for idx, item in enumerate(candidate_scores):
        confidence_item = confidence_by_id.get(int(item.get("candidate_idx", idx)), {})
        if quality_use_logit:
            quality_logit = float(confidence_item.get("quality_logit", float("nan")))
            if np.isfinite(quality_logit):
                quality_values.append(-quality_logit)
                continue
        quality_score = float(confidence_item.get("quality_score", float("nan")))
        quality_values.append(1.0 - quality_score)
    quality_values = [value if np.isfinite(value) else float("inf") for value in quality_values]
    quality_range = _finite_value_range(quality_values)
    quality_is_flat = (
        bool(np.isfinite(np.asarray(quality_values, dtype=np.float64)).any())
        and quality_range <= float(max(quality_flatness_epsilon, 0.0))
        and float(quality_flatness_epsilon) > 0.0
    )
    geometry_ranks = _normalized_ranks(geometry_values)
    confidence_ranks = _normalized_ranks(confidence_values)
    quality_ranks = _normalized_ranks(quality_values)
    best_idx = 0
    best_score = float("inf")
    for idx, item in enumerate(candidate_scores):
        confidence_item = confidence_by_id.get(int(item.get("candidate_idx", idx)), {})
        if confidence_item:
            item["confidence_pseudo_nll"] = float(confidence_item.get("pseudo_nll", float("nan")))
            item["confidence_relative_probability"] = float(
                confidence_item.get("relative_probability", float("nan"))
            )
            item["quality_score"] = float(confidence_item.get("quality_score", float("nan")))
            item["quality_logit"] = float(confidence_item.get("quality_logit", float("nan")))
            item["quality_pseudo_nll"] = float(confidence_item.get("quality_pseudo_nll", float("nan")))
            item["quality_logit_pseudo_nll"] = float(
                confidence_item.get("quality_logit_pseudo_nll", float("nan"))
            )
        if mode == "confidence" and np.isfinite(confidence_values[idx]):
            selector_score = confidence_values[idx]
        elif mode == "quality" and np.isfinite(quality_values[idx]) and not quality_is_flat:
            selector_score = quality_values[idx]
        elif mode in {"combined", "quality_combined", "quality"}:
            selector_score = (
                float(geometry_weight) * geometry_ranks[idx]
                + float(confidence_weight) * confidence_ranks[idx]
                + (float(quality_weight) * quality_ranks[idx] if mode == "quality_combined" else 0.0)
            )
        else:
            selector_score = geometry_values[idx]
        item["selector_score"] = float(selector_score)
        item["selector_geometry_rank"] = float(geometry_ranks[idx])
        item["selector_confidence_rank"] = float(confidence_ranks[idx])
        item["selector_quality_rank"] = float(quality_ranks[idx])
        item["selector_quality_value"] = float(quality_values[idx])
        item["selector_quality_uses_logit"] = float(1.0 if quality_use_logit else 0.0)
        item["selector_quality_range"] = float(quality_range)
        item["selector_quality_flat_fallback"] = float(1.0 if quality_is_flat else 0.0)
        if selector_score < best_score:
            best_score = float(selector_score)
            best_idx = int(item.get("candidate_idx", idx))
    return best_idx, candidate_scores


def kabsch_rmsd(pred: np.ndarray, target: np.ndarray, *, allow_reflection: bool) -> float:
    p = np.asarray(pred, dtype=np.float64)
    q = np.asarray(target, dtype=np.float64)
    if p.shape != q.shape or p.ndim != 2 or p.shape[0] == 0:
        return float("nan")
    finite = np.isfinite(p).all(axis=1) & np.isfinite(q).all(axis=1)
    p = p[finite]
    q = q[finite]
    if p.shape[0] < 3:
        return float("nan")
    p = p - p.mean(axis=0, keepdims=True)
    q = q - q.mean(axis=0, keepdims=True)
    cov = p.T @ q
    if not np.isfinite(cov).all():
        return float("nan")
    try:
        u, _, vt = np.linalg.svd(cov)
    except np.linalg.LinAlgError:
        return float("nan")
    if allow_reflection:
        rot = u @ vt
    else:
        sign = np.sign(np.linalg.det(u @ vt))
        fix = np.diag([1.0, 1.0, sign if sign != 0 else 1.0])
        rot = u @ fix @ vt
    aligned = p @ rot
    return float(np.sqrt(np.mean(np.sum((aligned - q) ** 2, axis=1))))


def summarize(values: list[float]) -> dict[str, float]:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"n": 0}
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p25": float(np.percentile(arr, 25)),
        "p75": float(np.percentile(arr, 75)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def distance_eval_row(prefix: str, pred_d: np.ndarray, target_d: np.ndarray, target_xyz: np.ndarray) -> dict[str, float]:
    n = int(target_d.shape[0])
    pair_mask = ~np.eye(n, dtype=bool)
    diff = pred_d[pair_mask] - target_d[pair_mask]
    pred_xyz = classical_mds(pred_d)
    finite_atoms = np.isfinite(target_xyz).all(axis=1)
    if finite_atoms.sum() >= 3:
        pred_xyz_for_rmsd = pred_xyz[finite_atoms]
        target_xyz_for_rmsd = target_xyz[finite_atoms]
    else:
        pred_xyz_for_rmsd = pred_xyz[:0]
        target_xyz_for_rmsd = target_xyz[:0]
    return {
        f"{prefix}dist_mae_A": float(np.mean(np.abs(diff))) if diff.size else float("nan"),
        f"{prefix}dist_rmse_A": float(math.sqrt(float(np.mean(diff**2)))) if diff.size else float("nan"),
        f"{prefix}rmsd_reflect_A": kabsch_rmsd(pred_xyz_for_rmsd, target_xyz_for_rmsd, allow_reflection=True),
        f"{prefix}rmsd_no_reflect_A": kabsch_rmsd(pred_xyz_for_rmsd, target_xyz_for_rmsd, allow_reflection=False),
    }


def compute_mean_distance_A(dataset: Q15Stage1Dataset, indices: list[int], max_examples: int) -> float:
    chosen = indices if max_examples <= 0 else indices[: int(max_examples)]
    total = 0.0
    count = 0
    for idx in chosen:
        sample = dataset[int(idx)]
        if not bool(sample.get("has_valid_ts_geometry", sample.get("has_ts", True))):
            continue
        d_ts = np.asarray(sample["D_TS"], dtype=np.float64) * float(dataset.distance_scale)
        mask = ~np.eye(d_ts.shape[0], dtype=bool)
        total += float(d_ts[mask].sum())
        count += int(mask.sum())
    return total / max(count, 1)


def select_indices(indices: list[int], max_examples: int, seed: int, shuffle: bool) -> list[int]:
    if max_examples <= 0 or max_examples >= len(indices):
        return list(indices)
    if not shuffle:
        return list(indices[:max_examples])
    rng = np.random.default_rng(seed)
    choice = rng.choice(np.asarray(indices, dtype=np.int64), size=max_examples, replace=False)
    return [int(x) for x in choice.tolist()]


def apply_enzyme_ablation(
    batch: dict[str, Any],
    mode: str,
    *,
    seed: int,
    batch_idx: int,
    shuffle_dre: bool = False,
) -> dict[str, Any]:
    mode = str(mode or "normal").lower()
    if mode in {"normal", "none", "off"}:
        return batch
    if mode not in {"zero", "shuffle"}:
        raise ValueError(f"unsupported enzyme ablation mode: {mode}")
    out = dict(batch)
    enzyme_keys = ("E_res_rep", "E_pair_rep", "E_pocket_mask")
    if not all(key in out for key in enzyme_keys):
        return out
    if mode == "zero":
        out["E_res_rep"] = torch.zeros_like(out["E_res_rep"])
        out["E_pair_rep"] = torch.zeros_like(out["E_pair_rep"])
        out["E_pocket_mask"] = torch.zeros_like(out["E_pocket_mask"], dtype=torch.bool)
        if "D_RE" in out:
            out["D_RE"] = torch.full_like(out["D_RE"], 4.0)
        if "has_enzyme" in out:
            out["has_enzyme"] = torch.zeros_like(out["has_enzyme"], dtype=torch.bool)
        return out

    bsz = int(out["E_res_rep"].shape[0])
    if bsz <= 1:
        return out
    gen = torch.Generator(device=out["E_res_rep"].device)
    gen.manual_seed(int(seed) + int(batch_idx) * 1_000_003)
    perm = torch.randperm(bsz, generator=gen, device=out["E_res_rep"].device)
    if bool(torch.equal(perm, torch.arange(bsz, device=perm.device))):
        perm = torch.roll(perm, shifts=1)
    for key in enzyme_keys:
        out[key] = out[key][perm]
    if shuffle_dre and "D_RE" in out:
        out["D_RE"] = out["D_RE"][perm]
    if "has_enzyme" in out:
        out["has_enzyme"] = out["has_enzyme"][perm]
    return out


def apply_ts_input_controls(
    batch: dict[str, Any],
    *,
    drop_cross_geometry: bool = False,
    force_full_enzyme_mask: bool = False,
) -> dict[str, Any]:
    if not drop_cross_geometry and not force_full_enzyme_mask:
        return batch
    out = dict(batch)
    if drop_cross_geometry and "D_RE" in out:
        out["D_RE"] = torch.zeros_like(out["D_RE"])
    if force_full_enzyme_mask and "E_pocket_mask" in out:
        if "E_res_rep" in out:
            valid_res = out["E_res_rep"].detach().abs().sum(dim=-1) > 0
            has_valid = valid_res.any(dim=1, keepdim=True)
            fallback = out["E_pocket_mask"].bool()
            valid_res = torch.where(has_valid, valid_res, fallback)
        else:
            valid_res = out["E_pocket_mask"].bool()
        out["E_pocket_mask"] = valid_res
        if "has_enzyme" in out:
            out["has_enzyme"] = valid_res.any(dim=1)
    return out


def parse_csv_list(value: str | None) -> list[str]:
    if value is None:
        return []
    return [part.strip() for part in str(value).split(",") if part.strip()]


def init_distributed_eval(args: argparse.Namespace) -> tuple[bool, int, int, int]:
    env_world = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = bool(args.distributed or env_world > 1)
    if not distributed:
        return False, 0, 0, 1
    if env_world <= 1:
        raise ValueError("--distributed requires torchrun or WORLD_SIZE > 1")
    backend = str(args.dist_backend)
    if backend == "auto":
        backend = "nccl" if torch.cuda.is_available() and str(args.device) != "cpu" else "gloo"
    if not dist.is_initialized():
        dist.init_process_group(backend=backend)
    rank = int(dist.get_rank())
    world_size = int(dist.get_world_size())
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    return True, rank, local_rank, world_size


def resolve_device(device_arg: str, distributed: bool, local_rank: int) -> torch.device:
    if torch.cuda.is_available() and str(device_arg) != "cpu":
        if distributed:
            torch.cuda.set_device(local_rank)
            return torch.device("cuda", local_rank)
        return torch.device(device_arg)
    return torch.device("cpu")


def _rmcd_sample_generators(
    *,
    device: torch.device,
    batch_size: int,
    seed: int,
    sample_seeds: list[int] | tuple[int, ...] | None,
) -> tuple[list[torch.Generator], list[int]]:
    if sample_seeds is None:
        resolved_seeds = [int(seed) + sample_idx * 1_000_003 for sample_idx in range(batch_size)]
    else:
        resolved_seeds = [int(value) for value in sample_seeds]
        if len(resolved_seeds) != batch_size:
            raise ValueError(
                "sample_seeds must contain exactly one seed per batch item: "
                f"expected {batch_size}, got {len(resolved_seeds)}"
            )
    generators: list[torch.Generator] = []
    for value in resolved_seeds:
        if value < 0 or value >= (1 << 63):
            raise ValueError(f"RMCD sample seed must lie in [0, 2**63), got {value}")
        generator = torch.Generator(device=device)
        generator.manual_seed(value)
        generators.append(generator)
    return generators, resolved_seeds


def _sample_rmcd_initial_noise(
    atom_mask: torch.Tensor,
    *,
    dtype: torch.dtype,
    generators: list[torch.Generator],
) -> torch.Tensor:
    """Sample each molecule in its unpadded atom frame using its own RNG."""
    if atom_mask.ndim != 2 or atom_mask.dtype != torch.bool:
        raise ValueError("atom_mask must be a bool tensor with shape [B, N]")
    batch_size, padded_atoms = atom_mask.shape
    if len(generators) != batch_size:
        raise ValueError("generators must contain exactly one entry per batch item")
    noise = torch.zeros(
        (batch_size, padded_atoms, padded_atoms),
        device=atom_mask.device,
        dtype=dtype,
    )
    for sample_idx, generator in enumerate(generators):
        atom_indices = atom_mask[sample_idx].nonzero(as_tuple=False).flatten()
        num_atoms = int(atom_indices.numel())
        if num_atoms <= 1:
            continue
        local_noise = sample_symmetric_noise(
            (1, num_atoms, num_atoms),
            device=atom_mask.device,
            dtype=dtype,
            generator=generator,
        )[0]
        rows = atom_indices[:, None].expand(num_atoms, num_atoms)
        cols = atom_indices[None, :].expand(num_atoms, num_atoms)
        noise[sample_idx, rows, cols] = local_noise
    return noise


def _reverse_reveal_rmcd_per_sample(
    scheduler: Any,
    state_t: torch.Tensor,
    clean_probs: torch.Tensor,
    t: torch.Tensor,
    s: torch.Tensor,
    *,
    atom_mask: torch.Tensor,
    valid_mask: torch.Tensor,
    generators: list[torch.Generator],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply one discrete reverse jump without coupling RNG streams across samples."""
    batch_size, padded_atoms, _ = state_t.shape
    if len(generators) != batch_size:
        raise ValueError("generators must contain exactly one entry per batch item")
    state_s = torch.zeros_like(state_t)
    reveal_probability = torch.zeros(
        (batch_size,),
        device=clean_probs.device,
        dtype=clean_probs.dtype,
    )
    for sample_idx, generator in enumerate(generators):
        atom_indices = atom_mask[sample_idx].nonzero(as_tuple=False).flatten()
        num_atoms = int(atom_indices.numel())
        if num_atoms <= 1:
            continue
        rows = atom_indices[:, None].expand(num_atoms, num_atoms)
        cols = atom_indices[None, :].expand(num_atoms, num_atoms)
        local_state = state_t[sample_idx, rows, cols].unsqueeze(0)
        local_probs = clean_probs[sample_idx, rows, cols, :].unsqueeze(0)
        local_valid = valid_mask[sample_idx, rows, cols].unsqueeze(0)
        local_next, local_reveal = scheduler.reverse_reveal_reaction_modes(
            local_state,
            local_probs,
            t[sample_idx : sample_idx + 1],
            s[sample_idx : sample_idx + 1],
            valid_mask=local_valid,
            generator=generator,
        )
        state_s[sample_idx, rows, cols] = local_next[0]
        reveal_probability[sample_idx] = local_reveal[0].to(
            dtype=reveal_probability.dtype
        )
    return state_s, reveal_probability


@torch.no_grad()
def sample_ts_joint(
    model: ZymProModel,
    batch: dict[str, Any],
    *,
    device: torch.device,
    ddim_steps: int,
    seed: int,
    clip_min: float,
    clip_max: float,
    initial_noise_scale: float | None = None,
    sample_seeds: list[int] | tuple[int, ...] | None = None,
) -> dict[str, torch.Tensor | None]:
    """Jointly sample RMCD residual geometry and reaction-edit actions.

    The denoising condition is rebuilt from an explicit enzyme/reactant
    whitelist. Product bonds, Product geometry, and target TS geometry are not
    forwarded to the model and are not used to choose the sampling shape.
    """
    base = model
    if not bool(getattr(base, "use_reaction_mode_diffusion", False)):
        raise ValueError("sample_ts_joint requires model.use_reaction_mode_diffusion=true")
    if bool(getattr(base, "use_ts_flow_matching", False)) or bool(
        getattr(base, "use_zero_gap_ts_process", False)
    ):
        raise ValueError("RMCD joint sampling requires the standard Gaussian DDPM process")
    if str(getattr(base, "predict_type", "")) != "x0_residual":
        raise ValueError("RMCD joint sampling requires x0-residual prediction")

    condition = rmcd_inference_condition(batch)
    base.eval()
    base.scheduler.to(device)
    feature_batch = base.reactant_feature_batch(condition)
    memory = base.memory(feature_batch)
    atom_mask = memory["R_atom_mask"].to(device=device).bool()
    pair_mask = atom_mask[:, :, None] & atom_mask[:, None, :]
    valid_mode_mask = base.reaction_mode_pair_mask(condition).to(device=device)
    d_r = condition["D_R"].to(device=device)
    shape = tuple(d_r.shape)
    dtype = d_r.dtype

    generators, resolved_sample_seeds = _rmcd_sample_generators(
        device=device,
        batch_size=int(shape[0]),
        seed=int(seed),
        sample_seeds=sample_seeds,
    )
    scale = 1.0 if initial_noise_scale is None else float(initial_noise_scale)
    xt = _sample_rmcd_initial_noise(
        atom_mask,
        dtype=dtype,
        generators=generators,
    ) * scale
    xt = symmetrize_zero_diagonal(xt) * pair_mask.to(dtype=xt.dtype)
    mode_state = base.masked_reaction_mode_state(
        condition,
        valid_pair_mask=valid_mode_mask,
    )

    max_t = int(base.scheduler.num_timesteps) - 1
    requested_steps = max(2, int(ddim_steps))
    raw_grid = np.linspace(max_t, 0, requested_steps).round().astype(np.int64).tolist()
    step_values: list[int] = []
    for value in raw_grid:
        value = int(max(0, min(max_t, value)))
        if not step_values or step_values[-1] != value:
            step_values.append(value)
    if step_values[-1] != 0:
        step_values.append(0)

    residual_self_condition = None
    mode_self_condition = None
    final_out: dict[str, torch.Tensor] | None = None
    final_posterior: torch.Tensor | None = None
    source_posterior: torch.Tensor | None = None
    last_reveal_prob = torch.zeros((shape[0],), device=device, dtype=dtype)
    for idx, t_value in enumerate(step_values):
        t = torch.full((shape[0],), t_value, device=device, dtype=torch.long)
        out = base.denoise_ts_state(
            condition,
            memory=memory,
            t_t=xt,
            t=t,
            self_condition=residual_self_condition,
            reaction_mode_state=mode_state,
            reaction_mode_self_condition=mode_self_condition,
        )
        final_out = out
        pred_x0 = symmetrize_zero_diagonal(out["diffusion_x0_hat"])
        pred_x0 = pred_x0 * pair_mask.to(dtype=pred_x0.dtype)
        posterior = out["reaction_mode_posterior"]
        if source_posterior is None:
            source_posterior = posterior.detach()
        final_posterior = posterior
        if idx == len(step_values) - 1:
            break

        prev_t_value = int(step_values[idx + 1])
        prev_t = torch.full((shape[0],), prev_t_value, device=device, dtype=torch.long)
        mode_state, last_reveal_prob = _reverse_reveal_rmcd_per_sample(
            base.scheduler,
            mode_state,
            posterior.float(),
            t,
            prev_t,
            atom_mask=atom_mask,
            valid_mask=valid_mode_mask,
            generators=generators,
        )
        residual_self_condition = pred_x0.detach()
        mode_self_condition = posterior.detach()
        view = (shape[0],) + (1,) * (xt.ndim - 1)
        alpha_bar_prev = base.scheduler.alpha_bar(prev_t).to(dtype=xt.dtype)
        xt = (
            alpha_bar_prev.sqrt().view(view) * pred_x0
            + (1.0 - alpha_bar_prev).sqrt().view(view) * out["eps_hat_T"]
        )
        xt = symmetrize_zero_diagonal(xt) * pair_mask.to(dtype=xt.dtype)

    if final_out is None or final_posterior is None or source_posterior is None:
        raise RuntimeError("RMCD joint sampler executed no denoising steps")
    if bool(((mode_state == int(base.reaction_mode_mask_index)) & valid_mode_mask).any().item()):
        raise RuntimeError("RMCD reverse process reached t=0 with unrevealed MASK states")

    pred_distance = final_out["T_hat_0"].clamp(float(clip_min), float(clip_max))
    pred_distance = symmetrize_zero_diagonal(pred_distance) * pair_mask.to(dtype=pred_distance.dtype)
    pred_xyz = None
    if getattr(base, "coord_residual_head", None) is not None and "R_TS_final" in final_out and "R_xyz" in condition:
        coord_delta = base.coord_residual_head(final_out["R_TS_final"])
        pred_xyz = condition["R_xyz"].to(device=device, dtype=coord_delta.dtype) + (
            float(getattr(base, "coord_residual_scale_A", 1.0)) * coord_delta
        )
    return {
        "distance": pred_distance,
        "reaction_mode_actions": mode_state,
        "reaction_mode_posterior": final_posterior,
        "source_reaction_mode_posterior": source_posterior,
        "coord_head": pred_xyz,
        "nfe": torch.tensor(float(len(step_values)), device=device, dtype=dtype),
        "last_reveal_probability": last_reveal_prob.to(dtype=dtype),
        "sample_seeds": torch.tensor(
            resolved_sample_seeds,
            device=device,
            dtype=torch.long,
        ),
    }


@torch.no_grad()
def prepare_static_reaction_context(
    model: ZymProModel,
    batch: dict[str, Any],
    *,
    device: torch.device,
) -> dict[str, Any]:
    """Compute the product-free static E+R context exactly once per batch."""
    if not bool(getattr(model, "use_static_reaction_latent", False)):
        raise ValueError(
            "prepare_static_reaction_context requires "
            "model.use_static_reaction_latent=true"
        )
    condition = rmcd_inference_condition(batch)
    if "R_bond_type_matrix" not in condition:
        raise KeyError(
            "static reaction inference requires reactant bond features"
        )
    model.eval()
    feature_batch = model.reactant_feature_batch(condition)
    memory = model.memory(feature_batch)
    reaction_prediction = model.predict_static_reaction(
        memory=memory,
        reactant_bonds=condition["R_bond_type_matrix"],
    )
    if int(reaction_prediction["forward_count"].item()) != 1:
        raise RuntimeError(
            "ReactionAttention must run exactly once while preparing an E+R batch"
        )
    if int(reaction_prediction["bond_diffusion_nfe"].item()) != 0:
        raise RuntimeError("static clean-bond prediction must have diffusion NFE=0")
    return {
        "memory": memory,
        "reaction_prediction": reaction_prediction,
        "batch_size": int(condition["D_R"].shape[0]),
        "device": str(device),
    }


def path_corrector_sampling_payload_for_row(
    payload: dict[str, torch.Tensor],
    *,
    row_index: int,
    batch_size: int,
) -> dict[str, float | int]:
    """Convert one batched candidate payload into JSON-safe row metrics."""

    result: dict[str, float | int] = {}
    for key in PATH_CORRECTOR_SAMPLING_PAYLOAD_KEYS:
        value = payload.get(key)
        if not torch.is_tensor(value):
            raise KeyError(f"corrector sampling payload is missing {key}")
        detached = value.detach().float().cpu()
        if detached.ndim == 0:
            scalar = float(detached.item())
        else:
            if int(detached.shape[0]) != int(batch_size):
                raise ValueError(
                    "corrector sampling diagnostic batch mismatch: "
                    f"key={key} expected={batch_size} got={detached.shape[0]}"
                )
            scalar = float(detached[int(row_index)].mean().item())
        result[key] = (
            int(round(scalar))
            if key in PATH_CORRECTOR_INTEGER_DIAGNOSTIC_KEYS
            else scalar
        )
    return result


@torch.no_grad()
def sample_ts_distances(
    model: ZymProModel,
    batch: dict[str, Any],
    *,
    device: torch.device,
    ddim_steps: int,
    seed: int,
    clip_min: float,
    clip_max: float,
    initial_noise_scale: float | None = None,
    flow_steps: int | None = None,
    flow_solver: str = "heun",
    return_coord_head: bool = False,
    return_sampling_payload: bool = False,
    prepared_static_context: dict[str, Any] | None = None,
) -> (
    torch.Tensor
    | tuple[torch.Tensor, torch.Tensor | None]
    | dict[str, Any]
):
    base = model
    if bool(getattr(base, "use_reaction_mode_diffusion", False)):
        if return_sampling_payload:
            raise ValueError(
                "return_sampling_payload is reserved for the one-shot bond path"
            )
        joint = sample_ts_joint(
            base,
            batch,
            device=device,
            ddim_steps=ddim_steps,
            seed=seed,
            clip_min=clip_min,
            clip_max=clip_max,
            initial_noise_scale=initial_noise_scale,
        )
        distance = joint["distance"]
        if not isinstance(distance, torch.Tensor):
            raise RuntimeError("RMCD joint sampler did not return a distance tensor")
        if return_coord_head:
            coord_head = joint["coord_head"]
            return distance, coord_head if isinstance(coord_head, torch.Tensor) else None
        return distance
    base.eval()
    base.scheduler.to(device)
    use_static_reaction = bool(
        getattr(base, "use_static_reaction_latent", False)
    )
    use_one_shot_bond = bool(
        getattr(base, "use_one_shot_bond_attention", False)
    ) or use_static_reaction
    # The one-shot path receives a hard enzyme/reactant whitelist. Targets may
    # remain in the caller's batch for post-hoc scoring, but cannot reach memory,
    # the bond predictor, or any geometry denoising step.
    condition = rmcd_inference_condition(batch) if use_one_shot_bond else batch
    if prepared_static_context is not None and not use_static_reaction:
        raise ValueError(
            "prepared_static_context is only valid for the static reaction-latent path"
        )
    if use_static_reaction and prepared_static_context is None:
        prepared_static_context = prepare_static_reaction_context(
            base,
            batch,
            device=device,
        )
    if prepared_static_context is None:
        feature_batch = base.reactant_feature_batch(condition)
        memory = base.memory(feature_batch)
    else:
        if int(prepared_static_context.get("batch_size", -1)) != int(
            condition["D_R"].shape[0]
        ):
            raise ValueError(
                "prepared static reaction context batch size does not match "
                "the candidate batch"
            )
        memory = prepared_static_context["memory"]
    bond_probability = None
    bond_prediction: dict[str, torch.Tensor] | None = None
    reaction_latent = None
    if use_static_reaction:
        if prepared_static_context is None:
            raise RuntimeError("static reaction context preparation failed")
        bond_prediction = prepared_static_context["reaction_prediction"]
        reaction_latent = bond_prediction["reaction_latent"]
    elif use_one_shot_bond:
        if "R_bond_type_matrix" not in condition:
            raise KeyError(
                "one-shot TS inference requires reactant bond features"
            )
        bond_prediction = base.predict_one_shot_bonds(
            memory=memory,
            reactant_bonds=condition["R_bond_type_matrix"],
        )
        bond_probability = bond_prediction["probability"].detach()
        if int(bond_prediction["forward_count"].item()) != 1:
            raise RuntimeError("one-shot bond predictor must run exactly once")
        if int(bond_prediction["bond_diffusion_nfe"].item()) != 0:
            raise RuntimeError("one-shot bond inference must have bond diffusion NFE=0")
    denoiser_reaction_kwargs: dict[str, torch.Tensor] = {}
    if bond_probability is not None:
        denoiser_reaction_kwargs["bond_probability"] = bond_probability
    if reaction_latent is not None:
        denoiser_reaction_kwargs["reaction_latent"] = reaction_latent
    atom_mask = memory["R_atom_mask"]
    pair_mask = atom_mask[:, :, None].bool() & atom_mask[:, None, :].bool()
    shape = tuple(condition["D_R"].shape)
    sample_dtype = condition["D_R"].dtype
    use_path_corrector = bool(
        getattr(base, "use_path_barrier_corrector", False)
    )
    geometry_chain_timesteps: list[torch.Tensor] = []
    path_corrector_chain_outputs: list[dict[str, torch.Tensor]] = []
    # The locked DDIM sampler does not perform a separate self-conditioning
    # denoiser prepass: each step consumes the previous step's corrected x0.
    # Keep a distinct bucket so a future sampler cannot silently fold such a
    # prepass into the formal reverse-chain NFE.
    path_corrector_self_condition_prepass_outputs: list[
        dict[str, torch.Tensor]
    ] = []

    def record_geometry_chain_call(
        output: dict[str, torch.Tensor],
        timestep: torch.Tensor,
    ) -> None:
        geometry_chain_timesteps.append(timestep.detach())
        if not use_path_corrector:
            return
        required_keys = {
            "path_corrector_nfe",
            "path_corrector_gamma",
            "path_corrector_gate",
            *PATH_CORRECTOR_PER_SAMPLE_DIAGNOSTIC_KEYS,
        }
        missing = sorted(required_keys.difference(output))
        if missing:
            raise RuntimeError(
                "path corrector is enabled but a geometry call omitted its "
                f"sampling diagnostics: {missing}"
            )
        path_corrector_chain_outputs.append(
            {key: output[key] for key in required_keys}
        )

    def package_result(
        distance: torch.Tensor,
        coord_head: torch.Tensor | None,
        final_out: dict[str, torch.Tensor] | None,
        *,
        geometry_nfe: int,
    ) -> (
        torch.Tensor
        | tuple[torch.Tensor, torch.Tensor | None]
        | dict[str, Any]
    ):
        actual_geometry_chain_nfe = len(geometry_chain_timesteps)
        if actual_geometry_chain_nfe != int(geometry_nfe):
            raise RuntimeError(
                "reported geometry NFE does not match actual denoiser calls: "
                f"reported={geometry_nfe} actual={actual_geometry_chain_nfe}"
            )
        if not return_sampling_payload:
            return (distance, coord_head) if return_coord_head else distance
        if bond_prediction is None:
            raise RuntimeError(
                "one-shot sampling payload requested without a one-shot bond prediction"
            )
        memory_diagnostics = dict(
            getattr(base.memory, "last_cross_pair_diagnostics", {}) or {}
        )
        geometry_diagnostics = {
            key: final_out[key]
            for key in (
                "reaction_latent_z_norm",
                "reaction_latent_layer_gates",
                "reaction_latent_layer_gammas",
                "reaction_latent_projected_norms",
                "reaction_latent_reaction_norms",
                "reaction_latent_base_norms",
                "reaction_latent_reaction_base_ratios",
                "gamma_bond",
                "bond_guidance_raw_norm",
                "bond_guidance_norm",
                "geometry_pair_state_norm",
                "bond_guidance_geometry_ratio",
            )
            if final_out is not None and key in final_out
        }
        corrector_diagnostics: dict[str, torch.Tensor] = {}
        if use_path_corrector:
            corrector_diagnostics = aggregate_path_corrector_sampling_chain(
                path_corrector_chain_outputs,
                geometry_chain_timesteps,
                geometry_chain_nfe=int(geometry_nfe),
                self_condition_prepass_outputs=(
                    path_corrector_self_condition_prepass_outputs
                ),
            )
        return {
            "distance": distance,
            "coord_head": coord_head,
            "geometry_nfe": distance.new_tensor(float(geometry_nfe)),
            "geometry_self_condition_prepass_nfe": distance.new_zeros(()),
            "bond_forward_count": bond_prediction["forward_count"],
            "reaction_attention_forward_count_per_er": (
                bond_prediction.get(
                    "reaction_attention_forward_count",
                    bond_prediction["forward_count"],
                )
                if use_static_reaction
                else distance.new_zeros(())
            ),
            "bond_diffusion_nfe": bond_prediction["bond_diffusion_nfe"],
            "one_shot_bond_logits": bond_prediction["logits"],
            "one_shot_bond_probability": bond_prediction["probability"],
            "one_shot_bond_actions": bond_prediction["probability"].argmax(
                dim=-1
            ),
            "one_shot_bond_valid_mask": bond_prediction["valid_pair_mask"],
            **memory_diagnostics,
            **geometry_diagnostics,
            **corrector_diagnostics,
        }

    if getattr(base, "use_ts_flow_matching", False):
        if initial_noise_scale is not None and float(initial_noise_scale) != 0.0:
            raise ValueError("Conditional Flow Matching must start from exactly zero residual")
        solver = str(flow_solver or "heun").lower()
        if solver not in {"euler", "heun"}:
            raise ValueError(f"unsupported TS flow solver: {flow_solver}")
        integration_steps = max(1, int(flow_steps if flow_steps is not None else ddim_steps))
        max_t = int(base.scheduler.num_timesteps) - 1
        time_values = np.linspace(0, max_t, integration_steps + 1).round().astype(np.int64).tolist()
        xt = torch.zeros(shape, device=device, dtype=sample_dtype)
        final_out: dict[str, torch.Tensor] | None = None
        for idx in range(integration_steps):
            t_value = int(time_values[idx])
            next_t_value = int(time_values[idx + 1])
            t = torch.full((shape[0],), t_value, device=device, dtype=torch.long)
            out = base.denoise_ts_state(
                condition,
                memory=memory,
                t_t=xt,
                t=t,
                self_condition=None,
                **denoiser_reaction_kwargs,
            )
            record_geometry_chain_call(out, t)
            velocity = symmetrize_zero_diagonal(out["flow_velocity_hat"]) * pair_mask.to(xt.dtype)
            ds = float(next_t_value - t_value) / float(max(max_t, 1))
            if solver == "euler":
                xt = xt + ds * velocity
                final_out = out
            else:
                predictor = symmetrize_zero_diagonal(xt + ds * velocity) * pair_mask.to(xt.dtype)
                next_t = torch.full((shape[0],), next_t_value, device=device, dtype=torch.long)
                next_out = base.denoise_ts_state(
                    condition,
                    memory=memory,
                    t_t=predictor,
                    t=next_t,
                    self_condition=None,
                    **denoiser_reaction_kwargs,
                )
                record_geometry_chain_call(next_out, next_t)
                next_velocity = symmetrize_zero_diagonal(next_out["flow_velocity_hat"]) * pair_mask.to(xt.dtype)
                xt = xt + 0.5 * ds * (velocity + next_velocity)
                final_out = next_out
            xt = symmetrize_zero_diagonal(xt) * pair_mask.to(xt.dtype)
        pred_distance = condition["D_R"].to(device=device, dtype=xt.dtype) + float(base.residual_scale_norm) * xt
        pred_distance = pred_distance.clamp(float(clip_min), float(clip_max))
        pred_distance = symmetrize_zero_diagonal(pred_distance) * pair_mask.to(pred_distance.dtype)
        if return_coord_head:
            pred_xyz = None
            if (
                final_out is not None
                and getattr(base, "coord_residual_head", None) is not None
                and "R_TS_final" in final_out
                and "R_xyz" in condition
            ):
                coord_delta = base.coord_residual_head(final_out["R_TS_final"])
                pred_xyz = condition["R_xyz"].to(device=device, dtype=coord_delta.dtype) + (
                    float(getattr(base, "coord_residual_scale_A", 1.0)) * coord_delta
                )
        else:
            pred_xyz = None
        geometry_nfe = integration_steps * (2 if solver == "heun" else 1)
        return package_result(
            pred_distance,
            pred_xyz,
            final_out,
            geometry_nfe=geometry_nfe,
        )
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    if getattr(base, "use_zero_gap_ts_process", False):
        scale = 0.0 if initial_noise_scale is None else float(initial_noise_scale)
        if scale > 0.0:
            xt = sample_symmetric_noise(shape, device=device, dtype=sample_dtype, generator=gen) * scale
        else:
            xt = torch.zeros(shape, device=device, dtype=sample_dtype)
    else:
        scale = 1.0 if initial_noise_scale is None else float(initial_noise_scale)
        xt = sample_symmetric_noise(shape, device=device, dtype=sample_dtype, generator=gen) * scale
    xt = symmetrize_zero_diagonal(xt) * pair_mask.to(xt.dtype)
    max_t = int(base.scheduler.num_timesteps) - 1
    step_values = np.linspace(max_t, 0, int(ddim_steps)).round().astype(np.int64).tolist()
    deduped: list[int] = []
    for value in step_values:
        ivalue = int(max(0, min(max_t, value)))
        if not deduped or deduped[-1] != ivalue:
            deduped.append(ivalue)
    if deduped[-1] != 0:
        deduped.append(0)
    pred_x0 = xt
    pred_distance = xt
    self_condition = None
    final_out: dict[str, torch.Tensor] | None = None
    for idx, t_value in enumerate(deduped):
        t = torch.full((shape[0],), t_value, device=device, dtype=torch.long)
        out = base.denoise_ts_state(
            condition,
            memory=memory,
            t_t=xt,
            t=t,
            self_condition=self_condition,
            **denoiser_reaction_kwargs,
        )
        record_geometry_chain_call(out, t)
        final_out = out
        pred_x0 = out["diffusion_x0_hat"]
        if getattr(base, "predict_type", "epsilon") == "epsilon":
            pred_x0 = pred_x0.clamp(float(clip_min), float(clip_max))
        pred_x0 = symmetrize_zero_diagonal(pred_x0) * pair_mask.to(pred_x0.dtype)
        pred_distance = out["T_hat_0"].clamp(float(clip_min), float(clip_max))
        pred_distance = symmetrize_zero_diagonal(pred_distance) * pair_mask.to(pred_distance.dtype)
        if idx == len(deduped) - 1:
            break
        self_condition = pred_x0.detach() if getattr(base, "use_self_conditioning", False) else None
        prev_t = deduped[idx + 1]
        view = (shape[0],) + (1,) * (xt.ndim - 1)
        prev_t_tensor = torch.full((shape[0],), prev_t, device=device, dtype=torch.long)
        if getattr(base, "use_zero_gap_ts_process", False):
            frac_prev = base.ts_gap_clean_fraction(prev_t_tensor).to(device=device, dtype=xt.dtype)
            xt = frac_prev.view(view) * pred_x0
        else:
            ab_prev = base.scheduler.alpha_bar(prev_t_tensor).to(dtype=xt.dtype)
            xt = ab_prev.sqrt().view(view) * pred_x0 + (1.0 - ab_prev).sqrt().view(view) * out["eps_hat_T"]
        xt = symmetrize_zero_diagonal(xt) * pair_mask.to(xt.dtype)
    if return_coord_head:
        pred_xyz = None
        if (
            final_out is not None
            and getattr(base, "coord_residual_head", None) is not None
            and "R_TS_final" in final_out
            and "R_xyz" in condition
        ):
            coord_delta = base.coord_residual_head(final_out["R_TS_final"])
            pred_xyz = condition["R_xyz"].to(device=device, dtype=coord_delta.dtype) + (
                float(getattr(base, "coord_residual_scale_A", 1.0)) * coord_delta
            )
    else:
        pred_xyz = None
    return package_result(
        pred_distance,
        pred_xyz,
        final_out,
        geometry_nfe=len(deduped),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Held-out inference RMSD eval for ZymPro Stage 1 TS distance DDPM.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-examples", type=int, default=256)
    parser.add_argument("--shuffle-subset", action="store_true")
    parser.add_argument("--allowed-validation-tiers", default=None)
    parser.add_argument("--exclude-validation-tiers", default=None)
    parser.add_argument("--seed", type=int, default=20260529)
    parser.add_argument("--enzyme-ablation", choices=["normal", "zero", "shuffle"], default="normal")
    parser.add_argument(
        "--enzyme-ablation-shuffle-dre",
        action="store_true",
        help="Also shuffle D_RE during enzyme shuffle ablation; off by default to isolate E_res/E_pair features.",
    )
    parser.add_argument(
        "--drop-cross-geometry",
        action="store_true",
        help=(
            "Explicitly force D_RE to zero before inference. Configured "
            "ts_drop_cross_geometry/ts_ec_negatives controls are inherited "
            "only when the corresponding EC-negative split wrapper is active."
        ),
    )
    parser.add_argument(
        "--force-full-enzyme-mask",
        action="store_true",
        help=(
            "Explicitly use all non-padded enzyme residues instead of the "
            "site-only E_pocket_mask. The ts_ec_negatives setting is inherited "
            "only when that split's EC-negative wrapper is active."
        ),
    )
    parser.add_argument("--ddim-steps", type=int, default=50)
    parser.add_argument(
        "--flow-steps",
        type=int,
        default=None,
        help="ODE integration steps for Conditional Flow Matching; defaults to --ddim-steps for compatibility.",
    )
    parser.add_argument("--flow-solver", choices=["euler", "heun"], default="heun")
    parser.add_argument("--num-candidates", type=int, default=1)
    parser.add_argument(
        "--initial-noise-scale",
        type=float,
        default=None,
        help="Optional initial sampling noise scale. Default preserves the model process: zero for zero-gap, one for DDPM.",
    )
    parser.add_argument("--mean-distance-A", type=float, default=None)
    parser.add_argument("--mean-baseline-max-examples", type=int, default=4096)
    parser.add_argument("--project-mds-distances", action="store_true")
    parser.add_argument("--distance-projection", choices=["none", "mds", "edm", "rank3"], default="none")
    parser.add_argument("--projection-blend", type=float, default=1.0)
    parser.add_argument("--coord-recovery", choices=["mds", "reactant_refine", "coord_head"], default="mds")
    parser.add_argument("--refine-steps", type=int, default=150)
    parser.add_argument("--refine-lr", type=float, default=0.03)
    parser.add_argument("--rerank-local-cutoff-A", type=float, default=2.4)
    parser.add_argument("--score-candidates", action="store_true")
    parser.add_argument("--score-timesteps", default="25,75,150")
    parser.add_argument("--score-repeats", type=int, default=2)
    parser.add_argument("--score-aggregation", choices=["mean", "logsumexp"], default="mean")
    parser.add_argument("--score-temperature", type=float, default=1.0)
    parser.add_argument("--score-rec-weight", type=float, default=1.0)
    parser.add_argument("--score-delta-weight", type=float, default=1.0)
    parser.add_argument("--score-lddt-weight", type=float, default=1.0)
    parser.add_argument("--score-ddpm-weight", type=float, default=0.05)
    parser.add_argument("--score-quality-weight", type=float, default=0.0)
    parser.add_argument("--score-lddt-cutoff-A", type=float, default=15.0)
    parser.add_argument("--ts-cluster-threshold-A", type=float, default=0.75)
    parser.add_argument("--include-reference-candidates", action="store_true")
    parser.add_argument(
        "--selector",
        choices=["geometry", "confidence", "quality", "combined", "quality_combined", "meta"],
        default="geometry",
    )
    parser.add_argument("--selector-geometry-weight", type=float, default=1.0)
    parser.add_argument("--selector-confidence-weight", type=float, default=1.0)
    parser.add_argument("--selector-quality-weight", type=float, default=0.0)
    parser.add_argument("--selector-quality-flatness-epsilon", type=float, default=0.0)
    parser.add_argument("--selector-quality-use-logit", action="store_true")
    parser.add_argument("--selector-meta-path", type=Path, default=None)
    parser.add_argument("--score-product-candidates", action="store_true")
    parser.add_argument("--product-atom-weight", type=float, default=1.0)
    parser.add_argument("--product-distance-weight", type=float, default=1.0)
    parser.add_argument("--product-pair-state-weight", type=float, default=1.0)
    parser.add_argument("--product-ts-guidance-weight", type=float, default=0.0)
    parser.add_argument("--product-bond-config", type=Path, default=None)
    parser.add_argument(
        "--product-bond-feature-config",
        type=Path,
        default=None,
        help="Optional dataset/feature config for product-bond model. When set, product logits are computed on a separate batch matched by work_id.",
    )
    parser.add_argument("--product-bond-checkpoint", type=Path, default=None)
    parser.add_argument("--selector-bond-consistency-weight", type=float, default=0.0)
    parser.add_argument("--bond-consistency-formed-max-A", type=float, default=2.4)
    parser.add_argument("--bond-consistency-broken-min-A", type=float, default=1.8)
    parser.add_argument("--bond-consistency-order-max-A", type=float, default=2.4)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default="unizyme-zympro-stage1")
    parser.add_argument("--wandb-run-id", default=None)
    parser.add_argument("--distributed", action="store_true", help="Shard standalone eval across torchrun ranks.")
    parser.add_argument("--dist-backend", choices=["auto", "nccl", "gloo"], default="auto")
    args = parser.parse_args()
    distributed, rank, local_rank, world_size = init_distributed_eval(args)

    cfg = load_config(args.config)
    data_cfg = dict(cfg["data"])
    allowed_tiers = parse_csv_list(args.allowed_validation_tiers)
    excluded_tiers = parse_csv_list(args.exclude_validation_tiers)
    train_cfg = cfg.get("train", {})
    model_cfg = dict(cfg.get("model", {}))
    if "distance_scale_A" not in model_cfg:
        model_cfg["distance_scale_A"] = float(data_cfg.get("distance_scale", 10.0))
    if "residual_target_scale_A" not in model_cfg and "residual_target_scale_A" in data_cfg:
        model_cfg["residual_target_scale_A"] = float(data_cfg["residual_target_scale_A"])
    configured_rmcd = bool(model_cfg.get("use_reaction_mode_diffusion", False))
    if configured_rmcd:
        validate_rmcd_locked_evaluation(args, train_cfg)
    ts_drop_cross_geometry = bool(model_cfg.pop("ts_drop_cross_geometry", False))
    ts_ec_cfg = cfg.get("ts_ec_negatives", {}) or {}
    drop_cross_geometry, force_full_enzyme_mask = resolve_standalone_ts_input_controls(
        split=str(args.split),
        explicit_drop_cross_geometry=bool(args.drop_cross_geometry),
        explicit_force_full_enzyme_mask=bool(args.force_full_enzyme_mask),
        model_drop_cross_geometry=ts_drop_cross_geometry,
        ts_ec_cfg=dict(ts_ec_cfg),
    )
    if configured_rmcd and (drop_cross_geometry or force_full_enzyme_mask):
        raise ValueError(
            "RMCD locked evaluation requires the normal enzyme-reactant input "
            "view; implicit TS EC-negative input controls are forbidden"
        )
    # Mixed-training controls are consumed by train_ts when building RatioMixedDataset.
    # Standalone inference eval always uses the base enzyme TS dataset.
    for train_only_key in ("extra_train_datasets", "base_train_weight", "mixed_train_epoch_size"):
        data_cfg.pop(train_only_key, None)
    distance_scale = float(data_cfg.get("distance_scale", 10.0))
    max_ts_distance = float(data_cfg.get("max_ts_distance", 40.0) or 40.0)

    dataset = Q15Stage1Dataset(**data_cfg)
    splits_path = args.run_dir / "splits.json"
    if splits_path.exists():
        split_payload = json.loads(splits_path.read_text(encoding="utf-8"))
        indices = [int(x) for x in split_payload[args.split]["indices"]]
        train_indices = [int(x) for x in split_payload.get("train", {}).get("indices", [])]
    else:
        splits = split_indices(len(dataset), cfg, int(cfg.get("seed", 17)))
        indices = splits[args.split]
        train_indices = splits["train"]
    if allowed_tiers or excluded_tiers:
        allowed_set = set(allowed_tiers)
        excluded_set = set(excluded_tiers)

        def tier_allowed(idx: int) -> bool:
            record = dataset.records[int(idx)]
            tier = str(record.get("ts_validation_tier", record.get("validation_tier", "missing"))).strip() or "missing"
            return (not allowed_set or tier in allowed_set) and tier not in excluded_set

        indices = [idx for idx in indices if tier_allowed(int(idx))]
    mean_distance_A = (
        float(args.mean_distance_A)
        if args.mean_distance_A is not None
        else compute_mean_distance_A(dataset, train_indices, int(args.mean_baseline_max_examples))
    )
    selected = select_indices(indices, int(args.max_examples), int(args.seed), bool(args.shuffle_subset))
    rank_selected = selected[rank::world_size] if distributed else selected
    subset = Subset(dataset, rank_selected)
    loader = DataLoader(
        subset,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=args.device != "cpu",
        persistent_workers=int(args.num_workers) > 0,
        collate_fn=q15_stage1_collate,
        drop_last=False,
    )
    dim_indices = rank_selected if rank_selected else selected[:1]
    dim_loader = DataLoader(
        Subset(dataset, dim_indices),
        batch_size=min(max(1, int(args.batch_size)), max(1, len(dim_indices))),
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        collate_fn=q15_stage1_collate,
        drop_last=False,
    )
    first_batch = next(iter(dim_loader))
    dims = infer_dims(first_batch)
    device = resolve_device(str(args.device), distributed, local_rank)
    model = ZymProModel(**dims, **model_cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    use_rmcd = bool(getattr(model, "use_reaction_mode_diffusion", False))
    use_static_reaction = bool(
        getattr(model, "use_static_reaction_latent", False)
    )
    use_path_corrector = bool(
        getattr(model, "use_path_barrier_corrector", False)
    )
    use_one_shot_bond = bool(
        getattr(model, "use_one_shot_bond_attention", False)
    ) or use_static_reaction
    if use_rmcd or use_one_shot_bond:
        validate_rmcd_locked_evaluation(args, train_cfg)
    is_flow_matching = bool(getattr(model, "use_ts_flow_matching", False))
    if is_flow_matching and args.initial_noise_scale is not None and float(args.initial_noise_scale) != 0.0:
        raise ValueError("Conditional Flow Matching evaluation requires --initial-noise-scale 0")
    product_bond_model: ZymProModel | None = None
    product_bond_dataset: Q15Stage1Dataset | None = None
    product_bond_index_by_work_id: dict[int, int] | None = None
    product_bond_ts_guide_source = "none"
    product_bond_ts_guide_mode: str | None = None
    product_bond_ts_guide_oracle_prob = 0.0
    if args.product_bond_checkpoint is not None:
        product_cfg_path = args.product_bond_config or args.config
        product_cfg = load_config(product_cfg_path)
        product_section = dict(product_cfg.get("product", {}))
        product_bond_ts_guide_source = str(product_section.get("ts_guide_source", "none") or "none")
        product_bond_ts_guide_mode = str(product_section.get("ts_guide_mode", "static_pair_bias") or "static_pair_bias")
        product_bond_ts_guide_oracle_prob = float(product_section.get("ts_guide_oracle_prob", 0.0) or 0.0)
        product_feature_cfg = (
            load_config(args.product_bond_feature_config)
            if args.product_bond_feature_config is not None
            else product_cfg
        )
        product_data_cfg, product_model_cfg = product_bond_eval_cfgs(product_cfg, product_feature_cfg, data_cfg)
        product_dims = dims
        if args.product_bond_feature_config is not None:
            product_bond_dataset = Q15Stage1Dataset(**product_data_cfg)
            product_bond_index_by_work_id = {
                int(record["work_id"]): idx for idx, record in enumerate(product_bond_dataset.records)
            }
            first_product_idx = None
            for idx in selected:
                work_id = int(dataset.records[int(idx)]["work_id"])
                if work_id in product_bond_index_by_work_id:
                    first_product_idx = product_bond_index_by_work_id[work_id]
                    break
            if first_product_idx is None:
                raise RuntimeError("product-bond feature dataset has no work_id overlap with selected eval subset")
            product_dim_batch = q15_stage1_collate([product_bond_dataset[int(first_product_idx)]])
            product_dims = infer_dims(product_dim_batch)
        product_bond_model = ZymProModel(**product_dims, **product_model_cfg).to(device)
        product_ckpt = torch.load(args.product_bond_checkpoint, map_location="cpu")
        missing, unexpected, skipped_shape = load_state_dict_skip_shape_mismatch(
            product_bond_model, product_ckpt["model"]
        )
        if rank == 0:
            print(
                "loaded product bond checkpoint "
                f"{args.product_bond_checkpoint}; missing={len(missing)} "
                f"unexpected={len(unexpected)} skipped_shape={len(skipped_shape)}",
                flush=True,
            )
            if skipped_shape:
                preview = ", ".join(
                    f"{key}:{src}->{dst}" for key, src, dst in skipped_shape[:8]
                )
                print(f"skipped product bond checkpoint shape mismatches: {preview}", flush=True)
        product_bond_model.eval()
    selector_meta = load_selector_meta(args.selector_meta_path) if args.selector_meta_path is not None else None
    if str(args.selector).lower() == "meta" and selector_meta is None:
        raise ValueError("--selector meta requires --selector-meta-path")

    sampler_label = (
        f"flow{int(args.flow_steps if args.flow_steps is not None else args.ddim_steps)}_{args.flow_solver}"
        if is_flow_matching
        else f"ddim{args.ddim_steps}"
    )
    out_dir = args.output_dir or (args.run_dir / f"inference_eval_{args.split}_best_{sampler_label}_n{len(selected)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    rank_suffix = f".rank{rank:04d}" if distributed else ""
    rows_path = out_dir / f"per_example{rank_suffix}.jsonl"
    confidence_path = out_dir / f"candidate_confidence{rank_suffix}.jsonl"
    rows: list[dict[str, Any]] = []
    rmcd_mode_posterior_metrics = (
        RMCDModeMetricAccumulator(edit_threshold=0.5) if use_rmcd else None
    )
    rmcd_mode_sample_metrics = (
        RMCDModeMetricAccumulator(edit_threshold=0.5) if use_rmcd else None
    )
    one_shot_bond_metrics = (
        RMCDModeMetricAccumulator(edit_threshold=0.5)
        if use_one_shot_bond
        else None
    )
    one_shot_chemical_counts: dict[str, Any] = {
        "attempted_count": 0,
        "valid_count": 0,
        "invalid_count": 0,
        "predicted_edit_count": 0,
        "failure_reasons": {},
    }
    one_shot_sampling_diagnostics: dict[str, list[float]] = {
        "geometry_nfe": [],
        "geometry_self_condition_prepass_nfe": [],
        "bond_forward_count": [],
        "bond_diffusion_nfe": [],
        "gamma_mem": [],
        "gamma_mem_tanh": [],
        "direct_feature_norm": [],
        "axial_residual_norm": [],
        "axial_residual_direct_norm_ratio": [],
        "gamma_bond": [],
        "bond_guidance_raw_norm": [],
        "bond_guidance_norm": [],
        "geometry_pair_state_norm": [],
        "bond_guidance_geometry_ratio": [],
        "reaction_latent_z_norm": [],
        "reaction_latent_layer_gates": [],
        "reaction_latent_layer_gammas": [],
        "reaction_latent_projected_norms": [],
        "reaction_latent_reaction_norms": [],
        "reaction_latent_base_norms": [],
        "reaction_latent_reaction_base_ratios": [],
        **{key: [] for key in PATH_CORRECTOR_SAMPLING_PAYLOAD_KEYS},
    }
    selector_uses_confidence = (
        str(args.selector).lower() in {"confidence", "quality", "combined", "quality_combined", "meta"}
        or selector_meta is not None
    )
    ts_score_needed = bool(args.score_candidates or selector_uses_confidence)
    if is_flow_matching and ts_score_needed:
        raise ValueError(
            "DDPM candidate-confidence scoring is not defined for Conditional Flow Matching; "
            "use --selector geometry without --score-candidates"
        )
    score_any_candidates = bool(ts_score_needed or args.score_product_candidates)
    confidence_handle = confidence_path.open("w", encoding="utf-8") if score_any_candidates else None
    try:
        with rows_path.open("w", encoding="utf-8") as handle:
            for batch_idx, raw_batch in enumerate(loader):
                batch = to_device(raw_batch, device)
                batch = apply_ts_input_controls(
                    batch,
                    drop_cross_geometry=drop_cross_geometry,
                    force_full_enzyme_mask=force_full_enzyme_mask,
                )
                batch = apply_enzyme_ablation(
                    batch,
                    str(args.enzyme_ablation),
                    seed=int(args.seed) + rank * 10_000_019,
                    batch_idx=batch_idx,
                    shuffle_dre=bool(args.enzyme_ablation_shuffle_dre),
                )
                product_bond_probs_np = None
                if product_bond_model is not None:
                    product_forward_batch = batch
                    if product_bond_dataset is not None and product_bond_index_by_work_id is not None:
                        product_samples = []
                        missing_work_ids = []
                        for work_id in raw_batch["work_id"]:
                            idx = product_bond_index_by_work_id.get(int(work_id))
                            if idx is None:
                                missing_work_ids.append(int(work_id))
                            else:
                                product_samples.append(product_bond_dataset[int(idx)])
                        if missing_work_ids:
                            raise RuntimeError(
                                "product-bond feature dataset is missing work_id(s): "
                                + ",".join(str(x) for x in missing_work_ids[:8])
                            )
                        product_raw_batch = q15_stage1_collate(product_samples)
                        if [int(x) for x in product_raw_batch["work_id"]] != [int(x) for x in raw_batch["work_id"]]:
                            raise RuntimeError("product-bond feature batch work_id order mismatch")
                        product_forward_batch = to_device(product_raw_batch, device)
                    with torch.no_grad():
                        bond_out = product_bond_model.forward_product_bonds(
                            product_forward_batch,
                            ts_guide_source=product_bond_ts_guide_source,
                            ts_guide_mode=product_bond_ts_guide_mode,
                            ts_guide_oracle_prob=product_bond_ts_guide_oracle_prob,
                        )
                        product_bond_probs_np = (
                            torch.softmax(bond_out["product_bond_logits"].float(), dim=-1).detach().cpu().numpy()
                        )
                coord_head_mode = coord_head_recovery_requested(str(args.coord_recovery))
                pred_candidates = []
                pred_candidate_coords: list[np.ndarray | None] = []
                pred_candidate_modes: list[np.ndarray | None] = []
                pred_candidate_mode_posteriors: list[np.ndarray | None] = []
                pred_candidate_nfes: list[int] = []
                pred_candidate_corrector_diagnostics: list[
                    dict[str, torch.Tensor] | None
                ] = []
                pred_candidate_sample_seeds: list[list[int] | None] = []
                candidate_sources: list[str] = []
                one_shot_reference_probability: torch.Tensor | None = None
                one_shot_chemical_valid_batch: list[bool] | None = None
                prepared_static_context: dict[str, Any] | None = None
                reaction_attention_calls_before: int | None = None
                if use_static_reaction:
                    reaction_attention = getattr(
                        model,
                        "reaction_attention",
                        None,
                    )
                    if reaction_attention is None:
                        raise RuntimeError(
                            "static reaction model has no ReactionAttention module"
                        )
                    reaction_attention_calls_before = int(
                        reaction_attention.forward_calls
                    )
                    prepared_static_context = prepare_static_reaction_context(
                        model,
                        batch,
                        device=device,
                    )
                for cand_idx in range(max(1, int(args.num_candidates))):
                    candidate_corrector_diagnostics: (
                        dict[str, torch.Tensor] | None
                    ) = None
                    candidate_sample_seeds = (
                        [
                            stable_rmcd_candidate_seed(
                                int(args.seed),
                                int(work_id),
                                int(cand_idx),
                            )
                            for work_id in raw_batch["work_id"]
                        ]
                        if use_rmcd
                        else None
                    )
                    candidate_seed = (
                        int(candidate_sample_seeds[0])
                        if candidate_sample_seeds
                        else (
                            int(args.seed)
                            + rank * 10_000_019
                            + batch_idx * 1009
                            + cand_idx * 1000003
                        )
                    )
                    if bool(getattr(model, "use_reaction_mode_diffusion", False)):
                        joint = sample_ts_joint(
                            model,
                            batch,
                            device=device,
                            ddim_steps=int(args.ddim_steps),
                            seed=candidate_seed,
                            clip_min=0.0,
                            clip_max=max_ts_distance / distance_scale,
                            initial_noise_scale=args.initial_noise_scale,
                            sample_seeds=candidate_sample_seeds,
                        )
                        pred_d_tensor = joint["distance"]
                        pred_xyz_tensor = joint["coord_head"] if coord_head_mode else None
                        mode_tensor = joint["reaction_mode_actions"]
                        mode_posterior_tensor = joint["source_reaction_mode_posterior"]
                        if not isinstance(pred_d_tensor, torch.Tensor) or not isinstance(mode_tensor, torch.Tensor):
                            raise RuntimeError("RMCD joint sampler returned an invalid candidate payload")
                        actual_nfe = int(round(float(joint["nfe"].detach().cpu().item())))
                        if actual_nfe != int(args.ddim_steps):
                            raise RuntimeError(
                                f"RMCD DDIM NFE mismatch: requested={args.ddim_steps} actual={actual_nfe}"
                            )
                        pred_candidate_nfes.append(actual_nfe)
                        pred_candidate_modes.append(mode_tensor.detach().cpu().numpy())
                        pred_candidate_mode_posteriors.append(
                            mode_posterior_tensor.detach().cpu().numpy()
                            if isinstance(mode_posterior_tensor, torch.Tensor)
                            else None
                        )
                    else:
                        sampled = sample_ts_distances(
                            model,
                            batch,
                            device=device,
                            ddim_steps=int(args.ddim_steps),
                            seed=candidate_seed,
                            clip_min=0.0,
                            clip_max=max_ts_distance / distance_scale,
                            initial_noise_scale=args.initial_noise_scale,
                            flow_steps=args.flow_steps,
                            flow_solver=str(args.flow_solver),
                            return_coord_head=coord_head_mode,
                            return_sampling_payload=use_one_shot_bond,
                            prepared_static_context=prepared_static_context,
                        )
                        if use_one_shot_bond:
                            if not isinstance(sampled, dict):
                                raise RuntimeError(
                                    "one-shot sampler did not return its audited payload"
                                )
                            pred_d_tensor = sampled["distance"]
                            pred_xyz_tensor = (
                                sampled["coord_head"] if coord_head_mode else None
                            )
                            if not isinstance(pred_d_tensor, torch.Tensor):
                                raise RuntimeError(
                                    "one-shot sampler payload has no distance tensor"
                                )
                            forward_count = int(
                                round(
                                    float(
                                        sampled["bond_forward_count"]
                                        .detach()
                                        .cpu()
                                        .item()
                                    )
                                )
                            )
                            bond_nfe = int(
                                round(
                                    float(
                                        sampled["bond_diffusion_nfe"]
                                        .detach()
                                        .cpu()
                                        .item()
                                    )
                                )
                            )
                            geometry_nfe = int(
                                round(
                                    float(
                                        sampled["geometry_nfe"]
                                        .detach()
                                        .cpu()
                                        .item()
                                    )
                                )
                            )
                            geometry_prepass_nfe = int(
                                round(
                                    float(
                                        sampled[
                                            "geometry_self_condition_prepass_nfe"
                                        ]
                                        .detach()
                                        .cpu()
                                        .item()
                                    )
                                )
                            )
                            if forward_count != 1 or bond_nfe != 0:
                                raise RuntimeError(
                                    "locked one-shot sampling invariant failed: "
                                    f"candidate={cand_idx} "
                                    f"forward_count={forward_count} "
                                    f"bond_diffusion_nfe={bond_nfe}"
                                )
                            if geometry_prepass_nfe != 0:
                                raise RuntimeError(
                                    "locked DDIM unexpectedly used a separate "
                                    "self-conditioning geometry prepass: "
                                    f"candidate={cand_idx} "
                                    f"prepass_nfe={geometry_prepass_nfe}"
                                )
                            if bool(
                                getattr(
                                    model,
                                    "use_path_barrier_corrector",
                                    False,
                                )
                            ):
                                candidate_corrector_diagnostics = {
                                    key: sampled[key]
                                    for key in PATH_CORRECTOR_SAMPLING_PAYLOAD_KEYS
                                }
                                corrector_chain_nfe = int(
                                    round(
                                        float(
                                            sampled[
                                                "path_corrector_chain_nfe"
                                            ]
                                            .detach()
                                            .cpu()
                                            .item()
                                        )
                                    )
                                )
                                corrector_prepass_nfe = int(
                                    round(
                                        float(
                                            sampled[
                                                "path_corrector_self_condition_prepass_nfe"
                                            ]
                                            .detach()
                                            .cpu()
                                            .item()
                                        )
                                    )
                                )
                                if corrector_chain_nfe != geometry_nfe:
                                    raise RuntimeError(
                                        "locked corrector chain NFE mismatch: "
                                        f"candidate={cand_idx} "
                                        f"corrector={corrector_chain_nfe} "
                                        f"geometry={geometry_nfe}"
                                    )
                                if corrector_prepass_nfe != 0:
                                    raise RuntimeError(
                                        "locked DDIM unexpectedly used a separate "
                                        "self-conditioning corrector prepass: "
                                        f"candidate={cand_idx} "
                                        f"prepass_nfe={corrector_prepass_nfe}"
                                    )
                            probability = sampled[
                                "one_shot_bond_probability"
                            ].detach()
                            if one_shot_reference_probability is None:
                                one_shot_reference_probability = probability
                                if one_shot_bond_metrics is None:
                                    raise RuntimeError(
                                        "one-shot metric accumulator was not initialized"
                                    )
                                target_actions, target_valid = (
                                    model.build_one_shot_bond_targets(batch)
                                )
                                one_shot_bond_metrics.update(
                                    probability,
                                    target_actions,
                                    target_valid,
                                    prediction_kind="probabilities",
                                    reactant_bonds=batch[
                                        "R_bond_type_matrix"
                                    ],
                                )
                                chemical = one_shot_chemical_validity_counts(
                                    sampled["one_shot_bond_actions"],
                                    sampled["one_shot_bond_valid_mask"],
                                    raw_batch,
                                )
                                one_shot_chemical_valid_batch = [
                                    bool(value)
                                    for value in chemical.pop("per_molecule")
                                ]
                                for count_key in (
                                    "attempted_count",
                                    "valid_count",
                                    "invalid_count",
                                    "predicted_edit_count",
                                ):
                                    one_shot_chemical_counts[count_key] += int(
                                        chemical[count_key]
                                    )
                                failures = one_shot_chemical_counts[
                                    "failure_reasons"
                                ]
                                for reason, count in chemical[
                                    "failure_reasons"
                                ].items():
                                    failures[reason] = failures.get(reason, 0) + int(
                                        count
                                    )
                            else:
                                static_error = (
                                    probability
                                    - one_shot_reference_probability
                                ).abs().amax()
                                if float(static_error.cpu().item()) > 1.0e-7:
                                    raise RuntimeError(
                                        "one-shot bond probability changed across "
                                        f"geometry candidates: max_error={float(static_error.cpu())}"
                                    )
                            for diagnostic_key, values in (
                                one_shot_sampling_diagnostics.items()
                            ):
                                diagnostic_value = sampled.get(diagnostic_key)
                                if torch.is_tensor(diagnostic_value):
                                    values.append(
                                        float(
                                            diagnostic_value.detach()
                                            .float()
                                            .mean()
                                            .cpu()
                                        )
                                    )
                            pred_candidate_nfes.append(geometry_nfe)
                        elif coord_head_mode:
                            pred_d_tensor, pred_xyz_tensor = sampled
                        else:
                            pred_d_tensor = sampled
                            pred_xyz_tensor = None
                        pred_candidate_modes.append(None)
                        pred_candidate_mode_posteriors.append(None)
                        pred_candidate_corrector_diagnostics.append(
                            candidate_corrector_diagnostics
                        )
                        if not use_one_shot_bond:
                            pred_candidate_nfes.append(int(args.ddim_steps))
                    pred_candidate_sample_seeds.append(candidate_sample_seeds)
                    pred_candidates.append(pred_d_tensor.detach().cpu().numpy())
                    pred_candidate_coords.append(
                        pred_xyz_tensor.detach().cpu().numpy() if pred_xyz_tensor is not None else None
                    )
                    candidate_sources.append(f"model_{cand_idx}")
                if use_static_reaction:
                    if reaction_attention_calls_before is None:
                        raise RuntimeError(
                            "static ReactionAttention call counter was not initialized"
                        )
                    reaction_attention_calls_after = int(
                        model.reaction_attention.forward_calls
                    )
                    if (
                        reaction_attention_calls_after
                        - reaction_attention_calls_before
                        != 1
                    ):
                        raise RuntimeError(
                            "ReactionAttention must run once per E+R batch across "
                            "all geometry candidates and denoising steps: "
                            f"before={reaction_attention_calls_before} "
                            f"after={reaction_attention_calls_after}"
                        )
                if use_one_shot_bond and one_shot_chemical_valid_batch is None:
                    raise RuntimeError(
                        "one-shot locked evaluation produced no chemical-validity audit"
                    )
                if args.include_reference_candidates and "D_R" in batch:
                    if bool(getattr(model, "use_reaction_mode_diffusion", False)):
                        raise ValueError(
                            "RMCD locked evaluation forbids Product/reference candidate injection; "
                            "generate every candidate from enzyme+reactants"
                        )
                    pred_candidates.append(batch["D_R"].detach().cpu().numpy())
                    pred_candidate_coords.append(None)
                    pred_candidate_modes.append(None)
                    pred_candidate_mode_posteriors.append(None)
                    pred_candidate_corrector_diagnostics.append(None)
                    candidate_sources.append("reactant_copy")
                    if "D_P" in batch:
                        midpoint = 0.5 * (batch["D_R"].detach().cpu().numpy() + batch["D_P"].detach().cpu().numpy())
                        pred_candidates.append(midpoint)
                        pred_candidate_coords.append(None)
                        pred_candidate_modes.append(None)
                        pred_candidate_mode_posteriors.append(None)
                        pred_candidate_corrector_diagnostics.append(None)
                        candidate_sources.append("midpoint_rp")
                pred_stack = np.stack(pred_candidates, axis=0)
                ts_confidence_batch: list[dict[str, Any]] | None = None
                if ts_score_needed:
                    candidate_mode_tensor = None
                    if bool(getattr(model, "use_reaction_mode_diffusion", False)):
                        if any(mode is None for mode in pred_candidate_modes):
                            raise RuntimeError("RMCD candidate confidence is missing generated reaction modes")
                        candidate_mode_tensor = torch.from_numpy(
                            np.stack([mode for mode in pred_candidate_modes if mode is not None], axis=0)
                        ).to(device=device, dtype=torch.long)
                    ts_confidence_batch = score_ts_candidate_set(
                        model,
                        batch,
                        torch.from_numpy(pred_stack).to(device=device, dtype=batch["D_R"].dtype),
                        candidate_reaction_modes=candidate_mode_tensor,
                        timesteps=parse_int_list(args.score_timesteps, [25, 75, 150]),
                        repeats=int(args.score_repeats),
                        seed=int(args.seed) + rank * 10_000_019 + batch_idx * 1_000_003,
                        distance_scale=distance_scale,
                        aggregation=str(args.score_aggregation),
                        temperature=float(args.score_temperature),
                        rec_weight=float(args.score_rec_weight),
                        delta_weight=float(args.score_delta_weight),
                        lddt_weight=float(args.score_lddt_weight),
                        ddpm_weight=float(args.score_ddpm_weight),
                        quality_weight=float(args.score_quality_weight),
                        lddt_cutoff_A=float(args.score_lddt_cutoff_A),
                        cluster_threshold_A=float(args.ts_cluster_threshold_A),
                    )
                    for ts_score in ts_confidence_batch:
                        for candidate in ts_score.get("ts_candidates", []):
                            cid = int(candidate.get("candidate_id", -1))
                            if 0 <= cid < len(candidate_sources):
                                candidate["candidate_source"] = candidate_sources[cid]
                        for cluster in ts_score.get("ts_clusters", []):
                            cluster["member_sources"] = [
                                candidate_sources[int(member)]
                                for member in cluster.get("members", [])
                                if 0 <= int(member) < len(candidate_sources)
                            ]
                target_norm = batch["D_TS"].detach().cpu().numpy()
                reactant_norm = batch["D_R"].detach().cpu().numpy() if "D_R" in batch else None
                product_norm = batch["D_P"].detach().cpu().numpy() if "D_P" in batch else None
                product_xyz_np = batch["P_xyz"].detach().cpu().numpy() if "P_xyz" in batch else None
                reactant_xyz_np = batch["R_xyz"].detach().cpu().numpy() if "R_xyz" in batch else None
                bond_np = batch["R_bond_type_matrix"].detach().cpu().numpy() if "R_bond_type_matrix" in batch else None
                masks = batch["R_atom_mask"].detach().cpu().numpy().astype(bool)
                valid_geometry_np = (
                    batch["has_valid_ts_geometry"].detach().cpu().numpy().astype(bool)
                    if "has_valid_ts_geometry" in batch
                    else np.ones((masks.shape[0],), dtype=bool)
                )
                rmcd_target_np = None
                rmcd_valid_np = None
                if use_rmcd:
                    rmcd_target_tensor, rmcd_valid_tensor = model.build_reaction_mode_targets(batch)
                    rmcd_target_np = rmcd_target_tensor.detach().cpu().numpy()
                    rmcd_valid_np = rmcd_valid_tensor.detach().cpu().numpy().astype(bool)
                for local_idx, work_id in enumerate(raw_batch["work_id"]):
                    n = int(masks[local_idx].sum())
                    if n <= 1:
                        continue
                    corrector_candidate_diagnostics: list[
                        dict[str, float | int]
                    ] = []
                    corrector_diagnostic_by_candidate: dict[
                        int, dict[str, float | int]
                    ] = {}
                    for candidate_index, diagnostic_payload in enumerate(
                        pred_candidate_corrector_diagnostics
                    ):
                        if diagnostic_payload is None:
                            continue
                        candidate_diagnostic = (
                            path_corrector_sampling_payload_for_row(
                                diagnostic_payload,
                                row_index=local_idx,
                                batch_size=len(raw_batch["work_id"]),
                            )
                        )
                        corrector_diagnostic_by_candidate[candidate_index] = (
                            candidate_diagnostic
                        )
                        corrector_candidate_diagnostics.append(
                            {
                                "candidate_idx": int(candidate_index),
                                "candidate_source": candidate_sources[
                                    candidate_index
                                ],
                                **candidate_diagnostic,
                            }
                        )
                    ts_xyz, geometry_target_available = load_optional_ts_coordinates(
                        data_cfg["ts_feature_dir"],
                        int(work_id),
                        n,
                    )
                    finite_atoms = np.isfinite(ts_xyz).all(axis=1)
                    geometry_scored = bool(
                        valid_geometry_np[local_idx] and geometry_target_available
                    )
                    if geometry_scored:
                        target_d = target_norm[local_idx, :n, :n] * distance_scale
                        target_d = np.clip(
                            0.5 * (target_d + target_d.T),
                            0.0,
                            max_ts_distance,
                        )
                        np.fill_diagonal(target_d, 0.0)
                    else:
                        target_d = np.full((n, n), np.nan, dtype=np.float32)
                    best_idx = 0
                    best_score = float("inf")
                    best_parts: dict[str, float] = {}
                    best_pred_d: np.ndarray | None = None
                    candidate_scores: list[dict[str, Any]] = []
                    candidate_metrics: list[dict[str, float | int]] = []
                    candidate_distances_A: dict[int, np.ndarray] = {}
                    for cand_idx in range(pred_stack.shape[0]):
                        cand_d = pred_stack[cand_idx, local_idx, :n, :n] * distance_scale
                        cand_d = np.clip(0.5 * (cand_d + cand_d.T), 0.0, max_ts_distance)
                        np.fill_diagonal(cand_d, 0.0)
                        candidate_distances_A[int(cand_idx)] = cand_d
                        cand_eval = (
                            distance_eval_row("", cand_d, target_d, ts_xyz[:n])
                            if geometry_scored
                            else {
                                "dist_mae_A": float("nan"),
                                "dist_rmse_A": float("nan"),
                                "rmsd_reflect_A": float("nan"),
                                "rmsd_no_reflect_A": float("nan"),
                            }
                        )
                        candidate_source = candidate_sources[cand_idx] if cand_idx < len(candidate_sources) else f"candidate_{cand_idx}"
                        candidate_mode = (
                            pred_candidate_modes[cand_idx][local_idx, :n, :n]
                            if cand_idx < len(pred_candidate_modes)
                            and pred_candidate_modes[cand_idx] is not None
                            else None
                        )
                        reaction_mode_edits: list[list[int]] = []
                        corrector_parts = (
                            corrector_diagnostic_by_candidate.get(
                                int(cand_idx),
                                {},
                            )
                        )
                        if candidate_mode is not None:
                            for atom_i, atom_j in zip(*np.where(np.triu(candidate_mode != 0, k=1))):
                                reaction_mode_edits.append(
                                    [int(atom_i), int(atom_j), int(candidate_mode[atom_i, atom_j])]
                                )
                        candidate_metrics.append(
                            {"candidate_idx": int(cand_idx), "candidate_source": candidate_source, **cand_eval}
                        )
                        score, parts = geometry_rerank_score(
                            cand_d,
                            reactant_d=reactant_norm[local_idx, :n, :n] * distance_scale if reactant_norm is not None else None,
                            bond_matrix=bond_np[local_idx, :n, :n] if bond_np is not None else None,
                            reaction_mode_actions=candidate_mode,
                            local_cutoff_A=float(args.rerank_local_cutoff_A),
                        )
                        if product_bond_probs_np is not None and bond_np is not None:
                            bond_score, bond_parts = product_bond_consistency_score(
                                cand_d,
                                reactant_bonds=bond_np[local_idx, :n, :n],
                                product_bond_probs=product_bond_probs_np[local_idx, :n, :n, :],
                                formed_max_A=float(args.bond_consistency_formed_max_A),
                                broken_min_A=float(args.bond_consistency_broken_min_A),
                                order_change_max_A=float(args.bond_consistency_order_max_A),
                            )
                            parts.update(bond_parts)
                            if float(args.selector_bond_consistency_weight) != 0.0:
                                parts["geometry_score_without_product_bond"] = float(score)
                                score += float(args.selector_bond_consistency_weight) * float(bond_score)
                        candidate_scores.append(
                            {
                                "candidate_idx": int(cand_idx),
                                "candidate_source": candidate_source,
                                "geometry_score": float(score),
                                "score": float(score),
                                "reaction_mode_edits": reaction_mode_edits,
                                **{
                                    f"corrector/{key}": value
                                    for key, value in corrector_parts.items()
                                },
                                **parts,
                                **{f"eval/{k}": float(v) for k, v in cand_eval.items()},
                            }
                        )
                    if candidate_scores:
                        pair_mask = ~np.eye(n, dtype=bool)
                        candidate_ids = [int(item.get("candidate_idx", idx)) for idx, item in enumerate(candidate_scores)]
                        distance_by_id = {
                            int(cid): candidate_distances_A[int(cid)] for cid in candidate_ids if int(cid) in candidate_distances_A
                        }
                        source_by_id = {
                            int(item.get("candidate_idx", idx)): str(item.get("candidate_source", ""))
                            for idx, item in enumerate(candidate_scores)
                        }
                        reactant_id = next(
                            (cid for cid, source in source_by_id.items() if source == "reactant_copy"),
                            None,
                        )
                        midpoint_id = next(
                            (cid for cid, source in source_by_id.items() if source == "midpoint_rp"),
                            None,
                        )

                        def dist_rmse_between(a: np.ndarray, b: np.ndarray) -> float:
                            diff_ab = a[pair_mask] - b[pair_mask]
                            return float(math.sqrt(float(np.mean(diff_ab**2)))) if diff_ab.size else 0.0

                        for item in candidate_scores:
                            cid = int(item.get("candidate_idx", -1))
                            cand_d = distance_by_id.get(cid)
                            if cand_d is None:
                                continue
                            other_values = [
                                dist_rmse_between(cand_d, other_d)
                                for other_id, other_d in distance_by_id.items()
                                if int(other_id) != cid
                            ]
                            model_values = [
                                dist_rmse_between(cand_d, other_d)
                                for other_id, other_d in distance_by_id.items()
                                if int(other_id) != cid and source_by_id.get(int(other_id), "").startswith("model_")
                            ]
                            if other_values:
                                arr = np.asarray(other_values, dtype=np.float64)
                                item["candidate_agreement_rmse_mean_A"] = float(arr.mean())
                                item["candidate_agreement_rmse_median_A"] = float(np.median(arr))
                                item["candidate_agreement_rmse_min_A"] = float(arr.min())
                                item["candidate_agreement_rmse_std_A"] = float(arr.std())
                            if model_values:
                                item["model_agreement_rmse_mean_A"] = float(np.asarray(model_values, dtype=np.float64).mean())
                            if reactant_id is not None and reactant_id in distance_by_id:
                                item["dist_to_reactant_copy_rmse_A"] = dist_rmse_between(
                                    cand_d,
                                    distance_by_id[reactant_id],
                                )
                            if midpoint_id is not None and midpoint_id in distance_by_id:
                                item["dist_to_midpoint_rp_rmse_A"] = dist_rmse_between(cand_d, distance_by_id[midpoint_id])
                    confidence_items = None
                    if ts_confidence_batch is not None:
                        confidence_items = ts_confidence_batch[local_idx].get("ts_candidates", [])
                    best_idx, candidate_scores = apply_candidate_selector(
                        candidate_scores,
                        confidence_items,
                        selector=str(args.selector),
                        geometry_weight=float(args.selector_geometry_weight),
                        confidence_weight=float(args.selector_confidence_weight),
                        quality_weight=float(args.selector_quality_weight),
                        quality_flatness_epsilon=float(args.selector_quality_flatness_epsilon),
                        quality_use_logit=bool(args.selector_quality_use_logit),
                    )
                    meta_idx: int | None = None
                    if selector_meta is not None:
                        meta_context = {
                            "n_atoms": n,
                            "n_finite_ts_atoms": int(finite_atoms.sum()),
                            "num_candidates": int(pred_stack.shape[0]),
                            "num_model_candidates": int(args.num_candidates),
                            "num_reference_candidates": int(max(0, pred_stack.shape[0] - int(args.num_candidates))),
                        }
                        meta_idx, candidate_scores = apply_selector_meta(selector_meta, candidate_scores, meta_context)
                        if str(args.selector).lower() == "meta":
                            best_idx = int(meta_idx)
                    best_item = next(
                        (item for item in candidate_scores if int(item.get("candidate_idx", -1)) == int(best_idx)),
                        candidate_scores[0] if candidate_scores else {},
                    )
                    selected_corrector_diagnostic = (
                        corrector_diagnostic_by_candidate.get(int(best_idx))
                    )
                    target_reaction_mode_edits: list[list[int]] = []
                    if use_rmcd:
                        if (
                            rmcd_target_np is None
                            or rmcd_valid_np is None
                            or not (0 <= int(best_idx) < len(pred_candidate_modes))
                            or pred_candidate_modes[int(best_idx)] is None
                            or pred_candidate_mode_posteriors[int(best_idx)] is None
                            or rmcd_mode_posterior_metrics is None
                            or rmcd_mode_sample_metrics is None
                        ):
                            raise RuntimeError("RMCD locked mode evaluation is missing a selected mode payload")
                        target_mode = rmcd_target_np[local_idx, :n, :n]
                        valid_mode = rmcd_valid_np[local_idx, :n, :n]
                        selected_mode = pred_candidate_modes[int(best_idx)][local_idx, :n, :n]
                        selected_source_posterior = pred_candidate_mode_posteriors[int(best_idx)][
                            local_idx, :n, :n, :
                        ]
                        rmcd_mode_posterior_metrics.update(
                            torch.from_numpy(selected_source_posterior).unsqueeze(0),
                            torch.from_numpy(target_mode).unsqueeze(0),
                            torch.from_numpy(valid_mode).unsqueeze(0),
                            prediction_kind="probabilities",
                        )
                        rmcd_mode_sample_metrics.update(
                            torch.from_numpy(selected_mode).unsqueeze(0),
                            torch.from_numpy(target_mode).unsqueeze(0),
                            torch.from_numpy(valid_mode).unsqueeze(0),
                            prediction_kind="actions",
                        )
                        for atom_i, atom_j in zip(
                            *np.where(np.triu((target_mode != 0) & valid_mode, k=1))
                        ):
                            target_reaction_mode_edits.append(
                                [int(atom_i), int(atom_j), int(target_mode[atom_i, atom_j])]
                            )
                    best_score = float(best_item.get("selector_score", best_item.get("score", float("inf"))))
                    best_parts = {
                        key: float(value)
                        for key, value in best_item.items()
                        if key
                        in {
                            "mds_stress_A",
                            "reactant_local_mae_A",
                            "bond_hinge_A",
                            "clash_hinge_A",
                            "clash_pair_count",
                            "reaction_mode_consistency_A",
                            "reaction_mode_forming_hinge_A",
                            "reaction_mode_breaking_hinge_A",
                            "reaction_mode_edit_count",
                            "geometry_score",
                            "selector_score",
                            "selector_geometry_rank",
                            "selector_confidence_rank",
                            "selector_quality_rank",
                            "selector_quality_range",
                            "selector_quality_flat_fallback",
                            "confidence_pseudo_nll",
                            "confidence_relative_probability",
                            "quality_score",
                            "quality_logit",
                            "quality_pseudo_nll",
                            "quality_logit_pseudo_nll",
                            "selector_quality_value",
                            "selector_quality_uses_logit",
                            "meta_selector_probability",
                            "meta_selector_score",
                            "candidate_agreement_rmse_mean_A",
                            "candidate_agreement_rmse_median_A",
                            "candidate_agreement_rmse_min_A",
                            "candidate_agreement_rmse_std_A",
                            "model_agreement_rmse_mean_A",
                            "dist_to_reactant_copy_rmse_A",
                            "dist_to_midpoint_rp_rmse_A",
                            "geometry_score_without_product_bond",
                            "product_bond_consistency_A",
                            "product_bond_formed_hinge_A",
                            "product_bond_broken_hinge_A",
                            "product_bond_order_hinge_A",
                            "product_bond_change_weight_sum",
                            "product_bond_pred_changed_rate",
                            "product_bond_pred_formed_rate",
                            "product_bond_pred_broken_rate",
                            "product_bond_available",
                        }
                        and isinstance(value, (int, float, np.integer, np.floating))
                    }
                    best_pred_d = candidate_distances_A.get(int(best_idx))
                    pred_d = best_pred_d if best_pred_d is not None else pred_stack[0, local_idx, :n, :n] * distance_scale
                    pred_d = np.clip(0.5 * (pred_d + pred_d.T), 0.0, max_ts_distance)
                    np.fill_diagonal(pred_d, 0.0)
                    projection_mode = str(args.distance_projection)
                    if args.project_mds_distances and projection_mode == "none":
                        projection_mode = "mds"
                    if projection_mode != "none":
                        pred_d, projection_stress = project_distance(pred_d, projection_mode, blend=float(args.projection_blend))
                        pred_d = np.clip(0.5 * (pred_d + pred_d.T), 0.0, max_ts_distance)
                        np.fill_diagonal(pred_d, 0.0)
                        best_parts = {**best_parts, "projection_stress_A": float(projection_stress)}
                    pred_xyz = None
                    recovery_parts: dict[str, float] = {}
                    if (
                        coord_head_mode
                        and 0 <= int(best_idx) < len(pred_candidate_coords)
                        and pred_candidate_coords[int(best_idx)] is not None
                    ):
                        pred_xyz = pred_candidate_coords[int(best_idx)][local_idx, :n].astype(np.float32)
                        recovery_parts = {"coord_head_recovery_used": 1.0}
                    if pred_xyz is None:
                        pred_xyz, recovery_parts = recover_pred_coords(
                            pred_d,
                            coord_recovery=str(args.coord_recovery),
                            reactant_xyz=reactant_xyz_np[local_idx, :n] if reactant_xyz_np is not None else None,
                            bond_matrix=bond_np[local_idx, :n, :n] if bond_np is not None else None,
                            refine_steps=int(args.refine_steps),
                            refine_lr=float(args.refine_lr),
                        )
                    target_mds_xyz = (
                        classical_mds(pairwise_distance(ts_xyz))
                        if geometry_scored
                        else np.zeros((n, 3), dtype=np.float32)
                    )
                    if geometry_scored and finite_atoms.sum() >= 3:
                        pred_xyz_for_rmsd = pred_xyz[finite_atoms]
                        target_xyz_for_rmsd = ts_xyz[finite_atoms]
                        target_mds_for_rmsd = target_mds_xyz[finite_atoms]
                    else:
                        pred_xyz_for_rmsd = pred_xyz[:0]
                        target_xyz_for_rmsd = ts_xyz[:0]
                        target_mds_for_rmsd = target_mds_xyz[:0]
                    reactant_d = None
                    if reactant_norm is not None:
                        reactant_d = reactant_norm[local_idx, :n, :n] * distance_scale
                        reactant_d = np.clip(0.5 * (reactant_d + reactant_d.T), 0.0, max_ts_distance)
                        np.fill_diagonal(reactant_d, 0.0)
                    product_d = None
                    if product_norm is not None:
                        product_d = product_norm[local_idx, :n, :n] * distance_scale
                        product_d = np.clip(0.5 * (product_d + product_d.T), 0.0, max_ts_distance)
                        np.fill_diagonal(product_d, 0.0)
                    mean_d = np.full((n, n), float(mean_distance_A), dtype=np.float32)
                    np.fill_diagonal(mean_d, 0.0)
                    row = {
                        "work_id": int(work_id),
                        "ekey": str(raw_batch["ekey"][local_idx]),
                        "ts_validation_tier": str(raw_batch.get("ts_validation_tier", ["missing"] * len(raw_batch["work_id"]))[local_idx]),
                        "n_atoms": n,
                        "n_finite_ts_atoms": int(finite_atoms.sum()),
                        "geometry_target_available": bool(geometry_target_available),
                        "geometry_scored": geometry_scored,
                        "best_candidate_idx": int(best_idx),
                        "best_candidate_source": candidate_sources[best_idx]
                        if 0 <= int(best_idx) < len(candidate_sources)
                        else f"candidate_{best_idx}",
                        "meta_candidate_idx": int(meta_idx) if meta_idx is not None else None,
                        "meta_candidate_source": (
                            candidate_sources[int(meta_idx)]
                            if meta_idx is not None and 0 <= int(meta_idx) < len(candidate_sources)
                            else None
                        ),
                        "rerank_score": float(best_score),
                        "selector": str(args.selector),
                        "num_candidates": int(pred_stack.shape[0]),
                        "num_model_candidates": int(args.num_candidates),
                        "num_reference_candidates": int(max(0, pred_stack.shape[0] - int(args.num_candidates))),
                        "nfe_per_candidate": int(pred_candidate_nfes[int(best_idx)])
                        if 0 <= int(best_idx) < len(pred_candidate_nfes)
                        else int(args.ddim_steps),
                        "path_corrector_chain_nfe_per_candidate": (
                            int(
                                selected_corrector_diagnostic[
                                    "path_corrector_chain_nfe"
                                ]
                            )
                            if selected_corrector_diagnostic is not None
                            else None
                        ),
                        "path_corrector_self_condition_prepass_nfe_per_candidate": (
                            int(
                                selected_corrector_diagnostic[
                                    "path_corrector_self_condition_prepass_nfe"
                                ]
                            )
                            if selected_corrector_diagnostic is not None
                            else None
                        ),
                        "path_corrector_sampling_diagnostics": (
                            selected_corrector_diagnostic
                        ),
                        "path_corrector_candidate_diagnostics": (
                            corrector_candidate_diagnostics
                        ),
                        "one_shot_bond_forward_count_per_candidate": (
                            1
                            if use_one_shot_bond and not use_static_reaction
                            else None
                        ),
                        "reaction_attention_forward_count_per_er": (
                            1 if use_static_reaction else None
                        ),
                        "reaction_latent_shared_across_candidates": (
                            True if use_static_reaction else None
                        ),
                        "reaction_latent_shared_across_denoising_steps": (
                            True if use_static_reaction else None
                        ),
                        "bond_diffusion_nfe_per_candidate": (
                            0 if use_one_shot_bond else None
                        ),
                        "one_shot_chemical_valid_edit_set": (
                            bool(one_shot_chemical_valid_batch[local_idx])
                            if one_shot_chemical_valid_batch is not None
                            else None
                        ),
                        "candidate_sampling_seeds": (
                            [
                                int(seeds[local_idx])
                                for seeds in pred_candidate_sample_seeds
                                if seeds is not None
                            ]
                            if use_rmcd
                            else None
                        ),
                        "candidate_sources": list(candidate_sources),
                        "enzyme_ablation": str(args.enzyme_ablation),
                        "enzyme_ablation_shuffle_dre": bool(args.enzyme_ablation_shuffle_dre),
                        "candidate_scores": candidate_scores,
                        "selected_reaction_mode_edits": list(best_item.get("reaction_mode_edits", [])),
                        "target_reaction_mode_edits": target_reaction_mode_edits,
                        **{f"rerank/{k}": float(v) for k, v in best_parts.items()},
                        **{f"coord/{k}": float(v) for k, v in recovery_parts.items()},
                        **(
                            distance_eval_row("", pred_d, target_d, ts_xyz[:n])
                            if geometry_scored
                            else {
                                "dist_mae_A": float("nan"),
                                "dist_rmse_A": float("nan"),
                                "rmsd_reflect_A": float("nan"),
                                "rmsd_no_reflect_A": float("nan"),
                            }
                        ),
                        "rmsd_reflect_A": kabsch_rmsd(pred_xyz_for_rmsd, target_xyz_for_rmsd, allow_reflection=True),
                        "rmsd_no_reflect_A": kabsch_rmsd(pred_xyz_for_rmsd, target_xyz_for_rmsd, allow_reflection=False),
                        "target_mds_rmsd_reflect_A": kabsch_rmsd(target_mds_for_rmsd, target_xyz_for_rmsd, allow_reflection=True),
                        "target_mds_rmsd_no_reflect_A": kabsch_rmsd(target_mds_for_rmsd, target_xyz_for_rmsd, allow_reflection=False),
                    }
                    if candidate_metrics and geometry_scored:
                        n1_metrics = candidate_metrics[0]
                        oracle_dist = min(
                            candidate_metrics,
                            key=lambda item: float(item.get("dist_rmse_A", float("inf")))
                            if np.isfinite(float(item.get("dist_rmse_A", float("nan"))))
                            else float("inf"),
                        )
                        oracle_rmsd = min(
                            candidate_metrics,
                            key=lambda item: float(item.get("rmsd_reflect_A", float("inf")))
                            if np.isfinite(float(item.get("rmsd_reflect_A", float("nan"))))
                            else float("inf"),
                        )
                        meta_metrics = None
                        if meta_idx is not None:
                            meta_metrics = next(
                                (
                                    item
                                    for item in candidate_metrics
                                    if int(item.get("candidate_idx", -1)) == int(meta_idx)
                                ),
                                None,
                            )
                        metric_sources = [
                            ("n1", n1_metrics),
                            ("oracle_dist", oracle_dist),
                            ("oracle_rmsd", oracle_rmsd),
                        ]
                        if meta_metrics is not None:
                            metric_sources.append(("meta_selector", meta_metrics))
                        for prefix, metrics_src in metric_sources:
                            for key, value in metrics_src.items():
                                if isinstance(value, (int, float, np.integer, np.floating)):
                                    row[f"{prefix}/{key}"] = float(value)
                    if reactant_d is not None and geometry_scored:
                        row.update(distance_eval_row("baseline/reactant_copy/", reactant_d, target_d, ts_xyz[:n]))
                    if product_d is not None and geometry_scored:
                        row.update(distance_eval_row("baseline/product_copy/", product_d, target_d, ts_xyz[:n]))
                        if reactant_d is not None:
                            midpoint_d = 0.5 * (reactant_d + product_d)
                            np.fill_diagonal(midpoint_d, 0.0)
                            row.update(distance_eval_row("baseline/midpoint_rp/", midpoint_d, target_d, ts_xyz[:n]))
                    if geometry_scored:
                        row.update(distance_eval_row("baseline/train_mean/", mean_d, target_d, ts_xyz[:n]))
                    if "baseline/reactant_copy/dist_rmse_A" in row:
                        row["delta_vs_reactant_copy/dist_rmse_A"] = float(
                            row["dist_rmse_A"] - row["baseline/reactant_copy/dist_rmse_A"]
                        )
                        row["win_vs_reactant_copy/dist_rmse"] = float(
                            row["dist_rmse_A"] < row["baseline/reactant_copy/dist_rmse_A"]
                        )
                    if "baseline/reactant_copy/rmsd_reflect_A" in row:
                        row["delta_vs_reactant_copy/rmsd_reflect_A"] = float(
                            row["rmsd_reflect_A"] - row["baseline/reactant_copy/rmsd_reflect_A"]
                        )
                        row["win_vs_reactant_copy/rmsd_reflect"] = float(
                            row["rmsd_reflect_A"] < row["baseline/reactant_copy/rmsd_reflect_A"]
                        )
                    if "baseline/reactant_copy/rmsd_no_reflect_A" in row:
                        row["delta_vs_reactant_copy/rmsd_no_reflect_A"] = float(
                            row["rmsd_no_reflect_A"]
                            - row["baseline/reactant_copy/rmsd_no_reflect_A"]
                        )
                        row["win_vs_reactant_copy/rmsd_no_reflect"] = float(
                            row["rmsd_no_reflect_A"]
                            < row["baseline/reactant_copy/rmsd_no_reflect_A"]
                        )
                    if "meta_selector/dist_rmse_A" in row and "baseline/reactant_copy/dist_rmse_A" in row:
                        row["meta_selector/delta_vs_reactant_copy/dist_rmse_A"] = float(
                            row["meta_selector/dist_rmse_A"] - row["baseline/reactant_copy/dist_rmse_A"]
                        )
                        row["meta_selector/win_vs_reactant_copy/dist_rmse"] = float(
                            row["meta_selector/dist_rmse_A"] < row["baseline/reactant_copy/dist_rmse_A"]
                        )
                    if "meta_selector/rmsd_reflect_A" in row and "baseline/reactant_copy/rmsd_reflect_A" in row:
                        row["meta_selector/delta_vs_reactant_copy/rmsd_reflect_A"] = float(
                            row["meta_selector/rmsd_reflect_A"] - row["baseline/reactant_copy/rmsd_reflect_A"]
                        )
                        row["meta_selector/win_vs_reactant_copy/rmsd_reflect"] = float(
                            row["meta_selector/rmsd_reflect_A"] < row["baseline/reactant_copy/rmsd_reflect_A"]
                        )
                    if score_any_candidates:
                        product_candidates_for_score: list[dict[str, Any]] = []
                        if product_d is not None:
                            product_candidate: dict[str, Any] = {
                                "candidate_id": 0,
                                "product_key": f"product_tensor:{int(work_id)}",
                                "D_P": product_d,
                            }
                            if product_xyz_np is not None:
                                product_candidate["X_P"] = product_xyz_np[local_idx, :n]
                            product_candidates_for_score.append(product_candidate)
                        product_score = None
                        if args.score_product_candidates or product_candidates_for_score:
                            product_score = score_product_candidate_list(
                                product_candidates_for_score,
                                temperature=float(args.score_temperature),
                                timesteps=parse_int_list(args.score_timesteps, [25, 75, 150]),
                                repeats=int(args.score_repeats),
                                aggregation=str(args.score_aggregation),
                                atom_weight=float(args.product_atom_weight),
                                distance_weight=float(args.product_distance_weight),
                                pair_state_weight=float(args.product_pair_state_weight),
                                ts_guidance_distance_A=pred_d,
                                ts_guidance_weight=float(args.product_ts_guidance_weight),
                            )
                        confidence_payload = build_candidate_confidence_payload(
                            condition_id=f"{int(work_id)}:{str(raw_batch['ekey'][local_idx])}",
                            ts_score=ts_confidence_batch[local_idx] if ts_confidence_batch is not None else None,
                            product_score=product_score,
                            num_candidates=int(pred_stack.shape[0]),
                            candidate_reaction_modes=(
                                np.stack(
                                    [
                                        mode[local_idx, :n, :n]
                                        for mode in pred_candidate_modes
                                        if mode is not None
                                    ],
                                    axis=0,
                                )
                                if bool(getattr(model, "use_reaction_mode_diffusion", False))
                                else None
                            ),
                        )
                        row["candidate_confidence"] = confidence_payload
                        if confidence_handle is not None:
                            confidence_handle.write(json.dumps(confidence_payload, sort_keys=True) + "\n")
                    rows.append(row)
                    handle.write(json.dumps(row, sort_keys=True) + "\n")
    finally:
        if confidence_handle is not None:
            confidence_handle.close()
    if use_rmcd:
        if rmcd_mode_posterior_metrics is None or rmcd_mode_sample_metrics is None:
            raise RuntimeError("RMCD mode metric accumulators were not initialized")
        if distributed:
            torch.save(
                {
                    "posterior": rmcd_mode_posterior_metrics.to_payload(json_safe=False),
                    "sample": rmcd_mode_sample_metrics.to_payload(json_safe=False),
                },
                out_dir / f"reaction_mode_metrics.rank{rank:04d}.pt",
            )
    if use_one_shot_bond:
        if one_shot_bond_metrics is None:
            raise RuntimeError("one-shot bond metric accumulator was not initialized")
        if distributed:
            torch.save(
                {
                    "classification": one_shot_bond_metrics.to_payload(
                        json_safe=False
                    ),
                    "chemical": one_shot_chemical_counts,
                    "sampling_diagnostics": one_shot_sampling_diagnostics,
                },
                out_dir / f"one_shot_bond_metrics.rank{rank:04d}.pt",
            )
    if distributed:
        dist.barrier()
        if rank != 0:
            dist.destroy_process_group()
            return 0
        merged_rows: list[dict[str, Any]] = []
        final_rows_path = out_dir / "per_example.jsonl"
        with final_rows_path.open("w", encoding="utf-8") as merged_handle:
            for src_rank in range(world_size):
                rank_rows_path = out_dir / f"per_example.rank{src_rank:04d}.jsonl"
                if not rank_rows_path.exists():
                    continue
                with rank_rows_path.open("r", encoding="utf-8") as rank_handle:
                    for line in rank_handle:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        merged_rows.append(row)
                        merged_handle.write(json.dumps(row, sort_keys=True) + "\n")
        rows = merged_rows
        if use_rmcd:
            posterior_payloads = []
            sample_payloads = []
            for src_rank in range(world_size):
                metric_path = out_dir / f"reaction_mode_metrics.rank{src_rank:04d}.pt"
                if not metric_path.exists():
                    raise FileNotFoundError(
                        f"missing distributed RMCD mode metric payload: {metric_path}"
                    )
                metric_payload = torch.load(metric_path, map_location="cpu")
                posterior_payloads.append(metric_payload["posterior"])
                sample_payloads.append(metric_payload["sample"])
            rmcd_mode_posterior_metrics = RMCDModeMetricAccumulator.merge_payloads(
                posterior_payloads
            )
            rmcd_mode_sample_metrics = RMCDModeMetricAccumulator.merge_payloads(
                sample_payloads
            )
        if use_one_shot_bond:
            classification_payloads = []
            merged_chemical: dict[str, Any] = {
                "attempted_count": 0,
                "valid_count": 0,
                "invalid_count": 0,
                "predicted_edit_count": 0,
                "failure_reasons": {},
            }
            merged_diagnostics = {
                key: [] for key in one_shot_sampling_diagnostics
            }
            for src_rank in range(world_size):
                metric_path = (
                    out_dir
                    / f"one_shot_bond_metrics.rank{src_rank:04d}.pt"
                )
                if not metric_path.exists():
                    raise FileNotFoundError(
                        "missing distributed one-shot bond metric payload: "
                        f"{metric_path}"
                    )
                metric_payload = torch.load(metric_path, map_location="cpu")
                classification_payloads.append(
                    metric_payload["classification"]
                )
                chemical = metric_payload["chemical"]
                for count_key in (
                    "attempted_count",
                    "valid_count",
                    "invalid_count",
                    "predicted_edit_count",
                ):
                    merged_chemical[count_key] += int(chemical[count_key])
                for reason, count in chemical["failure_reasons"].items():
                    failures = merged_chemical["failure_reasons"]
                    failures[reason] = failures.get(reason, 0) + int(count)
                for diagnostic_key, values in metric_payload[
                    "sampling_diagnostics"
                ].items():
                    merged_diagnostics[diagnostic_key].extend(
                        float(value) for value in values
                    )
            one_shot_bond_metrics = (
                RMCDModeMetricAccumulator.merge_payloads(
                    classification_payloads
                )
            )
            one_shot_chemical_counts = merged_chemical
            one_shot_sampling_diagnostics = merged_diagnostics
        if score_any_candidates:
            final_confidence_path = out_dir / "candidate_confidence.jsonl"
            with final_confidence_path.open("w", encoding="utf-8") as merged_confidence:
                for src_rank in range(world_size):
                    rank_confidence_path = out_dir / f"candidate_confidence.rank{src_rank:04d}.jsonl"
                    if not rank_confidence_path.exists():
                        continue
                    with rank_confidence_path.open("r", encoding="utf-8") as rank_confidence:
                        for line in rank_confidence:
                            if line.strip():
                                merged_confidence.write(line)
            confidence_path = final_confidence_path
    buckets: dict[str, list[dict[str, Any]]] = {
        "all": rows,
        "n_atoms_le_32": [r for r in rows if r["n_atoms"] <= 32],
        "n_atoms_33_64": [r for r in rows if 33 <= r["n_atoms"] <= 64],
        "n_atoms_65_96": [r for r in rows if 65 <= r["n_atoms"] <= 96],
    }
    for tier in sorted({str(r.get("ts_validation_tier", "missing")) for r in rows}):
        buckets[f"tier/{tier}"] = [r for r in rows if str(r.get("ts_validation_tier", "missing")) == tier]
    summary: dict[str, Any] = {
        "config": str(args.config),
        "config_sha256": file_sha256(args.config),
        "run_dir": str(args.run_dir),
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "checkpoint_step": int(ckpt.get("step", -1)),
        "split": args.split,
        "allowed_validation_tiers": allowed_tiers,
        "exclude_validation_tiers": excluded_tiers,
        "config_exclude_validation_tiers": data_cfg.get("exclude_validation_tiers", []),
        "dataset_size_after_filters": len(dataset),
        "split_size": len(indices),
        "selected_examples": len(selected),
        "eval_examples": len(rows),
        "generated_examples": len(rows),
        "geometry_scored_examples": sum(
            1 for row in rows if bool(row.get("geometry_scored", True))
        ),
        "missing_geometry_target_examples": sum(
            1 for row in rows if not bool(row.get("geometry_target_available", True))
        ),
        "distributed_eval": bool(distributed),
        "world_size": int(world_size),
        "geometry_process": "conditional_flow_matching" if is_flow_matching else str(model.ts_geometry_process),
        "sampler": "flow_ode" if is_flow_matching else "ddim",
        "ddim_steps": int(args.ddim_steps),
        "observed_nfe_per_candidate": summarize(
            [float(row.get("nfe_per_candidate", float("nan"))) for row in rows]
        ),
        "flow_steps": int(args.flow_steps if args.flow_steps is not None else args.ddim_steps)
        if is_flow_matching
        else None,
        "flow_solver": str(args.flow_solver) if is_flow_matching else None,
        "num_candidates": int(args.num_candidates),
        "initial_noise_scale": 0.0
        if is_flow_matching and args.initial_noise_scale is None
        else None
        if args.initial_noise_scale is None
        else float(args.initial_noise_scale),
        "include_reference_candidates": bool(args.include_reference_candidates),
        "enzyme_ablation": str(args.enzyme_ablation),
        "enzyme_ablation_shuffle_dre": bool(args.enzyme_ablation_shuffle_dre),
        "drop_cross_geometry": bool(drop_cross_geometry),
        "force_full_enzyme_mask": bool(force_full_enzyme_mask),
        "selector": str(args.selector),
        "selector_geometry_weight": float(args.selector_geometry_weight),
        "selector_confidence_weight": float(args.selector_confidence_weight),
        "selector_quality_weight": float(args.selector_quality_weight),
        "selector_quality_flatness_epsilon": float(args.selector_quality_flatness_epsilon),
        "selector_meta_path": str(args.selector_meta_path) if args.selector_meta_path is not None else None,
        "project_mds_distances": bool(args.project_mds_distances),
        "distance_projection": str(args.distance_projection),
        "projection_blend": float(args.projection_blend),
        "coord_recovery": str(args.coord_recovery),
        "score_candidates": bool(args.score_candidates),
        "ts_score_used_for_selector": bool(ts_score_needed),
        "score_product_candidates": bool(args.score_product_candidates),
        "candidate_confidence_path": str(confidence_path) if score_any_candidates else None,
        "score_timesteps": parse_int_list(args.score_timesteps, [25, 75, 150]),
        "score_repeats": int(args.score_repeats),
        "score_aggregation": str(args.score_aggregation),
        "score_temperature": float(args.score_temperature),
        "score_rec_weight": float(args.score_rec_weight),
        "score_delta_weight": float(args.score_delta_weight),
        "score_lddt_weight": float(args.score_lddt_weight),
        "score_ddpm_weight": float(args.score_ddpm_weight),
        "score_quality_weight": float(args.score_quality_weight),
        "score_lddt_cutoff_A": float(args.score_lddt_cutoff_A),
        "ts_cluster_threshold_A": float(args.ts_cluster_threshold_A),
        "product_atom_weight": float(args.product_atom_weight),
        "product_distance_weight": float(args.product_distance_weight),
        "product_pair_state_weight": float(args.product_pair_state_weight),
        "product_ts_guidance_weight": float(args.product_ts_guidance_weight),
        "product_bond_config": str(args.product_bond_config) if args.product_bond_config is not None else None,
        "product_bond_feature_config": str(args.product_bond_feature_config)
        if args.product_bond_feature_config is not None
        else None,
        "product_bond_checkpoint": str(args.product_bond_checkpoint)
        if args.product_bond_checkpoint is not None
        else None,
        "selector_bond_consistency_weight": float(args.selector_bond_consistency_weight),
        "bond_consistency_formed_max_A": float(args.bond_consistency_formed_max_A),
        "bond_consistency_broken_min_A": float(args.bond_consistency_broken_min_A),
        "bond_consistency_order_max_A": float(args.bond_consistency_order_max_A),
        "distance_scale": distance_scale,
        "max_ts_distance_A": max_ts_distance,
        "train_mean_distance_A": mean_distance_A,
        "metrics": {},
    }
    if use_rmcd:
        if rmcd_mode_posterior_metrics is None or rmcd_mode_sample_metrics is None:
            raise RuntimeError("RMCD mode metrics are unavailable at summary time")
        summary["reaction_mode_metrics"] = {
            "source_posterior": rmcd_mode_posterior_metrics.compute(),
            "sampled_actions": rmcd_mode_sample_metrics.compute(),
        }
    if use_one_shot_bond:
        if one_shot_bond_metrics is None:
            raise RuntimeError(
                "one-shot bond metrics are unavailable at summary time"
            )
        bond_report = clean_action_classification_report(
            one_shot_bond_metrics
        )
        attempted = int(one_shot_chemical_counts["attempted_count"])
        if attempted <= 0:
            raise RuntimeError(
                "locked one-shot evaluation attempted no chemical-validity checks"
            )
        bond_report.update(
            {
                "forward_count_per_candidate": (
                    None if use_static_reaction else 1
                ),
                "reaction_attention_forward_count_per_er": (
                    1 if use_static_reaction else None
                ),
                "reaction_latent_shared_across_candidates": bool(
                    use_static_reaction
                ),
                "reaction_latent_shared_across_denoising_steps": bool(
                    use_static_reaction
                ),
                "bond_diffusion_nfe_per_candidate": 0,
                "chemical_valid_edit_rate": float(
                    one_shot_chemical_counts["valid_count"]
                )
                / float(attempted),
                "chemical_valid_count": int(
                    one_shot_chemical_counts["valid_count"]
                ),
                "chemical_invalid_count": int(
                    one_shot_chemical_counts["invalid_count"]
                ),
                "chemical_attempted_count": attempted,
                "chemical_failure_reasons": dict(
                    one_shot_chemical_counts["failure_reasons"]
                ),
                "chemical_predicted_edit_count": int(
                    one_shot_chemical_counts["predicted_edit_count"]
                ),
            }
        )
        summary["one_shot_bond_metrics"] = bond_report
        summary[
            "memres_static_reaction_diagnostics"
            if use_static_reaction
            else "memres_bond_guidance_diagnostics"
        ] = {
            key: summarize(values)
            for key, values in one_shot_sampling_diagnostics.items()
        }
    if use_path_corrector:
        generated_corrector_rows = [
            diagnostic
            for row in rows
            for diagnostic in row.get(
                "path_corrector_candidate_diagnostics",
                [],
            )
        ]
        selected_corrector_rows = [
            diagnostic
            for row in rows
            for diagnostic in [
                row.get("path_corrector_sampling_diagnostics")
            ]
            if isinstance(diagnostic, dict)
        ]
        if not generated_corrector_rows:
            raise RuntimeError(
                "path corrector locked evaluation emitted no candidate diagnostics"
            )
        chain_matches_geometry = all(
            int(diagnostic["path_corrector_chain_nfe"])
            == int(args.ddim_steps)
            for diagnostic in generated_corrector_rows
        )
        prepass_is_separate_and_zero = all(
            int(
                diagnostic[
                    "path_corrector_self_condition_prepass_nfe"
                ]
            )
            == 0
            for diagnostic in generated_corrector_rows
        )
        if not chain_matches_geometry or not prepass_is_separate_and_zero:
            raise RuntimeError(
                "locked corrector NFE audit failed: "
                f"chain_matches_geometry={chain_matches_geometry} "
                f"prepass_zero={prepass_is_separate_and_zero}"
            )
        summary["path_corrector_sampling_diagnostics"] = {
            "geometry_nfe_definition": "formal_reverse_chain_only",
            "self_conditioning_prepass_nfe_definition": (
                "separate_from_formal_reverse_chain"
            ),
            "all_generated_candidates": {
                key: summarize(
                    [float(diagnostic[key]) for diagnostic in generated_corrector_rows]
                )
                for key in PATH_CORRECTOR_SAMPLING_PAYLOAD_KEYS
            },
            "selected_candidates": {
                key: summarize(
                    [float(diagnostic[key]) for diagnostic in selected_corrector_rows]
                )
                for key in PATH_CORRECTOR_SAMPLING_PAYLOAD_KEYS
            },
            "chain_nfe_matches_geometry_nfe": bool(
                chain_matches_geometry
            ),
            "self_conditioning_prepass_nfe_is_zero": bool(
                prepass_is_separate_and_zero
            ),
        }
    metric_keys = [
        "dist_mae_A",
        "dist_rmse_A",
        "rmsd_reflect_A",
        "rmsd_no_reflect_A",
        "target_mds_rmsd_reflect_A",
        "target_mds_rmsd_no_reflect_A",
        "n1/dist_mae_A",
        "n1/dist_rmse_A",
        "n1/rmsd_reflect_A",
        "n1/rmsd_no_reflect_A",
        "oracle_dist/dist_mae_A",
        "oracle_dist/dist_rmse_A",
        "oracle_dist/rmsd_reflect_A",
        "oracle_dist/rmsd_no_reflect_A",
        "oracle_rmsd/dist_mae_A",
        "oracle_rmsd/dist_rmse_A",
        "oracle_rmsd/rmsd_reflect_A",
        "oracle_rmsd/rmsd_no_reflect_A",
        "meta_selector/dist_mae_A",
        "meta_selector/dist_rmse_A",
        "meta_selector/rmsd_reflect_A",
        "meta_selector/rmsd_no_reflect_A",
        "baseline/reactant_copy/dist_mae_A",
        "baseline/reactant_copy/dist_rmse_A",
        "baseline/reactant_copy/rmsd_reflect_A",
        "baseline/reactant_copy/rmsd_no_reflect_A",
        "baseline/product_copy/dist_mae_A",
        "baseline/product_copy/dist_rmse_A",
        "baseline/product_copy/rmsd_reflect_A",
        "baseline/product_copy/rmsd_no_reflect_A",
        "baseline/midpoint_rp/dist_mae_A",
        "baseline/midpoint_rp/dist_rmse_A",
        "baseline/midpoint_rp/rmsd_reflect_A",
        "baseline/midpoint_rp/rmsd_no_reflect_A",
        "baseline/train_mean/dist_mae_A",
        "baseline/train_mean/dist_rmse_A",
        "baseline/train_mean/rmsd_reflect_A",
        "baseline/train_mean/rmsd_no_reflect_A",
        "delta_vs_reactant_copy/dist_rmse_A",
        "delta_vs_reactant_copy/rmsd_reflect_A",
        "delta_vs_reactant_copy/rmsd_no_reflect_A",
        "win_vs_reactant_copy/dist_rmse",
        "win_vs_reactant_copy/rmsd_reflect",
        "win_vs_reactant_copy/rmsd_no_reflect",
        "meta_selector/delta_vs_reactant_copy/dist_rmse_A",
        "meta_selector/delta_vs_reactant_copy/rmsd_reflect_A",
        "meta_selector/win_vs_reactant_copy/dist_rmse",
        "meta_selector/win_vs_reactant_copy/rmsd_reflect",
        "rerank/product_bond_consistency_A",
        "rerank/product_bond_formed_hinge_A",
        "rerank/product_bond_broken_hinge_A",
        "rerank/product_bond_order_hinge_A",
        "rerank/product_bond_change_weight_sum",
        "rerank/product_bond_pred_changed_rate",
        "rerank/product_bond_pred_formed_rate",
        "rerank/product_bond_pred_broken_rate",
    ]
    for bucket_name, bucket_rows in buckets.items():
        summary["metrics"][bucket_name] = {key: summarize([r.get(key, float("nan")) for r in bucket_rows]) for key in metric_keys}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True), flush=True)

    if args.wandb:
        import wandb

        run = wandb.init(
            project=args.wandb_project,
            id=args.wandb_run_id,
            resume="allow" if args.wandb_run_id else None,
            name=Path(str(args.run_dir)).name,
        )
        prefix = f"inference_eval/{args.split}/{sampler_label}/n{len(rows)}"
        flat: dict[str, float | int] = {
            f"{prefix}/checkpoint_step": summary["checkpoint_step"],
            f"{prefix}/eval_examples": summary["eval_examples"],
        }
        for metric_name, stats in summary["metrics"]["all"].items():
            for stat_name, value in stats.items():
                if isinstance(value, (int, float)):
                    flat[f"{prefix}/{metric_name}/{stat_name}"] = value
        run.log(flat)
        run.finish()
    if distributed and dist.is_initialized():
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
