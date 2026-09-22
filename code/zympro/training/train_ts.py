from __future__ import annotations

import argparse
from collections.abc import Mapping
from collections import Counter
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DataParallel
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Sampler, Subset
from torch.utils.data.distributed import DistributedSampler

from zympro.models.q15_model import ZymProModel
from zympro.models.symmetry import make_offdiag_mask, sample_symmetric_noise
from zympro.training.data import (
    Q15Stage1Dataset,
    RatioMixedDataset,
    TSContrastiveECNegativeGroupDataset,
    build_external_q15_dataset,
    q15_stage1_collate,
    q15_stage1_group_collate,
)
from zympro.training.discriminator_protocol import (
    average_precision,
    bedroc,
    binary_auc,
    early_recognition_metrics,
    enrichment_factor,
    grouped_rank_credits,
    pareto_geometric_score,
    reference_dominance_score,
    top_enrichment_geometric_score,
)
from zympro.training.losses import compute_ts_discriminator_losses, compute_ts_training_losses, ts_feasibility_scores
from zympro.training.rmcd_metrics import (
    RMCDModeMetricAccumulator,
    clean_action_classification_report,
)


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_distributed(backend: str = "gloo") -> tuple[bool, int, int, int]:
    if "RANK" not in os.environ:
        return False, 0, 0, 1
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ["WORLD_SIZE"])
    device_id = None
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device_id = torch.device("cuda", local_rank)
    try:
        dist.init_process_group(backend=backend, device_id=device_id)
    except TypeError as exc:
        if "device_id" not in str(exc):
            raise
        # PyTorch < 2.6 does not expose the device_id keyword.
        dist.init_process_group(backend=backend)
    return True, rank, local_rank, world_size


def distributed_barrier() -> None:
    if torch.cuda.is_available():
        dist.barrier(device_ids=[torch.cuda.current_device()])
    else:
        dist.barrier()


def cleanup_distributed(enabled: bool, *, barrier: bool = True) -> None:
    if enabled:
        if barrier:
            distributed_barrier()
        dist.destroy_process_group()


def rank0_print(rank: int, text: str) -> None:
    if rank == 0:
        print(text, flush=True)


def ts_geometry_quality_census(
    dataset: Q15Stage1Dataset,
    indices: list[int],
    weights: dict[str, float],
) -> dict[str, Any]:
    """Count the three path-quality categories without loading feature tensors."""
    categories = (
        "validation_passed",
        "single_peak_selected_local_max",
        "engineering_only_weak",
    )
    counts = {key: 0 for key in categories}
    for index in indices:
        row = dataset.records[int(index)]
        metadata: dict[str, Any] = {}
        metadata_path = dataset.ts_feature_dir / f"{int(row['work_id'])}.json"
        if metadata_path.is_file():
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            except Exception:
                metadata = {}
        validation_passed = bool(
            metadata.get(
                "validation_passed",
                row.get("validation_passed", False),
            )
        )
        single_peak = bool(
            metadata.get(
                "energy_single_peak",
                row.get("energy_single_peak", False),
            )
        )
        selected_local_max = bool(
            metadata.get(
                "selected_is_local_max",
                row.get("selected_is_local_max", False),
            )
        )
        if validation_passed:
            category = "validation_passed"
        elif single_peak and selected_local_max:
            category = "single_peak_selected_local_max"
        else:
            category = "engineering_only_weak"
        counts[category] += 1
    total = sum(counts.values())
    rows = {
        key: {
            "count": int(counts[key]),
            "fraction": float(counts[key] / max(total, 1)),
            "weight": float(weights[key]),
            "effective_weighted_count": float(counts[key] * weights[key]),
        }
        for key in categories
    }
    return {
        "total_count": int(total),
        "effective_weighted_sample_count": float(
            sum(counts[key] * weights[key] for key in categories)
        ),
        "categories": rows,
    }


def to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out = {}
    for key, value in batch.items():
        out[key] = value.to(device) if torch.is_tensor(value) else value
    return out


def apply_condition_dropout(
    batch: dict[str, Any],
    raw_batch: dict[str, Any],
    *,
    prob: float,
    source_prefix: str = "enzyme_q15",
) -> int:
    if prob <= 0.0 or "E_pocket_mask" not in batch:
        return 0
    labels = raw_batch.get("mix_source") or raw_batch.get("data_source") or []
    if not isinstance(labels, (list, tuple)):
        return 0
    eligible = torch.as_tensor(
        [str(label).startswith(str(source_prefix)) for label in labels],
        device=batch["E_pocket_mask"].device,
        dtype=torch.bool,
    )
    if not bool(eligible.any()):
        return 0
    drop = (torch.rand(eligible.shape, device=eligible.device) < float(prob)) & eligible
    if not bool(drop.any()):
        return 0
    batch["E_res_rep"][drop] = 0.0
    batch["E_pair_rep"][drop] = 0.0
    batch["E_pocket_mask"][drop] = False
    if "D_RE" in batch:
        batch["D_RE"][drop] = 4.0
    return int(drop.sum().detach().cpu().item())


def masked_d_re_abs_max(batch: dict[str, Any]) -> torch.Tensor:
    """Max absolute D_RE on valid reactant atom x enzyme residue entries only.

    The collator pads D_RE with a distance sentinel, so an unmasked max is a
    padding check rather than a cross-geometry leakage check.
    """
    d_re = batch.get("D_RE")
    r_mask = batch.get("R_atom_mask")
    e_mask = batch.get("E_pocket_mask")
    if not torch.is_tensor(d_re) or not torch.is_tensor(r_mask) or not torch.is_tensor(e_mask):
        device = d_re.device if torch.is_tensor(d_re) else torch.device("cpu")
        return torch.zeros((), device=device, dtype=torch.float64)
    valid = r_mask.bool()[:, :, None] & e_mask.bool()[:, None, :]
    if "has_enzyme" in batch and torch.is_tensor(batch["has_enzyme"]):
        valid = valid & batch["has_enzyme"].to(device=valid.device).bool()[:, None, None]
    if not bool(valid.any()):
        return torch.zeros((), device=d_re.device, dtype=torch.float64)
    return d_re.detach().abs()[valid].max().double()


def infer_dims(batch: dict[str, Any]) -> dict[str, int]:
    return {
        "r_atom_dim": int(batch["R_atom_rep"].shape[-1]),
        "r_pair_dim": int(batch["R_pair_rep"].shape[-1]),
        "e_res_dim": int(batch["E_res_rep"].shape[-1]),
        "e_pair_dim": int(batch["E_pair_rep"].shape[-1]),
    }


def synchronize_feature_dims(
    dims: dict[str, int],
    *,
    distributed: bool,
    rank: int,
    device: torch.device | None = None,
) -> dict[str, int]:
    if not distributed or not dist.is_available() or not dist.is_initialized():
        return dims
    keys = ("r_atom_dim", "r_pair_dim", "e_res_dim", "e_pair_dim")
    reduce_device = device
    if reduce_device is None:
        reduce_device = torch.device(f"cuda:{torch.cuda.current_device()}") if torch.cuda.is_available() else torch.device("cpu")
    values = torch.tensor([int(dims[key]) for key in keys], device=reduce_device, dtype=torch.int64)
    dist.all_reduce(values, op=dist.ReduceOp.MAX)
    merged = {key: int(value) for key, value in zip(keys, values.detach().cpu().tolist())}
    if merged != dims:
        rank0_print(rank, f"startup: synchronized feature dims from rank-local {dims} to global {merged}")
    return merged


def pad_batch_feature_dims(batch: dict[str, Any], dims: dict[str, int]) -> dict[str, Any]:
    targets = {
        "R_atom_rep": int(dims["r_atom_dim"]),
        "R_pair_rep": int(dims["r_pair_dim"]),
        "E_res_rep": int(dims["e_res_dim"]),
        "E_pair_rep": int(dims["e_pair_dim"]),
    }
    for key, target_dim in targets.items():
        tensor = batch.get(key)
        if not torch.is_tensor(tensor):
            continue
        current_dim = int(tensor.shape[-1])
        if current_dim == target_dim:
            continue
        if current_dim > target_dim:
            raise RuntimeError(f"{key} feature dim {current_dim} exceeds model dim {target_dim}")
        pad_shape = list(tensor.shape)
        pad_shape[-1] = target_dim - current_dim
        batch[key] = torch.cat([tensor, tensor.new_zeros(pad_shape)], dim=-1)
    return batch


def configured_feature_dims(train_cfg: dict[str, Any], model_cfg: dict[str, Any]) -> dict[str, int]:
    raw = train_cfg.get("feature_dims", model_cfg.get("feature_dims", None))
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise TypeError("feature_dims must be a mapping with r_atom_dim/r_pair_dim/e_res_dim/e_pair_dim")
    out: dict[str, int] = {}
    for key in ("r_atom_dim", "r_pair_dim", "e_res_dim", "e_pair_dim"):
        if key in raw and raw[key] is not None:
            out[key] = int(raw[key])
    return out


def _prefix_match(name: str, prefixes: tuple[str, ...]) -> bool:
    return bool(prefixes) and any(name.startswith(prefix) for prefix in prefixes)


def assert_allenzyme_feature_config(
    data_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    dims: dict[str, int] | None = None,
) -> None:
    if not bool(train_cfg.get("require_allenzyme_features", False)):
        return
    feature_dir = Path(str(data_cfg.get("enzyme_feature_dir", ""))).resolve()
    expected_fragment = str(train_cfg.get("all_enzyme_feature_dir_fragment", "enzyme_features_allenzyme"))
    if expected_fragment and expected_fragment not in str(feature_dir):
        raise RuntimeError(
            "train.require_allenzyme_features=true but data.enzyme_feature_dir does not look like the all-enzyme cache: "
            f"{feature_dir}"
        )
    if feature_dir.name == "enzyme" or "q15_feature_cache_149/enzyme" in str(feature_dir):
        raise RuntimeError(f"legacy enzyme cache is forbidden for this run: {feature_dir}")
    if not bool(data_cfg.get("enzyme_feature_require_precomputed", False)):
        raise RuntimeError("train.require_allenzyme_features=true requires data.enzyme_feature_require_precomputed=true")
    expected_res = int(train_cfg.get("expected_e_res_dim", 1024))
    expected_pair = int(train_cfg.get("expected_e_pair_dim", 5))
    if dims is not None:
        got_res = int(dims.get("e_res_dim", -1))
        got_pair = int(dims.get("e_pair_dim", -1))
        if got_res != expected_res or got_pair != expected_pair:
            raise RuntimeError(
                "all-enzyme feature dims mismatch: "
                f"expected e_res_dim={expected_res}, e_pair_dim={expected_pair}; "
                f"got e_res_dim={got_res}, e_pair_dim={got_pair}"
            )


def _checkpoint_state_from_path(path: Path, key: str) -> dict[str, torch.Tensor]:
    ckpt = torch.load(path, map_location="cpu")
    state = ckpt.get(key) if isinstance(ckpt, dict) else None
    if state is None and key != "model" and isinstance(ckpt, dict):
        state = ckpt.get("model")
    if state is None:
        state = ckpt
    if not isinstance(state, dict):
        raise TypeError(f"checkpoint {path} key={key!r} is not a state dict")
    return state


def audit_pre_axial_initializer(
    path: Path,
    *,
    key: str,
) -> dict[str, Any]:
    """Prove that the initializer is the direct-memory, pre-axial TS model.

    This is deliberately based on checkpoint contents rather than its filename.
    It rejects both the hard-replacement axial implementation and every known
    reaction-mode/bond-diffusion branch.
    """
    state = _checkpoint_state_from_path(path, key)
    names = tuple(str(name) for name in state)
    required_direct_keys = (
        "memory.cross_builder.re_proj.0.weight",
        "memory.cross_builder.re_proj.0.bias",
        "memory.cross_builder.re_proj.2.weight",
        "memory.cross_builder.re_proj.2.bias",
        "memory.cross_builder.er_proj.0.weight",
        "memory.cross_builder.er_proj.0.bias",
        "memory.cross_builder.er_proj.2.weight",
        "memory.cross_builder.er_proj.2.bias",
    )
    missing_direct = [name for name in required_direct_keys if name not in state]
    if missing_direct:
        raise RuntimeError(
            "pre-axial initializer is missing the historical direct cross-pair "
            f"parameters: {missing_direct}"
        )
    forbidden_prefixes = (
        "memory.axial_residual_builder.",
        "memory.gamma_mem",
        "memory.cross_builder.atom_axis_",
        "memory.cross_builder.residue_axis_",
        "memory.cross_builder.reactant_proj.",
        "memory.cross_builder.enzyme_proj.",
        "one_shot_bond_head.",
        "reaction_attention.",
        "bond_head.",
        "ts.bond_guidance_embedding.",
        "ts.gamma_bond",
        "ts.reaction_latent_geo_projections.",
        "ts.reaction_latent_time_gates.",
        "ts.reaction_latent_gammas.",
        "ts.reaction_mode_",
        "reaction_mode_",
    )
    forbidden = sorted(
        name
        for name in names
        if any(name.startswith(prefix) for prefix in forbidden_prefixes)
    )
    if forbidden:
        raise RuntimeError(
            "initializer is not a clean pre-axial checkpoint; forbidden axial, "
            f"one-shot, or bond-diffusion keys were found: {forbidden[:24]}"
        )
    memory_key_count = sum(name.startswith("memory.") for name in names)
    ts_key_count = sum(name.startswith("ts.") for name in names)
    if memory_key_count <= len(required_direct_keys) or ts_key_count <= 0:
        raise RuntimeError(
            "pre-axial initializer does not contain a complete public memory/TS "
            f"backbone: memory_keys={memory_key_count} ts_keys={ts_key_count}"
        )
    return {
        "content_verified_pre_axial": True,
        "required_direct_key_count": len(required_direct_keys),
        "memory_key_count": int(memory_key_count),
        "ts_key_count": int(ts_key_count),
        "forbidden_key_count": 0,
    }


def audit_static_reaction_initialization(
    model: torch.nn.Module,
) -> dict[str, Any]:
    """Fail closed on every exact-zero/nonzero initialization contract."""

    base = model.module if hasattr(model, "module") else model
    memory = getattr(base, "memory", None)
    ts_module = getattr(base, "ts", None)
    reaction_attention = getattr(base, "reaction_attention", None)
    bond_head = getattr(base, "bond_head", None)
    axial_builder = getattr(memory, "axial_residual_builder", None)
    gamma_mem = getattr(memory, "gamma_mem", None)
    if (
        axial_builder is None
        or not torch.is_tensor(gamma_mem)
        or reaction_attention is None
        or bond_head is None
        or ts_module is None
    ):
        raise RuntimeError(
            "static reaction initialization audit found a missing memres, "
            "ReactionAttention, BondHead, or TS component"
        )
    if not torch.equal(gamma_mem.detach(), torch.zeros_like(gamma_mem)):
        raise RuntimeError("memory.gamma_mem must be exactly zero at initialization")

    reaction_gammas = getattr(ts_module, "reaction_latent_gammas", None)
    time_gates = getattr(ts_module, "reaction_latent_time_gates", None)
    geo_projections = getattr(
        ts_module,
        "reaction_latent_geo_projections",
        None,
    )
    if (
        reaction_gammas is None
        or time_gates is None
        or geo_projections is None
        or not (
            len(reaction_gammas)
            == len(time_gates)
            == len(geo_projections)
            == len(getattr(ts_module, "blocks", ()))
        )
    ):
        raise RuntimeError(
            "static reaction layer-wise gamma/time-gate/projection inventory "
            "does not match the geometry block count"
        )

    def parameter_abs_sum(module: torch.nn.Module) -> float:
        return float(
            sum(
                parameter.detach().float().abs().sum().cpu()
                for parameter in module.parameters()
            )
        )

    time_gate_final_abs_sums: list[float] = []
    geo_projection_final_abs_sums: list[float] = []
    for layer_idx, (gamma, time_gate, projection) in enumerate(
        zip(reaction_gammas, time_gates, geo_projections)
    ):
        if not torch.equal(gamma.detach(), torch.zeros_like(gamma)):
            raise RuntimeError(
                f"reaction_latent_gammas.{layer_idx} must be exactly zero"
            )
        final_gate = time_gate[-1]
        final_gate_abs_sum = float(
            final_gate.weight.detach().float().abs().sum().cpu()
            + final_gate.bias.detach().float().abs().sum().cpu()
        )
        time_gate_final_abs_sums.append(final_gate_abs_sum)
        if final_gate_abs_sum != 0.0:
            raise RuntimeError(
                f"reaction time gate {layer_idx} final weight/bias are not zero"
            )
        final_projection = projection[-1]
        projection_abs_sum = float(
            final_projection.weight.detach().float().abs().sum().cpu()
            + final_projection.bias.detach().float().abs().sum().cpu()
        )
        geo_projection_final_abs_sums.append(projection_abs_sum)
        if projection_abs_sum <= 0.0:
            raise RuntimeError(
                f"reaction GeoProjection {layer_idx} was zero-initialized"
            )

    axial_abs_sum = parameter_abs_sum(axial_builder)
    reaction_attention_abs_sum = parameter_abs_sum(reaction_attention)
    bond_head_abs_sum = parameter_abs_sum(bond_head)
    if min(
        axial_abs_sum,
        reaction_attention_abs_sum,
        bond_head_abs_sum,
    ) <= 0.0:
        raise RuntimeError(
            "a normally initialized static-reaction branch has all-zero "
            "parameters"
        )
    return {
        "static_reaction_initialization_verified": True,
        "initial_gamma_mem": float(gamma_mem.detach().float().cpu()),
        "initial_reaction_gammas": [
            float(gamma.detach().float().cpu()) for gamma in reaction_gammas
        ],
        "time_gate_final_abs_sums": time_gate_final_abs_sums,
        "geo_projection_final_abs_sums": geo_projection_final_abs_sums,
        "axial_builder_parameter_abs_sum": axial_abs_sum,
        "reaction_attention_parameter_abs_sum": reaction_attention_abs_sum,
        "bond_head_parameter_abs_sum": bond_head_abs_sum,
    }


def _filter_init_state_for_model(
    model: torch.nn.Module,
    state: dict[str, torch.Tensor],
    *,
    include_prefixes: tuple[str, ...] = (),
    exclude_prefixes: tuple[str, ...] = (),
    filter_mismatched_shapes: bool = False,
    allowed_shape_mismatch_prefixes: tuple[str, ...] = (),
) -> tuple[dict[str, torch.Tensor], list[str], list[tuple[str, tuple[int, ...], tuple[int, ...]]]]:
    target = model.state_dict()
    compatible: dict[str, torch.Tensor] = {}
    unexpected: list[str] = []
    skipped_shape: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []
    for name, tensor in state.items():
        if include_prefixes and not _prefix_match(str(name), include_prefixes):
            continue
        if exclude_prefixes and _prefix_match(str(name), exclude_prefixes):
            continue
        if name not in target:
            unexpected.append(str(name))
            continue
        if tuple(target[name].shape) != tuple(tensor.shape):
            skipped_shape.append((str(name), tuple(tensor.shape), tuple(target[name].shape)))
            if not filter_mismatched_shapes:
                compatible[str(name)] = tensor
            elif allowed_shape_mismatch_prefixes and not _prefix_match(str(name), allowed_shape_mismatch_prefixes):
                raise RuntimeError(
                    "init checkpoint has disallowed shape mismatch: "
                    f"{name}: checkpoint={tuple(tensor.shape)} model={tuple(target[name].shape)}"
                )
            continue
        compatible[str(name)] = tensor
    return compatible, unexpected, skipped_shape


def initialize_model_from_checkpoint(
    model: torch.nn.Module,
    *,
    path: Path,
    key: str = "model",
    strict: bool = True,
    filter_mismatched_shapes: bool = False,
    include_prefixes: tuple[str, ...] = (),
    exclude_prefixes: tuple[str, ...] = (),
    allowed_missing_prefixes: tuple[str, ...] = (),
    allowed_unexpected_prefixes: tuple[str, ...] = (),
    allowed_shape_mismatch_prefixes: tuple[str, ...] = (),
) -> dict[str, Any]:
    state = _checkpoint_state_from_path(path, key)
    if filter_mismatched_shapes or include_prefixes or exclude_prefixes:
        state, unexpected_filtered, skipped_shape = _filter_init_state_for_model(
            model,
            state,
            include_prefixes=include_prefixes,
            exclude_prefixes=exclude_prefixes,
            filter_mismatched_shapes=filter_mismatched_shapes,
            allowed_shape_mismatch_prefixes=allowed_shape_mismatch_prefixes,
        )
    else:
        unexpected_filtered = []
        skipped_shape = []
    missing, unexpected = model.load_state_dict(state, strict=strict)
    unexpected = list(unexpected) + list(unexpected_filtered)
    if not strict:
        bad_missing = [
            name
            for name in missing
            if not include_prefixes or _prefix_match(str(name), include_prefixes)
            if not allowed_missing_prefixes or not _prefix_match(str(name), allowed_missing_prefixes)
        ]
        bad_unexpected = [
            name
            for name in unexpected
            if not allowed_unexpected_prefixes or not _prefix_match(str(name), allowed_unexpected_prefixes)
        ]
        if bad_missing or bad_unexpected:
            raise RuntimeError(
                "init_model_from non-strict load has disallowed key mismatch: "
                f"missing={bad_missing[:16]} unexpected={bad_unexpected[:16]}"
            )
    return {
        "missing": list(missing),
        "unexpected": list(unexpected),
        "skipped_shape": skipped_shape,
        "loaded_key_count": len(state),
    }


def initialize_hierarchical_interaction_scorer(
    model: torch.nn.Module,
    spec: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Load a standalone set-scorer checkpoint into the nested residual."""

    if not spec:
        return {}
    path = Path(str(spec.get("path", "")))
    if not path.exists():
        raise FileNotFoundError(
            f"train.hierarchical_interaction_init.path does not exist: {path}"
        )
    head = getattr(model, "ts_feasibility_head", None)
    scorer = getattr(head, "hierarchical_interaction_set_scorer", None)
    if scorer is None:
        raise RuntimeError(
            "train.hierarchical_interaction_init requires the hierarchical "
            "interaction set residual to be enabled"
        )
    key = str(spec.get("key", "model"))
    strict = bool(spec.get("strict", True))
    state = _checkpoint_state_from_path(path, key)
    state = {
        (str(name)[len("module.") :] if str(name).startswith("module.") else str(name)): value
        for name, value in state.items()
    }
    missing, unexpected = scorer.load_state_dict(state, strict=strict)
    return {
        "label": "hierarchical_interaction",
        "path": str(path),
        "key": key,
        "strict": strict,
        "loaded_key_count": len(state),
        "missing": list(missing),
        "unexpected": list(unexpected),
    }


def apply_init_scalar_parameter_values(
    model: torch.nn.Module,
    configured_values: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    """Apply explicit scalar-parameter overrides after warm-start loading."""
    if configured_values is None:
        return []
    if not isinstance(configured_values, Mapping):
        raise TypeError("train.init_scalar_parameter_values must be a mapping")

    parameters = dict(model.named_parameters())
    applied: list[dict[str, Any]] = []
    with torch.no_grad():
        for name, configured_value in configured_values.items():
            if not isinstance(name, str) or not name:
                raise TypeError(
                    "train.init_scalar_parameter_values keys must be non-empty parameter names"
                )
            parameter = parameters.get(name)
            if parameter is None:
                raise KeyError(
                    "train.init_scalar_parameter_values parameter does not exist: "
                    f"{name}"
                )
            if parameter.ndim != 0:
                raise ValueError(
                    "train.init_scalar_parameter_values only supports scalar parameters: "
                    f"{name} has shape {tuple(parameter.shape)}"
                )
            value = float(configured_value)
            if not math.isfinite(value):
                raise ValueError(
                    "train.init_scalar_parameter_values requires finite values: "
                    f"{name}={configured_value!r}"
                )
            previous_value = float(parameter.detach().item())
            parameter.fill_(value)
            applied.append(
                {
                    "name": name,
                    "previous_value": previous_value,
                    "configured_value": value,
                    "applied_value": float(parameter.detach().item()),
                }
            )
    return applied


def audit_corrector_predecessor_gate_load(
    model: torch.nn.Module,
    *,
    path: Path,
    key: str = "model",
) -> dict[str, Any]:
    """Verify learned predecessor gates were copied bit-for-bit.

    The corrector is attached to a trained memres-attenbond checkpoint.  Its
    inherited memory/reaction gates must therefore keep the learned values,
    while only the newly introduced corrector application gate starts closed.
    This audit catches accidental exclusions, reinitialization, or loading a
    checkpoint that already contains a corrector branch.
    """

    base = model.module if hasattr(model, "module") else model
    if not bool(getattr(base, "use_path_barrier_corrector", False)):
        return {}
    checkpoint_state = _checkpoint_state_from_path(path, key)
    if any(
        str(name).startswith(("path_corrector.", "path_corrector_time_gate."))
        for name in checkpoint_state
    ):
        raise RuntimeError(
            "ZymPro-corrector initializer must be the memres-attenbond "
            "predecessor and must not already contain corrector parameters"
        )

    inherited_prefixes = (
        "memory.gamma_mem",
        "ts.reaction_latent_gammas.",
        "ts.reaction_latent_time_gates.",
    )
    inherited_names = sorted(
        str(name)
        for name in checkpoint_state
        if str(name) == inherited_prefixes[0]
        or str(name).startswith(inherited_prefixes[1:])
    )
    if "memory.gamma_mem" not in inherited_names:
        raise RuntimeError(
            "corrector predecessor checkpoint is missing learned "
            "memory.gamma_mem"
        )
    if not any(name.startswith(inherited_prefixes[1]) for name in inherited_names):
        raise RuntimeError(
            "corrector predecessor checkpoint is missing learned reaction "
            "latent gamma gates"
        )
    if not any(name.startswith(inherited_prefixes[2]) for name in inherited_names):
        raise RuntimeError(
            "corrector predecessor checkpoint is missing learned reaction "
            "latent time gates"
        )

    model_state = base.state_dict()
    unexpected_from_checkpoint = sorted(set(checkpoint_state) - set(model_state))
    new_model_names = sorted(set(model_state) - set(checkpoint_state))
    disallowed_new_names = [
        name
        for name in new_model_names
        if not name.startswith(("path_corrector.", "path_corrector_time_gate."))
    ]
    missing_corrector_prefixes = [
        prefix
        for prefix in ("path_corrector.", "path_corrector_time_gate.")
        if not any(name.startswith(prefix) for name in new_model_names)
    ]
    shared_names = sorted(set(checkpoint_state) & set(model_state))
    mismatched_shared = []
    for name in shared_names:
        expected = checkpoint_state[name].detach().cpu()
        actual = model_state[name].detach().cpu()
        if not torch.equal(actual, expected):
            mismatched_shared.append(name)
    if (
        unexpected_from_checkpoint
        or disallowed_new_names
        or missing_corrector_prefixes
        or mismatched_shared
    ):
        raise RuntimeError(
            "corrector predecessor state was not loaded bit-for-bit with only "
            "the two new corrector prefixes missing: "
            f"unexpected={unexpected_from_checkpoint[:16]} "
            f"disallowed_new={disallowed_new_names[:16]} "
            f"missing_corrector_prefixes={missing_corrector_prefixes} "
            f"mismatched_shared={mismatched_shared[:16]}"
        )

    corrector_gate = getattr(base, "path_corrector_time_gate", None)
    gamma_corrector = getattr(corrector_gate, "gamma_corrector", None)
    time_gate = getattr(corrector_gate, "time_gate", None)
    final_layer = time_gate[-1] if time_gate is not None else None
    new_gate_tensors = {
        "path_corrector_time_gate.gamma_corrector": gamma_corrector,
        "path_corrector_time_gate.time_gate.final.weight": getattr(
            final_layer, "weight", None
        ),
        "path_corrector_time_gate.time_gate.final.bias": getattr(
            final_layer, "bias", None
        ),
    }
    invalid_new_gates = [
        name
        for name, tensor in new_gate_tensors.items()
        if not torch.is_tensor(tensor)
        or not torch.equal(tensor.detach(), torch.zeros_like(tensor))
    ]
    if invalid_new_gates:
        raise RuntimeError(
            "new corrector gate must remain exactly zero after predecessor "
            f"loading: invalid={invalid_new_gates}"
        )
    return {
        "corrector_predecessor_gate_load_verified": True,
        "shared_tensor_count": len(shared_names),
        "new_corrector_tensor_count": len(new_model_names),
        "unexpected_tensor_count": 0,
        "mismatched_shared_tensor_count": 0,
        "inherited_gate_tensor_count": len(inherited_names),
        "new_corrector_gate_tensor_count": len(new_gate_tensors),
    }


def zero_force_use_loss(model: torch.nn.Module, *, enabled: bool) -> torch.Tensor | None:
    if not enabled:
        return None
    base = model.module if hasattr(model, "module") else model
    zero: torch.Tensor | None = None
    for param in base.parameters():
        if not param.requires_grad:
            continue
        if param.numel() == 0:
            continue
        term = param.reshape(-1)[0] * 0.0
        zero = term if zero is None else zero + term
    return zero


def freeze_zero_weight_aux_heads(model: torch.nn.Module, cfg: dict[str, Any], rank: int) -> None:
    train_cfg = cfg.get("train", {}) or {}
    if not bool(train_cfg.get("freeze_zero_weight_aux_heads", False)):
        return
    loss_cfg = cfg.get("loss", {}) or {}
    head_weights = {
        "coord_residual_head": float(loss_cfg.get("lambda_coord", train_cfg.get("lambda_coord", 0.0)) or 0.0),
    }
    frozen: list[tuple[str, int]] = []
    for module_name, weight in head_weights.items():
        if weight > 0.0 or not hasattr(model, module_name):
            continue
        module = getattr(model, module_name)
        if module is None:
            continue
        count = 0
        for param in module.parameters():
            if param.requires_grad:
                count += int(param.numel())
                param.requires_grad_(False)
        if count:
            frozen.append((module_name, count))
    if frozen:
        rank0_print(rank, "startup: froze zero-weight aux heads " + ", ".join(f"{name}={count}" for name, count in frozen))


def freeze_unused_ts_parameters(model: torch.nn.Module, cfg: dict[str, Any], rank: int) -> None:
    train_cfg = cfg.get("train", {}) or {}
    if not bool(train_cfg.get("freeze_unused_ts_parameters", False)):
        return
    module_paths = [
        "reactant_unimol2_encoder.model.movement_pred_head",
        "memory.atom_feature_embedder.aromatic_emb",
    ]
    ts_module = getattr(model, "ts", None)
    if not bool(getattr(ts_module, "use_enzyme_pair_context", False)):
        module_paths.append("memory.proj_bee")
    frozen: list[tuple[str, int]] = []
    for module_path in module_paths:
        module: Any = model
        for part in module_path.split("."):
            module = getattr(module, part, None)
            if module is None:
                break
        if module is None:
            continue
        count = 0
        for param in module.parameters():
            if param.requires_grad:
                count += int(param.numel())
                param.requires_grad_(False)
        if count:
            frozen.append((module_path, count))
    if frozen:
        rank0_print(rank, "startup: froze unused TS parameters " + ", ".join(f"{name}={count}" for name, count in frozen))


def freeze_parameters_except_prefixes(model: torch.nn.Module, cfg: dict[str, Any], rank: int) -> None:
    train_cfg = cfg.get("train", {}) or {}
    raw_prefixes = train_cfg.get("trainable_parameter_prefixes", None)
    if raw_prefixes is None:
        raw_prefixes = train_cfg.get("only_train_parameter_prefixes", None)
    if not raw_prefixes:
        return
    prefixes = tuple(str(prefix) for prefix in raw_prefixes if str(prefix))
    if not prefixes:
        return
    frozen_prefixes = tuple(
        str(prefix)
        for prefix in train_cfg.get("frozen_parameter_prefixes", ())
        if str(prefix)
    )
    frozen_count = 0
    kept_count = 0
    kept_names: list[str] = []
    for name, param in model.named_parameters():
        if frozen_prefixes and name.startswith(frozen_prefixes):
            if param.requires_grad:
                frozen_count += int(param.numel())
                param.requires_grad_(False)
            continue
        if name.startswith(prefixes):
            if param.requires_grad:
                kept_count += int(param.numel())
                if len(kept_names) < 8:
                    kept_names.append(name)
            continue
        if param.requires_grad:
            frozen_count += int(param.numel())
            param.requires_grad_(False)
    if kept_count <= 0:
        raise RuntimeError(f"trainable_parameter_prefixes matched no trainable parameters: {prefixes}")
    rank0_print(
        rank,
        "startup: trainable prefixes "
        f"{list(prefixes)} kept_params={kept_count} frozen_params={frozen_count} examples={kept_names}",
    )


def validate_exact_trainable_parameter_contract(
    model: torch.nn.Module,
    cfg: dict[str, Any],
    *,
    optimizer: Any | None = None,
) -> dict[str, Any]:
    """Fail closed when a run declares an exact trainable-prefix partition.

    ``freeze_parameters_except_prefixes`` deliberately preserves historical
    permissive behaviour.  Formal frozen-backbone runs can opt into this
    stronger audit so that every parameter below an allowed prefix is
    trainable, every other parameter is frozen, and (after optimizer
    construction) the optimizer owns exactly that same set.
    """

    train_cfg = cfg.get("train", {}) or {}
    if not bool(train_cfg.get("require_exact_trainable_parameter_contract", False)):
        return {}
    raw_prefixes = train_cfg.get("trainable_parameter_prefixes", None)
    if raw_prefixes is None:
        raw_prefixes = train_cfg.get("only_train_parameter_prefixes", None)
    prefixes = tuple(
        dict.fromkeys(str(prefix) for prefix in (raw_prefixes or []) if str(prefix))
    )
    if not prefixes:
        raise RuntimeError(
            "require_exact_trainable_parameter_contract=true requires "
            "train.trainable_parameter_prefixes"
        )

    frozen_prefixes = tuple(
        dict.fromkeys(
            str(prefix)
            for prefix in train_cfg.get("frozen_parameter_prefixes", ())
            if str(prefix)
        )
    )
    named_parameters = list(model.named_parameters())
    matched_by_prefix = {
        prefix: [name for name, _ in named_parameters if name.startswith(prefix)]
        for prefix in prefixes
    }
    empty_prefixes = [prefix for prefix, names in matched_by_prefix.items() if not names]
    unexpected_trainable = [
        name
        for name, parameter in named_parameters
        if parameter.requires_grad and not name.startswith(prefixes)
    ]
    incorrectly_frozen = [
        name
        for name, parameter in named_parameters
        if name.startswith(prefixes)
        and not parameter.requires_grad
        and not (frozen_prefixes and name.startswith(frozen_prefixes))
    ]
    if empty_prefixes or unexpected_trainable or incorrectly_frozen:
        raise RuntimeError(
            "exact trainable-prefix parameter contract failed: "
            f"empty_prefixes={empty_prefixes} "
            f"unexpected_trainable={unexpected_trainable[:16]} "
            f"incorrectly_frozen={incorrectly_frozen[:16]}"
        )

    trainable = {
        id(parameter): name
        for name, parameter in named_parameters
        if parameter.requires_grad
    }
    optimizer_parameter_count: int | None = None
    if optimizer is not None:
        optimizer_parameters = [
            parameter
            for group in optimizer.param_groups
            for parameter in group.get("params", [])
        ]
        optimizer_ids = [id(parameter) for parameter in optimizer_parameters]
        duplicate_optimizer_ids = sorted(
            parameter_id
            for parameter_id, count in Counter(optimizer_ids).items()
            if count != 1
        )
        optimizer_id_set = set(optimizer_ids)
        missing_from_optimizer = [
            name for parameter_id, name in trainable.items() if parameter_id not in optimizer_id_set
        ]
        unexpected_in_optimizer = [
            name
            for name, parameter in named_parameters
            if id(parameter) in optimizer_id_set and id(parameter) not in trainable
        ]
        unknown_optimizer_ids = sorted(optimizer_id_set - {id(parameter) for _, parameter in named_parameters})
        if (
            duplicate_optimizer_ids
            or missing_from_optimizer
            or unexpected_in_optimizer
            or unknown_optimizer_ids
        ):
            raise RuntimeError(
                "exact trainable-prefix optimizer contract failed: "
                f"duplicate_parameter_count={len(duplicate_optimizer_ids)} "
                f"missing_from_optimizer={missing_from_optimizer[:16]} "
                f"unexpected_in_optimizer={unexpected_in_optimizer[:16]} "
                f"unknown_optimizer_parameter_count={len(unknown_optimizer_ids)}"
            )
        optimizer_parameter_count = len(optimizer_parameters)

    return {
        "prefixes": list(prefixes),
        "trainable_parameter_tensor_count": len(trainable),
        "trainable_parameter_numel": sum(
            int(parameter.numel())
            for _, parameter in named_parameters
            if parameter.requires_grad
        ),
        "optimizer_parameter_tensor_count": optimizer_parameter_count,
        "verified": True,
    }


def prune_checkpoints(
    out_dir: Path,
    keep: int,
    *,
    protected_names: tuple[str, ...] = (),
) -> None:
    if keep <= 0:
        return
    protected = set(str(name) for name in protected_names)
    ckpts = sorted(
        path
        for path in out_dir.glob("checkpoint_step*.pt")
        if path.name not in protected
    )
    for path in ckpts[:-keep]:
        path.unlink(missing_ok=True)


def latest_checkpoint(out_dir: Path) -> Path | None:
    ckpts = sorted(out_dir.glob("checkpoint_step*.pt"))
    if ckpts:
        return ckpts[-1]
    last = out_dir / "last.pt"
    return last if last.exists() else None


def verify_fresh_formal_output_directory(
    output_dir: Path,
    *,
    resume_path: Path | None,
    enabled: bool,
) -> None:
    """Atomically claim a never-before-created joint-v4 output path."""

    if not enabled or resume_path is not None:
        return
    output_dir = Path(output_dir)
    try:
        # This is the ownership claim.  Do not split it into exists()+mkdir():
        # two launchers must race on the same atomic filesystem operation, and
        # exactly one is allowed to create the run directory.
        output_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise RuntimeError(
            "fresh joint-e2e-v4 launch requires the TS output directory "
            "to be completely absent; an existing path, including an empty "
            "directory, is treated as an already-claimed run. Use a "
            "provenance-verified explicit --resume for that run: "
            f"{output_dir}"
        ) from exc
    except OSError as exc:
        raise RuntimeError(
            "fresh joint-e2e-v4 launch could not atomically claim its "
            f"TS output directory: {output_dir}: {exc}"
        ) from exc


def split_indices(n_items: int, cfg: dict[str, Any], seed: int) -> dict[str, list[int]]:
    split_cfg = cfg.get("split", {})
    train_ratio = float(split_cfg.get("train", 0.8))
    val_ratio = float(split_cfg.get("val", 0.1))
    test_ratio = float(split_cfg.get("test", 0.1))
    total = train_ratio + val_ratio + test_ratio
    if total <= 0:
        raise ValueError("split ratios must sum to a positive number")
    train_ratio, val_ratio, test_ratio = train_ratio / total, val_ratio / total, test_ratio / total
    rng = np.random.default_rng(int(split_cfg.get("seed", seed)))
    indices = np.arange(n_items, dtype=np.int64)
    rng.shuffle(indices)
    n_train = int(round(n_items * train_ratio))
    n_val = int(round(n_items * val_ratio))
    n_train = min(max(n_train, 1), max(n_items - 2, 1))
    n_val = min(max(n_val, 1), max(n_items - n_train - 1, 1))
    n_test = n_items - n_train - n_val
    if n_test <= 0:
        n_test = 1
        if n_val > 1:
            n_val -= 1
        else:
            n_train -= 1
    return {
        "train": indices[:n_train].astype(int).tolist(),
        "val": indices[n_train : n_train + n_val].astype(int).tolist(),
        "test": indices[n_train + n_val :].astype(int).tolist(),
    }


def _split_dataset_fingerprint(dataset: Any) -> str | None:
    records = getattr(dataset, "records", None)
    if records is None:
        return None
    digest = hashlib.sha256()
    for idx, record in enumerate(records):
        mapped = str(record.get("mapped") or record.get("unmapped") or record.get("work_id"))
        if ">>" in mapped:
            reactant_text = mapped.split(">>", 1)[0]
        elif mapped.count(">") == 2:
            reactant_text = mapped.split(">")[0]
        else:
            reactant_text = mapped
        reactant_key = hashlib.sha1(reactant_text.strip().encode("utf-8")).hexdigest()
        digest.update(
            f"{idx}\t{int(record['work_id'])}\t{record.get('ekey', '')}\t{reactant_key}\n".encode("utf-8")
        )
    return digest.hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


FORMAL_RUN_MANIFEST_SCHEMA = (
    "zympro_memres_attenbond_staticzer_v2_pipeline_manifest_v1"
)
ENERGYPROFILE_V3_CONFIG_SCHEMA = "zympro_corrector_energyprofile_v3_ts_v1"
CORRECTOR_JOINT_E2E_V4_CONFIG_SCHEMA = (
    "zympro_corrector_joint_e2e_v4_ts_v1"
)
CORRECTOR_JOINT_E2E_V4_FORMAL_RUN_MANIFEST_SCHEMA = (
    "zympro_corrector_joint_e2e_v4_pipeline_manifest_v1"
)
FORMAL_CHECKPOINT_PROVENANCE_KEYS = (
    "run_identity_sha256",
    "config_sha256",
    "base_ckpt_sha256",
    "source_manifest_sha256",
)
CORRECTOR_JOINT_E2E_V4_CHECKPOINT_PROVENANCE_KEYS = (
    "run_identity_sha256",
    "config_sha256",
    "source_manifest_sha256",
    "code_manifest_sha256",
    "output_identity_sha256",
)
EXPLICIT_SAME_RUN_RECOVERY_SCHEMA = (
    "zympro_corrector_energyprofile_v3_re_same_run_recovery_v1"
)


def _canonical_json_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _require_sha256(value: Any, *, name: str) -> str:
    normalized = str(value or "").lower()
    if re.fullmatch(r"[0-9a-f]{64}", normalized) is None:
        raise RuntimeError(f"{name} must be a lowercase SHA256 digest")
    return normalized


def _nested_state_sha256(value: Any) -> str:
    """Deterministically hash optimizer/checkpoint state across CPU/GPU.

    This deliberately ignores tensor device but binds dtype, shape and bytes.
    Optimizer ``load_state_dict`` moves moments to parameter devices, so a
    device-independent digest lets recovery prove that the loaded moments are
    exactly the checkpoint moments rather than a freshly initialized state.
    """

    digest = hashlib.sha256()

    def update(item: Any) -> None:
        if torch.is_tensor(item):
            tensor = item.detach().cpu().contiguous()
            digest.update(b"tensor\0")
            digest.update(str(tuple(tensor.shape)).encode("utf-8"))
            digest.update(b"\0")
            digest.update(str(tensor.dtype).encode("utf-8"))
            digest.update(b"\0")
            digest.update(tensor.numpy().tobytes())
            return
        if isinstance(item, dict):
            digest.update(b"dict\0")
            for key in sorted(item, key=lambda raw: (type(raw).__name__, repr(raw))):
                update(key)
                update(item[key])
            digest.update(b"enddict\0")
            return
        if isinstance(item, (list, tuple)):
            digest.update(b"list\0" if isinstance(item, list) else b"tuple\0")
            for nested in item:
                update(nested)
            digest.update(b"endseq\0")
            return
        if item is None:
            digest.update(b"none\0")
            return
        if isinstance(item, bool):
            digest.update(b"bool\0" + (b"1" if item else b"0") + b"\0")
            return
        if isinstance(item, int):
            digest.update(f"int\0{item}\0".encode("utf-8"))
            return
        if isinstance(item, float):
            digest.update(f"float\0{item.hex()}\0".encode("utf-8"))
            return
        if isinstance(item, str):
            digest.update(b"str\0")
            digest.update(item.encode("utf-8"))
            digest.update(b"\0")
            return
        raise TypeError(f"unsupported nested checkpoint state type: {type(item)!r}")

    update(value)
    return digest.hexdigest()


def verify_explicit_same_run_recovery_audit(
    audit_path: Path,
    *,
    config_path: Path,
    cfg: dict[str, Any],
    output_dir: Path,
    resume_path: Path | None,
    world_size: int,
) -> dict[str, Any]:
    """Verify the immutable, R+E-only emergency recovery ledger.

    The canonical R+E YAML intentionally forbids ordinary resume and is also
    embedded verbatim in every checkpoint used by the locked selector.  This
    narrow path preserves that YAML while requiring an explicit checkpoint and
    an independently frozen audit that binds every mutable input.  It is not an
    automatic-resume escape hatch and cannot be used for a different run.
    """

    if not audit_path.is_absolute():
        raise RuntimeError("--same-run-recovery-audit must be an absolute path")
    audit_path = audit_path.resolve()
    if not audit_path.is_file():
        raise RuntimeError(f"same-run recovery audit does not exist: {audit_path}")
    try:
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cannot read same-run recovery audit: {audit_path}") from exc
    if not isinstance(audit, dict):
        raise RuntimeError("same-run recovery audit must contain a JSON object")
    if (
        audit.get("schema") != EXPLICIT_SAME_RUN_RECOVERY_SCHEMA
        or audit.get("status") != "ready"
    ):
        raise RuntimeError("same-run recovery audit has wrong schema/status")
    if resume_path is None:
        raise RuntimeError("same-run recovery requires an explicit --resume checkpoint")
    if bool(audit.get("automatic_resume", True)):
        raise RuntimeError("same-run recovery audit must forbid automatic resume")

    canonical = audit.get("canonical_config")
    checkpoint_info = audit.get("resume_checkpoint")
    events_info = audit.get("events")
    loader_info = audit.get("loader_contract")
    frozen_info = audit.get("frozen_contract")
    launch_info = audit.get("launch_contract")
    rng_info = audit.get("rng_contract")
    recovered_eval_info = audit.get("recovered_eval_state")
    preserved_info = audit.get("preserved_artifacts")
    if not all(
        isinstance(item, dict)
        for item in (
            canonical,
            checkpoint_info,
            events_info,
            loader_info,
            frozen_info,
            launch_info,
            rng_info,
            recovered_eval_info,
            preserved_info,
        )
    ):
        raise RuntimeError("same-run recovery audit lacks required mappings")
    assert isinstance(canonical, dict)
    assert isinstance(checkpoint_info, dict)
    assert isinstance(events_info, dict)
    assert isinstance(loader_info, dict)
    assert isinstance(frozen_info, dict)
    assert isinstance(launch_info, dict)
    assert isinstance(rng_info, dict)
    assert isinstance(recovered_eval_info, dict)
    assert isinstance(preserved_info, dict)

    config_path = config_path.resolve()
    output_dir = output_dir.resolve()
    resume_path = resume_path.resolve()
    expected_config_path = Path(str(canonical.get("path", ""))).resolve()
    expected_output_dir = Path(str(audit.get("output_dir", ""))).resolve()
    expected_resume_path = Path(str(checkpoint_info.get("path", ""))).resolve()
    if config_path != expected_config_path:
        raise RuntimeError(
            "same-run recovery config path mismatch: "
            f"expected={expected_config_path} actual={config_path}"
        )
    if output_dir != expected_output_dir:
        raise RuntimeError(
            "same-run recovery output directory mismatch: "
            f"expected={expected_output_dir} actual={output_dir}"
        )
    if resume_path != expected_resume_path or resume_path.parent != output_dir:
        raise RuntimeError("same-run recovery checkpoint path/output directory mismatch")
    if re.fullmatch(r"checkpoint_step[0-9]{8}\.pt", resume_path.name) is None:
        raise RuntimeError("same-run recovery accepts only an explicit periodic checkpoint")

    expected_config_sha = _require_sha256(
        canonical.get("sha256"), name="same-run recovery canonical config sha256"
    )
    if _file_sha256(config_path) != expected_config_sha:
        raise RuntimeError("same-run recovery canonical config digest changed")
    expected_checkpoint_sha = _require_sha256(
        checkpoint_info.get("sha256"), name="same-run recovery checkpoint sha256"
    )
    if _file_sha256(resume_path) != expected_checkpoint_sha:
        raise RuntimeError("same-run recovery checkpoint digest changed")

    checkpoint = torch.load(resume_path, map_location="cpu")
    if not isinstance(checkpoint, dict) or checkpoint.get("config") != cfg:
        raise RuntimeError(
            "same-run recovery checkpoint embedded config differs from canonical YAML"
        )
    resume_step = int(checkpoint.get("step", -1))
    if resume_step != int(checkpoint_info.get("step", -2)) or resume_step <= 0:
        raise RuntimeError("same-run recovery checkpoint step mismatch")
    model_state = checkpoint.get("model")
    ema_state = checkpoint.get("ema_model")
    optimizer_state = checkpoint.get("optimizer")
    if not all(isinstance(item, dict) and item for item in (model_state, ema_state, optimizer_state)):
        raise RuntimeError("same-run recovery requires model, EMA, and optimizer state")
    assert isinstance(model_state, dict)
    assert isinstance(ema_state, dict)
    assert isinstance(optimizer_state, dict)
    state_digests = {
        "model_sha256": hash_state_prefixes(model_state, ("",)),
        "ema_sha256": hash_state_prefixes(ema_state, ("",)),
        "optimizer_sha256": _nested_state_sha256(optimizer_state),
    }
    digest_mismatches = {
        key: {"expected": checkpoint_info.get(key), "actual": value}
        for key, value in state_digests.items()
        if checkpoint_info.get(key) != value
    }
    if digest_mismatches:
        raise RuntimeError(
            f"same-run recovery checkpoint state digest mismatch: {digest_mismatches}"
        )
    optimizer_inner = optimizer_state.get("state")
    if not isinstance(optimizer_inner, dict) or len(optimizer_inner) != int(
        checkpoint_info.get("optimizer_state_count", -1)
    ):
        raise RuntimeError("same-run recovery optimizer-state count mismatch")

    prefixes = tuple(str(item) for item in frozen_info.get("prefixes", ()))
    expected_frozen = _require_sha256(
        frozen_info.get("expected_sha256"), name="same-run recovery frozen digest"
    )
    raw_frozen = hash_state_prefixes(model_state, prefixes)
    ema_frozen = hash_state_prefixes(ema_state, prefixes)
    if raw_frozen != expected_frozen or ema_frozen != expected_frozen:
        raise RuntimeError(
            "same-run recovery frozen model/EMA digest mismatch: "
            f"expected={expected_frozen} raw={raw_frozen} ema={ema_frozen}"
        )

    events_path = Path(str(events_info.get("path", ""))).resolve()
    if events_path != (output_dir / "events.jsonl").resolve() or not events_path.is_file():
        raise RuntimeError("same-run recovery events path is not canonical")
    expected_events_sha = _require_sha256(
        events_info.get("sha256"), name="same-run recovery events sha256"
    )
    if (
        _file_sha256(events_path) != expected_events_sha
        or events_path.stat().st_size != int(events_info.get("bytes", -1))
    ):
        raise RuntimeError("same-run recovery events prefix changed after audit")
    archive_path = Path(str(events_info.get("archive_path", ""))).resolve()
    if not archive_path.is_file() or _file_sha256(archive_path) != _require_sha256(
        events_info.get("archive_sha256"), name="same-run recovery events archive sha256"
    ):
        raise RuntimeError("same-run recovery events archive is missing or changed")
    for key in ("best", "best_auc", "early_stop_state", "run_config", "splits"):
        item = preserved_info.get(key)
        if not isinstance(item, dict):
            raise RuntimeError(f"same-run recovery preserved artifact is missing: {key}")
        source = Path(str(item.get("source_path", ""))).resolve()
        archive = Path(str(item.get("archive_path", ""))).resolve()
        source_sha = _require_sha256(
            item.get("source_sha256_at_prepare"),
            name=f"same-run recovery {key} source sha256",
        )
        archive_sha = _require_sha256(
            item.get("archive_sha256"),
            name=f"same-run recovery {key} archive sha256",
        )
        if not source.is_file() or _file_sha256(source) != source_sha:
            raise RuntimeError(
                f"same-run recovery source artifact changed before launch: {source}"
            )
        if not archive.is_file() or _file_sha256(archive) != archive_sha:
            raise RuntimeError(
                f"same-run recovery archived artifact changed: {archive}"
            )
        if source_sha != archive_sha:
            raise RuntimeError(
                f"same-run recovery archive is not byte-identical: {key}"
            )

    expected_world_size = int(loader_info.get("world_size", -1))
    if world_size != expected_world_size or world_size != int(launch_info.get("nproc", -1)):
        raise RuntimeError(
            f"same-run recovery world size mismatch: expected={expected_world_size} actual={world_size}"
        )
    visible = str(os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    if visible != str(launch_info.get("cuda_visible_devices", "")) or visible != "0,1":
        raise RuntimeError(
            "same-run recovery is pinned to physical GPUs 0,1; "
            f"CUDA_VISIBLE_DEVICES={visible!r}"
        )
    if (
        launch_info.get("force_optimizer_load") is not True
        or launch_info.get("require_ema_load") is not True
        or launch_info.get("recover_eval_state_from_events") is not True
        or launch_info.get("preserve_canonical_config") is not True
        or rng_info.get("checkpoint_rng_state_present") is not False
        or rng_info.get("future_trajectory_bitwise_identical") is not False
        or not str(rng_info.get("disclosure", "")).strip()
    ):
        raise RuntimeError("same-run recovery launch/RNG disclosure contract changed")

    ledger_path = Path(str(audit.get("ledger_path", ""))).resolve()
    if not ledger_path.is_file():
        raise RuntimeError("same-run recovery ledger does not exist")
    ledger_lines = ledger_path.read_text(encoding="utf-8").splitlines()
    if not ledger_lines:
        raise RuntimeError("same-run recovery ledger is empty")
    parsed_ledger: list[dict[str, Any]] = []
    for line_number, line in enumerate(ledger_lines, 1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"same-run recovery ledger line {line_number} is invalid"
            ) from exc
        if not isinstance(row, dict):
            raise RuntimeError(
                f"same-run recovery ledger line {line_number} is not a mapping"
            )
        parsed_ledger.append(row)
    audit_sha256 = _file_sha256(audit_path)
    prepared_matches = [
        row
        for row in parsed_ledger
        if row.get("event") == "prepared"
        and row.get("audit_sha256") == audit_sha256
    ]
    if len(prepared_matches) != 1:
        raise RuntimeError("same-run recovery ledger is not bound to its audit")
    prepared = prepared_matches[0]
    recovery_index = int(audit.get("recovery_index", prepared.get("recovery_index", 1)))
    if recovery_index <= 0 or int(prepared.get("recovery_index", recovery_index)) != recovery_index:
        raise RuntimeError("same-run recovery index is invalid or disagrees with ledger")

    return {
        "audit_path": str(audit_path),
        "audit_sha256": _file_sha256(audit_path),
        "ledger_path": str(ledger_path),
        "resume_checkpoint_path": str(resume_path),
        "resume_checkpoint_sha256": expected_checkpoint_sha,
        "resume_step": resume_step,
        "optimizer_sha256": state_digests["optimizer_sha256"],
        "model_sha256": state_digests["model_sha256"],
        "ema_sha256": state_digests["ema_sha256"],
        "frozen_sha256": expected_frozen,
        "expected_loader_length": int(loader_info.get("loader_length", -1)),
        "expected_resume_epoch": int(loader_info.get("resume_epoch", -1)),
        "expected_resume_batch_offset": int(loader_info.get("resume_batch_offset", -1)),
        "expected_next_step": int(loader_info.get("next_step", -1)),
        "expected_best_step": int(
            recovered_eval_info.get("checkpoint_best_step", -1)
        ),
        "expected_bad_evals": int(recovered_eval_info.get("bad_evals", -1)),
        "expected_lr_plateau_bad": int(
            recovered_eval_info.get("lr_plateau_bad", -1)
        ),
        "protected_checkpoint_names": tuple(
            str(name) for name in launch_info.get("protected_checkpoint_names", ())
        ),
        "archived_run_config_path": str(
            launch_info.get("archived_run_config_path", "")
        ),
        "archived_splits_path": str(launch_info.get("archived_splits_path", "")),
        "rng_future_bitwise_identical": False,
        "recovery_index": recovery_index,
    }


def validate_path_corrector_startup_contract(
    data_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    loss_cfg: dict[str, Any],
    formal_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Normalize and fail closed on the corrector's formal run contract.

    ``data.residual_target_scale_A`` is the single authoritative unit
    conversion because it is used when the verified path cache is loaded.
    Model and loss values may be stated for auditability, but they must match
    that source exactly and are normalized to the same value before training.
    """

    if not bool(model_cfg.get("use_path_barrier_corrector", False)):
        return {}

    formal_cfg = dict(formal_cfg or {})
    formal_schema = str(formal_cfg.get("schema", "") or "")
    energyprofile_v3 = formal_schema == ENERGYPROFILE_V3_CONFIG_SCHEMA
    joint_e2e_v4 = formal_schema == CORRECTOR_JOINT_E2E_V4_CONFIG_SCHEMA
    discriminator_only = loss_cfg.get("ts_discriminator_only") is True
    energyprofile_strict = (energyprofile_v3 or joint_e2e_v4) and not discriminator_only
    if energyprofile_strict:
        if model_cfg.get("path_corrector_energy_profile_supervision") is not True:
            raise RuntimeError(
                "energy-supervised Corrector requires "
                "model.path_corrector_energy_profile_supervision=true"
            )
        if model_cfg.get("path_corrector_energy_auxiliary_only") is not True:
            raise RuntimeError(
                "energy-supervised Corrector requires "
                "model.path_corrector_energy_auxiliary_only=true"
            )
        gram_weight = float(
            loss_cfg.get("lambda_path_corrector_gram", 0.0) or 0.0
        )
        if not math.isfinite(gram_weight) or gram_weight <= 0.0:
            raise RuntimeError(
                "energy-supervised Corrector requires "
                "loss.lambda_path_corrector_gram > 0"
            )
        architecture_cfg = dict(
            formal_cfg.get("architecture_contract", {}) or {}
        )
        configured_energy_scale_fields = sorted(
            f"{section}.{key}"
            for section, values in (
                ("model", model_cfg),
                ("loss", loss_cfg),
                ("formal.architecture_contract", architecture_cfg),
            )
            for key in values
            if "energy_profile_scale" in str(key)
        )
        if configured_energy_scale_fields:
            raise RuntimeError(
                "energy-supervised Corrector forbids energy profile scale fields: "
                f"{configured_energy_scale_fields}"
            )

    requested_processes = {
        key: str(model_cfg[key]).strip().lower()
        for key in ("ts_geometry_process", "ts_diffusion_process")
        if model_cfg.get(key) is not None
    }
    non_ddpm = {
        key: value for key, value in requested_processes.items() if value != "ddpm"
    }
    if non_ddpm:
        raise RuntimeError(
            "ZymPro-corrector requires the sole standard Gaussian geometry "
            f"DDPM; non-DDPM process settings={non_ddpm}"
        )
    if str(model_cfg.get("predict_type", "epsilon")).strip().lower() != "x0_residual":
        raise RuntimeError(
            "ZymPro-corrector requires model.predict_type='x0_residual'"
        )
    if bool(model_cfg.get("use_reaction_mode_diffusion", False)):
        raise RuntimeError(
            "ZymPro-corrector forbids RMCD/reaction-mode diffusion"
        )
    model_cfg["ts_geometry_process"] = "ddpm"
    model_cfg["ts_diffusion_process"] = "ddpm"

    energy_supervised = bool(
        model_cfg.get("path_corrector_energy_profile_supervision", False)
    )
    if energy_supervised:
        if (
            not discriminator_only
            and not bool(data_cfg.get("corrector_path_cache_required", False))
        ):
            raise RuntimeError(
                "energy-supervised Corrector requires the authenticated GSM "
                "path cache; set data.corrector_path_cache_required=true"
            )
        gate_max = float(model_cfg.get("path_corrector_gate_max_abs", 1.0))
        time_offset_scale = float(
            model_cfg.get("path_corrector_time_offset_scale", 1.0)
        )
        if not 0.0 < gate_max <= 0.25:
            raise RuntimeError(
                "energy-supervised Corrector requires a bounded application "
                "gate in (0, 0.25]"
            )
        if not 0.0 <= time_offset_scale <= 0.10:
            raise RuntimeError(
                "energy-supervised Corrector time offset scale must be in "
                "[0, 0.10]"
            )
        energy_min_range = float(
            model_cfg.get("path_corrector_energy_min_range_eV", 0.01)
        )
        if energy_min_range < 0.01:
            raise RuntimeError(
                "energy-supervised Corrector must mask profiles with internal "
                "energy range below 0.01 eV"
            )
        required_energy_losses = (
            "lambda_path_corrector_signed_progress",
            "lambda_path_corrector_peak_distance",
            "lambda_path_corrector_energy_gap",
            "lambda_path_corrector_energy_slope",
            "lambda_path_corrector_peak_sharpness",
            "lambda_path_corrector_profile_confidence",
            "lambda_path_corrector_tangent_basis",
            "lambda_path_corrector_tangent_amplitude",
        )
        missing_energy_losses = [
            name
            for name in required_energy_losses
            if not discriminator_only
            and float(loss_cfg.get(name, 0.0) or 0.0) <= 0.0
        ]
        if missing_energy_losses:
            raise RuntimeError(
                "energy-supervised Corrector requires all registered profile "
                f"losses to be active: missing={missing_energy_losses}"
            )

    if bool(data_cfg.get("corrector_path_cache_required", False)):
        if not data_cfg.get("corrector_path_manifest"):
            raise RuntimeError(
                "corrector_path_cache_required=true requires "
                "data.corrector_path_manifest"
            )
        data_cfg["corrector_path_manifest_sha256"] = _require_sha256(
            data_cfg.get("corrector_path_manifest_sha256"),
            name="data.corrector_path_manifest_sha256",
        )

    raw_data_scale = data_cfg.get("residual_target_scale_A")
    if raw_data_scale is None:
        raise RuntimeError(
            "ZymPro-corrector requires data.residual_target_scale_A as the "
            "single path-residual unit source"
        )
    canonical_scale = float(raw_data_scale)
    if not math.isfinite(canonical_scale) or canonical_scale <= 0.0:
        raise RuntimeError(
            "data.residual_target_scale_A must be finite and positive"
        )
    stated_scales = {
        "model.residual_target_scale_A": model_cfg.get(
            "residual_target_scale_A", canonical_scale
        ),
        "loss.residual_target_scale_A": loss_cfg.get(
            "residual_target_scale_A", canonical_scale
        ),
        "loss.path_corrector_residual_target_scale_A": loss_cfg.get(
            "path_corrector_residual_target_scale_A", canonical_scale
        ),
    }
    mismatched_scales: dict[str, Any] = {}
    for name, raw_value in stated_scales.items():
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            mismatched_scales[name] = raw_value
            continue
        if not math.isfinite(value) or value != canonical_scale:
            mismatched_scales[name] = raw_value
    if mismatched_scales:
        raise RuntimeError(
            "ZymPro-corrector residual scale mismatch: "
            f"data.residual_target_scale_A={canonical_scale} "
            f"conflicts={mismatched_scales}"
        )
    model_cfg["residual_target_scale_A"] = canonical_scale
    loss_cfg["residual_target_scale_A"] = canonical_scale
    # Retain the old diagnostic key only when a config already declared it;
    # the loss implementation reads the canonical key above.
    if "path_corrector_residual_target_scale_A" in loss_cfg:
        loss_cfg["path_corrector_residual_target_scale_A"] = canonical_scale
    report = {
        "ts_geometry_process": "ddpm",
        "predict_type": "x0_residual",
        "use_reaction_mode_diffusion": False,
        "energy_supervised_not_conditioned": energy_supervised,
        "energy_profile_training_supervision_active": (
            energy_supervised and not discriminator_only
        ),
        "energy_endpoints_excluded": energy_supervised,
        "path_corrector_gate_max_abs": model_cfg.get(
            "path_corrector_gate_max_abs"
        ),
        "path_corrector_time_offset_scale": model_cfg.get(
            "path_corrector_time_offset_scale"
        ),
        "residual_target_scale_A": canonical_scale,
        "corrector_path_manifest_sha256": data_cfg.get(
            "corrector_path_manifest_sha256"
        ),
    }
    if energyprofile_strict:
        report.update(
            {
                "formal_schema": formal_schema,
                "path_corrector_energy_auxiliary_only": True,
                "path_corrector_quantitative_energy_heads_affect_geometry": False,
                "path_corrector_teacher_geometry": "coordinate_edm_proper_kabsch",
                "path_corrector_teacher_recomputes_pair_distances": True,
                "path_corrector_teacher_centered_gram_maximum_rank": 3,
                "lambda_path_corrector_gram": float(
                    loss_cfg["lambda_path_corrector_gram"]
                ),
            }
        )
    return report


def validate_path_corrector_joint_training_contract(
    model: torch.nn.Module,
    train_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    *,
    optimizer: Any | None = None,
) -> dict[str, Any]:
    """Fail closed on the fresh, step-1 joint Corrector contract."""

    if not bool(train_cfg.get("path_corrector_joint_end_to_end", False)):
        return {}
    base = model.module if hasattr(model, "module") else model
    if not bool(getattr(base, "use_path_barrier_corrector", False)):
        raise RuntimeError(
            "path_corrector_joint_end_to_end=true requires the Corrector"
        )
    if train_cfg.get("init_model_from") or model_cfg.get("init_model_from"):
        raise RuntimeError(
            "fresh joint Corrector training forbids init_model_from"
        )
    if train_cfg.get("additional_init_models"):
        raise RuntimeError(
            "fresh joint Corrector training forbids additional_init_models"
        )
    if not bool(train_cfg.get("forbid_init_model_from", False)):
        raise RuntimeError(
            "fresh joint Corrector training requires forbid_init_model_from=true"
        )
    if int(train_cfg.get("path_corrector_module_warmup_steps", 0) or 0) != 0:
        raise RuntimeError(
            "fresh joint Corrector training requires "
            "path_corrector_module_warmup_steps=0"
        )
    forbidden_nonempty = {
        key: train_cfg.get(key)
        for key in (
            "trainable_parameter_prefixes",
            "only_train_parameter_prefixes",
            "frozen_eval_module_prefixes",
            "freeze_hash_prefixes",
            "ema_exact_copy_prefixes",
        )
        if train_cfg.get(key)
    }
    forbidden_true = {
        key: train_cfg.get(key)
        for key in (
            "require_exact_trainable_parameter_contract",
            "require_frozen_prefix_hash_unchanged",
            "require_zero_initialized_path_corrector_after_init",
        )
        if bool(train_cfg.get(key, False))
    }
    if forbidden_nonempty or forbidden_true:
        raise RuntimeError(
            "fresh joint Corrector training forbids frozen/two-stage "
            f"contracts: nonempty={forbidden_nonempty} true={forbidden_true}"
        )

    gate_module = getattr(base, "path_corrector_time_gate", None)
    if gate_module is None:
        raise RuntimeError("joint Corrector gate module is missing")
    configured_initial_gate = float(
        model_cfg.get("path_corrector_gate_init_effective", 0.0) or 0.0
    )
    if not math.isfinite(configured_initial_gate) or configured_initial_gate == 0.0:
        raise RuntimeError(
            "fresh joint Corrector requires a finite nonzero "
            "model.path_corrector_gate_init_effective"
        )
    configured_final_std = float(
        model_cfg.get(
            "path_corrector_time_gate_final_weight_std",
            0.0,
        )
        or 0.0
    )
    if not math.isfinite(configured_final_std) or configured_final_std <= 0.0:
        raise RuntimeError(
            "fresh joint Corrector requires a positive nonzero "
            "time-gate final-weight std"
        )
    timesteps = max(int(model_cfg.get("timesteps", 1000)), 2)
    gate_parameter = gate_module.gamma_corrector
    probe_timesteps = torch.tensor(
        [0, timesteps // 2, timesteps - 1],
        device=gate_parameter.device,
        dtype=torch.long,
    )
    with torch.no_grad():
        gates = gate_module(probe_timesteps).float()
    if not torch.isfinite(gates).all() or bool((gates == 0.0).any()):
        raise RuntimeError(
            f"joint Corrector initial gates must be finite and nonzero: {gates}"
        )
    gate_bound = float(getattr(gate_module, "max_abs_gate", 0.0))
    if float(gates.abs().max().cpu()) >= gate_bound:
        raise RuntimeError(
            "joint Corrector initial gate is at or beyond its hard bound"
        )
    final_weight = gate_module.time_gate[-1].weight
    if torch.count_nonzero(final_weight.detach()).item() == 0:
        raise RuntimeError(
            "joint Corrector time-gate final weight must initialize nonzero"
        )

    required_trainable_prefixes = (
        "memory.",
        "reaction_attention.",
        "bond_head.",
        "ts.",
        "path_corrector.",
        "path_corrector_time_gate.",
    )
    trainable_counts = {
        prefix: sum(
            int(parameter.numel())
            for name, parameter in base.named_parameters()
            if name.startswith(prefix) and parameter.requires_grad
        )
        for prefix in required_trainable_prefixes
    }
    missing_trainable = [
        prefix for prefix, count in trainable_counts.items() if count <= 0
    ]
    if missing_trainable:
        raise RuntimeError(
            "joint Corrector components are frozen or missing: "
            f"{missing_trainable}"
        )

    optimizer_parameter_count: int | None = None
    if optimizer is not None:
        optimizer_parameters = [
            parameter
            for group in optimizer.param_groups
            for parameter in group.get("params", [])
        ]
        optimizer_ids = Counter(id(parameter) for parameter in optimizer_parameters)
        trainable_parameters = {
            id(parameter): name
            for name, parameter in base.named_parameters()
            if parameter.requires_grad
        }
        missing = [
            name
            for parameter_id, name in trainable_parameters.items()
            if optimizer_ids.get(parameter_id, 0) == 0
        ]
        duplicate = [
            trainable_parameters.get(parameter_id, str(parameter_id))
            for parameter_id, count in optimizer_ids.items()
            if count != 1 and parameter_id in trainable_parameters
        ]
        if missing or duplicate:
            raise RuntimeError(
                "joint Corrector optimizer ownership failed: "
                f"missing={missing[:16]} duplicate={duplicate[:16]}"
            )
        optimizer_parameter_count = len(optimizer_parameters)

    return {
        "joint_end_to_end": True,
        "configured_initial_effective_gate": configured_initial_gate,
        "initial_gate_values": [float(value) for value in gates.cpu().tolist()],
        "initial_gamma_corrector": float(
            gate_module.gamma_corrector.detach().float().cpu()
        ),
        "time_gate_final_weight_nonzero": int(
            torch.count_nonzero(final_weight.detach()).item()
        ),
        "trainable_counts": trainable_counts,
        "optimizer_parameter_count": optimizer_parameter_count,
    }


def verify_formal_run_manifest(
    manifest_path: Path,
    *,
    cfg: dict[str, Any],
    config_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Verify the immutable identity used by a fresh run and its recoveries."""

    if not manifest_path.is_absolute():
        raise RuntimeError("--formal-run-manifest must be an absolute path")
    manifest_path = manifest_path.resolve()
    if not manifest_path.is_file():
        raise RuntimeError(f"formal run manifest does not exist: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise RuntimeError("formal run manifest must contain a JSON object")
    train_cfg = dict(cfg.get("train", {}) or {})
    configured_schema = str(
        train_cfg.get("formal_run_manifest_schema", FORMAL_RUN_MANIFEST_SCHEMA)
        or FORMAL_RUN_MANIFEST_SCHEMA
    )
    manifest_schema = str(manifest.get("schema", "") or "")
    if manifest_schema != configured_schema:
        raise RuntimeError(
            "formal run manifest schema mismatch: "
            f"expected={configured_schema!r} actual={manifest_schema!r}"
        )

    if manifest_schema == CORRECTOR_JOINT_E2E_V4_FORMAL_RUN_MANIFEST_SCHEMA:
        # The fresh joint run has no predecessor checkpoint.  Reuse the
        # freezer's strict validator as the single source of truth for the
        # config/code/cache/Python/Git/output identity, then additionally bind
        # the actual command-line manifest path used by this process.
        try:
            from scripts.freeze_zympro_corrector_joint_e2e_v4_manifest import (
                MANIFEST_FILENAME as joint_manifest_filename,
                validate_manifest as validate_joint_manifest,
            )
        except ImportError:
            # Some training environments install an unrelated top-level
            # ``scripts`` package.  Resolve this repository's freezer by its
            # own directory rather than accepting that package collision.
            repository_scripts = Path(__file__).resolve().parents[2] / "scripts"
            repository_scripts_text = str(repository_scripts)
            if repository_scripts_text not in sys.path:
                sys.path.insert(0, repository_scripts_text)
            from freeze_zympro_corrector_joint_e2e_v4_manifest import (
                MANIFEST_FILENAME as joint_manifest_filename,
                validate_manifest as validate_joint_manifest,
            )

        repo_root = Path(__file__).resolve().parents[2]
        try:
            validated = validate_joint_manifest(
                manifest,
                verify_files=True,
                repo_root=repo_root,
            )
        except Exception as exc:
            raise RuntimeError(
                f"joint-e2e-v4 formal manifest verification failed: {exc}"
            ) from exc
        artifact_root = Path(str(validated["artifact_root"])).resolve()
        expected_manifest_path = (
            artifact_root / "pipeline-control" / joint_manifest_filename
        ).resolve()
        if manifest_path != expected_manifest_path:
            raise RuntimeError(
                "joint-e2e-v4 formal manifest must use its canonical path: "
                f"expected={expected_manifest_path} actual={manifest_path}"
            )
        if output_dir.resolve() != Path(str(validated["output_dir"])).resolve():
            raise RuntimeError(
                "joint-e2e-v4 TS output directory differs from its frozen "
                f"identity: manifest={validated['output_dir']} "
                f"actual={output_dir.resolve()}"
            )
        if config_path.resolve() != Path(str(validated["config_path"])).resolve():
            raise RuntimeError(
                "joint-e2e-v4 formal manifest points to a different config: "
                f"manifest={validated['config_path']} "
                f"actual={config_path.resolve()}"
            )
        manifest_python_path = Path(str(validated["python_path"])).resolve()
        runtime_python_path = Path(sys.executable).resolve()
        if runtime_python_path != manifest_python_path:
            raise RuntimeError(
                "joint-e2e-v4 current Python interpreter differs from its "
                "frozen identity: "
                f"manifest={manifest_python_path} runtime={runtime_python_path}"
            )
        return {
            "schema": manifest_schema,
            "manifest_path": str(manifest_path),
            "manifest_sha256": _file_sha256(manifest_path),
            "run_uuid": str(validated["run_uuid"]),
            "run_identity_sha256": str(validated["run_identity_sha256"]),
            "config_sha256": str(validated["config_sha256"]),
            "source_manifest_sha256": str(
                validated["source_manifest_sha256"]
            ),
            "code_manifest_sha256": str(validated["code_manifest_sha256"]),
            "protocol_inventory_sha256": str(
                validated["protocol_inventory_sha256"]
            ),
            "output_identity_sha256": str(
                validated["output_identity_sha256"]
            ),
            "artifact_root": str(artifact_root),
            "python_path": str(Path(str(validated["python_path"])).resolve()),
            "python_sha256": str(validated["python_sha256"]),
        }

    if manifest_schema != FORMAL_RUN_MANIFEST_SCHEMA:
        raise RuntimeError(
            "unsupported formal run manifest schema: "
            f"{manifest_schema!r}"
        )

    artifact_root = Path(str(manifest.get("artifact_root", "")))
    if not artifact_root.is_absolute():
        raise RuntimeError("formal run manifest artifact_root must be absolute")
    artifact_root = artifact_root.resolve()
    expected_manifest_path = (
        artifact_root / "pipeline-control" / "PIPELINE_MANIFEST.json"
    ).resolve()
    if manifest_path != expected_manifest_path:
        raise RuntimeError(
            "formal run manifest must use the canonical pipeline-control path: "
            f"expected={expected_manifest_path} actual={manifest_path}"
        )
    if output_dir.resolve() != (artifact_root / "ts").resolve():
        raise RuntimeError(
            "TS output directory is outside the formal artifact identity: "
            f"expected={(artifact_root / 'ts').resolve()} "
            f"actual={output_dir.resolve()}"
        )

    config_path = config_path.resolve()
    manifest_config_path = Path(str(manifest.get("config_path", "")))
    if not manifest_config_path.is_absolute():
        raise RuntimeError("formal run manifest config_path must be absolute")
    if manifest_config_path.resolve() != config_path:
        raise RuntimeError(
            "formal run manifest points to a different config: "
            f"expected={config_path} actual={manifest_config_path.resolve()}"
        )
    config_sha256 = _require_sha256(
        manifest.get("config_sha256"),
        name="formal run manifest config_sha256",
    )
    actual_config_sha256 = _file_sha256(config_path)
    if actual_config_sha256 != config_sha256:
        raise RuntimeError(
            "formal run manifest config digest mismatch: "
            f"expected={config_sha256} actual={actual_config_sha256}"
        )

    base_ckpt_path = Path(str(manifest.get("base_ckpt_path", "")))
    configured_base_path = Path(str(train_cfg.get("init_model_from", "")))
    if not base_ckpt_path.is_absolute() or not configured_base_path.is_absolute():
        raise RuntimeError(
            "formal base_ckpt_path and train.init_model_from must be absolute"
        )
    if base_ckpt_path.resolve() != configured_base_path.resolve():
        raise RuntimeError(
            "formal run manifest points to a different base checkpoint: "
            f"config={configured_base_path.resolve()} "
            f"manifest={base_ckpt_path.resolve()}"
        )
    base_ckpt_sha256 = _require_sha256(
        manifest.get("base_ckpt_sha256"),
        name="formal run manifest base_ckpt_sha256",
    )
    configured_base_sha256 = _require_sha256(
        train_cfg.get("init_model_expected_sha256"),
        name="train.init_model_expected_sha256",
    )
    if base_ckpt_sha256 != configured_base_sha256:
        raise RuntimeError(
            "formal run manifest base checkpoint digest differs from config: "
            f"config={configured_base_sha256} manifest={base_ckpt_sha256}"
        )
    actual_base_sha256 = _file_sha256(base_ckpt_path)
    if actual_base_sha256 != base_ckpt_sha256:
        raise RuntimeError(
            "formal base checkpoint content digest mismatch: "
            f"expected={base_ckpt_sha256} actual={actual_base_sha256}"
        )

    code_manifest_sha256 = _require_sha256(
        manifest.get("code_manifest_sha256"),
        name="formal run manifest code_manifest_sha256",
    )
    source_payload = manifest.get("source_manifest_payload")
    if not isinstance(source_payload, dict):
        raise RuntimeError(
            "formal run manifest source_manifest_payload must be a JSON object"
        )
    expected_source_fields = {
        "config_sha256": config_sha256,
        "base_ckpt_sha256": base_ckpt_sha256,
        "code_manifest_sha256": code_manifest_sha256,
    }
    for key, expected in expected_source_fields.items():
        if source_payload.get(key) != expected:
            raise RuntimeError(
                f"source_manifest_payload.{key} mismatch: "
                f"expected={expected!r} actual={source_payload.get(key)!r}"
            )
    protocol_inventory_sha256 = _require_sha256(
        source_payload.get("protocol_inventory_sha256"),
        name="source_manifest_payload.protocol_inventory_sha256",
    )
    source_manifest_sha256 = _require_sha256(
        manifest.get("source_manifest_sha256"),
        name="formal run manifest source_manifest_sha256",
    )
    actual_source_manifest_sha256 = _canonical_json_sha256(source_payload)
    if actual_source_manifest_sha256 != source_manifest_sha256:
        raise RuntimeError(
            "formal source manifest digest mismatch: "
            f"expected={source_manifest_sha256} "
            f"actual={actual_source_manifest_sha256}"
        )

    run_uuid = str(manifest.get("run_uuid") or "")
    if not run_uuid:
        raise RuntimeError("formal run manifest run_uuid is required")
    run_identity_payload = {
        "run_uuid": run_uuid,
        "source_manifest_sha256": source_manifest_sha256,
    }
    run_identity_sha256 = _require_sha256(
        manifest.get("run_identity_sha256"),
        name="formal run manifest run_identity_sha256",
    )
    actual_run_identity_sha256 = _canonical_json_sha256(run_identity_payload)
    if actual_run_identity_sha256 != run_identity_sha256:
        raise RuntimeError(
            "formal run identity digest mismatch: "
            f"expected={run_identity_sha256} actual={actual_run_identity_sha256}"
        )

    python_path = Path(str(manifest.get("python_path", "")))
    if not python_path.is_absolute():
        raise RuntimeError("formal run manifest python_path must be absolute")
    if python_path.resolve() != Path(sys.executable).resolve():
        raise RuntimeError(
            "formal run manifest was created for a different Python executable: "
            f"expected={Path(sys.executable).resolve()} "
            f"actual={python_path.resolve()}"
        )
    python_sha256 = _require_sha256(
        manifest.get("python_sha256"),
        name="formal run manifest python_sha256",
    )
    actual_python_sha256 = _file_sha256(python_path.resolve())
    if actual_python_sha256 != python_sha256:
        raise RuntimeError(
            "formal Python executable digest mismatch: "
            f"expected={python_sha256} actual={actual_python_sha256}"
        )

    return {
        "schema": FORMAL_RUN_MANIFEST_SCHEMA,
        "manifest_path": str(manifest_path),
        "manifest_sha256": _file_sha256(manifest_path),
        "run_uuid": run_uuid,
        "run_identity_sha256": run_identity_sha256,
        "config_sha256": config_sha256,
        "base_ckpt_sha256": base_ckpt_sha256,
        "source_manifest_sha256": source_manifest_sha256,
        "code_manifest_sha256": code_manifest_sha256,
        "protocol_inventory_sha256": protocol_inventory_sha256,
        "artifact_root": str(artifact_root),
        "python_path": str(python_path.resolve()),
        "python_sha256": python_sha256,
    }


def verify_same_run_resume_checkpoint(
    checkpoint_path: Path,
    *,
    output_dir: Path,
    provenance: dict[str, Any],
    checkpoint: dict[str, Any],
) -> None:
    checkpoint_path = checkpoint_path.resolve()
    output_dir = output_dir.resolve()
    if checkpoint_path.parent != output_dir:
        raise RuntimeError(
            "same-run recovery checkpoint must be directly inside the TS output "
            f"directory: checkpoint={checkpoint_path} output_dir={output_dir}"
        )
    if checkpoint_path.name != "last.pt" and re.fullmatch(
        r"checkpoint_step[0-9]{8}\.pt",
        checkpoint_path.name,
    ) is None:
        raise RuntimeError(
            "same-run recovery accepts only last.pt or periodic checkpoint_step*.pt; "
            f"got {checkpoint_path.name!r}"
        )
    provenance_keys = (
        CORRECTOR_JOINT_E2E_V4_CHECKPOINT_PROVENANCE_KEYS
        if provenance.get("schema")
        == CORRECTOR_JOINT_E2E_V4_FORMAL_RUN_MANIFEST_SCHEMA
        else FORMAL_CHECKPOINT_PROVENANCE_KEYS
    )
    for key in provenance_keys:
        expected = provenance.get(key)
        actual = checkpoint.get(key)
        if actual != expected:
            raise RuntimeError(
                f"resume checkpoint provenance mismatch for {key}: "
                f"expected={expected!r} actual={actual!r}"
            )
    if (
        provenance.get("schema")
        == CORRECTOR_JOINT_E2E_V4_FORMAL_RUN_MANIFEST_SCHEMA
    ):
        model_state = checkpoint.get("model")
        optimizer_state = checkpoint.get("optimizer")
        ema_state = checkpoint.get("ema_model")
        if not isinstance(model_state, Mapping) or not model_state:
            raise RuntimeError(
                "joint-e2e-v4 same-run checkpoint requires a non-empty model state"
            )
        if not isinstance(optimizer_state, Mapping):
            raise RuntimeError(
                "joint-e2e-v4 same-run checkpoint requires optimizer state"
            )
        optimizer_slots = optimizer_state.get("state")
        optimizer_groups = optimizer_state.get("param_groups")
        if (
            not isinstance(optimizer_slots, Mapping)
            or not optimizer_slots
            or not isinstance(optimizer_groups, list)
            or not optimizer_groups
        ):
            raise RuntimeError(
                "joint-e2e-v4 same-run checkpoint has incomplete optimizer state"
            )
        if not isinstance(ema_state, Mapping) or not ema_state:
            raise RuntimeError(
                "joint-e2e-v4 same-run checkpoint requires a non-empty EMA state"
            )
        try:
            checkpoint_step = int(checkpoint.get("step", 0))
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                "joint-e2e-v4 same-run checkpoint has an invalid step"
            ) from exc
        if checkpoint_step <= 0:
            raise RuntimeError(
                "joint-e2e-v4 same-run checkpoint step must be positive"
            )


def verify_formal_artifact_contract(cfg: dict[str, Any]) -> None:
    formal_cfg = dict(cfg.get("formal", {}) or {})
    contract = dict(formal_cfg.get("artifact_contract", {}) or {})
    if not contract:
        return

    data_cfg = dict(cfg.get("data", {}) or {})
    record_cache_raw = data_cfg.get("record_cache_path")
    split_indices_raw = (cfg.get("split", {}) or {}).get("indices_path")
    packed_lmdb_raw = data_cfg.get("packed_feature_lmdb")
    if not record_cache_raw or not split_indices_raw or not packed_lmdb_raw:
        raise RuntimeError(
            "formal.artifact_contract requires data.record_cache_path, "
            "split.indices_path, and data.packed_feature_lmdb"
        )
    if not bool(data_cfg.get("record_cache_trust_existing", False)):
        raise RuntimeError(
            "formal.artifact_contract requires record_cache_trust_existing=true "
            "so every host reads the exact released record artifact"
        )

    record_cache = Path(str(record_cache_raw))
    split_indices = Path(str(split_indices_raw))
    packed_lmdb = Path(str(packed_lmdb_raw))
    packed_manifest = packed_lmdb / "PACKED_FEATURES.json"
    packed_data = packed_lmdb / "data.mdb"
    aligned_manifest_raw = contract.get("aligned_molecule_manifest_path")
    aligned_manifest = Path(str(aligned_manifest_raw)) if aligned_manifest_raw else None
    enzyme_manifest_raw = contract.get("enzyme_feature_manifest_path")
    enzyme_manifest = Path(str(enzyme_manifest_raw)) if enzyme_manifest_raw else None
    required_paths = [record_cache, split_indices, packed_manifest, packed_data]
    if aligned_manifest is not None:
        required_paths.append(aligned_manifest)
    if enzyme_manifest is not None:
        required_paths.append(enzyme_manifest)
    missing = [str(path) for path in required_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing required formal data artifacts: {missing}")

    checksum_paths = {
        "record_cache_sha256": record_cache,
        "split_indices_sha256": split_indices,
        "packed_feature_manifest_sha256": packed_manifest,
    }
    if aligned_manifest is not None:
        checksum_paths["aligned_molecule_manifest_sha256"] = aligned_manifest
    if enzyme_manifest is not None:
        checksum_paths["enzyme_feature_manifest_sha256"] = enzyme_manifest
    mismatches: dict[str, dict[str, str]] = {}
    for key, path in checksum_paths.items():
        expected = str(contract.get(key) or "")
        if not expected:
            raise RuntimeError(f"formal.artifact_contract.{key} is required")
        actual = _file_sha256(path)
        if actual != expected:
            mismatches[key] = {"expected": expected, "actual": actual, "path": str(path)}
    expected_size = int(contract.get("packed_feature_data_size_bytes", 0) or 0)
    actual_size = int(packed_data.stat().st_size)
    if expected_size <= 0:
        raise RuntimeError("formal.artifact_contract.packed_feature_data_size_bytes must be positive")
    if actual_size != expected_size:
        mismatches["packed_feature_data_size_bytes"] = {
            "expected": str(expected_size),
            "actual": str(actual_size),
            "path": str(packed_data),
        }
    if mismatches:
        raise RuntimeError(f"formal data artifact contract mismatch: {mismatches}")


DISCRIMINATOR_ONLY_TRAINABLE_PREFIXES = ("ts_feasibility_head.",)
DISCRIMINATOR_ONLY_JOINT_TRAINABLE_PREFIXES = (
    "memory.",
    "reaction_attention.",
    "ts.",
    "ts_feasibility_head.",
)
DISCRIMINATOR_ONLY_CORRECTOR_TRAINABLE_PREFIXES = (
    "path_corrector.",
    "path_corrector_time_gate.",
)
DISCRIMINATOR_ONLY_FROZEN_PREFIXES = (
    "memory.",
    "reaction_attention.",
    "bond_head.",
    "ts.",
)
DISCRIMINATOR_ONLY_FROZEN_EVAL_MODULES = (
    "memory",
    "reaction_attention",
    "bond_head",
    "ts",
)
DISCRIMINATOR_ONLY_TASK_LOSS_KEYS = frozenset(
    {
        "lambda_ts_feasibility_bce",
        "lambda_ts_contrastive",
        "lambda_ts_top_tail_hard_negative",
        "lambda_ts_group_softmax",
        "lambda_ts_cross_group_pairwise",
    }
)
DISCRIMINATOR_ONLY_ZERO_GRAD_PROBE_FIELDS = (
    "require_axial_cross_pair_nonzero_grad_after_step",
    "require_axial_cross_pair_grad_min_norm",
    "require_enzyme_pair_input_grad_after_step",
    "require_enzyme_pair_input_grad_min_norm",
    "require_one_shot_bond_nonzero_grad_after_step",
    "require_one_shot_bond_grad_min_norm",
    "require_path_corrector_core_nonzero_grad_after_step",
    "require_path_corrector_gate_nonzero_grad_after_step",
    "require_path_corrector_geometry_nonzero_grad_after_step",
    "require_path_corrector_geometry_grad_min_norm",
    "require_path_corrector_grad_min_norm",
    "require_reaction_attention_nonzero_grad_after_step",
    "require_reaction_attention_grad_min_norm",
    "require_reaction_geometry_nonzero_grad_after_step",
    "require_reaction_geometry_grad_min_norm",
    "require_unimol2_nonzero_grad_after_step",
    "require_unimol2_grad_min_norm",
)
DISCRIMINATOR_ONLY_FALSE_GRAD_PROBE_FIELDS = (
    "log_axial_cross_pair_grad_metrics",
    "log_enzyme_pair_input_grad",
    "log_one_shot_bond_grad_metrics",
    "log_path_corrector_geometry_grad_metrics",
    "log_path_corrector_grad_metrics",
    "log_static_reaction_latent_grad_metrics",
    "log_unimol2_grad_first_step",
    "log_unimol2_grad_metrics",
)


def validate_clean_bond_aux_startup_contract(
    model_cfg: dict[str, Any],
    loss_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Validate clean-bond supervision or its discriminator-only exception.

    Combined TS training with a one-shot/static reaction representation must
    keep the clean bond auxiliary CE at exactly 1.0.  A discriminator-only
    downstream run is the sole exception.  The head-only form freezes its
    shared encoder and keeps those modules in eval mode.  Joint discriminator
    fine-tuning may instead train the memory, reaction attention, TS encoder,
    and feasibility head together.
    """

    use_clean_bond_path = bool(
        model_cfg.get("use_one_shot_bond_attention", False)
        or model_cfg.get("use_static_reaction_latent", False)
    )
    discriminator_only = bool(
        train_cfg.get(
            "ts_discriminator_only",
            loss_cfg.get(
                "ts_discriminator_only",
                loss_cfg.get("ts_feasibility_only", False),
            ),
        )
    )
    if not use_clean_bond_path and not discriminator_only:
        return {
            "clean_bond_path": False,
            "discriminator_only": False,
            "bond_aux_weight": float(
                loss_cfg.get("lambda_one_shot_bond_ce", 0.0) or 0.0
            ),
        }

    forbidden_weighted_bond_options = {
        key: loss_cfg.get(key)
        for key in (
            "reaction_mode_class_weights",
            "reaction_mode_edit_class_weights",
            "reaction_mode_edit_class_balance",
            "reaction_mode_focal_gamma",
            "reaction_mode_balanced_aux_weight",
        )
        if loss_cfg.get(key) not in (None, False, 0, 0.0, "", [])
    }
    if forbidden_weighted_bond_options:
        raise RuntimeError(
            "clean bond CE must be plain and unweighted; forbidden "
            f"options={forbidden_weighted_bond_options}"
        )
    bond_aux_weight = float(
        loss_cfg.get("lambda_one_shot_bond_ce", 0.0) or 0.0
    )

    if not discriminator_only:
        if use_clean_bond_path and bond_aux_weight != 1.0:
            raise RuntimeError(
                "non-discriminator clean-bond training requires exactly "
                "lambda_one_shot_bond_ce=1.0"
            )
        return {
            "clean_bond_path": use_clean_bond_path,
            "discriminator_only": False,
            "bond_aux_weight": bond_aux_weight,
        }

    if loss_cfg.get("ts_discriminator_only") is not True:
        raise RuntimeError(
            "the zero-bond exception requires loss.ts_discriminator_only=true"
        )
    if bond_aux_weight != 0.0:
        raise RuntimeError(
            "discriminator-only training requires exactly "
            "lambda_one_shot_bond_ce=0"
        )
    trainable_prefixes = tuple(
        str(prefix)
        for prefix in train_cfg.get("trainable_parameter_prefixes", ())
    )
    # A head-only run may train the complete feasibility head or a deliberately
    # selected set of submodules inside it (for example, a new residual branch
    # while preserving the learned local scorer).  Both cases keep the shared
    # ZymPro encoder frozen and follow the same no-grad/probe contract.
    head_only = bool(trainable_prefixes) and all(
        prefix.startswith(DISCRIMINATOR_ONLY_TRAINABLE_PREFIXES[0])
        for prefix in trainable_prefixes
    )
    allowed_joint_roots = DISCRIMINATOR_ONLY_JOINT_TRAINABLE_PREFIXES + (
        DISCRIMINATOR_ONLY_CORRECTOR_TRAINABLE_PREFIXES
        if bool(model_cfg.get("use_path_barrier_corrector", False))
        else ()
    )
    # Partial joint adaptation may deliberately train only a task-local
    # residual inside the feasibility head while updating a small shared
    # ZymPro adapter.  Requiring the whole head root here would needlessly
    # unfreeze the already learned local scorer.
    has_head = any(
        prefix.startswith(DISCRIMINATOR_ONLY_TRAINABLE_PREFIXES[0])
        for prefix in trainable_prefixes
    )
    shared_roots = tuple(
        prefix
        for prefix in allowed_joint_roots
        if prefix != "ts_feasibility_head."
    )
    has_shared_adapter = any(
        configured.startswith(root)
        for configured in trainable_prefixes
        for root in shared_roots
    )
    # Memory is built before the optional frozen TS-encoder readout and is
    # consumed directly by the feasibility head.  A head plus memory-input
    # adapters therefore remains a detached-encoder run: gradients reach the
    # adapters through the head without retaining the heavy TS encoder graph.
    direct_memory_adapter_mode = (
        not head_only
        and has_head
        and all(
            prefix.startswith(("ts_feasibility_head.", "memory."))
            for prefix in trainable_prefixes
        )
        and any(prefix.startswith("memory.") for prefix in trainable_prefixes)
    )
    unexpected_joint_prefixes = [
        prefix
        for prefix in trainable_prefixes
        if not any(prefix.startswith(root) for root in allowed_joint_roots)
    ]
    if not head_only and (
        not has_head or not has_shared_adapter or unexpected_joint_prefixes
    ):
        raise RuntimeError(
            "discriminator-only zero-bond training requires either trainable "
            "prefixes entirely under 'ts_feasibility_head.' or at least one "
            "head submodule plus "
            "at least one explicit ZymPro shared adapter/encoder submodule; got "
            f"{list(trainable_prefixes)} has_head={has_head} "
            f"has_shared_adapter={has_shared_adapter} "
            f"unexpected_joint={unexpected_joint_prefixes}"
        )
    if train_cfg.get("require_exact_trainable_parameter_contract") is not True:
        raise RuntimeError(
            "discriminator-only zero-bond training requires "
            "train.require_exact_trainable_parameter_contract=true"
        )
    if head_only or direct_memory_adapter_mode:
        required_frozen_eval_modules = set(DISCRIMINATOR_ONLY_FROZEN_EVAL_MODULES)
        if bool(model_cfg.get("use_path_barrier_corrector", False)):
            required_frozen_eval_modules.update(
                {"path_corrector", "path_corrector_time_gate"}
            )
        configured_frozen_eval_modules = {
            str(prefix).rstrip(".")
            for prefix in train_cfg.get("frozen_eval_module_prefixes", ())
        }
        frozen_checks = {
            "frozen_eval_module_prefixes": required_frozen_eval_modules
            <= configured_frozen_eval_modules,
            "ts_feasibility_encoder_no_grad": model_cfg.get(
                "ts_feasibility_encoder_no_grad"
            )
            is True,
            "use_ts_feasibility_head": model_cfg.get("use_ts_feasibility_head")
            is True,
        }
        failed_frozen = [
            name for name, passed in frozen_checks.items() if not passed
        ]
        if failed_frozen:
            raise RuntimeError(
                "discriminator-only shared-backbone freeze contract failed: "
                f"{failed_frozen}"
            )
    else:
        joint_checks = {
            "ts_feasibility_encoder_no_grad": model_cfg.get(
                "ts_feasibility_encoder_no_grad"
            )
            is False,
            "use_ts_feasibility_head": model_cfg.get("use_ts_feasibility_head")
            is True,
        }
        failed_joint = [
            name for name, passed in joint_checks.items() if not passed
        ]
        if failed_joint:
            raise RuntimeError(
                "discriminator-only joint fine-tuning contract failed: "
                f"{failed_joint}"
            )

    invalid_loss_values: dict[str, Any] = {}
    task_loss_sum = 0.0
    for key, raw_value in loss_cfg.items():
        if not str(key).startswith("lambda_"):
            continue
        try:
            value = float(raw_value or 0.0)
        except (TypeError, ValueError):
            invalid_loss_values[str(key)] = raw_value
            continue
        if not math.isfinite(value):
            invalid_loss_values[str(key)] = raw_value
        elif key in DISCRIMINATOR_ONLY_TASK_LOSS_KEYS:
            if value < 0.0:
                invalid_loss_values[str(key)] = raw_value
            task_loss_sum += value
        elif value != 0.0:
            invalid_loss_values[str(key)] = raw_value
    for key in ("bond_weight", "reaction_center_weight"):
        raw_value = loss_cfg.get(key, 0.0)
        try:
            value = float(raw_value or 0.0)
        except (TypeError, ValueError):
            invalid_loss_values[key] = raw_value
            continue
        if not math.isfinite(value) or value != 0.0:
            invalid_loss_values[key] = raw_value
    for key in (
        "target_distance_weights_A",
        "reactant_distance_weights_A",
        "graph_distance_weights",
    ):
        if loss_cfg.get(key) not in (None, [], ()):
            invalid_loss_values[key] = loss_cfg.get(key)
    if invalid_loss_values:
        raise RuntimeError(
            "discriminator-only training requires every geometry/bond/non-task "
            f"loss to be zero: {invalid_loss_values}"
        )
    if task_loss_sum <= 0.0:
        raise RuntimeError(
            "discriminator-only training requires a positive feasibility-head "
            "task loss"
        )

    if head_only:
        invalid_probes: dict[str, Any] = {}
        for key in DISCRIMINATOR_ONLY_ZERO_GRAD_PROBE_FIELDS:
            if key not in train_cfg:
                invalid_probes[key] = "missing_explicit_zero"
                continue
            raw_value = train_cfg[key]
            try:
                value = float(raw_value or 0.0)
            except (TypeError, ValueError):
                invalid_probes[key] = raw_value
                continue
            if not math.isfinite(value) or value != 0.0:
                invalid_probes[key] = raw_value
        for key in DISCRIMINATOR_ONLY_FALSE_GRAD_PROBE_FIELDS:
            if key not in train_cfg:
                invalid_probes[key] = "missing_explicit_false"
            elif train_cfg[key] is not False:
                invalid_probes[key] = train_cfg[key]
        if invalid_probes:
            raise RuntimeError(
                "discriminator-only training requires all shared/bond/corrector "
                f"gradient probes explicitly disabled: {invalid_probes}"
            )
    return {
        "clean_bond_path": use_clean_bond_path,
        "discriminator_only": True,
        "bond_aux_weight": bond_aux_weight,
        "trainable_prefixes": list(trainable_prefixes),
        "adaptation_mode": (
            "head_only"
            if head_only
            else (
                "head_with_memory_adapters"
                if direct_memory_adapter_mode
                else (
                    "joint_finetune"
                    if trainable_prefixes
                    == DISCRIMINATOR_ONLY_JOINT_TRAINABLE_PREFIXES
                    + (
                        DISCRIMINATOR_ONLY_CORRECTOR_TRAINABLE_PREFIXES
                        if bool(model_cfg.get("use_path_barrier_corrector", False))
                        else ()
                    )
                    else "partial_joint_finetune"
                )
            )
        ),
        "frozen_prefixes": (
            [
                prefix
                for prefix in (
                    *DISCRIMINATOR_ONLY_FROZEN_PREFIXES,
                    *(DISCRIMINATOR_ONLY_CORRECTOR_TRAINABLE_PREFIXES if bool(model_cfg.get("use_path_barrier_corrector", False)) else ()),
                )
            ]
            if head_only
            else []
        ),
        "task_loss_sum": task_loss_sum,
        "gradient_probe_field_count": (
            (
                len(DISCRIMINATOR_ONLY_ZERO_GRAD_PROBE_FIELDS)
                + len(DISCRIMINATOR_ONLY_FALSE_GRAD_PROBE_FIELDS)
            )
            if head_only
            else 0
        ),
    }


def _work_id_to_current_index(records: Any) -> dict[int, int] | None:
    if records is None:
        return None
    out: dict[int, int] = {}
    duplicate_work_ids: list[int] = []
    for index, record in enumerate(records):
        if "work_id" not in record:
            raise ValueError("explicit split work_id remapping requires every dataset record to contain work_id")
        work_id = int(record["work_id"])
        if work_id in out:
            duplicate_work_ids.append(work_id)
        out[work_id] = index
    if duplicate_work_ids:
        sample = sorted(set(duplicate_work_ids))[:10]
        raise ValueError(f"dataset contains duplicate work_id values; cannot remap explicit split safely: {sample}")
    return out


def _load_explicit_split_indices(
    n_items: int,
    split_cfg: dict[str, Any],
    *,
    dataset_fingerprint: str | None = None,
    dataset_records: Any = None,
    ts_ec_cfg: dict[str, Any] | None = None,
    verify_content_digests: bool = True,
    requested_splits: tuple[str, ...] = ("train", "val", "test"),
) -> dict[str, list[int]] | None:
    split_path_raw = (
        split_cfg.get("indices_path")
        or split_cfg.get("split_indices_path")
        or split_cfg.get("path")
    )
    if not split_path_raw:
        return None
    split_path = Path(str(split_path_raw))
    payload = json.loads(split_path.read_text(encoding="utf-8"))
    expected_fingerprint = payload.get("dataset_fingerprint_sha256")
    fingerprint_mismatch = bool(
        expected_fingerprint and dataset_fingerprint and str(expected_fingerprint) != str(dataset_fingerprint)
    )
    audit = payload.get("audit") or {}
    pair_overlap_counts = audit.get("pair_overlap_counts") or {}
    bad_pair_overlap = {key: value for key, value in pair_overlap_counts.items() if int(value) > 0}
    if bad_pair_overlap:
        raise ValueError(f"explicit split file {split_path} failed pair-overlap audit: {bad_pair_overlap}")
    if ts_ec_cfg:
        expected_levels = payload.get("levels")
        cfg_levels = [str(x) for x in ts_ec_cfg.get("levels", ("L1", "L2", "L3"))]
        if expected_levels is not None and [str(x) for x in expected_levels] != cfg_levels:
            raise ValueError(
                f"explicit split file {split_path} levels {expected_levels} do not match ts_ec_negatives.levels {cfg_levels}"
            )
        expected_manifest_sha = payload.get("negative_manifest_sha256")
        manifest_path = ts_ec_cfg.get("manifest_path")
        if verify_content_digests and expected_manifest_sha and manifest_path:
            actual_manifest_sha = _file_sha256(Path(str(manifest_path)))
            if str(expected_manifest_sha) != str(actual_manifest_sha):
                raise ValueError(
                    f"explicit split file {split_path} was built for a different EC-negative manifest: "
                    f"expected sha256={expected_manifest_sha}, got sha256={actual_manifest_sha}"
                )
    raw_splits = payload.get("splits", payload)
    structural_mismatch = False
    if dataset_records is not None:
        for split_name in requested_splits:
            entry = raw_splits.get(split_name)
            if not isinstance(entry, dict) or entry.get("work_ids") is None:
                continue
            raw_indices = entry.get("indices")
            raw_work_ids = entry.get("work_ids")
            if not isinstance(raw_indices, list) or not isinstance(raw_work_ids, list):
                raise ValueError(
                    f"explicit split file {split_path} has invalid indices/work_ids in split {split_name!r}"
                )
            if len(raw_indices) != len(raw_work_ids):
                raise ValueError(
                    f"explicit split file {split_path} has mismatched indices/work_ids lengths "
                    f"in split {split_name!r}: {len(raw_indices)} != {len(raw_work_ids)}"
                )
            for raw_index, raw_work_id in zip(raw_indices, raw_work_ids, strict=True):
                index = int(raw_index)
                if index < 0 or index >= n_items:
                    structural_mismatch = True
                    break
                record = dataset_records[index]
                if int(record.get("work_id", -1)) != int(raw_work_id):
                    structural_mismatch = True
                    break
            if structural_mismatch:
                break
    remap_by_work_id = fingerprint_mismatch or structural_mismatch
    remap_reason = "dataset fingerprint mismatch" if fingerprint_mismatch else "index/work_id alignment mismatch"
    work_id_to_index = _work_id_to_current_index(dataset_records) if remap_by_work_id else None
    if remap_by_work_id and work_id_to_index is None:
        raise ValueError(
            f"explicit split file {split_path} requires work_id remapping due to {remap_reason}, "
            "but no dataset records are available"
        )
    out: dict[str, list[int]] = {}
    seen: dict[int, str] = {}
    for split_name in requested_splits:
        raw = raw_splits.get(split_name)
        if isinstance(raw, dict):
            if remap_by_work_id:
                work_ids_raw = raw.get("work_ids")
                if work_ids_raw is None:
                    raise ValueError(
                        f"explicit split file {split_path} cannot be remapped after {remap_reason}: "
                        f"split {split_name!r} has no work_ids"
                    )
                missing_work_ids: list[int] = []
                indices = []
                assert work_id_to_index is not None
                for work_id_raw in work_ids_raw:
                    work_id = int(work_id_raw)
                    mapped_index = work_id_to_index.get(work_id)
                    if mapped_index is None:
                        missing_work_ids.append(work_id)
                    else:
                        indices.append(mapped_index)
                if missing_work_ids:
                    sample = missing_work_ids[:10]
                    raise ValueError(
                        f"explicit split file {split_path} cannot be remapped after {remap_reason}: "
                        f"{len(missing_work_ids)} work_id(s) from {split_name!r} are absent from the current dataset; "
                        f"examples={sample}"
                    )
                raw = indices
            else:
                raw = raw.get("indices")
        elif remap_by_work_id:
            raise ValueError(
                f"explicit split file {split_path} requires work_id remapping due to {remap_reason}; "
                f"split {split_name!r} is not a dict with work_ids for safe remap"
            )
        if raw is None:
            raise ValueError(f"explicit split file {split_path} is missing split {split_name!r}")
        indices = [int(x) for x in raw]
        if not indices:
            raise ValueError(f"explicit split file {split_path} has empty split {split_name!r}")
        for idx in indices:
            if idx < 0 or idx >= n_items:
                raise ValueError(f"explicit split index {idx} in {split_name!r} is outside dataset size {n_items}")
            if idx in seen:
                raise ValueError(f"explicit split index {idx} appears in both {seen[idx]!r} and {split_name!r}")
            seen[idx] = split_name
        out[split_name] = sorted(indices)
    return out


def _record_group_value(record: dict[str, Any], field: str, index: int) -> str:
    aliases = {
        "mapped_reaction": ("mapped", "mapped_reaction_smiles", "reaction_smiles_mapped"),
        "mapped": ("mapped", "mapped_reaction_smiles", "reaction_smiles_mapped"),
        "reaction": ("mapped", "mapped_reaction_smiles", "reaction_smiles_mapped"),
        "unmapped": ("unmapped", "unmapped_reaction_smiles", "reaction_smiles"),
        "enzyme": ("ekey", "enzyme_key", "protein_key", "direct_uniprot", "uniprot_id"),
    }
    keys = aliases.get(str(field), (str(field),))
    for key in keys:
        value = record.get(key)
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return f"__missing_{field}_{index}"


def split_indices_for_dataset(
    dataset: Any,
    cfg: dict[str, Any],
    seed: int,
    *,
    requested_splits: tuple[str, ...] | None = None,
) -> dict[str, list[int]]:
    """Return train/val/test indices, optionally keeping configured record groups intact."""
    split_cfg = cfg.get("split", {})
    split_names = requested_splits or ("train", "val", "test")
    if not split_names or any(name not in {"train", "val", "test"} for name in split_names):
        raise ValueError(f"invalid requested discriminator splits: {split_names!r}")
    if len(set(split_names)) != len(split_names):
        raise ValueError(f"duplicate requested discriminator splits: {split_names!r}")
    verify_content_digests = not bool((cfg.get("train", {}) or {}).get("disable_artifact_digests", False))
    explicit = _load_explicit_split_indices(
        len(dataset),
        split_cfg,
        dataset_fingerprint=_split_dataset_fingerprint(dataset) if verify_content_digests else None,
        dataset_records=getattr(dataset, "records", None),
        ts_ec_cfg=cfg.get("ts_ec_negatives", {}) or {},
        verify_content_digests=verify_content_digests,
        requested_splits=tuple(split_names),
    )
    if explicit is not None:
        return explicit
    if tuple(split_names) != ("train", "val", "test"):
        raise ValueError("partial split loading requires an explicit indices artifact")
    group_by = split_cfg.get("group_by")
    if not group_by:
        return split_indices(len(dataset), cfg, seed)
    records = getattr(dataset, "records", None)
    if records is None:
        raise ValueError("split.group_by requires a dataset with a records attribute")
    if isinstance(group_by, str):
        group_fields = [group_by]
    else:
        group_fields = [str(x) for x in group_by]
    if not group_fields:
        return split_indices(len(dataset), cfg, seed)

    train_ratio = float(split_cfg.get("train", 0.8))
    val_ratio = float(split_cfg.get("val", 0.1))
    test_ratio = float(split_cfg.get("test", 0.1))
    total = train_ratio + val_ratio + test_ratio
    if total <= 0:
        raise ValueError("split ratios must sum to a positive number")
    train_ratio, val_ratio = train_ratio / total, val_ratio / total
    n_items = len(dataset)
    target_train = int(round(n_items * train_ratio))
    target_val = int(round(n_items * val_ratio))

    groups: dict[tuple[str, ...], list[int]] = {}
    for index, record in enumerate(records):
        key = tuple(_record_group_value(record, field, index) for field in group_fields)
        groups.setdefault(key, []).append(index)
    rng = np.random.default_rng(int(split_cfg.get("seed", seed)))
    group_items = list(groups.values())
    rng.shuffle(group_items)

    splits: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for members in group_items:
        if len(splits["train"]) + len(members) <= target_train or not splits["train"]:
            split_name = "train"
        elif len(splits["val"]) + len(members) <= target_val or not splits["val"]:
            split_name = "val"
        else:
            split_name = "test"
        splits[split_name].extend(int(i) for i in members)
    for split_name in ("train", "val", "test"):
        splits[split_name].sort()
    return splits


def split_overlap_report(dataset: Any, splits: dict[str, list[int]]) -> dict[str, int]:
    records = getattr(dataset, "records", None)
    if records is None:
        return {}

    def values(split_name: str, field: str) -> set[str]:
        out: set[str] = set()
        for idx in splits.get(split_name, []):
            if idx < 0 or idx >= len(records):
                continue
            record = records[idx]
            if field == "work_id":
                value = record.get("work_id")
                if value is not None:
                    out.add(str(value))
            elif field == "ekey":
                value = _record_group_value(record, "enzyme", idx)
                if value:
                    out.add(str(value))
        return out

    report: dict[str, int] = {}
    for field in ("work_id", "ekey"):
        for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
            report[f"{field}_overlap_{left}_{right}_count"] = len(values(left, field) & values(right, field))
    return report


def compute_ts_discrimination_metrics(
    rows: list[dict[str, Any]],
    *,
    margin: float = 0.2,
    reference_metrics: dict[str, float] | None = None,
) -> dict[str, float]:
    if not rows:
        return {"ts_disc_examples": 0.0}
    positives = [row for row in rows if bool(row.get("is_positive", False))]
    negatives = [row for row in rows if not bool(row.get("is_positive", False))]
    clean_rows = [row for row in rows if math.isfinite(float(row.get("score", float("nan"))))]
    scores = [float(row["score"]) for row in clean_rows]
    labels = [bool(row.get("is_positive", False)) for row in clean_rows]
    pos_scores = [float(row["score"]) for row in clean_rows if bool(row.get("is_positive", False))]
    neg_scores = [float(row["score"]) for row in clean_rows if not bool(row.get("is_positive", False))]

    grouped: dict[Any, dict[str, list[dict[str, Any]]]] = {}
    for row in rows:
        group = row.get("group_id")
        grouped.setdefault(group, {"pos": [], "neg": []})
        grouped[group]["pos" if bool(row.get("is_positive", False)) else "neg"].append(row)

    rank_credits = grouped_rank_credits(clean_rows, group_key="group_id")
    margin_violations = 0
    grouped_pairs = 0
    top_tail_gaps: list[float] = []
    for members in grouped.values():
        pos = [float(row.get("score", float("nan"))) for row in members["pos"]]
        neg = [(int(row.get("ec_level_id", -1)), float(row.get("score", float("nan")))) for row in members["neg"]]
        pos = [x for x in pos if math.isfinite(x)]
        neg = [(level, score) for level, score in neg if math.isfinite(score)]
        if not pos or not neg:
            continue
        lowest_pos = min(pos)
        highest_neg = max(score for _, score in neg)
        top_tail_gaps.append(lowest_pos - highest_neg)
        for level, score in neg:
            for ps in pos:
                grouped_pairs += 1
                if score + float(margin) > ps:
                    margin_violations += 1

    prevalence = float(len(pos_scores) / len(clean_rows)) if clean_rows else float("nan")
    rank_count = float(rank_credits["rank_count"])
    rank_acc = float(rank_credits["rank_credit"] / rank_count) if rank_count else float("nan")
    group_mrr = (
        float(rank_credits["reciprocal_rank_credit"] / rank_count) if rank_count else float("nan")
    )
    group_hits_at_2 = (
        float(rank_credits["hits_at_2_credit"] / rank_count) if rank_count else float("nan")
    )
    group_rank_gmean = (
        float((rank_acc * group_mrr * group_hits_at_2) ** (1.0 / 3.0))
        if all(math.isfinite(value) for value in (rank_acc, group_mrr, group_hits_at_2))
        else float("nan")
    )
    metrics: dict[str, float] = {
        "ts_disc_examples": float(len(rows)),
        "ts_disc_positive_count": float(len(positives)),
        "ts_disc_negative_count": float(len(negatives)),
        "ts_disc_positive_prevalence": prevalence,
        "ts_disc_pair_count": float(grouped_pairs),
        "ts_disc_auc": binary_auc(scores, labels),
        "ts_disc_aupr": average_precision(scores, labels),
        "ts_disc_bedroc85": bedroc(scores, labels, 85.0),
        "ts_disc_bedroc20": bedroc(scores, labels, 20.0),
        "ts_disc_ef0_05": enrichment_factor(scores, labels, 0.05),
        "ts_disc_ef0_10": enrichment_factor(scores, labels, 0.10),
        "ts_disc_rank_acc": rank_acc,
        "ts_disc_group_mrr": group_mrr,
        "ts_disc_group_hits_at_2": group_hits_at_2,
        "ts_disc_group_rank_gmean": group_rank_gmean,
        "ts_disc_s_mean_pos": float(np.mean(pos_scores)) if pos_scores else float("nan"),
        "ts_disc_s_mean_neg": float(np.mean(neg_scores)) if neg_scores else float("nan"),
        "ts_disc_margin_violation_rate": float(margin_violations / grouped_pairs) if grouped_pairs else float("nan"),
        "ts_disc_top_tail_pair_acc": (
            float(np.mean(np.asarray(top_tail_gaps) > 0.0)) if top_tail_gaps else float("nan")
        ),
        "ts_disc_top_tail_margin_violation_rate": (
            float(np.mean(np.asarray(top_tail_gaps) < float(margin))) if top_tail_gaps else float("nan")
        ),
        "ts_disc_top_tail_score_gap": float(np.mean(top_tail_gaps)) if top_tail_gaps else float("nan"),
    }
    early_metrics = early_recognition_metrics(clean_rows, group_key="group_id")
    metrics.update(
        {f"ts_disc_{name}": float(value) for name, value in early_metrics.items()}
    )
    metrics["ts_disc_score_gap"] = metrics["ts_disc_s_mean_pos"] - metrics["ts_disc_s_mean_neg"]
    for level, label in ((1, "L1"), (2, "L2"), (3, "L3")):
        count = rank_credits.get(
            f"level_{level}_query_macro_count",
            rank_credits.get(
                f"level_{level}_query_count", rank_credits[f"level_{level}_count"]
            ),
        )
        credit = rank_credits.get(
            f"level_{level}_query_macro_credit",
            rank_credits.get(
                f"level_{level}_query_credit", rank_credits[f"level_{level}_credit"]
            ),
        )
        metrics[f"ts_disc_acc_{label}"] = (
            float(credit / count) if count else float("nan")
        )
        metrics[f"ts_disc_count_{label}"] = float(count)
        level_neg_scores = [
            float(row.get("score", float("nan")))
            for row in negatives
            if int(row.get("ec_level_id", -1)) == int(level)
        ]
        metrics[f"ts_disc_aupr_{label}"] = average_precision(
            pos_scores + level_neg_scores,
            [True] * len(pos_scores) + [False] * len(level_neg_scores),
        )
    metrics["ts_disc_pareto_score"] = pareto_geometric_score(metrics, prefix="ts_disc_")
    metrics["ts_disc_top_enrichment_score"] = top_enrichment_geometric_score(metrics, prefix="ts_disc_")
    if reference_metrics:
        dominance = reference_dominance_score(
            metrics,
            reference_metrics,
            auc_key="ts_disc_auc",
        )
        metrics.update({f"ts_disc_{key}": value for key, value in dominance.items()})
    return metrics


def evaluation_pair_loss_config(pair_loss_cfg: dict[str, Any]) -> dict[str, Any]:
    """Disable per-batch collectives for no-pad distributed evaluation."""
    eval_cfg = dict(pair_loss_cfg)
    eval_cfg["ts_feasibility_bce_gather_across_ranks"] = False
    eval_cfg["ts_ranking_gather_across_ranks"] = False
    eval_cfg["ts_contrastive_gather_across_ranks"] = False
    return eval_cfg


def compute_global_discriminator_eval_losses(
    rows: list[dict[str, Any]],
    cfg: dict[str, Any],
    *,
    world_size: int = 1,
) -> dict[str, float]:
    """Compute global BCE and manifest-only cross-group diagnostics after score gathering."""
    clean_rows = [row for row in rows if math.isfinite(float(row.get("score", float("nan"))))]
    if not clean_rows:
        return {}

    scores = np.asarray([float(row["score"]) for row in clean_rows], dtype=np.float64)
    labels = np.asarray([bool(row.get("is_positive", False)) for row in clean_rows], dtype=np.bool_)
    group_ids = np.asarray([int(row["group_id"]) for row in clean_rows], dtype=np.int64)
    level_ids = np.asarray([int(row.get("ec_level_id", 0)) for row in clean_rows], dtype=np.int64)
    rank_ids = np.asarray([int(row.get("rank_id", 0)) for row in clean_rows], dtype=np.int64)

    bce_values = np.logaddexp(0.0, scores) - labels.astype(np.float64) * scores
    positive_mask = labels
    negative_mask = ~labels
    if bool(cfg.get("ts_feasibility_bce_balance_classes", True)) and positive_mask.any() and negative_mask.any():
        bce_loss = 0.5 * (float(bce_values[positive_mask].mean()) + float(bce_values[negative_mask].mean()))
    else:
        bce_loss = float(bce_values.mean())
    probabilities = np.empty_like(scores)
    nonnegative = scores >= 0.0
    probabilities[nonnegative] = 1.0 / (1.0 + np.exp(-scores[nonnegative]))
    exp_scores = np.exp(scores[~nonnegative])
    probabilities[~nonnegative] = exp_scores / (1.0 + exp_scores)

    def masked_mean(values: np.ndarray, mask: np.ndarray) -> float:
        return float(values[mask].mean()) if bool(mask.any()) else 0.0

    metrics = {
        "loss_ts_feasibility_bce": bce_loss,
        "ts_feasibility_logit_mean_pos": masked_mean(scores, positive_mask),
        "ts_feasibility_logit_mean_neg": masked_mean(scores, negative_mask),
        "ts_feasibility_prob_mean_pos": masked_mean(probabilities, positive_mask),
        "ts_feasibility_prob_mean_neg": masked_mean(probabilities, negative_mask),
        "ts_feasibility_acc": float(((probabilities >= 0.5) == labels).mean()),
        "ts_feasibility_bce_example_count": float(scores.size),
        "ts_feasibility_bce_positive_count": float(positive_mask.sum()),
        "ts_feasibility_bce_negative_count": float(negative_mask.sum()),
        "ts_feasibility_bce_positive_fraction": float(positive_mask.mean()),
        "ts_feasibility_bce_gathered_world_size": float(world_size),
    }

    if not bool(cfg.get("ts_cross_group_pairwise_enabled", False)) and not bool(
        cfg.get("ts_cross_group_pairwise_eval_diagnostics", False)
    ):
        return metrics

    positive_rows = np.flatnonzero(positive_mask)
    negative_rows = np.flatnonzero(negative_mask)
    if positive_rows.size == 0 or negative_rows.size == 0:
        metrics.update(
            {
                "loss_ts_cross_group_pairwise": 0.0,
                "ts_cross_group_pair_count": 0.0,
                "ts_cross_group_pair_candidate_count": 0.0,
                "ts_cross_group_cross_rank_pair_count": 0.0,
                "ts_cross_group_group_id_violation_count": 0.0,
                "ts_cross_group_pair_acc": 0.0,
            }
        )
        return metrics

    positive_groups = group_ids[positive_rows]
    negative_groups = group_ids[negative_rows]
    excluded_by_group = {
        int(group_id): np.flatnonzero(negative_groups == group_id)
        for group_id in np.unique(positive_groups)
    }
    per_positive_counts = np.asarray(
        [negative_rows.size - excluded_by_group[int(group_id)].size for group_id in positive_groups],
        dtype=np.int64,
    )
    prefix = np.empty(positive_rows.size + 1, dtype=np.int64)
    prefix[0] = 0
    np.cumsum(per_positive_counts, out=prefix[1:])
    candidate_count = int(prefix[-1])
    pair_cap = int(cfg.get("ts_cross_group_pair_cap", 0) or 0)
    used_count = min(candidate_count, pair_cap) if pair_cap > 0 else candidate_count
    if used_count <= 0:
        metrics.update(
            {
                "loss_ts_cross_group_pairwise": 0.0,
                "ts_cross_group_pair_count": 0.0,
                "ts_cross_group_pair_candidate_count": float(candidate_count),
                "ts_cross_group_cross_rank_pair_count": 0.0,
                "ts_cross_group_group_id_violation_count": 0.0,
                "ts_cross_group_pair_acc": 0.0,
            }
        )
        return metrics

    temperature = max(float(cfg.get("ts_cross_group_pairwise_temperature", 1.0) or 1.0), 1.0e-6)
    raw_level_weights = cfg.get("ts_cross_group_negative_level_weights", {})
    negative_weights = np.ones(negative_rows.shape, dtype=np.float64)
    if isinstance(raw_level_weights, dict):
        for level in (1, 2, 3):
            value = float(raw_level_weights.get(level, raw_level_weights.get(str(level), 1.0)))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"TS cross-group negative L{level} weight must be positive and finite, got {value}")
            negative_weights[level_ids[negative_rows] == level] = value

    # Uncapped legacy configs may contain hundreds of millions of valid pairs.
    # Accumulate those exactly in bounded blocks instead of materializing pair indices.
    if pair_cap <= 0 and candidate_count > 1_000_000:
        weighted_loss_sum = 0.0
        weight_sum = 0.0
        correct_count = 0
        cross_rank_count = 0
        negative_scores = scores[negative_rows]
        for start in range(0, positive_rows.size, 32):
            block_rows = positive_rows[start : start + 32]
            valid = group_ids[block_rows, None] != group_ids[negative_rows][None, :]
            score_gap = (negative_scores[None, :] - scores[block_rows, None]) / temperature
            weighted_loss_sum += float(
                np.sum(np.logaddexp(0.0, score_gap) * negative_weights[None, :] * valid)
            )
            weight_sum += float(np.sum(negative_weights[None, :] * valid))
            correct_count += int(np.sum((score_gap < 0.0) & valid))
            cross_rank_count += int(
                np.sum((rank_ids[block_rows, None] != rank_ids[negative_rows][None, :]) & valid)
            )
        metrics.update(
            {
                "loss_ts_cross_group_pairwise": weighted_loss_sum / max(weight_sum, 1.0),
                "ts_cross_group_pair_count": float(candidate_count),
                "ts_cross_group_pair_candidate_count": float(candidate_count),
                "ts_cross_group_cross_rank_pair_count": float(cross_rank_count),
                "ts_cross_group_group_id_violation_count": 0.0,
                "ts_cross_group_pair_acc": float(correct_count / candidate_count),
            }
        )
        return metrics

    if used_count == candidate_count:
        selected = np.arange(candidate_count, dtype=np.int64)
    else:
        selected = np.rint(np.linspace(0, candidate_count - 1, num=used_count, dtype=np.float64)).astype(np.int64)
    positive_local = np.searchsorted(prefix[1:], selected, side="right")
    negative_offsets = selected - prefix[positive_local]
    negative_local = np.empty_like(negative_offsets)
    for local_positive in np.unique(positive_local):
        member_mask = positive_local == local_positive
        mapped = negative_offsets[member_mask].copy()
        excluded = excluded_by_group[int(positive_groups[local_positive])]
        for excluded_position in excluded:
            mapped += mapped >= int(excluded_position)
        negative_local[member_mask] = mapped
    sampled_positive = positive_rows[positive_local]
    sampled_negative = negative_rows[negative_local]

    score_gap = (scores[sampled_negative] - scores[sampled_positive]) / temperature
    pair_losses = np.logaddexp(0.0, score_gap)
    pair_weights = negative_weights[negative_local]
    pair_loss = float(np.sum(pair_losses * pair_weights) / max(float(pair_weights.sum()), 1.0))
    group_violations = int(np.sum(group_ids[sampled_positive] == group_ids[sampled_negative]))
    if group_violations:
        raise RuntimeError(f"global eval cross-group sampler produced {group_violations} same-group pairs")
    metrics.update(
        {
            "loss_ts_cross_group_pairwise": pair_loss,
            "ts_cross_group_pair_count": float(used_count),
            "ts_cross_group_pair_candidate_count": float(candidate_count),
            "ts_cross_group_cross_rank_pair_count": float(
                np.sum(rank_ids[sampled_positive] != rank_ids[sampled_negative])
            ),
            "ts_cross_group_group_id_violation_count": 0.0,
            "ts_cross_group_pair_acc": float(np.mean(score_gap < 0.0)),
        }
    )
    return metrics


class CompositeOptimizer:
    """Small wrapper for using different optimizers on parameter groups."""

    def __init__(self, optimizers: list[torch.optim.Optimizer]) -> None:
        if not optimizers:
            raise ValueError("CompositeOptimizer requires at least one optimizer")
        self.optimizers = optimizers
        self.param_groups = [group for opt in optimizers for group in opt.param_groups]

    def zero_grad(self, *args: Any, **kwargs: Any) -> None:
        for opt in self.optimizers:
            opt.zero_grad(*args, **kwargs)

    def step(self, *args: Any, **kwargs: Any) -> None:
        for opt in self.optimizers:
            opt.step(*args, **kwargs)

    def state_dict(self) -> dict[str, Any]:
        return {"optimizers": [opt.state_dict() for opt in self.optimizers]}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        states = state_dict.get("optimizers") if isinstance(state_dict, dict) else None
        if not isinstance(states, list) or len(states) != len(self.optimizers):
            raise ValueError("optimizer checkpoint is incompatible with CompositeOptimizer")
        for opt, state in zip(self.optimizers, states, strict=True):
            opt.load_state_dict(state)


def set_optimizer_lr(opt: torch.optim.Optimizer | CompositeOptimizer, lr: float) -> None:
    for group in opt.param_groups:
        group["lr"] = float(lr) * float(group.get("lr_mult", 1.0))


def _adamw_betas_from_train_cfg(train_cfg: dict[str, Any]) -> tuple[float, float]:
    raw = train_cfg.get("adamw_betas", train_cfg.get("betas"))
    if raw is not None:
        if isinstance(raw, str):
            values = [part.strip() for part in raw.strip("[]()").split(",") if part.strip()]
        else:
            values = list(raw)
        if len(values) != 2:
            raise ValueError("train.adamw_betas/train.betas must contain exactly two values")
        return (float(values[0]), float(values[1]))
    beta1 = float(train_cfg.get("adamw_beta1", train_cfg.get("adam_beta1", 0.9)))
    beta2 = float(train_cfg.get("adamw_beta2", train_cfg.get("adam_beta2", 0.95)))
    return (beta1, beta2)


def make_optimizer(
    model: ZymProModel,
    train_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    *,
    loss_cfg: dict[str, Any] | None = None,
) -> torch.optim.Optimizer | CompositeOptimizer:
    base_lr = float(train_cfg.get("lr", 2e-4))
    weight_decay = float(train_cfg.get("weight_decay", 1e-3))
    adamw_betas = _adamw_betas_from_train_cfg(train_cfg)
    loss_cfg = loss_cfg or {}
    discriminator_backbone_lr_mult: float | None = None
    if (
        loss_cfg.get("ts_discriminator_only") is True
        and "discriminator_backbone_lr_mult" in train_cfg
    ):
        discriminator_backbone_lr_mult = float(
            train_cfg["discriminator_backbone_lr_mult"]
        )
        if (
            not math.isfinite(discriminator_backbone_lr_mult)
            or discriminator_backbone_lr_mult <= 0.0
        ):
            raise ValueError(
                "train.discriminator_backbone_lr_mult must be positive and finite"
            )
    unimol2_lr_mult = float(model_cfg.get("unimol2_lr_mult", train_cfg.get("unimol2_lr_mult", 0.02)))
    unimol2_adapter_lr_mult = float(
        model_cfg.get("unimol2_adapter_lr_mult", train_cfg.get("unimol2_adapter_lr_mult", 1.0))
    )
    path_corrector_lr_mult = float(
        train_cfg.get("path_corrector_lr_mult", 1.0) or 1.0
    )
    if path_corrector_lr_mult <= 0.0:
        raise ValueError("train.path_corrector_lr_mult must be positive")
    path_corrector_gate_lr_mult = float(
        train_cfg.get("path_corrector_gate_lr_mult", 1.0) or 1.0
    )
    if path_corrector_gate_lr_mult <= 0.0:
        raise ValueError("train.path_corrector_gate_lr_mult must be positive")
    unimol2_params = []
    unimol2_adapter_params = []
    path_corrector_params = []
    path_corrector_gate_params = []
    discriminator_head_params = []
    discriminator_backbone_params = []
    other_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("reactant_unimol2_encoder.atom_residual_adapter.") or name.startswith(
            "reactant_unimol2_encoder.pair_residual_adapter."
        ):
            unimol2_adapter_params.append(param)
        elif name.startswith("reactant_unimol2_encoder."):
            unimol2_params.append(param)
        elif name.startswith("path_corrector."):
            path_corrector_params.append(param)
        elif name.startswith("path_corrector_time_gate."):
            path_corrector_gate_params.append(param)
        elif discriminator_backbone_lr_mult is not None and name.startswith(
            "ts_feasibility_head."
        ):
            discriminator_head_params.append(param)
        elif discriminator_backbone_lr_mult is not None and name.startswith(
            ("memory.", "reaction_attention.", "ts.")
        ):
            discriminator_backbone_params.append(param)
        else:
            other_params.append(param)
    q15_groups = []
    unimol2_groups = []
    if other_params:
        q15_groups.append({"params": other_params, "lr": base_lr, "lr_mult": 1.0, "name": "zympro"})
    if discriminator_head_params:
        q15_groups.append(
            {
                "params": discriminator_head_params,
                "lr": base_lr,
                "lr_mult": 1.0,
                "name": "ts_feasibility_head",
            }
        )
    if discriminator_backbone_params:
        q15_groups.append(
            {
                "params": discriminator_backbone_params,
                "lr": base_lr * discriminator_backbone_lr_mult,
                "lr_mult": discriminator_backbone_lr_mult,
                "name": "discriminator_backbone",
            }
        )
    if path_corrector_params:
        q15_groups.append(
            {
                "params": path_corrector_params,
                "lr": base_lr * path_corrector_lr_mult,
                "lr_mult": path_corrector_lr_mult,
                "name": "path_corrector",
            }
        )
    if path_corrector_gate_params:
        q15_groups.append(
            {
                "params": path_corrector_gate_params,
                "lr": base_lr * path_corrector_gate_lr_mult,
                "lr_mult": path_corrector_gate_lr_mult,
                "name": "path_corrector_time_gate",
            }
        )
    if unimol2_params:
        unimol2_groups.append(
            {
                "params": unimol2_params,
                "lr": base_lr * unimol2_lr_mult,
                "lr_mult": unimol2_lr_mult,
                "name": "reactant_unimol2_encoder",
            }
        )
    if unimol2_adapter_params:
        q15_groups.append(
            {
                "params": unimol2_adapter_params,
                "lr": base_lr * unimol2_adapter_lr_mult,
                "lr_mult": unimol2_adapter_lr_mult,
                "name": "reactant_unimol2_adapter",
            }
        )
    groups = [*q15_groups, *unimol2_groups]
    if not groups:
        raise RuntimeError("no trainable TS parameters")
    optimizer_name = str(train_cfg.get("optimizer", "adamw")).lower()
    if optimizer_name not in {"adamw", "sgd"}:
        raise ValueError(f"unsupported train.optimizer={optimizer_name!r}")
    if optimizer_name == "sgd":
        return torch.optim.SGD(
            groups,
            lr=base_lr,
            momentum=float(train_cfg.get("sgd_momentum", 0.9)),
            weight_decay=float(train_cfg.get("sgd_weight_decay", weight_decay)),
            nesterov=bool(train_cfg.get("sgd_nesterov", False)),
        )

    adamw_kwargs: dict[str, Any] = {}
    if "optimizer_fused" in train_cfg:
        adamw_kwargs["fused"] = bool(train_cfg.get("optimizer_fused", False))
    if "optimizer_foreach" in train_cfg and "fused" not in adamw_kwargs:
        adamw_kwargs["foreach"] = bool(train_cfg.get("optimizer_foreach", False))
    unimol2_body_optimizer = str(train_cfg.get("unimol2_body_optimizer", "adamw")).lower()
    if unimol2_groups and unimol2_body_optimizer == "sgd":
        opts: list[torch.optim.Optimizer] = []
        if q15_groups:
            opts.append(
                torch.optim.AdamW(
                    q15_groups,
                    lr=base_lr,
                    betas=adamw_betas,
                    weight_decay=weight_decay,
                    **adamw_kwargs,
                )
            )
        opts.append(
            torch.optim.SGD(
                unimol2_groups,
                lr=base_lr * unimol2_lr_mult,
                momentum=float(train_cfg.get("unimol2_body_sgd_momentum", 0.9)),
                weight_decay=float(train_cfg.get("unimol2_body_weight_decay", weight_decay)),
                nesterov=bool(train_cfg.get("unimol2_body_sgd_nesterov", False)),
            )
        )
        return CompositeOptimizer(opts)
    if unimol2_body_optimizer != "adamw":
        raise ValueError(f"unsupported train.unimol2_body_optimizer={unimol2_body_optimizer!r}")
    return torch.optim.AdamW(groups, lr=base_lr, betas=adamw_betas, weight_decay=weight_decay, **adamw_kwargs)


def _param_count_for_prefix(model: torch.nn.Module, prefix: str, *, requires_grad: bool | None = None) -> int:
    total = 0
    for name, param in model.named_parameters():
        if not name.startswith(prefix):
            continue
        if requires_grad is not None and bool(param.requires_grad) != bool(requires_grad):
            continue
        total += int(param.numel())
    return total


def _optimizer_param_count_for_prefix(model: torch.nn.Module, opt: torch.optim.Optimizer, prefix: str) -> int:
    ids = {id(param) for group in opt.param_groups for param in group.get("params", [])}
    total = 0
    for name, param in model.named_parameters():
        if name.startswith(prefix) and id(param) in ids:
            total += int(param.numel())
    return total


def _raw_unimol2_available_fraction(batch: dict[str, torch.Tensor]) -> float:
    raw = batch.get("R_unimol2_raw_available")
    if raw is None:
        return 0.0
    return float(raw.detach().float().mean().cpu())


def assert_trainable_unimol2_ready(
    model: ZymProModel,
    opt: torch.optim.Optimizer,
    first_batch: dict[str, torch.Tensor],
    train_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    *,
    rank: int,
) -> None:
    min_raw_cfg = train_cfg.get("require_unimol2_raw_min_fraction", None)
    if min_raw_cfg is not None:
        min_raw = float(min_raw_cfg)
        if min_raw > 0.0:
            raw_frac = _raw_unimol2_available_fraction(first_batch)
            if raw_frac + 1.0e-8 < min_raw:
                raise RuntimeError(
                    "UniMolV2 raw graph feature availability is too low for the first batch: "
                    f"raw_frac={raw_frac:.4f} required={min_raw:.4f}"
                )
            rank0_print(
                rank,
                f"UniMolV2 raw graph feature check passed: first_batch_raw_frac={raw_frac:.4f}",
            )
    if not bool(train_cfg.get("require_trainable_unimol2", False)):
        return
    if str(model_cfg.get("reactant_encoder_mode", "cached")).lower() != "trainable_unimol2":
        raise RuntimeError("train.require_trainable_unimol2=true but model.reactant_encoder_mode is not trainable_unimol2")
    if getattr(model, "reactant_unimol2_encoder", None) is None:
        raise RuntimeError("train.require_trainable_unimol2=true but reactant_unimol2_encoder is missing")
    body_prefix = "reactant_unimol2_encoder.model."
    adapter_prefixes = ("reactant_unimol2_encoder.atom_residual_adapter.", "reactant_unimol2_encoder.pair_residual_adapter.")
    body_trainable = _param_count_for_prefix(model, body_prefix, requires_grad=True)
    body_in_opt = _optimizer_param_count_for_prefix(model, opt, body_prefix)
    require_body = bool(train_cfg.get("require_trainable_unimol2_body", True))
    adapter_trainable = sum(_param_count_for_prefix(model, prefix, requires_grad=True) for prefix in adapter_prefixes)
    adapter_in_opt = sum(_optimizer_param_count_for_prefix(model, opt, prefix) for prefix in adapter_prefixes)
    if require_body and (body_trainable <= 0 or body_in_opt <= 0):
        raise RuntimeError(
            "UniMolV2 body is not trainable/in optimizer: "
            f"body_trainable={body_trainable} body_in_optimizer={body_in_opt}"
        )
    min_body_raw = train_cfg.get("require_trainable_unimol2_body_min_params", None)
    if require_body and min_body_raw is not None:
        min_body = int(min_body_raw)
        if body_trainable < min_body or body_in_opt < min_body:
            raise RuntimeError(
                "UniMolV2 body trainable/in-optimizer parameter count is below configured minimum: "
                f"body_trainable={body_trainable} body_in_optimizer={body_in_opt} min={min_body}"
            )
    max_body_raw = train_cfg.get("require_trainable_unimol2_body_max_params", None)
    if require_body and max_body_raw is not None:
        max_body = int(max_body_raw)
        if body_trainable > max_body or body_in_opt > max_body:
            raise RuntimeError(
                "UniMolV2 body trainable/in-optimizer parameter count exceeds configured maximum: "
                f"body_trainable={body_trainable} body_in_optimizer={body_in_opt} max={max_body}"
            )
    if not require_body and (adapter_trainable <= 0 or adapter_in_opt <= 0):
        raise RuntimeError(
            "UniMolV2 residual adapters are not trainable/in optimizer while body training is disabled: "
            f"adapter_trainable={adapter_trainable} adapter_in_optimizer={adapter_in_opt}"
        )
    raw_frac = _raw_unimol2_available_fraction(first_batch)
    min_raw = float(train_cfg.get("require_unimol2_raw_min_fraction", 1.0))
    if raw_frac + 1.0e-8 < min_raw:
        raise RuntimeError(
            "UniMolV2 raw graph feature availability is too low for the first batch: "
            f"raw_frac={raw_frac:.4f} required={min_raw:.4f}"
        )
    rank0_print(
        rank,
        (
            "trainable UniMolV2 check passed: "
            f"body_trainable={body_trainable} body_in_optimizer={body_in_opt} "
            f"adapter_trainable={adapter_trainable} adapter_in_optimizer={adapter_in_opt} "
            f"first_batch_raw_frac={raw_frac:.4f}"
        ),
    )


def enforce_unimol2_raw_batch(batch: dict[str, torch.Tensor], train_cfg: dict[str, Any], *, step: int) -> None:
    min_raw_cfg = train_cfg.get("require_unimol2_raw_min_fraction", None)
    if min_raw_cfg is None and not bool(train_cfg.get("require_trainable_unimol2", False)):
        return
    min_raw = float(1.0 if min_raw_cfg is None else min_raw_cfg)
    if min_raw <= 0.0:
        return
    raw_frac = _raw_unimol2_available_fraction(batch)
    if raw_frac + 1.0e-8 < min_raw:
        raise RuntimeError(
            "UniMolV2 raw graph feature availability dropped below the required fraction during training: "
            f"step={step} raw_frac={raw_frac:.4f} required={min_raw:.4f}"
        )


def assert_all_non_unizyme_trainable(model: torch.nn.Module, train_cfg: dict[str, Any], *, rank: int) -> None:
    if not bool(train_cfg.get("require_all_non_unizyme_trainable", False)):
        return
    allowed = tuple(
        str(prefix)
        for prefix in train_cfg.get(
            "allow_frozen_parameter_prefixes",
            ("unizyme_encoder.", "enzyme_encoder."),
        )
    )
    frozen = [
        (name, int(param.numel()))
        for name, param in model.named_parameters()
        if not param.requires_grad and not (allowed and name.startswith(allowed))
    ]
    if frozen:
        preview = ", ".join(f"{name}={count}" for name, count in frozen[:20])
        raise RuntimeError(
            "train.require_all_non_unizyme_trainable=true but frozen non-UniZyme parameters remain: "
            f"{preview}; total_frozen={len(frozen)}"
        )
    trainable = sum(int(param.numel()) for param in model.parameters() if param.requires_grad)
    rank0_print(rank, f"all non-UniZyme trainable check passed: trainable_params={trainable}")


def unimol2_grad_metrics(
    model: torch.nn.Module,
    *,
    max_body_tensors: int = 32,
    max_adapter_tensors: int = 16,
) -> dict[str, float]:
    """Lightweight proof that trainable UniMolV2 receives gradients.

    A full norm over the 84M body forces many GPU-to-CPU synchronizations and can
    dominate the first optimizer step. Sampling early trainable tensors is enough
    for the startup guard because optimizer membership is checked separately.
    """
    sums = {
        "unimol2_body_grad_sq": 0.0,
        "unimol2_adapter_grad_sq": 0.0,
        "unimol2_body_grad_params": 0.0,
        "unimol2_adapter_grad_params": 0.0,
        "unimol2_body_grad_tensors": 0.0,
        "unimol2_adapter_grad_tensors": 0.0,
    }
    max_body = max(int(max_body_tensors), 1)
    max_adapter = max(int(max_adapter_tensors), 1)
    for name, param in model.named_parameters():
        grad = param.grad
        if grad is None:
            continue
        if name.startswith("reactant_unimol2_encoder.model."):
            if sums["unimol2_body_grad_tensors"] >= max_body:
                continue
            sums["unimol2_body_grad_sq"] += float(grad.detach().float().square().sum().cpu())
            sums["unimol2_body_grad_params"] += float(param.numel())
            sums["unimol2_body_grad_tensors"] += 1.0
        elif name.startswith("reactant_unimol2_encoder.atom_residual_adapter.") or name.startswith(
            "reactant_unimol2_encoder.pair_residual_adapter."
        ):
            if sums["unimol2_adapter_grad_tensors"] >= max_adapter:
                continue
            sums["unimol2_adapter_grad_sq"] += float(grad.detach().float().square().sum().cpu())
            sums["unimol2_adapter_grad_params"] += float(param.numel())
            sums["unimol2_adapter_grad_tensors"] += 1.0
        if sums["unimol2_body_grad_tensors"] >= max_body and sums["unimol2_adapter_grad_tensors"] >= max_adapter:
            break
    return {
        "unimol2_body_grad_norm": math.sqrt(max(sums["unimol2_body_grad_sq"], 0.0)),
        "unimol2_adapter_grad_norm": math.sqrt(max(sums["unimol2_adapter_grad_sq"], 0.0)),
        "unimol2_body_grad_param_count": sums["unimol2_body_grad_params"],
        "unimol2_adapter_grad_param_count": sums["unimol2_adapter_grad_params"],
        "unimol2_body_grad_tensor_count": sums["unimol2_body_grad_tensors"],
        "unimol2_adapter_grad_tensor_count": sums["unimol2_adapter_grad_tensors"],
    }


@torch.no_grad()
def ts_gate_metrics(model: torch.nn.Module) -> dict[str, float]:
    base = model.module if hasattr(model, "module") else model
    ts_module = getattr(base, "ts", None)
    blocks = list(getattr(ts_module, "blocks", []) or [])

    def scalar_tanh_mean(name: str) -> float:
        values: list[torch.Tensor] = []
        for block in blocks:
            param = getattr(block, name, None)
            if torch.is_tensor(param):
                values.append(torch.tanh(param.detach()).float().reshape(1).cpu())
        if not values:
            return 0.0
        return float(torch.cat(values).mean())

    atom_cross_values: list[torch.Tensor] = []
    for block in blocks:
        adaln = getattr(block, "atom_adaln2", None)
        proj = getattr(adaln, "to_scale_shift_gate", None)
        bias = getattr(proj, "bias", None)
        if torch.is_tensor(bias):
            hidden = int(bias.shape[0]) // 3
            atom_cross_values.append(bias.detach()[2 * hidden : 3 * hidden].float().cpu())
    atom_cross_mean = float(torch.cat(atom_cross_values).mean()) if atom_cross_values else 0.0
    metrics = {
        "ts_gate_opm_tanh_mean": scalar_tanh_mean("gate_opm"),
        "ts_gate_pocket_tanh_mean": scalar_tanh_mean("gate_pocket"),
        "ts_gate_pair_to_atom_tanh_mean": scalar_tanh_mean("gate_pair_to_atom"),
        "ts_atom_cross_adaln_gate_mean": atom_cross_mean,
    }
    feasibility_head = getattr(base, "ts_feasibility_head", None)
    for metric_name, parameter_name in (
        ("ts_feasibility_encoder_atom_residual_gate", "encoder_atom_gate"),
        ("ts_feasibility_encoder_pair_residual_gate", "encoder_pair_gate"),
        ("ts_feasibility_encoder_corrector_residual_gate", "encoder_corrector_gate"),
    ):
        parameter = getattr(feasibility_head, parameter_name, None)
        if torch.is_tensor(parameter):
            metrics[metric_name] = float(parameter.detach().float().cpu())
    group_context = getattr(feasibility_head, "group_context_scorer", None)
    group_context_gate = getattr(group_context, "gate", None)
    if torch.is_tensor(group_context_gate):
        metrics["ts_feasibility_group_context_gate"] = float(
            group_context_gate.detach().float().cpu()
        )
        metrics["ts_feasibility_group_context_gate_tanh"] = float(
            torch.tanh(group_context_gate.detach()).float().cpu()
        )
    local_pair_evidence = getattr(
        feasibility_head,
        "native_local_pair_evidence_scorer",
        None,
    )
    gamma_local = getattr(local_pair_evidence, "gamma_local", None)
    if torch.is_tensor(gamma_local):
        metrics["ts_feasibility_native_local_pair_evidence_gamma"] = float(
            gamma_local.detach().float().cpu()
        )
        metrics[
            "ts_feasibility_native_local_pair_evidence_gate"
        ] = float(torch.tanh(gamma_local.detach()).float().cpu())
    enzyme_prior = getattr(
        feasibility_head,
        "enzyme_prior",
        None,
    )
    enzyme_prior_gate = getattr(enzyme_prior, "gate", None)
    if torch.is_tensor(enzyme_prior_gate):
        metrics["ts_feasibility_enzyme_prior_gate"] = float(
            enzyme_prior_gate.detach().float().cpu()
        )
        metrics["ts_feasibility_enzyme_prior_gate_tanh"] = float(
            torch.tanh(enzyme_prior_gate.detach()).float().cpu()
        )
    return metrics


@torch.no_grad()
def axial_cross_pair_metrics(model: torch.nn.Module) -> dict[str, float]:
    base = model.module if hasattr(model, "module") else model
    memory = getattr(base, "memory", None)
    builder = getattr(memory, "axial_residual_builder", None)
    if builder is None:
        builder = getattr(memory, "cross_builder", None)
    metrics = {
        "cross_pair_atom_gate": 0.0,
        "cross_pair_residue_gate": 0.0,
        "cross_pair_b_re_mean": 0.0,
        "cross_pair_b_re_variance": 0.0,
        "cross_pair_b_re_abs_mean": 0.0,
        "cross_pair_padding_abs_max": 0.0,
        "cross_pair_transpose_max_error": 0.0,
        "gamma_mem": 0.0,
        "gamma_mem_tanh": 0.0,
        "direct_feature_norm": 0.0,
        "axial_residual_norm": 0.0,
        "axial_residual_direct_norm_ratio": 0.0,
        "effective_axial_update_norm": 0.0,
        "effective_cross_pair_norm": 0.0,
        "axial_residual_padding_abs_max": 0.0,
    }
    atom_gate = getattr(builder, "atom_gate_value", None)
    residue_gate = getattr(builder, "residue_gate_value", None)
    if torch.is_tensor(atom_gate):
        metrics["cross_pair_atom_gate"] = float(atom_gate.detach().float().cpu())
    if torch.is_tensor(residue_gate):
        metrics["cross_pair_residue_gate"] = float(residue_gate.detach().float().cpu())
    for key, value in dict(getattr(memory, "last_cross_pair_diagnostics", {}) or {}).items():
        if key in metrics and torch.is_tensor(value):
            metrics[key] = float(value.detach().float().cpu())
    return metrics


def axial_cross_pair_grad_metrics(model: torch.nn.Module) -> dict[str, float]:
    base = model.module if hasattr(model, "module") else model
    memory = getattr(base, "memory", None)
    residual_mode = getattr(memory, "axial_residual_builder", None) is not None
    parameter_prefix = (
        "memory.axial_residual_builder."
        if residual_mode
        else "memory.cross_builder."
    )
    grad_sq = 0.0
    grad_params = 0
    grad_tensors = 0
    gate_grads = {
        "cross_pair_atom_gate_grad_abs": 0.0,
        "cross_pair_residue_gate_grad_abs": 0.0,
        "gamma_mem_grad_abs": 0.0,
    }
    for name, param in base.named_parameters():
        if name == "memory.gamma_mem":
            if param.grad is not None:
                gate_grads["gamma_mem_grad_abs"] = float(
                    param.grad.detach().float().abs().cpu()
                )
            continue
        if not name.startswith(parameter_prefix):
            continue
        grad = param.grad
        if grad is None:
            continue
        grad_float = grad.detach().float()
        grad_sq += float(grad_float.square().sum().cpu())
        grad_params += int(param.numel())
        grad_tensors += 1
        if name.endswith("atom_axis_gate"):
            gate_grads["cross_pair_atom_gate_grad_abs"] = float(grad_float.abs().cpu())
        elif name.endswith("residue_axis_gate"):
            gate_grads["cross_pair_residue_gate_grad_abs"] = float(grad_float.abs().cpu())
    return {
        "cross_pair_axial_grad_norm": math.sqrt(max(grad_sq, 0.0)),
        "cross_pair_axial_grad_param_count": float(grad_params),
        "cross_pair_axial_grad_tensor_count": float(grad_tensors),
        **gate_grads,
    }


def one_shot_bond_grad_metrics(model: torch.nn.Module) -> dict[str, float]:
    base = model.module if hasattr(model, "module") else model

    def prefix_grad(
        prefixes: tuple[str, ...],
        *,
        exclude_prefixes: tuple[str, ...] = (),
    ) -> tuple[float, float, float]:
        grad_sq = 0.0
        grad_params = 0
        grad_tensors = 0
        for name, parameter in base.named_parameters():
            if not name.startswith(prefixes) or (
                exclude_prefixes and name.startswith(exclude_prefixes)
            ):
                continue
            if parameter.grad is None:
                continue
            grad = parameter.grad.detach().float()
            grad_sq += float(grad.square().sum().cpu())
            grad_params += int(parameter.numel())
            grad_tensors += 1
        return (
            math.sqrt(max(grad_sq, 0.0)),
            float(grad_params),
            float(grad_tensors),
        )

    legacy_head = prefix_grad(("one_shot_bond_head.",))
    clean_head = prefix_grad(("bond_head.",))
    reaction_attention = prefix_grad(("reaction_attention.",))
    reaction_projection = prefix_grad(
        ("ts.reaction_latent_geo_projections.",)
    )
    reaction_time_gate = prefix_grad(("ts.reaction_latent_time_gates.",))
    direct_geometry = prefix_grad(
        ("ts.blocks.",),
        exclude_prefixes=("ts.reaction_latent_",),
    )
    ts_module = getattr(base, "ts", None)
    gamma = getattr(ts_module, "gamma_bond", None)
    gamma_grad = (
        float(gamma.grad.detach().float().abs().cpu())
        if torch.is_tensor(gamma) and gamma.grad is not None
        else 0.0
    )
    reaction_gamma_grad_sq = 0.0
    reaction_gamma_nonzero_count = 0
    reaction_gammas = getattr(ts_module, "reaction_latent_gammas", ()) or ()
    per_layer_gamma_grads: dict[str, float] = {}
    for layer_idx, reaction_gamma in enumerate(reaction_gammas):
        layer_grad = (
            float(reaction_gamma.grad.detach().float().abs().cpu())
            if reaction_gamma.grad is not None
            else 0.0
        )
        per_layer_gamma_grads[
            f"reaction_latent_gamma_layer_{layer_idx}_grad_abs"
        ] = layer_grad
        reaction_gamma_grad_sq += layer_grad * layer_grad
        reaction_gamma_nonzero_count += int(layer_grad > 0.0)
    return {
        "one_shot_bond_head_grad_norm": max(legacy_head[0], clean_head[0]),
        "one_shot_bond_head_grad_param_count": max(
            legacy_head[1],
            clean_head[1],
        ),
        "one_shot_bond_head_grad_tensor_count": max(
            legacy_head[2],
            clean_head[2],
        ),
        "gamma_bond_grad_abs": gamma_grad,
        "reaction_attention_grad_norm": reaction_attention[0],
        "reaction_attention_grad_param_count": reaction_attention[1],
        "reaction_attention_grad_tensor_count": reaction_attention[2],
        "reaction_latent_geo_projection_grad_norm": reaction_projection[0],
        "reaction_latent_time_gate_grad_norm": reaction_time_gate[0],
        "reaction_latent_gamma_grad_norm": math.sqrt(
            max(reaction_gamma_grad_sq, 0.0)
        ),
        "reaction_latent_gamma_nonzero_grad_count": float(
            reaction_gamma_nonzero_count
        ),
        "direct_geometry_backbone_grad_norm": direct_geometry[0],
        **per_layer_gamma_grads,
    }


def path_corrector_grad_metrics(model: torch.nn.Module) -> dict[str, float]:
    base = model.module if hasattr(model, "module") else model
    core_grad_sq = 0.0
    core_grad_tensors = 0
    time_gate_grad_sq = 0.0
    time_gate_grad_tensors = 0
    gamma_grad_abs = 0.0
    profile_gamma_grad_abs = 0.0
    for name, parameter in base.named_parameters():
        gradient = parameter.grad
        if gradient is None:
            continue
        gradient_float = gradient.detach().float()
        if name.startswith("path_corrector."):
            core_grad_sq += float(gradient_float.square().sum().cpu())
            core_grad_tensors += 1
            if name == "path_corrector.gamma_energy_profile":
                profile_gamma_grad_abs = float(gradient_float.abs().cpu())
        elif name.startswith("path_corrector_time_gate."):
            time_gate_grad_sq += float(gradient_float.square().sum().cpu())
            time_gate_grad_tensors += 1
            if name == "path_corrector_time_gate.gamma_corrector":
                gamma_grad_abs = float(gradient_float.abs().cpu())
    return {
        "path_corrector_core_grad_norm": math.sqrt(max(core_grad_sq, 0.0)),
        "path_corrector_core_grad_tensor_count": float(core_grad_tensors),
        "path_corrector_time_gate_grad_norm": math.sqrt(
            max(time_gate_grad_sq, 0.0)
        ),
        "path_corrector_time_gate_grad_tensor_count": float(
            time_gate_grad_tensors
        ),
        "path_corrector_gamma_grad_abs": gamma_grad_abs,
        "path_corrector_energy_profile_gamma_grad_abs": profile_gamma_grad_abs,
    }


def path_corrector_geometry_gradient_probe(
    model: torch.nn.Module,
    out: dict[str, torch.Tensor],
    train_losses: dict[str, torch.Tensor],
    loss_cfg: dict[str, Any],
) -> dict[str, float]:
    """Prove geometry-only gradients reach the corrector raw field and gate.

    Every weighted path/profile teacher loss is subtracted exactly from the total.
    Bond and other auxiliary losses do not consume either probed tensor, so any
    remaining gradient at these intermediates is necessarily from geometry.
    """

    base = model.module if hasattr(model, "module") else model
    raw = getattr(base, "_path_corrector_raw_gradient_probe_tensor", None)
    gate = getattr(base, "_path_corrector_gate_gradient_probe_tensor", None)
    if not torch.is_tensor(raw):
        raw = out.get("path_corrector_raw")
    if not torch.is_tensor(gate):
        gate = out.get("path_corrector_gate")
    total = train_losses.get("loss")
    weighted_auxiliary = (
        (
            "lambda_path_corrector_return",
            "loss_path_corrector_return",
        ),
        (
            "lambda_path_corrector_tangent",
            "loss_path_corrector_tangent",
        ),
        (
            "lambda_path_corrector_synthetic_return",
            "loss_path_corrector_synthetic_return",
        ),
        (
            "lambda_path_corrector_synthetic_tangent",
            "loss_path_corrector_synthetic_tangent",
        ),
        (
            "lambda_path_corrector_fixed_point",
            "loss_path_corrector_fixed_point",
        ),
        (
            "lambda_path_corrector_signed_progress",
            "loss_path_corrector_signed_progress",
        ),
        (
            "lambda_path_corrector_peak_distance",
            "loss_path_corrector_peak_distance",
        ),
        (
            "lambda_path_corrector_energy_gap",
            "loss_path_corrector_energy_gap",
        ),
        (
            "lambda_path_corrector_energy_slope",
            "loss_path_corrector_energy_slope",
        ),
        (
            "lambda_path_corrector_peak_sharpness",
            "loss_path_corrector_peak_sharpness",
        ),
        (
            "lambda_path_corrector_profile_confidence",
            "loss_path_corrector_profile_confidence",
        ),
        (
            "lambda_path_corrector_tangent_basis",
            "loss_path_corrector_tangent_basis",
        ),
        (
            "lambda_path_corrector_tangent_amplitude",
            "loss_path_corrector_tangent_amplitude",
        ),
        (
            "lambda_path_corrector_gate_regularization",
            "loss_path_corrector_gate_regularization",
        ),
        (
            "lambda_path_corrector_gram",
            "loss_path_corrector_gram",
        ),
    )
    missing = [
        loss_name
        for _, loss_name in weighted_auxiliary
        if not torch.is_tensor(train_losses.get(loss_name))
    ]
    if (
        not torch.is_tensor(raw)
        or not torch.is_tensor(gate)
        or not torch.is_tensor(total)
        or missing
    ):
        return {
            "geometry_gradient_at_path_corrector_raw_norm": 0.0,
            "geometry_gradient_at_path_corrector_gate_norm": 0.0,
            "geometry_gradient_at_path_corrector_raw_is_null": 1.0,
            "geometry_gradient_at_path_corrector_gate_is_null": 1.0,
        }
    geometry_only = total
    for lambda_name, loss_name in weighted_auxiliary:
        geometry_only = geometry_only - float(
            loss_cfg.get(lambda_name, 0.0) or 0.0
        ) * train_losses[loss_name]
    raw_gradient, gate_gradient = torch.autograd.grad(
        geometry_only,
        (raw, gate),
        retain_graph=True,
        create_graph=False,
        allow_unused=True,
    )

    def norm_and_null(value: torch.Tensor | None) -> tuple[float, float]:
        if value is None:
            return 0.0, 1.0
        return float(value.detach().float().norm().cpu()), 0.0

    raw_norm, raw_null = norm_and_null(raw_gradient)
    gate_norm, gate_null = norm_and_null(gate_gradient)
    return {
        "geometry_gradient_at_path_corrector_raw_norm": raw_norm,
        "geometry_gradient_at_path_corrector_gate_norm": gate_norm,
        "geometry_gradient_at_path_corrector_raw_is_null": raw_null,
        "geometry_gradient_at_path_corrector_gate_is_null": gate_null,
    }


def static_reaction_geometry_gradient_probe(
    model: torch.nn.Module,
    out: dict[str, torch.Tensor],
    train_losses: dict[str, torch.Tensor],
    *,
    lambda_bond_aux: float,
    loss_cfg: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Measure the geometry-only gradient arriving at ReactionAttention output.

    The requested intermediate is used instead of parameter ``.grad`` so this
    probe does not trigger DDP parameter-reducer hooks before the real backward.
    Subtracting every registered bond/path/profile auxiliary term retains only
    the geometry graph that terminates at the continuous ``z_ER``.
    """

    base_model = model.module if hasattr(model, "module") else model
    reaction_latent = getattr(
        base_model,
        "_reaction_latent_gradient_probe_tensor",
        None,
    )
    if not torch.is_tensor(reaction_latent):
        reaction_latent = out.get("reaction_latent")
    bond_loss = train_losses.get("loss_one_shot_bond_ce")
    total_loss = train_losses.get("loss")
    if (
        not torch.is_tensor(reaction_latent)
        or not torch.is_tensor(bond_loss)
        or not torch.is_tensor(total_loss)
    ):
        return {
            "geometry_gradient_at_reaction_attention_output_norm": 0.0,
            "geometry_gradient_at_reaction_attention_output_abs_mean": 0.0,
            "geometry_gradient_at_reaction_attention_output_is_null": 1.0,
        }
    geometry_only_loss = total_loss - float(lambda_bond_aux) * bond_loss
    loss_cfg = loss_cfg or {}
    for lambda_name, loss_name in (
        ("lambda_path_corrector_return", "loss_path_corrector_return"),
        ("lambda_path_corrector_tangent", "loss_path_corrector_tangent"),
        (
            "lambda_path_corrector_synthetic_return",
            "loss_path_corrector_synthetic_return",
        ),
        (
            "lambda_path_corrector_synthetic_tangent",
            "loss_path_corrector_synthetic_tangent",
        ),
        ("lambda_path_corrector_fixed_point", "loss_path_corrector_fixed_point"),
        (
            "lambda_path_corrector_signed_progress",
            "loss_path_corrector_signed_progress",
        ),
        (
            "lambda_path_corrector_peak_distance",
            "loss_path_corrector_peak_distance",
        ),
        ("lambda_path_corrector_energy_gap", "loss_path_corrector_energy_gap"),
        (
            "lambda_path_corrector_energy_slope",
            "loss_path_corrector_energy_slope",
        ),
        (
            "lambda_path_corrector_peak_sharpness",
            "loss_path_corrector_peak_sharpness",
        ),
        (
            "lambda_path_corrector_profile_confidence",
            "loss_path_corrector_profile_confidence",
        ),
        (
            "lambda_path_corrector_tangent_basis",
            "loss_path_corrector_tangent_basis",
        ),
        (
            "lambda_path_corrector_tangent_amplitude",
            "loss_path_corrector_tangent_amplitude",
        ),
        (
            "lambda_path_corrector_gate_regularization",
            "loss_path_corrector_gate_regularization",
        ),
        (
            "lambda_path_corrector_gram",
            "loss_path_corrector_gram",
        ),
    ):
        auxiliary = train_losses.get(loss_name)
        if torch.is_tensor(auxiliary):
            geometry_only_loss = geometry_only_loss - float(
                loss_cfg.get(lambda_name, 0.0) or 0.0
            ) * auxiliary
    gradient = torch.autograd.grad(
        geometry_only_loss,
        reaction_latent,
        retain_graph=True,
        create_graph=False,
        allow_unused=True,
    )[0]
    if gradient is None:
        return {
            "geometry_gradient_at_reaction_attention_output_norm": 0.0,
            "geometry_gradient_at_reaction_attention_output_abs_mean": 0.0,
            "geometry_gradient_at_reaction_attention_output_is_null": 1.0,
        }
    gradient = gradient.detach().float()
    return {
        "geometry_gradient_at_reaction_attention_output_norm": float(
            gradient.norm().cpu()
        ),
        "geometry_gradient_at_reaction_attention_output_abs_mean": float(
            gradient.abs().mean().cpu()
        ),
        "geometry_gradient_at_reaction_attention_output_is_null": 0.0,
    }


@torch.no_grad()
def static_reaction_forward_metrics(
    model: torch.nn.Module,
    out: dict[str, torch.Tensor],
) -> dict[str, float]:
    base = model.module if hasattr(model, "module") else model
    if not bool(getattr(base, "use_static_reaction_latent", False)):
        return {}
    ts_module = getattr(base, "ts", None)
    metrics: dict[str, float] = {}

    def add_vector(prefix: str, value: Any) -> None:
        if not torch.is_tensor(value):
            return
        vector = value.detach().float()
        if vector.ndim > 1:
            vector = vector.mean(dim=0)
        vector = vector.reshape(-1).cpu()
        for layer_idx, scalar in enumerate(vector):
            metrics[f"{prefix}_layer_{layer_idx}"] = float(scalar)

    z_norm = out.get("reaction_latent_z_norm")
    if torch.is_tensor(z_norm):
        metrics["reaction_latent_z_norm"] = float(
            z_norm.detach().float().mean().cpu()
        )
    add_vector(
        "reaction_latent_gamma",
        out.get("reaction_latent_layer_gammas"),
    )
    add_vector(
        "reaction_latent_lambda_sampled_t",
        out.get("reaction_latent_layer_gates"),
    )
    add_vector(
        "reaction_latent_projected_norm",
        out.get("reaction_latent_projected_norms"),
    )
    add_vector(
        "reaction_latent_reaction_residual_norm",
        out.get("reaction_latent_reaction_norms"),
    )
    add_vector(
        "reaction_latent_base_residual_norm",
        out.get("reaction_latent_base_norms"),
    )
    add_vector(
        "reaction_latent_reaction_base_ratio",
        out.get("reaction_latent_reaction_base_ratios"),
    )
    gate_helper = getattr(ts_module, "static_reaction_gate_values", None)
    scheduler = getattr(base, "scheduler", None)
    num_timesteps = max(int(getattr(scheduler, "num_timesteps", 1000)), 1)
    if callable(gate_helper):
        for label, timestep in (
            ("low_t", 0),
            ("mid_t", (num_timesteps - 1) // 2),
            ("high_t", num_timesteps - 1),
        ):
            gates = gate_helper(timestep).detach().float().mean(dim=0).cpu()
            for layer_idx, scalar in enumerate(gates):
                metrics[
                    f"reaction_latent_lambda_{label}_layer_{layer_idx}"
                ] = float(scalar)
    forward_count = out.get("reaction_attention_forward_count")
    if torch.is_tensor(forward_count):
        metrics["reaction_attention_forward_count"] = float(
            forward_count.detach().float().mean().cpu()
        )
    return metrics


def scheduled_lr(step: int, train_cfg: dict[str, Any]) -> float:
    base_lr = float(train_cfg.get("lr", 2e-4))
    min_lr = float(train_cfg.get("min_lr", base_lr))
    warmup = int(train_cfg.get("warmup_steps", 0))
    max_steps = int(train_cfg.get("max_steps", 2000))
    if warmup > 0 and step <= warmup:
        return base_lr * float(step) / float(max(warmup, 1))
    if str(train_cfg.get("lr_schedule", "constant")).lower() != "cosine":
        return base_lr
    if max_steps <= 0:
        return base_lr
    denom = max(max_steps - warmup, 1)
    progress = min(max((step - warmup) / denom, 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def step_limit_reached(step: int, max_steps: int) -> bool:
    return max_steps > 0 and step >= max_steps


def append_event(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def write_text_exclusive(path: Path, text: str) -> None:
    """Create a small recovery artifact without ever replacing a prior file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    fd = os.open(path, flags, 0o644)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
    except BaseException:
        try:
            path.unlink(missing_ok=True)
        finally:
            raise


TS_FEASIBILITY_BRANCH_METRIC_KEYS = tuple(
    f"ts_feasibility_branch_{branch_name}_delta_{stat_name}"
    for branch_name in (
        "native_local_pair",
        "native_global",
        "dual_global",
        "morgan_enzyme",
        "hierarchical_context",
        "component_hierarchy",
        "awsem_global_energy",
        "group_context",
        "rcgi_set",
        "enzyme_prior",
    )
    for stat_name in ("mean", "std", "group_range_mean")
)


TRAIN_WANDB_KEYS = (
    "loss",
    "loss_ts_flow_matching",
    "loss_ts_rec",
    "loss_delta",
    "loss_lddt",
    "loss_quality",
    "loss_ts_feasibility_bce",
    "loss_ts_contrastive",
    "loss_ts_top_tail_hard_negative",
    "loss_ts_group_softmax",
    "loss_ts_cross_group_pairwise",
    "loss_ts_negative_copy",
    "loss_enzyme_condition_aux",
    "loss_ts_rec_cutoff",
    "loss_ts_inactive_anchor",
    "loss_mode_edit",
    "loss_mode_keep",
    "loss_mode_likelihood",
    "loss_mode_balanced_aux",
    "loss_mode_total",
    "loss_reaction_mode_balanced_aux",
    "loss_reaction_mode_consistency",
    "loss_reaction_mode_consistency_form",
    "loss_reaction_mode_consistency_break",
    "loss_reaction_mode_anchor",
    "loss_one_shot_bond_ce",
    "loss_path_corrector_return",
    "loss_path_corrector_tangent",
    "loss_path_corrector_synthetic_return",
    "loss_path_corrector_synthetic_tangent",
    "loss_path_corrector_fixed_point",
    "loss_path_corrector_signed_progress",
    "loss_path_corrector_peak_distance",
    "loss_path_corrector_energy_gap",
    "loss_path_corrector_energy_slope",
    "loss_path_corrector_peak_sharpness",
    "loss_path_corrector_profile_confidence",
    "loss_path_corrector_tangent_basis",
    "loss_path_corrector_tangent_amplitude",
    "loss_path_corrector_gate_regularization",
    "loss_path_corrector_gram",
    "path_corrector_gram_error",
    "path_corrector_supervision_fraction",
    "path_corrector_nearest_path_rms_A",
    "path_corrector_return_rmse_A",
    "path_corrector_tangent_rmse_A",
    "path_corrector_synthetic_return_rmse_A",
    "path_corrector_synthetic_tangent_rmse_A",
    "path_corrector_fixed_point_rms_A",
    "path_corrector_signed_progress_mae",
    "path_corrector_peak_distance_mae",
    "path_corrector_energy_gap_mae",
    "path_corrector_energy_slope_accuracy",
    "path_corrector_peak_sharpness_mae",
    "path_corrector_profile_confidence_mae",
    "path_corrector_tangent_basis_cosine",
    "path_corrector_tangent_amplitude_mae",
    "path_corrector_energy_segment_fraction",
    "path_corrector_energy_profile_fraction",
    "one_shot_bond_accuracy",
    "one_shot_bond_macro_f1",
    "one_shot_bond_non_keep_macro_f1",
    "one_shot_bond_exact_edit_set_accuracy",
    "one_shot_bond_predicted_keep_rate",
    "one_shot_bond_true_keep_rate",
    "one_shot_bond_predicted_non_keep_count",
    "one_shot_bond_true_non_keep_count",
    "one_shot_bond_valid_unordered_pair_count",
    "reaction_mode_masked_edit_count",
    "reaction_mode_masked_keep_count",
    "reaction_mode_masked_edit_accuracy",
    "reaction_mode_masked_keep_accuracy",
    "reaction_mode_masked_accuracy",
    "reaction_mode_forming_count",
    "reaction_mode_breaking_count",
    "reaction_mode_anchor_count",
    "reaction_mode_anchor_pred_abs_delta_A",
    "ts_d_rmse",
    "ts_d_rmse_A",
    "local_dist_mae_A",
    "near_pair_mae_A",
    "formed_pair_mae_A",
    "broken_pair_mae_A",
    "order_pair_mae_A",
    "formed_pair_count",
    "broken_pair_count",
    "order_pair_count",
    "quality_pred_mean",
    "quality_target_mean",
    "enzyme_condition_aux_acc",
    "has_enzyme_rate",
    "ts_feasibility_enzyme_mask_rate",
    "ts_feasibility_enzyme_memory_abs_mean",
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
    "reactant_copy_rmse_A",
    "model_minus_reactant_copy_rmse_A",
    "mean_abs_delta_true_A",
    "mean_abs_delta_pred_A",
    "ts_contrastive_s_mean_pos",
    "ts_contrastive_s_mean_neg",
    "ts_contrastive_s_gap",
    "ts_contrastive_margin_violation_rate",
    "ts_contrastive_pair_count",
    "ts_contrastive_pair_target_met",
    "ts_top_tail_group_count",
    "ts_top_tail_pair_acc",
    "ts_top_tail_margin_violation_rate",
    "ts_top_tail_score_gap",
    "ts_top_tail_lowest_positive_mean",
    "ts_top_tail_highest_negative_mean",
    "ts_group_softmax_group_count",
    "ts_group_top1_acc",
    "ts_cross_group_pair_count",
    "ts_cross_group_pair_candidate_count",
    "ts_cross_group_cross_rank_pair_count",
    "ts_cross_group_group_id_violation_count",
    "ts_cross_group_pair_acc",
    "ts_feasibility_logit_mean_pos",
    "ts_feasibility_logit_mean_neg",
    "ts_feasibility_prob_mean_pos",
    "ts_feasibility_prob_mean_neg",
    "ts_feasibility_acc",
    "ts_feasibility_bce_example_count",
    "ts_feasibility_bce_positive_count",
    "ts_feasibility_bce_negative_count",
    "ts_feasibility_bce_positive_fraction",
    "ts_feasibility_bce_gathered_world_size",
    "ts_negative_copy_rmse_A",
    "ts_negative_copy_mean_abs_delta_pred_A",
    "inactive_anchor_pair_count",
    "inactive_anchor_pred_abs_delta_A",
    "inactive_anchor_true_abs_delta_A",
    "ts_gate_pocket_tanh_mean",
    "ts_gate_opm_tanh_mean",
    "ts_gate_pair_to_atom_tanh_mean",
    "ts_atom_cross_adaln_gate_mean",
    "ts_feasibility_encoder_atom_residual_gate",
    "ts_feasibility_encoder_pair_residual_gate",
    "ts_feasibility_encoder_corrector_residual_gate",
    "ts_feasibility_group_context_gate",
    "ts_feasibility_group_context_gate_tanh",
    "ts_feasibility_native_local_pair_evidence_gamma",
    "ts_feasibility_native_local_pair_evidence_gate",
    "ts_feasibility_enzyme_prior_gate",
    "ts_feasibility_enzyme_prior_gate_tanh",
    *TS_FEASIBILITY_BRANCH_METRIC_KEYS,
    "cross_pair_atom_gate",
    "cross_pair_residue_gate",
    "cross_pair_b_re_mean",
    "cross_pair_b_re_variance",
    "cross_pair_b_re_abs_mean",
    "cross_pair_padding_abs_max",
    "cross_pair_transpose_max_error",
    "gamma_mem",
    "gamma_mem_tanh",
    "direct_feature_norm",
    "axial_residual_norm",
    "axial_residual_direct_norm_ratio",
    "effective_axial_update_norm",
    "effective_cross_pair_norm",
    "axial_residual_padding_abs_max",
    "gamma_mem_grad_abs",
    "cross_pair_axial_grad_norm",
    "cross_pair_axial_grad_param_count",
    "cross_pair_axial_grad_tensor_count",
    "cross_pair_atom_gate_grad_abs",
    "cross_pair_residue_gate_grad_abs",
    "gamma_bond",
    "bond_guidance_raw_norm",
    "bond_guidance_norm",
    "geometry_pair_state_norm",
    "bond_guidance_geometry_ratio",
    "one_shot_bond_head_grad_norm",
    "one_shot_bond_head_grad_param_count",
    "one_shot_bond_head_grad_tensor_count",
    "gamma_bond_grad_abs",
    "reaction_attention_grad_norm",
    "reaction_attention_grad_param_count",
    "reaction_attention_grad_tensor_count",
    "reaction_latent_geo_projection_grad_norm",
    "reaction_latent_time_gate_grad_norm",
    "reaction_latent_gamma_grad_norm",
    "reaction_latent_gamma_nonzero_grad_count",
    "direct_geometry_backbone_grad_norm",
    "geometry_gradient_at_reaction_attention_output_norm",
    "geometry_gradient_at_reaction_attention_output_abs_mean",
    "geometry_gradient_at_reaction_attention_output_is_null",
    "reaction_latent_z_norm",
    "reaction_attention_forward_count",
    "one_shot_bond_forward_count",
    "bond_diffusion_nfe",
    "path_corrector_gamma",
    "path_corrector_gate_mean",
    "path_corrector_gate_abs_mean",
    "path_corrector_raw_rms",
    "path_corrector_clamped_rms",
    "path_corrector_trust_scale_mean",
    "path_corrector_applied_rms_A",
    "path_corrector_energy_profile_gamma",
    "path_corrector_energy_profile_gamma_grad_abs",
    "path_corrector_energy_profile_signal",
    "path_corrector_energy_profile_scale",
    "path_corrector_tangent_direction",
    "path_corrector_tangent_step",
    "path_corrector_supervised_forward_count",
    "path_corrector_nfe",
    "geometry_gradient_at_path_corrector_raw_norm",
    "geometry_gradient_at_path_corrector_gate_norm",
    "geometry_gradient_at_path_corrector_raw_is_null",
    "geometry_gradient_at_path_corrector_gate_is_null",
    "ts_feasibility_encoder_atom_residual_gate",
    "ts_feasibility_encoder_pair_residual_gate",
    "unimol2_raw_available_frac",
    "unimol2_body_grad_norm",
    "unimol2_adapter_grad_norm",
    "lr",
)


EVAL_LOSS_KEYS = (
    "loss",
    "loss_ts_flow_matching",
    "loss_ts_ddpm",
    "loss_ts_rec",
    "loss_delta",
    "loss_lddt",
    "loss_quality",
    "loss_ts_feasibility_bce",
    "loss_ts_contrastive",
    "loss_ts_top_tail_hard_negative",
    "loss_ts_group_softmax",
    "loss_ts_cross_group_pairwise",
    "loss_ts_negative_copy",
    "loss_mode_edit",
    "loss_mode_keep",
    "loss_mode_likelihood",
    "loss_mode_balanced_aux",
    "loss_mode_total",
    "loss_reaction_mode_balanced_aux",
    "loss_reaction_mode_consistency",
    "loss_reaction_mode_consistency_form",
    "loss_reaction_mode_consistency_break",
    "loss_reaction_mode_anchor",
    "loss_one_shot_bond_ce",
    "loss_path_corrector_return",
    "loss_path_corrector_tangent",
    "loss_path_corrector_synthetic_return",
    "loss_path_corrector_synthetic_tangent",
    "loss_path_corrector_fixed_point",
    "loss_path_corrector_signed_progress",
    "loss_path_corrector_peak_distance",
    "loss_path_corrector_energy_gap",
    "loss_path_corrector_energy_slope",
    "loss_path_corrector_peak_sharpness",
    "loss_path_corrector_profile_confidence",
    "loss_path_corrector_tangent_basis",
    "loss_path_corrector_tangent_amplitude",
    "loss_path_corrector_gate_regularization",
    "loss_path_corrector_gram",
    "path_corrector_gram_error",
    "path_corrector_supervision_fraction",
    "path_corrector_nearest_path_rms_A",
    "path_corrector_return_rmse_A",
    "path_corrector_tangent_rmse_A",
    "path_corrector_synthetic_return_rmse_A",
    "path_corrector_synthetic_tangent_rmse_A",
    "path_corrector_fixed_point_rms_A",
    "path_corrector_signed_progress_mae",
    "path_corrector_peak_distance_mae",
    "path_corrector_energy_gap_mae",
    "path_corrector_energy_slope_accuracy",
    "path_corrector_peak_sharpness_mae",
    "path_corrector_profile_confidence_mae",
    "path_corrector_tangent_basis_cosine",
    "path_corrector_tangent_amplitude_mae",
    "path_corrector_energy_segment_fraction",
    "path_corrector_energy_profile_fraction",
    "one_shot_bond_accuracy",
    "one_shot_bond_macro_f1",
    "one_shot_bond_non_keep_macro_f1",
    "one_shot_bond_exact_edit_set_accuracy",
    "one_shot_bond_predicted_keep_rate",
    "one_shot_bond_true_keep_rate",
    "reaction_mode_masked_edit_count",
    "reaction_mode_masked_keep_count",
    "reaction_mode_masked_edit_accuracy",
    "reaction_mode_masked_keep_accuracy",
    "reaction_mode_masked_accuracy",
    "reaction_mode_forming_count",
    "reaction_mode_breaking_count",
    "reaction_mode_anchor_count",
    "reaction_mode_anchor_pred_abs_delta_A",
    "loss_enzyme_condition_aux",
    "enzyme_condition_aux_acc",
    "has_enzyme_rate",
    "ts_feasibility_enzyme_mask_rate",
    "ts_feasibility_enzyme_memory_abs_mean",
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
    *TS_FEASIBILITY_BRANCH_METRIC_KEYS,
    "loss_coord",
    "loss_ts_rec_cutoff",
    "loss_ts_inactive_anchor",
    "loss_rc_bce",
    "pair_weight_mean",
    "rc_acc",
    "rc_positive_rate",
    "cutoff_pair_count",
    "inactive_anchor_pair_count",
    "inactive_anchor_pred_abs_delta_A",
    "inactive_anchor_true_abs_delta_A",
    "min_snr_weight_mean",
    "local_dist_mae_A",
    "near_pair_mae_A",
    "formed_pair_mae_A",
    "broken_pair_mae_A",
    "order_pair_mae_A",
    "formed_pair_count",
    "broken_pair_count",
    "order_pair_count",
    "coord_rmse_A",
    "quality_pred_mean",
    "quality_target_mean",
    "self_condition_rate",
    "reactant_copy_rmse_A",
    "model_minus_reactant_copy_rmse_A",
    "mean_abs_delta_true_A",
    "mean_abs_delta_pred_A",
    "RC_delta_mae_A",
    "nonRC_delta_mae_A",
    "ts_contrastive_s_mean_pos",
    "ts_contrastive_s_mean_neg",
    "ts_contrastive_s_gap",
    "ts_contrastive_margin_violation_rate",
    "ts_contrastive_pair_count",
    "ts_contrastive_pair_target_met",
    "ts_top_tail_group_count",
    "ts_top_tail_pair_acc",
    "ts_top_tail_margin_violation_rate",
    "ts_top_tail_score_gap",
    "ts_top_tail_lowest_positive_mean",
    "ts_top_tail_highest_negative_mean",
    "ts_group_softmax_group_count",
    "ts_group_top1_acc",
    "ts_cross_group_pair_count",
    "ts_cross_group_pair_candidate_count",
    "ts_cross_group_cross_rank_pair_count",
    "ts_cross_group_group_id_violation_count",
    "ts_cross_group_pair_acc",
    "ts_feasibility_logit_mean_pos",
    "ts_feasibility_logit_mean_neg",
    "ts_feasibility_prob_mean_pos",
    "ts_feasibility_prob_mean_neg",
    "ts_feasibility_acc",
    "ts_feasibility_bce_example_count",
    "ts_feasibility_bce_positive_count",
    "ts_feasibility_bce_negative_count",
    "ts_feasibility_bce_positive_fraction",
    "ts_feasibility_bce_gathered_world_size",
    "ts_negative_copy_rmse_A",
    "ts_negative_copy_mean_abs_delta_pred_A",
    "ts_diffusion_positive_only_used",
    "ts_diffusion_positive_fraction",
    "ts_diffusion_pair_count",
    "ts_total_pair_count",
)


def wandb_numeric_payload(row: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if isinstance(v, (int, float, bool))}


VAL_WANDB_KEYS = (
    "step",
    "epoch",
    "val/loss",
    "val/loss_ts_flow_matching",
    "val/loss_ts_rec",
    "val/loss_delta",
    "val/loss_lddt",
    "val/loss_quality",
    "val/loss_ts_feasibility_bce",
    "val/loss_ts_contrastive",
    "val/loss_ts_top_tail_hard_negative",
    "val/loss_ts_group_softmax",
    "val/loss_ts_cross_group_pairwise",
    "val/loss_ts_negative_copy",
    "val/loss_enzyme_condition_aux",
    "val/loss_ts_inactive_anchor",
    "val/loss_mode_edit",
    "val/loss_mode_keep",
    "val/loss_mode_likelihood",
    "val/loss_mode_balanced_aux",
    "val/loss_mode_total",
    "val/loss_reaction_mode_balanced_aux",
    "val/loss_reaction_mode_consistency",
    "val/loss_reaction_mode_consistency_form",
    "val/loss_reaction_mode_consistency_break",
    "val/loss_reaction_mode_anchor",
    "val/loss_one_shot_bond_ce",
    "val/one_shot_bond_accuracy",
    "val/one_shot_bond_macro_f1",
    "val/one_shot_bond_non_keep_macro_f1",
    "val/one_shot_bond_exact_edit_set_accuracy",
    "val/one_shot_bond_predicted_keep_rate",
    "val/one_shot_bond_true_keep_rate",
    "val/one_shot_bond_predicted_non_keep_count",
    "val/one_shot_bond_true_non_keep_count",
    "val/one_shot_bond_valid_unordered_pair_count",
    "val/one_shot_bond_molecule_count",
    "val/one_shot_bond_forward_count",
    "val/bond_diffusion_nfe",
    "val/one_shot_bond_class/keep/precision",
    "val/one_shot_bond_class/keep/recall",
    "val/one_shot_bond_class/keep/f1",
    "val/one_shot_bond_class/delete/precision",
    "val/one_shot_bond_class/delete/recall",
    "val/one_shot_bond_class/delete/f1",
    "val/one_shot_bond_class/set_single/precision",
    "val/one_shot_bond_class/set_single/recall",
    "val/one_shot_bond_class/set_single/f1",
    "val/one_shot_bond_class/set_double/precision",
    "val/one_shot_bond_class/set_double/recall",
    "val/one_shot_bond_class/set_double/f1",
    "val/one_shot_bond_class/set_triple/precision",
    "val/one_shot_bond_class/set_triple/recall",
    "val/one_shot_bond_class/set_triple/f1",
    "val/one_shot_bond_class/set_aromatic/precision",
    "val/one_shot_bond_class/set_aromatic/recall",
    "val/one_shot_bond_class/set_aromatic/f1",
    "val/reaction_mode_masked_edit_count",
    "val/reaction_mode_masked_keep_count",
    "val/reaction_mode_masked_edit_accuracy",
    "val/reaction_mode_masked_keep_accuracy",
    "val/reaction_mode_masked_accuracy",
    "val/reaction_mode_forming_count",
    "val/reaction_mode_breaking_count",
    "val/reaction_mode_anchor_count",
    "val/reaction_mode_anchor_pred_abs_delta_A",
    "val/reaction_mode_edit_pr_auc",
    "val/reaction_mode_edit_precision",
    "val/reaction_mode_edit_recall",
    "val/reaction_mode_edit_f1",
    "val/reaction_mode_macro_edit_class_f1",
    "val/reaction_mode_exact_edit_set_accuracy",
    "val/reaction_mode_action_accuracy",
    "val/reaction_mode_metric_pair_count",
    "val/reaction_mode_metric_molecule_count",
    "val/reaction_mode_target_edit_count",
    "val/reaction_mode_predicted_edit_count",
    "val/reaction_mode_categorical_nll",
    "val/reaction_mode_categorical_brier",
    "val/reaction_mode_binary_edit_brier",
    "val/reaction_mode_mean_predicted_edit_probability",
    "val/reaction_mode_total_predicted_edit_probability",
    "val/reaction_mode_expected_edit_count",
    "val/reaction_mode_target_edit_rate",
    "val/reaction_mode_expected_to_target_edit_count_ratio",
    "val/reaction_mode_probability_pair_count",
    "val/reaction_mode_class/keep/support",
    "val/reaction_mode_class/keep/f1",
    "val/reaction_mode_class/delete/support",
    "val/reaction_mode_class/delete/f1",
    "val/reaction_mode_class/set_single/support",
    "val/reaction_mode_class/set_single/f1",
    "val/reaction_mode_class/set_double/support",
    "val/reaction_mode_class/set_double/f1",
    "val/reaction_mode_class/set_triple/support",
    "val/reaction_mode_class/set_triple/f1",
    "val/reaction_mode_class/set_aromatic/support",
    "val/reaction_mode_class/set_aromatic/f1",
    "val/enzyme_condition_aux_acc",
    "val/has_enzyme_rate",
    "val/ts_feasibility_enzyme_mask_rate",
    "val/ts_feasibility_enzyme_memory_abs_mean",
    "val/ts_feasibility_encoder_timestep_mean",
    "val/ts_feasibility_encoder_state_abs_mean",
    "val/ts_feasibility_encoder_enzyme_mask_rate",
    "val/ts_feasibility_encoder_enzyme_memory_abs_mean",
    "val/ts_feasibility_encoder_uses_enzyme_condition",
    "val/ts_feasibility_encoder_flow_model_calls",
    "val/ts_feasibility_encoder_flow_endpoint_readout",
    "val/ts_feasibility_encoder_flow_source_velocity_abs_mean",
    "val/ts_feasibility_encoder_flow_endpoint_velocity_abs_mean",
    "val/ts_feasibility_encoder_flow_predictor_state_abs_mean",
    "val/ts_feasibility_encoder_flow_corrected_state_abs_mean",
    "val/ts_d_rmse_A",
    "val/local_dist_mae_A",
    "val/near_pair_mae_A",
    "val/formed_pair_mae_A",
    "val/broken_pair_mae_A",
    "val/order_pair_mae_A",
    "val/formed_pair_count",
    "val/broken_pair_count",
    "val/order_pair_count",
    "val/reactant_copy_rmse_A",
    "val/model_minus_reactant_copy_rmse_A",
    "val/ts_contrastive_s_gap",
    "val/ts_contrastive_margin_violation_rate",
    "val/ts_contrastive_pair_count",
    "val/ts_top_tail_group_count",
    "val/ts_top_tail_pair_acc",
    "val/ts_top_tail_margin_violation_rate",
    "val/ts_top_tail_score_gap",
    "val/ts_group_softmax_group_count",
    "val/ts_group_top1_acc",
    "val/ts_cross_group_pair_count",
    "val/ts_cross_group_pair_candidate_count",
    "val/ts_cross_group_cross_rank_pair_count",
    "val/ts_cross_group_group_id_violation_count",
    "val/ts_cross_group_pair_acc",
    "val/ts_feasibility_logit_mean_pos",
    "val/ts_feasibility_logit_mean_neg",
    "val/ts_feasibility_prob_mean_pos",
    "val/ts_feasibility_prob_mean_neg",
    "val/ts_feasibility_acc",
    "val/ts_feasibility_bce_example_count",
    "val/ts_feasibility_bce_positive_count",
    "val/ts_feasibility_bce_negative_count",
    "val/ts_feasibility_bce_positive_fraction",
    "val/ts_feasibility_bce_gathered_world_size",
    "val/ts_negative_copy_rmse_A",
    "val/inactive_anchor_pair_count",
    "val/inactive_anchor_pred_abs_delta_A",
    "val/inactive_anchor_true_abs_delta_A",
    "val/ts_diffusion_positive_only_used",
    "val/ts_diffusion_positive_fraction",
    "val/ts_diffusion_pair_count",
    "val/ts_total_pair_count",
    "val/ts_disc_auc",
    "val/ts_disc_aupr",
    "val/ts_disc_bedroc85",
    "val/ts_disc_bedroc20",
    "val/ts_disc_ef0_05",
    "val/ts_disc_ef0_10",
    "val/ts_disc_pareto_score",
    "val/ts_disc_top_enrichment_score",
    "val/ts_disc_top_tail_pair_acc",
    "val/ts_disc_top_tail_margin_violation_rate",
    "val/ts_disc_top_tail_score_gap",
    "val/ts_disc_reference_metrics_met",
    "val/ts_disc_reference_metrics_total",
    "val/ts_disc_reference_min_ratio",
    "val/ts_disc_reference_dominance_score",
    "val/infer_generated_examples",
    "val/infer_geometry_scored_examples",
    "val/infer_nfe_per_candidate",
    "val/infer_reaction_mode_edit_pr_auc",
    "val/infer_reaction_mode_edit_precision",
    "val/infer_reaction_mode_edit_recall",
    "val/infer_reaction_mode_edit_f1",
    "val/infer_reaction_mode_macro_edit_class_f1",
    "val/infer_reaction_mode_exact_edit_set_accuracy",
    "val/infer_reaction_mode_action_accuracy",
    "val/infer_reaction_mode_pair_count",
    "val/infer_reaction_mode_molecule_count",
    "val/infer_reaction_mode_target_edit_count",
    "val/infer_reaction_mode_predicted_edit_count",
    "val/ts_disc_rank_acc",
    "val/ts_disc_group_mrr",
    "val/ts_disc_group_hits_at_2",
    "val/ts_disc_group_rank_gmean",
    "val/ts_disc_acc_L1",
    "val/ts_disc_acc_L2",
    "val/ts_disc_acc_L3",
    "val/ts_disc_aupr_L1",
    "val/ts_disc_aupr_L2",
    "val/ts_disc_aupr_L3",
    "val/ts_disc_pair_count",
    "val/ts_disc_score_gap",
    "val/infer_dist_rmse_A_median",
    "val/infer_rmsd_reflect_A_median",
    "val/infer_model_minus_reactant_copy",
    "val/infer_positive_dist_rmse_A_median",
    "val/infer_positive_model_minus_reactant_copy",
    "val/infer_negative_dist_rmse_A_median",
    "val/infer_negative_model_minus_reactant_copy",
    "val/infer_negative_feasibility_gate_rate",
    "val/eval_with_ema",
    "best_metric",
    "best_step",
    "best_auc",
    "best_auc_step",
    "checkpoint_metric_raw",
    "checkpoint_gate_value",
    "checkpoint_gate_passed",
    "checkpoint_improved",
    "early_stop_best_metric",
    "early_stop_improved",
    "bad_evals",
    "lr_multiplier",
)


def wandb_core_payload(row: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {key: row[key] for key in keys if isinstance(row.get(key), (int, float, bool))}


class ModelEMA:
    def __init__(
        self,
        model: torch.nn.Module,
        decay: float,
        *,
        exact_copy_prefixes: tuple[str, ...] = (),
    ) -> None:
        self.decay = float(decay)
        self.exact_copy_prefixes = tuple(
            str(prefix) for prefix in exact_copy_prefixes
        )
        self.shadow = {key: value.detach().clone() for key, value in model.state_dict().items()}
        self.backup: dict[str, torch.Tensor] | None = None

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        state = model.state_dict()
        for key, value in state.items():
            current = value.detach()
            if key not in self.shadow:
                self.shadow[key] = current.clone()
                continue
            shadow_value = self.shadow[key]
            if any(
                key.startswith(prefix)
                for prefix in self.exact_copy_prefixes
            ):
                shadow_value.copy_(current.to(device=shadow_value.device))
                continue
            if torch.is_floating_point(shadow_value):
                shadow_value.mul_(self.decay).add_(current.to(device=shadow_value.device), alpha=1.0 - self.decay)
            else:
                shadow_value.copy_(current.to(device=shadow_value.device))

    @torch.no_grad()
    def apply_to(self, model: torch.nn.Module) -> None:
        self.backup = {key: value.detach().clone() for key, value in model.state_dict().items()}
        model.load_state_dict(self.shadow, strict=True)

    @torch.no_grad()
    def restore(self, model: torch.nn.Module) -> None:
        if self.backup is None:
            return
        model.load_state_dict(self.backup, strict=True)
        self.backup = None

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        expected_keys = set(self.shadow)
        incoming_keys = set(state)
        missing = sorted(expected_keys - incoming_keys)
        unexpected = sorted(incoming_keys - expected_keys)
        if missing or unexpected:
            raise RuntimeError(
                "EMA checkpoint key mismatch: "
                f"missing={missing[:16]} unexpected={unexpected[:16]}"
            )
        restored: dict[str, torch.Tensor] = {}
        for key, target in self.shadow.items():
            value = state[key]
            if not torch.is_tensor(value):
                raise TypeError(
                    f"EMA checkpoint value for {key!r} is not a tensor"
                )
            if tuple(value.shape) != tuple(target.shape):
                raise RuntimeError(
                    "EMA checkpoint shape mismatch: "
                    f"key={key!r} expected={tuple(target.shape)} "
                    f"actual={tuple(value.shape)}"
                )
            # Checkpoints are loaded with map_location='cpu'.  Preserve the
            # live shadow's device and dtype so a recovery cannot silently turn
            # every subsequent EMA update into a full-model device transfer.
            restored[key] = value.detach().to(
                device=target.device,
                dtype=target.dtype,
            ).clone()
        self.shadow = restored

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {
            key: value.detach().cpu().clone()
            for key, value in self.shadow.items()
        }


def hash_state_prefixes(
    state: dict[str, torch.Tensor],
    prefixes: tuple[str, ...],
) -> str:
    names = [
        name
        for name in sorted(state)
        if any(name.startswith(prefix) for prefix in prefixes)
    ]
    if not names:
        raise RuntimeError(f"frozen hash prefixes matched no state: {prefixes}")
    digest = hashlib.sha256()
    for name in names:
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def validate_ema_exact_copy_prefix_contract(
    frozen_prefixes: tuple[str, ...],
    ema_exact_copy_prefixes: tuple[str, ...],
) -> None:
    """Require every hash-protected frozen prefix to be copied exactly by EMA."""

    missing = sorted(set(frozen_prefixes) - set(ema_exact_copy_prefixes))
    if missing:
        raise RuntimeError(
            "EMA exact-copy prefixes must contain every frozen hash prefix: "
            f"missing={missing} ema={ema_exact_copy_prefixes} "
            f"frozen={frozen_prefixes}"
        )


def verify_raw_ema_bitwise_contract(
    model: torch.nn.Module,
    ema: ModelEMA | None,
    *,
    exact_copy_prefixes: tuple[str, ...],
    frozen_prefixes: tuple[str, ...] = (),
    expected_frozen_hash: str | None = None,
    context: str,
) -> dict[str, Any]:
    """Prove raw/EMA equality and optional frozen-base immutability.

    Equality is checked tensor-by-tensor (including device, dtype, and shape),
    then recorded as SHA256 digests for checkpoint provenance.  Hash-protected
    prefixes are additionally compared with their initializer digest.
    """

    if ema is None:
        raise RuntimeError(
            f"raw/EMA bitwise contract requires EMA to be enabled: context={context}"
        )
    if not exact_copy_prefixes:
        raise RuntimeError(
            "raw/EMA bitwise contract requires train.ema_exact_copy_prefixes"
        )
    raw_state = model.state_dict()
    ema_state = ema.shadow
    raw_names = {
        name
        for name in raw_state
        if any(name.startswith(prefix) for prefix in exact_copy_prefixes)
    }
    ema_names = {
        name
        for name in ema_state
        if any(name.startswith(prefix) for prefix in exact_copy_prefixes)
    }
    if not raw_names:
        raise RuntimeError(
            f"raw/EMA exact-copy prefixes matched no model state: {exact_copy_prefixes}"
        )
    missing = sorted(raw_names - ema_names)
    unexpected = sorted(ema_names - raw_names)
    mismatched: list[str] = []
    for name in sorted(raw_names & ema_names):
        raw_value = raw_state[name].detach()
        ema_value = ema_state[name].detach()
        if (
            raw_value.device != ema_value.device
            or raw_value.dtype != ema_value.dtype
            or tuple(raw_value.shape) != tuple(ema_value.shape)
            or not torch.equal(raw_value, ema_value)
        ):
            mismatched.append(name)
    if missing or unexpected or mismatched:
        raise RuntimeError(
            "raw/EMA bitwise contract failed: "
            f"context={context} missing={missing[:16]} "
            f"unexpected={unexpected[:16]} mismatched={mismatched[:16]}"
        )

    raw_hash = hash_state_prefixes(raw_state, exact_copy_prefixes)
    ema_hash = hash_state_prefixes(ema_state, exact_copy_prefixes)
    if raw_hash != ema_hash:
        raise RuntimeError(
            "raw/EMA hashes differ despite tensor equality audit: "
            f"context={context} raw={raw_hash} ema={ema_hash}"
        )
    report: dict[str, Any] = {
        "context": str(context),
        "prefixes": list(exact_copy_prefixes),
        "tensor_count": len(raw_names),
        "raw_sha256": raw_hash,
        "ema_sha256": ema_hash,
        "bitwise_equal": True,
    }
    if frozen_prefixes:
        frozen_raw_hash = hash_state_prefixes(raw_state, frozen_prefixes)
        frozen_ema_hash = hash_state_prefixes(ema_state, frozen_prefixes)
        if frozen_raw_hash != frozen_ema_hash:
            raise RuntimeError(
                "frozen raw/EMA hashes differ: "
                f"context={context} raw={frozen_raw_hash} ema={frozen_ema_hash}"
            )
        normalized_expected = str(expected_frozen_hash or "").lower()
        if normalized_expected and (
            frozen_raw_hash != normalized_expected
            or frozen_ema_hash != normalized_expected
        ):
            raise RuntimeError(
                "frozen base changed from its expected initializer digest: "
                f"context={context} expected={normalized_expected} "
                f"raw={frozen_raw_hash} ema={frozen_ema_hash}"
            )
        report.update(
            {
                "frozen_prefixes": list(frozen_prefixes),
                "frozen_expected_sha256": normalized_expected or None,
                "frozen_raw_sha256": frozen_raw_hash,
                "frozen_ema_sha256": frozen_ema_hash,
                "frozen_unchanged": bool(
                    not normalized_expected
                    or frozen_raw_hash == normalized_expected
                ),
            }
        )
    return report


def frozen_prefix_status(
    model: torch.nn.Module,
    prefixes: tuple[str, ...],
) -> dict[str, Any]:
    matching: list[str] = []
    trainable: list[str] = []
    with_grad: list[str] = []
    for name, parameter in model.named_parameters():
        if not any(name.startswith(prefix) for prefix in prefixes):
            continue
        matching.append(name)
        if parameter.requires_grad:
            trainable.append(name)
        if parameter.grad is not None:
            with_grad.append(name)
    if not matching:
        raise RuntimeError(f"frozen prefixes matched no parameters: {prefixes}")
    return {
        "prefixes": list(prefixes),
        "matching_parameter_count": len(matching),
        "trainable_parameter_count": len(trainable),
        "parameters_with_grad_count": len(with_grad),
        "trainable_examples": trainable[:16],
        "gradient_examples": with_grad[:16],
        "unchanged": not trainable and not with_grad,
    }

def checkpoint_model_state(model: torch.nn.Module, ema: ModelEMA | None, *, use_ema: bool) -> dict[str, torch.Tensor]:
    if use_ema and ema is not None:
        return ema.state_dict()
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def smoothed_metric(values: list[float], window: int, mode: str) -> float:
    finite = [float(v) for v in values[-max(1, int(window)) :] if math.isfinite(float(v))]
    if not finite:
        return float(values[-1]) if values else float("nan")
    if str(mode).lower() == "mean":
        return float(np.mean(finite))
    return float(np.median(np.asarray(finite, dtype=np.float64)))


def metric_improved(value: float, best: float, *, mode: str, min_delta: float) -> bool:
    if str(mode).lower() == "max":
        return value > best + min_delta
    return value < best - min_delta


def checkpoint_gate_passes(value: float, *, mode: str, threshold: float) -> bool:
    normalized_mode = str(mode).lower()
    if normalized_mode not in {"min", "max"}:
        raise ValueError(f"checkpoint_gate_mode must be 'min' or 'max', got {mode!r}")
    numeric_value = float(value)
    numeric_threshold = float(threshold)
    if not math.isfinite(numeric_value):
        raise ValueError(f"checkpoint gate value is not finite: {numeric_value}")
    if not math.isfinite(numeric_threshold):
        raise ValueError(f"checkpoint_gate_threshold is not finite: {numeric_threshold}")
    if normalized_mode == "max":
        return numeric_value >= numeric_threshold
    return numeric_value <= numeric_threshold


def lexicographic_metric_improved(
    primary: float,
    secondary: float | None,
    best_primary: float,
    best_secondary: float | None,
    *,
    primary_mode: str,
    primary_min_delta: float,
    secondary_mode: str,
    secondary_min_delta: float,
) -> bool:
    if metric_improved(primary, best_primary, mode=primary_mode, min_delta=primary_min_delta):
        return True
    if secondary is None or best_secondary is None:
        return False
    if primary != best_primary:
        return False
    return metric_improved(
        secondary,
        best_secondary,
        mode=secondary_mode,
        min_delta=secondary_min_delta,
    )


def metric_value(
    row: dict[str, Any],
    key: str,
    *,
    required: bool,
    fallback_key: str | None = None,
) -> float:
    if key in row:
        value = float(row[key])
    elif required:
        raise KeyError(f"required validation metric is missing: {key}")
    elif fallback_key is not None and fallback_key in row:
        value = float(row[fallback_key])
    else:
        raise KeyError(f"validation metric is missing: {key}")
    if not math.isfinite(value):
        raise ValueError(f"validation metric is not finite: {key}={value}")
    return value


def optional_metric_value(row: dict[str, Any], key: str) -> float | None:
    if key not in row:
        return None
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError(f"validation metric is not finite: {key}={value}")
    return value


def collect_optional_tensor_metrics(
    values: dict[str, Any],
    keys: tuple[str, ...],
) -> dict[str, float]:
    """Collect requested tensor metrics without introducing caller-local names."""
    metrics: dict[str, float] = {}
    for key in keys:
        value = values.get(key)
        if torch.is_tensor(value):
            metrics[key] = float(value.detach().float().mean().cpu())
    return metrics


def recover_eval_state_from_events(
    events_path: Path,
    *,
    max_step: int,
    checkpoint_metric: str,
    checkpoint_mode: str,
    checkpoint_min_delta: float,
    early_stop_metric: str,
    early_stop_mode: str,
    early_stop_min_delta: float,
    early_stop_smoothing_window: int,
    early_stop_smoothing_mode: str,
    lr_plateau_enabled: bool,
    lr_plateau_metric: str,
    lr_plateau_mode: str,
    lr_plateau_min_delta: float,
    lr_plateau_patience: int,
    lr_plateau_factor: float,
    base_lr: float,
    min_lr: float,
    checkpoint_secondary_metric: str | None = None,
    checkpoint_secondary_mode: str = "max",
    checkpoint_secondary_min_delta: float = 0.0,
    checkpoint_gate_metric: str | None = None,
    checkpoint_gate_mode: str = "min",
    checkpoint_gate_threshold: float | None = None,
) -> dict[str, Any] | None:
    if checkpoint_gate_metric is not None and checkpoint_gate_threshold is None:
        raise ValueError("checkpoint_gate_threshold is required when checkpoint_gate_metric is configured")
    if not events_path.exists():
        return None
    rows_by_step: dict[int, dict[str, Any]] = {}
    for line in events_path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("split") != "val":
            continue
        row_step = int(row.get("step", -1))
        if row_step < 0 or row_step > int(max_step):
            continue
        rows_by_step[row_step] = row
    best_metric = float("-inf") if str(early_stop_mode).lower() == "max" else float("inf")
    best_step = 0
    checkpoint_best_metric = float("-inf") if str(checkpoint_mode).lower() == "max" else float("inf")
    checkpoint_best_secondary = (
        float("-inf") if str(checkpoint_secondary_mode).lower() == "max" else float("inf")
    )
    checkpoint_best_step = 0
    best_auc = float("-inf")
    best_auc_step = 0
    bad_evals = 0
    metric_history: list[float] = []
    lr_multiplier = 1.0
    lr_plateau_best = float("-inf") if str(lr_plateau_mode).lower() == "max" else float("inf")
    lr_plateau_bad = 0
    last_step = 0
    last_metric_raw = float("nan")
    last_metric_smoothed = float("nan")
    last_checkpoint_gate_value: float | None = None
    last_checkpoint_gate_passed: bool | None = None
    eval_count = 0
    for row_step in sorted(rows_by_step):
        row = rows_by_step[row_step]
        checkpoint_gate_value = (
            metric_value(row, checkpoint_gate_metric, required=True)
            if checkpoint_gate_metric is not None
            else None
        )
        checkpoint_gate_passed = (
            checkpoint_gate_passes(
                checkpoint_gate_value,
                mode=checkpoint_gate_mode,
                threshold=float(checkpoint_gate_threshold),
            )
            if checkpoint_gate_value is not None
            else None
        )
        last_checkpoint_gate_value = checkpoint_gate_value
        last_checkpoint_gate_passed = checkpoint_gate_passed
        checkpoint_raw = row.get(checkpoint_metric)
        if checkpoint_raw is not None:
            checkpoint_value = float(checkpoint_raw)
            secondary_raw = row.get(checkpoint_secondary_metric) if checkpoint_secondary_metric else None
            secondary_value = float(secondary_raw) if secondary_raw is not None else None
            if (
                math.isfinite(checkpoint_value)
                and (secondary_value is None or math.isfinite(secondary_value))
                and lexicographic_metric_improved(
                    checkpoint_value,
                    secondary_value,
                    checkpoint_best_metric,
                    checkpoint_best_secondary if checkpoint_secondary_metric else None,
                    primary_mode=checkpoint_mode,
                    primary_min_delta=checkpoint_min_delta,
                    secondary_mode=checkpoint_secondary_mode,
                    secondary_min_delta=checkpoint_secondary_min_delta,
                )
                and checkpoint_gate_passed is not False
            ):
                checkpoint_best_metric = checkpoint_value
                if secondary_value is not None:
                    checkpoint_best_secondary = secondary_value
                checkpoint_best_step = row_step
        auc_raw = row.get("val/ts_disc_auc")
        if auc_raw is not None:
            auc_value = float(auc_raw)
            if math.isfinite(auc_value) and auc_value > best_auc:
                best_auc = auc_value
                best_auc_step = row_step
        early_stop_raw_value = row.get(early_stop_metric)
        if early_stop_raw_value is None:
            continue
        metric_raw = float(early_stop_raw_value)
        if not math.isfinite(metric_raw):
            continue
        metric_history.append(metric_raw)
        metric = smoothed_metric(metric_history, early_stop_smoothing_window, early_stop_smoothing_mode)
        if metric_improved(metric, best_metric, mode=early_stop_mode, min_delta=early_stop_min_delta):
            best_metric = metric
            best_step = row_step
            bad_evals = 0
        else:
            bad_evals += 1
        if lr_plateau_enabled:
            plateau_raw = row.get(lr_plateau_metric)
            if plateau_raw is not None:
                plateau_value = float(plateau_raw)
            else:
                plateau_value = float("nan")
            if math.isfinite(plateau_value):
                if metric_improved(plateau_value, lr_plateau_best, mode=lr_plateau_mode, min_delta=lr_plateau_min_delta):
                    lr_plateau_best = plateau_value
                    lr_plateau_bad = 0
                else:
                    lr_plateau_bad += 1
                    if lr_plateau_patience > 0 and lr_plateau_bad >= lr_plateau_patience:
                        min_multiplier = float(min_lr) / max(float(base_lr), 1.0e-12)
                        lr_multiplier = max(min_multiplier, float(lr_multiplier) * float(lr_plateau_factor))
                        lr_plateau_bad = 0
        eval_count += 1
        last_step = row_step
        last_metric_raw = metric_raw
        last_metric_smoothed = metric
    if eval_count <= 0:
        return None
    return {
        "best_metric": best_metric,
        "best_step": best_step,
        "checkpoint_best_metric": checkpoint_best_metric,
        "checkpoint_best_secondary_metric": checkpoint_best_secondary,
        "checkpoint_best_step": checkpoint_best_step,
        "best_auc": best_auc,
        "best_auc_step": best_auc_step,
        "bad_evals": bad_evals,
        "metric_history": metric_history,
        "lr_multiplier": lr_multiplier,
        "lr_plateau_best": lr_plateau_best,
        "lr_plateau_bad": lr_plateau_bad,
        "last_val_step": last_step,
        "last_metric_raw": last_metric_raw,
        "last_metric_smoothed": last_metric_smoothed,
        "checkpoint_gate_value": last_checkpoint_gate_value,
        "checkpoint_gate_passed": last_checkpoint_gate_passed,
        "eval_count": eval_count,
    }


def parse_int_sequence(value: Any, default: list[int]) -> list[int]:
    if value is None:
        return [int(v) for v in default]
    if isinstance(value, (list, tuple)):
        return [int(v) for v in value]
    text = str(value).strip()
    if not text:
        return [int(v) for v in default]
    return [int(part.strip()) for part in text.split(",") if part.strip()]


def add_train_wandb_aliases(payload: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    for key in TRAIN_WANDB_KEYS:
        value = row.get(key)
        if isinstance(value, (int, float, bool)):
            payload[f"train/{key}"] = value
    for key, value in row.items():
        if (
            isinstance(value, (int, float, bool))
            and key.startswith(
                (
                    "reaction_latent_gamma_layer_",
                    "reaction_latent_lambda_",
                    "reaction_latent_projected_norm_layer_",
                    "reaction_latent_reaction_residual_norm_layer_",
                    "reaction_latent_base_residual_norm_layer_",
                    "reaction_latent_reaction_base_ratio_layer_",
                )
            )
        ):
            payload[f"train/{key}"] = value
    return payload


def _ts_discriminator_base_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, "module") else model


def set_training_mode_with_frozen_eval(
    model: torch.nn.Module,
    frozen_eval_module_prefixes: list[str] | tuple[str, ...],
) -> dict[str, bool]:
    """Enable training while keeping frozen feature extractors deterministic."""
    model.train()
    base = _ts_discriminator_base_model(model)
    modules = dict(base.named_modules())
    applied: dict[str, bool] = {}
    for raw_prefix in frozen_eval_module_prefixes:
        prefix = str(raw_prefix).strip().rstrip(".")
        if not prefix:
            continue
        matched = False
        for name, module in modules.items():
            if name == prefix or name.startswith(prefix + "."):
                module.eval()
                matched = True
        if not matched:
            raise KeyError(f"frozen eval module prefix did not match the model: {raw_prefix!r}")
        applied[prefix] = True
    return applied


def resumed_epoch_and_batch_offset(step: int, loader_length: int) -> tuple[int, int]:
    if loader_length <= 0:
        raise ValueError("training loader must contain at least one batch")
    return divmod(max(0, int(step)), int(loader_length))


class DistributedNoPadSampler(Sampler[int]):
    """Shard eval datasets across ranks without padding duplicate examples."""

    def __init__(self, dataset: torch.utils.data.Dataset, *, num_replicas: int, rank: int) -> None:
        self.dataset = dataset
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        if self.num_replicas <= 0:
            raise ValueError("num_replicas must be positive")
        if not (0 <= self.rank < self.num_replicas):
            raise ValueError(f"rank {self.rank} must be in [0, {self.num_replicas})")

    def __iter__(self):
        return iter(range(self.rank, len(self.dataset), self.num_replicas))

    def __len__(self) -> int:
        n = len(self.dataset)
        if self.rank >= n:
            return 0
        return (n - 1 - self.rank) // self.num_replicas + 1

    def set_epoch(self, epoch: int) -> None:
        return None


class ResumableDistributedSampler(DistributedSampler):
    """Skip completed rank-local batches once without loading their samples."""

    def __init__(self, *args: Any, batch_size: int, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.batch_size = int(batch_size)
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self._skip_samples_once = 0

    def __iter__(self):
        indices = list(super().__iter__())
        skip = min(self._skip_samples_once, len(indices))
        self._skip_samples_once = 0
        return iter(indices[skip:])

    def skip_batches_once(self, count: int) -> None:
        count = int(count)
        if count < 0:
            raise ValueError("resume batch count cannot be negative")
        samples = count * self.batch_size
        if samples > len(self):
            raise ValueError(
                f"cannot skip {count} batches ({samples} samples) from rank-local sampler of length {len(self)}"
            )
        self._skip_samples_once = samples


def _fill_ts_discriminator_only_out_metrics(out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    zero = batch["D_R"].sum() * 0.0
    for key in ("loss_ts_ddpm", "loss_ts_rec", "ts_d_mae", "ts_d_rmse", "symmetry_error"):
        out.setdefault(key, zero)
    return out


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    rec_weight: float,
    pair_loss_cfg: dict[str, Any],
    distance_scale: float,
    eval_timesteps: list[int],
    max_batches: int,
    distributed: bool,
    rank: int,
    seed: int,
    feature_dims: dict[str, int] | None = None,
    discriminator_rows_output: list[dict[str, Any]] | None = None,
) -> dict[str, float]:
    model.eval()
    eval_pair_loss_cfg = evaluation_pair_loss_config(pair_loss_cfg)
    base_model = model.module if hasattr(model, "module") else model
    max_timestep = int(getattr(getattr(base_model, "scheduler", None), "num_timesteps", 1000)) - 1
    sums = torch.zeros(5, device=device, dtype=torch.float64)
    # [pair_count, ddpm_mse_sum, rec_mse_sum, mae_sum, example_count]
    loss_sums = torch.zeros(len(EVAL_LOSS_KEYS), device=device, dtype=torch.float64)
    loss_counts = torch.zeros(len(EVAL_LOSS_KEYS), device=device, dtype=torch.float64)
    pair_weight_max = torch.zeros(1, device=device, dtype=torch.float64)
    sym_max = torch.zeros(1, device=device, dtype=torch.float64)
    d_re_abs_max = torch.zeros(1, device=device, dtype=torch.float64)
    disc_rows: list[dict[str, Any]] = []
    discriminator_only = bool(pair_loss_cfg.get("ts_discriminator_only", pair_loss_cfg.get("ts_feasibility_only", False)))
    rmcd_mode_accumulator = (
        RMCDModeMetricAccumulator(
            edit_threshold=float(pair_loss_cfg.get("reaction_mode_edit_threshold", 0.5))
        )
        if bool(getattr(base_model, "use_reaction_mode_diffusion", False))
        and not discriminator_only
        else None
    )
    one_shot_bond_accumulator = (
        RMCDModeMetricAccumulator(edit_threshold=0.5)
        if (
            bool(getattr(base_model, "use_one_shot_bond_attention", False))
            or bool(getattr(base_model, "use_static_reaction_latent", False))
        )
        and not discriminator_only
        else None
    )
    timestep_values = [int(eval_timesteps[0])] if discriminator_only and eval_timesteps else list(eval_timesteps)
    for batch_idx, raw_batch in enumerate(loader):
        if max_batches and batch_idx >= max_batches:
            break
        batch = to_device(raw_batch, device)
        if feature_dims is not None:
            batch = pad_batch_feature_dims(batch, feature_dims)
        pair_count = make_offdiag_mask(batch["R_atom_mask"]).sum().to(device=device, dtype=torch.float64)
        if pair_count.item() <= 0:
            continue
        if rmcd_mode_accumulator is not None:
            probe_t = torch.full(
                (batch["D_TS"].shape[0],),
                max_timestep,
                device=device,
                dtype=torch.long,
            )
            probe_generator = torch.Generator(device=device)
            probe_generator.manual_seed(
                int(seed) + 7_919_113 + batch_idx * 97 + rank * 1009
            )
            probe_noise = sample_symmetric_noise(
                tuple(batch["D_R"].shape),
                device=device,
                dtype=batch["D_R"].dtype,
                generator=probe_generator,
            )
            probe_out = model(
                batch,
                t=probe_t,
                noise=probe_noise,
                reaction_mode_generator=probe_generator,
            )
            rmcd_mode_accumulator.update(
                probe_out["reaction_mode_logits"],
                probe_out["reaction_mode_target"],
                probe_out["reaction_mode_valid_mask"],
                prediction_kind="logits",
            )
        one_shot_bond_updated = False
        for t_value in timestep_values:
            t_value = max(0, min(int(t_value), max_timestep))
            t = torch.full((batch["D_TS"].shape[0],), int(t_value), device=device, dtype=torch.long)
            if discriminator_only:
                out = model(batch, t=t, task="ts_feasibility")
                out = _fill_ts_discriminator_only_out_metrics(out, batch)
                enhanced = compute_ts_discriminator_losses(
                    out,
                    batch,
                    eval_pair_loss_cfg,
                    distance_scale=distance_scale,
                )
            else:
                if bool(getattr(base_model, "use_ts_flow_matching", False)):
                    out = model(batch, t=t)
                else:
                    gen = torch.Generator(device=device)
                    gen.manual_seed(int(seed) + int(t_value) * 1000003 + batch_idx * 97 + rank * 1009)
                    noise = sample_symmetric_noise(
                        tuple(batch["D_TS"].shape),
                        device=device,
                        dtype=batch["D_TS"].dtype,
                        generator=gen,
                    )
                    out = model(
                        batch,
                        t=t,
                        noise=noise,
                        **(
                            {"reaction_mode_generator": gen}
                            if bool(getattr(base_model, "use_reaction_mode_diffusion", False))
                            else {}
                        ),
                    )
                enhanced = compute_ts_training_losses(
                    out,
                    batch,
                    pair_loss_cfg,
                    distance_scale=distance_scale,
                    rec_weight=rec_weight,
                )
                if (
                    one_shot_bond_accumulator is not None
                    and not one_shot_bond_updated
                ):
                    forward_count = int(
                        round(
                            float(
                                out["one_shot_bond_forward_count"]
                                .detach()
                                .cpu()
                                .item()
                            )
                        )
                    )
                    bond_diffusion_nfe = int(
                        round(
                            float(
                                out["bond_diffusion_nfe"]
                                .detach()
                                .cpu()
                                .item()
                            )
                        )
                    )
                    if forward_count != 1 or bond_diffusion_nfe != 0:
                        raise RuntimeError(
                            "one-shot validation invariant failed: "
                            f"forward_count={forward_count} "
                            f"bond_diffusion_nfe={bond_diffusion_nfe}"
                        )
                    one_shot_bond_accumulator.update(
                        out["one_shot_bond_probability"],
                        out["one_shot_bond_target"],
                        out["one_shot_bond_valid_mask"],
                        prediction_kind="probabilities",
                        reactant_bonds=batch["R_bond_type_matrix"],
                    )
                    one_shot_bond_updated = True
            batch_examples = float(batch["D_TS"].shape[0])
            sums[0] += pair_count
            sums[1] += out["loss_ts_ddpm"].detach().double() * pair_count
            sums[2] += out["loss_ts_rec"].detach().double() * pair_count
            sums[3] += out["ts_d_mae"].detach().double() * pair_count
            sums[4] += batch_examples
            for key_idx, key in enumerate(EVAL_LOSS_KEYS):
                metric_value = enhanced.get(key, out.get(key))
                if not torch.is_tensor(metric_value):
                    continue
                weight = 1.0 if key == "cutoff_pair_count" else batch_examples
                loss_sums[key_idx] += metric_value.detach().double() * weight
                loss_counts[key_idx] += weight
            pair_weight_max = torch.maximum(pair_weight_max, enhanced["pair_weight_max"].detach().double().view(1))
            sym_max = torch.maximum(sym_max, out["symmetry_error"].detach().double().view(1))
            if "D_RE" in batch:
                d_re_abs_max = torch.maximum(d_re_abs_max, masked_d_re_abs_max(batch).view(1))
            if "ts_contrastive_group_id" in batch and "ts_contrastive_is_positive" in batch:
                disc_scores = ts_feasibility_scores(
                    out,
                    batch,
                    make_offdiag_mask(batch["R_atom_mask"]),
                    distance_scale=distance_scale,
                ).detach().cpu()
                group_ids = batch["ts_contrastive_group_id"].detach().cpu().tolist()
                positives = batch["ts_contrastive_is_positive"].detach().cpu().tolist()
                level_ids = batch.get("ts_contrastive_ec_level_id")
                level_list = level_ids.detach().cpu().tolist() if torch.is_tensor(level_ids) else [0] * len(group_ids)
                work_ids = batch.get("work_id", [-1] * len(group_ids))
                ekeys = batch.get("ekey", [""] * len(group_ids))
                if torch.is_tensor(work_ids):
                    work_ids = work_ids.detach().cpu().tolist()
                for i, score in enumerate(disc_scores.tolist()):
                    disc_rows.append(
                        {
                            "group_id": int(group_ids[i]),
                            "work_id": int(work_ids[i]),
                            "candidate_ekey": str(ekeys[i]),
                            "is_positive": bool(positives[i]),
                            "ec_level_id": int(level_list[i]),
                            "score": float(score),
                            "rank_id": int(rank),
                        }
                    )
    if distributed:
        dist.all_reduce(sums, op=dist.ReduceOp.SUM)
        dist.all_reduce(loss_sums, op=dist.ReduceOp.SUM)
        dist.all_reduce(loss_counts, op=dist.ReduceOp.SUM)
        dist.all_reduce(pair_weight_max, op=dist.ReduceOp.MAX)
        dist.all_reduce(sym_max, op=dist.ReduceOp.MAX)
        dist.all_reduce(d_re_abs_max, op=dist.ReduceOp.MAX)
        world_size = dist.get_world_size()
        gathered_rows: list[list[dict[str, Any]] | None] | None = [None for _ in range(world_size)] if rank == 0 else None
        dist.gather_object(disc_rows, gathered_rows, dst=0)
        disc_rows = [row for shard in (gathered_rows or []) if shard is not None for row in shard] if rank == 0 else []
        if rmcd_mode_accumulator is not None:
            local_payload = rmcd_mode_accumulator.to_payload(json_safe=False)
            gathered_mode_payloads: list[dict[str, Any] | None] | None = (
                [None for _ in range(world_size)] if rank == 0 else None
            )
            dist.gather_object(local_payload, gathered_mode_payloads, dst=0)
            if rank == 0:
                rmcd_mode_accumulator = RMCDModeMetricAccumulator.merge_payloads(
                    payload
                    for payload in (gathered_mode_payloads or [])
                    if payload is not None
                )
        if one_shot_bond_accumulator is not None:
            local_payload = one_shot_bond_accumulator.to_payload(json_safe=False)
            gathered_bond_payloads: list[dict[str, Any] | None] | None = (
                [None for _ in range(world_size)] if rank == 0 else None
            )
            dist.gather_object(
                local_payload,
                gathered_bond_payloads,
                dst=0,
            )
            if rank == 0:
                one_shot_bond_accumulator = (
                    RMCDModeMetricAccumulator.merge_payloads(
                        payload
                        for payload in (gathered_bond_payloads or [])
                        if payload is not None
                    )
                )
    denom = sums[0].clamp_min(1.0)
    loss_ts_ddpm_unweighted = (sums[1] / denom).item()
    loss_ts_rec_unweighted = (sums[2] / denom).item()
    ts_d_mae = (sums[3] / denom).item()
    ts_d_rmse = math.sqrt(max(loss_ts_rec_unweighted, 0.0))
    metrics = {
        key: (loss_sums[idx] / loss_counts[idx].clamp_min(1.0)).item()
        for idx, key in enumerate(EVAL_LOSS_KEYS)
        if loss_counts[idx].item() > 0
    }
    metrics.update(
        {
        "loss_ts_ddpm_unweighted": loss_ts_ddpm_unweighted,
        "loss_ts_rec_mse_unweighted": loss_ts_rec_unweighted,
        "ts_d_mae": ts_d_mae,
        "ts_d_rmse": ts_d_rmse,
        "ts_d_mae_A": ts_d_mae * distance_scale,
        "ts_d_rmse_A": ts_d_rmse * distance_scale,
        "pair_weight_max": pair_weight_max.item(),
        "cutoff_pair_evals": loss_sums[EVAL_LOSS_KEYS.index("cutoff_pair_count")].item()
        if "cutoff_pair_count" in EVAL_LOSS_KEYS
        else 0.0,
        "symmetry_error": sym_max.item(),
        "examples": sums[4].item() / max(len(eval_timesteps), 1),
        "pair_evals": sums[0].item(),
        "ts_disc_d_re_abs_max": d_re_abs_max.item(),
        }
    )
    if rmcd_mode_accumulator is not None and (not distributed or rank == 0):
        mode_metrics = rmcd_mode_accumulator.compute()
        scalar_mapping = {
            "edit_pr_auc": "reaction_mode_edit_pr_auc",
            "edit_precision": "reaction_mode_edit_precision",
            "edit_recall": "reaction_mode_edit_recall",
            "edit_f1": "reaction_mode_edit_f1",
            "macro_edit_class_f1": "reaction_mode_macro_edit_class_f1",
            "exact_edit_set_accuracy": "reaction_mode_exact_edit_set_accuracy",
            "mode_action_accuracy": "reaction_mode_action_accuracy",
            "num_pairs": "reaction_mode_metric_pair_count",
            "num_molecules": "reaction_mode_metric_molecule_count",
            "num_target_edits": "reaction_mode_target_edit_count",
            "num_predicted_edits": "reaction_mode_predicted_edit_count",
            "categorical_nll": "reaction_mode_categorical_nll",
            "categorical_brier": "reaction_mode_categorical_brier",
            "binary_edit_brier": "reaction_mode_binary_edit_brier",
            "mean_predicted_edit_probability": "reaction_mode_mean_predicted_edit_probability",
            "total_predicted_edit_probability": "reaction_mode_total_predicted_edit_probability",
            "expected_edit_count": "reaction_mode_expected_edit_count",
            "target_edit_rate": "reaction_mode_target_edit_rate",
            "expected_to_target_edit_count_ratio": "reaction_mode_expected_to_target_edit_count_ratio",
            "num_probability_pairs": "reaction_mode_probability_pair_count",
        }
        for source_key, metric_key in scalar_mapping.items():
            value = mode_metrics.get(source_key)
            if isinstance(value, (int, float)):
                metrics[metric_key] = float(value)
        for class_name, class_metrics in mode_metrics["per_class"].items():
            safe_name = str(class_name).lower()
            metrics[f"reaction_mode_class/{safe_name}/support"] = float(
                class_metrics["support"]
            )
            class_f1 = class_metrics.get("f1")
            if isinstance(class_f1, (int, float)):
                metrics[f"reaction_mode_class/{safe_name}/f1"] = float(class_f1)
    if one_shot_bond_accumulator is not None and (
        not distributed or rank == 0
    ):
        bond_report = clean_action_classification_report(
            one_shot_bond_accumulator
        )
        metrics.update(
            {
                "loss_one_shot_bond_ce": float(
                    bond_report.get("categorical_nll") or 0.0
                ),
                "one_shot_bond_accuracy": float(
                    bond_report["overall_accuracy"]
                ),
                "one_shot_bond_macro_f1": float(bond_report["macro_f1"]),
                "one_shot_bond_non_keep_macro_f1": float(
                    bond_report["non_keep_macro_f1"]
                ),
                "one_shot_bond_exact_edit_set_accuracy": float(
                    bond_report["exact_edit_set_accuracy"]
                ),
                "one_shot_bond_predicted_keep_rate": float(
                    bond_report["predicted_keep_rate"]
                ),
                "one_shot_bond_true_keep_rate": float(
                    bond_report["true_keep_rate"]
                ),
                "one_shot_bond_predicted_non_keep_count": float(
                    bond_report["predicted_edit_count"]
                ),
                "one_shot_bond_true_non_keep_count": float(
                    bond_report["true_edit_count"]
                ),
                "one_shot_bond_valid_unordered_pair_count": float(
                    bond_report["pair_count"]
                ),
                "one_shot_bond_molecule_count": float(
                    bond_report["molecule_count"]
                ),
                "one_shot_bond_edit_pr_auc": float(
                    bond_report.get("edit_pr_auc") or 0.0
                ),
                "one_shot_bond_edit_precision": float(
                    bond_report.get("edit_precision") or 0.0
                ),
                "one_shot_bond_edit_recall": float(
                    bond_report.get("edit_recall") or 0.0
                ),
                "one_shot_bond_edit_f1": float(
                    bond_report.get("edit_f1") or 0.0
                ),
                "one_shot_bond_macro_edit_class_f1": float(
                    bond_report.get("macro_edit_class_f1") or 0.0
                ),
                "one_shot_bond_predicted_target_edit_count_ratio": float(
                    bond_report.get(
                        "predicted_to_target_edit_count_ratio"
                    )
                    or 0.0
                ),
                "one_shot_bond_forward_count": 1.0,
                "bond_diffusion_nfe": 0.0,
                "one_shot_bond_confusion_matrix": bond_report[
                    "confusion_matrix"
                ],
            }
        )
        for edit_group_name in (
            "forming",
            "breaking",
            "bond_order_change",
        ):
            for field in ("precision", "recall", "f1"):
                value = bond_report.get(f"{edit_group_name}_{field}")
                if isinstance(value, (int, float)):
                    metrics[
                        f"one_shot_bond_{edit_group_name}_{field}"
                    ] = float(value)
        for class_name, class_metrics in bond_report["per_class"].items():
            safe_name = str(class_name).lower()
            for field in (
                "support",
                "predicted",
                "precision",
                "recall",
                "f1",
            ):
                metrics[
                    f"one_shot_bond_class/{safe_name}/{field}"
                ] = float(class_metrics[field])
        for true_idx, row_values in enumerate(
            bond_report["confusion_matrix"]
        ):
            for pred_idx, count in enumerate(row_values):
                metrics[
                    "one_shot_bond_confusion/"
                    f"true{true_idx}/pred{pred_idx}"
                ] = float(count)
    if (not distributed or rank == 0) and disc_rows:
        old_bce = float(metrics.get("loss_ts_feasibility_bce", 0.0))
        old_pairwise = float(metrics.get("loss_ts_cross_group_pairwise", 0.0))
        global_objective_metrics = compute_global_discriminator_eval_losses(
            disc_rows,
            pair_loss_cfg,
            world_size=dist.get_world_size() if distributed else 1,
        )
        metrics.update(global_objective_metrics)
        metrics["loss"] = (
            float(metrics.get("loss", 0.0))
            + float(pair_loss_cfg.get("lambda_ts_feasibility_bce", 1.0) or 0.0)
            * (float(metrics.get("loss_ts_feasibility_bce", 0.0)) - old_bce)
            + float(pair_loss_cfg.get("lambda_ts_cross_group_pairwise", 0.0) or 0.0)
            * (float(metrics.get("loss_ts_cross_group_pairwise", 0.0)) - old_pairwise)
        )
        metrics.update(
            compute_ts_discrimination_metrics(
                disc_rows,
                margin=float(pair_loss_cfg.get("ts_contrastive_margin", 0.2)),
                reference_metrics=pair_loss_cfg.get("ts_disc_reference_metrics"),
            )
        )
    if (not distributed or rank == 0) and discriminator_rows_output is not None:
        discriminator_rows_output.extend(disc_rows)
    return metrics


def _stable_rmcd_candidate_seed(
    base_seed: int,
    work_id: int,
    candidate_idx: int,
) -> int:
    """Use the same layout-independent seed contract as locked evaluation."""

    from zympro.training.eval_ts_inference import stable_rmcd_candidate_seed

    return stable_rmcd_candidate_seed(base_seed, work_id, candidate_idx)


def _rmcd_periodic_work_ids(batch: dict[str, Any], *, batch_size: int) -> list[int]:
    raw_work_ids = batch.get("work_id")
    if torch.is_tensor(raw_work_ids):
        values = raw_work_ids.detach().cpu().reshape(-1).tolist()
    elif isinstance(raw_work_ids, (list, tuple)):
        values = list(raw_work_ids)
    else:
        raise KeyError(
            "RMCD periodic inference requires one work_id per row for "
            "layout-independent candidate sampling"
        )
    if len(values) != int(batch_size):
        raise ValueError(
            "RMCD periodic inference work_id count does not match batch size: "
            f"{len(values)} != {int(batch_size)}"
        )
    return [int(value) for value in values]


@torch.no_grad()
def evaluate_inference(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    data_cfg: dict[str, Any],
    distance_scale: float,
    max_examples: int,
    ddim_steps: int,
    num_candidates: int,
    seed: int,
    initial_noise_scale: float | None = None,
    flow_steps: int | None = None,
    flow_solver: str = "heun",
    distance_projection: str = "none",
    projection_blend: float = 1.0,
    coord_recovery: str = "mds",
    refine_steps: int = 150,
    refine_lr: float = 0.03,
    selector: str = "geometry",
    selector_geometry_weight: float = 1.0,
    selector_confidence_weight: float = 1.0,
    selector_quality_weight: float = 0.0,
    selector_quality_flatness_epsilon: float = 0.0,
    negative_feasibility_gate: bool = False,
    negative_feasibility_gate_mode: str = "force_copy",
    feasibility_gate_threshold: float = 0.0,
    score_candidates: bool = False,
    score_timesteps: list[int] | str | None = None,
    score_repeats: int = 2,
    score_aggregation: str = "mean",
    score_temperature: float = 1.0,
    score_rec_weight: float = 1.0,
    score_delta_weight: float = 1.0,
    score_lddt_weight: float = 1.0,
    score_ddpm_weight: float = 0.05,
    score_quality_weight: float = 0.0,
    score_lddt_cutoff_A: float = 15.0,
    ts_cluster_threshold_A: float = 0.75,
    distributed: bool = False,
    rank: int = 0,
    feature_dims: dict[str, int] | None = None,
) -> dict[str, float]:
    from zympro.training.eval_ts_inference import (
        apply_candidate_selector,
        classical_mds,
        coord_head_recovery_requested,
        geometry_rerank_score,
        kabsch_rmsd,
        project_distance,
        recover_pred_coords,
        sample_ts_joint,
        sample_ts_distances,
        summarize,
    )
    from zympro.training.candidate_confidence import score_ts_candidate_set

    base_model = model.module if hasattr(model, "module") else model
    base_model.eval()
    use_rmcd = bool(getattr(base_model, "use_reaction_mode_diffusion", False))
    if use_rmcd and bool(negative_feasibility_gate):
        raise ValueError(
            "RMCD periodic inference forbids inference_eval_negative_feasibility_gate: "
            "that path branches on ground-truth ts_contrastive_is_positive and is an oracle gate"
        )
    max_ts_distance = float(data_cfg.get("max_ts_distance", 40.0) or 40.0)
    selector_mode = str(selector or "geometry").lower()
    use_coord_head_recovery = coord_head_recovery_requested(str(coord_recovery))
    score_needed = bool(score_candidates) or selector_mode in {"confidence", "quality", "combined", "quality_combined"}
    score_timestep_values = parse_int_sequence(score_timesteps, [25, 75, 150])
    rows: list[dict[str, Any]] = []
    sampled_mode_accumulator = RMCDModeMetricAccumulator() if use_rmcd else None
    seen = 0
    for batch_idx, raw_batch in enumerate(loader):
        if max_examples > 0 and seen >= max_examples:
            break
        batch = to_device(raw_batch, device)
        if feature_dims is not None:
            batch = pad_batch_feature_dims(batch, feature_dims)
        rmcd_work_ids = (
            _rmcd_periodic_work_ids(
                raw_batch,
                batch_size=int(batch["D_R"].shape[0]),
            )
            if use_rmcd
            else []
        )
        feasibility_prob_np = None
        gate_mode = str(negative_feasibility_gate_mode or "force_copy").lower()
        needs_feasibility_prob = (
            float(feasibility_gate_threshold or 0.0) > 0.0
            or (bool(negative_feasibility_gate) and gate_mode in {"learned", "threshold", "prob", "probability"})
        )
        if needs_feasibility_prob and getattr(base_model, "ts_feasibility_head", None) is not None:
            feasibility_out = base_model.forward_ts_feasibility(batch)
            feasibility_prob_np = feasibility_out["ts_feasibility_prob"].detach().cpu().numpy()
        pred_candidates = []
        pred_candidate_tensors = []
        pred_candidate_coords: list[np.ndarray | None] = []
        pred_candidate_modes: list[np.ndarray | None] = []
        pred_candidate_nfes: list[int] = []
        for cand_idx in range(max(1, int(num_candidates))):
            candidate_seed = int(seed) + batch_idx * 1009 + cand_idx * 1000003
            if use_rmcd:
                sample_seeds = [
                    _stable_rmcd_candidate_seed(seed, work_id, cand_idx)
                    for work_id in rmcd_work_ids
                ]
                joint = sample_ts_joint(
                    base_model,
                    batch,
                    device=device,
                    ddim_steps=int(ddim_steps),
                    seed=int(seed),
                    clip_min=0.0,
                    clip_max=max_ts_distance / distance_scale,
                    initial_noise_scale=initial_noise_scale,
                    sample_seeds=sample_seeds,
                )
                cand_tensor = joint["distance"]
                cand_coord_tensor = joint["coord_head"] if use_coord_head_recovery else None
                cand_mode_tensor = joint["reaction_mode_actions"]
                if not isinstance(cand_tensor, torch.Tensor) or not isinstance(cand_mode_tensor, torch.Tensor):
                    raise RuntimeError("RMCD joint sampler returned an invalid candidate payload")
                actual_nfe = int(round(float(joint["nfe"].detach().cpu().item())))
                if actual_nfe != int(ddim_steps):
                    raise RuntimeError(
                        f"RMCD DDIM NFE mismatch: requested={ddim_steps} actual={actual_nfe}"
                    )
                pred_candidate_nfes.append(actual_nfe)
                pred_candidate_modes.append(cand_mode_tensor.detach().cpu().numpy())
            else:
                sampled = sample_ts_distances(
                    base_model,
                    batch,
                    device=device,
                    ddim_steps=int(ddim_steps),
                    seed=candidate_seed,
                    clip_min=0.0,
                    clip_max=max_ts_distance / distance_scale,
                    initial_noise_scale=initial_noise_scale,
                    flow_steps=flow_steps,
                    flow_solver=flow_solver,
                    return_coord_head=use_coord_head_recovery,
                )
                if use_coord_head_recovery:
                    cand_tensor, cand_coord_tensor = sampled
                else:
                    cand_tensor = sampled
                    cand_coord_tensor = None
                pred_candidate_modes.append(None)
                pred_candidate_nfes.append(int(ddim_steps))
            pred_candidate_tensors.append(cand_tensor.detach())
            pred_candidates.append(cand_tensor.detach().cpu().numpy())
            pred_candidate_coords.append(
                cand_coord_tensor.detach().cpu().numpy() if cand_coord_tensor is not None else None
            )
        pred_stack = np.stack(pred_candidates, axis=0)
        ts_confidence_batch: list[dict[str, Any]] | None = None
        if score_needed:
            candidate_mode_tensor = None
            if use_rmcd:
                if any(mode is None for mode in pred_candidate_modes):
                    raise RuntimeError("RMCD candidate confidence is missing generated reaction modes")
                candidate_mode_tensor = torch.from_numpy(
                    np.stack([mode for mode in pred_candidate_modes if mode is not None], axis=0)
                ).to(device=device, dtype=torch.long)
            ts_confidence_batch = score_ts_candidate_set(
                base_model,
                batch,
                torch.stack(pred_candidate_tensors, dim=0),
                candidate_reaction_modes=candidate_mode_tensor,
                timesteps=score_timestep_values,
                repeats=int(score_repeats),
                seed=int(seed) + batch_idx * 1009 + 17,
                distance_scale=float(distance_scale),
                aggregation=str(score_aggregation),
                temperature=float(score_temperature),
                rec_weight=float(score_rec_weight),
                delta_weight=float(score_delta_weight),
                lddt_weight=float(score_lddt_weight),
                ddpm_weight=float(score_ddpm_weight),
                quality_weight=float(score_quality_weight),
                lddt_cutoff_A=float(score_lddt_cutoff_A),
                cluster_threshold_A=float(ts_cluster_threshold_A),
            )
        mode_target_batch = None
        mode_valid_batch = None
        if sampled_mode_accumulator is not None and {
            "R_bond_type_matrix",
            "P_bond_type_matrix",
        }.issubset(batch):
            has_product_bond = batch.get("has_product_bond")
            if not torch.is_tensor(has_product_bond) or bool(
                has_product_bond.to(device=device).bool().all().item()
            ):
                mode_target_batch, mode_valid_batch = base_model.build_reaction_mode_targets(batch)
        target_norm = batch["D_TS"].detach().cpu().numpy()
        reactant_norm = batch["D_R"].detach().cpu().numpy() if "D_R" in batch else None
        reactant_xyz_np = batch["R_xyz"].detach().cpu().numpy() if "R_xyz" in batch else None
        bond_np = batch["R_bond_type_matrix"].detach().cpu().numpy() if "R_bond_type_matrix" in batch else None
        masks = batch["R_atom_mask"].detach().cpu().numpy().astype(bool)
        valid_geometry_np = (
            batch["has_valid_ts_geometry"].detach().cpu().numpy().astype(bool)
            if "has_valid_ts_geometry" in batch
            else np.ones((masks.shape[0],), dtype=bool)
        )
        is_positive_np = None
        if "ts_contrastive_is_positive" in batch:
            is_positive_np = batch["ts_contrastive_is_positive"].detach().cpu().numpy().astype(bool)
        for local_idx, work_id in enumerate(raw_batch["work_id"]):
            if max_examples > 0 and seen >= max_examples:
                break
            n = int(masks[local_idx].sum())
            if n <= 1:
                continue
            ts_xyz = np.full((n, 3), np.nan, dtype=np.float32)
            ts_feature_dir = data_cfg.get("ts_feature_dir")
            ts_path = Path(str(ts_feature_dir)) / f"{int(work_id)}.npz" if ts_feature_dir is not None else Path("")
            if ts_path.exists():
                ts_xyz = np.asarray(np.load(ts_path, allow_pickle=False)["ts_xyz"], dtype=np.float32)[:n]
            elif "TS_xyz" in batch:
                ts_xyz = batch["TS_xyz"].detach().cpu().numpy()[local_idx, :n].astype(np.float32)
            finite_atoms = np.isfinite(ts_xyz).all(axis=1)
            geometry_scored = bool(valid_geometry_np[local_idx])
            target_d = target_norm[local_idx, :n, :n] * distance_scale
            target_d = np.clip(0.5 * (target_d + target_d.T), 0.0, max_ts_distance)
            np.fill_diagonal(target_d, 0.0)
            reactant_d = None
            if reactant_norm is not None:
                reactant_d = reactant_norm[local_idx, :n, :n] * distance_scale
                reactant_d = np.clip(0.5 * (reactant_d + reactant_d.T), 0.0, max_ts_distance)
                np.fill_diagonal(reactant_d, 0.0)
            candidate_scores: list[dict[str, Any]] = []
            candidate_distances: dict[int, np.ndarray] = {}
            for cand_idx in range(pred_stack.shape[0]):
                cand_d = pred_stack[cand_idx, local_idx, :n, :n] * distance_scale
                cand_d = np.clip(0.5 * (cand_d + cand_d.T), 0.0, max_ts_distance)
                np.fill_diagonal(cand_d, 0.0)
                candidate_distances[int(cand_idx)] = cand_d
                candidate_mode = (
                    pred_candidate_modes[cand_idx][local_idx, :n, :n]
                    if pred_candidate_modes[cand_idx] is not None
                    else None
                )
                score, score_parts = geometry_rerank_score(
                    cand_d,
                    reactant_d=reactant_d,
                    bond_matrix=bond_np[local_idx, :n, :n] if bond_np is not None else None,
                    reaction_mode_actions=candidate_mode,
                )
                candidate_scores.append(
                    {
                        "candidate_idx": int(cand_idx),
                        "geometry_score": float(score),
                        "score": float(score),
                        **score_parts,
                    }
                )
            confidence_items = None
            if ts_confidence_batch is not None:
                confidence_items = ts_confidence_batch[local_idx].get("ts_candidates", [])
            best_idx, _ = apply_candidate_selector(
                candidate_scores,
                confidence_items,
                selector=selector_mode,
                geometry_weight=float(selector_geometry_weight),
                confidence_weight=float(selector_confidence_weight),
                quality_weight=float(selector_quality_weight),
                quality_flatness_epsilon=float(selector_quality_flatness_epsilon),
            )
            pred_d = candidate_distances.get(int(best_idx), candidate_distances.get(0))
            if pred_d is None:
                continue
            if (
                sampled_mode_accumulator is not None
                and mode_target_batch is not None
                and mode_valid_batch is not None
            ):
                selected_mode_np = pred_candidate_modes[int(best_idx)]
                if selected_mode_np is None:
                    raise RuntimeError("selected RMCD candidate is missing sampled reaction modes")
                sampled_mode_accumulator.update(
                    torch.from_numpy(selected_mode_np[local_idx : local_idx + 1]),
                    mode_target_batch[local_idx : local_idx + 1],
                    mode_valid_batch[local_idx : local_idx + 1],
                    prediction_kind="actions",
                )
            is_positive = bool(is_positive_np[local_idx]) if is_positive_np is not None else True
            gate_used = False
            pred_xyz_from_head = None
            if (
                use_coord_head_recovery
                and 0 <= int(best_idx) < len(pred_candidate_coords)
                and pred_candidate_coords[int(best_idx)] is not None
            ):
                pred_xyz_from_head = pred_candidate_coords[int(best_idx)][local_idx, :n].astype(np.float32)
            if str(distance_projection or "none").lower() != "none":
                pred_d, _ = project_distance(pred_d, str(distance_projection), blend=float(projection_blend))
                pred_d = np.clip(0.5 * (pred_d + pred_d.T), 0.0, max_ts_distance)
                np.fill_diagonal(pred_d, 0.0)
            if (
                feasibility_prob_np is not None
                and reactant_d is not None
                and float(feasibility_prob_np[local_idx]) < float(feasibility_gate_threshold)
            ):
                pred_d = reactant_d.copy()
                if reactant_xyz_np is not None:
                    pred_xyz_from_head = reactant_xyz_np[local_idx, :n].astype(np.float32)
                best_idx = -2
                gate_used = True
            if bool(negative_feasibility_gate) and not is_positive and reactant_d is not None:
                if gate_mode in {"force_copy", "always", "oracle_copy"}:
                    pred_d = reactant_d.copy()
                    if reactant_xyz_np is not None:
                        pred_xyz_from_head = reactant_xyz_np[local_idx, :n].astype(np.float32)
                    best_idx = -1
                    gate_used = True
                elif gate_mode in {"learned", "threshold", "prob", "probability"}:
                    if (
                        feasibility_prob_np is not None
                        and float(feasibility_prob_np[local_idx]) < float(feasibility_gate_threshold)
                    ):
                        pred_d = reactant_d.copy()
                        if reactant_xyz_np is not None:
                            pred_xyz_from_head = reactant_xyz_np[local_idx, :n].astype(np.float32)
                        best_idx = -1
                        gate_used = True
                elif gate_mode not in {"off", "none", "false"}:
                    raise ValueError(f"unsupported negative feasibility gate mode: {negative_feasibility_gate_mode}")
            pair_mask = ~np.eye(n, dtype=bool)
            diff = (
                pred_d[pair_mask] - target_d[pair_mask]
                if geometry_scored
                else np.asarray([], dtype=np.float64)
            )
            pred_xyz = None
            if geometry_scored:
                if pred_xyz_from_head is not None:
                    pred_xyz = pred_xyz_from_head
                else:
                    pred_xyz, _ = recover_pred_coords(
                        pred_d,
                        coord_recovery=str(coord_recovery),
                        reactant_xyz=reactant_xyz_np[local_idx, :n] if reactant_xyz_np is not None else None,
                        bond_matrix=bond_np[local_idx, :n, :n] if bond_np is not None else None,
                        refine_steps=int(refine_steps),
                        refine_lr=float(refine_lr),
                    )
            if geometry_scored and pred_xyz is not None and finite_atoms.sum() >= 3:
                pred_xyz_for_rmsd = pred_xyz[finite_atoms]
                target_xyz_for_rmsd = ts_xyz[finite_atoms]
            else:
                pred_xyz_for_rmsd = np.zeros((0, 3), dtype=np.float32)
                target_xyz_for_rmsd = np.zeros((0, 3), dtype=np.float32)
            row = {
                "dist_rmse_A": float(math.sqrt(float(np.mean(diff**2)))) if diff.size else float("nan"),
                "rmsd_reflect_A": kabsch_rmsd(pred_xyz_for_rmsd, target_xyz_for_rmsd, allow_reflection=True),
                "rmsd_no_reflect_A": kabsch_rmsd(pred_xyz_for_rmsd, target_xyz_for_rmsd, allow_reflection=False),
                "tier": str(raw_batch.get("ts_validation_tier", ["missing"] * len(raw_batch["work_id"]))[local_idx]),
                "is_positive": is_positive,
                "negative_feasibility_gate_used": gate_used,
                "coord_head_recovery_used": bool(pred_xyz_from_head is not None),
                "geometry_scored": geometry_scored,
                "nfe_per_candidate": int(pred_candidate_nfes[int(best_idx)])
                if 0 <= int(best_idx) < len(pred_candidate_nfes)
                else int(ddim_steps),
            }
            if reactant_d is not None and geometry_scored:
                rdiff = reactant_d[pair_mask] - target_d[pair_mask]
                reactant_xyz = classical_mds(reactant_d)
                row["reactant_copy_dist_rmse_A"] = float(math.sqrt(float(np.mean(rdiff**2)))) if rdiff.size else float("nan")
                row["reactant_copy_rmsd_reflect_A"] = kabsch_rmsd(
                    reactant_xyz[finite_atoms] if finite_atoms.sum() >= 3 else reactant_xyz[:0],
                    target_xyz_for_rmsd,
                    allow_reflection=True,
                )
            rows.append(row)
            seen += 1
    if distributed:
        world_size = dist.get_world_size()
        gathered_rows: list[list[dict[str, Any]] | None] | None = (
            [None for _ in range(world_size)] if rank == 0 else None
        )
        dist.gather_object(rows, gathered_rows, dst=0)
        if sampled_mode_accumulator is not None:
            gathered_mode_payloads: list[dict[str, Any] | None] | None = (
                [None for _ in range(world_size)] if rank == 0 else None
            )
            dist.gather_object(
                sampled_mode_accumulator.to_payload(json_safe=False),
                gathered_mode_payloads,
                dst=0,
            )
            if rank == 0:
                sampled_mode_accumulator = RMCDModeMetricAccumulator.merge_payloads(
                    payload
                    for payload in (gathered_mode_payloads or [])
                    if payload is not None
                )
        if rank != 0:
            return {}
        rows = [row for shard in (gathered_rows or []) if shard is not None for row in shard]

    if not rows:
        return {"infer_examples": 0}

    def median_for(key: str, subset: list[dict[str, Any]]) -> float:
        stats = summarize([float(r.get(key, float("nan"))) for r in subset])
        return float(stats.get("median", float("nan")))

    metrics: dict[str, float] = {
        "infer_examples": float(len(rows)),
        "infer_generated_examples": float(len(rows)),
        "infer_geometry_scored_examples": float(
            sum(1 for row in rows if bool(row.get("geometry_scored", True)))
        ),
        "infer_nfe_per_candidate": float(
            np.mean([float(row.get("nfe_per_candidate", ddim_steps)) for row in rows])
        ),
        "infer_dist_rmse_A_median": median_for("dist_rmse_A", rows),
        "infer_rmsd_reflect_A_median": median_for("rmsd_reflect_A", rows),
        "infer_rmsd_no_reflect_A_median": median_for("rmsd_no_reflect_A", rows),
        "infer_reactant_copy_dist_rmse_A_median": median_for("reactant_copy_dist_rmse_A", rows),
        "infer_coord_head_recovery_used_rate": float(
            np.mean([1.0 if bool(r.get("coord_head_recovery_used", False)) else 0.0 for r in rows])
        ),
    }
    metrics["infer_model_minus_reactant_copy"] = (
        metrics["infer_dist_rmse_A_median"] - metrics["infer_reactant_copy_dist_rmse_A_median"]
    )
    if sampled_mode_accumulator is not None and sampled_mode_accumulator.num_pairs > 0:
        sampled_mode_metrics = sampled_mode_accumulator.compute()
        sampled_mode_mapping = {
            "edit_pr_auc": "infer_reaction_mode_edit_pr_auc",
            "edit_precision": "infer_reaction_mode_edit_precision",
            "edit_recall": "infer_reaction_mode_edit_recall",
            "edit_f1": "infer_reaction_mode_edit_f1",
            "macro_edit_class_f1": "infer_reaction_mode_macro_edit_class_f1",
            "exact_edit_set_accuracy": "infer_reaction_mode_exact_edit_set_accuracy",
            "mode_action_accuracy": "infer_reaction_mode_action_accuracy",
            "num_pairs": "infer_reaction_mode_pair_count",
            "num_molecules": "infer_reaction_mode_molecule_count",
            "num_target_edits": "infer_reaction_mode_target_edit_count",
            "num_predicted_edits": "infer_reaction_mode_predicted_edit_count",
        }
        for source_key, metric_key in sampled_mode_mapping.items():
            value = sampled_mode_metrics.get(source_key)
            if isinstance(value, (int, float)):
                metrics[metric_key] = float(value)
    for label, subset in (("positive", [r for r in rows if bool(r.get("is_positive", True))]), ("negative", [r for r in rows if not bool(r.get("is_positive", True))])):
        if not subset:
            continue
        prefix = f"infer_{label}"
        metrics[f"{prefix}_examples"] = float(len(subset))
        metrics[f"{prefix}_dist_rmse_A_median"] = median_for("dist_rmse_A", subset)
        metrics[f"{prefix}_rmsd_reflect_A_median"] = median_for("rmsd_reflect_A", subset)
        metrics[f"{prefix}_reactant_copy_dist_rmse_A_median"] = median_for("reactant_copy_dist_rmse_A", subset)
        metrics[f"{prefix}_model_minus_reactant_copy"] = (
            metrics[f"{prefix}_dist_rmse_A_median"] - metrics[f"{prefix}_reactant_copy_dist_rmse_A_median"]
        )
        metrics[f"{prefix}_coord_head_recovery_used_rate"] = float(
            np.mean([1.0 if bool(r.get("coord_head_recovery_used", False)) else 0.0 for r in subset])
        )
        if label == "negative":
            metrics["infer_negative_feasibility_gate_rate"] = float(
                np.mean([1.0 if bool(r.get("negative_feasibility_gate_used", False)) else 0.0 for r in subset])
            )
    for tier in sorted({str(r.get("tier", "missing")) for r in rows}):
        tier_rows = [r for r in rows if str(r.get("tier", "missing")) == tier]
        safe_tier = tier.replace("/", "_")
        metrics[f"infer_tier/{safe_tier}/dist_rmse_A_median"] = median_for("dist_rmse_A", tier_rows)
        metrics[f"infer_tier/{safe_tier}/reactant_copy_dist_rmse_A_median"] = median_for(
            "reactant_copy_dist_rmse_A", tier_rows
        )
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the ZymPro transition-state generator and Corrector.")
    parser.add_argument("--config", type=Path, default=Path("configs/ts.yaml"))
    parser.add_argument("--overfit-batch", "--overfit_batch", action="store_true")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a short training-only integration check without validation, test, or W&B.",
    )
    parser.add_argument(
        "--fixed-overfit-noise",
        "--fixed_overfit_noise",
        action="store_true",
        help="Reuse one Gaussian draw and one discrete RMCD corruption during --overfit-batch.",
    )
    parser.add_argument(
        "--overfit-lr",
        "--overfit_lr",
        type=float,
        default=None,
        help="Optional constant learning rate for the deterministic one-batch gate.",
    )
    parser.add_argument(
        "--overfit-path-corrector-warmup-steps",
        "--overfit_path_corrector_warmup_steps",
        type=int,
        default=None,
        help=(
            "Override the path-corrector core-only warmup for --overfit-batch. "
            "The geometry-only gradient probe is moved to warmup+2 so a short "
            "integration run can exercise the opened application gate."
        ),
    )
    parser.add_argument("--num-batches", "--num_batches", type=int, default=0)
    parser.add_argument("--max-steps", "--max_steps", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--ddp-backend", default=None)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--wandb-run-name", default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--auto-resume", action="store_true")
    parser.add_argument(
        "--same-run-recovery-audit",
        type=Path,
        default=None,
        help=(
            "Immutable audit for the explicit R+E emergency recovery path. "
            "This preserves the canonical forbid-resume YAML while forcing "
            "checkpoint/optimizer/EMA/sampler/eval-state verification."
        ),
    )
    parser.add_argument(
        "--formal-run-manifest",
        type=Path,
        default=None,
        help=(
            "Immutable pipeline identity manifest required by formal runs and "
            "provenance-verified same-run recoveries."
        ),
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.smoke and args.overfit_batch:
        raise ValueError("--smoke and --overfit-batch are mutually exclusive")
    ddp_cfg = cfg.get("ddp", {})
    distributed, rank, local_rank, world_size = setup_distributed(args.ddp_backend or ddp_cfg.get("backend", "gloo"))
    seed_all(int(cfg.get("seed", 17)) + rank)
    train_cfg = cfg.get("train", {})
    if args.overfit_batch or args.smoke:
        # The overfit run is a deterministic optimization gate, not a model
        # selection run; a DDP smoke has the same evaluation isolation needs.
        train_cfg["eval_at_step1"] = False
        train_cfg["eval_every"] = 0
        train_cfg["inference_eval_enabled"] = False
        train_cfg["inference_eval_every"] = 0
        train_cfg["final_test_enabled"] = False
        train_cfg["wandb"] = False
    if args.fixed_overfit_noise:
        if not args.overfit_batch:
            raise ValueError("--fixed-overfit-noise requires --overfit-batch")
        train_cfg["fixed_overfit_noise"] = True
    if args.overfit_lr is not None:
        if not args.overfit_batch:
            raise ValueError("--overfit-lr requires --overfit-batch")
        if not args.overfit_lr > 0.0:
            raise ValueError("--overfit-lr must be positive")
        train_cfg["lr"] = float(args.overfit_lr)
        train_cfg["min_lr"] = float(args.overfit_lr)
    if args.overfit_path_corrector_warmup_steps is not None:
        if not args.overfit_batch:
            raise ValueError(
                "--overfit-path-corrector-warmup-steps requires --overfit-batch"
            )
        if args.overfit_path_corrector_warmup_steps < 0:
            raise ValueError(
                "--overfit-path-corrector-warmup-steps must be non-negative"
            )
        corrector_warmup = int(args.overfit_path_corrector_warmup_steps)
        train_cfg["path_corrector_module_warmup_steps"] = corrector_warmup
        train_cfg[
            "require_path_corrector_gate_nonzero_grad_after_step"
        ] = corrector_warmup + 1
        train_cfg[
            "require_path_corrector_geometry_nonzero_grad_after_step"
        ] = corrector_warmup + 2
        train_cfg["log_every"] = 1
    if args.output_dir is not None:
        train_cfg["output_dir"] = str(args.output_dir.resolve())
    explicit_recovery_requested = args.same_run_recovery_audit is not None
    if explicit_recovery_requested:
        if args.resume is None:
            raise RuntimeError(
                "--same-run-recovery-audit requires an explicit --resume checkpoint"
            )
        if bool(args.auto_resume) or bool(train_cfg.get("auto_resume", False)):
            raise RuntimeError("explicit same-run recovery forbids automatic resume")
        if bool(args.smoke or args.overfit_batch):
            raise RuntimeError("explicit same-run recovery cannot be used for smoke/overfit")
        if train_cfg.get("forbid_resume") is not True:
            raise RuntimeError(
                "explicit same-run recovery only applies to an unchanged canonical "
                "config with train.forbid_resume=true"
            )
    if bool(train_cfg.get("forbid_resume", False)) and (
        args.resume is not None or bool(args.auto_resume) or bool(train_cfg.get("auto_resume", False))
    ) and not explicit_recovery_requested:
        raise RuntimeError("train.forbid_resume=true but resume/auto_resume was requested")
    if bool(train_cfg.get("allow_same_run_resume_only", False)) and (
        bool(args.auto_resume) or bool(train_cfg.get("auto_resume", False))
    ):
        raise RuntimeError(
            "allow_same_run_resume_only=true requires an explicit --resume path; "
            "automatic checkpoint discovery is forbidden"
        )
    data_cfg = dict(cfg["data"])
    extra_train_specs = (
        data_cfg.pop("extra_train_datasets", None)
        or train_cfg.get("extra_train_datasets", None)
        or cfg.get("train_extra_datasets", None)
        or []
    )
    base_train_weight = float(data_cfg.pop("base_train_weight", train_cfg.get("base_train_weight", 1.0)))
    mixed_train_epoch_size = data_cfg.pop("mixed_train_epoch_size", train_cfg.get("mixed_train_epoch_size", None))
    model_cfg = dict(cfg.get("model", {}))
    if args.overfit_batch and args.fixed_overfit_noise:
        # A one-batch fit is a correctness gate, so remove every remaining
        # stochastic branch while retaining the RMCD self-conditioning modules.
        model_cfg["dropout"] = 0.0
        model_cfg["cross_pair_dropout"] = 0.0
        model_cfg["self_condition_prob"] = 0.0
        model_cfg["rollout_self_condition_prob"] = 0.0
    loss_cfg = dict(cfg.get("loss", {}))
    if bool(model_cfg.get("ts_feasibility_group_context_residual", False)) or bool(
        model_cfg.get("ts_feasibility_rcgi_set_residual", False)
    ):
        group_cfg = dict(cfg.get("ts_ec_negatives", {}) or {})
        required_group_flags = {
            "enabled": group_cfg.get("enabled") is True,
            "eval_enabled": group_cfg.get("eval_enabled") is True,
            "test_enabled": group_cfg.get("test_enabled") is True,
            "return_groups": group_cfg.get("return_groups") is True,
        }
        missing_group_flags = [
            name for name, enabled in required_group_flags.items() if not enabled
        ]
        if missing_group_flags:
            raise RuntimeError(
                "ZymPro set-context scoring requires complete reaction groups "
                "for train/val/test; enable ts_ec_negatives flags "
                f"{missing_group_flags}"
            )
    corrector_startup_contract = validate_path_corrector_startup_contract(
        data_cfg,
        model_cfg,
        loss_cfg,
        dict(cfg.get("formal", {}) or {}),
    )
    # Later training/evaluation code rebuilds ``loss_cfg`` from ``cfg``.
    # Persist only the normalized startup values, so every loss call uses the
    # same residual-unit conversion as the data loader and model.
    cfg["loss"] = loss_cfg
    use_memres_path_weights = bool(
        loss_cfg.get("use_ts_geometry_quality_weights", False)
    )
    if use_memres_path_weights:
        if bool(loss_cfg.get("use_rmcd_geometry_quality_weights", False)):
            raise RuntimeError(
                "use_ts_geometry_quality_weights and "
                "use_rmcd_geometry_quality_weights are mutually exclusive"
            )
        if bool(loss_cfg.get("use_tier_loss_weights", True)):
            raise RuntimeError(
                "ZymPro-memres-attenbond path-quality weights must be applied "
                "exactly once; set loss.use_tier_loss_weights=false"
            )
        if bool(train_cfg.get("require_uniform_ts_supervision", False)):
            raise RuntimeError(
                "path-quality weighting requires "
                "train.require_uniform_ts_supervision=false"
            )
        expected_quality_weights = {
            "validation_passed": 1.0,
            "single_peak_selected_local_max": 1.0,
            "engineering_only_weak": 0.3,
        }
        configured_quality_weights = dict(
            data_cfg.get("ts_geometry_quality_weights", {})
        )
        if configured_quality_weights != expected_quality_weights:
            raise RuntimeError(
                "ZymPro-memres-attenbond requires exact TS geometry quality "
                f"weights {expected_quality_weights}, got "
                f"{configured_quality_weights}"
            )
    use_legacy_one_shot_bond = bool(
        model_cfg.get("use_one_shot_bond_attention", False)
    )
    use_static_reaction_latent = bool(
        model_cfg.get("use_static_reaction_latent", False)
    )
    if bool(train_cfg.get("require_static_reaction_latent", False)) and not (
        use_static_reaction_latent
    ):
        raise RuntimeError(
            "train.require_static_reaction_latent=true but "
            "model.use_static_reaction_latent=false"
        )
    if use_static_reaction_latent:
        if (
            bool(model_cfg.get("use_reaction_mode_diffusion", False))
            or use_legacy_one_shot_bond
            or bool(model_cfg.get("use_static_bond_guidance", False))
        ):
            raise RuntimeError(
                "static reaction latent must be the sole reaction-conditioning "
                "path: reaction-mode diffusion, legacy one-shot attention, and "
                "detached static bond guidance must all be disabled"
            )
        if bool(model_cfg.get("use_ts_flow_matching", False)):
            raise RuntimeError(
                "ZymPro-memres-attenbond formal training requires the sole "
                "Gaussian geometry DDPM, not flow matching"
            )
        forbidden_reaction_losses = {
            key: float(loss_cfg.get(key, 0.0) or 0.0)
            for key in (
                "lambda_reaction_mode_ce",
                "lambda_reaction_mode_consistency",
                "lambda_reaction_mode_anchor",
            )
            if float(loss_cfg.get(key, 0.0) or 0.0) != 0.0
        }
        if forbidden_reaction_losses:
            raise RuntimeError(
                "static reaction latent forbids every reaction-mode diffusion "
                f"loss: {forbidden_reaction_losses}"
            )
    if use_legacy_one_shot_bond:
        if bool(model_cfg.get("use_reaction_mode_diffusion", False)):
            raise RuntimeError(
                "one-shot bond attention forbids reaction-mode diffusion"
            )
        if not bool(model_cfg.get("use_static_bond_guidance", False)):
            raise RuntimeError(
                "ZymPro-memres-attenbond requires detached static bond guidance"
            )
    validate_clean_bond_aux_startup_contract(
        model_cfg,
        loss_cfg,
        train_cfg,
    )
    if bool(train_cfg.get("require_uniform_ts_supervision", False)):
        if bool(loss_cfg.get("use_tier_loss_weights", True)):
            raise RuntimeError(
                "train.require_uniform_ts_supervision=true requires "
                "loss.use_tier_loss_weights=false"
            )
        nonuniform_tier_weights = {
            str(key): float(value)
            for key, value in dict(data_cfg.get("tier_loss_weights", {}) or {}).items()
            if float(value) != 1.0
        }
        copy_weight_keys = {
            key: data_cfg.get(key)
            for key in (
                "weak_copy_rmse_min_A",
                "weak_copy_rmse_low_weight",
                "weak_copy_rmse_max_A",
                "weak_copy_rmse_high_weight",
            )
            if key in data_cfg
        }
        if nonuniform_tier_weights or copy_weight_keys:
            raise RuntimeError(
                "Uniform TS supervision forbids tier/copy-RMSE sample weighting: "
                f"tier_weights={nonuniform_tier_weights} copy_weight_keys={copy_weight_keys}"
            )
    if bool(train_cfg.get("require_no_ts_candidate_cache", False)) and data_cfg.get("ts_candidate_cache_dir"):
        raise RuntimeError(
            "train.require_no_ts_candidate_cache=true forbids data.ts_candidate_cache_dir; "
            "the v3 retraining protocol must read the indexed TS records directly"
        )
    if rank == 0:
        verify_formal_artifact_contract(cfg)
    if distributed:
        distributed_barrier()
    assert_allenzyme_feature_config(data_cfg, train_cfg)
    if "distance_scale_A" not in model_cfg:
        model_cfg["distance_scale_A"] = float(data_cfg.get("distance_scale", 10.0))
    if "residual_target_scale_A" not in model_cfg and "residual_target_scale_A" in data_cfg:
        model_cfg["residual_target_scale_A"] = float(data_cfg["residual_target_scale_A"])
    ts_drop_cross_geometry = bool(model_cfg.pop("ts_drop_cross_geometry", False))
    out_dir = Path(train_cfg.get("output_dir", "runs/q15_ts"))
    explicit_recovery_contract: dict[str, Any] | None = None
    if explicit_recovery_requested:
        assert args.same_run_recovery_audit is not None
        explicit_recovery_contract = verify_explicit_same_run_recovery_audit(
            args.same_run_recovery_audit,
            config_path=args.config,
            cfg=cfg,
            output_dir=out_dir,
            resume_path=args.resume,
            world_size=world_size,
        )
        rank0_print(
            rank,
            "verified explicit same-run recovery audit: "
            f"step={explicit_recovery_contract['resume_step']} "
            f"checkpoint_sha256={explicit_recovery_contract['resume_checkpoint_sha256']} "
            "future_bitwise_identical=false",
        )
        if distributed:
            distributed_barrier()
    formal_run_provenance: dict[str, Any] | None = None
    formal_manifest_required = bool(
        train_cfg.get("require_formal_run_manifest", False)
    ) and not bool(args.smoke or args.overfit_batch)
    if formal_manifest_required and args.formal_run_manifest is None:
        raise RuntimeError(
            "formal training requires --formal-run-manifest; smoke/overfit "
            "preflights are exempt"
        )
    if args.formal_run_manifest is not None:
        formal_run_provenance = verify_formal_run_manifest(
            args.formal_run_manifest,
            cfg=cfg,
            config_path=args.config,
            output_dir=out_dir,
        )
    if formal_manifest_required and formal_run_provenance is None:
        raise RuntimeError("formal run provenance verification did not complete")
    if (
        args.resume is not None
        and bool(train_cfg.get("allow_same_run_resume_only", False))
        and formal_run_provenance is None
    ):
        raise RuntimeError(
            "same-run recovery requires a verified --formal-run-manifest"
        )
    joint_e2e_v4_fresh_output_contract = (
        str((cfg.get("formal", {}) or {}).get("schema", ""))
        == CORRECTOR_JOINT_E2E_V4_CONFIG_SCHEMA
        and train_cfg.get("path_corrector_joint_end_to_end") is True
    )
    legacy_checkpoint_guard_enabled = (
        not bool(args.smoke or args.overfit_batch)
        and bool(train_cfg.get("fail_if_existing_checkpoint_without_resume", False))
    )
    if joint_e2e_v4_fresh_output_contract:
        # Formal provenance, when required, has been verified above.  Smoke
        # and overfit preflights use the same atomic ownership rule so a raw
        # duplicate invocation cannot append a second sequence to its output.
        # Only rank 0 claims; otherwise every DDP worker would race its own run.
        if rank == 0:
            verify_fresh_formal_output_directory(
                out_dir,
                resume_path=args.resume,
                enabled=True,
            )
        if distributed:
            distributed_barrier()
    if (
        legacy_checkpoint_guard_enabled
        and not joint_e2e_v4_fresh_output_contract
        and args.resume is None
    ):
        # Preserve the historical checkpoint-only guard for older TS formal
        # protocols.  The full-directory fail-closed contract is intentionally
        # scoped to the fresh joint-e2e-v4 launch.
        existing_checkpoints = [
            path
            for path in (
                out_dir / "last.pt",
                out_dir / "best.pt",
                *sorted(out_dir.glob("checkpoint_step*.pt")),
            )
            if path.exists()
        ]
        if existing_checkpoints:
            raise RuntimeError(
                "fresh formal launch refuses an output directory containing "
                "checkpoints; use provenance-verified --resume for the same run: "
                + ", ".join(str(path) for path in existing_checkpoints[:8])
            )
    checkpoint_provenance = (
        {
            key: formal_run_provenance[key]
            for key in (
                CORRECTOR_JOINT_E2E_V4_CHECKPOINT_PROVENANCE_KEYS
                if formal_run_provenance.get("schema")
                == CORRECTOR_JOINT_E2E_V4_FORMAL_RUN_MANIFEST_SCHEMA
                else FORMAL_CHECKPOINT_PROVENANCE_KEYS
            )
        }
        if formal_run_provenance is not None
        else {}
    )
    if explicit_recovery_contract is not None:
        checkpoint_provenance.update(
            {
                "same_run_recovery_audit_sha256": explicit_recovery_contract[
                    "audit_sha256"
                ],
                "same_run_recovery_resume_checkpoint_sha256": (
                    explicit_recovery_contract["resume_checkpoint_sha256"]
                ),
                "same_run_recovery_resume_step": int(
                    explicit_recovery_contract["resume_step"]
                ),
                "same_run_recovery_future_bitwise_identical": False,
            }
        )
    seed = int(cfg.get("seed", 17))
    pretrain_marker = out_dir / (
        f".pretrain_ready_{seed}_{os.environ.get('MASTER_PORT', 'single')}_"
        f"{os.environ.get('TORCHELASTIC_RESTART_COUNT', '0')}"
    )
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        pretrain_marker.unlink(missing_ok=True)

    rank0_print(rank, "startup: building base Q15Stage1Dataset")
    dataset = Q15Stage1Dataset(**data_cfg)
    rank0_print(rank, f"startup: base dataset ready size={len(dataset)}")
    if len(dataset) == 0:
        raise RuntimeError("Stage 1 dataset is empty after availability filters")
    if args.overfit_batch:
        n = int(train_cfg.get("batch_size", 2)) * max(1, int(args.num_batches or 1))
        splits = {"train": list(range(min(n, len(dataset)))), "val": list(range(min(n, len(dataset)))), "test": list(range(min(n, len(dataset))))}
    else:
        splits = split_indices_for_dataset(dataset, cfg, seed)
    if rank == 0 and use_memres_path_weights:
        quality_census = ts_geometry_quality_census(
            dataset,
            list(splits["train"]),
            dict(data_cfg["ts_geometry_quality_weights"]),
        )
        print(
            "startup: ts_geometry_quality_census="
            + json.dumps(quality_census, sort_keys=True),
            flush=True,
        )
    expected_split_counts = dict(
        (cfg.get("formal", {}) or {}).get("expected_split_counts")
        or train_cfg.get("expected_split_counts")
        or {}
    )
    if expected_split_counts and not args.overfit_batch:
        actual_split_counts = {name: len(splits.get(name, [])) for name in ("train", "val", "test")}
        mismatched_counts = {
            name: {"expected": int(expected), "actual": int(actual_split_counts.get(name, 0))}
            for name, expected in expected_split_counts.items()
            if int(actual_split_counts.get(name, 0)) != int(expected)
        }
        if mismatched_counts:
            raise RuntimeError(
                "Explicit split count mismatch after dataset filtering/remapping: "
                f"{mismatched_counts}"
            )
    overlap_report = split_overlap_report(dataset, splits)
    if bool(train_cfg.get("require_split_no_ekey_overlap", False)):
        bad_overlap = {
            key: value
            for key, value in overlap_report.items()
            if key.startswith("ekey_overlap_") and int(value) > 0
        }
        if bad_overlap:
            raise RuntimeError(f"split has held-out enzyme leakage despite require_split_no_ekey_overlap=true: {bad_overlap}")

    train_subset = Subset(dataset, splits["train"])
    val_subset = Subset(dataset, splits["val"])
    test_subset = Subset(dataset, splits["test"])
    train_dataset: torch.utils.data.Dataset = train_subset
    extra_dataset_info: list[dict[str, Any]] = []
    if extra_train_specs and not args.overfit_batch:
        mixed_datasets: list[torch.utils.data.Dataset] = [train_subset]
        mixed_weights: list[float] = [base_train_weight]
        mixed_names: list[str] = ["enzyme_q15"]
        for spec_idx, raw_spec in enumerate(extra_train_specs):
            spec = dict(raw_spec)
            weight = float(spec.pop("weight", spec.pop("sampling_weight", 1.0)))
            name = str(raw_spec.get("name") or raw_spec.get("type") or f"external_{spec_idx}")
            rank0_print(rank, f"startup: building external dataset {name} weight={weight}")
            ds = build_external_q15_dataset(spec, default_split="train", default_task="ts")
            rank0_print(rank, f"startup: external dataset {name} ready size={len(ds)}")
            mixed_datasets.append(ds)
            mixed_weights.append(weight)
            mixed_names.append(name)
            extra_dataset_info.append({"name": name, "size": len(ds), "weight": weight, "spec": raw_spec})
        train_dataset = RatioMixedDataset(
            mixed_datasets,
            weights=mixed_weights,
            names=mixed_names,
            epoch_size=int(mixed_train_epoch_size) if mixed_train_epoch_size else len(train_subset),
            seed=int(cfg.get("seed", 17)),
            source_group_size=int(
                train_cfg.get(
                    "mixed_source_group_size",
                    int(train_cfg.get("batch_size", 2)) * max(1, world_size)
                    if bool(train_cfg.get("mixed_source_sync_by_global_batch", False))
                    else 1,
                )
                or 1
            ),
        )

    ts_ec_cfg = cfg.get("ts_ec_negatives", {}) or {}

    def wrap_ts_ec_negatives(
        subset: torch.utils.data.Dataset,
        *,
        split_name: str,
        enabled: bool,
        resample_negatives_by_epoch: bool,
        negatives_per_level: int,
    ) -> torch.utils.data.Dataset:
        if not enabled:
            return subset
        manifest_path = ts_ec_cfg.get("manifest_path")
        if manifest_path is None:
            raise ValueError("ts_ec_negatives.enabled requires ts_ec_negatives.manifest_path")
        rank0_print(rank, f"startup: wrapping {split_name} dataset with TS EC negatives from {manifest_path}")
        train_match_source = bool(
            ts_ec_cfg.get(
                "train_match_enzyme_feature_source",
                train_cfg.get("train_match_enzyme_feature_source", False),
            )
        ) if split_name == "train" else False
        train_drop_unmatched = bool(
            ts_ec_cfg.get(
                "train_drop_source_unmatched_groups",
                train_cfg.get("train_drop_source_unmatched_groups", False),
            )
        ) if split_name == "train" else False
        train_role_balanced = bool(
            ts_ec_cfg.get(
                "train_role_balanced_multiview",
                train_cfg.get("train_role_balanced_multiview", False),
            )
        ) if split_name == "train" else False
        source_index_path = (
            ts_ec_cfg.get(
                "enzyme_feature_source_index_path",
                train_cfg.get("enzyme_feature_source_index_path"),
            )
            if split_name == "train" and (train_match_source or train_role_balanced)
            else None
        )
        wrapped = TSContrastiveECNegativeGroupDataset(
            subset,
            manifest_path=manifest_path,
            negative_pool_path=ts_ec_cfg.get("negative_pool_path"),
            negative_pool_split=split_name,
            levels=ts_ec_cfg.get("levels", ("L1", "L2", "L3")),
            seed=int(ts_ec_cfg.get("seed", seed)),
            negative_tier_loss_weight=float(ts_ec_cfg.get("negative_tier_loss_weight", 0.0)),
            drop_cross_geometry=bool(ts_ec_cfg.get("drop_cross_geometry", ts_drop_cross_geometry)),
            force_full_enzyme_mask=bool(ts_ec_cfg.get("force_full_enzyme_mask", True)),
            data_source_label=str(ts_ec_cfg.get("data_source_label", "enzyme_ec_negative")),
            return_groups=bool(ts_ec_cfg.get("return_groups", True)),
            resample_negatives_by_epoch=bool(resample_negatives_by_epoch),
            negatives_per_level=int(negatives_per_level),
            skip_missing_flat_negatives=bool(ts_ec_cfg.get("skip_missing_flat_negatives", False)),
            enzyme_feature_source_index_path=source_index_path,
            match_enzyme_feature_source=train_match_source,
            drop_source_unmatched_groups=train_drop_unmatched,
            role_balanced_multiview=train_role_balanced,
            role_balanced_views_per_query=int(
                ts_ec_cfg.get("train_role_balanced_views_per_query", 2)
            ),
            role_balanced_view_source_patterns=ts_ec_cfg.get(
                "train_role_balanced_view_source_patterns", ("same", "balanced")
            ),
            role_balanced_max_candidates_per_level=int(
                ts_ec_cfg.get("train_role_balanced_max_candidates_per_level", 32)
            ),
            role_balanced_aux_view_fraction=float(
                ts_ec_cfg.get("train_role_balanced_aux_view_fraction", 1.0)
            ),
            role_balanced_sampling_mode=str(
                ts_ec_cfg.get("train_role_balanced_sampling_mode", "multiview")
            ),
            role_balanced_query_macro_fraction=float(
                ts_ec_cfg.get("train_role_balanced_query_macro_fraction", 0.1)
            ),
            role_balanced_query_macro_pattern=str(
                ts_ec_cfg.get("train_role_balanced_query_macro_pattern", "balanced")
            ),
            role_balanced_assignment_mode=str(
                ts_ec_cfg.get("train_role_balanced_assignment_mode", "weighted_race")
            ),
        )
        if train_match_source:
            stats = wrapped.source_match_stats
            rank0_print(
                rank,
                "startup: train enzyme feature-source matching "
                f"raw_groups={stats['raw_groups']} "
                f"retained_groups={stats['retained_groups']} "
                f"dropped_groups={stats['dropped_groups']} "
                f"missing_positive_source={stats['missing_positive_source']} "
                f"insufficient_by_level={stats['insufficient_by_level']}",
            )
        if train_role_balanced:
            stats = wrapped.role_balance_stats
            rank0_print(
                rank,
                "startup: train role-balanced multiview negatives "
                f"sampling_mode={stats.get('sampling_mode', 'multiview')} "
                f"assignment_mode={stats.get('assignment_mode', 'weighted_race')} "
                f"raw_queries={stats['raw_train_queries']} "
                f"retained_queries={stats['retained_train_queries']} "
                f"dropped_queries={stats['dropped_train_queries']} "
                f"views={stats['views_per_query']} "
                f"train_views={stats['train_views']} "
                f"view_counts={stats['view_counts']} "
                f"aux_view_fraction={stats['aux_view_fraction']} "
                f"max_candidates_per_level={stats['max_candidates_per_level']} "
                f"source_patterns={stats['source_patterns']} "
                f"positive_enzymes={stats['train_positive_enzymes']} "
                f"candidate_enzymes={stats['candidate_enzymes']} "
                f"missing_by_level={stats['missing_by_level']} "
                f"known_positive_exclusions={stats['known_positive_exclusions']} "
                f"positive_source_exposure={stats['positive_source_exposure']} "
                f"source_pattern_fallback_slots={stats['source_pattern_fallback_slots']} "
                f"original_missing_by_level={stats['original_missing_by_level']} "
                f"original_known_positive_by_level={stats['original_known_positive_by_level']} "
                f"original_duplicate_tier_queries={stats['original_duplicate_tier_queries']} "
                f"positive_exposure_range={stats['positive_exposure_min']}..{stats['positive_exposure_max']} "
                f"candidate_opportunity_range={stats['candidate_opportunity_min']}..{stats['candidate_opportunity_max']}",
            )
            if stats.get("sampling_mode") == "query_macro_rotation":
                rank0_print(
                    rank,
                    "startup: train query-macro rotation "
                    f"original_complete={stats['original_complete_queries']} "
                    f"balanced_eligible={stats['balanced_eligible_queries']} "
                    f"balanced_missing={stats['balanced_missing_queries']} "
                    f"total_len={stats['train_views']} "
                    f"target_fraction={stats['query_macro_fraction']:.6f} "
                    f"epoch0_balanced={stats['query_macro_balanced_epoch0']} "
                    f"epoch0_fraction={stats['query_macro_balanced_fraction_epoch0']:.6f} "
                    f"epoch0_fallback_original={stats['query_macro_fallback_original_epoch0']}",
                )
            elif stats.get("sampling_mode") == "hybrid_one_tier":
                rank0_print(
                    rank,
                    "startup: train hybrid one-tier negatives "
                    f"eligible_queries={stats['balanced_eligible_queries']} "
                    f"original_only_queries={stats['balanced_missing_queries']} "
                    f"epoch0_clean_levels={stats['hybrid_clean_level_counts_epoch0']} "
                    f"clean_negative_fraction={stats['hybrid_clean_negative_fraction']:.6f}",
                )
        return wrapped

    if bool(ts_ec_cfg.get("enabled", False)):
        if extra_train_specs:
            raise RuntimeError("ts_ec_negatives.enabled is currently incompatible with extra_train_datasets in train_ts.py")
        train_dataset = wrap_ts_ec_negatives(
            train_dataset,
            split_name="train",
            enabled=True,
            resample_negatives_by_epoch=bool(ts_ec_cfg.get("resample_negatives_by_epoch", False)),
            negatives_per_level=int(ts_ec_cfg.get("train_negatives_per_level", 1)),
        )
    val_eval_dataset: torch.utils.data.Dataset = wrap_ts_ec_negatives(
        val_subset,
        split_name="val",
        enabled=bool(ts_ec_cfg.get("enabled", False) and ts_ec_cfg.get("eval_enabled", False)),
        resample_negatives_by_epoch=False,
        negatives_per_level=int(ts_ec_cfg.get("eval_negatives_per_level", 1)),
    )
    test_eval_dataset: torch.utils.data.Dataset = wrap_ts_ec_negatives(
        test_subset,
        split_name="test",
        enabled=bool(ts_ec_cfg.get("enabled", False) and ts_ec_cfg.get("test_enabled", False)),
        resample_negatives_by_epoch=False,
        negatives_per_level=int(ts_ec_cfg.get("eval_negatives_per_level", 1)),
    )
    for fixed_eval_dataset in (val_eval_dataset, test_eval_dataset):
        if hasattr(fixed_eval_dataset, "set_epoch"):
            fixed_eval_dataset.set_epoch(0)  # type: ignore[attr-defined]

    def dataset_returns_groups(subset: torch.utils.data.Dataset) -> bool:
        if bool(getattr(subset, "q15_returns_groups", False)):
            return True
        if isinstance(subset, Subset):
            return dataset_returns_groups(subset.dataset)
        return False

    def make_loader(subset: torch.utils.data.Dataset, *, split_name: str, is_train: bool) -> tuple[DataLoader, DistributedSampler | None]:
        batch_size = int(train_cfg.get("batch_size", 2) if is_train else train_cfg.get("eval_batch_size", train_cfg.get("batch_size", 2)))
        num_workers = int(
            train_cfg.get("num_workers", 0)
            if is_train
            else train_cfg.get("eval_num_workers", train_cfg.get("num_workers", 0))
        )
        persistent_workers = bool(
            train_cfg.get("persistent_workers", False)
            if is_train
            else train_cfg.get("eval_persistent_workers", train_cfg.get("persistent_workers", False))
        )
        prefetch_factor = int(
            train_cfg.get("prefetch_factor", 2)
            if is_train
            else train_cfg.get("eval_prefetch_factor", train_cfg.get("prefetch_factor", 2))
        )
        shuffle_split = bool(train_cfg.get("shuffle", True)) if is_train and not args.overfit_batch else False
        sampler_obj = None
        if distributed:
            if is_train:
                sampler_obj = ResumableDistributedSampler(
                    subset,
                    num_replicas=world_size,
                    rank=rank,
                    shuffle=shuffle_split,
                    drop_last=False,
                    batch_size=batch_size,
                )
            else:
                sampler_obj = DistributedNoPadSampler(subset, num_replicas=world_size, rank=rank)
            shuffle_split = False
        loader_obj = DataLoader(
            subset,
            batch_size=batch_size,
            shuffle=shuffle_split,
            sampler=sampler_obj,
            num_workers=num_workers,
            pin_memory=bool(train_cfg.get("pin_memory", True)) and args.device != "cpu",
            persistent_workers=persistent_workers and num_workers > 0,
            prefetch_factor=prefetch_factor if num_workers > 0 else None,
            collate_fn=q15_stage1_group_collate if dataset_returns_groups(subset) else q15_stage1_collate,
            drop_last=False,
        )
        return loader_obj, sampler_obj

    loader, sampler = make_loader(train_dataset, split_name="train", is_train=True)
    val_loader, val_sampler = make_loader(val_eval_dataset, split_name="val", is_train=False)
    test_loader, test_sampler = make_loader(test_eval_dataset, split_name="test", is_train=False)
    rank0_print(rank, "startup: fetching first batch")
    first_batch = next(iter(loader))
    rank0_print(rank, f"startup: first batch ready raw_frac={_raw_unimol2_available_fraction(first_batch):.4f}")
    dims = infer_dims(first_batch)
    if args.device == "cpu" or not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        device = torch.device(f"cuda:{local_rank}" if distributed else "cuda")
    fixed_dims = configured_feature_dims(train_cfg, model_cfg)
    if fixed_dims:
        before_dims = dict(dims)
        dims.update(fixed_dims)
        rank0_print(rank, f"startup: using configured feature dims local={before_dims} configured={fixed_dims} final={dims}")
    elif bool(train_cfg.get("sync_feature_dims", False)):
        dims = synchronize_feature_dims(dims, distributed=distributed, rank=rank, device=device)
    assert_allenzyme_feature_config(data_cfg, train_cfg, dims)
    precision = str(train_cfg.get("precision", "fp32")).lower()
    autocast_enabled = device.type == "cuda" and precision in {"bf16", "bfloat16"}
    autocast_dtype = torch.bfloat16 if precision in {"bf16", "bfloat16"} else torch.float32
    rank0_print(rank, f"startup: constructing model on {device} dims={dims}")
    seed_all(int(train_cfg.get("model_init_seed", cfg.get("seed", 17))))
    model = ZymProModel(**dims, **model_cfg).to(device)
    rank0_print(rank, "startup: model constructed")
    if bool(train_cfg.get("require_axial_cross_pair", False)):
        actual_cross_pair_mode = str(getattr(model.memory, "cross_pair_init_mode", ""))
        allowed_axial_modes = {
            "axial_attention",
            "distance_rbf_plus_axial_residual",
        }
        if actual_cross_pair_mode not in allowed_axial_modes:
            raise RuntimeError(
                "train.require_axial_cross_pair=true requires "
                "an axial or memres cross-pair path, got "
                f"{actual_cross_pair_mode!r}"
            )
    if bool(train_cfg.get("require_memres_cross_pair", False)):
        actual_cross_pair_mode = str(
            getattr(model.memory, "cross_pair_init_mode", "")
        )
        if actual_cross_pair_mode != "distance_rbf_plus_axial_residual":
            raise RuntimeError(
                "train.require_memres_cross_pair=true requires "
                "model.cross_pair_init_mode=distance_rbf_plus_axial_residual, "
                f"got {actual_cross_pair_mode!r}"
            )
        gamma_mem = getattr(model.memory, "gamma_mem", None)
        if not torch.is_tensor(gamma_mem) or not torch.equal(
            gamma_mem.detach(),
            torch.zeros_like(gamma_mem),
        ):
            raise RuntimeError("memres gamma_mem must initialize to exact zero")
    seed_all(int(cfg.get("seed", 17)) + rank)
    init_model_from = train_cfg.get("init_model_from", model_cfg.get("init_model_from", None))
    init_model_key = str(train_cfg.get("init_model_key", model_cfg.get("init_model_key", "model")))
    init_model_strict = bool(train_cfg.get("init_model_strict", model_cfg.get("init_model_strict", True)))
    joint_corrector_training = bool(
        train_cfg.get("path_corrector_joint_end_to_end", False)
    )
    if (
        bool(getattr(model, "use_path_barrier_corrector", False))
        and not init_model_from
        and not joint_corrector_training
    ):
        raise RuntimeError(
            "ZymPro-corrector requires train.init_model_from pointing to the "
            "trained memres-attenbond predecessor checkpoint unless fresh "
            "joint end-to-end training is explicitly enabled"
        )
    init_reports: list[dict[str, Any]] = []
    static_reaction_init_audit: dict[str, Any] = {}
    corrector_predecessor_gate_audit: dict[str, Any] = {}
    if bool(train_cfg.get("forbid_init_model_from", False)) and init_model_from:
        raise RuntimeError(
            "train.forbid_init_model_from=true but zympro init_model_from is configured; "
            "strict Stage A may only use official UniMolV2 checkpoint initialization"
        )
    if init_model_from:
        init_path = Path(str(init_model_from))
        if not init_path.exists():
            raise FileNotFoundError(f"train.init_model_from does not exist: {init_path}")
        pre_axial_audit: dict[str, Any] = {}
        if bool(train_cfg.get("require_pre_axial_initializer", False)):
            pre_axial_audit = audit_pre_axial_initializer(
                init_path,
                key=init_model_key,
            )
        expected_init_sha = str(
            train_cfg.get("init_model_expected_sha256", "") or ""
        ).lower()
        if expected_init_sha:
            actual_init_sha = _file_sha256(init_path)
            if actual_init_sha.lower() != expected_init_sha:
                raise RuntimeError(
                    "init_model_from SHA256 mismatch: "
                    f"expected={expected_init_sha} actual={actual_init_sha}"
                )
        init_report = initialize_model_from_checkpoint(
            model,
            path=init_path,
            key=init_model_key,
            strict=init_model_strict,
            filter_mismatched_shapes=bool(train_cfg.get("init_model_filter_mismatched_shapes", False)),
            include_prefixes=tuple(str(x) for x in train_cfg.get("init_model_include_prefixes", [])),
            exclude_prefixes=tuple(str(x) for x in train_cfg.get("init_model_exclude_prefixes", [])),
            allowed_missing_prefixes=tuple(str(x) for x in train_cfg.get("init_model_allowed_missing_prefixes", [])),
            allowed_unexpected_prefixes=tuple(str(x) for x in train_cfg.get("init_model_allowed_unexpected_prefixes", [])),
            allowed_shape_mismatch_prefixes=tuple(
                str(x) for x in train_cfg.get("init_model_allowed_shape_mismatch_prefixes", [])
            ),
        )
        model_state_after_init = model.state_dict()
        parameter_by_name = dict(model.named_parameters())
        init_report["new_tensor_count"] = len(init_report["missing"])
        init_report["new_tensor_numel"] = int(
            sum(
                int(model_state_after_init[name].numel())
                for name in init_report["missing"]
                if name in model_state_after_init
            )
        )
        init_report["new_trainable_parameter_tensor_count"] = int(
            sum(name in parameter_by_name for name in init_report["missing"])
        )
        init_report["new_trainable_parameter_numel"] = int(
            sum(
                int(parameter_by_name[name].numel())
                for name in init_report["missing"]
                if name in parameter_by_name
                and parameter_by_name[name].requires_grad
            )
        )
        if (
            bool(getattr(model, "use_path_barrier_corrector", False))
            and loss_cfg.get("ts_discriminator_only") is not True
        ):
            corrector_predecessor_gate_audit = (
                audit_corrector_predecessor_gate_load(
                    model,
                    path=init_path,
                    key=init_model_key,
                )
            )
        if bool(train_cfg.get("require_memres_cross_pair", False)) and bool(
            train_cfg.get(
                "require_zero_initialized_residual_gates_after_init",
                train_cfg.get("require_pre_axial_initializer", False),
            )
        ):
            gamma_mem = getattr(model.memory, "gamma_mem", None)
            gamma_bond = getattr(getattr(model, "ts", None), "gamma_bond", None)
            gates_to_check = [("memory.gamma_mem", gamma_mem)]
            if bool(getattr(model, "use_static_bond_guidance", False)):
                gates_to_check.append(("ts.gamma_bond", gamma_bond))
            if bool(getattr(model, "use_static_reaction_latent", False)):
                reaction_gammas = getattr(
                    model.ts,
                    "reaction_latent_gammas",
                    None,
                )
                if reaction_gammas is None:
                    raise RuntimeError(
                        "static reaction latent has no per-layer gamma parameters"
                    )
                gates_to_check.extend(
                    (
                        f"ts.reaction_latent_gammas.{layer_idx}",
                        gamma,
                    )
                    for layer_idx, gamma in enumerate(reaction_gammas)
                )
            for gate_name, gate in gates_to_check:
                if not torch.is_tensor(gate) or not torch.equal(
                    gate.detach(),
                    torch.zeros_like(gate),
                ):
                    raise RuntimeError(
                        f"{gate_name} changed during pre-axial initialization; "
                        "new residual gates must remain exactly zero"
                    )
        if bool(getattr(model, "use_path_barrier_corrector", False)) and bool(
            train_cfg.get(
                "require_zero_initialized_path_corrector_after_init",
                True,
            )
        ):
            corrector_gate = getattr(model, "path_corrector_time_gate", None)
            gamma_corrector = getattr(corrector_gate, "gamma_corrector", None)
            time_gate = getattr(corrector_gate, "time_gate", None)
            final_layer = time_gate[-1] if time_gate is not None else None
            corrector_gate_tensors = {
                "path_corrector_time_gate.gamma_corrector": gamma_corrector,
                "path_corrector_time_gate.time_gate.final.weight": getattr(
                    final_layer, "weight", None
                ),
                "path_corrector_time_gate.time_gate.final.bias": getattr(
                    final_layer, "bias", None
                ),
            }
            for gate_name, gate in corrector_gate_tensors.items():
                if not torch.is_tensor(gate) or not torch.equal(
                    gate.detach(),
                    torch.zeros_like(gate),
                ):
                    raise RuntimeError(
                        f"{gate_name} must remain exactly zero after loading the "
                        "memres-attenbond predecessor checkpoint"
                    )
        if (
            bool(getattr(model, "use_static_reaction_latent", False))
            and bool(
                train_cfg.get(
                    "require_zero_initialized_static_reaction_after_init",
                    train_cfg.get("require_pre_axial_initializer", False),
                )
            )
        ):
            static_reaction_init_audit = audit_static_reaction_initialization(
                model
            )
        init_reports.append(
            {
                "label": "primary",
                "path": str(init_path),
                "key": init_model_key,
                "sha256": _file_sha256(init_path),
                **pre_axial_audit,
                **init_report,
            }
        )
        rank0_print(
            rank,
            f"initialized model weights from {init_path} key={init_model_key} strict={init_model_strict} "
            f"missing={len(init_report['missing'])} unexpected={len(init_report['unexpected'])} "
            f"skipped_shape={len(init_report['skipped_shape'])}; optimizer/early-stop state reset",
        )
    for spec_idx, raw_spec in enumerate(train_cfg.get("additional_init_models", []) or []):
        spec = dict(raw_spec)
        spec_path = Path(str(spec.get("path") or spec.get("init_model_from") or ""))
        if not spec_path.exists():
            raise FileNotFoundError(f"train.additional_init_models[{spec_idx}] does not exist: {spec_path}")
        spec_key = str(spec.get("key", spec.get("init_model_key", "model")))
        spec_strict = bool(spec.get("strict", spec.get("init_model_strict", False)))
        init_report = initialize_model_from_checkpoint(
            model,
            path=spec_path,
            key=spec_key,
            strict=spec_strict,
            filter_mismatched_shapes=bool(spec.get("filter_mismatched_shapes", True)),
            include_prefixes=tuple(str(x) for x in spec.get("include_prefixes", [])),
            exclude_prefixes=tuple(str(x) for x in spec.get("exclude_prefixes", [])),
            allowed_missing_prefixes=tuple(str(x) for x in spec.get("allowed_missing_prefixes", [])),
            allowed_unexpected_prefixes=tuple(str(x) for x in spec.get("allowed_unexpected_prefixes", [])),
            allowed_shape_mismatch_prefixes=tuple(str(x) for x in spec.get("allowed_shape_mismatch_prefixes", [])),
        )
        label = str(spec.get("label", f"additional_{spec_idx}"))
        init_reports.append({"label": label, "path": str(spec_path), "key": spec_key, **init_report})
        rank0_print(
            rank,
            f"initialized additional weights label={label} from {spec_path} key={spec_key} strict={spec_strict} "
            f"loaded={init_report['loaded_key_count']} missing={len(init_report['missing'])} "
            f"unexpected={len(init_report['unexpected'])} skipped_shape={len(init_report['skipped_shape'])}",
        )
    hierarchical_interaction_init_report = initialize_hierarchical_interaction_scorer(
        model,
        train_cfg.get("hierarchical_interaction_init"),
    )
    if hierarchical_interaction_init_report:
        init_reports.append(hierarchical_interaction_init_report)
        rank0_print(
            rank,
            "initialized hierarchical interaction set scorer from "
            f"{hierarchical_interaction_init_report['path']} "
            f"key={hierarchical_interaction_init_report['key']} "
            f"strict={hierarchical_interaction_init_report['strict']} "
            f"loaded={hierarchical_interaction_init_report['loaded_key_count']}",
        )
    init_scalar_parameter_values_applied = apply_init_scalar_parameter_values(
        model,
        train_cfg.get("init_scalar_parameter_values"),
    )
    if init_scalar_parameter_values_applied:
        rank0_print(
            rank,
            "startup: applied post-warm-start scalar parameter values "
            f"{init_scalar_parameter_values_applied}",
        )
    freeze_zero_weight_aux_heads(model, cfg, rank)
    freeze_unused_ts_parameters(model, cfg, rank)
    freeze_parameters_except_prefixes(model, cfg, rank)
    joint_corrector_contract = validate_path_corrector_joint_training_contract(
        model,
        train_cfg,
        model_cfg,
    )
    exact_trainable_contract = validate_exact_trainable_parameter_contract(
        model,
        cfg,
    )
    assert_all_non_unizyme_trainable(model, train_cfg, rank=rank)
    frozen_hash_prefixes = tuple(
        dict.fromkeys(
            str(prefix)
            for prefix in train_cfg.get("freeze_hash_prefixes", [])
            if str(prefix)
        )
    )
    require_frozen_hash = bool(
        train_cfg.get("require_frozen_prefix_hash_unchanged", False)
    )
    frozen_hash_before: str | None = None
    frozen_status_before: dict[str, Any] | None = None
    if frozen_hash_prefixes:
        frozen_status_before = frozen_prefix_status(model, frozen_hash_prefixes)
        if require_frozen_hash and not bool(frozen_status_before["unchanged"]):
            raise RuntimeError(
                "frozen shared prefixes are trainable before R+E training: "
                f"{frozen_status_before}"
            )
        frozen_hash_before = hash_state_prefixes(
            model.state_dict(),
            frozen_hash_prefixes,
        )
        expected_frozen_digest = str(
            train_cfg.get("frozen_prefix_expected_digest", "") or ""
        ).lower()
        if (
            require_frozen_hash
            and expected_frozen_digest
            and frozen_hash_before != expected_frozen_digest
        ):
            raise RuntimeError(
                "R+E shared state does not match the validation-selected TS "
                f"checkpoint digest: actual={frozen_hash_before} "
                f"expected={expected_frozen_digest}"
            )
    elif require_frozen_hash:
        raise RuntimeError(
            "train.require_frozen_prefix_hash_unchanged=true requires "
            "train.freeze_hash_prefixes"
        )
    strict_frozen_resume_safe = bool(train_cfg.get("forbid_resume", False)) or bool(
        train_cfg.get("allow_same_run_resume_only", False)
        and train_cfg.get("require_formal_run_manifest", False)
        and not train_cfg.get("auto_resume", False)
    ) or explicit_recovery_contract is not None
    if require_frozen_hash and not strict_frozen_resume_safe:
        raise RuntimeError(
            "strict frozen-prefix contract requires either train.forbid_resume=true "
            "or provenance-verified explicit same-run recovery"
        )
    parallel_mode = str(train_cfg.get("parallel_mode", "ddp" if distributed else "single") or "single").lower()
    data_parallel_device_ids: list[int] = []
    train_model: torch.nn.Module = model
    if distributed:
        if parallel_mode in {"data_parallel", "dataparallel", "dp"}:
            raise RuntimeError("train.parallel_mode=dataparallel cannot be used under torch.distributed/torchrun")
        rank0_print(rank, "startup: wrapping model with DDP")
        train_model = DDP(
            model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            broadcast_buffers=bool(ddp_cfg.get("broadcast_buffers", False)),
            find_unused_parameters=bool(ddp_cfg.get("find_unused_parameters", True)),
            static_graph=bool(ddp_cfg.get("static_graph", False)),
        )
        rank0_print(rank, "startup: DDP wrapper ready")
        parallel_mode = "ddp"
    elif parallel_mode in {"data_parallel", "dataparallel", "dp"}:
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("train.parallel_mode=dataparallel requires CUDA")
        requested_devices = int(train_cfg.get("data_parallel_device_count", torch.cuda.device_count()) or 0)
        max_devices = torch.cuda.device_count()
        data_parallel_device_ids = list(range(max(1, min(requested_devices, max_devices))))
        if len(data_parallel_device_ids) > 1:
            rank0_print(rank, f"startup: wrapping model with DataParallel devices={data_parallel_device_ids}")
            train_model = DataParallel(model, device_ids=data_parallel_device_ids)
            rank0_print(rank, "startup: DataParallel wrapper ready")
            parallel_mode = "dataparallel"
        else:
            rank0_print(rank, "startup: DataParallel requested but only one CUDA device is visible; using single-GPU mode")
            parallel_mode = "single"
    else:
        parallel_mode = "single"
    rank0_print(rank, "startup: building optimizer")
    opt = make_optimizer(model, train_cfg, model_cfg, loss_cfg=loss_cfg)
    joint_corrector_contract = validate_path_corrector_joint_training_contract(
        model,
        train_cfg,
        model_cfg,
        optimizer=opt,
    )
    exact_trainable_contract = validate_exact_trainable_parameter_contract(
        model,
        cfg,
        optimizer=opt,
    )
    rank0_print(rank, "startup: optimizer ready")
    assert_trainable_unimol2_ready(model, opt, first_batch, train_cfg, model_cfg, rank=rank)
    use_ema = bool(train_cfg.get("use_ema", False))
    ema_decay = float(train_cfg.get("ema_decay", 0.999))
    ema_start_step = int(train_cfg.get("ema_start_step", 0))
    ema_eval = bool(train_cfg.get("ema_eval", use_ema))
    ema_save_best = bool(train_cfg.get("ema_save_best", ema_eval))
    ema_exact_copy_prefixes = tuple(
        dict.fromkeys(
            str(prefix)
            for prefix in train_cfg.get("ema_exact_copy_prefixes", [])
            if str(prefix)
        )
    )
    if frozen_hash_prefixes and use_ema:
        validate_ema_exact_copy_prefix_contract(
            frozen_hash_prefixes,
            ema_exact_copy_prefixes,
        )
    ema = (
        ModelEMA(
            model,
            decay=ema_decay,
            exact_copy_prefixes=ema_exact_copy_prefixes,
        )
        if use_ema
        else None
    )
    require_raw_ema_bitwise = bool(
        train_cfg.get("require_raw_ema_bitwise_equal", False)
        or explicit_recovery_contract is not None
    )
    if require_raw_ema_bitwise and not use_ema:
        raise RuntimeError(
            "train.require_raw_ema_bitwise_equal=true requires train.use_ema=true"
        )
    raw_ema_startup_contract = (
        verify_raw_ema_bitwise_contract(
            model,
            ema,
            exact_copy_prefixes=ema_exact_copy_prefixes,
            frozen_prefixes=frozen_hash_prefixes,
            expected_frozen_hash=frozen_hash_before,
            context="startup",
        )
        if require_raw_ema_bitwise
        else None
    )
    frozen_checkpoint_contract = (
        {
            "prefixes": list(frozen_hash_prefixes),
            "before": frozen_hash_before,
            "expected": train_cfg.get("frozen_prefix_expected_digest"),
            "source_checkpoint_sha256": train_cfg.get(
                "frozen_prefix_source_checkpoint_sha256"
            ),
            "raw_and_ema_must_match_bitwise": True,
            "raw_ema_startup_contract": raw_ema_startup_contract,
        }
        if frozen_hash_prefixes
        else None
    )
    max_steps = int(args.max_steps if args.max_steps is not None else train_cfg.get("max_steps", 2000))
    log_every = int(train_cfg.get("log_every", 10))
    save_every = int(train_cfg.get("save_every", 500))
    eval_every = int(train_cfg.get("eval_every", 0))
    eval_max_batches = int(train_cfg.get("eval_max_batches", 0))
    test_max_batches = int(train_cfg.get("test_max_batches", 0))
    final_test_enabled = bool(train_cfg.get("final_test_enabled", True))
    cleanup_barrier = bool(train_cfg.get("cleanup_distributed_barrier", True))
    eval_timesteps = [int(x) for x in train_cfg.get("eval_timesteps", [100, 500, 900])]
    inference_eval_enabled = bool(train_cfg.get("inference_eval_enabled", False))
    if (
        inference_eval_enabled
        and bool(getattr(model, "use_reaction_mode_diffusion", False))
        and bool(train_cfg.get("inference_eval_negative_feasibility_gate", False))
    ):
        raise ValueError(
            "RMCD periodic inference forbids inference_eval_negative_feasibility_gate: "
            "that path branches on ground-truth ts_contrastive_is_positive and is an oracle gate"
        )
    inference_eval_every = int(train_cfg.get("inference_eval_every", eval_every or 0))
    inference_eval_max_examples = int(train_cfg.get("inference_eval_max_examples", 128))
    inference_eval_ddim_steps = int(train_cfg.get("inference_eval_ddim_steps", 25))
    inference_eval_flow_steps = int(train_cfg.get("inference_eval_flow_steps", 16))
    inference_eval_flow_solver = str(train_cfg.get("inference_eval_flow_solver", "heun"))
    inference_eval_num_candidates = int(train_cfg.get("inference_eval_num_candidates", 1))
    inference_eval_distributed = bool(train_cfg.get("inference_eval_distributed", True))
    inference_eval_dataset: torch.utils.data.Dataset = (
        val_eval_dataset if bool(train_cfg.get("inference_eval_include_ec_negatives", False)) else val_subset
    )
    if inference_eval_enabled and inference_eval_max_examples > 0:
        inference_eval_dataset = Subset(
            inference_eval_dataset,
            list(range(min(inference_eval_max_examples, len(inference_eval_dataset)))),
        )
    inference_val_sampler = None
    inference_val_loader = val_loader
    if inference_eval_enabled:
        if distributed and inference_eval_distributed:
            inference_eval_dataset = Subset(inference_eval_dataset, list(range(rank, len(inference_eval_dataset), world_size)))
        elif distributed and not inference_eval_distributed and rank != 0:
            inference_eval_dataset = Subset(inference_eval_dataset, [])
        inference_num_workers = int(train_cfg.get("eval_num_workers", train_cfg.get("num_workers", 0)))
        inference_val_loader = DataLoader(
            inference_eval_dataset,
            batch_size=int(train_cfg.get("eval_batch_size", train_cfg.get("batch_size", 2))),
            shuffle=False,
            sampler=inference_val_sampler,
            num_workers=inference_num_workers,
            pin_memory=bool(train_cfg.get("pin_memory", True)) and args.device != "cpu",
            persistent_workers=bool(
                train_cfg.get("eval_persistent_workers", train_cfg.get("persistent_workers", False))
            )
            and inference_num_workers > 0,
            prefetch_factor=int(train_cfg.get("eval_prefetch_factor", train_cfg.get("prefetch_factor", 2)))
            if inference_num_workers > 0
            else None,
            collate_fn=q15_stage1_group_collate if dataset_returns_groups(inference_eval_dataset) else q15_stage1_collate,
            drop_last=False,
        )
    early_stop_metric = str(train_cfg.get("early_stop_metric", "val/ts_d_rmse"))
    early_stop_patience = int(train_cfg.get("early_stop_patience", 0))
    early_stop_min_delta = float(train_cfg.get("early_stop_min_delta", 0.0))
    early_stop_min_steps = int(train_cfg.get("early_stop_min_steps", 0))
    early_stop_mode = str(train_cfg.get("early_stop_mode", "min")).lower()
    early_stop_smoothing_window = int(train_cfg.get("early_stop_smoothing_window", 1))
    early_stop_smoothing_mode = str(train_cfg.get("early_stop_smoothing_mode", "median")).lower()
    early_stop_metric_required = bool(train_cfg.get("early_stop_metric_required", False))
    if max_steps <= 0 and (early_stop_patience <= 0 or eval_every <= 0):
        raise ValueError(
            "unbounded train_ts training requires early_stop_patience > 0 and eval_every > 0"
        )
    checkpoint_metric = str(train_cfg.get("checkpoint_metric", early_stop_metric))
    checkpoint_mode = str(train_cfg.get("checkpoint_mode", early_stop_mode)).lower()
    checkpoint_min_delta = float(train_cfg.get("checkpoint_min_delta", 0.0))
    checkpoint_metric_required = bool(train_cfg.get("checkpoint_metric_required", False))
    checkpoint_secondary_raw = train_cfg.get("checkpoint_secondary_metric")
    checkpoint_secondary_metric = str(checkpoint_secondary_raw) if checkpoint_secondary_raw else None
    checkpoint_secondary_mode = str(train_cfg.get("checkpoint_secondary_mode", checkpoint_mode)).lower()
    checkpoint_secondary_min_delta = float(train_cfg.get("checkpoint_secondary_min_delta", 0.0))
    checkpoint_gate_raw = train_cfg.get("checkpoint_gate_metric")
    checkpoint_gate_metric = str(checkpoint_gate_raw).strip() if checkpoint_gate_raw else None
    checkpoint_gate_mode: str | None = None
    checkpoint_gate_threshold: float | None = None
    if checkpoint_gate_metric is not None:
        checkpoint_gate_mode = str(train_cfg.get("checkpoint_gate_mode", "min")).lower()
        checkpoint_gate_threshold_raw = train_cfg.get("checkpoint_gate_threshold")
        if checkpoint_gate_threshold_raw is None:
            raise ValueError(
                "train.checkpoint_gate_threshold is required when checkpoint_gate_metric is configured"
            )
        checkpoint_gate_threshold = float(checkpoint_gate_threshold_raw)
        checkpoint_gate_passes(
            0.0,
            mode=checkpoint_gate_mode,
            threshold=checkpoint_gate_threshold,
        )
    lr_plateau_enabled = bool(train_cfg.get("lr_plateau", train_cfg.get("reduce_lr_on_plateau", False)))
    lr_plateau_metric = str(train_cfg.get("lr_plateau_metric", "val/loss"))
    lr_plateau_mode = str(train_cfg.get("lr_plateau_mode", "min")).lower()
    lr_plateau_patience = int(train_cfg.get("lr_plateau_patience", 2))
    lr_plateau_factor = float(train_cfg.get("lr_plateau_factor", 0.5))
    lr_plateau_min_delta = float(train_cfg.get("lr_plateau_min_delta", 0.0))
    keep_checkpoints = int(train_cfg.get("keep_checkpoints", 5))
    loss_cfg = cfg.get("loss", {}) or {}
    rec_weight = float(train_cfg.get("lambda_ts_rec", loss_cfg.get("lambda_ts_rec", 1.0)))
    pair_loss_cfg = {**loss_cfg, **(train_cfg.get("pair_loss", {}) or {})}
    ts_discriminator_only = bool(
        train_cfg.get("ts_discriminator_only", pair_loss_cfg.get("ts_discriminator_only", pair_loss_cfg.get("ts_feasibility_only", False)))
    )
    if ts_discriminator_only:
        pair_loss_cfg["ts_discriminator_only"] = True
    frozen_eval_module_prefixes = [str(x) for x in train_cfg.get("frozen_eval_module_prefixes", [])]
    if ts_discriminator_only and bool(getattr(model, "ts_feasibility_encoder_no_grad", False)):
        configured = {prefix.rstrip(".") for prefix in frozen_eval_module_prefixes}
        for required_prefix in ("memory", "ts"):
            if required_prefix not in configured:
                frozen_eval_module_prefixes.append(required_prefix)
    fixed_overfit_noise = bool(train_cfg.get("fixed_overfit_noise", False)) and bool(args.overfit_batch)
    initial_eval_only_steps = int(train_cfg.get("initial_eval_only_steps", 0) or 0)
    if initial_eval_only_steps > 0 and not bool(train_cfg.get("eval_at_step1", False)):
        raise ValueError("train.initial_eval_only_steps requires train.eval_at_step1=true")
    fixed_t: torch.Tensor | None = None
    fixed_noise: torch.Tensor | None = None
    startup_trace_steps = int(train_cfg.get("startup_trace_steps", 0) or 0)
    step = 0
    best_metric = float("inf") if checkpoint_mode == "min" else float("-inf")
    best_secondary_metric = float("inf") if checkpoint_secondary_mode == "min" else float("-inf")
    best_step = 0
    early_stop_best_metric = float("inf") if early_stop_mode == "min" else float("-inf")
    best_auc = float("-inf")
    best_auc_step = 0
    bad_evals = 0
    metric_history: list[float] = []
    lr_multiplier = 1.0
    lr_plateau_best = float("-inf") if lr_plateau_mode == "max" else float("inf")
    lr_plateau_bad = 0
    checkpoint_gate_value: float | None = None
    checkpoint_gate_passed: bool | None = None
    events_path = out_dir / "events.jsonl"
    raw_ema_resume_contract: dict[str, Any] | None = None
    resume_path = args.resume
    if resume_path is None and bool(args.auto_resume or train_cfg.get("auto_resume", False)):
        resume_path = latest_checkpoint(out_dir)
    if (
        bool(train_cfg.get("forbid_resume", False))
        and resume_path is not None
        and explicit_recovery_contract is None
    ):
        raise RuntimeError(f"train.forbid_resume=true but a resume checkpoint was selected: {resume_path}")
    if resume_path is not None and not resume_path.exists():
        raise RuntimeError(f"requested resume checkpoint does not exist: {resume_path}")
    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location="cpu")
        if bool(train_cfg.get("allow_same_run_resume_only", False)):
            if formal_run_provenance is None:
                raise RuntimeError(
                    "same-run recovery reached checkpoint loading without "
                    "verified formal provenance"
                )
            verify_same_run_resume_checkpoint(
                resume_path,
                output_dir=out_dir,
                provenance=formal_run_provenance,
                checkpoint=ckpt,
            )
        model.load_state_dict(ckpt["model"])
        force_recovery_optimizer = explicit_recovery_contract is not None
        if "optimizer" in ckpt and (
            bool(train_cfg.get("resume_load_optimizer", True))
            or force_recovery_optimizer
        ):
            opt.load_state_dict(ckpt["optimizer"])
            if force_recovery_optimizer:
                loaded_optimizer_sha256 = _nested_state_sha256(opt.state_dict())
                expected_optimizer_sha256 = str(
                    explicit_recovery_contract["optimizer_sha256"]
                )
                if loaded_optimizer_sha256 != expected_optimizer_sha256:
                    raise RuntimeError(
                        "explicit recovery optimizer load digest mismatch: "
                        f"expected={expected_optimizer_sha256} "
                        f"actual={loaded_optimizer_sha256}"
                    )
        if ema is not None and ckpt.get("ema_model") is not None:
            ema.load_state_dict(ckpt["ema_model"])
        elif require_raw_ema_bitwise:
            raise RuntimeError(
                "raw/EMA bitwise recovery contract requires checkpoint.ema_model"
            )
        if require_raw_ema_bitwise:
            raw_ema_resume_contract = verify_raw_ema_bitwise_contract(
                model,
                ema,
                exact_copy_prefixes=ema_exact_copy_prefixes,
                frozen_prefixes=frozen_hash_prefixes,
                expected_frozen_hash=frozen_hash_before,
                context=f"resume:{resume_path.name}",
            )
        step = int(ckpt.get("step", 0))
        best_metric = float(ckpt.get("best_metric", best_metric))
        best_secondary_metric = float(ckpt.get("best_secondary_metric", best_secondary_metric))
        best_step = int(ckpt.get("best_step", best_step))
        early_stop_best_metric = float(ckpt.get("early_stop_best_metric", early_stop_best_metric))
        best_auc = float(ckpt.get("best_auc", best_auc))
        best_auc_step = int(ckpt.get("best_auc_step", best_auc_step))
        bad_evals = int(ckpt.get("bad_evals", bad_evals))
        metric_history = [float(x) for x in ckpt.get("metric_history", [])]
        lr_multiplier = float(ckpt.get("lr_multiplier", lr_multiplier))
        lr_plateau_best = float(ckpt.get("lr_plateau_best", lr_plateau_best))
        lr_plateau_bad = int(ckpt.get("lr_plateau_bad", lr_plateau_bad))
        checkpoint_gate_value_raw = ckpt.get("checkpoint_gate_value")
        checkpoint_gate_value = (
            float(checkpoint_gate_value_raw) if checkpoint_gate_value_raw is not None else None
        )
        checkpoint_gate_passed_raw = ckpt.get("checkpoint_gate_passed")
        checkpoint_gate_passed = (
            bool(checkpoint_gate_passed_raw) if checkpoint_gate_passed_raw is not None else None
        )
        rank0_print(rank, f"resumed from {resume_path} at step {step}")
        if bool(train_cfg.get("resume_recover_eval_state_from_events", True)) or (
            explicit_recovery_contract is not None
        ):
            recovered_state = recover_eval_state_from_events(
                events_path,
                max_step=step,
                checkpoint_metric=checkpoint_metric,
                checkpoint_mode=checkpoint_mode,
                checkpoint_min_delta=checkpoint_min_delta,
                checkpoint_secondary_metric=checkpoint_secondary_metric,
                checkpoint_secondary_mode=checkpoint_secondary_mode,
                checkpoint_secondary_min_delta=checkpoint_secondary_min_delta,
                checkpoint_gate_metric=checkpoint_gate_metric,
                checkpoint_gate_mode=checkpoint_gate_mode or "min",
                checkpoint_gate_threshold=checkpoint_gate_threshold,
                early_stop_metric=early_stop_metric,
                early_stop_mode=early_stop_mode,
                early_stop_min_delta=early_stop_min_delta,
                early_stop_smoothing_window=early_stop_smoothing_window,
                early_stop_smoothing_mode=early_stop_smoothing_mode,
                lr_plateau_enabled=lr_plateau_enabled,
                lr_plateau_metric=lr_plateau_metric,
                lr_plateau_mode=lr_plateau_mode,
                lr_plateau_min_delta=lr_plateau_min_delta,
                lr_plateau_patience=lr_plateau_patience,
                lr_plateau_factor=lr_plateau_factor,
                base_lr=float(train_cfg.get("lr", 1.0)),
                min_lr=float(train_cfg.get("min_lr", 0.0) or 0.0),
            )
            if recovered_state is not None and len(recovered_state["metric_history"]) >= len(metric_history):
                best_metric = float(recovered_state["checkpoint_best_metric"])
                best_secondary_metric = float(recovered_state["checkpoint_best_secondary_metric"])
                best_step = int(recovered_state["checkpoint_best_step"])
                best_auc = float(recovered_state["best_auc"])
                best_auc_step = int(recovered_state["best_auc_step"])
                early_stop_best_metric = float(recovered_state["best_metric"])
                bad_evals = int(recovered_state["bad_evals"])
                metric_history = [float(x) for x in recovered_state["metric_history"]]
                lr_multiplier = float(recovered_state["lr_multiplier"])
                lr_plateau_best = float(recovered_state["lr_plateau_best"])
                lr_plateau_bad = int(recovered_state["lr_plateau_bad"])
                checkpoint_gate_value = recovered_state["checkpoint_gate_value"]
                checkpoint_gate_passed = recovered_state["checkpoint_gate_passed"]
                rank0_print(
                    rank,
                    "recovered eval state from events.jsonl: "
                    f"eval_count={int(recovered_state['eval_count'])} "
                    f"checkpoint_best_metric={best_metric:.6g} checkpoint_best_step={best_step} "
                    f"early_stop_best_metric={early_stop_best_metric:.6g} bad_evals={bad_evals} "
                    f"lr_plateau_bad={lr_plateau_bad}",
                )

    resume_epoch, resume_batch_offset = resumed_epoch_and_batch_offset(step, len(loader))
    if explicit_recovery_contract is not None:
        recovery_position = {
            "loader_length": len(loader),
            "resume_epoch": resume_epoch,
            "resume_batch_offset": resume_batch_offset,
            "next_step": step + 1,
        }
        expected_position = {
            "loader_length": int(
                explicit_recovery_contract["expected_loader_length"]
            ),
            "resume_epoch": int(
                explicit_recovery_contract["expected_resume_epoch"]
            ),
            "resume_batch_offset": int(
                explicit_recovery_contract["expected_resume_batch_offset"]
            ),
            "next_step": int(explicit_recovery_contract["expected_next_step"]),
        }
        if recovery_position != expected_position:
            raise RuntimeError(
                "explicit recovery mid-epoch position mismatch: "
                f"expected={expected_position} actual={recovery_position}"
            )
        expected_eval_state = {
            "best_step": int(explicit_recovery_contract["expected_best_step"]),
            "bad_evals": int(explicit_recovery_contract["expected_bad_evals"]),
            "lr_plateau_bad": int(
                explicit_recovery_contract["expected_lr_plateau_bad"]
            ),
        }
        actual_eval_state = {
            "best_step": int(best_step),
            "bad_evals": int(bad_evals),
            "lr_plateau_bad": int(lr_plateau_bad),
        }
        if actual_eval_state != expected_eval_state:
            raise RuntimeError(
                "explicit R+E recovery eval state mismatch: "
                f"expected={expected_eval_state} actual={actual_eval_state}"
            )

    use_wandb = bool(args.wandb or train_cfg.get("wandb", False))
    wandb_run = None
    if use_wandb and rank == 0:
        import wandb

        wandb_settings = None
        disable_wandb_stats = bool(train_cfg.get("wandb_disable_stats", False)) or str(
            os.environ.get("WANDB_DISABLE_STATS", "")
        ).strip().lower() in {"1", "true", "yes", "on"}
        if disable_wandb_stats:
            wandb_settings = wandb.Settings(_disable_stats=True)
        wandb_run = wandb.init(
            project=args.wandb_project or train_cfg.get("wandb_project", "unizyme-zympro"),
            name=args.wandb_run_name or train_cfg.get("wandb_run_name"),
            config=cfg,
            dir=str(out_dir),
            settings=wandb_settings,
        )
        wandb.define_metric("step")
        wandb.define_metric("train/*", step_metric="step")
        wandb.define_metric("val/*", step_metric="step")
        wandb.define_metric("test/*", step_metric="step")

    meta = {
        "config": str(args.config.resolve()),
        "dataset_size": len(dataset),
        "train_dataset_size": len(train_dataset),
        "train_size": len(train_subset),
        "val_size": len(val_subset),
        "test_size": len(test_subset),
        "val_eval_dataset_size": len(val_eval_dataset),
        "test_eval_dataset_size": len(test_eval_dataset),
        "split_overlap_report": overlap_report,
        "explicit_split_indices_path": str((cfg.get("split", {}) or {}).get("indices_path") or ""),
        "ts_ec_negatives": ts_ec_cfg,
        "extra_train_datasets": extra_dataset_info,
        "base_train_weight": base_train_weight,
        "mixed_train_epoch_size": int(mixed_train_epoch_size) if mixed_train_epoch_size else None,
        "dims": dims,
        "device": str(device),
        "overfit_batch": bool(args.overfit_batch),
        "distributed": distributed,
        "rank": rank,
        "world_size": world_size,
        "parallel_mode": parallel_mode,
        "data_parallel_device_ids": data_parallel_device_ids,
        "data_parallel_world_size": len(data_parallel_device_ids) if data_parallel_device_ids else 1,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime()),
        "resume_path": str(resume_path) if resume_path is not None else None,
        "formal_run_provenance": formal_run_provenance,
        "explicit_same_run_recovery_contract": explicit_recovery_contract,
        "start_step": step,
        "resume_epoch": resume_epoch,
        "resume_batch_offset": resume_batch_offset,
        "exact_trainable_parameter_contract": exact_trainable_contract,
        "raw_ema_startup_contract": raw_ema_startup_contract,
        "raw_ema_resume_contract": raw_ema_resume_contract,
        "frozen_eval_module_prefixes": frozen_eval_module_prefixes,
        "init_model_from": str(init_model_from) if init_model_from else None,
        "init_model_key": init_model_key if init_model_from else None,
        "init_model_strict": init_model_strict if init_model_from else None,
        "init_scalar_parameter_values_applied": init_scalar_parameter_values_applied,
        "init_reports": [
            {
                **report,
                "skipped_shape": [
                    {"name": name, "checkpoint_shape": ckpt_shape, "model_shape": model_shape}
                    for name, ckpt_shape, model_shape in report.get("skipped_shape", [])
                ],
            }
            for report in init_reports
        ],
        "path_corrector_startup_contract": corrector_startup_contract,
        "path_corrector_joint_training_contract": joint_corrector_contract,
        "corrector_predecessor_gate_load_audit": (
            corrector_predecessor_gate_audit
        ),
        "static_reaction_initialization_audit": static_reaction_init_audit,
        "eval_timesteps": eval_timesteps,
        "use_ema": use_ema,
        "ema_decay": ema_decay if use_ema else None,
        "ema_eval": ema_eval if use_ema else None,
        "ema_save_best": ema_save_best if use_ema else None,
        "early_stop_smoothing_window": early_stop_smoothing_window,
        "early_stop_smoothing_mode": early_stop_smoothing_mode,
        "lr_plateau_enabled": lr_plateau_enabled,
        "lr_plateau_metric": lr_plateau_metric if lr_plateau_enabled else None,
        "lr_plateau_mode": lr_plateau_mode if lr_plateau_enabled else None,
        "lr_plateau_patience": lr_plateau_patience if lr_plateau_enabled else None,
        "lr_plateau_factor": lr_plateau_factor if lr_plateau_enabled else None,
        "final_test_enabled": final_test_enabled,
    }
    if rank == 0:
        split_payload = {
            name: {
                "indices": idxs,
                "work_ids": [int(dataset.records[i]["work_id"]) for i in idxs],
            }
            for name, idxs in splits.items()
        }
        if explicit_recovery_contract is None:
            (out_dir / "run_config.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
            )
            (out_dir / "splits.json").write_text(
                json.dumps(split_payload, ensure_ascii=False, indent=2) + "\n"
            )
        else:
            resume_tag = f"step{int(explicit_recovery_contract['resume_step']):08d}"
            recovery_meta_path = out_dir / f"run_config.recovery_{resume_tag}.json"
            recovery_splits_path = out_dir / f"splits.recovery_{resume_tag}.json"
            write_text_exclusive(
                recovery_meta_path,
                json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            )
            write_text_exclusive(
                recovery_splits_path,
                json.dumps(split_payload, ensure_ascii=False, indent=2) + "\n",
            )
            append_event(
                Path(str(explicit_recovery_contract["ledger_path"])),
                {
                    "event": "resume_state_loaded",
                    "recovery_index": int(
                        explicit_recovery_contract.get("recovery_index", 1)
                    ),
                    "time": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime()),
                    "resume_step": int(step),
                    "next_step": int(step + 1),
                    "resume_epoch": int(resume_epoch),
                    "resume_batch_offset": int(resume_batch_offset),
                    "loader_length": int(len(loader)),
                    "best_step": int(best_step),
                    "bad_evals": int(bad_evals),
                    "lr_plateau_bad": int(lr_plateau_bad),
                    "optimizer_sha256": _nested_state_sha256(opt.state_dict()),
                    "raw_ema_resume_contract": raw_ema_resume_contract,
                    "frozen_sha256": explicit_recovery_contract["frozen_sha256"],
                    "future_trajectory_bitwise_identical": False,
                    "rng_disclosure": (
                        "checkpoint has no rank-local Python/NumPy/Torch/CUDA RNG state; "
                        "state/optimizer/EMA/sampler/eval-state are exact but future "
                        "dropout trajectory is not bitwise identical"
                    ),
                    "recovery_run_config_path": str(recovery_meta_path),
                    "recovery_splits_path": str(recovery_splits_path),
                },
            )
    if distributed:
        timeout_sec = float(train_cfg.get("pretrain_file_barrier_timeout_sec", 900.0) or 900.0)
        if rank == 0:
            pretrain_marker.write_text(
                json.dumps({"ready": True, "time": time.time(), "rank": rank}) + "\n",
                encoding="utf-8",
            )
            rank0_print(rank, f"startup: pre-train file barrier released marker={pretrain_marker.name}")
        else:
            waited_from = time.time()
            while not pretrain_marker.exists():
                if time.time() - waited_from > timeout_sec:
                    raise TimeoutError(f"timed out waiting for pre-train marker {pretrain_marker}")
                time.sleep(0.25)
    frozen_eval_applied = set_training_mode_with_frozen_eval(train_model, frozen_eval_module_prefixes)
    if frozen_eval_applied:
        rank0_print(rank, f"frozen feature modules pinned to eval mode: {sorted(frozen_eval_applied)}")
    started = time.time()
    epoch = resume_epoch
    if resume_batch_offset:
        if isinstance(sampler, ResumableDistributedSampler):
            sampler.skip_batches_once(resume_batch_offset)
            rank0_print(
                rank,
                "resume dataloader position: "
                f"epoch={epoch} sampler_skip_batches={resume_batch_offset}/{len(loader)}",
            )
        else:
            rank0_print(
                rank,
                f"resume dataloader position: epoch={epoch} loader_skip_batches={resume_batch_offset}/{len(loader)}",
            )
    stopped_early = False
    reaction_geometry_grad_verified = False
    corrector_geometry_grad_verified = False
    recovery_first_step_recorded = False
    while not step_limit_reached(step, max_steps):
        if sampler is not None:
            sampler.set_epoch(epoch)
        if hasattr(train_dataset, "set_epoch"):
            train_dataset.set_epoch(epoch)
        sampler_skips_resume = isinstance(sampler, ResumableDistributedSampler)
        for batch_index, raw_batch in enumerate(loader):
            if resume_batch_offset and not sampler_skips_resume and batch_index < resume_batch_offset:
                continue
            step += 1
            if (
                rank == 0
                and explicit_recovery_contract is not None
                and not recovery_first_step_recorded
            ):
                if step != int(explicit_recovery_contract["expected_next_step"]):
                    raise RuntimeError(
                        "explicit recovery first continued step mismatch: "
                        f"expected={explicit_recovery_contract['expected_next_step']} "
                        f"actual={step}"
                    )
                append_event(
                    Path(str(explicit_recovery_contract["ledger_path"])),
                    {
                        "event": "first_continued_step",
                        "recovery_index": int(
                            explicit_recovery_contract.get("recovery_index", 1)
                        ),
                        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime()),
                        "step": int(step),
                        "epoch": int(epoch),
                        "resume_batch_offset": int(resume_batch_offset),
                        "future_trajectory_bitwise_identical": False,
                    },
                )
                recovery_first_step_recorded = True
            if startup_trace_steps and step <= startup_trace_steps:
                print(f"[rank {rank}] trace step {step}: raw batch received", flush=True)
            lr_now = max(
                float(train_cfg.get("min_lr", 0.0) or 0.0),
                scheduled_lr(step, {**train_cfg, "max_steps": max_steps}) * float(lr_multiplier),
            )
            initial_eval_only = bool(step <= initial_eval_only_steps)
            if initial_eval_only:
                lr_now = 0.0
            set_optimizer_lr(opt, lr_now)
            batch = to_device(raw_batch, device)
            batch = pad_batch_feature_dims(batch, dims)
            enforce_unimol2_raw_batch(batch, train_cfg, step=step)
            if startup_trace_steps and step <= startup_trace_steps:
                n_atoms = batch["R_atom_mask"].sum(dim=1).detach().cpu().tolist()
                sources = raw_batch.get("mix_source") or raw_batch.get("data_source") or []
                print(
                    f"[rank {rank}] trace step {step}: batch on device "
                    f"raw_frac={_raw_unimol2_available_fraction(batch):.4f} "
                    f"n_atoms_minmax=({min(n_atoms)}, {max(n_atoms)}) "
                    f"sources={list(sources)[:3]}",
                    flush=True,
                )
            condition_dropped = apply_condition_dropout(
                batch,
                raw_batch,
                prob=float(train_cfg.get("condition_dropout_prob", model_cfg.get("condition_dropout_prob", 0.0)) or 0.0),
                source_prefix=str(train_cfg.get("condition_dropout_source_prefix", "enzyme_q15")),
            )
            log_now = step == 1 or step % log_every == 0
            enzyme_pair_grad_after = int(train_cfg.get("require_enzyme_pair_input_grad_after_step", 0) or 0)
            log_enzyme_pair_grad = bool(train_cfg.get("log_enzyme_pair_input_grad", False)) and log_now
            track_enzyme_pair_grad = bool(
                "E_pair_rep" in batch
                and torch.is_floating_point(batch["E_pair_rep"])
                and (log_enzyme_pair_grad or (enzyme_pair_grad_after > 0 and step >= enzyme_pair_grad_after))
            )
            enzyme_pair_input_active = False
            if track_enzyme_pair_grad:
                enzyme_pair_input_active = bool(
                    batch["E_pair_rep"].detach().abs().sum().item() > 0.0
                    and batch.get("E_pocket_mask", torch.zeros((), device=device)).detach().float().sum().item() > 1.0
                )
                batch["E_pair_rep"].requires_grad_(True)
            if ts_discriminator_only:
                amp_context = (
                    torch.autocast(device_type=device.type, dtype=autocast_dtype)
                    if autocast_enabled
                    else nullcontext()
                )
                with amp_context:
                    if startup_trace_steps and step <= startup_trace_steps:
                        print(f"[rank {rank}] trace step {step}: feasibility forward start", flush=True)
                    out = train_model(batch, task="ts_feasibility")
                    out = _fill_ts_discriminator_only_out_metrics(out, batch)
                    if startup_trace_steps and step <= startup_trace_steps:
                        print(f"[rank {rank}] trace step {step}: feasibility forward done", flush=True)
                    train_losses = compute_ts_discriminator_losses(
                        out,
                        batch,
                        pair_loss_cfg,
                        distance_scale=float(data_cfg.get("distance_scale", 10.0)),
                    )
            elif fixed_overfit_noise:
                if fixed_t is None or fixed_noise is None or tuple(fixed_noise.shape) != tuple(batch["D_TS"].shape):
                    fixed_t = torch.full((batch["D_TS"].shape[0],), int(model_cfg.get("timesteps", 1000)) // 2, device=device, dtype=torch.long)
                    from zympro.models.symmetry import sample_symmetric_noise

                    fixed_noise = sample_symmetric_noise(tuple(batch["D_TS"].shape), device=device, dtype=batch["D_TS"].dtype)
                amp_context = (
                    torch.autocast(device_type=device.type, dtype=autocast_dtype)
                    if autocast_enabled
                    else nullcontext()
                )
                with amp_context:
                    if startup_trace_steps and step <= startup_trace_steps:
                        print(f"[rank {rank}] trace step {step}: forward start fixed_noise", flush=True)
                    fixed_mode_generator = None
                    if bool(getattr(model, "use_reaction_mode_diffusion", False)):
                        fixed_mode_generator = torch.Generator(device=device)
                        fixed_mode_generator.manual_seed(
                            int(train_cfg.get("fixed_overfit_mode_seed", seed + rank * 1009))
                        )
                    out = train_model(
                        batch,
                        t=fixed_t,
                        noise=fixed_noise,
                        **(
                            {"reaction_mode_generator": fixed_mode_generator}
                            if fixed_mode_generator is not None
                            else {}
                        ),
                    )
                    if startup_trace_steps and step <= startup_trace_steps:
                        print(f"[rank {rank}] trace step {step}: forward done fixed_noise", flush=True)
                    train_losses = compute_ts_training_losses(
                        out,
                        batch,
                        pair_loss_cfg,
                        distance_scale=float(data_cfg.get("distance_scale", 10.0)),
                        rec_weight=rec_weight,
                    )
            else:
                amp_context = (
                    torch.autocast(device_type=device.type, dtype=autocast_dtype)
                    if autocast_enabled
                    else nullcontext()
                )
                with amp_context:
                    if startup_trace_steps and step <= startup_trace_steps:
                        print(f"[rank {rank}] trace step {step}: forward start", flush=True)
                    out = train_model(batch)
                    if startup_trace_steps and step <= startup_trace_steps:
                        print(f"[rank {rank}] trace step {step}: forward done", flush=True)
                    train_losses = compute_ts_training_losses(
                        out,
                        batch,
                        pair_loss_cfg,
                        distance_scale=float(data_cfg.get("distance_scale", 10.0)),
                        rec_weight=rec_weight,
                    )
            loss = train_losses["loss"]
            if (
                distributed
                and bool(pair_loss_cfg.get("ts_contrastive_global_pair_count", False))
                and not bool(pair_loss_cfg.get("ts_contrastive_gather_across_ranks", False))
                and "ts_contrastive_pair_count" in train_losses
            ):
                global_pair_count = train_losses["ts_contrastive_pair_count"].detach().clone()
                dist.all_reduce(global_pair_count, op=dist.ReduceOp.SUM)
                train_losses["ts_contrastive_pair_count"] = global_pair_count
                target_pairs = float(pair_loss_cfg.get("ts_contrastive_pairs_per_step_target", 0) or 0)
                if "ts_contrastive_pair_target_met" in train_losses:
                    if global_pair_count.is_cuda:
                        train_losses["ts_contrastive_pair_target_met"] = global_pair_count.detach()
                    else:
                        train_losses["ts_contrastive_pair_target_met"] = global_pair_count.new_tensor(
                            1.0 if target_pairs <= 0.0 or float(global_pair_count.detach().cpu()) >= target_pairs else 0.0
                        )
            force_use = zero_force_use_loss(
                model,
                enabled=bool(train_cfg.get("ddp_force_use_all_trainable_params", False)),
            )
            if force_use is not None:
                loss = loss + force_use
            if startup_trace_steps and step <= startup_trace_steps:
                print(f"[rank {rank}] trace step {step}: loss ready", flush=True)
            opt.zero_grad(set_to_none=True)
            reaction_geometry_probe_row: dict[str, float] = {}
            base_for_reaction = model.module if hasattr(model, "module") else model
            static_reaction_enabled = bool(
                getattr(base_for_reaction, "use_static_reaction_latent", False)
            )
            reaction_geometry_grad_after = int(
                train_cfg.get(
                    "require_reaction_geometry_nonzero_grad_after_step",
                    0,
                )
                or 0
            )
            need_reaction_geometry_probe = bool(
                static_reaction_enabled
                and not reaction_geometry_grad_verified
                and reaction_geometry_grad_after > 0
                and step >= reaction_geometry_grad_after
            )
            log_reaction_geometry_probe = bool(
                static_reaction_enabled
                and train_cfg.get(
                    "log_static_reaction_latent_grad_metrics",
                    False,
                )
                and log_now
            )
            if (
                need_reaction_geometry_probe
                or log_reaction_geometry_probe
            ):
                reaction_geometry_probe_row = (
                    static_reaction_geometry_gradient_probe(
                        train_model,
                        out,
                        train_losses,
                        lambda_bond_aux=float(
                            pair_loss_cfg.get(
                                "lambda_one_shot_bond_ce",
                                0.0,
                            )
                            or 0.0
                        ),
                        loss_cfg=pair_loss_cfg,
                    )
                )
                reaction_geometry_grad_norm = reaction_geometry_probe_row[
                    "geometry_gradient_at_reaction_attention_output_norm"
                ]
                if need_reaction_geometry_probe:
                    minimum_geometry_grad = float(
                        train_cfg.get(
                            "require_reaction_geometry_grad_min_norm",
                            0.0,
                        )
                    )
                    if reaction_geometry_grad_norm <= minimum_geometry_grad:
                        raise RuntimeError(
                            "geometry loss has zero/null gradient at the "
                            "ReactionAttention output after the reaction gates "
                            f"should be open: step={step} "
                            f"metrics={reaction_geometry_probe_row}"
                        )
                    reaction_geometry_grad_verified = True
            corrector_geometry_probe_row: dict[str, float] = {}
            base_for_corrector_probe = (
                model.module if hasattr(model, "module") else model
            )
            path_corrector_probe_enabled = bool(
                getattr(
                    base_for_corrector_probe,
                    "use_path_barrier_corrector",
                    False,
                )
            )
            corrector_geometry_grad_after = int(
                train_cfg.get(
                    "require_path_corrector_geometry_nonzero_grad_after_step",
                    0,
                )
                or 0
            )
            need_corrector_geometry_probe = bool(
                path_corrector_probe_enabled
                and not corrector_geometry_grad_verified
                and corrector_geometry_grad_after > 0
                and step >= corrector_geometry_grad_after
            )
            corrector_gate_for_probe = out.get("path_corrector_gate_abs_mean")
            corrector_gate_open_for_probe = bool(
                torch.is_tensor(corrector_gate_for_probe)
                and float(
                    corrector_gate_for_probe.detach().float().cpu()
                )
                > 0.0
            )
            log_corrector_geometry_probe = bool(
                path_corrector_probe_enabled
                and corrector_gate_open_for_probe
                and train_cfg.get(
                    "log_path_corrector_geometry_grad_metrics",
                    False,
                )
                and log_now
            )
            if need_corrector_geometry_probe and not corrector_gate_open_for_probe:
                raise RuntimeError(
                    "path corrector geometry-gradient probe was requested "
                    f"before its bounded gate opened: step={step}"
                )
            if need_corrector_geometry_probe or log_corrector_geometry_probe:
                corrector_geometry_probe_row = (
                    path_corrector_geometry_gradient_probe(
                        train_model,
                        out,
                        train_losses,
                        pair_loss_cfg,
                    )
                )
                if need_corrector_geometry_probe:
                    minimum_corrector_geometry_grad = float(
                        train_cfg.get(
                            "require_path_corrector_geometry_grad_min_norm",
                            0.0,
                        )
                    )
                    raw_norm = corrector_geometry_probe_row[
                        "geometry_gradient_at_path_corrector_raw_norm"
                    ]
                    gate_norm = corrector_geometry_probe_row[
                        "geometry_gradient_at_path_corrector_gate_norm"
                    ]
                    if (
                        raw_norm <= minimum_corrector_geometry_grad
                        or gate_norm <= minimum_corrector_geometry_grad
                    ):
                        raise RuntimeError(
                            "geometry-only loss has zero/null gradient at the "
                            "opened path corrector raw field or gate: "
                            f"step={step} metrics={corrector_geometry_probe_row}"
                        )
                    corrector_geometry_grad_verified = True
            if startup_trace_steps and step <= startup_trace_steps:
                print(f"[rank {rank}] trace step {step}: backward start", flush=True)
            loss.backward()
            if startup_trace_steps and step <= startup_trace_steps:
                print(f"[rank {rank}] trace step {step}: backward done", flush=True)
            corrector_grad_row: dict[str, float] = {}
            base_for_corrector = (
                model.module if hasattr(model, "module") else model
            )
            path_corrector_enabled = bool(
                getattr(base_for_corrector, "use_path_barrier_corrector", False)
            )
            corrector_warmup_steps = int(
                train_cfg.get("path_corrector_module_warmup_steps", 0) or 0
            )
            corrector_warmup_active = bool(
                path_corrector_enabled and step <= corrector_warmup_steps
            )
            log_corrector_grad = bool(
                path_corrector_enabled
                and train_cfg.get("log_path_corrector_grad_metrics", True)
                and log_now
            )
            require_corrector_core_after = int(
                train_cfg.get(
                    "require_path_corrector_core_nonzero_grad_after_step",
                    0,
                )
                or 0
            )
            require_corrector_gate_after = int(
                train_cfg.get(
                    "require_path_corrector_gate_nonzero_grad_after_step",
                    0,
                )
                or 0
            )
            corrector_supervision_fraction_value = train_losses.get(
                "path_corrector_supervision_fraction"
            )
            corrector_supervision_present = bool(
                torch.is_tensor(corrector_supervision_fraction_value)
                and float(
                    corrector_supervision_fraction_value.detach().float().cpu()
                )
                > 0.0
            )
            corrector_gate_abs_value = out.get("path_corrector_gate_abs_mean")
            corrector_gate_active = bool(
                torch.is_tensor(corrector_gate_abs_value)
                and float(corrector_gate_abs_value.detach().float().cpu()) > 0.0
            )
            require_corrector_core_now = bool(
                require_corrector_core_after > 0
                and step >= require_corrector_core_after
                and (
                    corrector_supervision_present
                    or corrector_gate_active
                )
            )
            require_corrector_gate_now = bool(
                require_corrector_gate_after > 0
                and step >= require_corrector_gate_after
            )
            need_corrector_grad = bool(
                path_corrector_enabled
                and (require_corrector_core_now or require_corrector_gate_now)
            )
            if log_corrector_grad or need_corrector_grad:
                corrector_grad_row = path_corrector_grad_metrics(model)
                minimum_corrector_grad = float(
                    train_cfg.get("require_path_corrector_grad_min_norm", 0.0)
                )
                if (
                    require_corrector_core_now
                    and corrector_grad_row["path_corrector_core_grad_norm"]
                    <= minimum_corrector_grad
                ):
                    raise RuntimeError(
                        "path corrector core received zero/null gradient: "
                        f"step={step} metrics={corrector_grad_row}"
                    )
                if (
                    require_corrector_gate_now
                    and corrector_grad_row[
                        "path_corrector_time_gate_grad_norm"
                    ]
                    <= minimum_corrector_grad
                ):
                    raise RuntimeError(
                        "path corrector gate received zero/null geometry gradient: "
                        f"step={step} metrics={corrector_grad_row}"
                    )
            axial_grad_row: dict[str, float] = {}
            require_axial = bool(train_cfg.get("require_axial_cross_pair", False))
            axial_grad_after = int(train_cfg.get("require_axial_cross_pair_nonzero_grad_after_step", 0) or 0)
            need_axial_grad = bool(require_axial and axial_grad_after > 0 and step >= axial_grad_after)
            log_axial_grad = bool(train_cfg.get("log_axial_cross_pair_grad_metrics", False)) and log_now
            if log_axial_grad or need_axial_grad:
                axial_grad_row = axial_cross_pair_grad_metrics(model)
                if need_axial_grad and axial_grad_row["cross_pair_axial_grad_norm"] <= float(
                    train_cfg.get("require_axial_cross_pair_grad_min_norm", 0.0)
                ):
                    raise RuntimeError(
                        "Axial cross-pair parameters received zero/null gradient after backward: "
                        f"step={step} metrics={axial_grad_row}"
                    )
                axial_state = axial_cross_pair_metrics(model)
                residual_memory = bool(
                    getattr(
                        getattr(
                            model.module if hasattr(model, "module") else model,
                            "memory",
                            None,
                        ),
                        "axial_residual_builder",
                        None,
                    )
                    is not None
                )
                padding_metric = (
                    "axial_residual_padding_abs_max"
                    if residual_memory
                    else "cross_pair_padding_abs_max"
                )
                padding_tolerance_key = (
                    "axial_residual_padding_zero_tolerance"
                    if residual_memory
                    else "cross_pair_padding_zero_tolerance"
                )
                padding_tolerance = float(
                    train_cfg.get(
                        padding_tolerance_key,
                        train_cfg.get("cross_pair_padding_zero_tolerance", 0.0),
                    )
                )
                transpose_tolerance = float(train_cfg.get("cross_pair_transpose_tolerance", 0.0))
                if axial_state[padding_metric] > padding_tolerance:
                    raise RuntimeError(
                        f"Axial cross-pair padding contract {padding_metric} is nonzero: "
                        f"step={step} metrics={axial_state}"
                    )
                if axial_state["cross_pair_transpose_max_error"] > transpose_tolerance:
                    raise RuntimeError(
                        "B_ER0 is not the exact transpose of B_RE0: "
                        f"step={step} metrics={axial_state}"
                    )
            bond_grad_row: dict[str, float] = {}
            one_shot_bond_enabled = bool(
                getattr(model, "use_one_shot_bond_attention", False)
                or getattr(model, "use_static_reaction_latent", False)
            )
            bond_grad_after = int(
                train_cfg.get(
                    "require_one_shot_bond_nonzero_grad_after_step",
                    0,
                )
                or 0
            )
            need_bond_grad = bool(
                one_shot_bond_enabled
                and bond_grad_after > 0
                and step >= bond_grad_after
            )
            log_bond_grad = bool(
                train_cfg.get("log_one_shot_bond_grad_metrics", False)
                or train_cfg.get(
                    "log_static_reaction_latent_grad_metrics",
                    False,
                )
            ) and log_now
            if log_bond_grad or need_bond_grad:
                bond_grad_row = one_shot_bond_grad_metrics(model)
                if (
                    need_bond_grad
                    and bond_grad_row["one_shot_bond_head_grad_norm"]
                    <= float(
                        train_cfg.get(
                            "require_one_shot_bond_grad_min_norm",
                            0.0,
                        )
                    )
                ):
                    raise RuntimeError(
                        "one-shot bond head received zero/null gradient after "
                        f"backward: step={step} metrics={bond_grad_row}"
                    )
                if static_reaction_enabled:
                    reaction_attention_grad_after = int(
                        train_cfg.get(
                            "require_reaction_attention_nonzero_grad_after_step",
                            0,
                        )
                        or 0
                    )
                    if (
                        reaction_attention_grad_after > 0
                        and step >= reaction_attention_grad_after
                    ):
                        minimum_reaction_attention_grad = float(
                            train_cfg.get(
                                "require_reaction_attention_grad_min_norm",
                                0.0,
                            )
                        )
                        if (
                            bond_grad_row["reaction_attention_grad_norm"]
                            <= minimum_reaction_attention_grad
                        ):
                            raise RuntimeError(
                                "ReactionAttention received zero/null total "
                                f"gradient: step={step} metrics={bond_grad_row}"
                            )
                        if (
                            bond_grad_row["one_shot_bond_head_grad_norm"]
                            <= minimum_reaction_attention_grad
                        ):
                            raise RuntimeError(
                                "clean BondHead received zero/null gradient: "
                                f"step={step} metrics={bond_grad_row}"
                            )
                        if (
                            step == reaction_attention_grad_after
                            and bond_grad_row[
                                "reaction_latent_gamma_grad_norm"
                            ]
                            <= minimum_reaction_attention_grad
                        ):
                            raise RuntimeError(
                                "initial reaction gates received zero/null "
                                f"geometry gradient: step={step} "
                                f"metrics={bond_grad_row}"
                            )
                    reaction_geo_projection_grad_after = int(
                        train_cfg.get(
                            "require_reaction_geo_projection_nonzero_grad_after_step",
                            reaction_geometry_grad_after,
                        )
                        or 0
                    )
                    if (
                        reaction_geo_projection_grad_after > 0
                        and step >= reaction_geo_projection_grad_after
                        and bond_grad_row[
                            "reaction_latent_geo_projection_grad_norm"
                        ]
                        <= float(
                            train_cfg.get(
                                "require_reaction_geometry_grad_min_norm",
                                0.0,
                            )
                        )
                    ):
                        raise RuntimeError(
                            "opened reaction gates did not pass geometry "
                            "gradient into GeoProjection: "
                            f"step={step} metrics={bond_grad_row}"
                        )
                    if (
                        bond_grad_row["direct_geometry_backbone_grad_norm"]
                        <= 0.0
                    ):
                        raise RuntimeError(
                            "direct geometry denoiser branch has zero/null "
                            f"gradient: step={step} metrics={bond_grad_row}"
                        )
            enzyme_pair_grad_row: dict[str, float] = {}
            if track_enzyme_pair_grad:
                e_pair_grad = batch["E_pair_rep"].grad
                grad_norm = float(e_pair_grad.detach().float().norm().cpu()) if e_pair_grad is not None else 0.0
                grad_abs_mean = float(e_pair_grad.detach().float().abs().mean().cpu()) if e_pair_grad is not None else 0.0
                enzyme_pair_grad_row = {
                    "enzyme_pair_input_active": float(enzyme_pair_input_active),
                    "enzyme_pair_input_grad_norm": grad_norm,
                    "enzyme_pair_input_grad_abs_mean": grad_abs_mean,
                    "enzyme_pair_input_grad_is_null": float(e_pair_grad is None),
                }
                if enzyme_pair_input_active and enzyme_pair_grad_after > 0 and step >= enzyme_pair_grad_after and grad_norm <= float(
                    train_cfg.get("require_enzyme_pair_input_grad_min_norm", 0.0)
                ):
                    raise RuntimeError(
                        "E_pair_rep gradient is zero/null after backward despite "
                        "train.require_enzyme_pair_input_grad_after_step being set: "
                        f"step={step} metrics={enzyme_pair_grad_row}"
                    )
            unimol2_grad_row: dict[str, float] = {}
            require_unimol2 = bool(train_cfg.get("require_trainable_unimol2", False))
            grad_check_after = int(train_cfg.get("require_unimol2_nonzero_grad_after_step", 2) or 0)
            need_unimol2_grad = bool(require_unimol2 and grad_check_after > 0 and step >= grad_check_after)
            log_unimol2_grad = bool(
                train_cfg.get("log_unimol2_grad_metrics", True)
                and log_now
                and (step > 1 or bool(train_cfg.get("log_unimol2_grad_first_step", False)))
            )
            if log_unimol2_grad or need_unimol2_grad:
                if startup_trace_steps and step <= startup_trace_steps:
                    print(f"[rank {rank}] trace step {step}: unimol2 grad metrics start", flush=True)
                unimol2_grad_row = unimol2_grad_metrics(
                    model,
                    max_body_tensors=int(train_cfg.get("unimol2_grad_metric_max_body_tensors", 32)),
                    max_adapter_tensors=int(train_cfg.get("unimol2_grad_metric_max_adapter_tensors", 16)),
                )
                if startup_trace_steps and step <= startup_trace_steps:
                    print(f"[rank {rank}] trace step {step}: unimol2 grad metrics done", flush=True)
                require_unimol2_body = bool(train_cfg.get("require_trainable_unimol2_body", True))
                grad_metric_key = "unimol2_body_grad_norm" if require_unimol2_body else "unimol2_adapter_grad_norm"
                grad_label = "body" if require_unimol2_body else "adapter"
                if need_unimol2_grad and unimol2_grad_row.get(grad_metric_key, 0.0) <= float(
                    train_cfg.get("require_unimol2_grad_min_norm", 0.0)
                ):
                    raise RuntimeError(
                        f"UniMolV2 {grad_label} gradient is zero after backward despite "
                        "train.require_trainable_unimol2=true: "
                        f"step={step} metrics={unimol2_grad_row}"
                    )
            if corrector_warmup_active:
                # Phase 1 of the single combined run trains only the raw
                # product-free corrector.  The zero application gate and every
                # inherited memres/DDPM parameter remain exactly fixed.  The
                # optimizer already owns all parameters, so joint training can
                # begin at the next step without rebuilding optimizer state.
                for parameter_name, parameter in base_for_corrector.named_parameters():
                    if not parameter_name.startswith("path_corrector."):
                        parameter.grad = None
            separate_corrector_clip = bool(
                train_cfg.get("path_corrector_separate_grad_clip", False)
            )
            corrector_gate_grad_clip = float(
                train_cfg.get("path_corrector_gate_grad_clip", 0.0) or 0.0
            )
            corrector_core_grad_clip = float(
                train_cfg.get("path_corrector_core_grad_clip", 0.0) or 0.0
            )
            corrector_time_gate = getattr(
                base_for_corrector,
                "path_corrector_time_gate",
                None,
            )
            corrector_core = getattr(
                base_for_corrector,
                "path_corrector",
                None,
            )
            if (
                separate_corrector_clip
                and corrector_core_grad_clip > 0.0
                and corrector_core is not None
            ):
                torch.nn.utils.clip_grad_norm_(
                    corrector_core.parameters(),
                    corrector_core_grad_clip,
                )
            if corrector_gate_grad_clip > 0.0 and corrector_time_gate is not None:
                torch.nn.utils.clip_grad_norm_(
                    corrector_time_gate.parameters(),
                    corrector_gate_grad_clip,
                )
            grad_clip = float(train_cfg.get("grad_clip", 1.0))
            if grad_clip > 0.0:
                if startup_trace_steps and step <= startup_trace_steps:
                    print(f"[rank {rank}] trace step {step}: grad clip start", flush=True)
                if separate_corrector_clip:
                    base_parameters = [
                        parameter
                        for name, parameter in base_for_corrector.named_parameters()
                        if not name.startswith(
                            ("path_corrector.", "path_corrector_time_gate.")
                        )
                    ]
                    torch.nn.utils.clip_grad_norm_(base_parameters, grad_clip)
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                if startup_trace_steps and step <= startup_trace_steps:
                    print(f"[rank {rank}] trace step {step}: grad clip done", flush=True)
            if distributed and bool(train_cfg.get("ddp_barrier_before_optimizer_step", False)):
                if startup_trace_steps and step <= startup_trace_steps:
                    print(f"[rank {rank}] trace step {step}: optimizer barrier start", flush=True)
                distributed_barrier()
                if startup_trace_steps and step <= startup_trace_steps:
                    print(f"[rank {rank}] trace step {step}: optimizer barrier done", flush=True)
            if startup_trace_steps and step <= startup_trace_steps:
                print(f"[rank {rank}] trace step {step}: optimizer step start", flush=True)
            if initial_eval_only:
                if startup_trace_steps and step <= startup_trace_steps:
                    print(f"[rank {rank}] trace step {step}: optimizer step skipped for initial evaluation", flush=True)
            elif startup_trace_steps and step <= startup_trace_steps and isinstance(opt, CompositeOptimizer):
                for opt_index, sub_opt in enumerate(opt.optimizers):
                    sub_names = [str(group.get("name", f"group{group_index}")) for group_index, group in enumerate(sub_opt.param_groups)]
                    print(
                        f"[rank {rank}] trace step {step}: optimizer substep {opt_index} start names={sub_names}",
                        flush=True,
                    )
                    sub_opt.step()
                    print(f"[rank {rank}] trace step {step}: optimizer substep {opt_index} done", flush=True)
            else:
                opt.step()
            if startup_trace_steps and step <= startup_trace_steps:
                print(f"[rank {rank}] trace step {step}: optimizer step done", flush=True)
            if ema is not None and step >= ema_start_step and not initial_eval_only:
                ema.update(model)
            if log_now:
                row = {
                    "step": step,
                    "epoch": epoch,
                    "loss": float(loss.detach().cpu()),
                    "loss_ts_ddpm": float(train_losses["loss_ts_ddpm"].detach().cpu()),
                    "loss_ts_rec": float(train_losses["loss_ts_rec"].detach().cpu()),
                    "loss_ts_rec_cutoff": float(train_losses["loss_ts_rec_cutoff"].detach().cpu()),
                    "loss_rc_bce": float(train_losses["loss_rc_bce"].detach().cpu()),
                    "loss_ts_ddpm_unweighted": float(out["loss_ts_ddpm"].detach().cpu()),
                    "loss_ts_rec_mse_unweighted": float(out["loss_ts_rec"].detach().cpu()),
                    "ts_d_mae": float(out["ts_d_mae"].detach().cpu()),
                    "ts_d_rmse": float(out["ts_d_rmse"].detach().cpu()),
                    "ts_d_mae_A": float(out["ts_d_mae"].detach().cpu()) * float(data_cfg.get("distance_scale", 10.0)),
                    "ts_d_rmse_A": float(out["ts_d_rmse"].detach().cpu()) * float(data_cfg.get("distance_scale", 10.0)),
                    "pair_weight_mean": float(train_losses["pair_weight_mean"].detach().cpu()),
                    "pair_weight_max": float(train_losses["pair_weight_max"].detach().cpu()),
                    "rc_acc": float(train_losses["rc_acc"].detach().cpu()),
                    "rc_positive_rate": float(train_losses["rc_positive_rate"].detach().cpu()),
                    "cutoff_pair_count": float(train_losses["cutoff_pair_count"].detach().cpu()),
                    "symmetry_error": float(out["symmetry_error"].detach().cpu()),
                    "lr": lr_now,
                    "split": "train",
                    "elapsed_sec": round(time.time() - started, 3),
                    "rank": rank,
                    "world_size": world_size,
                    "initial_eval_only": float(initial_eval_only),
                    "unimol2_raw_available_frac": _raw_unimol2_available_fraction(batch),
                    **unimol2_grad_row,
                    **enzyme_pair_grad_row,
                    **axial_grad_row,
                    **bond_grad_row,
                    **corrector_grad_row,
                    **corrector_geometry_probe_row,
                    **reaction_geometry_probe_row,
                    **axial_cross_pair_metrics(model),
                    **ts_gate_metrics(model),
                    **static_reaction_forward_metrics(model, out),
                }
                row.update(
                    collect_optional_tensor_metrics(
                        out,
                        (
                            "gamma_bond",
                            "bond_guidance_raw_norm",
                            "bond_guidance_norm",
                            "geometry_pair_state_norm",
                            "bond_guidance_geometry_ratio",
                            "one_shot_bond_forward_count",
                            "reaction_attention_forward_count",
                            "bond_diffusion_nfe",
                            "path_corrector_gamma",
                            "path_corrector_gate_mean",
                            "path_corrector_gate_abs_mean",
                            "path_corrector_raw_rms",
                            "path_corrector_clamped_rms",
                            "path_corrector_trust_scale_mean",
                            "path_corrector_applied_rms_A",
                            "path_corrector_energy_profile_gamma",
                            "path_corrector_energy_profile_signal",
                            "path_corrector_energy_profile_scale",
                            "path_corrector_tangent_direction",
                            "path_corrector_tangent_step",
                            "path_corrector_supervised_forward_count",
                            "path_corrector_nfe",
                        ),
                    )
                )
                row.update(
                    collect_optional_tensor_metrics(
                        out,
                        TS_FEASIBILITY_BRANCH_METRIC_KEYS,
                    )
                )
                row["path_corrector_module_warmup_active"] = float(
                    corrector_warmup_active
                )
                if condition_dropped:
                    row["condition_dropout_count"] = int(condition_dropped)
                for metric_key in TRAIN_WANDB_KEYS:
                    if metric_key in row or metric_key == "lr":
                        continue
                    if metric_key in train_losses:
                        row[metric_key] = float(train_losses[metric_key].detach().cpu())
                if rank == 0:
                    append_event(events_path, row)
                    if wandb_run is not None:
                        payload = add_train_wandb_aliases({"step": int(row["step"])}, row)
                        wandb_run.log(payload)
                    print(json.dumps(row, sort_keys=True), flush=True)
            if rank == 0 and save_every and step % save_every == 0:
                raw_ema_checkpoint_contract = (
                    verify_raw_ema_bitwise_contract(
                        model,
                        ema,
                        exact_copy_prefixes=ema_exact_copy_prefixes,
                        frozen_prefixes=frozen_hash_prefixes,
                        expected_frozen_hash=frozen_hash_before,
                        context=f"periodic_checkpoint_step{step}",
                    )
                    if require_raw_ema_bitwise
                    else None
                )
                torch.save(
                    {
                        **checkpoint_provenance,
                        "model": checkpoint_model_state(model, None, use_ema=False),
                        "optimizer": opt.state_dict(),
                        "ema_model": ema.state_dict() if ema is not None else None,
                        "step": step,
                        "config": cfg,
                        "dims": dims,
                        "frozen_prefix_hash_contract": frozen_checkpoint_contract,
                        "raw_ema_bitwise_contract": raw_ema_checkpoint_contract,
                        "best_metric": best_metric,
                        "best_step": best_step,
                        "checkpoint_metric": checkpoint_metric,
                        "checkpoint_mode": checkpoint_mode,
                        "checkpoint_secondary_metric": checkpoint_secondary_metric,
                        "best_secondary_metric": best_secondary_metric,
                        "checkpoint_gate_metric": checkpoint_gate_metric,
                        "checkpoint_gate_mode": checkpoint_gate_mode,
                        "checkpoint_gate_threshold": checkpoint_gate_threshold,
                        "checkpoint_gate_value": checkpoint_gate_value,
                        "checkpoint_gate_passed": checkpoint_gate_passed,
                        "early_stop_best_metric": early_stop_best_metric,
                        "best_auc": best_auc,
                        "best_auc_step": best_auc_step,
                        "bad_evals": bad_evals,
                        "metric_history": metric_history,
                        "lr_multiplier": lr_multiplier,
                        "lr_plateau_best": lr_plateau_best,
                        "lr_plateau_bad": lr_plateau_bad,
                    },
                    out_dir / f"checkpoint_step{step:08d}.pt",
                )
                prune_checkpoints(
                    out_dir,
                    keep_checkpoints,
                    protected_names=(
                        tuple(explicit_recovery_contract["protected_checkpoint_names"])
                        if explicit_recovery_contract is not None
                        else ()
                    ),
                )
            should_stop = False
            eval_at_step1 = bool(train_cfg.get("eval_at_step1", False))
            skip_final_eval = bool(train_cfg.get("skip_final_eval", False))
            eval_due_step1 = bool(eval_at_step1 and step == 1)
            eval_due_periodic = bool(eval_every and step % eval_every == 0)
            eval_due_final = bool(
                eval_every and step_limit_reached(step, max_steps) and not skip_final_eval
            )
            if eval_every and (eval_due_step1 or eval_due_periodic or eval_due_final):
                if hasattr(val_eval_dataset, "set_epoch"):
                    val_eval_dataset.set_epoch(0)  # type: ignore[attr-defined]
                if val_sampler is not None:
                    val_sampler.set_epoch(0)
                eval_with_ema = ema is not None and ema_eval and step >= ema_start_step
                if eval_with_ema:
                    ema.apply_to(model)
                val_metrics = evaluate(
                    train_model,
                    val_loader,
                    device,
                    rec_weight=rec_weight,
                    pair_loss_cfg=pair_loss_cfg,
                    distance_scale=float(data_cfg.get("distance_scale", 10.0)),
                    eval_timesteps=eval_timesteps,
                    max_batches=eval_max_batches,
                    distributed=distributed,
                    rank=rank,
                    seed=int(train_cfg.get("eval_seed", seed)),
                    feature_dims=dims,
                )
                infer_metrics: dict[str, float] = {}
                if (
                    inference_eval_enabled
                    and inference_eval_every
                    and (
                        (eval_at_step1 and step == 1)
                        or step % inference_eval_every == 0
                        or step_limit_reached(step, max_steps)
                    )
                    and (not distributed or inference_eval_distributed or rank == 0)
                ):
                    if inference_val_sampler is not None:
                        inference_val_sampler.set_epoch(0)
                    infer_metrics = evaluate_inference(
                        train_model,
                        inference_val_loader,
                        device,
                        data_cfg=data_cfg,
                        distance_scale=float(data_cfg.get("distance_scale", 10.0)),
                        max_examples=inference_eval_max_examples,
                        ddim_steps=inference_eval_ddim_steps,
                        num_candidates=inference_eval_num_candidates,
                        seed=int(train_cfg.get("inference_eval_seed", train_cfg.get("eval_seed", seed))),
                        initial_noise_scale=float(train_cfg["inference_eval_initial_noise_scale"])
                        if "inference_eval_initial_noise_scale" in train_cfg
                        else None,
                        flow_steps=inference_eval_flow_steps,
                        flow_solver=inference_eval_flow_solver,
                        distance_projection=str(train_cfg.get("inference_eval_distance_projection", "none")),
                        projection_blend=float(train_cfg.get("inference_eval_projection_blend", 1.0)),
                        coord_recovery=str(train_cfg.get("inference_eval_coord_recovery", "mds")),
                        refine_steps=int(train_cfg.get("inference_eval_refine_steps", 150)),
                        refine_lr=float(train_cfg.get("inference_eval_refine_lr", 0.03)),
                        selector=str(train_cfg.get("inference_eval_selector", "geometry")),
                        selector_geometry_weight=float(train_cfg.get("inference_eval_selector_geometry_weight", 1.0)),
                        selector_confidence_weight=float(train_cfg.get("inference_eval_selector_confidence_weight", 1.0)),
                        selector_quality_weight=float(train_cfg.get("inference_eval_selector_quality_weight", 0.0)),
                        selector_quality_flatness_epsilon=float(
                            train_cfg.get("inference_eval_selector_quality_flatness_epsilon", 0.0)
                        ),
                        negative_feasibility_gate=bool(train_cfg.get("inference_eval_negative_feasibility_gate", False)),
                        negative_feasibility_gate_mode=str(
                            train_cfg.get("inference_eval_negative_feasibility_gate_mode", "force_copy")
                        ),
                        feasibility_gate_threshold=float(
                            train_cfg.get("inference_eval_feasibility_gate_threshold", 0.0) or 0.0
                        ),
                        score_candidates=bool(train_cfg.get("inference_eval_score_candidates", False)),
                        score_timesteps=train_cfg.get("inference_eval_score_timesteps", None),
                        score_repeats=int(train_cfg.get("inference_eval_score_repeats", 2)),
                        score_aggregation=str(train_cfg.get("inference_eval_score_aggregation", "mean")),
                        score_temperature=float(train_cfg.get("inference_eval_score_temperature", 1.0)),
                        score_rec_weight=float(train_cfg.get("inference_eval_score_rec_weight", 1.0)),
                        score_delta_weight=float(train_cfg.get("inference_eval_score_delta_weight", 1.0)),
                        score_lddt_weight=float(train_cfg.get("inference_eval_score_lddt_weight", 1.0)),
                        score_ddpm_weight=float(train_cfg.get("inference_eval_score_ddpm_weight", 0.05)),
                        score_quality_weight=float(train_cfg.get("inference_eval_score_quality_weight", 0.0)),
                        score_lddt_cutoff_A=float(train_cfg.get("inference_eval_score_lddt_cutoff_A", 15.0)),
                        ts_cluster_threshold_A=float(train_cfg.get("inference_eval_ts_cluster_threshold_A", 0.75)),
                        distributed=bool(distributed and inference_eval_distributed),
                        rank=rank,
                        feature_dims=dims,
                    )
                if eval_with_ema and ema is not None:
                    ema.restore(model)
                set_training_mode_with_frozen_eval(train_model, frozen_eval_module_prefixes)
                if rank == 0:
                    row = {
                        "step": step,
                        "epoch": epoch,
                        "split": "val",
                        "elapsed_sec": round(time.time() - started, 3),
                        "rank": rank,
                        "world_size": world_size,
                        **{f"val/{k}": v for k, v in val_metrics.items()},
                        **{f"val/{k}": v for k, v in infer_metrics.items()},
                        "val/eval_with_ema": bool(eval_with_ema),
                    }
                    metric_raw = metric_value(
                        row,
                        early_stop_metric,
                        required=early_stop_metric_required,
                        fallback_key="val/loss",
                    )
                    checkpoint_metric_raw = metric_value(
                        row,
                        checkpoint_metric,
                        required=checkpoint_metric_required,
                        fallback_key="val/loss",
                    )
                    checkpoint_secondary_raw_value = (
                        metric_value(
                            row,
                            checkpoint_secondary_metric,
                            required=True,
                        )
                        if checkpoint_secondary_metric
                        else None
                    )
                    checkpoint_gate_value = (
                        metric_value(
                            row,
                            checkpoint_gate_metric,
                            required=True,
                        )
                        if checkpoint_gate_metric is not None
                        else None
                    )
                    checkpoint_gate_passed = (
                        checkpoint_gate_passes(
                            checkpoint_gate_value,
                            mode=checkpoint_gate_mode or "min",
                            threshold=float(checkpoint_gate_threshold),
                        )
                        if checkpoint_gate_value is not None
                        else None
                    )
                    # Legacy discriminator-AUC bookkeeping is genuinely
                    # optional.  Geometry-only runs must neither require it nor
                    # reinterpret a minimized geometry metric as a maximized AUC.
                    auc_raw = optional_metric_value(row, "val/ts_disc_auc")
                    metric_history.append(metric_raw)
                    metric = smoothed_metric(metric_history, early_stop_smoothing_window, early_stop_smoothing_mode)
                    early_stop_improved = metric_improved(
                        metric,
                        early_stop_best_metric,
                        mode=early_stop_mode,
                        min_delta=early_stop_min_delta,
                    )
                    if early_stop_improved:
                        early_stop_best_metric = metric
                        bad_evals = 0
                    else:
                        bad_evals += 1

                    checkpoint_improved = lexicographic_metric_improved(
                        checkpoint_metric_raw,
                        checkpoint_secondary_raw_value,
                        best_metric,
                        best_secondary_metric if checkpoint_secondary_metric else None,
                        primary_mode=checkpoint_mode,
                        primary_min_delta=checkpoint_min_delta,
                        secondary_mode=checkpoint_secondary_mode,
                        secondary_min_delta=checkpoint_secondary_min_delta,
                    )
                    checkpoint_improved = bool(
                        checkpoint_improved and checkpoint_gate_passed is not False
                    )
                    auc_improved = auc_raw is not None and auc_raw > best_auc
                    if checkpoint_improved:
                        best_metric = checkpoint_metric_raw
                        if checkpoint_secondary_raw_value is not None:
                            best_secondary_metric = checkpoint_secondary_raw_value
                        best_step = step
                    if auc_improved:
                        best_auc = auc_raw
                        best_auc_step = step
                    if checkpoint_improved or auc_improved:
                        raw_ema_checkpoint_contract = (
                            verify_raw_ema_bitwise_contract(
                                model,
                                ema,
                                exact_copy_prefixes=ema_exact_copy_prefixes,
                                frozen_prefixes=frozen_hash_prefixes,
                                expected_frozen_hash=frozen_hash_before,
                                context=f"best_checkpoint_step{step}",
                            )
                            if require_raw_ema_bitwise
                            else None
                        )
                        checkpoint_payload = {
                            **checkpoint_provenance,
                            "model": checkpoint_model_state(model, ema, use_ema=ema_save_best),
                            "raw_model": checkpoint_model_state(model, None, use_ema=False) if ema_save_best else None,
                            "optimizer": opt.state_dict(),
                            "ema_model": ema.state_dict() if ema is not None else None,
                            "step": step,
                            "config": cfg,
                            "dims": dims,
                            "frozen_prefix_hash_contract": frozen_checkpoint_contract,
                            "raw_ema_bitwise_contract": raw_ema_checkpoint_contract,
                            "best_metric": best_metric,
                            "best_step": best_step,
                            "checkpoint_metric": checkpoint_metric,
                            "checkpoint_metric_raw": checkpoint_metric_raw,
                            "checkpoint_mode": checkpoint_mode,
                            "checkpoint_min_delta": checkpoint_min_delta,
                            "checkpoint_secondary_metric": checkpoint_secondary_metric,
                            "checkpoint_secondary_metric_raw": checkpoint_secondary_raw_value,
                            "checkpoint_secondary_mode": checkpoint_secondary_mode,
                            "checkpoint_secondary_min_delta": checkpoint_secondary_min_delta,
                            "best_secondary_metric": best_secondary_metric,
                            "checkpoint_gate_metric": checkpoint_gate_metric,
                            "checkpoint_gate_mode": checkpoint_gate_mode,
                            "checkpoint_gate_threshold": checkpoint_gate_threshold,
                            "checkpoint_gate_value": checkpoint_gate_value,
                            "checkpoint_gate_passed": checkpoint_gate_passed,
                            "best_auc": best_auc,
                            "best_auc_step": best_auc_step,
                            "bad_evals": bad_evals,
                            "early_stop_best_metric": early_stop_best_metric,
                            "early_stop_metric": early_stop_metric,
                            "early_stop_metric_raw": metric_raw,
                            "early_stop_smoothing_window": early_stop_smoothing_window,
                            "early_stop_smoothing_mode": early_stop_smoothing_mode,
                            "ema_saved_as_model": bool(ema_save_best and ema is not None),
                            "metric_history": metric_history,
                            "lr_multiplier": lr_multiplier,
                            "lr_plateau_best": lr_plateau_best,
                            "lr_plateau_bad": lr_plateau_bad,
                            "validation_metrics": row,
                        }
                        if checkpoint_improved:
                            torch.save(checkpoint_payload, out_dir / "best.pt")
                        if auc_improved:
                            if checkpoint_improved:
                                shutil.copy2(out_dir / "best.pt", out_dir / "best_auc.pt")
                            else:
                                torch.save(checkpoint_payload, out_dir / "best_auc.pt")
                    lr_reduced = False
                    if lr_plateau_enabled:
                        plateau_value = metric_value(
                            row,
                            lr_plateau_metric,
                            required=bool(train_cfg.get("lr_plateau_metric_required", False)),
                            fallback_key="val/loss",
                        )
                        plateau_improved = (
                            plateau_value > lr_plateau_best + lr_plateau_min_delta
                            if lr_plateau_mode == "max"
                            else plateau_value < lr_plateau_best - lr_plateau_min_delta
                        )
                        if plateau_improved:
                            lr_plateau_best = plateau_value
                            lr_plateau_bad = 0
                        else:
                            lr_plateau_bad += 1
                            if lr_plateau_patience > 0 and lr_plateau_bad >= lr_plateau_patience:
                                min_multiplier = float(train_cfg.get("min_lr", 0.0) or 0.0) / max(
                                    float(train_cfg.get("lr", 1.0)),
                                    1.0e-12,
                                )
                                lr_multiplier = max(min_multiplier, float(lr_multiplier) * lr_plateau_factor)
                                lr_plateau_bad = 0
                                lr_reduced = True
                    row.update(
                        {
                            "best_metric": best_metric,
                            "best_step": best_step,
                            "checkpoint_metric": checkpoint_metric,
                            "checkpoint_metric_raw": checkpoint_metric_raw,
                            "checkpoint_mode": checkpoint_mode,
                            "checkpoint_secondary_metric": checkpoint_secondary_metric,
                            "checkpoint_secondary_metric_raw": checkpoint_secondary_raw_value,
                            "best_secondary_metric": best_secondary_metric,
                            "checkpoint_gate_metric": checkpoint_gate_metric,
                            "checkpoint_gate_mode": checkpoint_gate_mode,
                            "checkpoint_gate_threshold": checkpoint_gate_threshold,
                            "checkpoint_gate_value": checkpoint_gate_value,
                            "checkpoint_gate_passed": checkpoint_gate_passed,
                            "checkpoint_improved": bool(checkpoint_improved),
                            "best_auc": best_auc,
                            "best_auc_step": best_auc_step,
                            "bad_evals": bad_evals,
                            "early_stop_best_metric": early_stop_best_metric,
                            "early_stop_metric": early_stop_metric,
                            "early_stop_metric_raw": metric_raw,
                            "early_stop_metric_smoothed": metric,
                            "early_stop_smoothing_window": early_stop_smoothing_window,
                            "early_stop_improved": bool(early_stop_improved),
                            "improved": bool(checkpoint_improved),
                            "lr_multiplier": lr_multiplier,
                            "lr_plateau_bad": lr_plateau_bad,
                            "lr_plateau_best": lr_plateau_best,
                            "lr_reduced": bool(lr_reduced),
                        }
                    )
                    append_event(events_path, row)
                    (out_dir / "early_stop_state.json").write_text(
                        json.dumps(
                            {
                                "best_metric": best_metric,
                                "best_step": best_step,
                                "checkpoint_metric": checkpoint_metric,
                                "checkpoint_mode": checkpoint_mode,
                                "checkpoint_min_delta": checkpoint_min_delta,
                                "checkpoint_secondary_metric": checkpoint_secondary_metric,
                                "checkpoint_secondary_mode": checkpoint_secondary_mode,
                                "checkpoint_secondary_min_delta": checkpoint_secondary_min_delta,
                                "best_secondary_metric": best_secondary_metric,
                                "checkpoint_gate_metric": checkpoint_gate_metric,
                                "checkpoint_gate_mode": checkpoint_gate_mode,
                                "checkpoint_gate_threshold": checkpoint_gate_threshold,
                                "checkpoint_gate_value": checkpoint_gate_value,
                                "checkpoint_gate_passed": checkpoint_gate_passed,
                                "best_auc": best_auc,
                                "best_auc_step": best_auc_step,
                                "bad_evals": bad_evals,
                                "early_stop_best_metric": early_stop_best_metric,
                                "metric": early_stop_metric,
                                "mode": early_stop_mode,
                                "patience": early_stop_patience,
                                "min_delta": early_stop_min_delta,
                                "last_val_step": step,
                                "last_metric_raw": metric_raw,
                                "last_metric_smoothed": metric,
                                "smoothing_window": early_stop_smoothing_window,
                                "lr_multiplier": lr_multiplier,
                                "lr_plateau_enabled": lr_plateau_enabled,
                                "lr_plateau_metric": lr_plateau_metric,
                                "lr_plateau_mode": lr_plateau_mode,
                                "lr_plateau_patience": lr_plateau_patience,
                                "lr_plateau_bad": lr_plateau_bad,
                                "lr_plateau_best": lr_plateau_best,
                            },
                            indent=2,
                            sort_keys=True,
                        )
                        + "\n",
                        encoding="utf-8",
                    )
                    if wandb_run is not None:
                        wandb_run.log(wandb_core_payload(row, VAL_WANDB_KEYS))
                    print(json.dumps(row, sort_keys=True), flush=True)
                    should_stop = (
                        early_stop_patience > 0
                        and step >= early_stop_min_steps
                        and bad_evals >= early_stop_patience
                    )
                if distributed:
                    lr_mult_tensor = torch.tensor([lr_multiplier], device=device, dtype=torch.float64)
                    dist.broadcast(lr_mult_tensor, src=0)
                    lr_multiplier = float(lr_mult_tensor.item())
                    stop_tensor = torch.tensor([1 if should_stop else 0], device=device, dtype=torch.int64)
                    dist.broadcast(stop_tensor, src=0)
                    should_stop = bool(stop_tensor.item())
                if should_stop:
                    stopped_early = True
                    break
            if step_limit_reached(step, max_steps):
                break
            if args.num_batches and not args.overfit_batch and step >= args.num_batches:
                break
        if stopped_early:
            break
        if args.num_batches and not args.overfit_batch and step >= args.num_batches:
            break
        resume_batch_offset = 0
        epoch += 1
    raw_ema_terminal_contract = (
        verify_raw_ema_bitwise_contract(
            model,
            ema,
            exact_copy_prefixes=ema_exact_copy_prefixes,
            frozen_prefixes=frozen_hash_prefixes,
            expected_frozen_hash=frozen_hash_before,
            context=f"terminal_step{step}",
        )
        if require_raw_ema_bitwise
        else None
    )
    frozen_hash_after_training: str | None = None
    frozen_ema_hash_after_training: str | None = None
    frozen_status_after_training: dict[str, Any] | None = None
    if frozen_hash_prefixes:
        frozen_status_after_training = frozen_prefix_status(
            model,
            frozen_hash_prefixes,
        )
        frozen_hash_after_training = hash_state_prefixes(
            model.state_dict(),
            frozen_hash_prefixes,
        )
        frozen_ema_hash_after_training = (
            hash_state_prefixes(ema.shadow, frozen_hash_prefixes)
            if ema is not None
            else frozen_hash_after_training
        )
        local_unchanged = bool(
            frozen_status_after_training["unchanged"]
            and frozen_hash_before == frozen_hash_after_training
            and frozen_hash_before == frozen_ema_hash_after_training
        )
        if distributed:
            unchanged_tensor = torch.tensor(
                [1 if local_unchanged else 0],
                device=device,
                dtype=torch.int64,
            )
            dist.all_reduce(unchanged_tensor, op=dist.ReduceOp.MIN)
            all_ranks_unchanged = bool(int(unchanged_tensor.item()))
        else:
            all_ranks_unchanged = local_unchanged
        if require_frozen_hash and not all_ranks_unchanged:
            raise RuntimeError(
                "R+E frozen shared state changed in raw or EMA parameters: "
                f"before={frozen_hash_before} raw={frozen_hash_after_training} "
                f"ema={frozen_ema_hash_after_training} "
                f"status={frozen_status_after_training}"
            )
        if rank == 0:
            (out_dir / "frozen_prefix_hashes.json").write_text(
                json.dumps(
                    {
                        "prefixes": list(frozen_hash_prefixes),
                        "source_checkpoint_sha256": train_cfg.get(
                            "frozen_prefix_source_checkpoint_sha256"
                        ),
                        "before": frozen_hash_before,
                        "expected": train_cfg.get(
                            "frozen_prefix_expected_digest"
                        ),
                        "after_training_raw": frozen_hash_after_training,
                        "after_training_ema": frozen_ema_hash_after_training,
                        "raw_unchanged": (
                            frozen_hash_before == frozen_hash_after_training
                        ),
                        "ema_unchanged": (
                            frozen_hash_before
                            == frozen_ema_hash_after_training
                        ),
                        "all_ranks_unchanged": all_ranks_unchanged,
                        "raw_ema_bitwise_contract": raw_ema_terminal_contract,
                        "status_before": frozen_status_before,
                        "status_after_training": frozen_status_after_training,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
    if rank == 0:
        torch.save(
            {
                **checkpoint_provenance,
                "model": checkpoint_model_state(model, None, use_ema=False),
                "optimizer": opt.state_dict(),
                "ema_model": ema.state_dict() if ema is not None else None,
                "step": step,
                "config": cfg,
                "dims": dims,
                "frozen_prefix_hash_contract": frozen_checkpoint_contract,
                "raw_ema_bitwise_contract": raw_ema_terminal_contract,
                "best_metric": best_metric,
                "best_step": best_step,
                "checkpoint_metric": checkpoint_metric,
                "checkpoint_mode": checkpoint_mode,
                "checkpoint_secondary_metric": checkpoint_secondary_metric,
                "best_secondary_metric": best_secondary_metric,
                "checkpoint_gate_metric": checkpoint_gate_metric,
                "checkpoint_gate_mode": checkpoint_gate_mode,
                "checkpoint_gate_threshold": checkpoint_gate_threshold,
                "checkpoint_gate_value": checkpoint_gate_value,
                "checkpoint_gate_passed": checkpoint_gate_passed,
                "early_stop_best_metric": early_stop_best_metric,
                "best_auc": best_auc,
                "best_auc_step": best_auc_step,
                "bad_evals": bad_evals,
                "metric_history": metric_history,
                "stopped_early": stopped_early,
                "lr_multiplier": lr_multiplier,
                "lr_plateau_best": lr_plateau_best,
                "lr_plateau_bad": lr_plateau_bad,
            },
            out_dir / "last.pt",
        )
    if distributed:
        distributed_barrier()
    if not final_test_enabled:
        if rank == 0 and wandb_run is not None:
            wandb_run.finish()
        cleanup_distributed(distributed, barrier=cleanup_barrier)
        return 0
    best_path = out_dir / "best.pt"
    if best_path.exists():
        ckpt = torch.load(best_path, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        best_step = int(ckpt.get("best_step", best_step))
        best_metric = float(ckpt.get("best_metric", best_metric))
    if test_sampler is not None:
        test_sampler.set_epoch(0)
    if hasattr(test_eval_dataset, "set_epoch"):
        test_eval_dataset.set_epoch(0)  # type: ignore[attr-defined]
    test_metrics = evaluate(
        train_model,
        test_loader,
        device,
        rec_weight=rec_weight,
        pair_loss_cfg=pair_loss_cfg,
        distance_scale=float(data_cfg.get("distance_scale", 10.0)),
        eval_timesteps=eval_timesteps,
        max_batches=test_max_batches,
        distributed=distributed,
        rank=rank,
        seed=int(train_cfg.get("eval_seed", seed)) + 12345,
        feature_dims=dims,
    )
    if rank == 0:
        row = {
            "step": step,
            "epoch": epoch,
            "split": "test",
            "elapsed_sec": round(time.time() - started, 3),
            "best_metric": best_metric,
            "best_step": best_step,
            "rank": rank,
            "world_size": world_size,
            **{f"test/{k}": v for k, v in test_metrics.items()},
        }
        append_event(events_path, row)
        (out_dir / "test_metrics.json").write_text(json.dumps(row, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if wandb_run is not None:
            wandb_run.log(wandb_core_payload(row, ("step", "test/loss", "test/ts_d_rmse_A", "test/infer_dist_rmse_A_median", "test/infer_model_minus_reactant_copy")))
            wandb_run.finish()
    cleanup_distributed(distributed, barrier=cleanup_barrier)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
