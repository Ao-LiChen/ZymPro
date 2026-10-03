from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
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
from zympro.training.data import Q15Stage1Dataset, RatioMixedDataset, build_external_q15_dataset, q15_stage1_collate, q15_stage1_group_collate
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
from zympro.training.losses import compute_ts_training_losses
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


def assert_allenzyme_feature_config(
    data_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    dims: dict[str, int] | None = None,
) -> None:
    return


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


def _raw_unimol2_available_fraction(batch: dict[str, torch.Tensor]) -> float:
    raw = batch.get("R_unimol2_raw_available")
    if raw is None:
        return 0.0
    return float(raw.detach().float().mean().cpu())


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
    feasibility_head = None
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
    'step',
    'epoch',
    'val/loss',
    'val/loss_ts_rec',
    'val/loss_delta',
    'val/loss_lddt',
    'val/loss_quality',
    'val/loss_ts_top_tail_hard_negative',
    'val/loss_enzyme_condition_aux',
    'val/loss_ts_inactive_anchor',
    'val/loss_one_shot_bond_ce',
    'val/one_shot_bond_accuracy',
    'val/one_shot_bond_macro_f1',
    'val/one_shot_bond_non_keep_macro_f1',
    'val/one_shot_bond_exact_edit_set_accuracy',
    'val/one_shot_bond_predicted_keep_rate',
    'val/one_shot_bond_true_keep_rate',
    'val/one_shot_bond_predicted_non_keep_count',
    'val/one_shot_bond_true_non_keep_count',
    'val/one_shot_bond_valid_unordered_pair_count',
    'val/one_shot_bond_molecule_count',
    'val/one_shot_bond_forward_count',
    'val/bond_diffusion_nfe',
    'val/one_shot_bond_class/keep/precision',
    'val/one_shot_bond_class/keep/recall',
    'val/one_shot_bond_class/keep/f1',
    'val/one_shot_bond_class/delete/precision',
    'val/one_shot_bond_class/delete/recall',
    'val/one_shot_bond_class/delete/f1',
    'val/one_shot_bond_class/set_single/precision',
    'val/one_shot_bond_class/set_single/recall',
    'val/one_shot_bond_class/set_single/f1',
    'val/one_shot_bond_class/set_double/precision',
    'val/one_shot_bond_class/set_double/recall',
    'val/one_shot_bond_class/set_double/f1',
    'val/one_shot_bond_class/set_triple/precision',
    'val/one_shot_bond_class/set_triple/recall',
    'val/one_shot_bond_class/set_triple/f1',
    'val/one_shot_bond_class/set_aromatic/precision',
    'val/one_shot_bond_class/set_aromatic/recall',
    'val/one_shot_bond_class/set_aromatic/f1',
    'val/enzyme_condition_aux_acc',
    'val/has_enzyme_rate',
    'val/ts_d_rmse_A',
    'val/local_dist_mae_A',
    'val/near_pair_mae_A',
    'val/formed_pair_mae_A',
    'val/broken_pair_mae_A',
    'val/order_pair_mae_A',
    'val/formed_pair_count',
    'val/broken_pair_count',
    'val/order_pair_count',
    'val/reactant_copy_rmse_A',
    'val/model_minus_reactant_copy_rmse_A',
    'val/ts_top_tail_group_count',
    'val/ts_top_tail_pair_acc',
    'val/ts_top_tail_margin_violation_rate',
    'val/ts_top_tail_score_gap',
    'val/inactive_anchor_pair_count',
    'val/inactive_anchor_pred_abs_delta_A',
    'val/inactive_anchor_true_abs_delta_A',
    'val/ts_diffusion_positive_only_used',
    'val/ts_diffusion_positive_fraction',
    'val/ts_diffusion_pair_count',
    'val/ts_total_pair_count',
    'val/ts_disc_auc',
    'val/ts_disc_aupr',
    'val/ts_disc_bedroc85',
    'val/ts_disc_bedroc20',
    'val/ts_disc_ef0_05',
    'val/ts_disc_ef0_10',
    'val/ts_disc_pareto_score',
    'val/ts_disc_top_enrichment_score',
    'val/ts_disc_top_tail_pair_acc',
    'val/ts_disc_top_tail_margin_violation_rate',
    'val/ts_disc_top_tail_score_gap',
    'val/ts_disc_reference_metrics_met',
    'val/ts_disc_reference_metrics_total',
    'val/ts_disc_reference_min_ratio',
    'val/ts_disc_reference_dominance_score',
    'val/infer_generated_examples',
    'val/infer_geometry_scored_examples',
    'val/infer_nfe_per_candidate',
    'val/ts_disc_rank_acc',
    'val/ts_disc_group_mrr',
    'val/ts_disc_group_hits_at_2',
    'val/ts_disc_group_rank_gmean',
    'val/ts_disc_acc_L1',
    'val/ts_disc_acc_L2',
    'val/ts_disc_acc_L3',
    'val/ts_disc_aupr_L1',
    'val/ts_disc_aupr_L2',
    'val/ts_disc_aupr_L3',
    'val/ts_disc_pair_count',
    'val/ts_disc_score_gap',
    'val/infer_dist_rmse_A_median',
    'val/infer_rmsd_reflect_A_median',
    'val/infer_model_minus_reactant_copy',
    'val/infer_positive_dist_rmse_A_median',
    'val/infer_positive_model_minus_reactant_copy',
    'val/infer_negative_dist_rmse_A_median',
    'val/infer_negative_model_minus_reactant_copy',
    'val/infer_negative_feasibility_gate_rate',
    'val/eval_with_ema',
    'best_metric',
    'best_step',
    'best_auc',
    'best_auc_step',
    'checkpoint_metric_raw',
    'checkpoint_gate_value',
    'checkpoint_gate_passed',
    'checkpoint_improved',
    'early_stop_best_metric',
    'early_stop_improved',
    'bad_evals',
    'lr_multiplier',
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
    evaluation_pair_loss_config(pair_loss_cfg)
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
    discriminator_only = False
    one_shot_bond_accumulator = (
        RMCDModeMetricAccumulator(edit_threshold=0.5)
        if (
            bool(False)
            or bool(getattr(base_model, "use_static_reaction_latent", False))
        )
        and not discriminator_only
        else None
    )
    timestep_values = (list(eval_timesteps))
    for batch_idx, raw_batch in enumerate(loader):
        if max_batches and batch_idx >= max_batches:
            break
        batch = to_device(raw_batch, device)
        if feature_dims is not None:
            batch = pad_batch_feature_dims(batch, feature_dims)
        pair_count = make_offdiag_mask(batch["R_atom_mask"]).sum().to(device=device, dtype=torch.float64)
        if pair_count.item() <= 0:
            continue
        one_shot_bond_updated = False
        for t_value in timestep_values:
            t_value = max(0, min(int(t_value), max_timestep))
            t = torch.full((batch["D_TS"].shape[0],), int(t_value), device=device, dtype=torch.long)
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
                    ({})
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
    if distributed:
        dist.all_reduce(sums, op=dist.ReduceOp.SUM)
        dist.all_reduce(loss_sums, op=dist.ReduceOp.SUM)
        dist.all_reduce(loss_counts, op=dist.ReduceOp.SUM)
        dist.all_reduce(pair_weight_max, op=dist.ReduceOp.MAX)
        dist.all_reduce(sym_max, op=dist.ReduceOp.MAX)
        dist.all_reduce(d_re_abs_max, op=dist.ReduceOp.MAX)
        world_size = dist.get_world_size()
        [None for _ in range(world_size)] if rank == 0 else None
        disc_rows = []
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
    if (not distributed or rank == 0) and discriminator_rows_output is not None:
        discriminator_rows_output.extend(disc_rows)
    return metrics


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
    from zympro.training.eval_ts_inference import apply_candidate_selector, classical_mds, coord_head_recovery_requested, geometry_rerank_score, kabsch_rmsd, project_distance, recover_pred_coords, sample_ts_distances, summarize
    from zympro.training.candidate_confidence import score_ts_candidate_set

    base_model = model.module if hasattr(model, "module") else model
    base_model.eval()
    max_ts_distance = float(data_cfg.get("max_ts_distance", 40.0) or 40.0)
    selector_mode = str(selector or "geometry").lower()
    use_coord_head_recovery = coord_head_recovery_requested(str(coord_recovery))
    score_needed = bool(score_candidates) or selector_mode in {"confidence", "quality", "combined", "quality_combined"}
    score_timestep_values = parse_int_sequence(score_timesteps, [25, 75, 150])
    rows: list[dict[str, Any]] = []
    sampled_mode_accumulator = (None)
    seen = 0
    for batch_idx, raw_batch in enumerate(loader):
        if max_examples > 0 and seen >= max_examples:
            break
        batch = to_device(raw_batch, device)
        if feature_dims is not None:
            batch = pad_batch_feature_dims(batch, feature_dims)
        feasibility_prob_np = None
        gate_mode = str(negative_feasibility_gate_mode or "force_copy").lower()
        pred_candidates = []
        pred_candidate_tensors = []
        pred_candidate_coords: list[np.ndarray | None] = []
        pred_candidate_modes: list[np.ndarray | None] = []
        pred_candidate_nfes: list[int] = []
        for cand_idx in range(max(1, int(num_candidates))):
            candidate_seed = int(seed) + batch_idx * 1009 + cand_idx * 1000003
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
    args = parser.parse_args()

    cfg = load_config(args.config)
    ddp_cfg = cfg.get("ddp", {})
    distributed, rank, local_rank, world_size = setup_distributed(args.ddp_backend or ddp_cfg.get("backend", "gloo"))
    seed_all(int(cfg.get("seed", 17)) + rank)
    train_cfg = cfg.get("train", {})
    if args.output_dir is not None:
        train_cfg["output_dir"] = str(args.output_dir.resolve())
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
    loss_cfg = dict(cfg.get("loss", {}))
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
    use_static_reaction_latent = bool(
        model_cfg.get("use_static_reaction_latent", False)
    )
    if use_static_reaction_latent:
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
    if distributed:
        distributed_barrier()
    assert_allenzyme_feature_config(data_cfg, train_cfg)
    if "distance_scale_A" not in model_cfg:
        model_cfg["distance_scale_A"] = float(data_cfg.get("distance_scale", 10.0))
    if "residual_target_scale_A" not in model_cfg and "residual_target_scale_A" in data_cfg:
        model_cfg["residual_target_scale_A"] = float(data_cfg["residual_target_scale_A"])
    bool(model_cfg.pop("ts_drop_cross_geometry", False))
    out_dir = Path(train_cfg.get("output_dir", "runs/q15_ts"))
    explicit_recovery_contract: dict[str, Any] | None = None
    checkpoint_provenance = (
        ({})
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
    splits = split_indices_for_dataset(dataset, cfg, seed)
    expected_split_counts = dict(
        (cfg.get("formal", {}) or {}).get("expected_split_counts")
        or train_cfg.get("expected_split_counts")
        or {}
    )
    if expected_split_counts and not False:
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

    train_subset = Subset(dataset, splits["train"])
    val_subset = Subset(dataset, splits["val"])
    test_subset = Subset(dataset, splits["test"])
    train_dataset: torch.utils.data.Dataset = train_subset
    extra_dataset_info: list[dict[str, Any]] = []
    if extra_train_specs and not False:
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


    val_eval_dataset: torch.utils.data.Dataset = val_subset
    test_eval_dataset: torch.utils.data.Dataset = test_subset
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
        shuffle_split = bool(train_cfg.get("shuffle", True)) if is_train and not False else False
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
            collate_fn=(q15_stage1_collate),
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
    model = ZymProModel(**dims, **ZymProModel.config_kwargs(model_cfg)).to(device)
    rank0_print(rank, "startup: model constructed")
    seed_all(int(cfg.get("seed", 17)) + rank)
    freeze_zero_weight_aux_heads(model, cfg, rank)
    freeze_unused_ts_parameters(model, cfg, rank)
    freeze_parameters_except_prefixes(model, cfg, rank)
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
    rank0_print(rank, "startup: optimizer ready")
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
    ema = (
        ModelEMA(
            model,
            decay=ema_decay,
            exact_copy_prefixes=ema_exact_copy_prefixes,
        )
        if use_ema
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
    pair_loss_cfg["residual_target_scale_A"] = float(model_cfg.get("residual_target_scale_A", 2.0))
    pair_loss_cfg["path_corrector_residual_target_scale_A"] = pair_loss_cfg["residual_target_scale_A"]
    frozen_eval_module_prefixes = [str(x) for x in train_cfg.get("frozen_eval_module_prefixes", [])]
    initial_eval_only_steps = int(train_cfg.get("initial_eval_only_steps", 0) or 0)
    if initial_eval_only_steps > 0 and not bool(train_cfg.get("eval_at_step1", False)):
        raise ValueError("train.initial_eval_only_steps requires train.eval_at_step1=true")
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
    resume_path = args.resume
    if resume_path is None and bool(args.auto_resume or train_cfg.get("auto_resume", False)):
        resume_path = latest_checkpoint(out_dir)
    if resume_path is not None and not resume_path.exists():
        raise RuntimeError(f"requested resume checkpoint does not exist: {resume_path}")
    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        force_recovery_optimizer = False
        if "optimizer" in ckpt and (
            bool(train_cfg.get("resume_load_optimizer", True))
            or force_recovery_optimizer
        ):
            opt.load_state_dict(ckpt["optimizer"])
        if ema is not None and ckpt.get("ema_model") is not None:
            ema.load_state_dict(ckpt["ema_model"])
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
        "distributed": distributed,
        "rank": rank,
        "world_size": world_size,
        "parallel_mode": parallel_mode,
        "data_parallel_device_ids": data_parallel_device_ids,
        "data_parallel_world_size": len(data_parallel_device_ids) if data_parallel_device_ids else 1,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime()),
        "resume_path": str(resume_path) if resume_path is not None else None,
        "start_step": step,
        "resume_epoch": resume_epoch,
        "resume_batch_offset": resume_batch_offset,
        "frozen_eval_module_prefixes": frozen_eval_module_prefixes,
        "init_model_strict": (None),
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
        (out_dir / "run_config.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        )
        (out_dir / "splits.json").write_text(
            json.dumps(split_payload, ensure_ascii=False, indent=2) + "\n"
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
            condition_dropped = apply_condition_dropout(
                batch,
                raw_batch,
                prob=float(train_cfg.get("condition_dropout_prob", model_cfg.get("condition_dropout_prob", 0.0)) or 0.0),
                source_prefix=str(train_cfg.get("condition_dropout_source_prefix", "enzyme_q15")),
            )
            log_now = step == 1 or step % log_every == 0
            amp_context = (
                torch.autocast(device_type=device.type, dtype=autocast_dtype)
                if autocast_enabled
                else nullcontext()
            )
            with amp_context:
                out = train_model(batch)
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
            opt.zero_grad(set_to_none=True)
            reaction_geometry_probe_row: dict[str, float] = {}
            base_for_reaction = model.module if hasattr(model, "module") else model
            static_reaction_enabled = bool(
                getattr(base_for_reaction, "use_static_reaction_latent", False)
            )
            corrector_geometry_probe_row: dict[str, float] = {}
            model.module if hasattr(model, "module") else model
            corrector_gate_for_probe = out.get("path_corrector_gate_abs_mean")
            bool(
                torch.is_tensor(corrector_gate_for_probe)
                and float(
                    corrector_gate_for_probe.detach().float().cpu()
                )
                > 0.0
            )
            loss.backward()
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
                and False
                and log_now
            )
            require_corrector_core_after = int(
                False
                or 0
            )
            require_corrector_gate_after = int(
                False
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
                    False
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
            require_axial = bool(False)
            axial_grad_after = int(False or 0)
            need_axial_grad = bool(require_axial and axial_grad_after > 0 and step >= axial_grad_after)
            log_axial_grad = bool(False) and log_now
            if log_axial_grad or need_axial_grad:
                axial_grad_row = axial_cross_pair_grad_metrics(model)
                if need_axial_grad and axial_grad_row["cross_pair_axial_grad_norm"] <= float(
                    False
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
                False
                or getattr(model, "use_static_reaction_latent", False)
            )
            bond_grad_after = int(
                False
                or 0
            )
            need_bond_grad = bool(
                one_shot_bond_enabled
                and bond_grad_after > 0
                and step >= bond_grad_after
            )
            log_bond_grad = bool(
                False
                or False
            ) and log_now
            if log_bond_grad or need_bond_grad:
                bond_grad_row = one_shot_bond_grad_metrics(model)
                if (
                    need_bond_grad
                    and bond_grad_row["one_shot_bond_head_grad_norm"]
                    <= float(
                        False
                    )
                ):
                    raise RuntimeError(
                        "one-shot bond head received zero/null gradient after "
                        f"backward: step={step} metrics={bond_grad_row}"
                    )
                if static_reaction_enabled:
                    reaction_attention_grad_after = int(
                        False
                        or 0
                    )
                    if (
                        reaction_attention_grad_after > 0
                        and step >= reaction_attention_grad_after
                    ):
                        minimum_reaction_attention_grad = float(
                            False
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
                        False
                        or 0
                    )
                    if (
                        reaction_geo_projection_grad_after > 0
                        and step >= reaction_geo_projection_grad_after
                        and bond_grad_row[
                            "reaction_latent_geo_projection_grad_norm"
                        ]
                        <= float(
                            False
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
            unimol2_grad_row: dict[str, float] = {}
            require_unimol2 = bool(False)
            grad_check_after = int(False or 0)
            need_unimol2_grad = bool(require_unimol2 and grad_check_after > 0 and step >= grad_check_after)
            log_unimol2_grad = bool(
                False
                and log_now
                and (step > 1 or bool(False))
            )
            if log_unimol2_grad or need_unimol2_grad:
                unimol2_grad_row = unimol2_grad_metrics(
                    model,
                    max_body_tensors=int(train_cfg.get("unimol2_grad_metric_max_body_tensors", 32)),
                    max_adapter_tensors=int(train_cfg.get("unimol2_grad_metric_max_adapter_tensors", 16)),
                )
                require_unimol2_body = bool(False)
                grad_metric_key = "unimol2_body_grad_norm" if require_unimol2_body else "unimol2_adapter_grad_norm"
                grad_label = "body" if require_unimol2_body else "adapter"
                if need_unimol2_grad and unimol2_grad_row.get(grad_metric_key, 0.0) <= float(
                    False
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
            if distributed and bool(train_cfg.get("ddp_barrier_before_optimizer_step", False)):
                distributed_barrier()
            opt.step()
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
                torch.save(
                    {
                        **checkpoint_provenance,
                        "model": checkpoint_model_state(model, None, use_ema=False),
                        "optimizer": opt.state_dict(),
                        "ema_model": ema.state_dict() if ema is not None else None,
                        "step": step,
                        "config": cfg,
                        "dims": dims,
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
                        (())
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
                        checkpoint_payload = {
                            **checkpoint_provenance,
                            "model": checkpoint_model_state(model, ema, use_ema=ema_save_best),
                            "raw_model": checkpoint_model_state(model, None, use_ema=False) if ema_save_best else None,
                            "optimizer": opt.state_dict(),
                            "ema_model": ema.state_dict() if ema is not None else None,
                            "step": step,
                            "config": cfg,
                            "dims": dims,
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
            if args.num_batches and not False and step >= args.num_batches:
                break
        if stopped_early:
            break
        if args.num_batches and not False and step >= args.num_batches:
            break
        resume_batch_offset = 0
        epoch += 1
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
