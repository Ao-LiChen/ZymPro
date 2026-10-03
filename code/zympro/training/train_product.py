from __future__ import annotations

import argparse
import glob as globlib
import hashlib
import inspect
import json
import math
import os
import re
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, Sampler, Subset
from torch.utils.data.distributed import DistributedSampler

from zympro.models.product_smiles_decoder import SMILES_BOS_TOKEN_ID, SMILES_EOS_TOKEN_ID, SMILES_PAD_TOKEN_ID, SMILES_UNK_TOKEN_ID, configure_molecular_transformer_vocab, decode_product_smiles_token_ids, encode_product_smiles, normalize_smiles_tokenizer, product_smiles_token_text, product_smiles_vocab_size, smiles_lexical_allowed_mask, smiles_lexical_allowed_mask_from_state, smiles_lexical_state_from_tokens, smiles_lexical_state_update, tokenize_product_smiles
from zympro.models.q15_model import ZymProModel
from zympro.models.symmetry import make_offdiag_mask
from zympro.training.data import (
    Q15FixedSplitConcatDataset,
    Q15Stage1Dataset,
    RatioMixedDataset,
    build_external_q15_dataset,
    q15_stage1_collate,
)
from zympro.training.smiles import canonical_product_smiles
from zympro.training.train_ts import CompositeOptimizer, append_event, cleanup_distributed, configured_feature_dims, infer_dims, latest_checkpoint, load_config, pad_batch_feature_dims, prune_checkpoints, rank0_print, scheduled_lr, seed_all, set_training_mode_with_frozen_eval, setup_distributed, split_indices_for_dataset, synchronize_feature_dims, to_device, unimol2_grad_metrics, _raw_unimol2_available_fraction, wandb_numeric_payload, zero_force_use_loss


PRODUCT_METRIC_KEYS = ('loss', 'product_ar_smiles_top1_exact', 'product_ar_smiles_top5_exact', 'product_ar_smiles_valid_rate', 'loss_product_smiles_ce', 'loss_product_smiles_copy_gate_mean', 'loss_product_smiles_copy_neg_bce', 'loss_product_smiles_rc_bce', 'loss_product_smiles_candidate_scorer_bce', 'loss_product_smiles_candidate_scorer_list_ce', 'product_smiles_candidate_scorer_acc', 'product_smiles_candidate_scorer_top1_acc', 'product_smiles_candidate_scorer_positive_rank_mean', 'product_smiles_candidate_scorer_pos_score', 'product_smiles_candidate_scorer_neg_score', 'product_smiles_candidate_scorer_negatives_mean', 'product_smiles_token_acc', 'product_smiles_stereo_token_acc', 'product_smiles_stereo_token_rate', 'product_smiles_seq_exact', 'product_smiles_rc_F1', 'product_smiles_rc_precision', 'product_smiles_rc_recall', 'product_smiles_rc_positive_rate', 'product_smiles_rc_pred_rate', 'product_smiles_rc_topk_recall', 'product_smiles_has_supervision_rate', 'product_smiles_teacher_steps_used', 'product_smiles_eos_acc', 'product_smiles_eos_topk_acc', 'product_smiles_eos_mean_rank', 'product_smiles_eos_target_rate', 'product_smiles_eos_pred_rate', 'product_smiles_top1_exact', 'product_smiles_top3_exact', 'product_smiles_top5_exact', 'product_smiles_beam_oracle_exact', 'product_smiles_valid_rate', 'product_smiles_decode_len_mean', 'product_smiles_decode_candidate_mean', 'product_smiles_decode_examples', 'product_smiles_copy_gate_mean', 'product_smiles_copy_gate_cap', 'product_smiles_copy_neg_target_rate', 'product_smiles_copyable_target_rate', 'product_smiles_source_graph_gate', 'product_smiles_source_aligned_token_rate', 'product_smiles_source_pair_bias_gate', 'product_smiles_source_aligned_pair_rate', 'product_set_smiles_top1_exact', 'product_set_smiles_top5_exact', 'product_set_smiles_valid_rate')


def _split_field_values(dataset: Q15Stage1Dataset, indices: list[int], field: str) -> set[str]:
    values: set[str] = set()
    aliases = {
        "mapped": ("mapped", "mapped_reaction_smiles", "reaction_smiles_mapped"),
        "mapped_reaction": ("mapped", "mapped_reaction_smiles", "reaction_smiles_mapped"),
        "ekey": ("ekey",),
        "enzyme": ("ekey", "enzyme_key", "protein_key", "direct_uniprot", "uniprot_id"),
    }
    keys = aliases.get(field, (field,))
    for i in indices:
        record = dataset.records[int(i)]
        for key in keys:
            value = record.get(key)
            if value is None:
                continue
            text = str(value).strip()
            if text:
                values.add(text)
                break
    return values


def _record_field_value(record: dict[str, Any], field: str) -> str:
    aliases = {
        "mapped": ("mapped", "mapped_reaction_smiles", "reaction_smiles_mapped"),
        "mapped_reaction": ("mapped", "mapped_reaction_smiles", "reaction_smiles_mapped"),
        "ekey": ("ekey",),
        "enzyme": ("ekey", "enzyme_key", "protein_key", "direct_uniprot", "uniprot_id"),
    }
    for key in aliases.get(field, (field,)):
        value = record.get(key)
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return str(record.get("work_id", ""))


def group_balance_sample_weights(
    subset: Subset,
    *,
    field: str = "mapped_reaction",
    alpha: float = 0.5,
) -> list[float]:
    dataset = subset.dataset
    records = getattr(dataset, "records", None)
    subset_indices = list(getattr(subset, "indices", range(len(subset))))
    if records is None or not subset_indices:
        return [1.0 for _ in subset_indices]
    group_keys = [_record_field_value(records[int(dataset_idx)], field) for dataset_idx in subset_indices]
    counts: dict[str, int] = {}
    for key in group_keys:
        counts[key] = counts.get(key, 0) + 1
    power = max(0.0, float(alpha))
    weights = [float(counts.get(key, 1)) ** (-power) for key in group_keys]
    mean_weight = sum(weights) / max(len(weights), 1)
    if mean_weight > 0.0:
        weights = [float(w) / mean_weight for w in weights]
    return weights


def _split_summary(dataset: Q15Stage1Dataset, splits: dict[str, list[int]]) -> dict[str, Any]:
    summary: dict[str, Any] = {name: {"size": len(idxs)} for name, idxs in splits.items()}
    for field in ("mapped", "ekey"):
        values = {name: _split_field_values(dataset, idxs, field) for name, idxs in splits.items()}
        summary[f"unique_{field}"] = {name: len(v) for name, v in values.items()}
        summary[f"{field}_overlap"] = {
            "train_val": len(values["train"] & values["val"]),
            "train_test": len(values["train"] & values["test"]),
            "val_test": len(values["val"] & values["test"]),
        }
    return summary


def _atom_count_bucket(n_atoms: int) -> str:
    if n_atoms <= 0:
        return "unknown"
    if n_atoms <= 32:
        return "n001_032"
    if n_atoms <= 64:
        return "n033_064"
    if n_atoms <= 96:
        return "n065_096"
    return "n097_plus"


def _as_int_record_field(record: dict[str, Any], keys: tuple[str, ...], default: int = 0) -> int:
    for key in keys:
        value = record.get(key)
        if value is None or value == "":
            continue
        try:
            return int(float(value))
        except (TypeError, ValueError):
            continue
    return int(default)


def _as_bool_record_field(record: dict[str, Any], keys: tuple[str, ...], default: bool = False) -> bool:
    for key in keys:
        value = record.get(key)
        if value is None or value == "":
            continue
        if isinstance(value, bool):
            return bool(value)
        text = str(value).strip().lower()
        if text in {"1", "true", "yes", "y", "has_ts", "ts"}:
            return True
        if text in {"0", "false", "no", "n", "no_ts", "missing"}:
            return False
    return bool(default)


def _eval_stratum_key(record: dict[str, Any], dataset: Dataset | None = None) -> tuple[str, str, str, str]:
    tier = str(
        record.get("ts_validation_tier")
        or record.get("validation_tier")
        or record.get("quality_tier")
        or "missing"
    )
    default_has_ts = bool(getattr(dataset, "include_ts", False)) if dataset is not None else False
    has_ts = "has_ts" if _as_bool_record_field(record, ("_q15_has_ts", "has_ts"), default_has_ts) else "no_ts"
    n_atoms = _as_int_record_field(record, ("_q15_n_atoms", "n_atoms", "num_atoms"), 0)
    n_bucket = _atom_count_bucket(n_atoms)
    source = str(
        record.get("source_dataset")
        or record.get("data_source")
        or getattr(dataset, "data_source_label", "")
        or "enzyme"
    ).lower()
    return (tier, has_ts, n_bucket, source)


def select_eval_indices(
    dataset: Q15Stage1Dataset,
    indices: list[int],
    *,
    max_examples: int,
    seed: int,
    strategy: str = "prefix",
) -> list[int]:
    """Select a deterministic fast-eval subset without changing the full split."""
    if max_examples <= 0 or max_examples >= len(indices):
        return list(indices)
    mode = str(strategy or "prefix").lower()
    if mode in {"prefix", "head", "first"}:
        return list(indices[: int(max_examples)])
    if mode not in {"stratified", "tier_atom", "tier_atoms", "balanced"}:
        raise ValueError(f"unsupported eval subset strategy: {strategy}")
    records = getattr(dataset, "records", None)
    if records is None:
        return list(indices[: int(max_examples)])
    groups: dict[tuple[str, str, str], list[int]] = {}
    for idx in indices:
        record = records[int(idx)]
        groups.setdefault(_eval_stratum_key(record, dataset), []).append(int(idx))
    rng = np.random.default_rng(int(seed))
    total = float(len(indices))
    budget = int(max_examples)
    allocations: dict[tuple[str, str, str], int] = {}
    remainders: list[tuple[float, tuple[str, str, str]]] = []
    for key, values in groups.items():
        quota = budget * (float(len(values)) / total)
        take = int(math.floor(quota))
        if take == 0 and budget >= len(groups):
            take = 1
        take = min(take, len(values))
        allocations[key] = take
        remainders.append((quota - math.floor(quota), key))
    used = sum(allocations.values())
    for _frac, key in sorted(remainders, key=lambda item: (-item[0], str(item[1]))):
        if used >= budget:
            break
        if allocations[key] < len(groups[key]):
            allocations[key] += 1
            used += 1
    if used > budget:
        for key in sorted(allocations, key=str, reverse=True):
            while used > budget and allocations[key] > 0:
                allocations[key] -= 1
                used -= 1
    selected: list[int] = []
    for key in sorted(groups, key=str):
        values = list(groups[key])
        if len(values) > 1:
            rng.shuffle(values)
        selected.extend(values[: allocations.get(key, 0)])
    selected = sorted(selected)
    return selected[: int(max_examples)]


PRODUCT_COMPACT_WANDB_SUFFIXES = frozenset(('step', 'epoch', 'elapsed_sec', 'lr', 'examples', 'loss'))


PRODUCT_CORE_WANDB_SUFFIXES = frozenset(('step', 'epoch', 'elapsed_sec', 'lr', 'examples', 'loss', 'product_ar_smiles_top1_exact', 'product_ar_smiles_top5_exact', 'product_ar_smiles_valid_rate', 'product_set_smiles_top1_exact', 'product_set_smiles_top5_exact', 'product_set_smiles_valid_rate'))

PRODUCT_SMILES_CORE_WANDB_PREFIXES = (
    "loss_product_smiles_",
    "product_smiles_",
    "token_ts_",
    "token_atom_",
    "token_enzyme_",
    "enzyme_token_",
)


def _metric_suffix(metric_name: str) -> str:
    if metric_name.startswith(("train/", "val/", "test/")):
        suffix = metric_name.split("/", 1)[1]
        if suffix.startswith("extra/"):
            return suffix.rsplit("/", 1)[-1]
        return suffix
    if metric_name.startswith("extra/"):
        return metric_name.rsplit("/", 1)[-1]
    return metric_name


def filter_product_wandb_payload(payload: dict[str, Any], train_cfg: dict[str, Any]) -> dict[str, Any]:
    """Optionally reduce W&B metric cardinality while preserving full JSON logs.

    Profiles:
      - full: log every numeric metric.
      - compact/key: log deploy-facing metrics, core losses, and diagnostic heads.
      - core/minimal: log only promotion-critical metrics and basic health.
      - custom: compact plus train.wandb_metric_allowlist entries.
    """

    if bool(train_cfg.get("wandb_core_metrics_only", False)):
        core_exact = {
            "step",
            "train/elapsed_sec",
            "train/loss",
            "train/lr",
            "train/loss_product_ar_pair_dynamic_ce",
            "train/loss_product_ar_pointer_dynamic_ce",
            "train/product_ar_pair_dynamic_acc",
            "train/product_ar_pointer_dynamic_acc",
            "val/loss",
            "val/source/enzyme/loss",
            "val/source/uspto_mit/loss",
            "val/source/rgd1/loss",
            "val/product_ar_smiles_top1_exact",
            "val/product_ar_smiles_top5_exact",
            "val/product_ar_pair_acc",
            "val/product_ar_pointer_acc",
            "val/product_ar_decode_len",
            "val/product_ar_stop_rate",
        }
        out: dict[str, Any] = {}
        for key, value in payload.items():
            if key in core_exact:
                out[key] = value
                continue
            if key.startswith("val/source/") and key.endswith(
                ("/product_ar_smiles_top1_exact", "/product_ar_smiles_top5_exact")
            ):
                out[key] = value
        return out

    profile = str(train_cfg.get("wandb_metric_profile", train_cfg.get("wandb_metrics", "core")) or "core").lower()
    if profile in {"full", "all", "none"}:
        return payload
    if profile in {"core", "minimal", "essential"}:
        allow = set(PRODUCT_CORE_WANDB_SUFFIXES)
    else:
        allow = set(PRODUCT_COMPACT_WANDB_SUFFIXES)
    raw_allow = train_cfg.get("wandb_metric_allowlist", ())
    if isinstance(raw_allow, str):
        raw_allow = [part.strip() for part in raw_allow.split(",") if part.strip()]
    if raw_allow:
        allow.update(str(item) for item in raw_allow)
    always = {"step"}
    train_loss_only = bool(train_cfg.get("train_loss_only_metrics", False))
    train_loss_allow = {
        "step",
        "epoch",
        "elapsed_sec",
        "lr",
        "loss",
        "loss_product_bond_total",
        "loss_product_rc_bce",
        "product_ts_guidance_used",
        "unimol2_raw_available_frac",
    }
    out: dict[str, Any] = {}
    for key, value in payload.items():
        if train_loss_only and key.startswith("train/"):
            if _metric_suffix(key) in train_loss_allow:
                out[key] = value
            continue
        suffix = _metric_suffix(key)
        if (
            key in always
            or key in allow
            or suffix in allow
            or (
                profile in {"core", "minimal", "essential"}
                and suffix.startswith(PRODUCT_SMILES_CORE_WANDB_PREFIXES)
            )
        ):
            out[key] = value
    return out


def _safe_eval_name(name: Any) -> str:
    return "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in str(name))


def _cfg_mapping(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return {str(k): v for k, v in raw.items()}
    return {}


def _source_aliases(source: str) -> tuple[str, ...]:
    text = str(source)
    aliases = {text, text.lower()}
    lowered = text.lower()
    if lowered in {"enzyme", "base", "main", "enzyme_q15"}:
        aliases.update({"enzyme", "base", "main", "enzyme_q15"})
    if lowered in {"uspto_mit", "uspto_mit_val", "mit"}:
        aliases.update({"uspto_mit", "uspto_mit_val", "mit"})
    if lowered in {"rgd1", "ts_datahub_rgd1", "ts_datahub_rgd1_val"}:
        aliases.update({"rgd1", "ts_datahub_rgd1", "ts_datahub_rgd1_val"})
    return tuple(aliases)


def _lookup_cfg_number(raw: Any, source: str, default: float | int = 0) -> float:
    mapping = _cfg_mapping(raw)
    for alias in _source_aliases(source):
        if alias in mapping:
            try:
                return float(mapping[alias])
            except (TypeError, ValueError):
                return float(default)
    return float(default)


def _val_source_key_from_extra_name(name: str) -> str:
    lowered = str(name).lower()
    if "uspto" in lowered or "mit" in lowered:
        return "uspto_mit"
    if "rgd1" in lowered:
        return "rgd1"
    return lowered.replace("_val", "")


def _distributed_mean_value(value: torch.Tensor | float, *, distributed: bool, device: torch.device) -> float:
    if torch.is_tensor(value):
        tensor = value.detach().to(device=device, dtype=torch.float64)
    else:
        tensor = torch.as_tensor(value, device=device, dtype=torch.float64)
    if tensor.numel() != 1:
        tensor = tensor.reshape(-1).mean()
    if distributed and dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        tensor /= float(dist.get_world_size())
    return float(tensor.detach().cpu())


def next_early_stop_state(
    metric: float,
    reference: float,
    bad_evals: int,
    *,
    mode: str,
    min_delta: float,
) -> tuple[float, int, bool]:
    """Advance patience against a stable, min-delta-qualified reference."""

    mode = str(mode).lower()
    if mode not in {"min", "max"}:
        raise ValueError(f"early-stop mode must be min or max, got {mode!r}")
    improved = (
        float(metric) > float(reference) + float(min_delta)
        if mode == "max"
        else float(metric) < float(reference) - float(min_delta)
    )
    if improved:
        return float(metric), 0, True
    return float(reference), int(bad_evals) + 1, False


def filter_product_stdout_row(row: dict[str, Any], train_cfg: dict[str, Any]) -> dict[str, Any]:
    """Reduce printed JSON rows for focused diagnostics while preserving full event files."""

    profile = str(train_cfg.get("stdout_metric_profile", train_cfg.get("stdout_metrics", "full")) or "full").lower()
    if profile in {"full", "all", "none"}:
        return row
    raw_allow = train_cfg.get("stdout_metric_allowlist", train_cfg.get("wandb_metric_allowlist", ()))
    if isinstance(raw_allow, str):
        raw_allow = [part.strip() for part in raw_allow.split(",") if part.strip()]
    allow = {
        "step",
        "split",
        "epoch",
        "elapsed_sec",
        "lr",
        "rank",
        "world_size",
        "best_metric",
        "best_step",
        "early_stop_best_metric",
        "bad_evals",
        "improved",
        "early_stop_improved",
        "lr_reduced",
        "examples",
    }
    if bool(train_cfg.get("train_loss_only_metrics", False)) and str(row.get("split", "")).lower() == "train":
        allow.update(
            {
                "loss",
                "loss_product_bond_total",
                "loss_product_rc_bce",
                "product_ts_guidance_used",
            }
        )
    else:
        allow.update(str(item) for item in raw_allow)
    return {key: value for key, value in row.items() if key in allow or _metric_suffix(key) in allow}


class AtomBucketDistributedBatchSampler(Sampler[list[int]]):
    """Batch subset-local indices by atom-count buckets, with DDP-safe padding."""

    def __init__(
        self,
        subset: Subset,
        *,
        batch_size: int,
        num_replicas: int = 1,
        rank: int = 0,
        shuffle: bool = True,
        seed: int = 0,
        bucket_size: int = 4096,
        drop_last: bool = False,
        pad_batches: bool = True,
        sample_weights: list[float] | None = None,
        replacement: bool = False,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if num_replicas <= 0:
            raise ValueError("num_replicas must be positive")
        if rank < 0 or rank >= num_replicas:
            raise ValueError("rank must be in [0, num_replicas)")
        self.subset = subset
        self.batch_size = int(batch_size)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.bucket_size = max(int(bucket_size), self.batch_size)
        self.drop_last = bool(drop_last)
        self.pad_batches = bool(pad_batches)
        self.replacement = bool(replacement)
        self.epoch = 0
        self._skip_batches_once = 0
        self.sample_weights = sample_weights

        dataset = subset.dataset
        subset_indices = list(getattr(subset, "indices", range(len(subset))))
        if self.sample_weights is not None and len(self.sample_weights) != len(subset_indices):
            raise ValueError("sample_weights length must match subset length")
        records = getattr(dataset, "records", None)
        atom_counts: list[tuple[int, int]] = []
        for local_idx, dataset_idx in enumerate(subset_indices):
            n_atoms = 0
            if records is not None:
                try:
                    n_atoms = int(records[int(dataset_idx)].get("_q15_n_atoms") or 0)
                except Exception:
                    n_atoms = 0
            atom_counts.append((local_idx, n_atoms))
        atom_counts.sort(key=lambda item: (item[1], item[0]))
        self._buckets = [
            [local_idx for local_idx, _n_atoms in atom_counts[start : start + self.bucket_size]]
            for start in range(0, len(atom_counts), self.bucket_size)
        ]
        self._num_batches = self._compute_num_batches()

    def _build_batches(self) -> list[list[int]]:
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        batches: list[list[int]] = []
        bucket_order = list(range(len(self._buckets)))
        if self.shuffle and len(bucket_order) > 1:
            perm = torch.randperm(len(bucket_order), generator=generator).tolist()
            bucket_order = [bucket_order[i] for i in perm]
        for bucket_idx in bucket_order:
            bucket = list(self._buckets[bucket_idx])
            if self.replacement and self.sample_weights is not None and len(bucket) > 1:
                weights = torch.as_tensor([float(self.sample_weights[i]) for i in bucket], dtype=torch.float64)
                weights = torch.clamp(weights, min=0.0)
                if float(weights.sum().item()) <= 0.0:
                    weights = torch.ones_like(weights)
                draw = torch.multinomial(weights, num_samples=len(bucket), replacement=True, generator=generator).tolist()
                bucket = [bucket[int(i)] for i in draw]
            elif self.shuffle and len(bucket) > 1:
                perm = torch.randperm(len(bucket), generator=generator).tolist()
                bucket = [bucket[i] for i in perm]
            for start in range(0, len(bucket), self.batch_size):
                batch = bucket[start : start + self.batch_size]
                if len(batch) == self.batch_size or (batch and not self.drop_last):
                    batches.append(batch)
        if self.shuffle and len(batches) > 1:
            perm = torch.randperm(len(batches), generator=generator).tolist()
            batches = [batches[i] for i in perm]
        if self.num_replicas > 1 and batches:
            if self.pad_batches:
                num_samples = int(math.ceil(len(batches) / self.num_replicas))
                total_size = num_samples * self.num_replicas
                if len(batches) < total_size:
                    batches = batches + batches[: total_size - len(batches)]
                batches = batches[self.rank : total_size : self.num_replicas]
            else:
                batches = batches[self.rank :: self.num_replicas]
        return batches

    def _compute_num_batches(self) -> int:
        total = 0
        for bucket in self._buckets:
            if self.drop_last:
                total += len(bucket) // self.batch_size
            else:
                total += int(math.ceil(len(bucket) / self.batch_size)) if bucket else 0
        if self.num_replicas > 1:
            if self.pad_batches:
                total = int(math.ceil(total / self.num_replicas))
            else:
                total = max(0, (total + self.num_replicas - 1 - self.rank) // self.num_replicas)
        return total

    def __iter__(self):
        batches = self._build_batches()
        skip = min(self._skip_batches_once, len(batches))
        self._skip_batches_once = 0
        return iter(batches[skip:])

    def __len__(self) -> int:
        return self._num_batches

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def skip_batches_once(self, count: int) -> None:
        count = int(count)
        if count < 0 or count >= self._num_batches:
            raise ValueError(
                f"resume batch offset must be in [0, {self._num_batches}), got {count}"
            )
        self._skip_batches_once = count


class WeightedDistributedSampler(Sampler[int]):
    """DDP-safe weighted sampling over subset-local indices."""

    def __init__(
        self,
        subset: Subset,
        *,
        sample_weights: list[float],
        num_replicas: int = 1,
        rank: int = 0,
        seed: int = 0,
        replacement: bool = True,
    ) -> None:
        if num_replicas <= 0:
            raise ValueError("num_replicas must be positive")
        if rank < 0 or rank >= num_replicas:
            raise ValueError("rank must be in [0, num_replicas)")
        if len(sample_weights) != len(subset):
            raise ValueError("sample_weights length must match subset length")
        self.subset = subset
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        self.replacement = bool(replacement)
        self.epoch = 0
        weights = torch.as_tensor([float(w) for w in sample_weights], dtype=torch.float64)
        weights = torch.clamp(weights, min=0.0)
        if float(weights.sum().item()) <= 0.0:
            weights = torch.ones_like(weights)
        self.weights = weights
        self.num_samples = int(math.ceil(len(subset) / self.num_replicas))
        self.total_size = self.num_samples * self.num_replicas

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        if self.replacement:
            indices = torch.multinomial(
                self.weights,
                num_samples=self.total_size,
                replacement=True,
                generator=generator,
            ).tolist()
        else:
            perm = torch.randperm(len(self.subset), generator=generator).tolist()
            if len(perm) < self.total_size:
                perm = perm + perm[: self.total_size - len(perm)]
            indices = perm[: self.total_size]
        indices = indices[self.rank : self.total_size : self.num_replicas]
        return iter(int(i) for i in indices)

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

PRODUCT_RUNTIME_MODEL_KEYS = {
    "load_encoder_from",
    "load_product_bond_from",
    "load_product_bond_skip_prefixes",
    "load_product_bond_expected_sha256",
    "load_product_bond_expected_step",
    "load_product_bond_expected_key_count",
    "load_product_bond_expected_inventory_sha256",
    "load_product_bond_require_complete_prefix_load",
    "load_product_diffusion_from",
    "product_diffusion_init_q15_prefixes",
    "product_diffusion_init_min_denoiser_fraction",
    "load_frozen_prefix_from",
    "load_frozen_prefix_expected_sha256",
    "load_frozen_prefix_from_sha256",
    "load_frozen_prefixes",
    "strict_frozen_prefix_load",
    "load_additional_frozen_prefixes_from",
    "freeze_shared_encoder",
    "freeze_ts_branch",
    "freeze_parameter_prefixes",
    "freeze_hash_prefixes",
    "freeze_unused_ts_final_pair_to_atom",
    "freeze_product_encoder_noise_head",
    "freeze_product_ar_quality_head",
    "freeze_product_bond_head",
    "ts_drop_cross_geometry",
    "product_head_warmup_steps",
    "product_encoder_warmup_mode",
    "unfreeze_encoder_after_warmup",
    "encoder_finetune_lr_mult",
    "reload_encoder_after_resume",
    "reload_encoder_prefixes",
    "product_param_lr_multipliers",
    "product_smiles_tokenizer",
    "product_smiles_vocab_checkpoint",
    "product_smiles_vocab_field",
    "product_smiles_vocab_tokens",
    "product_smiles_vocab_extra_tokens",
    "molecular_transformer_vocab_checkpoint",
    "train_product_parameter_prefixes",
    "init_product_atom_source_adapter_from_smiles_decoder",
    "unfreeze_unimol2",
    "unimol2_lr_mult",
}

PRODUCT_CHECKPOINT_PREFIXES = (
    "product_",
)


def persisted_dataset_work_id(dataset: Dataset, index: int) -> int:
    work_id_at = getattr(dataset, "work_id_at", None)
    if callable(work_id_at):
        return int(work_id_at(int(index)))
    records = getattr(dataset, "records", None)
    if records is None:
        raise RuntimeError("Product dataset must expose persisted records or work_id_at")
    record = records[int(index)]
    value = record.get("work_id", record.get("_q15_work_id"))
    if value is None or str(value) == "":
        raise RuntimeError(f"Product record {index} has no persisted work ID")
    return int(value)


def ddp_barrier(local_rank: int) -> None:
    if torch.cuda.is_available():
        dist.barrier(device_ids=[int(local_rank)])
    else:
        dist.barrier()


def build_final_eval_skipped_event(
    *,
    step: int,
    final_eval_split: str,
    best_step: int,
    selection_metric: str,
    selection_mode: str,
    selection_best_value: float,
) -> dict[str, Any]:
    return {
        "event": "final_eval_skipped",
        "status": "skipped_by_config",
        "step": int(step),
        "final_eval_split": str(final_eval_split).lower(),
        "best_step": int(best_step),
        "selection_metric": str(selection_metric),
        "selection_mode": str(selection_mode).lower(),
        "selection_best_value": float(selection_best_value),
        "final_eval_skipped": True,
    }


def build_final_product_eval_config(product_cfg: dict[str, Any]) -> dict[str, Any]:
    final_product_cfg = dict(product_cfg)
    if "smiles_final_decode_max_examples" in final_product_cfg:
        final_product_cfg["smiles_decode_max_examples"] = int(
            final_product_cfg.get("smiles_final_decode_max_examples", 0) or 0
        )
    return final_product_cfg


def named_prefix_grad_metrics(
    model: torch.nn.Module,
    *,
    prefixes: tuple[str, ...],
    metric_prefix: str,
    max_tensors: int = 64,
) -> dict[str, float]:
    grad_sq = 0.0
    grad_params = 0.0
    grad_tensors = 0.0
    max_count = max(int(max_tensors), 1)
    for name, param in model.named_parameters():
        if not any(name.startswith(prefix) for prefix in prefixes):
            continue
        if not param.requires_grad:
            continue
        grad = param.grad
        if grad is None:
            continue
        grad_sq += float(grad.detach().float().square().sum().cpu())
        grad_params += float(param.numel())
        grad_tensors += 1.0
        if grad_tensors >= max_count:
            break
    return {
        f"{metric_prefix}_grad_norm": math.sqrt(max(grad_sq, 0.0)),
        f"{metric_prefix}_grad_param_count": grad_params,
        f"{metric_prefix}_grad_tensor_count": grad_tensors,
    }


def set_module_trainable(module: torch.nn.Module | None, trainable: bool) -> None:
    if module is None:
        return
    for param in module.parameters():
        param.requires_grad = bool(trainable)


def freeze_unused_ts_final_pair_to_atom(model: ZymProModel) -> None:
    """Freeze TS final atom update when Product training only consumes TS pair outputs."""
    ts_blocks = getattr(getattr(model, "ts", None), "blocks", None)
    if not ts_blocks:
        return
    final_block = ts_blocks[-1]
    set_module_trainable(getattr(final_block, "pair_to_atom", None), False)
    gate = getattr(final_block, "gate_pair_to_atom", None)
    if isinstance(gate, torch.nn.Parameter):
        gate.requires_grad = False


def configure_freezing(model: ZymProModel, model_cfg: dict[str, Any], *, step: int = 0) -> None:
    freeze_shared = bool(model_cfg.get("freeze_shared_encoder", True))
    freeze_ts = bool(model_cfg.get("freeze_ts_branch", True))
    set_module_trainable(model.memory, not freeze_shared)
    set_module_trainable(model.ts, not freeze_ts)
    if bool(model_cfg.get("freeze_unused_ts_final_pair_to_atom", True)):
        freeze_unused_ts_final_pair_to_atom(model)
    set_module_trainable(model.reaction_center_head, False)
    set_module_trainable(model.quality_head, False)
    set_module_trainable(model.coord_residual_head, False)
    reactant_unimol2_encoder = None
    if reactant_unimol2_encoder is not None:
        if bool(model_cfg.get("unfreeze_unimol2", True)):
            # Preserve the wrapper's body-level mask, e.g. last-N-layer fine-tuning.
            unimol2_blend_mode = str(
                getattr(
                    reactant_unimol2_encoder,
                    "blend_mode",
                    model_cfg.get("trainable_unimol2_blend_mode", "replace"),
                )
                or "replace"
            ).lower()
            for name, param in reactant_unimol2_encoder.named_parameters():
                if name.startswith("atom_residual_adapter.") or name.startswith("pair_residual_adapter."):
                    param.requires_grad = unimol2_blend_mode == "residual_adapter"
        else:
            set_module_trainable(reactant_unimol2_encoder, False)
    delta_action = str(getattr(model, "product_bond_diffusion_target", "product_bonds")) == "delta_action"
    set_module_trainable(None, delta_action)
    set_module_trainable(None, True)
    set_module_trainable(
        None,
        delta_action and str(getattr(model, "product_delta_state_mode", "discrete")) == "continuous",
    )
    set_module_trainable(getattr(model, "product_ts_distance_proj", None), True)
    set_module_trainable(getattr(model, "product_ts_hidden_proj", None), True)
    set_module_trainable(getattr(model, "product_ts_delta_proj", None), True)
    set_module_trainable(None, True)
    set_module_trainable(None, True)
    set_module_trainable(getattr(model, "product_smiles_token_encoder", None), True)
    set_module_trainable(getattr(model, "product_token_ts_distance_proj", None), True)
    set_module_trainable(getattr(model, "product_token_ts_delta_proj", None), True)
    set_module_trainable(getattr(model, "product_token_enzyme_pair_proj", None), True)
    set_module_trainable(getattr(model, "product_token_enzyme_ee_pair_proj", None), True)
    set_module_trainable(None, True)
    set_module_trainable(None, True)
    set_module_trainable(None, True)
    set_module_trainable(None, True)
    set_module_trainable(None, True)
    set_module_trainable(None, True)
    set_module_trainable(None, True)
    set_module_trainable(None, True)
    set_module_trainable(getattr(model, "product_smiles_decoder", None), True)
    set_module_trainable(None, True)
    product_ar_decoder = None
    if product_ar_decoder is not None and bool(model_cfg.get("freeze_product_ar_quality_head", False)):
        set_module_trainable(getattr(product_ar_decoder, "quality_head", None), False)
    set_module_trainable(None, True)
    set_module_trainable(None, True)
    train_prefixes_raw = model_cfg.get("train_product_parameter_prefixes", None)
    if train_prefixes_raw:
        if not isinstance(train_prefixes_raw, (list, tuple)):
            raise ValueError("model.train_product_parameter_prefixes must be a list of parameter-name prefixes")
        train_prefixes = tuple(str(prefix) for prefix in train_prefixes_raw if str(prefix))
        for name, param in model.named_parameters():
            if name.startswith("product_"):
                param.requires_grad = any(name.startswith(prefix) for prefix in train_prefixes)
    if product_ar_decoder is not None and bool(model_cfg.get("freeze_product_ar_quality_head", False)):
        set_module_trainable(getattr(product_ar_decoder, "quality_head", None), False)
    freeze_prefixes = _parse_prefix_list(model_cfg.get("freeze_parameter_prefixes", None))
    if freeze_prefixes:
        for name, param in model.named_parameters():
            if any(name.startswith(prefix) for prefix in freeze_prefixes):
                param.requires_grad = False


def load_ts_weights(model: ZymProModel, path: Path, rank: int) -> None:
    ckpt = torch.load(path, map_location="cpu")
    source = ckpt["model"]
    current = model.state_dict()
    filtered: dict[str, torch.Tensor] = {}
    skipped_shape = 0
    unexpected_source = 0
    for name, tensor in source.items():
        clean_name = name.removeprefix("module.")
        if clean_name not in current:
            unexpected_source += 1
            continue
        if tuple(current[clean_name].shape) != tuple(tensor.shape):
            skipped_shape += 1
            continue
        filtered[clean_name] = tensor
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    rank0_print(
        rank,
        (
            f"loaded TS weights from {path}; loaded={len(filtered)} "
            f"skipped_shape={skipped_shape} unexpected_source={unexpected_source} "
            f"missing={len(missing)} unexpected={len(unexpected)}"
        ),
    )


def load_frozen_ts_weights(
    model: ZymProModel,
    path: Path,
    rank: int,
    *,
    prefixes: tuple[str, ...] = ("memory.", "ts.", "ts_feasibility_head."),
    require_prefix_matches: bool = False,
) -> None:
    ckpt = torch.load(path, map_location="cpu")
    if not isinstance(ckpt, dict) or not isinstance(ckpt.get("model"), dict):
        raise RuntimeError(f"frozen prefix checkpoint has no model state mapping: {path}")
    source = ckpt["model"]
    current = model.state_dict()
    source_by_name: dict[str, torch.Tensor] = {}
    duplicate_source_names: list[str] = []
    for raw_name, tensor in source.items():
        clean_name = str(raw_name).removeprefix("module.")
        if clean_name in source_by_name:
            duplicate_source_names.append(clean_name)
            continue
        source_by_name[clean_name] = tensor
    if duplicate_source_names:
        raise RuntimeError(
            f"frozen prefix checkpoint has duplicate normalized model keys: {duplicate_source_names[:20]}"
        )

    if require_prefix_matches:
        current_names_by_prefix = {
            prefix: sorted(name for name in current if name.startswith(prefix))
            for prefix in prefixes
        }
        empty_model_prefixes = [prefix for prefix, names in current_names_by_prefix.items() if not names]
        required_current_names = sorted(
            {
                name
                for names in current_names_by_prefix.values()
                for name in names
            }
        )
        missing_checkpoint_tensors = [
            name for name in required_current_names if name not in source_by_name
        ]
        invalid_checkpoint_tensors = [
            name
            for name in required_current_names
            if name in source_by_name and not torch.is_tensor(source_by_name[name])
        ]
        shape_mismatches = [
            (
                name,
                tuple(current[name].shape),
                tuple(source_by_name[name].shape),
            )
            for name in required_current_names
            if name in source_by_name
            and torch.is_tensor(source_by_name[name])
            and tuple(current[name].shape) != tuple(source_by_name[name].shape)
        ]
        if empty_model_prefixes or missing_checkpoint_tensors or invalid_checkpoint_tensors or shape_mismatches:
            raise RuntimeError(
                f"strict frozen prefix load from {path} failed before applying weights; "
                f"requested prefixes with no model tensors={empty_model_prefixes}; "
                f"missing checkpoint tensors={missing_checkpoint_tensors[:20]} "
                f"(count={len(missing_checkpoint_tensors)}); "
                f"invalid checkpoint tensors={invalid_checkpoint_tensors[:20]} "
                f"(count={len(invalid_checkpoint_tensors)}); "
                f"shape mismatches={shape_mismatches[:20]} (count={len(shape_mismatches)})"
            )

    filtered: dict[str, torch.Tensor] = {}
    skipped_prefix = 0
    skipped_shape = 0
    loaded_by_prefix = {prefix: 0 for prefix in prefixes}
    {
        prefix: sum(1 for name in current if name.startswith(prefix))
        for prefix in prefixes
    }
    for clean_name, tensor in source_by_name.items():
        if not any(clean_name.startswith(prefix) for prefix in prefixes):
            skipped_prefix += 1
            continue
        if (
            clean_name not in current
            or not torch.is_tensor(tensor)
            or tuple(current[clean_name].shape) != tuple(tensor.shape)
        ):
            skipped_shape += 1
            continue
        filtered[clean_name] = tensor
        for prefix in prefixes:
            if clean_name.startswith(prefix):
                loaded_by_prefix[prefix] += 1
                break
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    rank0_print(
        rank,
        (
            f"reloaded frozen TS/memory weights from {path}; loaded={len(filtered)} "
            f"prefixes={prefixes} "
            f"loaded_by_prefix={loaded_by_prefix} "
            f"skipped_prefix={skipped_prefix} skipped_shape={skipped_shape} "
            f"missing={len(missing)} unexpected={len(unexpected)}"
        ),
    )


def load_product_only_weights(
    model: ZymProModel,
    path: Path,
    rank: int,
    *,
    skip_prefixes: tuple[str, ...] = (),
) -> None:
    checkpoint_path = path.expanduser().resolve()
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    source = {
        str(name).removeprefix("module."): tensor
        for name, tensor in ckpt["model"].items()
    }
    current = model.state_dict()
    filtered: dict[str, torch.Tensor] = {}
    skipped_shape = 0
    skipped_prefix = 0
    skipped_config = 0
    for name, tensor in source.items():
        if not any(name.startswith(prefix) for prefix in PRODUCT_CHECKPOINT_PREFIXES):
            skipped_prefix += 1
            continue
        if any(name.startswith(prefix) for prefix in skip_prefixes):
            skipped_config += 1
            continue
        if name not in current or tuple(current[name].shape) != tuple(tensor.shape):
            skipped_shape += 1
            continue
        filtered[name] = tensor
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    rank0_print(
        rank,
        f"loaded Product-only weights from {checkpoint_path}; loaded={len(filtered)} "
        f"skipped_prefix={skipped_prefix} skipped_config={skipped_config} skipped_shape={skipped_shape} "
        f"missing={len(missing)} unexpected={len(unexpected)}",
    )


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


def make_optimizer(model: ZymProModel, train_cfg: dict[str, Any], model_cfg: dict[str, Any]) -> torch.optim.Optimizer | CompositeOptimizer:
    base_lr = float(train_cfg.get("lr", 2e-4))
    weight_decay = float(train_cfg.get("weight_decay", 1e-3))
    adamw_betas = _adamw_betas_from_train_cfg(train_cfg)
    encoder_lr_mult = float(model_cfg.get("encoder_finetune_lr_mult", 0.1))
    raw_prefix_mults = model_cfg.get("product_param_lr_multipliers", train_cfg.get("param_lr_multipliers", {})) or {}
    if not isinstance(raw_prefix_mults, dict):
        raise ValueError("model.product_param_lr_multipliers must be a mapping from parameter prefix to LR multiplier")
    prefix_mults = tuple(
        sorted(((str(prefix), float(mult)) for prefix, mult in raw_prefix_mults.items()), key=lambda item: len(item[0]), reverse=True)
    )
    head_params_by_group: dict[tuple[str, float], list[torch.nn.Parameter]] = {}
    encoder_params = []
    unimol2_params = []
    unimol2_adapter_params = []
    may_unfreeze_copy = bool(model_cfg.get("unfreeze_encoder_after_warmup", False))

    def _head_lr_group(name: str) -> tuple[str, float]:
        for prefix, mult in prefix_mults:
            if prefix and name.startswith(prefix):
                return (prefix.rstrip(".") or "custom", mult)
        return ("default", 1.0)

    for name, param in model.named_parameters():
        if not param.requires_grad and not (may_unfreeze_copy and name.startswith("product_encoder.")):
            continue
        if name.startswith("reactant_unimol2_encoder.atom_residual_adapter.") or name.startswith(
            "reactant_unimol2_encoder.pair_residual_adapter."
        ):
            unimol2_adapter_params.append(param)
        elif name.startswith("reactant_unimol2_encoder."):
            unimol2_params.append(param)
        elif name.startswith("product_encoder."):
            encoder_params.append(param)
        else:
            head_params_by_group.setdefault(_head_lr_group(name), []).append(param)
    q15_groups = []
    unimol2_groups = []
    warmup = int(model_cfg.get("product_head_warmup_steps", 0) or 0)
    warmup_mode = str(model_cfg.get("product_encoder_warmup_mode", "requires_grad")).lower()
    for (group_name, lr_mult), params in sorted(head_params_by_group.items(), key=lambda item: (item[0][0] != "default", item[0][0])):
        group_lr = base_lr * float(lr_mult)
        q15_groups.append(
            {
                "params": params,
                "lr": group_lr,
                "initial_lr": group_lr,
                "base_lr": base_lr,
                "name": f"product_heads:{group_name}",
            }
        )
    if encoder_params:
        q15_groups.append(
            {
                "params": encoder_params,
                "lr": base_lr * encoder_lr_mult,
                "initial_lr": base_lr * encoder_lr_mult,
                "base_lr": base_lr,
                "name": "product_encoder",
                "warmup_until": warmup if warmup_mode == "lr" else 0,
            }
        )
    if unimol2_params:
        unimol2_lr = base_lr * float(model_cfg.get("unimol2_lr_mult", 0.02))
        unimol2_groups.append(
            {
                "params": unimol2_params,
                "lr": unimol2_lr,
                "initial_lr": unimol2_lr,
                "base_lr": base_lr,
                "name": "reactant_unimol2_encoder",
            }
        )
    if unimol2_adapter_params:
        unimol2_adapter_lr = base_lr * float(model_cfg.get("unimol2_adapter_lr_mult", 1.0))
        q15_groups.append(
            {
                "params": unimol2_adapter_params,
                "lr": unimol2_adapter_lr,
                "initial_lr": unimol2_adapter_lr,
                "base_lr": base_lr,
                "name": "reactant_unimol2_adapter",
            }
        )
    groups = [*q15_groups, *unimol2_groups]
    if not groups:
        raise RuntimeError("no trainable Product bond parameters")
    adamw_kwargs: dict[str, Any] = {}
    if "optimizer_fused" in train_cfg:
        adamw_kwargs["fused"] = bool(train_cfg.get("optimizer_fused", False))
    if "optimizer_foreach" in train_cfg and "fused" not in adamw_kwargs:
        adamw_kwargs["foreach"] = bool(train_cfg.get("optimizer_foreach", False))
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
                lr=base_lr * float(model_cfg.get("unimol2_lr_mult", 0.02)),
                momentum=float(train_cfg.get("unimol2_body_sgd_momentum", 0.9)),
                weight_decay=float(train_cfg.get("unimol2_body_weight_decay", weight_decay)),
                nesterov=bool(train_cfg.get("unimol2_body_sgd_nesterov", False)),
            )
        )
        return CompositeOptimizer(opts)
    if unimol2_body_optimizer != "adamw":
        raise ValueError(f"unsupported train.unimol2_body_optimizer={unimol2_body_optimizer!r}")
    return torch.optim.AdamW(groups, lr=base_lr, betas=adamw_betas, weight_decay=weight_decay, **adamw_kwargs)


def set_group_lrs(opt: torch.optim.Optimizer, lr: float, *, step: int = 0) -> None:
    for group in opt.param_groups:
        initial = float(group.get("initial_lr", lr))
        base = float(group.get("base_lr", opt.param_groups[0].get("initial_lr", lr)))
        mult = initial / max(base, 1.0e-12)
        warmup_until = int(group.get("warmup_until", 0) or 0)
        group["lr"] = 0.0 if warmup_until > 0 and step <= warmup_until else float(lr) * mult


def set_product_smiles_copy_step(model: torch.nn.Module, step: int) -> None:
    base = model.module if hasattr(model, "module") else model
    decoder = getattr(base, "product_smiles_decoder", None)
    if decoder is not None and hasattr(decoder, "set_source_copy_step"):
        decoder.set_source_copy_step(int(step))


def split_product_encoder_grad_clip_params(
    model: torch.nn.Module,
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    base = model.module if hasattr(model, "module") else model
    other_params: list[torch.nn.Parameter] = []
    product_encoder_params: list[torch.nn.Parameter] = []
    for name, param in base.named_parameters():
        if not param.requires_grad or param.grad is None:
            continue
        if name.startswith("product_encoder."):
            product_encoder_params.append(param)
        else:
            other_params.append(param)
    return other_params, product_encoder_params


def _product_smiles_max_len(product_cfg: dict[str, Any], model_cfg: dict[str, Any]) -> int:
    return int(product_cfg.get("smiles_max_len", model_cfg.get("product_smiles_max_len", 512)) or 512)


def _product_smiles_tokenizer(product_cfg: dict[str, Any], model_cfg: dict[str, Any]) -> str:
    return normalize_smiles_tokenizer(
        product_cfg.get("smiles_tokenizer", model_cfg.get("product_smiles_tokenizer", "char"))
    )


def _parse_prefix_list(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        parts = [part.strip() for part in raw.split(",")]
    else:
        parts = [str(part).strip() for part in raw]
    return tuple(dict.fromkeys(part for part in parts if part))


def _configure_product_smiles_vocab(product_cfg: dict[str, Any], model_cfg: dict[str, Any]) -> None:
    tokenizer = _product_smiles_tokenizer(product_cfg, model_cfg)
    if tokenizer != "molecular_transformer":
        return
    vocab_path = (
        product_cfg.get("smiles_vocab_checkpoint")
        or product_cfg.get("molecular_transformer_vocab_checkpoint")
        or model_cfg.get("product_smiles_vocab_checkpoint")
        or model_cfg.get("molecular_transformer_vocab_checkpoint")
    )
    vocab_tokens_path = product_cfg.get(
        "smiles_vocab_tokens_path",
        model_cfg.get("product_smiles_vocab_tokens_path", None),
    )
    raw_tokens = product_cfg.get("smiles_vocab_tokens", model_cfg.get("product_smiles_vocab_tokens", None))
    extra_tokens = product_cfg.get(
        "smiles_vocab_extra_tokens",
        model_cfg.get("product_smiles_vocab_extra_tokens", None),
    )
    field = str(product_cfg.get("smiles_vocab_field", model_cfg.get("product_smiles_vocab_field", "tgt")) or "tgt")
    if vocab_tokens_path:
        configure_molecular_transformer_vocab(
            vocab_tokens_path=Path(str(vocab_tokens_path)),
            extra_tokens=list(extra_tokens) if extra_tokens is not None else None,
            field=field,
        )
    elif vocab_path:
        configure_molecular_transformer_vocab(
            vocab_checkpoint=Path(str(vocab_path)),
            extra_tokens=list(extra_tokens) if extra_tokens is not None else None,
            field=field,
        )
    elif raw_tokens is not None:
        configure_molecular_transformer_vocab(
            tokens=list(raw_tokens),
            extra_tokens=list(extra_tokens) if extra_tokens is not None else None,
            field=field,
        )
    else:
        configure_molecular_transformer_vocab(
            extra_tokens=list(extra_tokens) if extra_tokens is not None else None,
        )


def _product_smiles_memory_mode(product_cfg: dict[str, Any], model_cfg: dict[str, Any]) -> str:
    mode = str(
        product_cfg.get(
            "smiles_memory_mode",
            product_cfg.get("smiles_source_memory_mode", model_cfg.get("product_smiles_memory_mode", "atom_only")),
        )
        or "atom_only"
    ).lower()
    if mode in {"atom", "atoms"}:
        return "atom_only"
    if mode in {"source", "source_only", "reactant", "reactants"}:
        return "source_only"
    if mode in {"hybrid", "concat", "atom_source", "source_atom"}:
        return "hybrid"
    if mode in {"source_primary", "source_primary_graph", "graph_source", "graph_biased_source"}:
        return "source_primary"
    if mode != "atom_only":
        raise ValueError(f"unsupported Product SMILES memory mode: {mode!r}")
    return mode


def _product_smiles_target_mode(product_cfg: dict[str, Any], model_cfg: dict[str, Any] | None = None) -> str:
    return "full_product"


def _product_smiles_source_format(product_cfg: dict[str, Any], model_cfg: dict[str, Any] | None = None) -> str:
    model_cfg = model_cfg or {}
    mode = str(
        product_cfg.get(
            "product_smiles_source_format",
            product_cfg.get("smiles_source_format", model_cfg.get("product_smiles_source_format", "reactants")),
        )
        or "reactants"
    ).lower()
    aliases = {
        "reactant": "reactants",
        "reactants": "reactants",
        "default": "reactants",
        "current": "reactants",
        "separated": "separated",
        "mt": "separated",
        "mt_separated": "separated",
        "molecular_transformer": "separated",
        "opennmt": "separated",
        "mixed": "mixed",
        "mt_mixed": "mixed",
        "molecular_transformer_mixed": "mixed",
    }
    if mode not in aliases:
        raise ValueError(f"unsupported Product SMILES source format: {mode!r}")
    return aliases[mode]


def _canonical_product_smiles_target(products_mapped: str, *, target_mode: str, isomeric: bool = True) -> str:
    return canonical_product_smiles(products_mapped, isomeric=isomeric)


def _product_smiles_targets_from_batch(
    batch: dict[str, Any],
    product_cfg: dict[str, Any] | None = None,
    model_cfg: dict[str, Any] | None = None,
    *,
    require: bool = True,
) -> tuple[list[str], list[bool]]:
    target_mode = _product_smiles_target_mode(product_cfg or {}, model_cfg or {})
    products_raw = batch.get("products_mapped")
    mapped_raw = batch.get("mapped_reaction_smiles")
    bsz = len(products_raw) if isinstance(products_raw, list) else len(mapped_raw) if isinstance(mapped_raw, list) else 0
    if bsz <= 0:
        tensor = batch.get("R_atom_mask")
        if isinstance(tensor, torch.Tensor):
            bsz = int(tensor.shape[0])
    targets: list[str] = []
    has: list[bool] = []
    for idx in range(bsz):
        products_mapped = ""
        if isinstance(products_raw, list) and idx < len(products_raw):
            products_mapped = str(products_raw[idx] or "")
        if not products_mapped and isinstance(mapped_raw, list) and idx < len(mapped_raw):
            mapped = str(mapped_raw[idx] or "")
            if ">>" in mapped:
                products_mapped = mapped.split(">>", 1)[1]
            elif mapped.count(">") == 2:
                products_mapped = mapped.split(">")[2]
        if not products_mapped:
            if require:
                raise RuntimeError(f"missing mapped product SMILES for Product SMILES target at batch index {idx}")
            targets.append("")
            has.append(False)
            continue
        try:
            target = _canonical_product_smiles_target(products_mapped, target_mode=target_mode, isomeric=True)
        except Exception as exc:
            if require:
                raise RuntimeError(
                    "failed to canonicalize mapped product SMILES at "
                    f"batch index {idx} with target_mode={target_mode!r}: {products_mapped!r}"
                ) from exc
            targets.append("")
            has.append(False)
            continue
        targets.append(target)
        has.append(True)
    return targets, has


def _canonical_source_smiles_side(smiles: str, *, isomeric: bool = True) -> str:
    from rdkit import Chem

    text = str(smiles or "").strip()
    if not text:
        return ""

    def _canonical_one(part: str) -> str:
        mol = Chem.MolFromSmiles(str(part))
        if mol is None:
            return ""
        out = Chem.Mol(mol)
        for atom in out.GetAtoms():
            atom.SetAtomMapNum(0)
        Chem.AssignStereochemistry(out, cleanIt=True, force=True)
        return Chem.MolToSmiles(out, isomericSmiles=bool(isomeric), canonical=True)

    whole = _canonical_one(text)
    if whole:
        return whole
    parts = [_canonical_one(part) for part in text.split(".") if str(part).strip()]
    parts = [part for part in parts if part]
    if not parts:
        raise ValueError(f"failed to canonicalize source SMILES side: {smiles!r}")
    return ".".join(sorted(parts))


_SOURCE_ORGANIC_ATOM_TOKENS = {
    "B",
    "C",
    "N",
    "O",
    "P",
    "S",
    "F",
    "I",
    "Cl",
    "Br",
    "Si",
    "Na",
    "Li",
    "Al",
    "Ca",
    "Mg",
    "Zn",
    "Sn",
    "Fe",
    "Cu",
    "Mn",
    "Co",
    "Ni",
    "Se",
    "se",
    "As",
    "as",
    "Hg",
    "Ag",
    "Au",
    "Pt",
    "Pd",
    "Pb",
    "Bi",
    "Sb",
    "Te",
    "b",
    "c",
    "n",
    "o",
    "p",
    "s",
}


def _source_token_is_atom(token: str) -> bool:
    text = str(token)
    return text in _SOURCE_ORGANIC_ATOM_TOKENS or (text.startswith("[") and text.endswith("]") and len(text) > 2)


def _parse_smiles_atom_output_order(mol: Any) -> list[int]:
    if not mol.HasProp("_smilesAtomOutputOrder"):
        return []
    return [int(item) for item in re.findall(r"\d+", str(mol.GetProp("_smilesAtomOutputOrder")))]


def _canonical_source_smiles_side_with_token_atom_maps(
    smiles: str,
    *,
    tokenizer: str,
    isomeric: bool = True,
) -> tuple[str, list[tuple[int, ...]]]:
    from rdkit import Chem

    text = str(smiles or "").strip()
    if not text:
        return "", []

    def _canonical_one(part: str) -> tuple[str, list[tuple[int, ...]]] | None:
        part_text = str(part)
        explicit_h_maps_by_neighbor: dict[int, list[int]] = {}
        try:
            parser_params = Chem.SmilesParserParams()
            parser_params.removeHs = False
            full_mol = Chem.MolFromSmiles(part_text, parser_params)
        except Exception:
            full_mol = None
        if full_mol is not None:
            for atom in full_mol.GetAtoms():
                if int(atom.GetAtomicNum()) != 1 or int(atom.GetAtomMapNum()) <= 0 or int(atom.GetDegree()) != 1:
                    continue
                neighbor = atom.GetNeighbors()[0]
                neighbor_map = int(neighbor.GetAtomMapNum())
                if neighbor_map > 0:
                    explicit_h_maps_by_neighbor.setdefault(neighbor_map, []).append(int(atom.GetAtomMapNum()))
        mol = Chem.MolFromSmiles(part_text)
        if mol is None:
            return None
        atom_maps = [int(atom.GetAtomMapNum()) for atom in mol.GetAtoms()]
        out = Chem.Mol(mol)
        for atom in out.GetAtoms():
            atom.SetAtomMapNum(0)
        Chem.AssignStereochemistry(out, cleanIt=True, force=True)
        canonical = Chem.MolToSmiles(out, isomericSmiles=bool(isomeric), canonical=True)
        order = _parse_smiles_atom_output_order(out)
        tokens = tokenize_product_smiles(canonical, tokenizer=tokenizer)
        groups: list[tuple[int, ...]] = []
        atom_cursor = 0
        for token in tokens:
            if _source_token_is_atom(token):
                amap = 0
                if atom_cursor < len(order):
                    atom_idx = int(order[atom_cursor])
                    if 0 <= atom_idx < len(atom_maps):
                        amap = int(atom_maps[atom_idx])
                if amap > 0:
                    maps = [amap, *explicit_h_maps_by_neighbor.get(amap, ())]
                    groups.append(tuple(dict.fromkeys(int(item) for item in maps if int(item) > 0)))
                else:
                    groups.append(())
                atom_cursor += 1
            else:
                groups.append(())
        if atom_cursor != len(order):
            groups = [() for _ in tokens]
        return canonical, groups

    whole = _canonical_one(text)
    if whole is not None and whole[0]:
        return whole

    parts: list[tuple[str, list[tuple[int, ...]]]] = []
    for raw_part in text.split("."):
        part = str(raw_part or "").strip()
        if not part:
            continue
        parsed = _canonical_one(part)
        if parsed is not None and parsed[0]:
            parts.append(parsed)
    if not parts:
        raise ValueError(f"failed to canonicalize source SMILES side: {smiles!r}")
    parts = sorted(parts, key=lambda item: item[0])
    out_smiles: list[str] = []
    out_groups: list[tuple[int, ...]] = []
    for idx, (part_smiles, part_groups) in enumerate(parts):
        if idx > 0:
            out_smiles.append(".")
            out_groups.append(())
        out_smiles.append(part_smiles)
        out_groups.extend(part_groups)
    return "".join(out_smiles), out_groups


def _reactant_smiles_source_with_token_atom_maps(
    reactants_mapped: str,
    reagents_mapped: str = "",
    *,
    tokenizer: str,
    source_format: str = "reactants",
) -> tuple[str, list[tuple[int, ...]]]:
    normalized_format = _product_smiles_source_format({"smiles_source_format": source_format})
    if normalized_format == "mixed" and str(reagents_mapped or "").strip():
        return _canonical_source_smiles_side_with_token_atom_maps(
            f"{reactants_mapped}.{reagents_mapped}",
            tokenizer=tokenizer,
            isomeric=True,
        )
    source, groups = _canonical_source_smiles_side_with_token_atom_maps(
        reactants_mapped,
        tokenizer=tokenizer,
        isomeric=True,
    )
    if normalized_format == "separated":
        reagent_source = ""
        reagent_groups: list[tuple[int, ...]] = []
        if str(reagents_mapped or "").strip():
            reagent_source, reagent_groups = _canonical_source_smiles_side_with_token_atom_maps(
                reagents_mapped,
                tokenizer=tokenizer,
                isomeric=True,
            )
        source = f"{source}>{reagent_source}"
        groups = [*groups, (), *reagent_groups]
    return source, groups


def _join_reactant_reagent_source(
    reactants_mapped: str,
    reagents_mapped: str,
    *,
    source_format: str,
) -> str:
    normalized_format = _product_smiles_source_format({"smiles_source_format": source_format})
    if normalized_format == "mixed" and str(reagents_mapped or "").strip():
        return _canonical_source_smiles_side(f"{reactants_mapped}.{reagents_mapped}", isomeric=True)
    source = _canonical_source_smiles_side(reactants_mapped, isomeric=True)
    if normalized_format == "separated":
        reagent_source = ""
        if str(reagents_mapped or "").strip():
            reagent_source = _canonical_source_smiles_side(reagents_mapped, isomeric=True)
        source = f"{source}>{reagent_source}"
    return source


def _split_mapped_source_fields(
    batch: dict[str, Any],
    idx: int,
    *,
    source_raw: Any,
    reactants_raw: Any,
    reagents_raw: Any,
    mapped_raw: Any,
) -> tuple[str, str]:
    reactants_mapped = ""
    reagents_mapped = ""
    if isinstance(source_raw, list) and idx < len(source_raw):
        mapped_source = str(source_raw[idx] or "")
        if ">" in mapped_source:
            parts = mapped_source.split(">")
            reactants_mapped = parts[0]
            reagents_mapped = parts[1] if len(parts) > 1 else ""
        else:
            reactants_mapped = mapped_source
    if isinstance(reactants_raw, list) and idx < len(reactants_raw):
        reactants_mapped = reactants_mapped or str(reactants_raw[idx] or "")
    if isinstance(reagents_raw, list) and idx < len(reagents_raw):
        reagents_mapped = reagents_mapped or str(reagents_raw[idx] or "")
    if (not reactants_mapped or not reagents_mapped) and isinstance(mapped_raw, list) and idx < len(mapped_raw):
        mapped = str(mapped_raw[idx] or "")
        if ">>" in mapped:
            mapped_reactants = mapped.split(">>", 1)[0]
            reactants_mapped = reactants_mapped or mapped_reactants
        elif mapped.count(">") == 2:
            parts = mapped.split(">")
            reactants_mapped = reactants_mapped or parts[0]
            reagents_mapped = reagents_mapped or parts[1]
    return reactants_mapped, reagents_mapped


def _source_batch_size_from_fields(
    batch: dict[str, Any],
    *,
    source_raw: Any,
    reactants_raw: Any,
    mapped_raw: Any,
) -> int:
    bsz = (
        len(source_raw)
        if isinstance(source_raw, list)
        else len(reactants_raw)
        if isinstance(reactants_raw, list)
        else len(mapped_raw)
        if isinstance(mapped_raw, list)
        else 0
    )
    if bsz <= 0:
        tensor = batch.get("R_atom_mask")
        if isinstance(tensor, torch.Tensor):
            bsz = int(tensor.shape[0])
    return int(bsz)


def _source_token_atom_mask_from_groups(
    token_groups: list[tuple[int, ...]],
    atom_maps: torch.Tensor | None,
    *,
    max_len: int,
    n_atoms: int,
) -> torch.Tensor:
    out = torch.zeros((int(max_len), int(n_atoms)), dtype=torch.bool)
    if atom_maps is None or n_atoms <= 0:
        return out
    atom_map_row = atom_maps.detach().cpu().long().view(-1)
    limit = min(int(max_len), len(token_groups))
    for pos in range(limit):
        maps = {int(item) for item in token_groups[pos] if int(item) > 0}
        if not maps:
            continue
        for atom_idx, atom_map in enumerate(atom_map_row[:n_atoms].tolist()):
            if int(atom_map) in maps:
                out[pos, atom_idx] = True
    return out


def _randomize_smiles_side(smiles: str, *, isomeric: bool = True, shuffle_components: bool = True) -> str:
    from rdkit import Chem

    text = str(smiles or "").strip()
    if not text:
        return ""

    def _randomize_component_list(side: str) -> str:
        parts: list[str] = []
        for raw_part in str(side or "").split("."):
            part = str(raw_part or "").strip()
            if not part:
                continue
            mol = Chem.MolFromSmiles(part)
            if mol is None:
                return ""
            out = Chem.Mol(mol)
            for atom in out.GetAtoms():
                atom.SetAtomMapNum(0)
            Chem.AssignStereochemistry(out, cleanIt=True, force=True)
            randomized = Chem.MolToSmiles(
                out,
                isomericSmiles=bool(isomeric),
                canonical=False,
                doRandom=True,
            )
            if not randomized:
                return ""
            parts.append(str(randomized))
        if not parts:
            return ""
        if bool(shuffle_components) and len(parts) > 1:
            order = np.random.permutation(len(parts))
            parts = [parts[int(i)] for i in order]
        return ".".join(parts)

    if ">" in text:
        sides = text.split(">")
        randomized_sides = [_randomize_component_list(side) for side in sides]
        if all(part or not str(raw).strip() for part, raw in zip(randomized_sides, sides)):
            return ">".join(randomized_sides)
        return text
    randomized = _randomize_component_list(text)
    return randomized or text


def _maybe_randomize_smiles_for_training(
    smiles: str,
    *,
    enabled: bool,
    probability: float,
    shuffle_components: bool,
) -> str:
    if not bool(enabled):
        return str(smiles)
    prob = max(0.0, min(1.0, float(probability)))
    if prob <= 0.0:
        return str(smiles)
    if prob < 1.0 and float(np.random.random()) >= prob:
        return str(smiles)
    return _randomize_smiles_side(str(smiles), isomeric=True, shuffle_components=bool(shuffle_components))


def _reactant_smiles_sources_from_batch(
    batch: dict[str, Any],
    *,
    source_format: str = "reactants",
    require: bool = True,
) -> tuple[list[str], list[bool]]:
    reactants_raw = batch.get("reactants_mapped")
    reagents_raw = batch.get("reagents_mapped")
    source_raw = batch.get("product_smiles_source_mapped")
    mapped_raw = batch.get("mapped_reaction_smiles")
    bsz = _source_batch_size_from_fields(
        batch,
        source_raw=source_raw,
        reactants_raw=reactants_raw,
        mapped_raw=mapped_raw,
    )
    sources: list[str] = []
    has: list[bool] = []
    for idx in range(bsz):
        reactants_mapped, reagents_mapped = _split_mapped_source_fields(
            batch,
            idx,
            source_raw=source_raw,
            reactants_raw=reactants_raw,
            reagents_raw=reagents_raw,
            mapped_raw=mapped_raw,
        )
        if not reactants_mapped:
            if require:
                raise RuntimeError(f"missing mapped reactant SMILES for Product SMILES source at batch index {idx}")
            sources.append("")
            has.append(False)
            continue
        try:
            source = _join_reactant_reagent_source(
                reactants_mapped,
                reagents_mapped,
                source_format=source_format,
            )
        except Exception as exc:
            if require:
                raise RuntimeError(
                    "failed to canonicalize mapped Product SMILES source at "
                    f"batch index {idx}: reactants={reactants_mapped!r} reagents={reagents_mapped!r}"
                ) from exc
            sources.append("")
            has.append(False)
            continue
        sources.append(source)
        has.append(True)
    return sources, has


def _reactant_smiles_sources_with_token_atom_maps_from_batch(
    batch: dict[str, Any],
    *,
    tokenizer: str,
    source_format: str = "reactants",
    require: bool = True,
) -> tuple[list[str], list[bool], list[list[tuple[int, ...]]]]:
    reactants_raw = batch.get("reactants_mapped")
    reagents_raw = batch.get("reagents_mapped")
    source_raw = batch.get("product_smiles_source_mapped")
    mapped_raw = batch.get("mapped_reaction_smiles")
    bsz = _source_batch_size_from_fields(
        batch,
        source_raw=source_raw,
        reactants_raw=reactants_raw,
        mapped_raw=mapped_raw,
    )
    sources: list[str] = []
    has: list[bool] = []
    groups: list[list[tuple[int, ...]]] = []
    for idx in range(bsz):
        reactants_mapped, reagents_mapped = _split_mapped_source_fields(
            batch,
            idx,
            source_raw=source_raw,
            reactants_raw=reactants_raw,
            reagents_raw=reagents_raw,
            mapped_raw=mapped_raw,
        )
        if not reactants_mapped:
            if require:
                raise RuntimeError(f"missing mapped reactant SMILES for Product SMILES source at batch index {idx}")
            sources.append("")
            has.append(False)
            groups.append([])
            continue
        try:
            source, token_groups = _reactant_smiles_source_with_token_atom_maps(
                reactants_mapped,
                reagents_mapped,
                tokenizer=tokenizer,
                source_format=source_format,
            )
        except Exception as exc:
            if require:
                raise RuntimeError(
                    "failed to canonicalize mapped Product SMILES source with token atom maps at "
                    f"batch index {idx}: reactants={reactants_mapped!r} reagents={reagents_mapped!r}"
                ) from exc
            sources.append("")
            has.append(False)
            groups.append([])
            continue
        sources.append(source)
        has.append(True)
        groups.append(token_groups)
    return sources, has, groups


def _product_source_kinds_from_batch(batch: dict[str, Any], bsz: int) -> list[str]:
    data_sources = batch.get("data_source")
    mix_sources = batch.get("mix_source")
    feature_sources = batch.get("product_feature_source")
    kinds: list[str] = []
    for idx in range(int(bsz)):
        texts: list[str] = []
        for raw in (data_sources, mix_sources, feature_sources):
            if isinstance(raw, list) and idx < len(raw):
                texts.append(str(raw[idx]).lower())
        joined = " ".join(texts)
        if "uspto" in joined or "mit" in joined:
            kinds.append("uspto_mit")
        elif "rgd" in joined or "ts_datahub" in joined:
            kinds.append("rgd1")
        else:
            kinds.append("enzyme")
    return kinds


def _product_ts_guide_allowed_from_batch(
    batch: dict[str, Any],
    product_cfg: dict[str, Any],
    bsz: int,
) -> tuple[list[str], torch.Tensor] | None:
    if not bool(product_cfg.get("source_aware_ts_guide", False)) and "ts_guide_allowed_sources" not in product_cfg:
        return None
    kinds = _product_source_kinds_from_batch(batch, bsz)
    allowed_raw = product_cfg.get("ts_guide_allowed_sources", product_cfg.get("ts_guide_allowed_source_kinds", ("enzyme",)))
    allowed_sources = {item.lower() for item in _parse_prefix_list(allowed_raw)}
    if not allowed_sources:
        allowed_sources = {"enzyme"}
    alias = {
        "enzyme_q15": "enzyme",
        "zympro": "enzyme",
        "mit": "uspto_mit",
        "uspto": "uspto_mit",
        "uspto-mit": "uspto_mit",
        "rgd": "rgd1",
    }
    expanded = set(allowed_sources)
    expanded.update(alias.get(item, item) for item in allowed_sources)
    allowed = [kind.lower() in expanded for kind in kinds]
    return kinds, torch.tensor(allowed, dtype=torch.bool)


def ensure_product_smiles_batch_labels(
    batch: dict[str, Any],
    product_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    *,
    is_train: bool = False,
) -> dict[str, Any]:
    memory_mode = _product_smiles_memory_mode(product_cfg, model_cfg)
    use_token_encoder = bool(
        product_cfg.get(
            "smiles_token_encoder",
            product_cfg.get("token_encoder", model_cfg.get("use_product_smiles_token_encoder", False)),
        )
    )
    need_source = memory_mode in {"source_only", "hybrid", "concat", "source_primary"} or bool(
        product_cfg.get(
            "build_source_smiles_for_atom_adapter",
            product_cfg.get(
                "smiles_build_source_for_atom_adapter",
                product_cfg.get("smiles_atom_source_adapter", model_cfg.get("use_product_atom_source_adapter", False)),
            ),
        )
    ) or use_token_encoder
    need_source_atom_mask = (
        memory_mode == "source_primary"
        or bool(product_cfg.get("smiles_source_token_atom_mask", product_cfg.get("source_token_atom_mask", False)))
        or bool(model_cfg.get("product_smiles_token_encoder_atom_init", False))
        or bool(model_cfg.get("product_smiles_token_ts_pair_bias", False))
        or bool(model_cfg.get("product_smiles_token_enzyme_pair_bias", False))
    )
    has_product_labels = "product_smiles_token_id" in batch and "product_smiles_valid_mask" in batch
    has_source_labels = "reactant_smiles_token_id" in batch and "reactant_smiles_valid_mask" in batch
    has_source_atom_mask = "reactant_smiles_token_atom_mask" in batch
    if has_product_labels and (not need_source or has_source_labels) and (not need_source_atom_mask or has_source_atom_mask):
        if "product_ts_guide_allowed" in batch:
            return batch
        bsz_existing = int(batch["R_atom_mask"].shape[0]) if isinstance(batch.get("R_atom_mask"), torch.Tensor) else 0
        guide_allowed_existing = _product_ts_guide_allowed_from_batch(batch, product_cfg, bsz_existing)
        if guide_allowed_existing is None:
            return batch
        source_kinds_existing, allowed_tensor_existing = guide_allowed_existing
        out_existing = dict(batch)
        out_existing["product_smiles_source_kind"] = source_kinds_existing
        out_existing["product_ts_guide_allowed"] = allowed_tensor_existing
        return out_existing
    max_len = _product_smiles_max_len(product_cfg, model_cfg)
    tokenizer = _product_smiles_tokenizer(product_cfg, model_cfg)
    source_format = _product_smiles_source_format(product_cfg, model_cfg)
    canonical_cache_required = bool(
        product_cfg.get(
            "smiles_canonical_cache_required",
            model_cfg.get("product_smiles_canonical_cache_required", False),
        )
    )
    strict_max_len = bool(product_cfg.get("smiles_strict_max_len", True))
    source_strict_max_len = bool(product_cfg.get("smiles_source_strict_max_len", strict_max_len))
    require = bool(product_cfg.get("require_smiles_labels", True))
    bsz = int(batch["R_atom_mask"].shape[0]) if isinstance(batch.get("R_atom_mask"), torch.Tensor) else 0
    cached_targets_raw = batch.get("product_smiles_cached_target")
    cached_targets_available = bool(
        isinstance(cached_targets_raw, list)
        and len(cached_targets_raw) == bsz
        and all(str(item or "") for item in cached_targets_raw)
    )
    if not has_product_labels and cached_targets_available:
        targets = [str(item) for item in cached_targets_raw]
        has = [True] * bsz
    elif not has_product_labels:
        if canonical_cache_required:
            work_ids = batch.get("work_id")
            raise RuntimeError(
                "missing required cached Product SMILES targets for batch "
                f"work_ids={list(work_ids) if isinstance(work_ids, list) else work_ids}"
            )
        targets, has = _product_smiles_targets_from_batch(batch, product_cfg, model_cfg, require=require)
    else:
        targets, has = [], []
    train_augment = bool(
        is_train
        and product_cfg.get(
            "smiles_train_augmentation",
            product_cfg.get("smiles_train_augment", product_cfg.get("smiles_augmentation", False)),
        )
    )
    augment_shuffle_components = bool(product_cfg.get("smiles_train_augment_shuffle_components", True))
    target_augment_prob = float(
        product_cfg.get(
            "smiles_train_augment_target_prob",
            product_cfg.get("smiles_train_augmentation_target_prob", 1.0),
        )
        or 0.0
    )
    source_augment_prob = float(
        product_cfg.get(
            "smiles_train_augment_source_prob",
            product_cfg.get("smiles_train_augmentation_source_prob", 1.0),
        )
        or 0.0
    )
    if canonical_cache_required and train_augment:
        raise RuntimeError("SMILES augmentation is incompatible with required canonical-cache labels")
    token_rows: list[torch.Tensor] = []
    mask_rows: list[torch.Tensor] = []
    out = dict(batch)
    bsz = int(batch["R_atom_mask"].shape[0]) if isinstance(batch.get("R_atom_mask"), torch.Tensor) else len(targets)
    guide_allowed = _product_ts_guide_allowed_from_batch(batch, product_cfg, bsz)
    if guide_allowed is not None:
        source_kinds, allowed_tensor = guide_allowed
        out["product_smiles_source_kind"] = source_kinds
        out["product_ts_guide_allowed"] = allowed_tensor
    if not has_product_labels:
        for idx, target in enumerate(targets):
            if not has[idx]:
                token_rows.append(torch.zeros((max_len,), dtype=torch.long))
                mask_rows.append(torch.zeros((max_len,), dtype=torch.bool))
                continue
            target = _maybe_randomize_smiles_for_training(
                target,
                enabled=train_augment,
                probability=target_augment_prob,
                shuffle_components=augment_shuffle_components,
            )
            targets[idx] = target
            token_id, valid_mask = encode_product_smiles(
                target,
                max_len=max_len,
                strict=strict_max_len,
                tokenizer=tokenizer,
            )
            token_rows.append(token_id)
            mask_rows.append(valid_mask)
        out["product_smiles_token_id"] = torch.stack(token_rows, dim=0)
        out["product_smiles_valid_mask"] = torch.stack(mask_rows, dim=0)
        out["product_smiles_has_supervision"] = torch.tensor(has, dtype=torch.bool)
        out["product_smiles_target"] = targets
    if need_source and (not has_source_labels or (need_source_atom_mask and not has_source_atom_mask)):
        source_token_groups: list[list[tuple[int, ...]]] | None = None
        cached_sources_raw = batch.get("reactant_smiles_cached_source")
        cached_groups_raw = batch.get("reactant_smiles_cached_token_atom_maps")
        cached_sources_available = bool(
            isinstance(cached_sources_raw, list)
            and len(cached_sources_raw) == bsz
            and all(str(item or "") for item in cached_sources_raw)
            and isinstance(cached_groups_raw, list)
            and len(cached_groups_raw) == bsz
        )
        if cached_sources_available:
            sources = [str(item) for item in cached_sources_raw]
            source_has = [True] * bsz
            source_token_groups = [
                [tuple(int(atom_map) for atom_map in group) for group in groups]
                for groups in cached_groups_raw
            ]
            for idx, source in enumerate(sources):
                expected_tokens = len(tokenize_product_smiles(source, tokenizer=tokenizer))
                if len(source_token_groups[idx]) != expected_tokens:
                    raise RuntimeError(
                        "cached reactant SMILES token-atom group length mismatch for "
                        f"work_id={batch.get('work_id', [None] * bsz)[idx]}: "
                        f"groups={len(source_token_groups[idx])} tokens={expected_tokens}"
                    )
        elif canonical_cache_required:
            work_ids = batch.get("work_id")
            raise RuntimeError(
                "missing required cached reactant SMILES source/token-atom groups for batch "
                f"work_ids={list(work_ids) if isinstance(work_ids, list) else work_ids}"
            )
        elif need_source_atom_mask:
            sources, source_has, source_token_groups = _reactant_smiles_sources_with_token_atom_maps_from_batch(
                batch,
                tokenizer=tokenizer,
                source_format=source_format,
                require=require,
            )
        else:
            sources, source_has = _reactant_smiles_sources_from_batch(
                batch,
                source_format=source_format,
                require=require,
            )
        source_rows: list[torch.Tensor] = []
        source_mask_rows: list[torch.Tensor] = []
        source_atom_mask_rows: list[torch.Tensor] = []
        atom_maps = batch.get("atom_map")
        atom_map_tensor = atom_maps if isinstance(atom_maps, torch.Tensor) else None
        n_atoms = int(batch["R_atom_mask"].shape[1]) if isinstance(batch.get("R_atom_mask"), torch.Tensor) else 0
        for idx, source in enumerate(sources):
            if not source_has[idx]:
                if not has_source_labels:
                    source_rows.append(torch.zeros((max_len,), dtype=torch.long))
                    source_mask_rows.append(torch.zeros((max_len,), dtype=torch.bool))
                if need_source_atom_mask:
                    source_atom_mask_rows.append(torch.zeros((max_len, n_atoms), dtype=torch.bool))
                continue
            if not need_source_atom_mask:
                source = _maybe_randomize_smiles_for_training(
                    source,
                    enabled=train_augment,
                    probability=source_augment_prob,
                    shuffle_components=augment_shuffle_components,
                )
            sources[idx] = source
            if not has_source_labels:
                token_id, valid_mask = encode_product_smiles(
                    source,
                    max_len=max_len,
                    strict=source_strict_max_len,
                    tokenizer=tokenizer,
                )
                source_rows.append(token_id)
                source_mask_rows.append(valid_mask)
            if need_source_atom_mask:
                groups = source_token_groups[idx] if source_token_groups is not None and idx < len(source_token_groups) else []
                token_groups = [(), *groups, ()]
                atom_map_row = atom_map_tensor[idx] if atom_map_tensor is not None and idx < int(atom_map_tensor.shape[0]) else None
                source_atom_mask_rows.append(
                    _source_token_atom_mask_from_groups(
                        token_groups,
                        atom_map_row,
                        max_len=max_len,
                        n_atoms=n_atoms,
                    )
                )
        if not has_source_labels:
            out["reactant_smiles_token_id"] = torch.stack(source_rows, dim=0)
            out["reactant_smiles_valid_mask"] = torch.stack(source_mask_rows, dim=0)
            out["reactant_smiles_has_source"] = torch.tensor(source_has, dtype=torch.bool)
            out["reactant_smiles_source"] = sources
        elif "reactant_smiles_source" not in out:
            out["reactant_smiles_source"] = sources
        if need_source_atom_mask:
            out["reactant_smiles_token_atom_mask"] = torch.stack(source_atom_mask_rows, dim=0)
    return out


class ProductSMILESLabelCollate:
    def __init__(self, product_cfg: dict[str, Any], model_cfg: dict[str, Any], *, is_train: bool = False) -> None:
        self.product_cfg = dict(product_cfg)
        self.model_cfg = dict(model_cfg)
        self.is_train = bool(is_train)

    def __call__(self, samples: list[dict[str, Any]]) -> dict[str, Any]:
        batch = q15_stage1_collate(samples)
        return ensure_product_smiles_batch_labels(batch, self.product_cfg, self.model_cfg, is_train=self.is_train)


def _product_rc_targets_from_bonds_and_charge(
    batch: dict[str, Any],
    *,
    device: torch.device,
    n_atoms: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    atom_src = batch.get("R_atom_mask")
    if isinstance(atom_src, torch.Tensor):
        atom_valid = atom_src.to(device=device).bool()[:, :n_atoms]
    else:
        p_bond_src = batch.get("P_bond_type_matrix")
        bsz = int(p_bond_src.shape[0]) if isinstance(p_bond_src, torch.Tensor) else 0
        atom_valid = torch.ones((bsz, n_atoms), device=device, dtype=torch.bool)
    rc_target = torch.zeros_like(atom_valid, dtype=torch.bool)
    if "P_bond_type_matrix" in batch:
        p_bond = batch["P_bond_type_matrix"].to(device=device).long()[:, :n_atoms, :n_atoms]
        r_bond_src = batch.get("R_bond_type_matrix")
        if isinstance(r_bond_src, torch.Tensor):
            r_bond = r_bond_src.to(device=device).long()[:, :n_atoms, :n_atoms]
        else:
            r_bond = torch.zeros_like(p_bond)
        pair_valid = make_offdiag_mask(atom_valid)
        changed = (p_bond != r_bond) & pair_valid
        rc_target = rc_target | changed.any(dim=1) | changed.any(dim=2)
    if "formal_charge" in batch and "product_formal_charge" in batch:
        r_charge = batch["formal_charge"].to(device=device).long()[:, :n_atoms]
        p_charge = batch["product_formal_charge"].to(device=device).long()[:, :n_atoms]
        rc_target = rc_target | ((r_charge != p_charge) & atom_valid)
    return rc_target, atom_valid


_PRODUCT_SMILES_TOKEN_WEIGHT_CACHE: dict[tuple[int, str, float, float], torch.Tensor] = {}


def _product_smiles_token_loss_weights(
    *,
    vocab_size: int,
    tokenizer: str | None,
    chiral_weight: float,
    bond_stereo_weight: float,
) -> torch.Tensor:
    mode = normalize_smiles_tokenizer(tokenizer)
    key = (int(vocab_size), mode, float(chiral_weight), float(bond_stereo_weight))
    cached = _PRODUCT_SMILES_TOKEN_WEIGHT_CACHE.get(key)
    if cached is not None:
        return cached
    weights = torch.ones((int(vocab_size),), dtype=torch.float32)
    for token_id in range(int(vocab_size)):
        text = product_smiles_token_text(token_id, tokenizer=mode)
        weight = 1.0
        if "@" in text:
            weight = max(weight, float(chiral_weight))
        if "/" in text or "\\" in text:
            weight = max(weight, float(bond_stereo_weight))
        weights[token_id] = float(weight)
    _PRODUCT_SMILES_TOKEN_WEIGHT_CACHE[key] = weights
    return weights


def _flip_product_smiles_chiral_markers(smiles: str) -> str:
    changed = False

    def _flip(match: re.Match[str]) -> str:
        nonlocal changed
        token = match.group(0)
        if "@" not in token:
            return token
        changed = True
        return token.replace("@@", "\x00").replace("@", "@@").replace("\x00", "@")

    out = re.sub(r"\[[^\]]+\]", _flip, str(smiles))
    return out if changed else str(smiles)


def _strip_product_smiles_chiral_markers(smiles: str) -> str:
    changed = False

    def _strip(match: re.Match[str]) -> str:
        nonlocal changed
        token = match.group(0)
        if "@" not in token:
            return token
        changed = True
        return token.replace("@@", "").replace("@", "")

    out = re.sub(r"\[[^\]]+\]", _strip, str(smiles))
    return out if changed else str(smiles)


def _strip_product_smiles_bond_stereo(smiles: str) -> str:
    text = str(smiles)
    return text.replace("/", "").replace("\\", "")


def _flip_product_smiles_bond_stereo(smiles: str) -> str:
    return str(smiles).replace("/", "\x00").replace("\\", "/").replace("\x00", "\\")


def _product_smiles_source_text_from_batch(
    batch: dict[str, Any],
    idx: int,
    *,
    tokenizer: str,
) -> str:
    sources = batch.get("reactant_smiles_source")
    if isinstance(sources, list) and idx < len(sources):
        return str(sources[idx])
    source_ids = batch.get("reactant_smiles_token_id")
    if isinstance(source_ids, torch.Tensor) and idx < int(source_ids.shape[0]):
        return decode_product_smiles_token_ids(source_ids[idx, 1:], tokenizer=tokenizer)
    return ""


def _product_smiles_candidate_negative_texts(
    *,
    gold: str,
    source: str,
    modes: tuple[str, ...],
    max_negatives: int,
) -> list[str]:
    gold_text = str(gold)
    gold_canonical = _canonicalize_generated_smiles(gold_text) or gold_text
    out: list[str] = []
    seen = {gold_text, gold_canonical}

    def _add(candidate: str) -> None:
        if len(out) >= int(max_negatives):
            return
        text = str(candidate)
        if not text or text == gold_text or text in seen:
            return
        canonical = _canonicalize_generated_smiles(text)
        if canonical is not None and canonical == gold_canonical:
            return
        key = canonical if canonical is not None else text
        if key in seen:
            return
        seen.add(text)
        seen.add(key)
        out.append(text)

    for raw_mode in modes:
        mode = str(raw_mode or "").strip().lower()
        if mode in {"flip_chiral", "chiral_flip", "stereo_flip"}:
            _add(_flip_product_smiles_chiral_markers(gold_text))
        elif mode in {"strip_chiral", "drop_chiral", "remove_chiral"}:
            _add(_strip_product_smiles_chiral_markers(gold_text))
        elif mode in {"strip_bond_stereo", "drop_bond_stereo", "remove_bond_stereo"}:
            _add(_strip_product_smiles_bond_stereo(gold_text))
        elif mode in {"flip_bond_stereo", "bond_stereo_flip"}:
            _add(_flip_product_smiles_bond_stereo(gold_text))
        elif mode in {"strip_stereo", "drop_stereo", "remove_stereo"}:
            _add(_strip_product_smiles_bond_stereo(_strip_product_smiles_chiral_markers(gold_text)))
        elif mode in {"source", "reactant", "reactants"}:
            _add(source)
        elif mode in {"source_lhs", "reactant_lhs", "reactants_lhs"}:
            _add(source.split(">", 1)[0])
        if len(out) >= int(max_negatives):
            break
    return out


_PRODUCT_SMILES_CANDIDATE_CACHE: dict[str, dict[int, tuple[str, ...]]] = {}


def _candidate_cache_paths(raw_path: Any) -> list[Path]:
    text = str(raw_path or "").strip()
    if not text:
        return []
    parts = [part.strip() for part in text.split(",") if part.strip()]
    out: list[Path] = []
    for part in parts:
        if any(ch in part for ch in "*?[]"):
            out.extend(Path(match) for match in sorted(globlib.glob(part)))
            continue
        path = Path(part)
        if path.is_dir():
            out.extend(sorted(path.glob("*.jsonl")))
            continue
        if path.exists():
            out.append(path)
            continue
        parent = path.parent if str(path.parent) else Path(".")
        pattern = f"{path.stem}.rank*{path.suffix}"
        out.extend(sorted(parent.glob(pattern)))
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in out:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(path)
    return unique


def _load_product_smiles_candidate_cache(raw_path: Any, *, field: str = "candidates") -> dict[int, tuple[str, ...]]:
    cache_key = f"{raw_path}|{field}"
    cached = _PRODUCT_SMILES_CANDIDATE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    rows: dict[int, list[str]] = {}
    for path in _candidate_cache_paths(raw_path):
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                work_id = row.get("work_id")
                if work_id is None:
                    continue
                try:
                    wid = int(work_id)
                except (TypeError, ValueError):
                    continue
                raw_candidates = row.get(field)
                if raw_candidates is None and field != "candidates":
                    raw_candidates = row.get("candidates")
                if not isinstance(raw_candidates, list):
                    continue
                bucket = rows.setdefault(wid, [])
                for candidate in raw_candidates:
                    text = "" if candidate is None else str(candidate)
                    if text:
                        bucket.append(text)
    out: dict[int, tuple[str, ...]] = {}
    for wid, candidates in rows.items():
        seen: set[str] = set()
        unique: list[str] = []
        for candidate in candidates:
            key = _canonicalize_generated_smiles(candidate) or candidate
            if key in seen:
                continue
            seen.add(key)
            unique.append(candidate)
        out[wid] = tuple(unique)
    _PRODUCT_SMILES_CANDIDATE_CACHE[cache_key] = out
    return out


def _work_ids_from_batch(batch: dict[str, Any], batch_size: int) -> list[int | None]:
    raw = batch.get("work_id")
    if isinstance(raw, torch.Tensor):
        vals = raw.detach().cpu().reshape(-1).tolist()
        return [int(v) for v in vals[:batch_size]]
    if isinstance(raw, list):
        out: list[int | None] = []
        for value in raw[:batch_size]:
            try:
                out.append(int(value))
            except (TypeError, ValueError):
                out.append(None)
        return out
    return [None for _ in range(batch_size)]


def _build_product_smiles_candidate_scorer_batch(
    batch: dict[str, Any],
    loss_cfg: dict[str, Any],
    *,
    device: torch.device,
    max_len: int,
    tokenizer: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    targets = batch.get("product_smiles_target")
    if not isinstance(targets, list):
        token_ids = batch.get("product_smiles_token_id")
        valid_mask = batch.get("product_smiles_valid_mask")
        if not isinstance(token_ids, torch.Tensor) or not isinstance(valid_mask, torch.Tensor):
            return None
        targets = [
            decode_product_smiles_token_ids(token_ids[idx, 1:], tokenizer=tokenizer)
            for idx in range(int(token_ids.shape[0]))
        ]
    has = batch.get("product_smiles_has_supervision")
    if isinstance(has, torch.Tensor):
        has_mask = has.detach().cpu().bool().tolist()
    else:
        has_mask = [bool(str(target)) for target in targets]
    max_negatives = max(0, int(loss_cfg.get("product_smiles_candidate_scorer_max_negatives", 4) or 0))
    if max_negatives <= 0:
        return None
    cache_path = (
        loss_cfg.get("product_smiles_candidate_cache_path")
        or loss_cfg.get("product_smiles_beam_candidate_cache_path")
    )
    cache_field = str(loss_cfg.get("product_smiles_candidate_cache_field", "candidates") or "candidates")
    candidate_cache = _load_product_smiles_candidate_cache(cache_path, field=cache_field) if cache_path else {}
    cache_only = bool(loss_cfg.get("product_smiles_candidate_cache_only", False))
    include_gold = bool(loss_cfg.get("product_smiles_candidate_cache_include_gold", True))
    modes = _parse_prefix_list(
        loss_cfg.get(
            "product_smiles_candidate_scorer_negatives",
            "flip_chiral,strip_chiral,strip_bond_stereo,source_lhs",
        )
    )
    if not modes and not candidate_cache:
        return None
    slots = 1 + int(max_negatives)
    batch_size = len(targets)
    candidate_ids = torch.full((batch_size, slots, max_len), SMILES_PAD_TOKEN_ID, dtype=torch.long)
    candidate_valid = torch.zeros((batch_size, slots, max_len), dtype=torch.bool)
    labels = torch.zeros((batch_size, slots), dtype=torch.float32)
    slot_mask = torch.zeros((batch_size, slots), dtype=torch.bool)
    any_negative = False
    work_ids = _work_ids_from_batch(batch, batch_size)
    for idx, raw_gold in enumerate(targets):
        if idx >= len(has_mask) or not has_mask[idx]:
            continue
        gold = str(raw_gold)
        if not gold:
            continue
        gold_canonical = _canonicalize_generated_smiles(gold) or gold
        raw_candidates: list[str] = []
        if include_gold:
            raw_candidates.append(gold)
        wid = work_ids[idx] if idx < len(work_ids) else None
        if wid is not None and wid in candidate_cache:
            raw_candidates.extend(candidate_cache[wid])
        elif not cache_only:
            source = _product_smiles_source_text_from_batch(batch, idx, tokenizer=tokenizer)
            raw_candidates.append(gold)
            raw_candidates.extend(
                _product_smiles_candidate_negative_texts(
                    gold=gold,
                    source=source,
                    modes=modes,
                    max_negatives=max_negatives,
                )
            )
        seen: set[str] = set()
        slot = 0
        for raw_candidate in raw_candidates:
            if slot >= slots:
                break
            candidate = str(raw_candidate)
            canonical = _canonicalize_generated_smiles(candidate)
            key = canonical if canonical is not None else candidate
            if not candidate or key in seen:
                continue
            seen.add(key)
            try:
                token_id, valid = encode_product_smiles(candidate, max_len=max_len, strict=False, tokenizer=tokenizer)
            except Exception:
                continue
            candidate_ids[idx, slot] = token_id
            candidate_valid[idx, slot] = valid
            labels[idx, slot] = 1.0 if key == gold_canonical else 0.0
            slot_mask[idx, slot] = True
            any_negative = any_negative or labels[idx, slot].item() <= 0.5
            slot += 1
    pos_any = bool(((labels > 0.5) & slot_mask).any())
    if not pos_any or not any_negative:
        return None
    return (
        candidate_ids.to(device=device),
        candidate_valid.to(device=device),
        labels.to(device=device),
        slot_mask.to(device=device),
    )


def compute_product_smiles_candidate_scorer_loss(
    out: dict[str, Any],
    batch: dict[str, Any],
    loss_cfg: dict[str, Any],
) -> dict[str, torch.Tensor]:
    logits = out["product_smiles_logits"]
    device = logits.device
    zero = logits.new_zeros(())
    scores = out.get("product_smiles_candidate_scores")
    labels = batch.get("product_smiles_candidate_label")
    slot_mask = batch.get("product_smiles_candidate_slot_mask")
    if not (isinstance(scores, torch.Tensor) and isinstance(labels, torch.Tensor) and isinstance(slot_mask, torch.Tensor)):
        decoder = out.get("product_smiles_decoder_module")
        decode_memory = out.get("product_smiles_decode_memory")
        if decoder is None or not hasattr(decoder, "candidate_scores_from_memory") or not isinstance(decode_memory, dict):
            built = None
        else:
            tokenizer = normalize_smiles_tokenizer(loss_cfg.get("product_smiles_tokenizer", loss_cfg.get("smiles_tokenizer")))
            max_len = int(batch["product_smiles_token_id"].shape[1])
            built = _build_product_smiles_candidate_scorer_batch(
                batch,
                loss_cfg,
                device=device,
                max_len=max_len,
                tokenizer=tokenizer,
            )
        if built is None:
            return {
                "loss_product_smiles_candidate_scorer_bce": zero,
                "loss_product_smiles_candidate_scorer_list_ce": zero,
                "product_smiles_candidate_scorer_acc": zero,
                "product_smiles_candidate_scorer_top1_acc": zero,
                "product_smiles_candidate_scorer_positive_rank_mean": zero,
                "product_smiles_candidate_scorer_pos_score": zero,
                "product_smiles_candidate_scorer_neg_score": zero,
                "product_smiles_candidate_scorer_negatives_mean": zero,
                "_product_smiles_candidate_bce_sum": zero,
                "_product_smiles_candidate_bce_weight": zero,
                "_product_smiles_candidate_list_sum": zero,
                "_product_smiles_candidate_list_count": zero,
            }
        candidate_ids, candidate_valid, labels, slot_mask = built
        scores = decoder.candidate_scores_from_memory(
            decode_memory,
            candidate_ids,
            candidate_valid,
            detach_hidden=bool(loss_cfg.get("product_smiles_candidate_scorer_detach_hidden", False)),
        )
    if not (isinstance(scores, torch.Tensor) and isinstance(labels, torch.Tensor) and isinstance(slot_mask, torch.Tensor)):
        return {
            "loss_product_smiles_candidate_scorer_bce": zero,
            "loss_product_smiles_candidate_scorer_list_ce": zero,
            "product_smiles_candidate_scorer_acc": zero,
            "product_smiles_candidate_scorer_top1_acc": zero,
            "product_smiles_candidate_scorer_positive_rank_mean": zero,
            "product_smiles_candidate_scorer_pos_score": zero,
            "product_smiles_candidate_scorer_neg_score": zero,
            "product_smiles_candidate_scorer_negatives_mean": zero,
            "_product_smiles_candidate_bce_sum": zero,
            "_product_smiles_candidate_bce_weight": zero,
            "_product_smiles_candidate_list_sum": zero,
            "_product_smiles_candidate_list_count": zero,
        }
    scores = scores.to(device=device, dtype=logits.dtype)
    labels = labels.to(device=scores.device, dtype=scores.dtype)
    slot_mask = slot_mask.to(device=scores.device).bool()
    pos_weight = float(loss_cfg.get("product_smiles_candidate_scorer_pos_weight", 1.0) or 1.0)
    weights = torch.where(labels > 0.5, torch.full_like(labels, pos_weight), torch.ones_like(labels))
    weights = weights * slot_mask.to(dtype=weights.dtype)
    bce = F.binary_cross_entropy_with_logits(scores.float(), labels.float(), reduction="none").to(dtype=scores.dtype)
    candidate_bce_sum = (bce.float() * weights.float()).sum()
    candidate_bce_weight = weights.float().sum()
    loss_bce = candidate_bce_sum / candidate_bce_weight.clamp_min(1.0)
    pred = scores >= float(loss_cfg.get("product_smiles_candidate_scorer_threshold", 0.0) or 0.0)
    acc = ((pred == (labels > 0.5)) & slot_mask).float().sum() / slot_mask.float().sum().clamp_min(1.0)
    pos_mask = slot_mask & (labels > 0.5)
    neg_mask = slot_mask & (labels <= 0.5)
    pos_score = (scores * pos_mask.to(dtype=scores.dtype)).sum() / pos_mask.float().sum().clamp_min(1.0)
    neg_score = (scores * neg_mask.to(dtype=scores.dtype)).sum() / neg_mask.float().sum().clamp_min(1.0)
    negatives_mean = neg_mask.float().sum() / pos_mask.float().sum().clamp_min(1.0)
    valid_scores = scores.masked_fill(~slot_mask, -1.0e9)
    has_pos = pos_mask.any(dim=1)
    has_neg = neg_mask.any(dim=1)
    list_rows = has_pos & has_neg
    loss_list_ce = zero
    candidate_list_sum = torch.zeros((), device=scores.device, dtype=torch.float32)
    candidate_list_count = torch.zeros((), device=scores.device, dtype=torch.float32)
    top1_acc = zero
    positive_rank_mean = zero
    if bool(list_rows.any()):
        row_scores = valid_scores[list_rows]
        row_pos = pos_mask[list_rows]
        all_logsumexp = torch.logsumexp(row_scores.float(), dim=1)
        pos_logsumexp = torch.logsumexp(row_scores.float().masked_fill(~row_pos, -1.0e9), dim=1)
        candidate_list_losses = all_logsumexp - pos_logsumexp
        candidate_list_sum = candidate_list_losses.sum()
        candidate_list_count = scores.new_tensor(float(candidate_list_losses.numel()), dtype=torch.float32)
        loss_list_ce = candidate_list_sum / candidate_list_count.clamp_min(1.0)
        top_idx = row_scores.argmax(dim=1)
        top1_acc = row_pos.gather(1, top_idx.view(-1, 1)).float().mean().to(dtype=scores.dtype)
        best_pos = row_scores.masked_fill(~row_pos, -1.0e9).max(dim=1).values
        positive_rank_mean = (1.0 + (row_scores > best_pos.unsqueeze(1)).float().sum(dim=1)).mean().to(dtype=scores.dtype)
    return {
        "loss_product_smiles_candidate_scorer_bce": loss_bce,
        "loss_product_smiles_candidate_scorer_list_ce": loss_list_ce,
        "product_smiles_candidate_scorer_acc": acc,
        "product_smiles_candidate_scorer_top1_acc": top1_acc,
        "product_smiles_candidate_scorer_positive_rank_mean": positive_rank_mean,
        "product_smiles_candidate_scorer_pos_score": pos_score,
        "product_smiles_candidate_scorer_neg_score": neg_score,
        "product_smiles_candidate_scorer_negatives_mean": negatives_mean,
        "_product_smiles_candidate_bce_sum": candidate_bce_sum.detach(),
        "_product_smiles_candidate_bce_weight": candidate_bce_weight.detach(),
        "_product_smiles_candidate_list_sum": candidate_list_sum.detach(),
        "_product_smiles_candidate_list_count": candidate_list_count.detach(),
    }


_PRODUCT_SMILES_GLOBAL_REDUCTION_SPECS = (
    ("loss_product_smiles_ce", "_product_smiles_loss_sum", "_product_smiles_loss_weight"),
    (
        "loss_product_smiles_copy_gate_mean",
        "_product_smiles_copy_gate_sum",
        "_product_smiles_copy_gate_count",
    ),
    (
        "loss_product_smiles_copy_neg_bce",
        "_product_smiles_copy_neg_loss_sum",
        "_product_smiles_copy_neg_count",
    ),
    ("loss_product_smiles_rc_bce", "_product_smiles_rc_loss_sum", "_product_smiles_rc_loss_weight"),
    (
        "loss_product_smiles_candidate_scorer_bce",
        "_product_smiles_candidate_bce_sum",
        "_product_smiles_candidate_bce_weight",
    ),
    (
        "loss_product_smiles_candidate_scorer_list_ce",
        "_product_smiles_candidate_list_sum",
        "_product_smiles_candidate_list_count",
    ),
    ("product_smiles_token_acc", "_product_smiles_token_correct", "_product_smiles_token_count"),
    (
        "product_smiles_stereo_token_acc",
        "_product_smiles_stereo_token_correct",
        "_product_smiles_stereo_token_count",
    ),
    ("product_smiles_stereo_token_rate", "_product_smiles_stereo_token_count", "_product_smiles_token_count"),
    ("product_smiles_seq_exact", "_product_smiles_seq_exact_count", "_product_smiles_seq_count"),
    ("product_smiles_has_supervision_rate", "_product_smiles_supervised_count", "_product_smiles_example_count"),
    ("product_smiles_eos_acc", "_product_smiles_eos_correct", "_product_smiles_eos_count"),
    ("product_smiles_eos_topk_acc", "_product_smiles_eos_topk_correct", "_product_smiles_eos_count"),
    ("product_smiles_eos_mean_rank", "_product_smiles_eos_rank_sum", "_product_smiles_eos_count"),
    ("product_smiles_eos_target_rate", "_product_smiles_eos_count", "_product_smiles_token_count"),
    ("product_smiles_eos_pred_rate", "_product_smiles_eos_pred_count", "_product_smiles_token_count"),
)


def compute_product_smiles_loss(
    out: dict[str, Any],
    batch: dict[str, Any],
    loss_cfg: dict[str, Any],
) -> dict[str, torch.Tensor]:
    logits = out["product_smiles_logits"]
    device = logits.device
    target = batch["product_smiles_token_id"].to(device=device).long()[:, 1 : 1 + logits.shape[1]]
    valid = batch["product_smiles_valid_mask"].to(device=device).bool()[:, 1 : 1 + logits.shape[1]]
    has = batch.get("product_smiles_has_supervision")
    if has is None:
        has_mask = torch.ones((logits.shape[0],), device=device, dtype=torch.bool)
    else:
        has_mask = has.to(device=device).bool()
    valid = valid & has_mask.unsqueeze(1)
    flat_loss = F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]),
        target.reshape(-1),
        reduction="none",
    ).reshape_as(target)
    valid_f = valid.float()
    eos_target = (target == SMILES_EOS_TOKEN_ID) & valid
    eos_weight = float(loss_cfg.get("product_smiles_eos_weight", loss_cfg.get("smiles_eos_weight", 1.0)) or 1.0)
    stereo_weight = float(loss_cfg.get("product_smiles_stereo_token_weight", 1.0) or 1.0)
    chiral_weight = float(loss_cfg.get("product_smiles_chiral_token_weight", stereo_weight) or stereo_weight)
    bond_stereo_weight = float(
        loss_cfg.get("product_smiles_bond_stereo_token_weight", stereo_weight) or stereo_weight
    )
    loss_weight = valid_f
    if eos_weight != 1.0:
        loss_weight = loss_weight * torch.where(
            eos_target,
            torch.full_like(valid_f, eos_weight),
            torch.ones_like(valid_f),
        )
    stereo_target = torch.zeros_like(valid, dtype=torch.bool)
    if chiral_weight != 1.0 or bond_stereo_weight != 1.0:
        token_weights = _product_smiles_token_loss_weights(
            vocab_size=int(logits.shape[-1]),
            tokenizer=loss_cfg.get("product_smiles_tokenizer", loss_cfg.get("smiles_tokenizer")),
            chiral_weight=chiral_weight,
            bond_stereo_weight=bond_stereo_weight,
        ).to(device=device, dtype=valid_f.dtype)
        per_token_weight = token_weights.index_select(0, target.clamp(0, logits.shape[-1] - 1).reshape(-1)).reshape_as(
            target
        )
        loss_weight = loss_weight * per_token_weight
        stereo_target = (per_token_weight > 1.0) & valid
    loss_sum = (flat_loss * loss_weight).sum()
    loss_weight_sum = loss_weight.sum()
    token_count = valid_f.sum()
    loss_denom = loss_weight_sum.clamp_min(1.0)
    denom = token_count.clamp_min(1.0)
    loss_ce = loss_sum / loss_denom
    pred = logits.argmax(dim=-1)
    token_correct = ((pred == target) & valid).float().sum()
    stereo_token_count = stereo_target.float().sum()
    stereo_token_correct = ((pred == target) & stereo_target).float().sum()
    eos_count = eos_target.float().sum()
    eos_correct = ((pred == SMILES_EOS_TOKEN_ID) & eos_target).float().sum()
    eos_pred_count = ((pred == SMILES_EOS_TOKEN_ID) & valid).float().sum()
    token_acc = token_correct / denom
    stereo_denom = stereo_token_count.clamp_min(1.0)
    stereo_token_acc = stereo_token_correct / stereo_denom
    stereo_token_rate = stereo_token_count / denom
    eos_denom = eos_count.clamp_min(1.0)
    eos_acc = eos_correct / eos_denom
    eos_pred_rate = eos_pred_count / denom
    eos_target_rate = eos_count / denom
    eos_topk_acc = torch.zeros((), device=device, dtype=torch.float32)
    eos_mean_rank = torch.zeros((), device=device, dtype=torch.float32)
    eos_topk_correct = torch.zeros((), device=device, dtype=torch.float32)
    eos_rank_sum = torch.zeros((), device=device, dtype=torch.float32)
    eos_topk = int(loss_cfg.get("product_smiles_eos_topk_k", loss_cfg.get("smiles_eos_topk_k", 16)) or 0)
    if bool(eos_target.any()) and eos_topk > 0:
        eos_scores = logits.float()[..., SMILES_EOS_TOKEN_ID]
        eos_rank_all = (logits.float() > eos_scores.unsqueeze(-1)).sum(dim=-1).float() + 1.0
        eos_rank_sum = (eos_rank_all * eos_target.float()).sum()
        eos_mean_rank = eos_rank_sum / eos_denom.float()
        eos_topk_eff = max(1, min(eos_topk, int(logits.shape[-1])))
        eos_topk_ids = logits.float().topk(eos_topk_eff, dim=-1).indices
        eos_in_topk = eos_topk_ids.eq(SMILES_EOS_TOKEN_ID).any(dim=-1)
        eos_topk_correct = (eos_in_topk & eos_target).float().sum()
        eos_topk_acc = eos_topk_correct / eos_denom
    per_example_valid = valid.any(dim=1)
    seq_exact_mask = ((pred == target) | (~valid)).all(dim=1) & per_example_valid
    seq_exact_count = seq_exact_mask.float().sum()
    seq_count = per_example_valid.float().sum()
    seq_exact = seq_exact_count / seq_count.clamp_min(1.0)
    lambda_smiles_ce_raw = loss_cfg.get("lambda_product_smiles_ce", 1.0)
    lambda_smiles_ce = 1.0 if lambda_smiles_ce_raw is None else float(lambda_smiles_ce_raw)
    total = loss_ce * lambda_smiles_ce
    copy_gate = out.get("product_smiles_copy_gate")
    loss_copy_gate_mean = logits.new_zeros(())
    loss_copy_neg_bce = logits.new_zeros(())
    copy_gate_sum = torch.zeros((), device=device, dtype=torch.float32)
    copy_gate_count = torch.zeros((), device=device, dtype=torch.float32)
    copy_neg_loss_sum = torch.zeros((), device=device, dtype=torch.float32)
    copy_neg_count = torch.zeros((), device=device, dtype=torch.float32)
    copy_neg_target_rate = logits.new_zeros(())
    copyable_target_rate = logits.new_zeros(())
    if isinstance(copy_gate, torch.Tensor):
        gate = copy_gate.to(device=device, dtype=logits.dtype).squeeze(-1)
        gate = gate[:, : target.shape[1]]
        source_ids = batch.get("reactant_smiles_token_id")
        source_mask = batch.get("reactant_smiles_valid_mask")
        if isinstance(source_ids, torch.Tensor):
            src_ids = source_ids.to(device=device).long().clamp(0, logits.shape[-1] - 1)
            if isinstance(source_mask, torch.Tensor):
                src_valid = source_mask.to(device=device).bool()
            else:
                src_valid = src_ids.ne(SMILES_PAD_TOKEN_ID)
            src_valid = (
                src_valid
                & src_ids.ne(SMILES_PAD_TOKEN_ID)
                & src_ids.ne(SMILES_BOS_TOKEN_ID)
                & src_ids.ne(SMILES_EOS_TOKEN_ID)
                & src_ids.ne(SMILES_UNK_TOKEN_ID)
            )
            src_vocab = F.one_hot(src_ids, num_classes=logits.shape[-1]).bool()
            src_vocab = (src_vocab & src_valid.unsqueeze(-1)).any(dim=1)
            target_in_source = src_vocab.gather(dim=1, index=target.clamp(0, logits.shape[-1] - 1)).bool()
        else:
            target_in_source = torch.zeros_like(valid)
        gate_valid = valid & torch.isfinite(gate)
        copy_gate_count = gate_valid.float().sum()
        gate_denom = copy_gate_count.clamp_min(1.0)
        copy_gate_sum = (gate.float() * gate_valid.float()).sum()
        loss_copy_gate_mean = copy_gate_sum / gate_denom
        copy_neg = gate_valid & (~target_in_source)
        copy_neg_count = copy_neg.float().sum()
        copy_neg_target_rate = copy_neg.float().sum() / gate_denom
        copyable_target_rate = (gate_valid & target_in_source).float().sum() / gate_denom
        if copy_neg.any():
            copy_neg_loss_sum = (
                -torch.log1p(-gate.float().clamp(min=0.0, max=1.0 - 1.0e-6)) * copy_neg.float()
            ).sum()
            loss_copy_neg_bce = copy_neg_loss_sum / copy_neg_count.clamp_min(1.0)
        total = total + float(loss_cfg.get("lambda_product_smiles_copy_gate_mean", 0.0) or 0.0) * loss_copy_gate_mean
        total = total + float(loss_cfg.get("lambda_product_smiles_copy_neg_bce", 0.0) or 0.0) * loss_copy_neg_bce
    loss_rc = logits.new_zeros(())
    rc_loss_sum = torch.zeros((), device=device, dtype=torch.float32)
    rc_loss_weight = torch.zeros((), device=device, dtype=torch.float32)
    rc_f1 = logits.new_zeros(())
    rc_precision = logits.new_zeros(())
    rc_recall = logits.new_zeros(())
    rc_positive_rate = logits.new_zeros(())
    rc_pred_rate = logits.new_zeros(())
    rc_topk_recall = logits.new_zeros(())
    lambda_rc = float(
        loss_cfg.get(
            "lambda_product_smiles_rc_bce",
            loss_cfg.get("lambda_product_rc_bce", 0.0),
        )
        or 0.0
    )
    rc_logits = out.get("product_rc_logits")
    if lambda_rc > 0.0:
        if rc_logits is None:
            raise KeyError("lambda_product_smiles_rc_bce > 0 requires model.use_product_reaction_center_head=true")
        rc_logits = rc_logits.to(device=device, dtype=logits.dtype)
        n_atoms = int(rc_logits.shape[-1])
        rc_target, atom_valid = _product_rc_targets_from_bonds_and_charge(batch, device=device, n_atoms=n_atoms)
        atom_valid = atom_valid & has_mask.to(device=device).bool().view(-1, 1)
        if bool(atom_valid.any()):
            rc_values = F.binary_cross_entropy_with_logits(
                rc_logits.float(),
                rc_target.float(),
                reduction="none",
            ).to(dtype=logits.dtype)
            pos_weight = float(
                loss_cfg.get(
                    "product_smiles_rc_pos_weight",
                    loss_cfg.get("product_rc_pos_weight", 8.0),
                )
                or 1.0
            )
            rc_weights = torch.where(
                rc_target,
                torch.full_like(rc_logits, pos_weight, dtype=rc_logits.dtype),
                torch.ones_like(rc_logits, dtype=rc_logits.dtype),
            )
            rc_weights = rc_weights * atom_valid.to(dtype=rc_logits.dtype)
            rc_loss_sum = (rc_values.float() * rc_weights.float()).sum()
            rc_loss_weight = rc_weights.float().sum()
            loss_rc = rc_loss_sum / rc_loss_weight.clamp_min(1.0)
            threshold = float(
                loss_cfg.get(
                    "product_smiles_rc_threshold",
                    loss_cfg.get("product_rc_threshold", 0.5),
                )
                or 0.5
            )
            rc_pred = torch.sigmoid(rc_logits.detach()) >= threshold
            rc_tp = (rc_pred & rc_target & atom_valid).sum().to(dtype=logits.dtype)
            rc_fp = (rc_pred & (~rc_target) & atom_valid).sum().to(dtype=logits.dtype)
            rc_fn = ((~rc_pred) & rc_target & atom_valid).sum().to(dtype=logits.dtype)
            rc_precision = rc_tp / (rc_tp + rc_fp).clamp_min(1.0)
            rc_recall = rc_tp / (rc_tp + rc_fn).clamp_min(1.0)
            rc_f1 = (2.0 * rc_precision * rc_recall) / (rc_precision + rc_recall).clamp_min(1.0e-8)
            rc_positive_rate = (rc_target & atom_valid).sum().to(dtype=logits.dtype) / atom_valid.sum().to(
                dtype=logits.dtype
            ).clamp_min(1.0)
            rc_pred_rate = (rc_pred & atom_valid).sum().to(dtype=logits.dtype) / atom_valid.sum().to(
                dtype=logits.dtype
            ).clamp_min(1.0)
            topk = int(
                loss_cfg.get(
                    "product_smiles_rc_topk_metric_k",
                    loss_cfg.get("decode_rc_topk", 16),
                )
                or 16
            )
            if topk > 0 and n_atoms > 0:
                topk_eff = max(1, min(topk, n_atoms))
                masked_rc = rc_logits.detach().masked_fill(~atom_valid, -1.0e9)
                top_idx = masked_rc.topk(topk_eff, dim=-1).indices
                top_mask = torch.zeros_like(atom_valid)
                top_mask.scatter_(1, top_idx, True)
                rc_topk_recall = (top_mask & rc_target & atom_valid).sum().to(dtype=logits.dtype) / (
                    rc_target & atom_valid
                ).sum().to(dtype=logits.dtype).clamp_min(1.0)
        total = total + lambda_rc * loss_rc
    candidate_metrics = {
        "loss_product_smiles_candidate_scorer_bce": logits.new_zeros(()),
        "loss_product_smiles_candidate_scorer_list_ce": logits.new_zeros(()),
        "product_smiles_candidate_scorer_acc": logits.new_zeros(()),
        "product_smiles_candidate_scorer_top1_acc": logits.new_zeros(()),
        "product_smiles_candidate_scorer_positive_rank_mean": logits.new_zeros(()),
        "product_smiles_candidate_scorer_pos_score": logits.new_zeros(()),
        "product_smiles_candidate_scorer_neg_score": logits.new_zeros(()),
        "product_smiles_candidate_scorer_negatives_mean": logits.new_zeros(()),
        "_product_smiles_candidate_bce_sum": logits.new_zeros(()),
        "_product_smiles_candidate_bce_weight": logits.new_zeros(()),
        "_product_smiles_candidate_list_sum": logits.new_zeros(()),
        "_product_smiles_candidate_list_count": logits.new_zeros(()),
    }
    lambda_candidate_scorer = float(loss_cfg.get("lambda_product_smiles_candidate_scorer_bce", 0.0) or 0.0)
    lambda_candidate_scorer_list = float(loss_cfg.get("lambda_product_smiles_candidate_scorer_list_ce", 0.0) or 0.0)
    if lambda_candidate_scorer > 0.0 or lambda_candidate_scorer_list > 0.0:
        candidate_metrics = compute_product_smiles_candidate_scorer_loss(out, batch, loss_cfg)
        total = total + lambda_candidate_scorer * candidate_metrics["loss_product_smiles_candidate_scorer_bce"]
        total = total + lambda_candidate_scorer_list * candidate_metrics["loss_product_smiles_candidate_scorer_list_ce"]
    teacher_steps_used = out.get(
        "product_smiles_teacher_steps_used",
        torch.tensor(float(logits.shape[1]), device=device, dtype=logits.dtype),
    )
    metrics = {
        "loss": total,
        "loss_product_smiles_ce": loss_ce,
        "loss_product_smiles_copy_gate_mean": loss_copy_gate_mean,
        "loss_product_smiles_copy_neg_bce": loss_copy_neg_bce,
        "loss_product_smiles_rc_bce": loss_rc,
        "product_smiles_token_acc": token_acc,
        "product_smiles_stereo_token_acc": stereo_token_acc,
        "product_smiles_stereo_token_rate": stereo_token_rate,
        "product_smiles_seq_exact": seq_exact,
        "product_smiles_rc_F1": rc_f1,
        "product_smiles_rc_precision": rc_precision,
        "product_smiles_rc_recall": rc_recall,
        "product_smiles_rc_positive_rate": rc_positive_rate,
        "product_smiles_rc_pred_rate": rc_pred_rate,
        "product_smiles_rc_topk_recall": rc_topk_recall,
        "product_smiles_has_supervision_rate": has_mask.float().mean(),
        "product_smiles_teacher_steps_used": teacher_steps_used,
        "product_smiles_eos_acc": eos_acc,
        "product_smiles_eos_topk_acc": eos_topk_acc,
        "product_smiles_eos_mean_rank": eos_mean_rank,
        "product_smiles_eos_target_rate": eos_target_rate,
        "product_smiles_eos_pred_rate": eos_pred_rate,
        "product_smiles_copy_gate_mean": out.get(
            "product_smiles_copy_gate_mean",
            torch.zeros((), device=device, dtype=logits.dtype),
        ),
        "product_smiles_copy_gate_cap": out.get(
            "product_smiles_copy_gate_cap",
            torch.zeros((), device=device, dtype=logits.dtype),
        ),
        "product_smiles_copy_neg_target_rate": copy_neg_target_rate,
        "product_smiles_copyable_target_rate": copyable_target_rate,
        "product_ts_guidance_used": out.get(
            "product_ts_guidance_used",
            torch.zeros((), device=device, dtype=logits.dtype),
        ),
        "product_enzyme_adapter_atom_gate": out.get(
            "product_enzyme_adapter_atom_gate",
            torch.zeros((), device=device, dtype=logits.dtype),
        ),
        "product_enzyme_adapter_pair_gate": out.get(
            "product_enzyme_adapter_pair_gate",
            torch.zeros((), device=device, dtype=logits.dtype),
        ),
        "product_atom_source_adapter_gate": out.get(
            "product_atom_source_adapter_gate",
            torch.zeros((), device=device, dtype=logits.dtype),
        ),
        "product_smiles_source_graph_gate": out.get(
            "product_smiles_source_graph_gate",
            torch.zeros((), device=device, dtype=logits.dtype),
        ),
        "product_smiles_source_aligned_token_rate": out.get(
            "product_smiles_source_aligned_token_rate",
            torch.zeros((), device=device, dtype=logits.dtype),
        ),
        "product_smiles_source_pair_bias_gate": out.get(
            "product_smiles_source_pair_bias_gate",
            torch.zeros((), device=device, dtype=logits.dtype),
        ),
        "product_smiles_source_aligned_pair_rate": out.get(
            "product_smiles_source_aligned_pair_rate",
            torch.zeros((), device=device, dtype=logits.dtype),
        ),
        "token_ts_bias_gate": out.get(
            "token_ts_bias_gate",
            torch.zeros((), device=device, dtype=logits.dtype),
        ),
        "token_ts_bias_abs_mean": out.get(
            "token_ts_bias_abs_mean",
            torch.zeros((), device=device, dtype=logits.dtype),
        ),
        "token_ts_valid_pair_fraction": out.get(
            "token_ts_valid_pair_fraction",
            torch.zeros((), device=device, dtype=logits.dtype),
        ),
        "token_atom_aligned_fraction": out.get(
            "token_atom_aligned_fraction",
            torch.zeros((), device=device, dtype=logits.dtype),
        ),
        "token_atom_init_gate": out.get(
            "token_atom_init_gate",
            torch.zeros((), device=device, dtype=logits.dtype),
        ),
        "token_enzyme_gate": out.get(
            "token_enzyme_gate",
            torch.zeros((), device=device, dtype=logits.dtype),
        ),
        "enzyme_token_fraction": out.get(
            "enzyme_token_fraction",
            torch.zeros((), device=device, dtype=logits.dtype),
        ),
        "token_enzyme_bias_gate": out.get(
            "token_enzyme_bias_gate",
            torch.zeros((), device=device, dtype=logits.dtype),
        ),
        "token_enzyme_bias_abs_mean": out.get(
            "token_enzyme_bias_abs_mean",
            torch.zeros((), device=device, dtype=logits.dtype),
        ),
        "token_enzyme_valid_pair_fraction": out.get(
            "token_enzyme_valid_pair_fraction",
            torch.zeros((), device=device, dtype=logits.dtype),
        ),
        "token_enzyme_ee_bias_gate": out.get(
            "token_enzyme_ee_bias_gate",
            torch.zeros((), device=device, dtype=logits.dtype),
        ),
        "token_enzyme_ee_bias_abs_mean": out.get(
            "token_enzyme_ee_bias_abs_mean",
            torch.zeros((), device=device, dtype=logits.dtype),
        ),
        "token_enzyme_ee_valid_pair_fraction": out.get(
            "token_enzyme_ee_valid_pair_fraction",
            torch.zeros((), device=device, dtype=logits.dtype),
        ),
        # Exact validation reducers. These private values are not logged as
        # training metrics; evaluate_smiles sums them across batches/ranks.
        "_product_smiles_loss_sum": loss_sum.detach(),
        "_product_smiles_loss_weight": loss_weight_sum.detach(),
        "_product_smiles_copy_gate_sum": copy_gate_sum.detach(),
        "_product_smiles_copy_gate_count": copy_gate_count.detach(),
        "_product_smiles_copy_neg_loss_sum": copy_neg_loss_sum.detach(),
        "_product_smiles_copy_neg_count": copy_neg_count.detach(),
        "_product_smiles_rc_loss_sum": rc_loss_sum.detach(),
        "_product_smiles_rc_loss_weight": rc_loss_weight.detach(),
        "_product_smiles_token_correct": token_correct.detach(),
        "_product_smiles_token_count": token_count.detach(),
        "_product_smiles_stereo_token_correct": stereo_token_correct.detach(),
        "_product_smiles_stereo_token_count": stereo_token_count.detach(),
        "_product_smiles_seq_exact_count": seq_exact_count.detach(),
        "_product_smiles_seq_count": seq_count.detach(),
        "_product_smiles_supervised_count": has_mask.float().sum().detach(),
        "_product_smiles_example_count": logits.new_tensor(float(logits.shape[0])).detach(),
        "_product_smiles_eos_correct": eos_correct.detach(),
        "_product_smiles_eos_topk_correct": eos_topk_correct.detach(),
        "_product_smiles_eos_rank_sum": eos_rank_sum.detach(),
        "_product_smiles_eos_count": eos_count.detach(),
        "_product_smiles_eos_pred_count": eos_pred_count.detach(),
    }
    metrics.update(candidate_metrics)
    return metrics


def make_worker_init_fn(train_cfg: dict[str, Any], rank: int, world_size: int):
    reset_affinity = bool(train_cfg.get("reset_worker_affinity", False))
    raw_affinity = train_cfg.get("worker_cpu_affinity")
    if not reset_affinity and raw_affinity is None:
        return None

    def _parse_affinity(raw: Any) -> set[int] | None:
        if raw is None:
            return None
        if isinstance(raw, int):
            return {int(raw)}
        if isinstance(raw, (list, tuple)):
            return {int(x) for x in raw}
        cpus: set[int] = set()
        for part in str(raw).split(","):
            item = part.strip()
            if not item:
                continue
            if "-" in item:
                left, right = item.split("-", 1)
                cpus.update(range(int(left), int(right) + 1))
            else:
                cpus.add(int(item))
        return cpus

    configured_affinity = _parse_affinity(raw_affinity)

    def _worker_init_fn(worker_id: int) -> None:
        del worker_id
        try:
            cpus = configured_affinity
            if cpus is None:
                total = os.cpu_count() or 1
                all_cpus = list(range(total))
                if world_size > 1 and total >= world_size:
                    chunk = max(1, math.ceil(total / world_size))
                    start = min(rank * chunk, total)
                    end = min(start + chunk, total)
                    cpus = set(all_cpus[start:end] or all_cpus)
                else:
                    cpus = set(all_cpus)
            if cpus:
                os.sched_setaffinity(0, cpus)
        except Exception:
            return

    return _worker_init_fn


def make_train_loss_cfg(loss_cfg, train_cfg):
    return dict(loss_cfg)


def _canonicalize_generated_smiles(smiles: str) -> str | None:
    try:
        from rdkit import Chem

        text = str(smiles).strip()
        if not text:
            return None
        mol = Chem.MolFromSmiles(text)
        if mol is None or int(mol.GetNumAtoms()) <= 0:
            return None
        out = Chem.Mol(mol)
        for atom in out.GetAtoms():
            atom.SetAtomMapNum(0)
        return Chem.MolToSmiles(out, isomericSmiles=True, canonical=True)
    except Exception:
        return None


def _canonical_product_smiles_exact_flags(
    canonical_candidates: list[str | None],
    gold: str,
) -> tuple[str, bool, bool, bool, bool]:
    canonical_gold = _canonicalize_generated_smiles(str(gold))
    if canonical_gold is None:
        raise RuntimeError(f"invalid gold Product SMILES during decode evaluation: {gold!r}")
    top1_exact = bool(canonical_candidates and canonical_candidates[0] == canonical_gold)
    top3_exact = canonical_gold in canonical_candidates[:3]
    top5_exact = canonical_gold in canonical_candidates[:5]
    beam_oracle_exact = canonical_gold in canonical_candidates
    return canonical_gold, top1_exact, top3_exact, top5_exact, beam_oracle_exact


def _select_product_smiles_decode_memory_rows(
    decode_memory: dict[str, torch.Tensor],
    row_indices: list[int],
) -> dict[str, torch.Tensor]:
    if not row_indices:
        return {}
    first = next((value for value in decode_memory.values() if isinstance(value, torch.Tensor)), None)
    if first is None:
        raise RuntimeError("Product SMILES decode memory is empty")
    index = torch.tensor([int(idx) for idx in row_indices], device=first.device, dtype=torch.long)
    out: dict[str, torch.Tensor] = {}
    for key, value in decode_memory.items():
        if not isinstance(value, torch.Tensor):
            continue
        if value.ndim <= 0:
            raise RuntimeError(
                f"cannot select Product SMILES decode memory {key!r} with scalar shape {tuple(value.shape)}"
            )
        if int(index.max().item()) >= int(value.shape[0]):
            raise RuntimeError(
                f"cannot select rows {row_indices} from Product SMILES decode memory {key!r} "
                f"with shape {tuple(value.shape)}"
            )
        out[key] = value.index_select(0, index.to(device=value.device))
    return out


def _slice_product_smiles_decode_batch_rows(batch: dict[str, Any], limit: int) -> dict[str, Any]:
    bsz = int(batch["R_atom_mask"].shape[0])
    limit = max(0, min(int(limit), bsz))
    if limit >= bsz:
        return batch
    out: dict[str, Any] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor) and value.ndim > 0 and int(value.shape[0]) == bsz:
            out[key] = value[:limit]
        elif isinstance(value, list) and len(value) == bsz:
            out[key] = value[:limit]
        elif isinstance(value, tuple) and len(value) == bsz:
            out[key] = value[:limit]
        else:
            out[key] = value
    return out


def _product_smiles_beam_rank_score(
    tokens: list[int],
    score: float,
    *,
    length_penalty: float,
    length_penalty_style: str,
) -> float:
    if length_penalty <= 0.0:
        return float(score)
    length = max(1, len(tokens) - 1)
    style = str(length_penalty_style or "power").lower()
    if style in {"avg", "average", "mean"}:
        return float(score) / float(length)
    if style in {"mt", "opennmt", "gnmt", "wu"}:
        denom = ((5.0 + float(length)) / 6.0) ** float(length_penalty)
        return float(score) / max(denom, 1.0e-12)
    if style not in {"power", "default"}:
        raise ValueError(f"unsupported product.smiles_decode_length_penalty_style: {length_penalty_style!r}")
    return float(score) / (float(length) ** float(length_penalty))


def _rerank_product_smiles_beams(
    beams: list[tuple[list[int], float, dict[str, object] | None]],
    *,
    tokenizer: str,
    score_fn: Any,
    mode: str,
    unique_canonical: bool,
) -> list[tuple[list[int], float, dict[str, object] | None]]:
    if not beams:
        return []
    mode = str(mode or "beam").lower()
    if mode in {"beam", "score", "none", "off", "false"}:
        return sorted(beams, key=score_fn, reverse=True)
    decoded: dict[int, tuple[str, str | None]] = {}

    def _decoded(item: tuple[list[int], float, dict[str, object] | None]) -> tuple[str, str | None]:
        key = id(item)
        cached = decoded.get(key)
        if cached is not None:
            return cached
        text = decode_product_smiles_token_ids(item[0][1:], tokenizer=tokenizer)
        canonical = _canonicalize_generated_smiles(text)
        cached = (text, canonical)
        decoded[key] = cached
        return cached

    if mode in {"valid", "valid_first", "canonical_valid_first"}:
        ranked = sorted(
            beams,
            key=lambda item: (_decoded(item)[1] is not None, score_fn(item)),
            reverse=True,
        )
    elif mode in {"canonical", "canonical_aggregate", "mt", "molecular_transformer", "molecule_transformer"}:
        aggregate: dict[str, float] = {}
        for item in beams:
            text, canonical = _decoded(item)
            key = canonical if canonical is not None else f"\0{text}"
            value = float(score_fn(item))
            if key not in aggregate:
                aggregate[key] = value
            else:
                current = aggregate[key]
                high = max(current, value)
                aggregate[key] = high + math.log(math.exp(current - high) + math.exp(value - high))

        def _canonical_key(item: tuple[list[int], float, dict[str, object] | None]) -> tuple[bool, float, float]:
            text, canonical = _decoded(item)
            key = canonical if canonical is not None else f"\0{text}"
            return canonical is not None, aggregate[key], float(score_fn(item))

        ranked = sorted(beams, key=_canonical_key, reverse=True)
    else:
        raise ValueError(f"unsupported product.smiles_decode_final_rerank: {mode!r}")
    if not unique_canonical:
        return ranked
    out: list[tuple[list[int], float, dict[str, object] | None]] = []
    seen: set[str] = set()
    for item in ranked:
        text, canonical = _decoded(item)
        key = canonical if canonical is not None else f"\0{text}"
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def _decode_product_smiles_batch_from_memory(
    decoder: Any,
    decode_memory: dict[str, torch.Tensor],
    device: torch.device,
    product_cfg: dict[str, Any],
) -> list[tuple[list[str], int, float]]:
    memory = decode_memory.get("memory")
    if not isinstance(memory, torch.Tensor) or memory.ndim < 1:
        raise RuntimeError("Product SMILES decode memory must contain batched 'memory'")
    batch_size = int(memory.shape[0])
    beam_size = max(1, int(product_cfg.get("smiles_decode_beam_size", product_cfg.get("decode_beam_size", 5)) or 5))
    topk = max(1, int(product_cfg.get("smiles_decode_topk", product_cfg.get("decode_topk", beam_size)) or beam_size))
    max_len = int(
        product_cfg.get(
            "smiles_decode_max_len",
            product_cfg.get("decode_max_len", product_cfg.get("smiles_max_len", getattr(decoder, "max_len", 512))),
        )
        or getattr(decoder, "max_len", 512)
    )
    max_len = max(2, min(max_len, int(getattr(decoder, "max_len", max_len))))
    min_len = max(1, int(product_cfg.get("smiles_decode_min_len", 1) or 1))
    length_penalty = float(product_cfg.get("smiles_decode_length_penalty", 0.0) or 0.0)
    length_penalty_style = str(product_cfg.get("smiles_decode_length_penalty_style", "power") or "power").lower()
    final_rerank = str(product_cfg.get("smiles_decode_final_rerank", "beam") or "beam").lower()
    learned_rerank_modes = {"candidate_scorer", "learned_scorer", "scorer", "smiles_scorer"}
    learned_rerank = final_rerank in learned_rerank_modes
    unique_canonical = bool(
        product_cfg.get(
            "smiles_decode_unique_canonical",
            final_rerank in {"canonical", "canonical_aggregate"} or learned_rerank,
        )
    )
    eos_logit_bias = float(product_cfg.get("smiles_decode_eos_logit_bias", product_cfg.get("decode_eos_logit_bias", 0.0)) or 0.0)
    lexical_mask = bool(
        product_cfg.get("smiles_decode_lexical_mask", product_cfg.get("smiles_decode_grammar_mask", False))
    )
    max_paren_depth = int(product_cfg.get("smiles_decode_max_paren_depth", 12) or 12)
    tokenizer = _product_smiles_tokenizer(product_cfg, {})
    initial_state = (
        smiles_lexical_state_from_tokens([SMILES_BOS_TOKEN_ID], tokenizer=tokenizer) if lexical_mask else None
    )
    alive_by_sample: list[list[tuple[list[int], float, dict[str, object] | None]]] = [
        [([SMILES_BOS_TOKEN_ID], 0.0, initial_state)] for _ in range(batch_size)
    ]
    finished_by_sample: list[list[tuple[list[int], float, dict[str, object] | None]]] = [
        [] for _ in range(batch_size)
    ]
    candidate_pool_size = max(
        beam_size,
        int(product_cfg.get("smiles_decode_finished_beam_size", max(beam_size, topk)) or max(beam_size, topk)),
    )

    def _rank_key(item: tuple[list[int], float, dict[str, object] | None]) -> float:
        tokens, score, _state = item
        return _product_smiles_beam_rank_score(
            tokens,
            float(score),
            length_penalty=length_penalty,
            length_penalty_style=length_penalty_style,
        )

    for _ in range(max_len - 1):
        next_alive_by_sample: list[list[tuple[list[int], float, dict[str, object] | None]]] = [
            [] for _ in range(batch_size)
        ]
        active: list[tuple[int, list[int], float, dict[str, object] | None]] = []
        for sample_idx, beams in enumerate(alive_by_sample):
            for tokens, score, state in beams:
                active.append((sample_idx, tokens, score, state))
        if not active:
            break
        if active:
            prefix = torch.tensor(
                [tokens for _sample_idx, tokens, _score, _state in active],
                device=device,
                dtype=torch.long,
            )
            active_decode_memory = _select_product_smiles_decode_memory_rows(
                decode_memory,
                [sample_idx for sample_idx, _tokens, _score, _state in active],
            )
            logits_batch = decoder.next_logits_from_memory(active_decode_memory, prefix).float()
        else:
            logits_batch = torch.empty((0, decoder.vocab_size), device=device)
        for row_idx, (sample_idx, tokens, score, state) in enumerate(active):
            logits = logits_batch[row_idx]
            logits[SMILES_PAD_TOKEN_ID] = -float("inf")
            logits[SMILES_BOS_TOKEN_ID] = -float("inf")
            logits[SMILES_UNK_TOKEN_ID] = -float("inf")
            if lexical_mask:
                if state is None:
                    allowed = smiles_lexical_allowed_mask(
                        tokens,
                        tokenizer=tokenizer,
                        min_len=min_len,
                        max_paren_depth=max_paren_depth,
                        device=logits.device,
                    )
                else:
                    allowed = smiles_lexical_allowed_mask_from_state(
                        state,
                        tokenizer=tokenizer,
                        min_len=min_len,
                        max_paren_depth=max_paren_depth,
                        device=logits.device,
                    )
                logits = logits.masked_fill(~allowed, -float("inf"))
            if len(tokens) < min_len:
                logits[SMILES_EOS_TOKEN_ID] = -float("inf")
            elif eos_logit_bias != 0.0:
                logits[SMILES_EOS_TOKEN_ID] = logits[SMILES_EOS_TOKEN_ID] + eos_logit_bias
            if not torch.isfinite(logits).any():
                continue
            logp = F.log_softmax(logits, dim=-1)
            values, indices = torch.topk(logp, k=min(topk, int(logp.numel())))
            for value, token_id in zip(values.detach().cpu().tolist(), indices.detach().cpu().tolist(), strict=False):
                next_state = (
                    smiles_lexical_state_update(state, int(token_id), tokenizer=tokenizer)
                    if lexical_mask and state is not None
                    else state
                )
                item = (tokens + [int(token_id)], score + float(value), next_state)
                if int(token_id) == SMILES_EOS_TOKEN_ID:
                    finished_by_sample[sample_idx].append(item)
                else:
                    next_alive_by_sample[sample_idx].append(item)
        if not any(next_alive_by_sample) and not any(finished_by_sample):
            break

        alive_by_sample = [
            sorted(next_beams, key=_rank_key, reverse=True)[:beam_size] if next_beams else []
            for next_beams in next_alive_by_sample
        ]
        finished_by_sample = [
            sorted(beams, key=_rank_key, reverse=True)[:candidate_pool_size]
            for beams in finished_by_sample
        ]
    beams_by_sample = [
        sorted(finished + alive, key=_rank_key, reverse=True)[:candidate_pool_size]
        for finished, alive in zip(finished_by_sample, alive_by_sample, strict=True)
    ]
    candidate_scores_by_sample: list[dict[int, float]] = [dict() for _ in range(batch_size)]
    if learned_rerank and any(beams_by_sample):
        if not hasattr(decoder, "candidate_scores_from_memory") or getattr(decoder, "candidate_scorer", None) is None:
            raise RuntimeError("product.smiles_decode_final_rerank=candidate_scorer requires enabled candidate scorer")
        max_beams = max((len(beams) for beams in beams_by_sample), default=0)
        max_tokens = max((len(tokens) for beams in beams_by_sample for tokens, _score, _state in beams), default=1)
        max_tokens = max(1, min(int(max_tokens), int(getattr(decoder, "max_len", max_tokens))))
        candidate_ids = torch.full(
            (batch_size, max_beams, max_tokens),
            SMILES_PAD_TOKEN_ID,
            dtype=torch.long,
            device=device,
        )
        candidate_valid = torch.zeros((batch_size, max_beams, max_tokens), dtype=torch.bool, device=device)
        candidate_items: list[list[tuple[list[int], float, dict[str, object] | None] | None]] = [
            [None for _ in range(max_beams)] for _ in range(batch_size)
        ]
        for sample_idx, beams in enumerate(beams_by_sample):
            for beam_idx, item in enumerate(beams):
                tokens = item[0][:max_tokens]
                if not tokens:
                    continue
                candidate_ids[sample_idx, beam_idx, : len(tokens)] = torch.tensor(
                    tokens,
                    dtype=torch.long,
                    device=device,
                )
                candidate_valid[sample_idx, beam_idx, : len(tokens)] = True
                candidate_items[sample_idx][beam_idx] = item
        scorer_values = decoder.candidate_scores_from_memory(
            decode_memory,
            candidate_ids,
            candidate_valid,
            detach_hidden=True,
        ).detach()
        for sample_idx, items in enumerate(candidate_items):
            for beam_idx, item in enumerate(items):
                if item is None:
                    continue
                candidate_scores_by_sample[sample_idx][id(item)] = float(scorer_values[sample_idx, beam_idx].item())

    out: list[tuple[list[str], int, float]] = []
    for sample_idx, beams in enumerate(beams_by_sample):
        score_fn = _rank_key
        rerank_mode = final_rerank
        if learned_rerank:
            scorer_weight = float(product_cfg.get("smiles_decode_candidate_scorer_weight", 1.0) or 0.0)
            beam_weight = float(product_cfg.get("smiles_decode_candidate_scorer_beam_weight", 1.0) or 0.0)
            valid_bonus = float(product_cfg.get("smiles_decode_candidate_scorer_valid_bonus", 0.0) or 0.0)
            candidate_score_map = candidate_scores_by_sample[sample_idx]

            def _candidate_score(item: tuple[list[int], float, dict[str, object] | None]) -> float:
                text = decode_product_smiles_token_ids(item[0][1:], tokenizer=tokenizer)
                valid = _canonicalize_generated_smiles(text) is not None
                return (
                    beam_weight * float(_rank_key(item))
                    + scorer_weight * float(candidate_score_map.get(id(item), 0.0))
                    + (valid_bonus if valid else 0.0)
                )

            score_fn = _candidate_score
            rerank_mode = str(product_cfg.get("smiles_decode_candidate_scorer_base_rerank", "valid_first") or "valid_first")
        ranked_beams = _rerank_product_smiles_beams(
            beams,
            tokenizer=tokenizer,
            score_fn=score_fn,
            mode=rerank_mode,
            unique_canonical=unique_canonical,
        )
        smiles = [decode_product_smiles_token_ids(tokens[1:], tokenizer=tokenizer) for tokens, _score, _state in ranked_beams]
        first_len = 0.0
        if ranked_beams:
            first = ranked_beams[0][0]
            first_len = float(max(0, len(first) - 1))
        valid_count = sum(1 for item in smiles if _canonicalize_generated_smiles(item) is not None)
        out.append((smiles, valid_count, first_len))
    return out


@torch.no_grad()
def product_smiles_decode_counts(
    model: torch.nn.Module,
    batch: dict[str, Any],
    product_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
) -> torch.Tensor:
    base = model.module if hasattr(model, "module") else model
    batch = ensure_product_smiles_batch_labels(batch, product_cfg, model_cfg)
    out = base.forward_product_smiles_decode_memory(
        batch,
        ts_guide_source=str(product_cfg.get("ts_guide_source", "predicted")),
        ts_guide_mode=str(product_cfg.get("ts_guide_mode", "static_pair_bias")),
        ts_guide_oracle_prob=float(product_cfg.get("ts_guide_oracle_prob", 0.0) or 0.0),
    )
    targets = batch.get("product_smiles_target")
    if not isinstance(targets, list):
        raise RuntimeError("batch['product_smiles_target'] must be present for SMILES decode eval")
    counts = torch.zeros((8,), device=batch["D_R"].device, dtype=torch.float64)
    decoder = getattr(base, "product_smiles_decoder", None)
    if decoder is None:
        raise RuntimeError("Product SMILES decoder is not enabled")
    decode_memory = out["product_smiles_decode_memory"]
    decoded_rows = _decode_product_smiles_batch_from_memory(
        decoder,
        decode_memory,
        decode_memory["memory"].device,
        product_cfg,
    )
    dump_path_raw = product_cfg.get("smiles_decode_dump_path")
    dump_dist = dist.is_available() and dist.is_initialized()
    dump_rank = int(dist.get_rank()) if dump_dist else 0
    dump_all_ranks = bool(product_cfg.get("smiles_decode_dump_all_ranks", False))
    dump_rank_ok = (not dump_dist) or dump_all_ranks or dump_rank == 0
    dump_max = int(product_cfg.get("smiles_decode_dump_max_examples", 0) or 0)
    dump_written = int(product_cfg.get("_smiles_decode_dump_written", 0) or 0)
    dump_sources = batch.get("reactant_smiles_source")
    dump_work_ids = batch.get("work_id")
    dump_sample_ids = batch.get("sample_id")
    dump_data_sources = batch.get("data_source")
    if dump_path_raw and dump_all_ranks and dump_dist:
        dump_path_base = Path(str(dump_path_raw))
        dump_path_raw = str(
            dump_path_base.with_name(f"{dump_path_base.stem}.rank{dump_rank}{dump_path_base.suffix}")
        )
    if dump_path_raw and dump_rank_ok and dump_max > 0 and dump_written <= 0 and bool(
        product_cfg.get("smiles_decode_dump_overwrite", True)
    ):
        dump_path = Path(str(dump_path_raw))
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        dump_path.write_text("", encoding="utf-8")
    for idx, gold in enumerate(targets):
        if not str(gold):
            continue
        candidates, valid_count, first_len = decoded_rows[idx]
        canonical_candidates = [_canonicalize_generated_smiles(candidate) for candidate in candidates]
        canonical_gold, top1_exact, top3_exact, top5_exact, beam_oracle_exact = (
            _canonical_product_smiles_exact_flags(
                canonical_candidates,
                str(gold),
            )
        )
        if dump_path_raw and dump_rank_ok and dump_written < dump_max:
            dump_path = Path(str(dump_path_raw))
            dump_path.parent.mkdir(parents=True, exist_ok=True)
            source_text = ""
            if isinstance(dump_sources, list) and idx < len(dump_sources):
                source_text = str(dump_sources[idx])
            work_id = None
            if isinstance(dump_work_ids, list) and idx < len(dump_work_ids):
                try:
                    work_id = int(dump_work_ids[idx])
                except (TypeError, ValueError):
                    work_id = None
            row = {
                "work_id": work_id,
                "sample_id": str(dump_sample_ids[idx]) if isinstance(dump_sample_ids, list) and idx < len(dump_sample_ids) else "",
                "data_source": str(dump_data_sources[idx]) if isinstance(dump_data_sources, list) and idx < len(dump_data_sources) else "",
                "source": source_text,
                "target": str(gold),
                "canonical_target": canonical_gold,
                "candidates": [str(candidate) for candidate in candidates],
                "canonical_candidates": canonical_candidates,
                "top1_exact": bool(top1_exact),
                "top3_exact": bool(top3_exact),
                "top5_exact": bool(top5_exact),
                "beam_oracle_exact": bool(beam_oracle_exact),
                "valid_count": int(valid_count),
                "first_len": float(first_len),
            }
            with dump_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            dump_written += 1
            product_cfg["_smiles_decode_dump_written"] = dump_written
        counts[0] += 1.0
        counts[1] += 1.0 if top1_exact else 0.0
        counts[2] += 1.0 if top5_exact else 0.0
        counts[3] += float(valid_count)
        counts[4] += float(len(candidates))
        counts[5] += float(first_len)
        counts[6] += 1.0 if beam_oracle_exact else 0.0
        counts[7] += 1.0 if top3_exact else 0.0
    return counts


@torch.no_grad()
def evaluate_smiles(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_cfg: dict[str, Any],
    *,
    distributed: bool,
    product_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    max_examples: int = 0,
    max_batches: int = 0,
    feature_dims: dict[str, int] | None = None,
    decode_loader: DataLoader | None = None,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    sums = torch.zeros((len(PRODUCT_METRIC_KEYS) + 1,), device=device, dtype=torch.float64)
    decode_counts = torch.zeros((8,), device=device, dtype=torch.float64)
    raw_counts = torch.zeros((2,), device=device, dtype=torch.float64)
    decode_max_len_counts = torch.zeros((2,), device=device, dtype=torch.float64)
    reduction_keys = tuple(
        dict.fromkeys(
            key
            for _, numerator_key, denominator_key in _PRODUCT_SMILES_GLOBAL_REDUCTION_SPECS
            for key in (numerator_key, denominator_key)
        )
    )
    reduction_key_to_idx = {key: idx for idx, key in enumerate(reduction_keys)}
    reduction_sums = torch.zeros((len(reduction_keys),), device=device, dtype=torch.float64)
    seen_metric_keys: set[str] = set()
    seen = 0
    decode_seen = 0
    decode_eval_requested = bool(product_cfg.get("decode_eval", product_cfg.get("smiles_decode_eval", True)))
    decode_min_token_acc = float(
        product_cfg.get("smiles_decode_min_token_acc", product_cfg.get("decode_min_token_acc", 0.8)) or 0.0
    )
    decode_eval_inline = decode_eval_requested and decode_min_token_acc <= 0.0 and decode_loader is None
    per_rank_example_limit = 0
    world = dist.get_world_size() if distributed and dist.is_initialized() else 1
    if max_examples and max_examples > 0:
        per_rank_example_limit = max(1, int(math.ceil(float(max_examples) / float(max(world, 1)))))

    def _run_decode_for_batch(batch: dict[str, Any], metrics: dict[str, torch.Tensor]) -> None:
        nonlocal decode_seen
        nonlocal decode_counts
        decode_product_cfg = product_cfg
        early_decode_active = False
        early_decode_skip = False
        early_max_len = int(product_cfg.get("smiles_decode_early_max_len", 0) or 0)
        early_until_eos_pred = float(product_cfg.get("smiles_decode_early_until_eos_pred_rate", 0.0) or 0.0)
        eos_metric = metrics.get("product_smiles_eos_pred_rate")
        eos_pred_rate = float(eos_metric.detach().float().item()) if torch.is_tensor(eos_metric) else 1.0
        if early_max_len > 0 and early_until_eos_pred > 0.0 and eos_pred_rate < early_until_eos_pred:
            early_decode_active = True
            decode_product_cfg = dict(product_cfg)
            full_max_len = int(
                product_cfg.get(
                    "smiles_decode_max_len",
                    product_cfg.get("decode_max_len", product_cfg.get("smiles_max_len", early_max_len)),
                )
                or early_max_len
            )
            decode_product_cfg["smiles_decode_max_len"] = max(2, min(int(early_max_len), int(full_max_len)))
            if bool(product_cfg.get("smiles_decode_early_skip", False)):
                early_decode_skip = True
                topk_gate = float(product_cfg.get("smiles_decode_early_until_eos_topk_acc", 0.0) or 0.0)
                if topk_gate > 0.0:
                    eos_topk_metric = metrics.get("product_smiles_eos_topk_acc")
                    eos_topk_acc = (
                        float(eos_topk_metric.detach().float().item()) if torch.is_tensor(eos_topk_metric) else 1.0
                    )
                    early_decode_skip = eos_topk_acc < topk_gate
        # A separate decode loader is already built from the globally selected
        # decode subset. Reapplying a per-rank limit here can drop examples when
        # atom-bucket batches contain uneven numbers of rows across ranks.
        decode_limit = (
            0
            if decode_loader is not None
            else int(product_cfg.get("smiles_decode_max_examples", 0) or 0)
        )
        early_decode_limit = int(product_cfg.get("smiles_decode_early_max_examples", 0) or 0)
        if early_decode_active and early_decode_limit > 0:
            decode_limit = early_decode_limit if decode_limit <= 0 else min(decode_limit, early_decode_limit)
        decode_batch = batch
        if early_decode_active and early_decode_skip:
            decode_batch = batch
        elif decode_limit > 0:
            per_rank_decode_limit = max(1, int(math.ceil(float(decode_limit) / float(max(world, 1)))))
            remaining_decode = per_rank_decode_limit - decode_seen
            if remaining_decode <= 0:
                decode_batch = batch
            elif remaining_decode < int(batch["R_atom_mask"].shape[0]):
                decode_batch = _slice_product_smiles_decode_batch_rows(batch, remaining_decode)
        if decode_batch is not None:
            decoded_bsz = float(decode_batch["R_atom_mask"].shape[0])
            decode_counts += product_smiles_decode_counts(model, decode_batch, decode_product_cfg, model_cfg)
            decode_seen += int(decoded_bsz)
        else:
            decoded_bsz = 0.0
        effective_max_len = float(
            int(
                decode_product_cfg.get(
                    "smiles_decode_max_len",
                    decode_product_cfg.get("decode_max_len", decode_product_cfg.get("smiles_max_len", 0)),
                )
                or 0
            )
        )
        if decoded_bsz > 0.0:
            decode_max_len_counts[0] += effective_max_len * decoded_bsz
            decode_max_len_counts[1] += decoded_bsz

    for batch_idx, raw_batch in enumerate(loader):
        if max_batches and max_batches > 0 and batch_idx >= max_batches:
            break
        if per_rank_example_limit and seen >= per_rank_example_limit:
            break
        batch = to_device(raw_batch, device)
        if feature_dims is not None:
            batch = pad_batch_feature_dims(batch, feature_dims)
        batch = ensure_product_smiles_batch_labels(batch, product_cfg, model_cfg)
        batch = batch
        out = model(
            batch,
            task="product_smiles",
            product_ts_guide_source=str(product_cfg.get("ts_guide_source", "predicted")),
            product_ts_guide_mode=str(product_cfg.get("ts_guide_mode", "static_pair_bias")),
            product_ts_guide_oracle_prob=float(product_cfg.get("ts_guide_oracle_prob", 0.0) or 0.0),
        )
        metrics = compute_product_smiles_loss(out, batch, loss_cfg)
        for key, idx in reduction_key_to_idx.items():
            value = metrics.get(key)
            if not isinstance(value, torch.Tensor) or value.numel() != 1:
                raise RuntimeError(f"missing scalar Product SMILES validation reducer {key!r}")
            reduction_sums[idx] += value.detach().double().reshape(())
        if decode_eval_inline:
            _run_decode_for_batch(batch, metrics)
        bsz = float(batch["R_atom_mask"].shape[0])
        raw_counts[0] += _raw_unimol2_available_fraction(batch) * bsz
        raw_counts[1] += bsz
        seen += int(bsz)
        for idx, key in enumerate(PRODUCT_METRIC_KEYS):
            if key in metrics:
                sums[idx] += metrics[key].detach().double() * bsz
                seen_metric_keys.add(key)
        sums[-1] += bsz
    if distributed:
        dist.all_reduce(sums, op=dist.ReduceOp.SUM)
        dist.all_reduce(raw_counts, op=dist.ReduceOp.SUM)
        dist.all_reduce(reduction_sums, op=dist.ReduceOp.SUM)
    denom = sums[-1].clamp_min(1.0)
    out_metrics = {
        key: (sums[idx] / denom).item()
        for idx, key in enumerate(PRODUCT_METRIC_KEYS)
        if key in seen_metric_keys
    }
    out_metrics["examples"] = denom.item()
    out_metrics["unimol2_raw_available_frac"] = (raw_counts[0] / raw_counts[1].clamp_min(1.0)).item()
    for metric_key, numerator_key, denominator_key in _PRODUCT_SMILES_GLOBAL_REDUCTION_SPECS:
        numerator = reduction_sums[reduction_key_to_idx[numerator_key]]
        denominator = reduction_sums[reduction_key_to_idx[denominator_key]]
        out_metrics[metric_key] = (numerator / denominator.clamp_min(1.0)).item()
    total_loss_terms = (
        ("lambda_product_smiles_ce", None, "loss_product_smiles_ce", 1.0),
        (
            "lambda_product_smiles_copy_gate_mean",
            None,
            "loss_product_smiles_copy_gate_mean",
            0.0,
        ),
        (
            "lambda_product_smiles_copy_neg_bce",
            None,
            "loss_product_smiles_copy_neg_bce",
            0.0,
        ),
        (
            "lambda_product_smiles_rc_bce",
            "lambda_product_rc_bce",
            "loss_product_smiles_rc_bce",
            0.0,
        ),
        (
            "lambda_product_smiles_candidate_scorer_bce",
            None,
            "loss_product_smiles_candidate_scorer_bce",
            0.0,
        ),
        (
            "lambda_product_smiles_candidate_scorer_list_ce",
            None,
            "loss_product_smiles_candidate_scorer_list_ce",
            0.0,
        ),
    )
    total_loss = 0.0
    for lambda_key, legacy_lambda_key, metric_key, default_weight in total_loss_terms:
        if lambda_key in loss_cfg:
            raw_weight = loss_cfg[lambda_key]
        elif legacy_lambda_key is not None and legacy_lambda_key in loss_cfg:
            raw_weight = loss_cfg[legacy_lambda_key]
        else:
            raw_weight = default_weight
        weight = default_weight if raw_weight is None else float(raw_weight)
        total_loss += weight * float(out_metrics[metric_key])
    out_metrics["loss"] = total_loss
    skipped_low_token_acc = False
    if decode_eval_requested and (decode_min_token_acc > 0.0 or decode_loader is not None):
        out_metrics["product_smiles_decode_min_token_acc"] = decode_min_token_acc
        token_acc = float(out_metrics.get("product_smiles_token_acc", 0.0) or 0.0)
        if decode_min_token_acc <= 0.0 or token_acc >= decode_min_token_acc:
            decode_seen = 0
            decode_counts.zero_()
            decode_max_len_counts.zero_()
            second_seen = 0
            decode_source_loader = decode_loader if decode_loader is not None else loader
            for batch_idx, raw_batch in enumerate(decode_source_loader):
                if max_batches and max_batches > 0 and batch_idx >= max_batches:
                    break
                if per_rank_example_limit and second_seen >= per_rank_example_limit:
                    break
                batch = to_device(raw_batch, device)
                if feature_dims is not None:
                    batch = pad_batch_feature_dims(batch, feature_dims)
                batch = ensure_product_smiles_batch_labels(batch, product_cfg, model_cfg)
                batch = batch
                _run_decode_for_batch(batch, {})
                second_seen += int(batch["R_atom_mask"].shape[0])
        else:
            skipped_low_token_acc = True
        out_metrics["product_smiles_decode_skipped_low_token_acc"] = 1.0 if skipped_low_token_acc else 0.0
    if distributed:
        dist.all_reduce(decode_counts, op=dist.ReduceOp.SUM)
        dist.all_reduce(decode_max_len_counts, op=dist.ReduceOp.SUM)
    decode_examples = float(decode_counts[0].item())
    if decode_examples > 0.0:
        candidate_count = max(float(decode_counts[4].item()), 1.0)
        out_metrics["product_smiles_top1_exact"] = float(decode_counts[1].item()) / decode_examples
        out_metrics["product_smiles_top3_exact"] = float(decode_counts[7].item()) / decode_examples
        out_metrics["product_smiles_top5_exact"] = float(decode_counts[2].item()) / decode_examples
        out_metrics["product_smiles_beam_oracle_exact"] = float(decode_counts[6].item()) / decode_examples
        out_metrics["product_smiles_valid_rate"] = float(decode_counts[3].item()) / candidate_count
        out_metrics["product_smiles_decode_candidate_mean"] = float(decode_counts[4].item()) / decode_examples
        out_metrics["product_smiles_decode_len_mean"] = float(decode_counts[5].item()) / decode_examples
        out_metrics["product_smiles_decode_examples"] = decode_examples
        out_metrics["product_smiles_decode_effective_max_len"] = (
            decode_max_len_counts[0] / decode_max_len_counts[1].clamp_min(1.0)
        ).item()
        out_metrics["product_smiles_decode_performed"] = 1.0
    elif decode_eval_requested:
        out_metrics["product_smiles_decode_candidate_mean"] = 0.0
        out_metrics["product_smiles_decode_len_mean"] = 0.0
        out_metrics["product_smiles_decode_examples"] = 0.0
        out_metrics["product_smiles_decode_effective_max_len"] = 0.0
        out_metrics["product_smiles_decode_performed"] = 0.0
    if was_training:
        model.train()
    return out_metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Train or evaluate ZymPro product generation.")
    parser.add_argument("--config", type=Path, default=Path("configs/product.yaml"))
    parser.add_argument("--num-batches", "--num_batches", type=int, default=0)
    parser.add_argument("--max-steps", "--max_steps", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--ddp-backend", default=None)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--wandb-run-name", default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument(
        "--skip-final-eval",
        action="store_true",
        help="Skip the final validation/decode pass; intended for short smoke runs.",
    )
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--auto-resume", action="store_true")
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Load the configured/resumed checkpoint, run the standard validation pass, and exit without training.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    ddp_cfg = cfg.get("ddp", {})
    distributed, rank, local_rank, world_size = setup_distributed(args.ddp_backend or ddp_cfg.get("backend", "gloo"))
    seed_all(int(cfg.get("seed", 17)) + rank)
    train_cfg = cfg.get("train", {})
    if args.output_dir is not None:
        train_cfg["output_dir"] = str(args.output_dir.resolve())
    if args.log_every is not None:
        train_cfg["log_every"] = int(args.log_every)
    if args.skip_final_eval:
        train_cfg["skip_final_eval"] = True
    task = "smiles_ar"
    product_cfg = dict(cfg.get("product", {}) or {})
    data_cfg = dict(cfg["data"])
    extra_train_specs = (
        data_cfg.pop("extra_train_datasets", None)
        or train_cfg.get("extra_train_datasets", None)
        or cfg.get("train_extra_datasets", None)
        or []
    )
    extra_val_specs = data_cfg.pop("extra_val_datasets", None) or train_cfg.get("extra_val_datasets", None) or []
    extra_test_specs = data_cfg.pop("extra_test_datasets", None) or train_cfg.get("extra_test_datasets", None) or []
    external_only = bool(data_cfg.pop("external_only", train_cfg.get("external_only", False)))
    allow_empty_base_train = bool(data_cfg.pop("allow_empty_base_train", train_cfg.get("allow_empty_base_train", False)))
    base_train_weight = float(data_cfg.pop("base_train_weight", train_cfg.get("base_train_weight", 1.0)))
    mixed_train_epoch_size = data_cfg.pop("mixed_train_epoch_size", train_cfg.get("mixed_train_epoch_size", None))
    mixed_train_full_epoch = bool(data_cfg.pop("mixed_train_full_epoch", train_cfg.get("mixed_train_full_epoch", False)))
    data_cfg["include_product_bonds"] = True
    float(data_cfg.pop("max_product_distance_A", data_cfg.get("max_ts_distance", 80.0)))
    model_cfg = dict(cfg.get("model", {}))
    model_cfg["use_product_bond_head"] = bool(
        model_cfg.get("use_product_bond_head", False) or task in {"bond", "categorical_bond_diffusion", "geometry"}
    )
    model_cfg["use_product_smiles_decoder"] = True
    model_cfg.setdefault("use_product_bond_head", False)
    model_cfg["product_smiles_max_len"] = _product_smiles_max_len(product_cfg, model_cfg)
    model_cfg["product_smiles_tokenizer"] = _product_smiles_tokenizer(product_cfg, model_cfg)
    _configure_product_smiles_vocab(product_cfg, model_cfg)
    model_cfg["product_smiles_memory_mode"] = _product_smiles_memory_mode(product_cfg, model_cfg)
    use_token_encoder = bool(
        product_cfg.get(
            "smiles_token_encoder",
            product_cfg.get("token_encoder", model_cfg.get("use_product_smiles_token_encoder", False)),
        )
    )
    model_cfg["use_product_smiles_token_encoder"] = use_token_encoder
    if use_token_encoder:
        model_cfg["product_smiles_memory_mode"] = "atom_only"
    model_cfg["product_smiles_source_num_layers"] = int(
        product_cfg.get(
            "smiles_source_num_layers",
            model_cfg.get("product_smiles_source_num_layers", 2),
        )
        or 0
    )
    if use_token_encoder:
        model_cfg["product_smiles_source_num_layers"] = 0
    model_cfg["product_smiles_source_copy_logit_bias"] = float(
        product_cfg.get(
            "smiles_source_copy_logit_bias",
            model_cfg.get("product_smiles_source_copy_logit_bias", 0.0),
        )
        or 0.0
    )
    model_cfg["product_smiles_source_copy_mode"] = str(
        product_cfg.get(
            "smiles_source_copy_mode",
            model_cfg.get("product_smiles_source_copy_mode", "none"),
        )
        or "none"
    )
    if use_token_encoder:
        model_cfg["product_smiles_source_copy_mode"] = "none"
    model_cfg["product_smiles_token_encoder_num_layers"] = int(
        product_cfg.get(
            "smiles_token_encoder_num_layers",
            model_cfg.get(
                "product_smiles_token_encoder_num_layers",
                product_cfg.get("smiles_source_num_layers", 3),
            ),
        )
        or 0
    )
    model_cfg["product_smiles_token_encoder_num_heads"] = int(
        product_cfg.get(
            "smiles_token_encoder_num_heads",
            model_cfg.get("product_smiles_token_encoder_num_heads", model_cfg.get("product_smiles_num_heads", 8)),
        )
        or 1
    )
    model_cfg["product_smiles_token_encoder_dropout"] = float(
        product_cfg.get(
            "smiles_token_encoder_dropout",
            model_cfg.get("product_smiles_token_encoder_dropout", model_cfg.get("product_smiles_dropout", 0.05)),
        )
        or 0.0
    )
    model_cfg["product_smiles_token_encoder_hidden_mult"] = float(
        product_cfg.get(
            "smiles_token_encoder_hidden_mult",
            model_cfg.get("product_smiles_token_encoder_hidden_mult", model_cfg.get("product_smiles_hidden_mult", 4.0)),
        )
        or 1.0
    )
    model_cfg["product_smiles_token_encoder_atom_init"] = bool(
        product_cfg.get(
            "smiles_token_encoder_atom_init",
            model_cfg.get("product_smiles_token_encoder_atom_init", False),
        )
    )
    model_cfg["product_smiles_token_encoder_atom_gate_init"] = float(
        product_cfg.get(
            "smiles_token_encoder_atom_gate_init",
            model_cfg.get("product_smiles_token_encoder_atom_gate_init", 0.0),
        )
        or 0.0
    )
    model_cfg["product_smiles_token_encoder_atom_scale"] = float(
        product_cfg.get(
            "smiles_token_encoder_atom_scale",
            model_cfg.get("product_smiles_token_encoder_atom_scale", 1.0),
        )
        or 0.0
    )
    model_cfg["product_smiles_token_ts_pair_bias"] = bool(
        product_cfg.get(
            "smiles_token_ts_pair_bias",
            model_cfg.get("product_smiles_token_ts_pair_bias", use_token_encoder),
        )
    )
    model_cfg["product_smiles_token_ts_bias_gate_init"] = float(
        product_cfg.get(
            "smiles_token_ts_bias_gate_init",
            model_cfg.get("product_smiles_token_ts_bias_gate_init", 0.5),
        )
        or 0.0
    )
    model_cfg["product_smiles_token_ts_bias_scale"] = float(
        product_cfg.get(
            "smiles_token_ts_bias_scale",
            model_cfg.get("product_smiles_token_ts_bias_scale", product_cfg.get("ts_guide_bias_scale", 1.0)),
        )
        or 0.0
    )
    model_cfg["product_smiles_token_ts_bias_max"] = float(
        product_cfg.get(
            "smiles_token_ts_bias_max",
            model_cfg.get("product_smiles_token_ts_bias_max", 4.0),
        )
        or 0.0
    )
    model_cfg["product_smiles_token_enzyme_tokens"] = bool(
        product_cfg.get(
            "smiles_token_encoder_enzyme_tokens",
            product_cfg.get(
                "smiles_token_enzyme_tokens",
                model_cfg.get("product_smiles_token_enzyme_tokens", False),
            ),
        )
    )
    model_cfg["product_smiles_token_enzyme_gate_init"] = float(
        product_cfg.get(
            "smiles_token_enzyme_gate_init",
            model_cfg.get("product_smiles_token_enzyme_gate_init", 0.2),
        )
        or 0.0
    )
    model_cfg["product_smiles_token_enzyme_scale"] = float(
        product_cfg.get(
            "smiles_token_enzyme_scale",
            model_cfg.get("product_smiles_token_enzyme_scale", 1.0),
        )
        or 0.0
    )
    model_cfg["product_smiles_token_enzyme_pair_bias"] = bool(
        product_cfg.get(
            "smiles_token_enzyme_pair_bias",
            model_cfg.get("product_smiles_token_enzyme_pair_bias", False),
        )
    )
    model_cfg["product_smiles_token_enzyme_pair_bias_gate_init"] = float(
        product_cfg.get(
            "smiles_token_enzyme_pair_bias_gate_init",
            model_cfg.get("product_smiles_token_enzyme_pair_bias_gate_init", 0.2),
        )
        or 0.0
    )
    model_cfg["product_smiles_token_enzyme_pair_bias_scale"] = float(
        product_cfg.get(
            "smiles_token_enzyme_pair_bias_scale",
            model_cfg.get("product_smiles_token_enzyme_pair_bias_scale", 0.2),
        )
        or 0.0
    )
    model_cfg["product_smiles_token_enzyme_pair_bias_max"] = float(
        product_cfg.get(
            "smiles_token_enzyme_pair_bias_max",
            model_cfg.get("product_smiles_token_enzyme_pair_bias_max", 4.0),
        )
        or 0.0
    )
    model_cfg["product_smiles_token_ee_pair_bias"] = bool(
        product_cfg.get(
            "smiles_token_ee_pair_bias",
            model_cfg.get("product_smiles_token_ee_pair_bias", False),
        )
    )
    model_cfg["product_smiles_source_copy_gate_init"] = float(
        product_cfg.get(
            "smiles_source_copy_gate_init",
            model_cfg.get("product_smiles_source_copy_gate_init", 0.0),
        )
        or 0.0
    )
    model_cfg["product_smiles_source_copy_gate_cap_start"] = float(
        product_cfg.get(
            "smiles_source_copy_gate_cap_start",
            model_cfg.get("product_smiles_source_copy_gate_cap_start", 1.0),
        )
        or 0.0
    )
    model_cfg["product_smiles_source_copy_gate_cap_end"] = float(
        product_cfg.get(
            "smiles_source_copy_gate_cap_end",
            model_cfg.get("product_smiles_source_copy_gate_cap_end", 1.0),
        )
        or 0.0
    )
    model_cfg["product_smiles_source_copy_gate_cap_warmup_steps"] = int(
        product_cfg.get(
            "smiles_source_copy_gate_cap_warmup_steps",
            model_cfg.get("product_smiles_source_copy_gate_cap_warmup_steps", 0),
        )
        or 0
    )
    model_cfg["product_smiles_source_copy_step_offset"] = int(
        product_cfg.get(
            "smiles_source_copy_step_offset",
            model_cfg.get("product_smiles_source_copy_step_offset", 0),
        )
        or 0
    )
    model_cfg["product_smiles_atom_memory_scale"] = float(
        product_cfg.get(
            "smiles_atom_memory_scale",
            model_cfg.get("product_smiles_atom_memory_scale", 1.0),
        )
        or 0.0
    )
    model_cfg["product_smiles_pair_memory_scale"] = float(
        product_cfg.get(
            "smiles_pair_memory_scale",
            model_cfg.get("product_smiles_pair_memory_scale", 1.0),
        )
        or 0.0
    )
    model_cfg["product_smiles_atom_memory_unmask_start_step"] = int(
        product_cfg.get(
            "smiles_atom_memory_unmask_start_step",
            model_cfg.get("product_smiles_atom_memory_unmask_start_step", 0),
        )
        or 0
    )
    model_cfg["product_smiles_atom_memory_unmask_warmup_steps"] = int(
        product_cfg.get(
            "smiles_atom_memory_unmask_warmup_steps",
            model_cfg.get("product_smiles_atom_memory_unmask_warmup_steps", 0),
        )
        or 0
    )
    default_source_graph_gate = (
        0.2
        if str(model_cfg.get("product_smiles_memory_mode", "")).lower() == "source_primary"
        or bool(product_cfg.get("smiles_source_token_atom_mask", product_cfg.get("source_token_atom_mask", False)))
        else 0.0
    )
    model_cfg["product_smiles_source_graph_gate_init"] = float(
        product_cfg.get(
            "smiles_source_graph_gate_init",
            model_cfg.get("product_smiles_source_graph_gate_init", default_source_graph_gate),
        )
        or 0.0
    )
    model_cfg["product_smiles_source_graph_scale"] = float(
        product_cfg.get(
            "smiles_source_graph_scale",
            model_cfg.get("product_smiles_source_graph_scale", 1.0),
        )
        or 0.0
    )
    model_cfg["product_smiles_source_pair_bias"] = bool(
        product_cfg.get(
            "smiles_source_pair_bias",
            model_cfg.get("product_smiles_source_pair_bias", False),
        )
    )
    default_source_pair_bias_gate = 0.2 if bool(model_cfg["product_smiles_source_pair_bias"]) else 0.0
    model_cfg["product_smiles_source_pair_bias_gate_init"] = float(
        product_cfg.get(
            "smiles_source_pair_bias_gate_init",
            model_cfg.get("product_smiles_source_pair_bias_gate_init", default_source_pair_bias_gate),
        )
        or 0.0
    )
    model_cfg["product_smiles_source_pair_bias_scale"] = float(
        product_cfg.get(
            "smiles_source_pair_bias_scale",
            model_cfg.get("product_smiles_source_pair_bias_scale", 1.0),
        )
        or 0.0
    )
    model_cfg["product_smiles_source_pair_bias_max"] = float(
        product_cfg.get(
            "smiles_source_pair_bias_max",
            model_cfg.get("product_smiles_source_pair_bias_max", 4.0),
        )
        or 0.0
    )
    model_cfg["product_smiles_vocab_size"] = int(
        product_cfg.get(
            "smiles_vocab_size",
            model_cfg.get(
                "product_smiles_vocab_size",
                product_smiles_vocab_size(model_cfg["product_smiles_tokenizer"]),
            ),
        )
        or product_smiles_vocab_size(model_cfg["product_smiles_tokenizer"])
    )
    model_cfg["use_product_atom_source_adapter"] = bool(
        product_cfg.get(
            "smiles_atom_source_adapter",
            product_cfg.get(
                "build_source_smiles_for_atom_adapter",
                product_cfg.get(
                    "smiles_build_source_for_atom_adapter",
                    model_cfg.get("use_product_atom_source_adapter", False),
                ),
            ),
        )
    )
    model_cfg["product_atom_source_adapter_vocab_size"] = int(
        product_cfg.get(
            "smiles_atom_source_adapter_vocab_size",
            model_cfg.get("product_atom_source_adapter_vocab_size", model_cfg["product_smiles_vocab_size"]),
        )
        or model_cfg["product_smiles_vocab_size"]
    )
    model_cfg["product_atom_source_adapter_max_len"] = int(
        product_cfg.get(
            "smiles_atom_source_adapter_max_len",
            model_cfg.get("product_atom_source_adapter_max_len", model_cfg["product_smiles_max_len"]),
        )
        or model_cfg["product_smiles_max_len"]
    )
    model_cfg["product_atom_source_adapter_num_layers"] = int(
        product_cfg.get(
            "smiles_atom_source_adapter_num_layers",
            model_cfg.get("product_atom_source_adapter_num_layers", model_cfg.get("product_smiles_source_num_layers", 2)),
        )
        or 0
    )
    model_cfg["product_atom_source_adapter_num_heads"] = int(
        product_cfg.get(
            "smiles_atom_source_adapter_num_heads",
            model_cfg.get("product_atom_source_adapter_num_heads", model_cfg.get("product_smiles_num_heads", 8)),
        )
        or 1
    )
    model_cfg["product_atom_source_adapter_dropout"] = float(
        product_cfg.get(
            "smiles_atom_source_adapter_dropout",
            model_cfg.get("product_atom_source_adapter_dropout", model_cfg.get("product_smiles_dropout", 0.05)),
        )
        or 0.0
    )
    model_cfg["product_atom_source_adapter_hidden_mult"] = float(
        product_cfg.get(
            "smiles_atom_source_adapter_hidden_mult",
            model_cfg.get("product_atom_source_adapter_hidden_mult", model_cfg.get("product_smiles_hidden_mult", 4.0)),
        )
        or 1.0
    )
    model_cfg["product_atom_source_adapter_gate_init"] = float(
        product_cfg.get(
            "smiles_atom_source_adapter_gate_init",
            model_cfg.get("product_atom_source_adapter_gate_init", 0.0),
        )
        or 0.0
    )
    model_cfg["product_atom_source_adapter_scale"] = float(
        product_cfg.get(
            "smiles_atom_source_adapter_scale",
            model_cfg.get("product_atom_source_adapter_scale", 1.0),
        )
        or 0.0
    )
    model_cfg["use_product_smiles_candidate_scorer"] = bool(
        product_cfg.get(
            "smiles_candidate_scorer",
            model_cfg.get(
                "use_product_smiles_candidate_scorer",
                (
                    float(cfg.get("loss", {}).get("lambda_product_smiles_candidate_scorer_bce", 0.0) or 0.0) > 0.0
                    or float(cfg.get("loss", {}).get("lambda_product_smiles_candidate_scorer_list_ce", 0.0) or 0.0)
                    > 0.0
                ),
            ),
        )
    )
    model_cfg["product_smiles_candidate_scorer_dropout"] = float(
        product_cfg.get(
            "smiles_candidate_scorer_dropout",
            model_cfg.get("product_smiles_candidate_scorer_dropout", 0.05),
        )
        or 0.0
    )
    model_cfg["product_smiles_candidate_scorer_hidden_mult"] = float(
        product_cfg.get(
            "smiles_candidate_scorer_hidden_mult",
            model_cfg.get("product_smiles_candidate_scorer_hidden_mult", 2.0),
        )
        or 2.0
    )
    product_cfg.setdefault("ts_guide_source", "predicted")
    product_cfg.setdefault("ts_guide_mode", "static_pair_bias")
    product_cfg.setdefault("use_step_synchronized_ts_guidance", False)
    product_cfg.setdefault("cache_predicted_ts_guidance", False)
    source_name = str(product_cfg.get("ts_guide_source", "")).lower()
    if product_cfg.get("ts_guide_cache_dir") or source_name in {"cache", "cached", "precomputed"}:
        cache_dir = str(product_cfg.get("ts_guide_cache_dir", data_cfg.get("ts_guidance_cache_dir", "")) or "")
        if source_name in {"cache", "cached", "precomputed"} and not cache_dir:
            raise ValueError("product.ts_guide_source=cache requires product.ts_guide_cache_dir or data.ts_guidance_cache_dir")
        data_cfg["ts_guidance_cache_dir"] = cache_dir
        data_cfg["ts_guidance_cache_key"] = str(product_cfg.get("ts_guide_cache_key", data_cfg.get("ts_guidance_cache_key", "D_hat_TS")))
        data_cfg["ts_guidance_cache_required"] = bool(
            product_cfg.get(
                "ts_guide_cache_required",
                source_name in {"cache", "cached", "precomputed"},
            )
        )
    model_cfg["product_ts_guide_mode"] = str(product_cfg.get("ts_guide_mode", "static_pair_bias"))
    model_cfg["product_ts_guide_detach"] = bool(product_cfg.get("ts_guide_detach", model_cfg.get("product_ts_guide_detach", True)))
    model_cfg["product_ts_guide_activation_checkpoint"] = bool(
        product_cfg.get("ts_guide_activation_checkpoint", model_cfg.get("product_ts_guide_activation_checkpoint", False))
    )
    model_cfg["product_ts_guide_num_rbf"] = int(product_cfg.get("ts_guide_num_rbf", 32))
    model_cfg["product_ts_guide_cutoff_A"] = float(product_cfg.get("ts_guide_cutoff_A", data_cfg.get("max_ts_distance", 40.0)))
    model_cfg["product_ts_guide_bias_scale"] = float(product_cfg.get("ts_guide_bias_scale", model_cfg.get("product_ts_guide_bias_scale", 1.0)) or 0.0)
    model_cfg["product_ts_reactant_delta_bias"] = bool(product_cfg.get("ts_reactant_delta_bias", model_cfg.get("product_ts_reactant_delta_bias", False)))
    model_cfg["product_ts_delta_num_rbf"] = int(product_cfg.get("ts_delta_num_rbf", model_cfg.get("product_ts_delta_num_rbf", 32)))
    model_cfg["product_ts_delta_cutoff_A"] = float(product_cfg.get("ts_delta_cutoff_A", model_cfg.get("product_ts_delta_cutoff_A", 10.0)))
    model_cfg["product_ts_delta_abs"] = bool(product_cfg.get("ts_delta_abs", model_cfg.get("product_ts_delta_abs", False)))
    if "distance_scale_A" not in model_cfg:
        model_cfg["distance_scale_A"] = float(data_cfg.get("distance_scale", 10.0))
    if "residual_target_scale_A" not in model_cfg and "residual_target_scale_A" in data_cfg:
        model_cfg["residual_target_scale_A"] = float(data_cfg["residual_target_scale_A"])
    out_dir = Path(train_cfg.get("output_dir", "runs/q15_product_bond"))
    base_seed = int(cfg.get("seed", 17))
    pretrain_marker = out_dir / (
        f".pretrain_ready_{base_seed}_{os.environ.get('MASTER_PORT', 'single')}_"
        f"{os.environ.get('TORCHELASTIC_RESTART_COUNT', '0')}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        pretrain_marker.unlink(missing_ok=True)

    record_cache_path = data_cfg.pop("record_cache_path", None)
    if external_only:

        def _build_fixed_external_split(raw_specs: Any, split_name: str) -> Dataset:
            specs = list(raw_specs or [])
            if len(specs) != 1:
                raise ValueError(
                    f"data.external_only=true requires exactly one extra_{split_name}_datasets entry, got {len(specs)}"
                )
            spec = dict(specs[0])
            spec.pop("name", None)
            spec.pop("weight", None)
            spec.pop("sampling_weight", None)
            spec.setdefault("prefilter", False)
            spec.setdefault("strict_getitem", True)
            return build_external_q15_dataset(spec, default_split=split_name, default_task="product")

        dataset = Q15FixedSplitConcatDataset(
            {
                "train": _build_fixed_external_split(extra_train_specs, "train"),
                "val": _build_fixed_external_split(extra_val_specs, "val"),
                "test": _build_fixed_external_split(extra_test_specs, "test"),
            }
        )
        fixed_external_splits = {name: list(indices) for name, indices in dataset.split_indices.items()}
        extra_train_specs = []
        extra_val_specs = []
        extra_test_specs = []
        rank0_print(
            rank,
            "external-only Product dataset ready: "
            + " ".join(f"{name}={len(indices)}" for name, indices in fixed_external_splits.items()),
        )
    else:
        fixed_external_splits = None
        if record_cache_path is None and distributed:
            record_cache_path = out_dir / "dataset_index_cache.jsonl"
        if record_cache_path is not None:
            cache_path = Path(record_cache_path)
            if distributed:
                if rank == 0:
                    dataset = Q15Stage1Dataset(**data_cfg, record_cache_path=cache_path, write_record_cache=True)
                ddp_barrier(local_rank)
                if rank != 0:
                    dataset = Q15Stage1Dataset(**data_cfg, record_cache_path=cache_path, write_record_cache=False)
            else:
                dataset = Q15Stage1Dataset(**data_cfg, record_cache_path=cache_path, write_record_cache=True)
        else:
            dataset = Q15Stage1Dataset(**data_cfg)
    if len(dataset) == 0 and not (allow_empty_base_train and extra_train_specs and not False):
        raise RuntimeError("Product dataset is empty after availability filters")
    if len(dataset) == 0:
        rank0_print(rank, "base product dataset is empty; continuing with extra_train_datasets only")
    else:
        rank0_print(rank, f"dataset ready: records={len(dataset)}")
    canonical_cache_path = getattr(dataset, "product_smiles_canonical_cache_path", None)
    if canonical_cache_path is not None:
        rank0_print(
            rank,
            "Product SMILES canonical cache ready: "
            f"path={canonical_cache_path} "
            f"entries={len(getattr(dataset, 'product_smiles_canonical_cache', {}))} "
            f"required={bool(getattr(dataset, 'product_smiles_canonical_cache_required', False))}",
        )
    if fixed_external_splits is not None:
        splits = fixed_external_splits
    else:
        splits = split_indices_for_dataset(dataset, cfg, int(cfg.get("seed", 17)))
    for split_name, expected_count in (train_cfg.get("expected_split_counts", {}) or {}).items():
        observed_count = len(splits.get(str(split_name), []))
        if observed_count != int(expected_count):
            raise RuntimeError(
                f"Product split count mismatch for {split_name}: got {observed_count}, expected {int(expected_count)}"
            )
    val_source_examples_cfg = _cfg_mapping(train_cfg.get("val_eval_source_examples", {}))
    val_source_seed = int(train_cfg.get("val_eval_source_seed", train_cfg.get("eval_subset_seed", cfg.get("seed", 17))))
    val_source_strategy = str(
        train_cfg.get(
            "val_eval_source_strategy",
            train_cfg.get("eval_subset_strategy", train_cfg.get("val_eval_subset_strategy", "prefix")),
        )
        or "prefix"
    )
    default_val_eval_max_examples = int(train_cfg.get("eval_max_examples", train_cfg.get("val_eval_max_examples", 0)) or 0)
    val_eval_max_examples = int(_lookup_cfg_number(val_source_examples_cfg, "enzyme", default_val_eval_max_examples))
    val_eval_subset_strategy = str(
        train_cfg.get("eval_subset_strategy", train_cfg.get("val_eval_subset_strategy", val_source_strategy)) or val_source_strategy
    )
    full_val_indices = list(splits["val"])
    val_indices = list(full_val_indices)
    val_eval_subset_applied = False
    if val_eval_max_examples > 0:
        selected_val_indices = select_eval_indices(
            dataset,
            val_indices,
            max_examples=val_eval_max_examples,
            seed=int(train_cfg.get("eval_subset_seed", cfg.get("seed", 17))),
            strategy=val_eval_subset_strategy,
        )
        rank0_print(
            rank,
            "val eval subset: "
            f"strategy={val_eval_subset_strategy} raw={len(val_indices)} selected={len(selected_val_indices)}",
        )
        val_indices = selected_val_indices
        val_eval_subset_applied = True
        val_eval_max_examples = 0
    train_subset = Subset(dataset, splits["train"])
    val_subset = Subset(dataset, val_indices)
    full_val_subset = Subset(dataset, full_val_indices)
    test_subset = Subset(dataset, splits["test"])
    val_smiles_decode_subset: Subset | None = None
    val_smiles_decode_indices: list[int] = []
    val_smiles_decode_strategy = ""
    val_smiles_decode_seed: int | None = None
    if task == "smiles_ar" and bool(product_cfg.get("decode_eval", product_cfg.get("smiles_decode_eval", True))):
        decode_subset_size = int(product_cfg.get("smiles_decode_max_examples", 0) or 0)
        if decode_subset_size > 0:
            decode_subset_strategy = str(product_cfg.get("smiles_decode_subset_strategy", "stratified") or "stratified")
            decode_subset_seed = int(product_cfg.get("smiles_decode_subset_seed", cfg.get("seed", 17)))
            decode_indices = select_eval_indices(
                dataset,
                full_val_indices,
                max_examples=decode_subset_size,
                seed=decode_subset_seed,
                strategy=decode_subset_strategy,
            )
            val_smiles_decode_indices = list(decode_indices)
            val_smiles_decode_strategy = decode_subset_strategy
            val_smiles_decode_seed = decode_subset_seed
            val_smiles_decode_subset = Subset(dataset, decode_indices)
            rank0_print(
                rank,
                "Product SMILES decode subset: "
                f"strategy={decode_subset_strategy} seed={decode_subset_seed} "
                f"raw={len(full_val_indices)} selected={len(decode_indices)}",
            )
    train_dataset: Dataset = train_subset
    ar_cache_prewarm_datasets: list[tuple[str, Dataset]] = []
    if len(train_subset) > 0:
        ar_cache_prewarm_datasets.extend(
            [
                ("enzyme_train", train_subset),
                ("enzyme_val_full", full_val_subset),
                ("enzyme_test", test_subset),
            ]
        )
    extra_dataset_info: list[dict[str, Any]] = []
    default_external_task = ("product")
    fixed_mixed_overfit = False
    if extra_train_specs and not False and not fixed_mixed_overfit:
        mixed_datasets: list[Dataset] = []
        mixed_weights: list[float] = []
        mixed_names: list[str] = []
        if len(train_subset) > 0 and base_train_weight > 0.0:
            mixed_datasets.append(train_subset)
            mixed_weights.append(base_train_weight)
            mixed_names.append("enzyme_q15")
        for spec_idx, raw_spec in enumerate(extra_train_specs):
            spec = dict(raw_spec)
            weight = float(spec.pop("weight", spec.pop("sampling_weight", 1.0)))
            ds = build_external_q15_dataset(spec, default_split="train", default_task=default_external_task)
            name = str(raw_spec.get("name") or raw_spec.get("type") or f"external_{spec_idx}")
            mixed_datasets.append(ds)
            mixed_weights.append(weight)
            mixed_names.append(name)
            ar_cache_prewarm_datasets.append((f"{name}_train", ds))
            extra_dataset_info.append({"name": name, "split": "train", "size": len(ds), "weight": weight, "spec": raw_spec})
        if not mixed_datasets:
            raise RuntimeError("No train datasets available after applying base and extra_train_datasets filters")
        default_mixed_epoch_size = sum(max(0, len(ds)) for ds in mixed_datasets)
        train_dataset = RatioMixedDataset(
            mixed_datasets,
            weights=mixed_weights,
            names=mixed_names,
            epoch_size=None if mixed_train_full_epoch else (int(mixed_train_epoch_size) if mixed_train_epoch_size else default_mixed_epoch_size),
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
            full_epoch=mixed_train_full_epoch,
        )

    def build_extra_eval_datasets(raw_specs: Any, *, default_split: str) -> list[tuple[str, Dataset]]:
        eval_datasets: list[tuple[str, Dataset]] = []
        if not raw_specs or False or fixed_mixed_overfit:
            return eval_datasets
        for spec_idx, raw_spec in enumerate(raw_specs):
            spec = dict(raw_spec)
            ds = build_external_q15_dataset(spec, default_split=default_split, default_task=default_external_task)
            name = str(raw_spec.get("name") or raw_spec.get("type") or f"external_{default_split}_{spec_idx}")
            eval_datasets.append((name, ds))
            extra_dataset_info.append({"name": name, "split": default_split, "size": len(ds), "weight": None, "spec": raw_spec})
        return eval_datasets

    extra_val_datasets = (
        (build_extra_eval_datasets(extra_val_specs, default_split="val"))
    )
    extra_test_datasets = (
        (build_extra_eval_datasets(extra_test_specs, default_split="test"))
    )
    if extra_val_datasets and val_source_examples_cfg:
        selected_extra_val_datasets: list[tuple[str, Dataset]] = []
        for extra_name, extra_ds in extra_val_datasets:
            source_key = _val_source_key_from_extra_name(extra_name)
            limit = int(_lookup_cfg_number(val_source_examples_cfg, source_key, 0))
            if limit > 0:
                raw_indices = list(range(len(extra_ds)))
                seed_offset = int(hashlib.sha1(str(extra_name).encode("utf-8")).hexdigest()[:8], 16) % 100000
                selected_indices = select_eval_indices(
                    extra_ds,  # type: ignore[arg-type]
                    raw_indices,
                    max_examples=limit,
                    seed=val_source_seed + seed_offset,
                    strategy=val_source_strategy,
                )
                rank0_print(
                    rank,
                    "extra val eval subset: "
                    f"name={extra_name} source={source_key} strategy={val_source_strategy} "
                    f"raw={len(raw_indices)} selected={len(selected_indices)}",
                )
                selected_extra_val_datasets.append((extra_name, Subset(extra_ds, selected_indices)))
            else:
                selected_extra_val_datasets.append((extra_name, extra_ds))
        extra_val_datasets = selected_extra_val_datasets
    ar_cache_prewarm_datasets.extend((f"{name}_val", ds) for name, ds in extra_val_datasets)
    ar_cache_prewarm_datasets.extend((f"{name}_test", ds) for name, ds in extra_test_datasets)
    if extra_dataset_info:
        summary_parts = []
        for info in extra_dataset_info:
            weight = info.get("weight")
            weight_text = "" if weight is None else f",weight={weight}"
            summary_parts.append(f"{info.get('split')}:{info.get('name')} size={info.get('size')}{weight_text}")
        rank0_print(rank, "external datasets: " + "; ".join(summary_parts))
    smiles_labels_in_collate = task == "smiles_ar" and bool(product_cfg.get("precompute_labels_in_collate", True))
    if smiles_labels_in_collate:
        product_collate_fn = ProductSMILESLabelCollate(product_cfg, model_cfg, is_train=False)
    else:
        product_collate_fn = q15_stage1_collate
    train_product_collate_fn = (
        ProductSMILESLabelCollate(product_cfg, model_cfg, is_train=True) if smiles_labels_in_collate else product_collate_fn
    )
    worker_init_fn = make_worker_init_fn(train_cfg, rank=rank, world_size=world_size)
    if smiles_labels_in_collate:
        rank0_print(rank, "Product SMILES labels will be built in DataLoader collate workers")

    def make_loader(
        subset: Dataset,
        *,
        is_train: bool,
    ) -> tuple[DataLoader, DistributedSampler | AtomBucketDistributedBatchSampler | WeightedDistributedSampler | None]:
        batch_size = int(train_cfg.get("batch_size", 32) if is_train else train_cfg.get("eval_batch_size", train_cfg.get("batch_size", 32)))
        shuffle = bool(train_cfg.get("shuffle", True)) if is_train and not False else False
        sampler = None
        sample_weights = None
        supports_subset_records = isinstance(subset, Subset)
        group_balance = bool(is_train and train_cfg.get("balance_by_mapped_reaction", False) and not False and supports_subset_records)
        if group_balance:
            sample_weights = group_balance_sample_weights(
                subset,
                field=str(train_cfg.get("group_balance_field", "mapped_reaction") or "mapped_reaction"),
                alpha=float(train_cfg.get("group_balance_alpha", 0.5) or 0.0),
            )
            if rank == 0:
                weights_arr = np.asarray(sample_weights, dtype=np.float64)
                rank0_print(
                    rank,
                    "group-balanced train sampling enabled: "
                    f"field={train_cfg.get('group_balance_field', 'mapped_reaction')} "
                    f"alpha={float(train_cfg.get('group_balance_alpha', 0.5) or 0.0):.3f} "
                    f"weight_min={weights_arr.min():.4g} weight_max={weights_arr.max():.4g}",
                )
        use_atom_bucket = (
            supports_subset_records
            and (
                (is_train and bool(train_cfg.get("bucket_by_atoms", False)))
                or ((not is_train) and bool(train_cfg.get("eval_bucket_by_atoms", False)))
            )
        )
        if (
            (not is_train)
            and val_eval_subset_applied
            and bool(train_cfg.get("eval_disable_bucket_after_subset", True))
        ):
            use_atom_bucket = False
        if use_atom_bucket:
            sampler = AtomBucketDistributedBatchSampler(
                subset,
                batch_size=batch_size,
                num_replicas=world_size if distributed else 1,
                rank=rank if distributed else 0,
                shuffle=shuffle if is_train else False,
                seed=int(cfg.get("seed", 17)),
                bucket_size=int(
                    train_cfg.get(
                        "atom_bucket_size" if is_train else "eval_atom_bucket_size",
                        train_cfg.get("bucket_size", 4096),
                    )
                ),
                drop_last=bool(train_cfg.get("drop_last", False)) if is_train else False,
                pad_batches=bool(train_cfg.get("pad_batches", True))
                if is_train
                else bool(train_cfg.get("eval_pad_batches", False)),
                sample_weights=sample_weights,
                replacement=bool(group_balance),
            )
            loader = DataLoader(
                subset,
                batch_sampler=sampler,
                num_workers=int(train_cfg.get("num_workers", 0)),
                pin_memory=bool(train_cfg.get("pin_memory", True)) and args.device != "cpu",
                persistent_workers=bool(train_cfg.get("persistent_workers", False)) and int(train_cfg.get("num_workers", 0)) > 0,
                prefetch_factor=int(train_cfg.get("prefetch_factor", 2)) if int(train_cfg.get("num_workers", 0)) > 0 else None,
                collate_fn=train_product_collate_fn if is_train else product_collate_fn,
                worker_init_fn=worker_init_fn,
            )
            return loader, sampler
        if group_balance and sample_weights is not None:
            sampler = WeightedDistributedSampler(
                subset,
                sample_weights=sample_weights,
                num_replicas=world_size if distributed else 1,
                rank=rank if distributed else 0,
                seed=int(cfg.get("seed", 17)),
                replacement=True,
            )
            shuffle = False
        elif distributed:
            sampler = DistributedSampler(subset, num_replicas=world_size, rank=rank, shuffle=shuffle, drop_last=False)
            shuffle = False
        loader = DataLoader(
            subset,
            batch_size=batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=int(train_cfg.get("num_workers", 0)),
            pin_memory=bool(train_cfg.get("pin_memory", True)) and args.device != "cpu",
            persistent_workers=bool(train_cfg.get("persistent_workers", False)) and int(train_cfg.get("num_workers", 0)) > 0,
            prefetch_factor=int(train_cfg.get("prefetch_factor", 2)) if int(train_cfg.get("num_workers", 0)) > 0 else None,
            collate_fn=train_product_collate_fn if is_train else product_collate_fn,
            worker_init_fn=worker_init_fn,
            drop_last=False,
        )
        return loader, sampler

    rank0_print(rank, "loading first training batch for dimension inference")
    dim_batch_size = min(max(1, int(train_cfg.get("batch_size", 32))), max(1, len(train_dataset)))
    dim_loader = DataLoader(
        train_dataset,
        batch_size=dim_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        collate_fn=q15_stage1_collate,
        drop_last=False,
    )
    first_batch = next(iter(dim_loader))
    dims = infer_dims(first_batch)
    device = torch.device("cpu" if args.device == "cpu" or not torch.cuda.is_available() else (f"cuda:{local_rank}" if distributed else "cuda"))
    fixed_dims = configured_feature_dims(train_cfg, model_cfg)
    if fixed_dims:
        before_dims = dict(dims)
        dims.update(fixed_dims)
        rank0_print(rank, f"using configured feature dims local={before_dims} configured={fixed_dims} final={dims}")
    elif bool(train_cfg.get("sync_feature_dims", False)):
        dims = synchronize_feature_dims(dims, distributed=distributed, rank=rank, device=device)
    rank0_print(rank, f"first batch ready; dims={dims}")
    precision = str(train_cfg.get("precision", "fp32")).lower()
    autocast_enabled = device.type == "cuda" and precision in {"bf16", "bfloat16"}
    autocast_dtype = torch.bfloat16 if precision in {"bf16", "bfloat16"} else torch.float32

    init_model_cfg = {key: value for key, value in model_cfg.items() if key not in PRODUCT_RUNTIME_MODEL_KEYS}
    seed_all(int(train_cfg.get("model_init_seed", cfg.get("seed", 17))))
    model = ZymProModel(**dims, **ZymProModel.config_kwargs(init_model_cfg)).to(device)
    seed_all(int(cfg.get("seed", 17)) + rank)
    load_from = model_cfg.get("load_encoder_from")
    if load_from:
        load_ts_weights(model, Path(str(load_from)), rank)
    load_product_bond_from = model_cfg.get("load_product_bond_from")
    if load_product_bond_from:
        skip_raw = model_cfg.get("load_product_bond_skip_prefixes", ())
        if isinstance(skip_raw, str):
            product_skip_prefixes = tuple(part.strip() for part in skip_raw.split(",") if part.strip())
        else:
            product_skip_prefixes = tuple(str(part) for part in skip_raw)
        load_product_only_weights(
            model,
            Path(str(load_product_bond_from)),
            rank,
            skip_prefixes=product_skip_prefixes,
        )
    load_frozen_prefix_from = model_cfg.get("load_frozen_prefix_from")
    if load_frozen_prefix_from:
        prefix_raw = model_cfg.get("load_frozen_prefixes", ("ts.",))
        if isinstance(prefix_raw, str):
            frozen_prefixes = tuple(part.strip() for part in prefix_raw.split(",") if part.strip())
        else:
            frozen_prefixes = tuple(str(part) for part in prefix_raw)
        if not frozen_prefixes:
            raise RuntimeError("model.load_frozen_prefixes cannot be empty when load_frozen_prefix_from is set")
        load_frozen_ts_weights(
            model,
            Path(str(load_frozen_prefix_from)),
            rank,
            prefixes=frozen_prefixes,
            require_prefix_matches=bool(model_cfg.get("strict_frozen_prefix_load", False)),
        )
    additional_frozen = model_cfg.get("load_additional_frozen_prefixes_from", []) or []
    for spec_idx, raw_spec in enumerate(additional_frozen):
        spec = dict(raw_spec)
        spec_path = Path(str(spec.get("path") or spec.get("checkpoint") or spec.get("load_frozen_prefix_from") or ""))
        if not spec_path.exists():
            raise FileNotFoundError(f"model.load_additional_frozen_prefixes_from[{spec_idx}] missing checkpoint: {spec_path}")
        prefix_raw = spec.get("prefixes", spec.get("load_frozen_prefixes", ()))
        if isinstance(prefix_raw, str):
            spec_prefixes = tuple(part.strip() for part in prefix_raw.split(",") if part.strip())
        else:
            spec_prefixes = tuple(str(part) for part in prefix_raw)
        if not spec_prefixes:
            raise RuntimeError(f"model.load_additional_frozen_prefixes_from[{spec_idx}] has empty prefixes")
        load_frozen_ts_weights(
            model,
            spec_path,
            rank,
            prefixes=spec_prefixes,
            require_prefix_matches=bool(spec.get("strict", model_cfg.get("strict_frozen_prefix_load", True))),
        )
    configure_freezing(model, model_cfg, step=0)
    None
    opt = make_optimizer(model, train_cfg, model_cfg)
    None
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    rank0_print(rank, f"optimizer ready: trainable_params={trainable_params} total_params={total_params}")
    train_model: torch.nn.Module = model
    if distributed:
        rank0_print(rank, "wrapping model with DDP")
        ddp_kwargs = {
            "device_ids": [local_rank] if device.type == "cuda" else None,
            "broadcast_buffers": bool(ddp_cfg.get("broadcast_buffers", False)),
            "find_unused_parameters": bool(ddp_cfg.get("find_unused_parameters", True)),
        }
        ddp_signature = inspect.signature(DDP.__init__).parameters
        if "init_sync" in ddp_signature:
            ddp_kwargs["init_sync"] = bool(ddp_cfg.get("init_sync", True))
        if "static_graph" in ddp_signature:
            ddp_kwargs["static_graph"] = bool(ddp_cfg.get("static_graph", False))
        train_model = DDP(model, **ddp_kwargs)
        rank0_print(rank, "DDP ready")

    loader, sampler = make_loader(train_dataset, is_train=True)
    val_loader, val_sampler = make_loader(val_subset, is_train=False)
    full_val_loader, _ = make_loader(full_val_subset, is_train=False)
    val_smiles_decode_loader = (
        make_loader(val_smiles_decode_subset, is_train=False)[0]
        if val_smiles_decode_subset is not None
        else None
    )
    test_loader, _ = make_loader(test_subset, is_train=False)
    extra_val_loaders = [(name, make_loader(ds, is_train=False)[0]) for name, ds in extra_val_datasets]
    extra_test_loaders = [(name, make_loader(ds, is_train=False)[0]) for name, ds in extra_test_datasets]
    steps_per_epoch = max(len(loader), 1)

    max_steps = int(args.max_steps if args.max_steps is not None else train_cfg.get("max_steps", 100000))
    unbounded_steps = max_steps <= 0
    lr_schedule_steps = (
        int(train_cfg.get("lr_schedule_horizon_steps", 100000) or 100000)
        if unbounded_steps
        else max_steps
    )
    log_every = int(train_cfg.get("log_every", 20))
    save_every = int(train_cfg.get("save_every", 1000))
    eval_every = int(train_cfg.get("eval_every", 1000))
    grad_accum_steps = max(1, int(train_cfg.get("grad_accum_steps", 1) or 1))
    if distributed and grad_accum_steps > 1 and bool(ddp_cfg.get("static_graph", False)):
        raise RuntimeError(
            "train.grad_accum_steps>1 is disabled for DDP static_graph in this training loop; "
            "use grad_accum_steps=1 or refactor the loop to wrap forward+backward in DDP.no_sync()."
        )
    micro_step = 0
    if train_cfg.get("save_every_epochs") is not None:
        save_every = max(1, int(math.ceil(float(train_cfg["save_every_epochs"]) * steps_per_epoch)))
    if train_cfg.get("eval_every_epochs") is not None:
        eval_every = max(1, int(math.ceil(float(train_cfg["eval_every_epochs"]) * steps_per_epoch)))
    val_eval_max_batches = int(train_cfg.get("eval_max_batches", train_cfg.get("val_eval_max_batches", 0)) or 0)
    early_stop_metric = str(train_cfg.get("early_stop_metric", "val/change_F1"))
    early_stop_mode = str(train_cfg.get("early_stop_mode", "max")).lower()
    early_stop_patience = int(train_cfg.get("early_stop_patience", 8))
    early_stop_min_delta = float(train_cfg.get("early_stop_min_delta", 0.0))
    best_save_min_delta = float(train_cfg.get("best_save_min_delta", 0.0))
    early_stop_min_steps = int(train_cfg.get("early_stop_min_steps", 0))
    if train_cfg.get("early_stop_min_epochs") is not None:
        early_stop_min_steps = max(0, int(math.ceil(float(train_cfg["early_stop_min_epochs"]) * steps_per_epoch)))
    lr_plateau_enabled = bool(train_cfg.get("lr_plateau", train_cfg.get("reduce_lr_on_plateau", False)))
    lr_plateau_metric = str(train_cfg.get("lr_plateau_metric", early_stop_metric))
    lr_plateau_mode = str(train_cfg.get("lr_plateau_mode", early_stop_mode)).lower()
    default_plateau_patience = max(1, early_stop_patience - 2) if early_stop_patience > 0 else 2
    lr_plateau_patience = int(train_cfg.get("lr_plateau_patience", default_plateau_patience))
    lr_plateau_factor = float(train_cfg.get("lr_plateau_factor", 0.5))
    lr_plateau_min_delta = float(train_cfg.get("lr_plateau_min_delta", early_stop_min_delta))
    keep_checkpoints = int(train_cfg.get("keep_checkpoints", 3))
    loss_cfg = cfg.get("loss", {}) or {}
    distance_scale = float(data_cfg.get("distance_scale", model_cfg.get("distance_scale_A", 10.0)))
    loss_cfg.setdefault("distance_scale", distance_scale)
    for key in (
        "product_ar_value_as_head",
        "product_ar_order_agnostic",
        "product_ar_stop_when_done",
        "product_ar_no_repeat_action_atom",
        "product_ar_no_repeat_action_pair",
    ):
        if key in product_cfg and key not in loss_cfg:
            loss_cfg[key] = product_cfg[key]
    if "smiles_tokenizer" in product_cfg and "product_smiles_tokenizer" not in loss_cfg:
        loss_cfg["product_smiles_tokenizer"] = product_cfg["smiles_tokenizer"]
    train_loss_cfg = make_train_loss_cfg(loss_cfg, train_cfg)
    step = 0
    best_metric = float("-inf") if early_stop_mode == "max" else float("inf")
    early_stop_best_metric = best_metric
    best_step = 0
    bad_evals = 0
    lr_multiplier = 1.0
    lr_plateau_best = float("-inf") if lr_plateau_mode == "max" else float("inf")
    lr_plateau_bad = 0
    stopped_early = False
    resume_path = args.resume
    resume_info: dict[str, Any] | None = None
    if resume_path is None and bool(args.auto_resume or train_cfg.get("auto_resume", False)):
        resume_path = latest_checkpoint(out_dir)
    if resume_path is not None and resume_path.exists():
        ckpt = torch.load(resume_path, map_location="cpu")
        allow_missing_raw = train_cfg.get(
            "resume_allow_missing_model_keys",
            (
                "product_ar_edit_decoder.atom_locus_prior_head.",
                "product_smiles_decoder.candidate_scorer.",
                "product_smiles_decoder.source_graph_proj.",
                "product_smiles_decoder.source_graph_gate",
                "product_smiles_decoder.source_pair_bias_proj.",
                "product_smiles_decoder.source_pair_bias_gate",
                "product_atom_source_adapter.",
                "product_smiles_token_encoder.",
                "product_token_ts_distance_proj.",
                "product_token_ts_delta_proj.",
                "product_token_enzyme_pair_proj.",
                "product_token_enzyme_ee_pair_proj.",
            ),
        )
        if isinstance(allow_missing_raw, str):
            allow_missing_prefixes = tuple(part.strip() for part in allow_missing_raw.split(",") if part.strip())
        else:
            allow_missing_prefixes = tuple(str(part) for part in allow_missing_raw)
        incompatible = model.load_state_dict(ckpt["model"], strict=False)
        unexpected = list(incompatible.unexpected_keys)
        missing = list(incompatible.missing_keys)
        resume_info = {
            "path": str(resume_path),
            "allow_missing_prefixes": list(allow_missing_prefixes),
            "missing_model_keys": missing,
            "unexpected_model_keys": unexpected,
        }
        disallowed_missing = [
            key for key in missing if not any(str(key).startswith(prefix) for prefix in allow_missing_prefixes)
        ]
        if unexpected or disallowed_missing:
            raise RuntimeError(
                "resume checkpoint is incompatible with the current Product model: "
                f"missing={disallowed_missing[:20]} unexpected={unexpected[:20]}"
            )
        if missing:
            rank0_print(rank, f"resume allowed missing model keys: {missing[:20]}")
        if "optimizer" in ckpt and (
            bool(train_cfg.get("resume_load_optimizer", True))
        ):
            try:
                opt.load_state_dict(ckpt["optimizer"])
            except ValueError as exc:
                if not bool(
                    train_cfg.get("resume_skip_optimizer_on_mismatch", True)
                ):
                    raise
                rank0_print(rank, f"skipping optimizer state on resume because parameter groups changed: {exc}")
        step = int(ckpt.get("step", 0))
        micro_step = int(ckpt.get("micro_step", step))
        if resume_info is not None:
            resume_info["checkpoint_step"] = step
        best_metric = float(ckpt.get("best_metric", best_metric))
        early_stop_best_metric = float(ckpt.get("early_stop_best_metric", best_metric))
        best_step = int(ckpt.get("best_step", 0))
        bad_evals = int(ckpt.get("bad_evals", 0))
        ckpt_early_stop_metric = ckpt.get("early_stop_metric")
        ckpt_early_stop_mode = ckpt.get("early_stop_mode")
        reset_early_stop = bool(train_cfg.get("reset_early_stop_on_resume", False))
        if ckpt_early_stop_metric is not None and str(ckpt_early_stop_metric) != early_stop_metric:
            reset_early_stop = True
        if ckpt_early_stop_mode is not None and str(ckpt_early_stop_mode).lower() != early_stop_mode:
            reset_early_stop = True
        if reset_early_stop:
            best_metric = float("-inf") if early_stop_mode == "max" else float("inf")
            early_stop_best_metric = best_metric
            best_step = step
            bad_evals = 0
            rank0_print(
                rank,
                "reset early-stop state on resume "
                f"(checkpoint metric={ckpt_early_stop_metric!r}, mode={ckpt_early_stop_mode!r}; "
                f"current metric={early_stop_metric!r}, mode={early_stop_mode!r})",
            )
        lr_multiplier = float(ckpt.get("lr_multiplier", lr_multiplier))
        if train_cfg.get("resume_lr_multiplier_override") is not None:
            lr_multiplier = float(train_cfg["resume_lr_multiplier_override"])
        ckpt_plateau_metric = ckpt.get("lr_plateau_metric")
        ckpt_plateau_mode = ckpt.get("lr_plateau_mode")
        reset_lr_plateau = bool(train_cfg.get("reset_lr_plateau_on_resume", False))
        if (not reset_lr_plateau) and ckpt_plateau_metric == lr_plateau_metric and ckpt_plateau_mode == lr_plateau_mode:
            lr_plateau_best = float(ckpt.get("lr_plateau_best", lr_plateau_best))
            lr_plateau_bad = int(ckpt.get("lr_plateau_bad", lr_plateau_bad))
        else:
            lr_plateau_best = float("-inf") if lr_plateau_mode == "max" else float("inf")
            lr_plateau_bad = 0
            rank0_print(
                rank,
                "reset LR plateau state on resume "
                f"(checkpoint metric={ckpt_plateau_metric!r}, mode={ckpt_plateau_mode!r}; "
                f"current metric={lr_plateau_metric!r}, mode={lr_plateau_mode!r})",
            )
        resume_eval_state_raw = train_cfg.get("resume_eval_state_path")
        if resume_eval_state_raw:
            resume_eval_state_path = Path(str(resume_eval_state_raw))
            if not resume_eval_state_path.exists():
                raise FileNotFoundError(f"resume eval state does not exist: {resume_eval_state_path}")
            resume_eval_state = json.loads(resume_eval_state_path.read_text(encoding="utf-8"))
            resume_eval_step = int(resume_eval_state.get("step", -1))
            if resume_eval_step != step:
                raise RuntimeError(
                    "resume eval state must describe the same step as the checkpoint: "
                    f"checkpoint_step={step} eval_state_step={resume_eval_step}"
                )
            if early_stop_metric not in resume_eval_state:
                raise KeyError(
                    f"resume eval state does not contain configured metric {early_stop_metric!r}: "
                    f"{resume_eval_state_path}"
                )
            required_resume_eval_keys = (
                "best_metric",
                "best_step",
                "bad_evals",
                "lr_multiplier",
                "lr_plateau_best",
                "lr_plateau_bad",
            )
            missing_resume_eval_keys = [
                key for key in required_resume_eval_keys if key not in resume_eval_state
            ]
            if missing_resume_eval_keys:
                raise KeyError(
                    "resume eval state is incomplete: "
                    f"missing={missing_resume_eval_keys} path={resume_eval_state_path}"
                )
            best_metric = float(resume_eval_state["best_metric"])
            early_stop_best_metric = float(
                resume_eval_state.get("early_stop_best_metric", best_metric)
            )
            best_step = int(resume_eval_state["best_step"])
            bad_evals = int(resume_eval_state["bad_evals"])
            lr_multiplier = float(resume_eval_state["lr_multiplier"])
            lr_plateau_best = float(resume_eval_state["lr_plateau_best"])
            lr_plateau_bad = int(resume_eval_state["lr_plateau_bad"])
            if resume_info is not None:
                resume_info["eval_state_path"] = str(resume_eval_state_path)
                resume_info["eval_state_step"] = resume_eval_step
            rank0_print(
                rank,
                "restored post-eval resume state "
                f"from {resume_eval_state_path} at step {resume_eval_step}",
            )
        rank0_print(rank, f"resumed from {resume_path} at step {step}")
        if bool(model_cfg.get("reload_encoder_after_resume", False)):
            if not load_from:
                raise RuntimeError("model.reload_encoder_after_resume=true requires model.load_encoder_from")
            reload_prefixes_raw = model_cfg.get("reload_encoder_prefixes", ("memory.", "ts."))
            if isinstance(reload_prefixes_raw, str):
                reload_prefixes = tuple(part.strip() for part in reload_prefixes_raw.split(",") if part.strip())
            else:
                reload_prefixes = tuple(str(part) for part in reload_prefixes_raw)
            if not reload_prefixes:
                raise RuntimeError("model.reload_encoder_prefixes cannot be empty when reload_encoder_after_resume=true")
            load_frozen_ts_weights(model, Path(str(load_from)), rank, prefixes=reload_prefixes)
            configure_freezing(model, model_cfg, step=step)

    if bool(model_cfg.get("init_product_atom_source_adapter_from_smiles_decoder", False)):
        copied = model.init_product_atom_source_adapter_from_smiles_decoder()
        if copied:
            rank0_print(rank, f"initialized product_atom_source_adapter from Product SMILES source encoder: {copied}")
        else:
            rank0_print(rank, "product_atom_source_adapter decoder initialization requested but no compatible modules were copied")

    use_wandb = bool(args.wandb or train_cfg.get("wandb", False))
    wandb_run = None
    if use_wandb and rank == 0:
        import wandb

        rank0_print(rank, "initializing W&B")
        wandb_run_id = train_cfg.get("wandb_run_id", os.environ.get("WANDB_RUN_ID"))
        wandb_resume = train_cfg.get("wandb_resume", os.environ.get("WANDB_RESUME"))
        wandb_settings = None
        disable_wandb_stats = bool(train_cfg.get("wandb_disable_stats", False)) or str(
            os.environ.get("WANDB_DISABLE_STATS", "")
        ).strip().lower() in {"1", "true", "yes", "on"}
        if disable_wandb_stats:
            wandb_settings = wandb.Settings(_disable_stats=True)
        wandb_run = wandb.init(
            project=args.wandb_project or train_cfg.get("wandb_project", "unizyme-zympro-product"),
            name=args.wandb_run_name or train_cfg.get("wandb_run_name"),
            id=str(wandb_run_id) if wandb_run_id else None,
            resume=str(wandb_resume) if wandb_resume else None,
            config=cfg,
            dir=str(out_dir),
            settings=wandb_settings,
        )
        rank0_print(rank, f"W&B ready: {wandb_run.url}")
        wandb.define_metric("step")
        wandb.define_metric("train/*", step_metric="step")
        wandb.define_metric("val/*", step_metric="step")
        wandb.define_metric("test/*", step_metric="step")

    if rank == 0:
        split_summary = _split_summary(dataset, splits)
        (out_dir / "run_config.json").write_text(
            json.dumps(
                {
                    "config": str(args.config.resolve()),
                    "dataset_size": len(dataset),
                    "train_dataset_size": len(train_dataset),
                    "train_size": len(train_subset),
                    "val_size": len(val_subset),
                    "test_size": len(test_subset),
                    "extra_datasets": extra_dataset_info,
                    "base_train_weight": base_train_weight,
                    "mixed_train_epoch_size": int(mixed_train_epoch_size) if mixed_train_epoch_size else None,
                    "mixed_train_full_epoch": bool(mixed_train_full_epoch),
                    "dims": dims,
                    "world_size": world_size,
                    "steps_per_epoch": steps_per_epoch,
                    "task": task,
                    "resume": resume_info,
                    "load_encoder_from": str(load_from) if load_from else None,
                    "load_product_bond_from": str(load_product_bond_from) if load_product_bond_from else None,
                    "max_steps_safety_cap": max_steps,
                    "save_every": save_every,
                    "eval_every": eval_every,
                    "val_eval_max_examples": val_eval_max_examples,
                    "val_eval_max_batches": val_eval_max_batches,
                    "early_stop_min_steps": early_stop_min_steps,
                    "early_stop_metric": early_stop_metric,
                    "early_stop_mode": early_stop_mode,
                    "lr_plateau_metric": lr_plateau_metric,
                    "lr_plateau_mode": lr_plateau_mode,
                    "balance_by_mapped_reaction": bool(train_cfg.get("balance_by_mapped_reaction", False)),
                    "group_balance_field": str(train_cfg.get("group_balance_field", "mapped_reaction") or "mapped_reaction"),
                    "group_balance_alpha": float(train_cfg.get("group_balance_alpha", 0.5) or 0.0),
                    "split_group_by": cfg.get("split", {}).get("group_by"),
                    "split_summary": split_summary,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        split_payload: dict[str, Any] = {"_summary": split_summary}
        for name, idxs in splits.items():
            split_payload[name] = {
                "indices": idxs,
                "work_ids": [persisted_dataset_work_id(dataset, i) for i in idxs],
            }
        if val_smiles_decode_indices:
            split_payload["val_product_smiles_decode"] = {
                "strategy": val_smiles_decode_strategy,
                "seed": val_smiles_decode_seed,
                "indices": val_smiles_decode_indices,
                "work_ids": [persisted_dataset_work_id(dataset, i) for i in val_smiles_decode_indices],
            }
        (out_dir / "splits.json").write_text(
            json.dumps(split_payload, indent=2) + "\n",
            encoding="utf-8",
        )

    if distributed:
        timeout_sec = float(train_cfg.get("pretrain_file_barrier_timeout_sec", 900.0) or 900.0)
        if rank == 0:
            pretrain_marker.write_text(
                json.dumps({"ready": True, "time": time.time(), "rank": rank}) + "\n",
                encoding="utf-8",
            )
            rank0_print(rank, f"pre-train file barrier released marker={pretrain_marker.name}")
        else:
            waited_from = time.time()
            while not pretrain_marker.exists():
                if time.time() - waited_from > timeout_sec:
                    raise TimeoutError(f"timed out waiting for pre-train marker {pretrain_marker}")
                time.sleep(0.25)

    events_path = out_dir / "events.jsonl"
    started = time.time()
    epoch = step // max(len(loader), 1)
    resume_batch_offset = step % max(len(loader), 1) if resume_path is not None else 0
    if resume_batch_offset:
        if not isinstance(sampler, AtomBucketDistributedBatchSampler):
            raise RuntimeError(
                "exact mid-epoch Product resume currently requires AtomBucketDistributedBatchSampler; "
                f"sampler={type(sampler).__name__} offset={resume_batch_offset}"
            )
        sampler.skip_batches_once(resume_batch_offset)
        rank0_print(
            rank,
            f"mid-epoch resume will skip {resume_batch_offset} completed rank-local batches in epoch {epoch}",
        )
    frozen_eval_module_prefixes = [
        str(value) for value in train_cfg.get("frozen_eval_module_prefixes", [])
    ]
    frozen_eval_applied = set_training_mode_with_frozen_eval(
        train_model,
        frozen_eval_module_prefixes,
    )
    if frozen_eval_applied:
        rank0_print(
            rank,
            f"frozen Product feature modules pinned to eval mode: {sorted(frozen_eval_applied)}",
        )
    opt.zero_grad(set_to_none=True)
    def run_standard_product_eval(
        eval_loader: DataLoader,
        *,
        seed_offset: int = 0,
        smiles_decode_loader: DataLoader | None = None,
    ) -> dict[str, Any]:
        set_product_smiles_copy_step(train_model, int(step))
        return evaluate_smiles(
            train_model,
            eval_loader,
            device,
            loss_cfg,
            distributed=distributed,
            product_cfg=product_cfg,
            model_cfg=model_cfg,
            max_examples=val_eval_max_examples,
            max_batches=val_eval_max_batches,
            feature_dims=dims,
            decode_loader=smiles_decode_loader,
        )

    if args.eval_only:
        eval_only_split = str(train_cfg.get("eval_only_split", "val") or "val").lower()
        eval_only_loaders = {
            "train": loader,
            "val": val_loader,
            "full_val": full_val_loader,
            "test": test_loader,
        }
        eval_only_samplers = {
            "train": sampler,
            "val": val_sampler,
            "full_val": None,
            "test": None,
        }
        if eval_only_split not in eval_only_loaders:
            raise ValueError(f"unsupported train.eval_only_split={eval_only_split!r}; expected train, val, full_val, or test")
        eval_sampler = eval_only_samplers.get(eval_only_split)
        if eval_sampler is not None and hasattr(eval_sampler, "set_epoch"):
            eval_sampler.set_epoch(0)
        eval_only_smiles_decode_loader = (
            val_smiles_decode_loader
            if task == "smiles_ar" and eval_only_split == "val"
            else None
        )
        val_metrics = run_standard_product_eval(
            eval_only_loaders[eval_only_split],
            smiles_decode_loader=eval_only_smiles_decode_loader,
        )
        extra_metrics_by_source: dict[str, dict[str, Any]] = {}
        if eval_only_split == "val" and extra_val_loaders and bool(train_cfg.get("eval_extra_datasets", True)):
            extra_eval_max_examples = (
                0
                if val_source_examples_cfg
                else int(train_cfg.get("extra_eval_max_examples", val_eval_max_examples) or 0)
            )
            extra_eval_max_batches = int(train_cfg.get("extra_eval_max_batches", val_eval_max_batches) or 0)
            for extra_name, extra_loader in extra_val_loaders:
                safe_name = _safe_eval_name(extra_name)
                old_val_eval_max_examples = val_eval_max_examples
                old_val_eval_max_batches = val_eval_max_batches
                val_eval_max_examples = extra_eval_max_examples
                val_eval_max_batches = extra_eval_max_batches
                try:
                    extra_metrics = run_standard_product_eval(extra_loader, seed_offset=30000)
                finally:
                    val_eval_max_examples = old_val_eval_max_examples
                    val_eval_max_batches = old_val_eval_max_batches
                source_key = _val_source_key_from_extra_name(safe_name)
                extra_metrics_by_source[source_key] = dict(extra_metrics)
                val_metrics.update({f"extra/{safe_name}/{key}": value for key, value in extra_metrics.items()})
        if rank == 0:
            row = {
                "step": step,
                "epoch": epoch,
                "split": eval_only_split,
                "elapsed_sec": round(time.time() - started, 3),
                "eval_only": True,
                **{f"val/{key}": value for key, value in val_metrics.items()},
            }
            append_event(events_path, row)
            if wandb_run is not None:
                payload = wandb_numeric_payload(row)
                payload["step"] = step
                payload = filter_product_wandb_payload(payload, train_cfg)
                wandb_run.log(payload)
                wandb_run.finish()
            print(json.dumps(filter_product_stdout_row(row, train_cfg), sort_keys=True), flush=True)
        cleanup_distributed(distributed)
        return 0
    while unbounded_steps or step < max_steps:
        if hasattr(train_dataset, "set_epoch"):
            train_dataset.set_epoch(epoch)  # type: ignore[attr-defined]
        if sampler is not None:
            sampler.set_epoch(epoch)
        for raw_batch in loader:
            step += 1
            micro_step += 1
            accum_boundary = micro_step % grad_accum_steps == 0
            configure_freezing(model, model_cfg, step=step)
            lr_now = max(
                float(train_cfg.get("min_lr", 0.0) or 0.0),
                scheduled_lr(step, {**train_cfg, "max_steps": lr_schedule_steps}) * float(lr_multiplier),
            )
            set_group_lrs(opt, lr_now, step=step)
            batch = to_device(raw_batch, device)
            batch = pad_batch_feature_dims(batch, dims)
            None
            amp_context = torch.autocast(device_type=device.type, dtype=autocast_dtype) if autocast_enabled else nullcontext()
            sync_context = (
                train_model.no_sync()
                if distributed and grad_accum_steps > 1 and not accum_boundary and hasattr(train_model, "no_sync")
                else nullcontext()
            )
            with sync_context, amp_context:
                batch = ensure_product_smiles_batch_labels(batch, product_cfg, model_cfg)
                batch = batch
                set_product_smiles_copy_step(train_model, step)
                out = train_model(
                    batch,
                    task="product_smiles",
                    product_ts_guide_source=str(product_cfg.get("ts_guide_source", "predicted")),
                    product_ts_guide_mode=str(product_cfg.get("ts_guide_mode", "static_pair_bias")),
                    product_ts_guide_oracle_prob=float(product_cfg.get("ts_guide_oracle_prob", 0.0) or 0.0),
                )
                metrics = compute_product_smiles_loss(out, batch, train_loss_cfg)
            loss = metrics["loss"]
            force_use = zero_force_use_loss(
                model,
                enabled=bool(train_cfg.get("ddp_force_use_all_trainable_params", False)),
            )
            if force_use is not None:
                loss = loss + force_use
            (loss / float(grad_accum_steps)).backward()
            log_now = step == 1 or step % log_every == 0
            unimol2_grad_row: dict[str, float] = {}
            require_unimol2 = bool(train_cfg.get("require_trainable_unimol2", False))
            grad_check_after = int(train_cfg.get("require_unimol2_nonzero_grad_after_step", 2) or 0)
            need_unimol2_grad = bool(require_unimol2 and grad_check_after > 0 and step >= grad_check_after)
            log_unimol2_grad = bool(log_now and (step > 1 or bool(train_cfg.get("log_unimol2_grad_first_step", False))))
            if log_unimol2_grad or need_unimol2_grad:
                unimol2_grad_row = unimol2_grad_metrics(
                    model,
                    max_body_tensors=int(train_cfg.get("unimol2_grad_metric_max_body_tensors", 32)),
                    max_adapter_tensors=int(train_cfg.get("unimol2_grad_metric_max_adapter_tensors", 16)),
                )
                if need_unimol2_grad and unimol2_grad_row.get("unimol2_body_grad_norm", 0.0) <= float(
                    train_cfg.get("require_unimol2_grad_min_norm", 0.0)
                ):
                    raise RuntimeError(
                        "UniMolV2 body gradient is zero after backward despite train.require_trainable_unimol2=true: "
                        f"step={step} metrics={unimol2_grad_row}"
                    )
            ts_grad_row: dict[str, float] = {}
            ts_grad_check_after = int(train_cfg.get("require_ts_nonzero_grad_after_step", 0) or 0)
            need_ts_grad = bool(ts_grad_check_after > 0 and step >= ts_grad_check_after)
            log_ts_grad = bool(
                train_cfg.get("log_ts_grad_metrics", ts_grad_check_after > 0)
                and log_now
                and (step > 1 or bool(train_cfg.get("log_ts_grad_first_step", False)))
            )
            if log_ts_grad or need_ts_grad:
                ts_grad_row = named_prefix_grad_metrics(
                    model,
                    prefixes=("ts.",),
                    metric_prefix="ts_branch",
                    max_tensors=int(train_cfg.get("ts_grad_metric_max_tensors", 64)),
                )
                if need_ts_grad and ts_grad_row.get("ts_branch_grad_norm", 0.0) <= float(
                    train_cfg.get("require_ts_grad_min_norm", 0.0)
                ):
                    raise RuntimeError(
                        "TS branch gradient is zero after backward despite train.require_ts_nonzero_grad_after_step>0: "
                        f"step={step} metrics={ts_grad_row}"
                    )
            product_grad_row: dict[str, float] = {}
            raw_product_grad_prefixes = train_cfg.get("log_product_grad_prefixes", ())
            if isinstance(raw_product_grad_prefixes, str):
                product_grad_prefixes = tuple(part.strip() for part in raw_product_grad_prefixes.split(",") if part.strip())
            else:
                product_grad_prefixes = tuple(str(part) for part in raw_product_grad_prefixes)
            if product_grad_prefixes and bool(
                train_cfg.get("log_product_grad_metrics", log_now and step <= int(train_cfg.get("log_product_grad_until_step", 2) or 2))
            ):
                for prefix in product_grad_prefixes:
                    clean_prefix = prefix.rstrip(".")
                    metric_prefix = clean_prefix.replace(".", "_")
                    product_grad_row.update(
                        named_prefix_grad_metrics(
                            model,
                            prefixes=(prefix,),
                            metric_prefix=metric_prefix,
                            max_tensors=int(train_cfg.get("product_grad_metric_max_tensors", 64)),
                        )
                    )
            grad_clip = float(train_cfg.get("grad_clip", 1.0))
            if accum_boundary:
                if grad_clip > 0.0:
                    if bool(train_cfg.get("separate_product_encoder_grad_clip", False)):
                        other_params, product_encoder_params = split_product_encoder_grad_clip_params(model)
                        if other_params:
                            torch.nn.utils.clip_grad_norm_(other_params, grad_clip)
                        encoder_grad_clip = float(
                            train_cfg.get(
                                "product_encoder_grad_clip",
                                train_cfg.get("grad_clip_product_encoder", grad_clip),
                            )
                            or 0.0
                        )
                        if product_encoder_params and encoder_grad_clip > 0.0:
                            torch.nn.utils.clip_grad_norm_(product_encoder_params, encoder_grad_clip)
                    else:
                        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], grad_clip)
                opt.step()
                opt.zero_grad(set_to_none=True)
            if log_now:
                rollout_probe_metrics: dict[str, float] = {}
                train_total_loss_key = "loss_product_ar_total" if "loss_product_ar_total" in metrics else "loss"
                train_total_loss_mean = _distributed_mean_value(
                    metrics.get(train_total_loss_key, metrics.get("loss", torch.tensor(0.0, device=device))),
                    distributed=distributed,
                    device=device,
                )
                row = {
                    "step": step,
                    "epoch": epoch,
                    "split": "train",
                    "elapsed_sec": round(time.time() - started, 3),
                    "lr": lr_now,
                    "rank": rank,
                    "world_size": world_size,
                    "grad_accum_steps": grad_accum_steps,
                    "grad_accum_boundary": 1.0 if accum_boundary else 0.0,
                    "unimol2_raw_available_frac": _raw_unimol2_available_fraction(batch),
                    **unimol2_grad_row,
                    **ts_grad_row,
                    **product_grad_row,
                    **{
                        key: float(value.detach().cpu())
                        for key, value in metrics.items()
                        if key in ((PRODUCT_METRIC_KEYS))
                    },
                    **rollout_probe_metrics,
                }
                row["loss"] = train_total_loss_mean
                row[train_total_loss_key] = train_total_loss_mean
                if rank == 0:
                    append_event(events_path, row)
                    if wandb_run is not None:
                        payload = {f"train/{k}": v for k, v in wandb_numeric_payload(row).items() if k not in {"rank", "world_size"}}
                        payload["step"] = step
                        payload = filter_product_wandb_payload(payload, train_cfg)
                        wandb_run.log(payload)
                    print(json.dumps(filter_product_stdout_row(row, train_cfg), sort_keys=True), flush=True)

            if rank == 0 and accum_boundary and save_every and step % save_every == 0:
                torch.save(
                    {
                        "model": model.state_dict(),
                        "optimizer": opt.state_dict(),
                        "step": step,
                        "micro_step": micro_step,
                        "config": cfg,
                        "dims": dims,
                        "best_metric": best_metric,
                        "early_stop_best_metric": early_stop_best_metric,
                        "best_step": best_step,
                        "bad_evals": bad_evals,
                        "early_stop_metric": early_stop_metric,
                        "early_stop_mode": early_stop_mode,
                        "lr_multiplier": lr_multiplier,
                        "lr_plateau_metric": lr_plateau_metric,
                        "lr_plateau_mode": lr_plateau_mode,
                        "lr_plateau_best": lr_plateau_best,
                        "lr_plateau_bad": lr_plateau_bad,
                    },
                    out_dir / f"checkpoint_step{step:08d}.pt",
                )
                prune_checkpoints(out_dir, keep_checkpoints)

            should_stop = False
            if accum_boundary and eval_every and (
                step % eval_every == 0
                or (
                    not unbounded_steps
                    and step >= max_steps
                    and not bool(train_cfg.get("skip_final_eval", False))
                )
            ):
                if val_sampler is not None:
                    val_sampler.set_epoch(0)
                set_product_smiles_copy_step(train_model, step)
                val_metrics = evaluate_smiles(
                    train_model,
                    val_loader,
                    device,
                    loss_cfg,
                    distributed=distributed,
                    product_cfg=product_cfg,
                    model_cfg=model_cfg,
                    max_examples=val_eval_max_examples,
                    max_batches=val_eval_max_batches,
                    feature_dims=dims,
                    decode_loader=val_smiles_decode_loader,
                )
                extra_metrics_by_source: dict[str, dict[str, Any]] = {}
                if extra_val_loaders and bool(train_cfg.get("eval_extra_datasets", True)):
                    extra_eval_max_examples = (
                        0
                        if val_source_examples_cfg
                        else int(train_cfg.get("extra_eval_max_examples", val_eval_max_examples) or 0)
                    )
                    extra_eval_max_batches = int(train_cfg.get("extra_eval_max_batches", val_eval_max_batches) or 0)
                    for extra_name, extra_loader in extra_val_loaders:
                        safe_name = _safe_eval_name(extra_name)
                        set_product_smiles_copy_step(train_model, step)
                        extra_metrics = evaluate_smiles(
                            train_model,
                            extra_loader,
                            device,
                            loss_cfg,
                            distributed=distributed,
                            product_cfg=product_cfg,
                            model_cfg=model_cfg,
                            max_examples=extra_eval_max_examples,
                            max_batches=extra_eval_max_batches,
                            feature_dims=dims,
                        )
                        source_key = _val_source_key_from_extra_name(safe_name)
                        extra_metrics_by_source[source_key] = dict(extra_metrics)
                        val_metrics.update({f"extra/{safe_name}/{key}": value for key, value in extra_metrics.items()})
                set_training_mode_with_frozen_eval(train_model, frozen_eval_module_prefixes)
                if rank == 0:
                    row = {
                        "step": step,
                        "epoch": epoch,
                        "split": "val",
                        "elapsed_sec": round(time.time() - started, 3),
                        **{f"val/{key}": value for key, value in val_metrics.items()},
                    }
                    if early_stop_metric not in row:
                        raise KeyError(
                            f"configured early_stop_metric {early_stop_metric!r} was not measured; "
                            "do not substitute an uncomputed validation metric"
                        )
                    metric = float(row[early_stop_metric])
                    previous_best_metric = best_metric
                    checkpoint_improved = (
                        metric > previous_best_metric + best_save_min_delta
                        if early_stop_mode == "max"
                        else metric < previous_best_metric - best_save_min_delta
                    )
                    early_stop_best_metric, next_bad_evals, early_stop_improved = next_early_stop_state(
                        metric,
                        early_stop_best_metric,
                        bad_evals,
                        mode=early_stop_mode,
                        min_delta=early_stop_min_delta,
                    )
                    if checkpoint_improved:
                        best_metric = metric
                        best_step = step
                        torch.save(
                            {
                                "model": model.state_dict(),
                                "optimizer": opt.state_dict(),
                                "step": step,
                                "micro_step": micro_step,
                                "config": cfg,
                                "dims": dims,
                                "best_metric": best_metric,
                                "early_stop_best_metric": early_stop_best_metric,
                                "best_step": best_step,
                                "bad_evals": next_bad_evals,
                                "early_stop_metric": early_stop_metric,
                                "early_stop_mode": early_stop_mode,
                                "lr_multiplier": lr_multiplier,
                                "lr_plateau_metric": lr_plateau_metric,
                                "lr_plateau_mode": lr_plateau_mode,
                                "lr_plateau_best": lr_plateau_best,
                                "lr_plateau_bad": lr_plateau_bad,
                            },
                            out_dir / "best.pt",
                        )
                    bad_evals = next_bad_evals
                    lr_reduced = False
                    if lr_plateau_enabled:
                        if lr_plateau_metric not in row:
                            raise KeyError(
                                f"configured lr_plateau_metric {lr_plateau_metric!r} was not measured; "
                                "do not substitute a different validation metric"
                            )
                        plateau_value = float(row[lr_plateau_metric])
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
                                lr_multiplier = max(
                                    float(train_cfg.get("min_lr", 0.0) or 0.0) / max(float(train_cfg.get("lr", 1.0)), 1.0e-12),
                                    float(lr_multiplier) * float(lr_plateau_factor),
                                )
                                lr_plateau_bad = 0
                                lr_reduced = True
                    row.update(
                        {
                            "best_metric": best_metric,
                            "early_stop_best_metric": early_stop_best_metric,
                            "best_step": best_step,
                            "bad_evals": bad_evals,
                            "improved": bool(checkpoint_improved),
                            "early_stop_improved": bool(early_stop_improved),
                            "lr_multiplier": lr_multiplier,
                            "lr_plateau_bad": lr_plateau_bad,
                            "lr_plateau_best": lr_plateau_best,
                            "lr_reduced": bool(lr_reduced),
                        }
                    )
                    append_event(events_path, row)
                    (out_dir / "early_stop_state.json").write_text(json.dumps(row, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                    if wandb_run is not None:
                        payload = wandb_numeric_payload(row)
                        payload["step"] = step
                        payload = filter_product_wandb_payload(payload, train_cfg)
                        wandb_run.log(payload)
                    print(json.dumps(filter_product_stdout_row(row, train_cfg), sort_keys=True), flush=True)
                    should_stop = early_stop_patience > 0 and step >= early_stop_min_steps and bad_evals >= early_stop_patience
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
            if not unbounded_steps and step >= max_steps:
                break
            if args.num_batches and not False and step >= args.num_batches:
                break
        if stopped_early or (args.num_batches and not False and step >= args.num_batches):
            break
        epoch += 1

    if rank == 0:
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "step": step,
                "micro_step": micro_step,
                "config": cfg,
                "dims": dims,
                "best_metric": best_metric,
                "early_stop_best_metric": early_stop_best_metric,
                "best_step": best_step,
                "bad_evals": bad_evals,
                "early_stop_metric": early_stop_metric,
                "early_stop_mode": early_stop_mode,
                "stopped_early": stopped_early,
                "lr_multiplier": lr_multiplier,
                "lr_plateau_metric": lr_plateau_metric,
                "lr_plateau_mode": lr_plateau_mode,
                "lr_plateau_best": lr_plateau_best,
                "lr_plateau_bad": lr_plateau_bad,
            },
            out_dir / "last.pt",
        )
    if distributed:
        ddp_barrier(local_rank)
    if (out_dir / "best.pt").exists():
        ckpt = torch.load(out_dir / "best.pt", map_location="cpu")
        model.load_state_dict(ckpt["model"], strict=True)
    final_eval_split = str(train_cfg.get("final_eval_split", train_cfg.get("test_eval_split", "test")) or "test").lower()
    final_eval_max_examples = int(
        train_cfg.get("final_eval_max_examples", train_cfg.get("test_eval_max_examples", 0)) or 0
    )
    final_eval_max_batches = int(
        train_cfg.get("final_eval_max_batches", train_cfg.get("test_eval_max_batches", 0)) or 0
    )
    final_product_cfg = (
        (build_final_product_eval_config(product_cfg))
    )
    if bool(train_cfg.get("skip_final_eval", False)):
        if rank == 0:
            row = build_final_eval_skipped_event(
                step=step,
                final_eval_split=final_eval_split,
                best_step=best_step,
                selection_metric=early_stop_metric,
                selection_mode=early_stop_mode,
                selection_best_value=best_metric,
            )
            append_event(events_path, row)
            if wandb_run is not None:
                payload = wandb_numeric_payload(row)
                payload["step"] = step
                payload = filter_product_wandb_payload(payload, train_cfg)
                wandb_run.log(payload)
                wandb_run.finish()
            print(json.dumps(filter_product_stdout_row(row, train_cfg), sort_keys=True), flush=True)
        cleanup_distributed(distributed)
        return 0
    final_eval_loader = {"train": loader, "val": full_val_loader, "test": test_loader}.get(final_eval_split)
    if final_eval_loader is None:
        raise ValueError(f"unsupported train.final_eval_split: {final_eval_split!r}")
    if final_eval_max_examples > 0 and final_eval_split in {"train", "val", "test"}:
        base_indices_by_split = {
            "train": list(splits["train"]),
            "val": list(full_val_indices),
            "test": list(splits["test"]),
        }
        final_strategy = str(
            train_cfg.get("final_eval_subset_strategy", train_cfg.get("test_eval_subset_strategy", val_eval_subset_strategy))
            or val_eval_subset_strategy
        )
        selected_final_indices = select_eval_indices(
            dataset,
            base_indices_by_split[final_eval_split],
            max_examples=final_eval_max_examples,
            seed=int(train_cfg.get("final_eval_subset_seed", train_cfg.get("eval_subset_seed", cfg.get("seed", 17)))),
            strategy=final_strategy,
        )
        rank0_print(
            rank,
            "final eval subset: "
            f"split={final_eval_split} strategy={final_strategy} "
            f"raw={len(base_indices_by_split[final_eval_split])} selected={len(selected_final_indices)}",
        )
        final_eval_subset = Subset(dataset, selected_final_indices)
        final_eval_loader, _ = make_loader(final_eval_subset, is_train=False)
        final_eval_max_examples = 0
    set_product_smiles_copy_step(train_model, int(step))
    test_metrics = evaluate_smiles(
        train_model,
        final_eval_loader,
        device,
        loss_cfg,
        distributed=distributed,
        product_cfg=final_product_cfg,
        model_cfg=model_cfg,
        max_examples=final_eval_max_examples,
        max_batches=final_eval_max_batches,
        feature_dims=dims,
    )
    extra_final_loaders = {"val": extra_val_loaders, "test": extra_test_loaders}.get(final_eval_split, [])
    if extra_final_loaders and bool(train_cfg.get("eval_extra_datasets", True)):
        extra_final_max_examples = int(train_cfg.get("extra_final_eval_max_examples", final_eval_max_examples) or 0)
        extra_final_max_batches = int(train_cfg.get("extra_final_eval_max_batches", final_eval_max_batches) or 0)
        for extra_name, extra_loader in extra_final_loaders:
            safe_name = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in str(extra_name))
            set_product_smiles_copy_step(train_model, int(step))
            extra_metrics = evaluate_smiles(
                train_model,
                extra_loader,
                device,
                loss_cfg,
                distributed=distributed,
                product_cfg=product_cfg,
                model_cfg=model_cfg,
                max_examples=extra_final_max_examples,
                max_batches=extra_final_max_batches,
                feature_dims=dims,
            )
            test_metrics.update({f"extra/{safe_name}/{key}": value for key, value in extra_metrics.items()})
    if rank == 0:
        row = {
            "step": step,
            "split": final_eval_split,
            "best_step": best_step,
            "best_metric": best_metric,
            **{f"{final_eval_split}/{key}": value for key, value in test_metrics.items()},
        }
        append_event(events_path, row)
        if wandb_run is not None:
            payload = wandb_numeric_payload(row)
            payload["step"] = step
            payload = filter_product_wandb_payload(payload, train_cfg)
            wandb_run.log(payload)
            wandb_run.finish()
        print(json.dumps(filter_product_stdout_row(row, train_cfg), sort_keys=True), flush=True)
    cleanup_distributed(distributed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
