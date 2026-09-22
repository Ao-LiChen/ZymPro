from __future__ import annotations

import argparse
import copy
import glob as globlib
import hashlib
import inspect
import io
import json
import math
import os
import re
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Sampler, Subset
from torch.utils.data.distributed import DistributedSampler

from zympro.models.product_ar_edit_decoder import (
    AR_ACTION_ATOM,
    AR_ACTION_BOND,
    AR_ACTION_CHARGE,
    AR_ACTION_CHIRAL,
    AR_ACTION_EXPLICIT_H,
    AR_NUM_ACTIONS,
    AR_ACTION_STEREO,
    AR_ACTION_STOP,
    FLAT_ACTION_TOKENS,
    FLAT_TOKEN_ATOM_REF,
    FLAT_TOKEN_BOND,
    FLAT_TOKEN_CHARGE,
    FLAT_TOKEN_CHIRAL,
    FLAT_TOKEN_DROP,
    FLAT_TOKEN_EXPLICIT_H,
    FLAT_TOKEN_STEREO,
    FLAT_TOKEN_STOP,
)
from zympro.models.product_smiles_decoder import (
    PRODUCT_SMILES_VOCAB_SIZE,
    SMILES_BOS_TOKEN_ID,
    SMILES_EOS_TOKEN_ID,
    SMILES_PAD_TOKEN_ID,
    SMILES_UNK_TOKEN_ID,
    configure_molecular_transformer_vocab,
    decode_product_smiles_token_ids,
    encode_product_smiles,
    normalize_smiles_tokenizer,
    product_smiles_token_text,
    product_smiles_vocab_size,
    smiles_lexical_allowed_mask,
    smiles_lexical_allowed_mask_from_state,
    smiles_lexical_state_from_tokens,
    smiles_lexical_state_update,
    tokenize_product_smiles,
)
from zympro.models.q15_model import ZymProModel
from zympro.models.symmetry import make_offdiag_mask, sample_symmetric_noise, symmetrize_zero_diagonal
from zympro.training.data import (
    Q15FixedSplitConcatDataset,
    Q15Stage1Dataset,
    RatioMixedDataset,
    build_external_q15_dataset,
    q15_stage1_collate,
)
from zympro.training.losses import (
    compute_product_ar_edit_loss,
    compute_product_bond_loss,
    compute_product_geometry_loss,
    compute_ts_training_losses,
)
from zympro.training.product_edit_ops import (
    ProductEdit,
    canonical_full_product_smiles_from_mapped,
    canonical_product_smiles_from_edits,
    canonical_product_smiles_from_mapped,
    edits_to_ar_tensors,
    ensure_dense_product_ar_labels,
    gold_edits_from_mapped_reaction,
)
from zympro.training.train_ts import (
    CompositeOptimizer,
    append_event,
    assert_all_non_unizyme_trainable,
    assert_trainable_unimol2_ready,
    cleanup_distributed,
    configured_feature_dims,
    enforce_unimol2_raw_batch,
    infer_dims,
    latest_checkpoint,
    load_config,
    pad_batch_feature_dims,
    prune_checkpoints,
    rank0_print,
    scheduled_lr,
    seed_all,
    set_training_mode_with_frozen_eval,
    set_optimizer_lr,
    setup_distributed,
    split_indices_for_dataset,
    synchronize_feature_dims,
    to_device,
    unimol2_grad_metrics,
    _raw_unimol2_available_fraction,
    wandb_numeric_payload,
    zero_force_use_loss,
    _file_sha256,
    _nested_state_sha256,
    hash_state_prefixes,
)


EXPLICIT_PRODUCT_RECOVERY_SCHEMA = (
    "zympro_corrector_energyprofile_v3_product_same_run_recovery_v1"
)


def validate_product_resume_request(
    train_cfg: dict[str, Any],
    *,
    resume_path: Path | None,
    auto_resume: bool,
    recovery_audit_path: Path | None,
) -> None:
    """Keep formal Product resume fail-closed except for an audited emergency.

    The canonical energyprofile-v3 Product YAML deliberately says
    ``forbid_resume=true``.  A scheduler/oomd interruption may still be
    recovered, but only through the explicit, immutable sidecar contract
    verified by :func:`verify_explicit_product_recovery_audit`.
    """

    explicit = recovery_audit_path is not None
    if auto_resume and bool(train_cfg.get("forbid_resume", False)):
        raise RuntimeError(
            "formal Product auto-resume is forbidden; use an explicit periodic "
            "checkpoint plus --same-run-recovery-audit"
        )
    if explicit and resume_path is None:
        raise RuntimeError(
            "--same-run-recovery-audit requires an explicit --resume checkpoint"
        )
    if resume_path is not None and bool(train_cfg.get("forbid_resume", False)) and not explicit:
        raise RuntimeError(
            "formal Product resume is forbidden without --same-run-recovery-audit"
        )
    if explicit and auto_resume:
        raise RuntimeError("audited Product recovery cannot use automatic resume")


def _require_product_recovery_sha256(value: Any, *, name: str) -> str:
    normalized = str(value or "").lower()
    if re.fullmatch(r"[0-9a-f]{64}", normalized) is None:
        raise RuntimeError(f"{name} must be a lowercase SHA256 digest")
    return normalized


def product_checkpoint_config_matches_canonical(
    checkpoint_cfg: Any, canonical_cfg: dict[str, Any]
) -> bool:
    """Accept only the two deterministic loss defaults added at runtime.

    ``train_product`` historically inserts ``loss.distance_scale`` and
    ``loss.product_smiles_tokenizer`` before checkpoint serialization.  They
    are exact copies of canonical fields, not launch-time overrides.  No other
    embedded-config drift is accepted by emergency recovery.
    """

    if not isinstance(checkpoint_cfg, dict):
        return False
    if checkpoint_cfg == canonical_cfg:
        return True
    normalized = copy.deepcopy(checkpoint_cfg)
    loss = normalized.get("loss")
    if not isinstance(loss, dict):
        return False
    expected_distance = float(
        (canonical_cfg.get("data") or {}).get(
            "distance_scale",
            (canonical_cfg.get("model") or {}).get("distance_scale_A", 10.0),
        )
    )
    expected_tokenizer = str(
        (canonical_cfg.get("product") or {}).get("smiles_tokenizer", "")
    )
    if "distance_scale" in loss:
        try:
            if float(loss["distance_scale"]) != expected_distance:
                return False
        except (TypeError, ValueError):
            return False
        loss.pop("distance_scale")
    if "product_smiles_tokenizer" in loss:
        if str(loss["product_smiles_tokenizer"]) != expected_tokenizer:
            return False
        loss.pop("product_smiles_tokenizer")
    return normalized == canonical_cfg


def verify_explicit_product_recovery_audit(
    audit_path: Path,
    *,
    config_path: Path,
    cfg: dict[str, Any],
    output_dir: Path,
    resume_path: Path | None,
    world_size: int,
    loader_length: int,
) -> dict[str, Any]:
    """Verify the one-run Product emergency-recovery contract.

    This path intentionally does not change the canonical YAML or any
    scientific hyperparameter.  It binds the durable periodic checkpoint,
    post-validation early-stop state, truncated canonical event prefix, full
    interrupted archive, optimizer/model bytes, data-loader position and GPU
    topology before any resumed update is allowed.
    """

    if not audit_path.is_absolute():
        raise RuntimeError("--same-run-recovery-audit must be an absolute path")
    audit_path = audit_path.resolve()
    if not audit_path.is_file():
        raise RuntimeError(f"Product recovery audit does not exist: {audit_path}")
    try:
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cannot read Product recovery audit: {audit_path}") from exc
    if not isinstance(audit, dict):
        raise RuntimeError("Product recovery audit must contain a JSON object")
    if (
        audit.get("schema") != EXPLICIT_PRODUCT_RECOVERY_SCHEMA
        or audit.get("status") != "ready"
        or bool(audit.get("automatic_resume", True))
    ):
        raise RuntimeError("Product recovery audit has wrong schema/status/policy")
    if resume_path is None:
        raise RuntimeError("Product recovery requires an explicit --resume checkpoint")

    required_mappings = (
        "canonical_config",
        "resume_checkpoint",
        "events",
        "eval_state",
        "loader_contract",
        "launch_contract",
        "rng_contract",
        "preserved_artifacts",
    )
    mappings: dict[str, dict[str, Any]] = {}
    for key in required_mappings:
        value = audit.get(key)
        if not isinstance(value, dict):
            raise RuntimeError(f"Product recovery audit lacks mapping {key!r}")
        mappings[key] = value

    canonical = mappings["canonical_config"]
    checkpoint_info = mappings["resume_checkpoint"]
    events_info = mappings["events"]
    eval_info = mappings["eval_state"]
    loader_info = mappings["loader_contract"]
    launch_info = mappings["launch_contract"]
    preserved = mappings["preserved_artifacts"]

    config_path = config_path.resolve()
    output_dir = output_dir.resolve()
    resume_path = resume_path.resolve()
    if config_path != Path(str(canonical.get("path", ""))).resolve():
        raise RuntimeError("Product recovery canonical config path mismatch")
    if output_dir != Path(str(audit.get("output_dir", ""))).resolve():
        raise RuntimeError("Product recovery output directory mismatch")
    if resume_path != Path(str(checkpoint_info.get("path", ""))).resolve():
        raise RuntimeError("Product recovery checkpoint path mismatch")
    if resume_path.parent != output_dir or re.fullmatch(
        r"checkpoint_step[0-9]{8}\.pt", resume_path.name
    ) is None:
        raise RuntimeError("Product recovery accepts only an in-run periodic checkpoint")
    if _file_sha256(config_path) != _require_product_recovery_sha256(
        canonical.get("sha256"), name="Product recovery config sha256"
    ):
        raise RuntimeError("Product recovery canonical config digest changed")
    if _file_sha256(resume_path) != _require_product_recovery_sha256(
        checkpoint_info.get("sha256"), name="Product recovery checkpoint sha256"
    ):
        raise RuntimeError("Product recovery checkpoint digest changed")

    checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or not product_checkpoint_config_matches_canonical(
        checkpoint.get("config"), cfg
    ):
        raise RuntimeError(
            "Product recovery checkpoint embedded config differs from canonical YAML"
        )
    resume_step = int(checkpoint.get("step", -1))
    if resume_step <= 0 or resume_step != int(checkpoint_info.get("step", -2)):
        raise RuntimeError("Product recovery checkpoint step mismatch")
    model_state = checkpoint.get("model")
    optimizer_state = checkpoint.get("optimizer")
    if not isinstance(model_state, dict) or not model_state:
        raise RuntimeError("Product recovery checkpoint lacks model state")
    if not isinstance(optimizer_state, dict) or not optimizer_state:
        raise RuntimeError("Product recovery checkpoint lacks optimizer state")
    actual_model_sha = hash_state_prefixes(model_state, ("",))
    actual_optimizer_sha = _nested_state_sha256(optimizer_state)
    if actual_model_sha != _require_product_recovery_sha256(
        checkpoint_info.get("model_sha256"), name="Product recovery model sha256"
    ):
        raise RuntimeError("Product recovery model-state digest changed")
    if actual_optimizer_sha != _require_product_recovery_sha256(
        checkpoint_info.get("optimizer_sha256"), name="Product recovery optimizer sha256"
    ):
        raise RuntimeError("Product recovery optimizer-state digest changed")
    optimizer_inner = optimizer_state.get("state")
    if not isinstance(optimizer_inner, dict) or len(optimizer_inner) != int(
        checkpoint_info.get("optimizer_state_count", -1)
    ):
        raise RuntimeError("Product recovery optimizer-state count mismatch")

    events_path = Path(str(events_info.get("path", ""))).resolve()
    if events_path != (output_dir / "events.jsonl").resolve() or not events_path.is_file():
        raise RuntimeError("Product recovery canonical events path mismatch")
    if (
        events_path.stat().st_size != int(events_info.get("bytes", -1))
        or _file_sha256(events_path)
        != _require_product_recovery_sha256(
            events_info.get("sha256"), name="Product recovery events sha256"
        )
    ):
        raise RuntimeError("Product recovery canonical event prefix changed")
    for archive_key in ("full_archive_path", "tail_archive_path"):
        archive_path = Path(str(events_info.get(archive_key, ""))).resolve()
        sha_key = archive_key.replace("_path", "_sha256")
        if not archive_path.is_file() or _file_sha256(archive_path) != (
            _require_product_recovery_sha256(
                events_info.get(sha_key), name=f"Product recovery {sha_key}"
            )
        ):
            raise RuntimeError(f"Product recovery archive changed: {archive_key}")

    eval_path = Path(str(eval_info.get("path", ""))).resolve()
    if not eval_path.is_file() or _file_sha256(eval_path) != (
        _require_product_recovery_sha256(
            eval_info.get("sha256"), name="Product recovery eval-state sha256"
        )
    ):
        raise RuntimeError("Product recovery eval-state sidecar changed")
    eval_state = json.loads(eval_path.read_text(encoding="utf-8"))
    if not isinstance(eval_state, dict) or int(eval_state.get("step", -1)) != resume_step:
        raise RuntimeError("Product recovery eval-state step mismatch")
    expected_eval = eval_info.get("expected")
    if not isinstance(expected_eval, dict):
        raise RuntimeError("Product recovery eval-state expectations are missing")
    for key, expected in expected_eval.items():
        actual = eval_state.get(key)
        if isinstance(expected, float):
            matches = actual is not None and math.isclose(
                float(actual), expected, rel_tol=0.0, abs_tol=1.0e-12
            )
        else:
            matches = actual == expected
        if not matches:
            raise RuntimeError(
                f"Product recovery eval-state mismatch for {key}: "
                f"expected={expected!r} actual={actual!r}"
            )

    if int(loader_info.get("world_size", -1)) != int(world_size):
        raise RuntimeError("Product recovery world-size mismatch")
    if int(loader_info.get("loader_length", -1)) != int(loader_length):
        raise RuntimeError("Product recovery loader-length mismatch")
    resume_epoch, resume_offset = divmod(resume_step, max(int(loader_length), 1))
    expected_position = {
        "resume_epoch": resume_epoch,
        "resume_batch_offset": resume_offset,
        "next_step": resume_step + 1,
    }
    for key, actual in expected_position.items():
        if int(loader_info.get(key, -1)) != int(actual):
            raise RuntimeError(f"Product recovery loader position mismatch for {key}")
    expected_cuda = str(launch_info.get("cuda_visible_devices", ""))
    if os.environ.get("CUDA_VISIBLE_DEVICES", "") != expected_cuda:
        raise RuntimeError(
            "Product recovery CUDA_VISIBLE_DEVICES mismatch: "
            f"expected={expected_cuda!r} actual={os.environ.get('CUDA_VISIBLE_DEVICES', '')!r}"
        )
    if int(launch_info.get("nproc", -1)) != int(world_size):
        raise RuntimeError("Product recovery nproc/world-size mismatch")
    if not bool(launch_info.get("force_optimizer_load", False)):
        raise RuntimeError("Product recovery must force optimizer-state loading")

    for name, item in preserved.items():
        if not isinstance(item, dict):
            raise RuntimeError(f"Product recovery preserved artifact is invalid: {name}")
        source = Path(str(item.get("source_path", ""))).resolve()
        archive = Path(str(item.get("archive_path", ""))).resolve()
        expected_source = _require_product_recovery_sha256(
            item.get("source_sha256_at_prepare"),
            name=f"Product recovery {name} source sha256",
        )
        expected_archive = _require_product_recovery_sha256(
            item.get("archive_sha256"),
            name=f"Product recovery {name} archive sha256",
        )
        if not source.is_file() or _file_sha256(source) != expected_source:
            raise RuntimeError(f"Product recovery source artifact changed: {name}")
        if not archive.is_file() or _file_sha256(archive) != expected_archive:
            raise RuntimeError(f"Product recovery archived artifact changed: {name}")

    ledger_path = Path(str(audit.get("ledger_path", ""))).resolve()
    if not ledger_path.is_file():
        raise RuntimeError("Product recovery ledger is missing")
    audit_sha = _file_sha256(audit_path)
    prepared = False
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("event") == "prepared" and row.get("audit_sha256") == audit_sha:
            prepared = True
            break
    if not prepared:
        raise RuntimeError("Product recovery ledger does not bind this audit")

    return {
        "audit_path": str(audit_path),
        "audit_sha256": audit_sha,
        "ledger_path": str(ledger_path),
        "resume_step": resume_step,
        "expected_next_step": resume_step + 1,
        "expected_resume_epoch": resume_epoch,
        "expected_resume_batch_offset": resume_offset,
        "eval_state_path": str(eval_path),
        "model_sha256": actual_model_sha,
        "optimizer_sha256": actual_optimizer_sha,
        "optimizer_state_count": len(optimizer_inner),
        "protected_checkpoint_names": list(
            launch_info.get("protected_checkpoint_names", [resume_path.name])
        ),
        "rng_future_bitwise_identical": bool(
            mappings["rng_contract"].get("future_trajectory_bitwise_identical", False)
        ),
    }


BOND_METRIC_KEYS = (
    "loss",
    "loss_product_bond_total",
    "loss_ts_aux",
    "ts_aux_has_ts_rate",
    "ts_aux_loss_ts_rec",
    "ts_aux_loss_delta",
    "ts_aux_loss_ts_ddpm",
    "ts_aux_loss_lddt",
    "ts_aux_model_minus_reactant_copy_rmse_A",
    "loss_bond_ce",
    "loss_change_bce",
    "loss_candidate_bond_ce",
    "loss_candidate_change_bce",
    "loss_pair_ranking",
    "loss_editset_ranking",
    "loss_pool_coverage",
    "loss_typed_pool_coverage",
    "loss_product_editset_action_ce",
    "loss_product_editset_typed_count_ce",
    "loss_product_editset_typed_count_expectation",
    "loss_product_editset_typed_count_asym_expectation",
    "loss_product_editset_pair_set_count_ce",
    "loss_product_editset_pair_set_count_expectation",
    "loss_product_editset_pair_set_count_asym_expectation",
    "loss_product_editset_pair_coverage",
    "loss_product_editset_typed_pair_coverage",
    "loss_product_editset_topcount_pair_coverage",
    "loss_product_editset_typed_topcount_pair_coverage",
    "loss_product_editset_gold_pair_nll",
    "loss_product_editset_typed_gold_pair_nll",
    "loss_product_editset_listwise",
    "loss_product_editset_candidate_set_exact",
    "product_editset_action_acc",
    "product_editset_action_changed_acc",
    "product_editset_typed_count_mae",
    "product_editset_typed_count_pred_mean",
    "product_editset_typed_count_expected_mae",
    "product_editset_typed_count_expected_mean",
    "product_editset_typed_count_true_mean",
    "product_editset_pair_set_count_mae",
    "product_editset_pair_set_count_pred_mean",
    "product_editset_pair_set_count_expected_mae",
    "product_editset_pair_set_count_expected_mean",
    "product_editset_decode_typed_count_pred_mean",
    "product_editset_decode_count_fallback_rate",
    "product_editset_top1_exact_match",
    "product_editset_top1_count_window_exact_match",
    "product_editset_count_window_decode_typed_count_pred_mean",
    "product_editset_oracle_count_exact_match",
    "product_editset_pairset_oracle_exact_match",
    "product_editset_listwise_margin",
    "product_editset_candidate_set_top1_exact_match",
    "product_editset_candidate_set_top5_exact_match",
    "product_editset_candidate_set_top16_exact_match",
    "product_editset_candidate_set_top32_exact_match",
    "product_editset_candidate_set_oracle_exact_match",
    "product_editset_candidate_set_pairset_oracle_exact_match",
    "product_editset_candidate_set_count_oracle_exact_match",
    "product_editset_candidate_set_num_candidates_mean",
    "product_editset_candidate_set_positive_rate",
    "product_editset_candidate_set_scoregrid_best_top1_exact_match",
    "product_editset_candidate_set_scoregrid_best_top5_exact_match",
    "product_editset_candidate_set_scoregrid_best_index",
    "product_editset_candidate_set_scoregrid_best_minus_primary_top1",
    "product_editset_pool_gold_pair_recall_top64",
    "product_editset_pool_all_gold_in_top64",
    "product_editset_pool_gold_pair_recall_top128",
    "product_editset_pool_all_gold_in_top128",
    "product_editset_pool_gold_pair_recall_top256",
    "product_editset_pool_all_gold_in_top256",
    "product_editset_pool_gold_pair_rank_p95",
    "product_editset_pool_hardnll_gold_pair_rank_mean",
    "product_editset_pool_hardnll_gold_pair_rank_p95",
    "product_editset_pool_hardnll_gold_pair_top1_rate",
    "product_editset_typed_formed_gold_pair_recall_top64",
    "product_editset_typed_formed_all_gold_in_top64",
    "product_editset_typed_formed_gold_pair_recall_top128",
    "product_editset_typed_formed_all_gold_in_top128",
    "product_editset_typed_formed_gold_pair_recall_top256",
    "product_editset_typed_formed_all_gold_in_top256",
    "product_editset_typed_formed_gold_pair_rank_p95",
    "product_editset_typed_formed_hardnll_gold_pair_rank_mean",
    "product_editset_typed_formed_hardnll_gold_pair_rank_p95",
    "product_editset_typed_formed_hardnll_gold_pair_top1_rate",
    "product_editset_typed_broken_gold_pair_recall_top64",
    "product_editset_typed_broken_all_gold_in_top64",
    "product_editset_typed_broken_gold_pair_recall_top128",
    "product_editset_typed_broken_all_gold_in_top128",
    "product_editset_typed_broken_gold_pair_recall_top256",
    "product_editset_typed_broken_all_gold_in_top256",
    "product_editset_typed_broken_gold_pair_rank_p95",
    "product_editset_typed_broken_hardnll_gold_pair_rank_mean",
    "product_editset_typed_broken_hardnll_gold_pair_rank_p95",
    "product_editset_typed_broken_hardnll_gold_pair_top1_rate",
    "product_editset_typed_order_gold_pair_recall_top64",
    "product_editset_typed_order_all_gold_in_top64",
    "product_editset_typed_order_gold_pair_recall_top128",
    "product_editset_typed_order_all_gold_in_top128",
    "product_editset_typed_order_gold_pair_recall_top256",
    "product_editset_typed_order_all_gold_in_top256",
    "product_editset_typed_order_gold_pair_rank_p95",
    "product_editset_typed_order_hardnll_gold_pair_rank_mean",
    "product_editset_typed_order_hardnll_gold_pair_rank_p95",
    "product_editset_typed_order_hardnll_gold_pair_top1_rate",
    "product_editset_topcount_gold_pair_recall_topcount",
    "product_editset_topcount_all_gold_in_topcount",
    "product_editset_topcount_gold_pair_rank_p95",
    "product_editset_typed_formed_topcount_gold_pair_recall_topcount",
    "product_editset_typed_formed_topcount_all_gold_in_topcount",
    "product_editset_typed_formed_topcount_gold_pair_rank_p95",
    "product_editset_typed_broken_topcount_gold_pair_recall_topcount",
    "product_editset_typed_broken_topcount_all_gold_in_topcount",
    "product_editset_typed_broken_topcount_gold_pair_rank_p95",
    "product_editset_typed_order_topcount_gold_pair_recall_topcount",
    "product_editset_typed_order_topcount_all_gold_in_topcount",
    "product_editset_typed_order_topcount_gold_pair_rank_p95",
    "pool_gold_pair_recall_top64",
    "pool_all_gold_in_top64",
    "pool_gold_pair_recall_top128",
    "pool_all_gold_in_top128",
    "pool_gold_pair_rank_p95",
    "typed_formed_gold_pair_recall_top64",
    "typed_formed_all_gold_in_top64",
    "typed_formed_gold_pair_recall_top128",
    "typed_formed_all_gold_in_top128",
    "typed_formed_gold_pair_rank_p95",
    "typed_broken_gold_pair_recall_top64",
    "typed_broken_all_gold_in_top64",
    "typed_broken_gold_pair_recall_top128",
    "typed_broken_all_gold_in_top128",
    "typed_broken_gold_pair_rank_p95",
    "typed_order_gold_pair_recall_top64",
    "typed_order_all_gold_in_top64",
    "typed_order_gold_pair_recall_top128",
    "typed_order_all_gold_in_top128",
    "typed_order_gold_pair_rank_p95",
    "loss_formed_change_bce",
    "loss_formed_type_ce",
    "loss_explicit_change_bce",
    "change_score_explicit_used",
    "change_score_action_used",
    "loss_edit_action_ce",
    "edit_action_acc",
    "edit_action_formed_precision",
    "edit_action_formed_recall",
    "edit_action_pred_formed_rate",
    "loss_dense_oracle_set",
    "loss_dense_oracle_class",
    "dense_oracle_set_proxy",
    "dense_pair_pool_oracle",
    "dense_oracle_class_ok",
    "product_bond_corruption_rate",
    "product_delta_state_corruption_rate",
    "product_delta_state_edit_rate",
    "product_delta_state_edit_mass",
    "product_bond_keep_prob",
    "product_train_reactant_state_used",
    "product_ts_guidance_used",
    "loss_product_ar_total",
    "loss_product_ar_flat_token_ce",
    "loss_product_ar_flat_pointer_ce",
    "loss_product_ar_flat_pair_ce",
    "loss_product_ar_pointer_dynamic_ce",
    "loss_product_ar_pair_dynamic_ce",
    "loss_product_ar_action_ce",
    "loss_product_ar_stop_ce",
    "loss_product_ar_pair_locus_ce",
    "loss_product_ar_atom_locus_ce",
    "loss_product_ar_value_ce",
    "loss_product_ar_explicit_h_value_ce",
    "loss_product_ar_quality_bce",
    "loss_product_ar_rc_bce",
    "loss_product_component_ce",
    "loss_product_ar_pair_prior_bce",
    "loss_product_ar_pair_prior_listwise",
    "loss_product_ar_atom_prior_bce",
    "loss_product_ar_atom_prior_listwise",
    "loss_product_ar_fused_pair_action_ce",
    "product_ar_flat_token_acc",
    "product_ar_flat_pointer_acc",
    "product_ar_flat_pair_acc",
    "product_ar_flat_token_count_mean",
    "product_ar_value_as_head_used",
    "product_ar_order_agnostic_used",
    "product_ar_stop_when_done_used",
    "product_ar_pointer_dynamic_acc",
    "product_ar_pair_dynamic_acc",
    "product_ar_action_acc",
    "product_ar_edit_action_acc",
    "product_ar_stop_acc",
    "product_ar_pair_locus_acc",
    "product_ar_atom_locus_acc",
    "product_ar_value_acc",
    "product_ar_rc_F1",
    "product_ar_rc_precision",
    "product_ar_rc_recall",
    "product_ar_rc_positive_rate",
    "product_ar_rc_pred_rate",
    "product_ar_rc_topk_recall",
    "product_ar_rc_gate_allowed_rate",
    "product_ar_rc_gate_train_allowed_rate",
    "product_ar_rc_gate_gold_recall",
    "product_ar_rc_pair_gate_allowed_rate",
    "product_ar_rc_pair_gate_gold_recall",
    "product_ar_rc_bias_used",
    "product_ar_rc_bias_weight",
    "product_ar_rc_atom_bias_weight",
    "product_ar_rc_pair_bias_weight",
    "product_ar_no_repeat_action_pair_used",
    "product_ar_no_repeat_action_pair_blocked",
    "product_ar_no_repeat_action_pair_label_violations",
    "product_ar_no_repeat_action_atom_used",
    "product_ar_no_repeat_action_atom_blocked",
    "product_ar_no_repeat_action_atom_label_violations",
    "product_component_acc",
    "product_component_largest_baseline_acc",
    "product_component_non_largest_rate",
    "product_component_hard_acc",
    "product_component_valid_components_mean",
    "product_ar_pair_prior_F1",
    "product_ar_pair_prior_precision",
    "product_ar_pair_prior_recall",
    "product_ar_pair_prior_positive_rate",
    "product_ar_pair_prior_pred_rate",
    "product_ar_pair_prior_top1_acc",
    "product_ar_pair_prior_topk_recall",
    "product_ar_atom_prior_F1",
    "product_ar_atom_prior_precision",
    "product_ar_atom_prior_recall",
    "product_ar_atom_prior_positive_rate",
    "product_ar_atom_prior_pred_rate",
    "product_ar_atom_prior_top1_acc",
    "product_ar_atom_prior_topk_recall",
    "product_ar_fused_pair_action_acc",
    "product_ar_fused_pair_action_steps",
    "product_ar_pair_action_bias_used",
    "product_ar_pair_action_bias_mean",
    "product_ar_valid_steps",
    "product_ar_flat_token_steps",
    "product_ar_pointer_steps",
    "product_ar_pair_steps",
    "product_ar_edit_steps",
    "product_ar_explicit_h_steps",
    "product_ar_gold_bond_steps",
    "product_ar_gold_charge_steps",
    "product_ar_gold_chiral_steps",
    "product_ar_gold_stereo_steps",
    "product_ar_gold_drop_steps",
    "product_ar_gold_explicit_h_steps",
    "product_ar_pred_stop_steps",
    "product_ar_pred_bond_steps",
    "product_ar_pred_charge_steps",
    "product_ar_pred_chiral_steps",
    "product_ar_pred_stereo_steps",
    "product_ar_pred_drop_steps",
    "product_ar_pred_explicit_h_steps",
    "product_ar_scheduled_sampling_prob",
    "product_ar_flat_teacher_steps_used",
    "product_ar_teacher_steps_used",
    "product_ar_mapped_label_available",
    "product_ar_mapped_label_success",
    "product_ar_smiles_top1_exact",
    "product_ar_smiles_top5_exact",
    "product_ar_smiles_valid_rate",
    "product_ar_decode_stop_rate",
    "product_ar_decode_len_mean",
    "product_ar_decode_candidate_mean",
    "product_ar_largest_component_top1_exact",
    "product_ar_largest_component_top5_exact",
    "product_ar_largest_component_valid_rate",
    "product_ar_component_decode_used_rate",
    "product_ar_decode_examples",
    "loss_product_smiles_ce",
    "loss_product_smiles_copy_gate_mean",
    "loss_product_smiles_copy_neg_bce",
    "loss_product_smiles_rc_bce",
    "loss_product_smiles_candidate_scorer_bce",
    "loss_product_smiles_candidate_scorer_list_ce",
    "product_smiles_candidate_scorer_acc",
    "product_smiles_candidate_scorer_top1_acc",
    "product_smiles_candidate_scorer_positive_rank_mean",
    "product_smiles_candidate_scorer_pos_score",
    "product_smiles_candidate_scorer_neg_score",
    "product_smiles_candidate_scorer_negatives_mean",
    "product_smiles_token_acc",
    "product_smiles_stereo_token_acc",
    "product_smiles_stereo_token_rate",
    "product_smiles_seq_exact",
    "product_smiles_rc_F1",
    "product_smiles_rc_precision",
    "product_smiles_rc_recall",
    "product_smiles_rc_positive_rate",
    "product_smiles_rc_pred_rate",
    "product_smiles_rc_topk_recall",
    "product_smiles_has_supervision_rate",
    "product_smiles_teacher_steps_used",
    "product_smiles_eos_acc",
    "product_smiles_eos_topk_acc",
    "product_smiles_eos_mean_rank",
    "product_smiles_eos_target_rate",
    "product_smiles_eos_pred_rate",
    "product_smiles_top1_exact",
    "product_smiles_top3_exact",
    "product_smiles_top5_exact",
    "product_smiles_beam_oracle_exact",
    "product_smiles_valid_rate",
    "product_smiles_decode_len_mean",
    "product_smiles_decode_candidate_mean",
    "product_smiles_decode_examples",
    "product_smiles_copy_gate_mean",
    "product_smiles_copy_gate_cap",
    "product_smiles_copy_neg_target_rate",
    "product_smiles_copyable_target_rate",
    "product_enzyme_adapter_atom_gate",
    "product_enzyme_adapter_pair_gate",
    "product_atom_source_adapter_gate",
    "product_smiles_source_graph_gate",
    "product_smiles_source_aligned_token_rate",
    "product_smiles_source_pair_bias_gate",
    "product_smiles_source_aligned_pair_rate",
    "token_ts_bias_gate",
    "token_ts_bias_abs_mean",
    "token_ts_valid_pair_fraction",
    "token_atom_aligned_fraction",
    "token_atom_init_gate",
    "token_enzyme_gate",
    "enzyme_token_fraction",
    "token_enzyme_bias_gate",
    "token_enzyme_bias_abs_mean",
    "token_enzyme_valid_pair_fraction",
    "token_enzyme_ee_bias_gate",
    "token_enzyme_ee_bias_abs_mean",
    "token_enzyme_ee_valid_pair_fraction",
    "loss_product_set_total",
    "loss_product_set_action_ce",
    "loss_product_set_atom_ce",
    "loss_product_set_pair_ce",
    "loss_product_set_value_ce",
    "loss_product_set_count",
    "loss_product_set_gold_nll",
    "loss_product_set_rc_bce",
    "product_set_action_acc",
    "product_set_atom_acc",
    "product_set_pair_acc",
    "product_set_value_acc",
    "product_set_rc_F1",
    "product_set_rc_precision",
    "product_set_rc_recall",
    "product_set_rc_positive_rate",
    "product_set_rc_pred_rate",
    "product_set_rc_topk_recall",
    "product_set_gold_edits",
    "product_set_matched_edits",
    "product_set_noedit_pred_rate",
    "product_set_count_pred",
    "product_set_count_argmax",
    "product_set_count_abs_error",
    "product_set_smiles_top1_exact",
    "product_set_smiles_top5_exact",
    "product_set_smiles_valid_rate",
    "product_set_decode_candidate_mean",
    "product_set_decode_edit_mean",
    "product_set_decode_examples",
    "loss_product_delta_action_ce",
    "product_delta_action_acc",
    "product_delta_action_changed_acc",
    "product_delta_action_edit_precision",
    "product_delta_action_edit_recall",
    "product_delta_action_edit_F1",
    "product_delta_action_target_edit_rate",
    "product_delta_action_pred_edit_rate",
    "candidate_pair_rate",
    "candidate_positive_rate",
    "hard_negative_rate",
    "candidate_recall",
    "bond_acc",
    "change_F1",
    "change_precision",
    "change_recall",
    "change_tp",
    "change_fp",
    "change_fn",
    "change_F1_threshold_best",
    "change_precision_threshold_best",
    "change_recall_threshold_best",
    "change_threshold_best",
    "matrix_exact_match_argmax",
    "matrix_exact_match_threshold_best",
    "matrix_exact_match_threshold_exact_best",
    "change_F1_threshold_exact_best",
    "change_precision_threshold_exact_best",
    "change_recall_threshold_exact_best",
    "change_threshold_exact_best",
    "change_count_mae",
    "change_count_mae_threshold_best",
    "change_count_mae_threshold_exact_best",
    "formed_precision_threshold_best",
    "formed_recall_threshold_best",
    "broken_precision_threshold_best",
    "broken_recall_threshold_best",
    "order_precision_threshold_best",
    "order_recall_threshold_best",
    "topk_k4_precision",
    "topk_k4_recall",
    "topk_k4_F1",
    "topk_k4_matrix_exact_match",
    "topk_k4_change_count_mae",
    "topk_k4_formed_precision",
    "topk_k4_formed_recall",
    "topk_k4_broken_precision",
    "topk_k4_broken_recall",
    "topk_k4_order_precision",
    "topk_k4_order_recall",
    "topk_k8_precision",
    "topk_k8_recall",
    "topk_k8_F1",
    "topk_k8_matrix_exact_match",
    "topk_k8_change_count_mae",
    "topk_k8_formed_precision",
    "topk_k8_formed_recall",
    "topk_k8_broken_precision",
    "topk_k8_broken_recall",
    "topk_k8_order_precision",
    "topk_k8_order_recall",
    "topk_k16_precision",
    "topk_k16_recall",
    "topk_k16_F1",
    "topk_k16_matrix_exact_match",
    "topk_k16_change_count_mae",
    "topk_k16_formed_precision",
    "topk_k16_formed_recall",
    "topk_k16_broken_precision",
    "topk_k16_broken_recall",
    "topk_k16_order_precision",
    "topk_k16_order_recall",
    "topk_k32_precision",
    "topk_k32_recall",
    "topk_k32_F1",
    "topk_k32_matrix_exact_match",
    "topk_k32_change_count_mae",
    "topk_k32_formed_precision",
    "topk_k32_formed_recall",
    "topk_k32_broken_precision",
    "topk_k32_broken_recall",
    "topk_k32_order_precision",
    "topk_k32_order_recall",
    "formed_recall",
    "formed_precision",
    "broken_recall",
    "broken_precision",
    "order_change_recall",
    "order_change_precision",
    "change_positive_rate",
    "pred_changed_rate",
    "pred_formed_rate",
    "pred_broken_rate",
    "pred_order_change_rate",
    "pred_bond_rate",
    "target_bond_rate",
    "formed_pair_count",
    "broken_pair_count",
    "valid_pair_count",
    "loss_product_rc_bce",
    "product_rc_F1",
    "product_rc_acc",
    "product_rc_balanced_acc",
    "product_rc_precision",
    "product_rc_recall",
    "product_rc_positive_rate",
    "product_rc_pred_rate",
    "loss_product_charge_ce",
    "product_charge_acc",
    "product_charge_changed_acc",
    "product_charge_mae",
    "loss_product_change_count",
    "loss_count_budget",
    "product_change_count_mae",
    "product_count_budget_hit_rate",
    "product_change_count_pred_mean",
    "product_change_count_true_mean",
    "loss_product_typed_change_count",
    "loss_typed_count_budget",
    "product_typed_change_count_mae",
    "product_typed_count_budget_hit_rate",
    "product_typed_formed_count_mae",
    "product_typed_broken_count_mae",
    "product_typed_order_count_mae",
    "product_typed_change_count_pred_mean",
    "product_typed_change_count_true_mean",
    "loss_product_degree_change",
    "loss_degree_consistency",
    "loss_product_quality_score",
    "loss_product_quality_exact",
    "loss_product_pair_quality",
    "product_quality_score_mae",
    "product_quality_score_pred_mean",
    "product_quality_score_target_mean",
    "product_quality_exact_pred_mean",
    "product_quality_exact_target_rate",
    "product_pair_quality_acc",
    "product_pair_quality_changed_acc",
    "product_pair_quality_pred_mean",
    "product_pair_quality_target_mean",
    "loss_reactant_start",
    "reactant_start_change_F1",
    "reactant_start_change_F1_threshold_best",
    "reactant_start_matrix_exact_match_threshold_best",
    "reactant_start_keep_prob",
    "reactant_start_aux_used",
    "loss_rollout_prefix",
    "rollout_prefix_used",
    "rollout_prefix_steps",
    "rollout_prefix_change_F1",
    "rollout_prefix_change_F1_threshold_best",
    "rollout_prefix_matrix_exact_match_threshold_best",
    "rollout_prefix_keep_prob",
    "rollout_prefix_state_acc",
    "rollout_prefix_state_changed_rate",
    "degree_change_mae",
    "degree_consistency_mae",
    "degree_consistency_violation_rate",
    "adaptive_k_precision",
    "adaptive_k_recall",
    "adaptive_k_F1",
    "adaptive_k_matrix_exact_match",
    "adaptive_k_change_count_mae",
    "adaptive_k_mean_k",
    "adaptive_k_formed_precision",
    "adaptive_k_formed_recall",
    "adaptive_k_broken_precision",
    "adaptive_k_broken_recall",
    "adaptive_k_order_precision",
    "adaptive_k_order_recall",
    "adaptive_expected_k_precision",
    "adaptive_expected_k_recall",
    "adaptive_expected_k_F1",
    "adaptive_expected_k_matrix_exact_match",
    "adaptive_expected_k_change_count_mae",
    "adaptive_expected_k_mean_k",
    "adaptive_expected_k_formed_precision",
    "adaptive_expected_k_formed_recall",
    "adaptive_expected_k_broken_precision",
    "adaptive_expected_k_broken_recall",
    "adaptive_expected_k_order_precision",
    "adaptive_expected_k_order_recall",
    "adaptive_head_k_precision",
    "adaptive_head_k_recall",
    "adaptive_head_k_F1",
    "adaptive_head_k_matrix_exact_match",
    "adaptive_head_k_change_count_mae",
    "adaptive_head_k_mean_k",
    "adaptive_head_k_formed_precision",
    "adaptive_head_k_formed_recall",
    "adaptive_head_k_broken_precision",
    "adaptive_head_k_broken_recall",
    "adaptive_head_k_order_precision",
    "adaptive_head_k_order_recall",
    "typed_adaptive_k_precision",
    "typed_adaptive_k_recall",
    "typed_adaptive_k_F1",
    "typed_adaptive_k_matrix_exact_match",
    "typed_adaptive_k_change_count_mae",
    "typed_adaptive_k_mean_k",
    "typed_adaptive_k_formed_mean_k",
    "typed_adaptive_k_broken_mean_k",
    "typed_adaptive_k_order_mean_k",
    "typed_adaptive_k_formed_precision",
    "typed_adaptive_k_formed_recall",
    "typed_adaptive_k_broken_precision",
    "typed_adaptive_k_broken_recall",
    "typed_adaptive_k_order_precision",
    "typed_adaptive_k_order_recall",
    "typed_oracle_k_precision",
    "typed_oracle_k_recall",
    "typed_oracle_k_F1",
    "typed_oracle_k_matrix_exact_match",
    "typed_oracle_k_change_count_mae",
    "typed_oracle_k_mean_k",
    "typed_oracle_k_formed_mean_k",
    "typed_oracle_k_broken_mean_k",
    "typed_oracle_k_order_mean_k",
    "typed_oracle_k_formed_precision",
    "typed_oracle_k_formed_recall",
    "typed_oracle_k_broken_precision",
    "typed_oracle_k_broken_recall",
    "typed_oracle_k_order_precision",
    "typed_oracle_k_order_recall",
    "editset_top1_exact_match",
    "editset_topn_exact_match",
    "editset_top16_exact_match",
    "editset_pool_oracle_exact_possible",
    "editset_num_candidates_mean",
    "editset_constrained_top1_exact_match",
    "editset_constrained_topn_exact_match",
    "editset_constrained_top16_exact_match",
    "editset_constrained_change_precision",
    "editset_constrained_change_recall",
    "editset_constrained_change_F1",
    "editset_constrained_change_count_mae",
    "editset_constrained_valence_violation",
    "editset_constrained_mean_k",
    "editset_constrained_num_candidates_mean",
    "editset_constrained_gold_count_in_search",
    "editset_constrained_pool_gold_pairs",
)

BOND_RAW_SUM_KEYS = frozenset(
    {
        "change_tp",
        "change_fp",
        "change_fn",
    }
)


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

PRODUCT_GEOMETRY_METRIC_KEYS = (
    "loss",
    "loss_product_rec",
    "loss_product_delta",
    "loss_product_ddpm",
    "loss_product_lddt",
    "loss_product_bond_geometry",
    "product_bond_geom_formed_hinge_A",
    "product_bond_geom_broken_hinge_A",
    "product_bond_geom_order_hinge_A",
    "product_bond_geom_pred_changed_rate",
    "product_dist_mae_A",
    "product_dist_rmse_A",
    "product_reactant_copy_rmse_A",
    "product_model_minus_reactant_copy_rmse_A",
    "product_symmetry_error",
    "product_bond_condition_used",
)


PRODUCT_COMPACT_WANDB_SUFFIXES = frozenset(
    {
        "step",
        "epoch",
        "elapsed_sec",
        "lr",
        "best_metric",
        "best_step",
        "early_stop_best_metric",
        "bad_evals",
        "improved",
        "early_stop_improved",
        "lr_multiplier",
        "lr_plateau_bad",
        "lr_plateau_best",
        "lr_reduced",
        "freeze_hash_unchanged",
        "examples",
        "unimol2_raw_available_frac",
        "unimol2_body_grad_norm",
        "unimol2_adapter_grad_norm",
        "unimol2_body_grad_param_count",
        "unimol2_adapter_grad_param_count",
        "ts_branch_grad_norm",
        "ts_branch_grad_param_count",
        "loss",
        "loss_product_bond_total",
        "loss_bond_ce",
        "loss_product_delta_action_ce",
        "product_delta_action_acc",
        "product_delta_action_changed_acc",
        "product_delta_action_edit_F1",
        "product_delta_action_target_edit_rate",
        "product_delta_action_pred_edit_rate",
        "loss_change_bce",
        "loss_explicit_change_bce",
        "loss_product_quality_score",
        "loss_product_quality_exact",
        "loss_product_pair_quality",
        "loss_formed_change_bce",
        "loss_formed_type_ce",
        "formed_precision",
        "formed_recall",
        "formed_precision_threshold_best",
        "formed_recall_threshold_best",
        "broken_precision",
        "broken_recall",
        "broken_precision_threshold_best",
        "broken_recall_threshold_best",
        "order_change_precision",
        "order_change_recall",
        "order_precision_threshold_best",
        "order_recall_threshold_best",
        # changed-pair proposer quality
        "change_F1",
        "change_precision",
        "change_recall",
        "change_F1_threshold_best",
        "change_precision_threshold_best",
        "change_recall_threshold_best",
        "change_threshold_best",
        "change_global_F1",
        "change_global_precision",
        "change_global_recall",
        "change_count_mae",
        "change_count_mae_threshold_best",
        "change_positive_rate",
        "pred_changed_rate",
        "topk_k4_F1",
        "topk_k8_F1",
        "topk_k16_F1",
        "adaptive_k_F1",
        "adaptive_k_precision",
        "adaptive_k_recall",
        "adaptive_k_matrix_exact_match",
        "adaptive_k_change_count_mae",
        "adaptive_k_mean_k",
        "matrix_exact_match_argmax",
        "matrix_exact_match_threshold_best",
        "bond_acc",
        "product_bond_corruption_rate",
        "product_delta_state_corruption_rate",
        "product_delta_state_edit_rate",
        "product_bond_keep_prob",
        "product_train_reactant_state_used",
        "product_ts_guidance_used",
        "product_quality_score_mae",
        "product_quality_score_pred_mean",
        "product_quality_score_target_mean",
        "product_quality_exact_pred_mean",
        "product_quality_exact_target_rate",
        "product_pair_quality_acc",
        "product_pair_quality_changed_acc",
        "product_pair_quality_pred_mean",
        "product_pair_quality_target_mean",
        "loss_product_rc_bce",
        "product_rc_F1",
        "product_rc_acc",
        "product_rc_balanced_acc",
        "product_rc_precision",
        "product_rc_recall",
        "product_rc_positive_rate",
        "loss_product_change_count",
        "product_change_count_mae",
        "product_change_count_pred_mean",
        "product_change_count_true_mean",
        "loss_product_typed_change_count",
        "product_typed_change_count_mae",
        "loss_product_degree_change",
        "loss_degree_consistency",
        "degree_change_mae",
        "degree_consistency_mae",
        "loss_product_rec",
        "loss_product_delta",
        "loss_product_ddpm",
        "product_dist_rmse_A",
        "product_dist_mae_A",
        "infer_product_dist_rmse_A_median",
        "infer_product_dist_rmse_A_mean",
    }
)


PRODUCT_CORE_WANDB_SUFFIXES = frozenset(
    {
        "step",
        "epoch",
        "elapsed_sec",
        "lr",
        "best_metric",
        "best_step",
        "early_stop_best_metric",
        "bad_evals",
        "improved",
        "early_stop_improved",
        "lr_reduced",
        "freeze_hash_unchanged",
        "examples",
        "unimol2_raw_available_frac",
        "unimol2_body_grad_norm",
        "unimol2_adapter_grad_norm",
        "ts_branch_grad_norm",
        "product_ar_edit_decoder_grad_norm",
        "product_rc_head_grad_norm",
        "loss",
        "loss_product_bond_total",
        "loss_bond_ce",
        "loss_product_delta_action_ce",
        "product_delta_action_acc",
        "product_delta_action_changed_acc",
        "product_delta_action_edit_F1",
        "loss_change_bce",
        "loss_product_quality_score",
        "loss_product_quality_exact",
        "loss_product_pair_quality",
        "matrix_exact_match_argmax",
        "matrix_exact_match_threshold_best",
        "change_F1_threshold_best",
        "change_precision_threshold_best",
        "change_recall_threshold_best",
        "topk_k8_F1",
        "bond_acc",
        "product_bond_corruption_rate",
        "product_bond_keep_prob",
        "product_train_reactant_state_used",
        "product_ts_guidance_used",
        "product_quality_score_mae",
        "product_quality_score_pred_mean",
        "product_quality_score_target_mean",
        "product_quality_exact_pred_mean",
        "product_quality_exact_target_rate",
        "product_pair_quality_acc",
        "product_pair_quality_changed_acc",
        "loss_product_ar_total",
        "loss_product_ar_action_ce",
        "loss_product_ar_pair_locus_ce",
        "loss_product_ar_atom_locus_ce",
        "loss_product_ar_value_ce",
        "loss_product_ar_explicit_h_value_ce",
        "loss_product_ar_rc_bce",
        "loss_product_ar_pair_prior_listwise",
        "loss_product_ar_atom_prior_listwise",
        "product_ar_action_acc",
        "product_ar_pair_locus_acc",
        "product_ar_atom_locus_acc",
        "product_ar_value_acc",
        "product_ar_rc_F1",
        "product_ar_rc_recall",
        "product_ar_rc_topk_recall",
        "product_ar_pair_prior_top1_acc",
        "product_ar_pair_prior_topk_recall",
        "product_ar_atom_prior_top1_acc",
        "product_ar_atom_prior_topk_recall",
        "product_ar_pair_action_bias_used",
        "product_ar_pair_action_bias_mean",
        "product_ar_rc_gate_allowed_rate",
        "product_ar_rc_gate_train_allowed_rate",
        "product_ar_rc_gate_gold_recall",
        "product_ar_rc_pair_gate_allowed_rate",
        "product_ar_rc_pair_gate_gold_recall",
        "product_ar_explicit_h_steps",
        "product_ar_mapped_label_available",
        "product_ar_mapped_label_success",
        "product_ar_smiles_top1_exact",
        "product_ar_smiles_top5_exact",
        "product_ar_smiles_valid_rate",
        "product_ar_decode_stop_rate",
        "product_ar_decode_len_mean",
        "product_ar_decode_candidate_mean",
        "product_ar_decode_examples",
        "loss_product_set_total",
        "loss_product_set_action_ce",
        "loss_product_set_atom_ce",
        "loss_product_set_pair_ce",
        "loss_product_set_value_ce",
        "loss_product_set_count",
        "loss_product_set_gold_nll",
        "loss_product_set_rc_bce",
        "product_set_action_acc",
        "product_set_atom_acc",
        "product_set_pair_acc",
        "product_set_value_acc",
        "product_set_rc_F1",
        "product_set_rc_recall",
        "product_set_rc_topk_recall",
        "product_set_gold_edits",
        "product_set_matched_edits",
        "product_set_noedit_pred_rate",
        "product_set_count_pred",
        "product_set_count_argmax",
        "product_set_count_abs_error",
        "product_set_smiles_top1_exact",
        "product_set_smiles_top5_exact",
        "product_set_smiles_valid_rate",
        "product_set_decode_candidate_mean",
        "product_set_decode_edit_mean",
        "product_set_decode_examples",
        "product_rc_F1",
        "product_rc_acc",
        "product_rc_balanced_acc",
        "product_change_count_mae",
        "degree_change_mae",
        "product_dist_rmse_A",
        "product_dist_mae_A",
        "infer_product_dist_rmse_A_median",
        "infer_product_dist_rmse_A_mean",
    }
)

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
        "freeze_hash_unchanged",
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


def _metric_float(metrics: dict[str, Any], key: str) -> float | None:
    value = metrics.get(key)
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def _source_loss(metrics: dict[str, Any]) -> float | None:
    value = _metric_float(metrics, "loss_product_ar_total")
    if value is not None:
        return value
    return _metric_float(metrics, "loss")


def _weighted_source_metric(
    source_metrics: dict[str, dict[str, Any]],
    weights: dict[str, float],
    key: str,
) -> float | None:
    total_weight = 0.0
    total_value = 0.0
    for source, metrics in source_metrics.items():
        weight = float(weights.get(source, 0.0) or 0.0)
        if weight <= 0.0:
            continue
        value = _source_loss(metrics) if key == "loss" else _metric_float(metrics, key)
        if value is None:
            continue
        total_weight += weight
        total_value += weight * value
    if total_weight <= 0.0:
        return None
    return total_value / total_weight


def build_product_ar_source_val_row(
    *,
    main_metrics: dict[str, Any],
    extra_metrics_by_source: dict[str, dict[str, Any]],
    train_cfg: dict[str, Any],
) -> dict[str, float]:
    source_metrics: dict[str, dict[str, Any]] = {"enzyme": main_metrics}
    for source, metrics in extra_metrics_by_source.items():
        if source in {"uspto_mit", "rgd1"}:
            source_metrics[source] = metrics

    raw_weights = _cfg_mapping(train_cfg.get("val_eval_source_weights", {"enzyme": 2.0, "uspto_mit": 3.0, "rgd1": 1.0}))
    weights = {
        "enzyme": _lookup_cfg_number(raw_weights, "enzyme", 2.0),
        "uspto_mit": _lookup_cfg_number(raw_weights, "uspto_mit", 3.0),
        "rgd1": _lookup_cfg_number(raw_weights, "rgd1", 1.0),
    }
    row: dict[str, float] = {}
    for source, metrics in source_metrics.items():
        prefix = f"val/source/{source}"
        loss_value = _source_loss(metrics)
        if loss_value is not None:
            row[f"{prefix}/loss"] = loss_value
        for key in (
            "product_ar_smiles_top1_exact",
            "product_ar_smiles_top5_exact",
            "product_smiles_top1_exact",
            "product_smiles_top3_exact",
            "product_smiles_top5_exact",
            "product_smiles_beam_oracle_exact",
            "product_smiles_valid_rate",
            "product_smiles_eos_acc",
            "product_smiles_seq_exact",
            "product_smiles_token_acc",
            "product_smiles_decode_len_mean",
            "product_smiles_decode_examples",
            "product_smiles_decode_performed",
            "product_smiles_decode_min_token_acc",
            "product_smiles_decode_skipped_low_token_acc",
            "product_ts_guidance_used",
        ):
            value = _metric_float(metrics, key)
            if value is not None:
                row[f"{prefix}/{key}"] = value
        examples = _metric_float(metrics, "examples")
        if examples is not None:
            row[f"{prefix}/examples"] = examples

    aggregate_map = {
        "val/loss": "loss",
        "val/product_ar_smiles_top1_exact": "product_ar_smiles_top1_exact",
        "val/product_ar_smiles_top5_exact": "product_ar_smiles_top5_exact",
        "val/product_ar_pair_acc": "product_ar_flat_pair_acc",
        "val/product_ar_pointer_acc": "product_ar_flat_pointer_acc",
        "val/product_ar_decode_len": "product_ar_decode_len_mean",
        "val/product_ar_stop_rate": "product_ar_decode_stop_rate",
        "val/product_smiles_top1_exact": "product_smiles_top1_exact",
        "val/product_smiles_top3_exact": "product_smiles_top3_exact",
        "val/product_smiles_top5_exact": "product_smiles_top5_exact",
        "val/product_smiles_beam_oracle_exact": "product_smiles_beam_oracle_exact",
        "val/product_smiles_valid_rate": "product_smiles_valid_rate",
        "val/product_smiles_eos_acc": "product_smiles_eos_acc",
        "val/product_smiles_seq_exact": "product_smiles_seq_exact",
        "val/product_smiles_token_acc": "product_smiles_token_acc",
        "val/product_smiles_decode_len_mean": "product_smiles_decode_len_mean",
        "val/product_smiles_decode_examples": "product_smiles_decode_examples",
        "val/product_smiles_decode_performed": "product_smiles_decode_performed",
        "val/product_smiles_decode_min_token_acc": "product_smiles_decode_min_token_acc",
        "val/product_smiles_decode_skipped_low_token_acc": "product_smiles_decode_skipped_low_token_acc",
        "val/product_ts_guidance_used": "product_ts_guidance_used",
    }
    for out_key, metric_key in aggregate_map.items():
        value = _weighted_source_metric(source_metrics, weights, metric_key)
        if value is not None:
            row[out_key] = value
    example_total = sum(float(_metric_float(metrics, "examples") or 0.0) for metrics in source_metrics.values())
    if example_total > 0.0:
        row["val/examples"] = example_total
    return row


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
        "freeze_hash_unchanged",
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


MEMRES_ATTENBOND_CACHE_MANIFEST_SCHEMA = (
    "zympro_product_ts_guidance_cache_manifest_v1"
)
STATICZER_V2_PRODUCT_SCHEMA = (
    "zympro_memres_attenbond_staticzer_v2_product_v1"
)
STATICZER_V2_PRODUCT_LOCKED_SCHEMA = (
    "zympro_memres_attenbond_staticzer_v2_product_locked_test_v1"
)
STATICZER_V2_CACHE_CONFIG_SCHEMA = (
    "zympro_memres_attenbond_staticzer_v2_product_cache_v1"
)
ENERGYPROFILE_V3_PRODUCT_SCHEMA = (
    "zympro_corrector_energyprofile_v3_product_v1"
)
ENERGYPROFILE_V3_PRODUCT_LOCKED_SCHEMA = (
    "zympro_corrector_energyprofile_v3_product_locked_test_v1"
)
ENERGYPROFILE_V3_CACHE_CONFIG_SCHEMA = (
    "zympro_corrector_energyprofile_v3_product_cache_v1"
)
JOINT_E2E_V4_PRODUCT_SCHEMA = (
    "zympro_corrector_joint_e2e_v4_product_v1"
)
JOINT_E2E_V4_PRODUCT_LOCKED_SCHEMA = (
    "zympro_corrector_joint_e2e_v4_product_locked_test_v1"
)
JOINT_E2E_V4_PRODUCT_SELECTION_SCHEMA = (
    "zympro_corrector_joint_e2e_v4_product_validation_selection_v1"
)
JOINT_E2E_V4_CACHE_CONFIG_SCHEMA = (
    "zympro_corrector_joint_e2e_v4_product_cache_v1"
)
JOINT_E2E_V4_TS_CONFIG_SCHEMA = "zympro_corrector_joint_e2e_v4_ts_v1"
JOINT_E2E_V4_TS_SELECTION_SCHEMA = (
    "zympro_corrector_joint_e2e_v4_ts_validation_selection_v1"
)
JOINT_E2E_V4_PIPELINE_MANIFEST_SCHEMA = (
    "zympro_corrector_joint_e2e_v4_pipeline_manifest_v1"
)
JOINT_E2E_V4_IMPLEMENTATION_NAMESPACE = "joint-e2e-v4-20260805"
JOINT_E2E_V4_EXPECTED_ASSIGNED_WORK_IDS = 136389
JOINT_E2E_V4_EXPECTED_CACHE_SEED = 20260705
ENERGYPROFILE_V3_MODEL_NAME = "ZymPro-corrector"
ENERGYPROFILE_V3_IMPLEMENTATION_NAMESPACE = "energyprofile-v3-20260803"
ENERGYPROFILE_V3_EXPECTED_TS_CHECKPOINT_SHA256 = (
    "b6d4a5255a4e86c2f17101b8cc8c404cc281812ca3a4fd4e950c67dca599c7d9"
)
ENERGYPROFILE_V3_EXPECTED_TS_CONFIG_SHA256 = (
    "fb38954e55ad99fd4bc450310d598bd11811967f164d1c33953d56c75eb9ff4d"
)
ENERGYPROFILE_V3_EXPECTED_TS_SELECTION_SHA256 = (
    "bc89dd5cda41c21cf465ff13223bc1ec3b80b442e33fbc48f8414216b8907219"
)
ENERGYPROFILE_V3_EXPECTED_TS_RUN_IDENTITY_SHA256 = (
    "44ee2a01b12235f63c34584515063d915fc35ca9614bea9bd9309a7ee94c8597"
)
ENERGYPROFILE_V3_EXPECTED_TS_SOURCE_MANIFEST_SHA256 = (
    "83c28f83042ac927ec9d5d0de56a0e46d7efebddd91a828d19a9736ec113c798"
)
ENERGYPROFILE_V3_EXPECTED_TS_STEP = 14883
ENERGYPROFILE_V3_EXPECTED_ASSIGNED_WORK_IDS = 136389
ENERGYPROFILE_V3_EXPECTED_CACHE_SEED = 20260705
STATICZER_V2_FROZEN_PREFIXES = (
    "memory.",
    "reaction_attention.",
    "bond_head.",
    "ts.",
)
STATICZER_V2_FROZEN_EVAL_MODULE_PREFIXES = (
    "memory",
    "reaction_attention",
    "bond_head",
    "ts",
)
ENERGYPROFILE_V3_FROZEN_PREFIXES = (
    "memory.",
    "reaction_attention.",
    "bond_head.",
    "ts.",
    "path_corrector.",
    "path_corrector_time_gate.",
)
ENERGYPROFILE_V3_FROZEN_EVAL_MODULE_PREFIXES = (
    "memory",
    "reaction_attention",
    "bond_head",
    "ts",
    "path_corrector",
    "path_corrector_time_gate",
)
JOINT_E2E_V4_FROZEN_PREFIXES = ENERGYPROFILE_V3_FROZEN_PREFIXES
JOINT_E2E_V4_FROZEN_EVAL_MODULE_PREFIXES = (
    ENERGYPROFILE_V3_FROZEN_EVAL_MODULE_PREFIXES
)
STATICZER_V2_REACTION_CACHE_CONTRACT = {
    "enabled": True,
    "preparation_scope": "once_per_er_batch",
    "once_per_er_batch": True,
    "reaction_attention_forward_delta_per_er_batch": 1,
    "shared_across_candidates": True,
    "shared_across_geometry_steps": True,
    "bond_diffusion_nfe": 0,
}
STATICZER_V2_REACTION_FORWARD_ARCHIVE_KEY = (
    "reaction_attention_forward_count_per_er"
)
LEGACY_BOND_FORWARD_ARCHIVE_KEY = "bond_forward_count"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _strict_json_object(path: Path) -> dict[str, Any]:
    def reject_duplicate_keys(
        pairs: list[tuple[str, Any]],
    ) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise RuntimeError(
                    f"duplicate JSON key {key!r} in {path}"
                )
            result[key] = value
        return result

    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=reject_duplicate_keys,
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cannot read trusted JSON object {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise RuntimeError(f"trusted JSON payload must be an object: {path}")
    return value


def _canonical_cache_inventory_line(payload: dict[str, Any]) -> str:
    return (
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        + "\n"
    )


def _work_id_set_sha256(work_ids: list[int]) -> str:
    unique = sorted({int(work_id) for work_id in work_ids})
    payload = "".join(f"{work_id}\n" for work_id in unique).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _is_formal_memres_attenbond_product_config(
    cfg: dict[str, Any],
) -> bool:
    formal_cfg = dict(cfg.get("formal", {}) or {})
    schema = str(formal_cfg.get("schema", "") or "").lower()
    model_name = str(formal_cfg.get("model_name", "") or "").lower()
    return (
        schema.startswith("zympro_memres_attenbond")
        or model_name == "zympro-memres-attenbond"
        or schema.startswith("zympro_corrector_energyprofile_v3_product")
        or schema.startswith("zympro_corrector_joint_e2e_v4_product")
        or (
            model_name == ENERGYPROFILE_V3_MODEL_NAME.lower()
            and str(
                formal_cfg.get("implementation_namespace", "") or ""
            ).lower()
            in {
                ENERGYPROFILE_V3_IMPLEMENTATION_NAMESPACE,
                JOINT_E2E_V4_IMPLEMENTATION_NAMESPACE,
            }
        )
    )


def _is_formal_staticzer_v2_product_config(
    cfg: dict[str, Any],
) -> bool:
    formal_cfg = dict(cfg.get("formal", {}) or {})
    return str(formal_cfg.get("schema", "") or "") in {
        STATICZER_V2_PRODUCT_SCHEMA,
        STATICZER_V2_PRODUCT_LOCKED_SCHEMA,
    }


def _is_formal_energyprofile_v3_product_config(
    cfg: dict[str, Any],
) -> bool:
    formal_cfg = dict(cfg.get("formal", {}) or {})
    schema = str(formal_cfg.get("schema", "") or "").lower()
    namespace = str(
        formal_cfg.get("implementation_namespace", "") or ""
    ).lower()
    return (
        schema.startswith("zympro_corrector_energyprofile_v3_product")
        or namespace == ENERGYPROFILE_V3_IMPLEMENTATION_NAMESPACE
    )


def _is_formal_joint_e2e_v4_product_config(
    cfg: dict[str, Any],
) -> bool:
    formal_cfg = dict(cfg.get("formal", {}) or {})
    schema = str(formal_cfg.get("schema", "") or "").lower()
    namespace = str(
        formal_cfg.get("implementation_namespace", "") or ""
    ).lower()
    return (
        schema.startswith("zympro_corrector_joint_e2e_v4_product")
        or namespace == JOINT_E2E_V4_IMPLEMENTATION_NAMESPACE
    )


def _staticzer_v2_contract_mismatches(
    actual: Any,
) -> dict[str, dict[str, Any]]:
    mapping = dict(actual or {}) if isinstance(actual, dict) else {}
    return {
        key: {"expected": expected, "actual": mapping.get(key)}
        for key, expected in STATICZER_V2_REACTION_CACHE_CONTRACT.items()
        if mapping.get(key) != expected
    }


def _legacy_bond_forward_contract_matches(
    value: Any,
    *,
    static_reaction_latent: bool,
) -> bool:
    """Keep static and legacy cache accounting mutually exclusive."""

    if static_reaction_latent:
        return value is None
    try:
        return int(value) == 1
    except (TypeError, ValueError):
        return False


def validate_staticzer_v2_product_config(
    cfg: dict[str, Any],
) -> dict[str, Any] | None:
    """Validate the immutable downstream-transfer and evaluation contract.

    The checked-in Product YAML is intentionally an unmaterialized recipe.
    Only the Product-specific preparation helper may bind it to the actual
    validation-selected TS checkpoint and freshly generated cache.  Calling
    the trainer on that recipe therefore fails here, before distributed setup
    or dataset construction.
    """

    if not _is_formal_staticzer_v2_product_config(cfg):
        return None
    formal_cfg = dict(cfg.get("formal", {}) or {})
    artifact_cfg = dict(formal_cfg.get("artifact_contract", {}) or {})
    model_cfg = dict(cfg.get("model", {}) or {})
    product_cfg = dict(cfg.get("product", {}) or {})
    train_cfg = dict(cfg.get("train", {}) or {})
    schema = str(formal_cfg.get("schema", "") or "")
    locked = schema == STATICZER_V2_PRODUCT_LOCKED_SCHEMA

    failures: list[str] = []
    if formal_cfg.get("materialization_status") != "complete":
        failures.append(
            "formal.materialization_status must be complete (run the "
            "staticzer-v2 Product preparation helper first)"
        )
    if formal_cfg.get("model_name") != "ZymPro-memres-attenbond":
        failures.append("formal.model_name must be ZymPro-memres-attenbond")
    if formal_cfg.get("implementation_namespace") != "staticzer-v2-20260728":
        failures.append(
            "formal.implementation_namespace must be staticzer-v2-20260728"
        )

    expected_model_values = {
        "cross_pair_init_mode": "distance_rbf_plus_axial_residual",
        "use_static_reaction_latent": True,
        "use_one_shot_bond_attention": False,
        "use_static_bond_guidance": False,
        "use_reaction_mode_diffusion": False,
        "ts_geometry_process": "ddpm",
        "predict_type": "x0_residual",
        "strict_frozen_prefix_load": True,
        "freeze_shared_encoder": True,
        "freeze_ts_branch": True,
        "load_product_bond_require_complete_prefix_load": True,
    }
    for key, expected in expected_model_values.items():
        if model_cfg.get(key) != expected:
            failures.append(
                f"model.{key} must be {expected!r}, got {model_cfg.get(key)!r}"
            )
    if bool(model_cfg.get("use_product_bond_diffusion", False)):
        failures.append("model.use_product_bond_diffusion must be false")
    if model_cfg.get("load_additional_frozen_prefixes_from"):
        failures.append(
            "model.load_additional_frozen_prefixes_from must be empty"
        )

    for key in (
        "load_frozen_prefixes",
        "freeze_parameter_prefixes",
        "freeze_hash_prefixes",
    ):
        raw = model_cfg.get(key, ())
        values = (
            tuple(part.strip() for part in str(raw).split(",") if part.strip())
            if isinstance(raw, str)
            else tuple(str(value) for value in (raw or ()))
        )
        if values != STATICZER_V2_FROZEN_PREFIXES:
            failures.append(
                f"model.{key} must exactly preserve "
                f"{list(STATICZER_V2_FROZEN_PREFIXES)}, got {list(values)}"
            )
    frozen_eval = tuple(
        str(value) for value in train_cfg.get("frozen_eval_module_prefixes", ())
    )
    if frozen_eval != STATICZER_V2_FROZEN_EVAL_MODULE_PREFIXES:
        failures.append(
            "train.frozen_eval_module_prefixes must exactly preserve "
            f"{list(STATICZER_V2_FROZEN_EVAL_MODULE_PREFIXES)}"
        )

    required_sha_fields = {
        "formal.artifact_contract.ts_selection_artifact_sha256": (
            artifact_cfg.get("ts_selection_artifact_sha256")
        ),
        "formal.artifact_contract.ts_run_identity_sha256": artifact_cfg.get(
            "ts_run_identity_sha256"
        ),
        "formal.artifact_contract.ts_source_manifest_sha256": (
            artifact_cfg.get("ts_source_manifest_sha256")
        ),
        "formal.artifact_contract.ts_config_sha256": artifact_cfg.get(
            "ts_config_sha256"
        ),
        "formal.artifact_contract.ts_checkpoint_sha256": artifact_cfg.get(
            "ts_checkpoint_sha256"
        ),
        "formal.artifact_contract.cache_manifest_sha256": artifact_cfg.get(
            "cache_manifest_sha256"
        ),
        "formal.artifact_contract.cache_tree_sha256": artifact_cfg.get(
            "cache_tree_sha256"
        ),
        "formal.artifact_contract.cache_generator_config_sha256": (
            artifact_cfg.get("cache_generator_config_sha256")
        ),
        "formal.artifact_contract.coverage_validation_sha256": (
            artifact_cfg.get("coverage_validation_sha256")
        ),
        "formal.artifact_contract.split_indices_sha256": artifact_cfg.get(
            "split_indices_sha256"
        ),
        "formal.artifact_contract.product_initializer_sha256": (
            artifact_cfg.get("product_initializer_sha256")
        ),
        "formal.artifact_contract.shared_frozen_prefix_sha256": artifact_cfg.get(
            "shared_frozen_prefix_sha256"
        ),
        "model.load_frozen_prefix_expected_sha256": model_cfg.get(
            "load_frozen_prefix_expected_sha256"
        ),
        "model.load_frozen_prefix_from_sha256": model_cfg.get(
            "load_frozen_prefix_from_sha256"
        ),
        "product.ts_guide_checkpoint_sha256": product_cfg.get(
            "ts_guide_checkpoint_sha256"
        ),
    }
    for key, value in required_sha_fields.items():
        if re.fullmatch(r"[0-9a-f]{64}", str(value or "").lower()) is None:
            failures.append(f"{key} must be a materialized SHA256")
    ts_sha = str(artifact_cfg.get("ts_checkpoint_sha256", "")).lower()
    for key in (
        "load_frozen_prefix_expected_sha256",
        "load_frozen_prefix_from_sha256",
    ):
        if str(model_cfg.get(key, "")).lower() != ts_sha:
            failures.append(f"model.{key} must equal the TS artifact SHA256")
    if str(product_cfg.get("ts_guide_checkpoint_sha256", "")).lower() != ts_sha:
        failures.append(
            "product.ts_guide_checkpoint_sha256 must equal the TS artifact SHA256"
        )
    product_source_sha = str(
        formal_cfg.get(
            "product_checkpoint_sha256",
            formal_cfg.get("product_initializer_sha256", ""),
        )
        or ""
    ).lower()
    if str(model_cfg.get("load_product_bond_expected_sha256", "")).lower() != (
        product_source_sha
    ):
        failures.append(
            "model.load_product_bond_expected_sha256 must equal the declared "
            "Product checkpoint/initializer SHA256"
        )
    if locked:
        locked_sha = str(
            artifact_cfg.get("product_checkpoint_sha256", "") or ""
        ).lower()
        if (
            re.fullmatch(r"[0-9a-f]{64}", locked_sha) is None
            or locked_sha != product_source_sha
        ):
            failures.append(
                "locked Product artifact contract must contain the selected "
                "Product checkpoint SHA256"
            )
        for key in (
            "product_selection_artifact_sha256",
            "product_run_identity_sha256",
            "product_source_manifest_sha256",
            "product_config_sha256",
        ):
            if re.fullmatch(
                r"[0-9a-f]{64}",
                str(artifact_cfg.get(key, "") or "").lower(),
            ) is None:
                failures.append(
                    f"locked Product artifact contract lacks {key}"
                )
    elif str(artifact_cfg.get("product_initializer_sha256", "")).lower() != (
        product_source_sha
    ):
        failures.append(
            "Product initializer declaration must match the artifact contract"
        )

    if str(product_cfg.get("ts_guide_source", "")).lower() != "cache":
        failures.append("product.ts_guide_source must be cache")
    if not bool(product_cfg.get("ts_guide_cache_required", False)):
        failures.append("product.ts_guide_cache_required must be true")
    if float(product_cfg.get("ts_guide_oracle_prob", -1.0)) != 0.0:
        failures.append("product.ts_guide_oracle_prob must be 0")
    if bool(train_cfg.get("auto_resume", False)):
        failures.append("train.auto_resume must be false")
    if not bool(train_cfg.get("forbid_resume", False)):
        failures.append("train.forbid_resume must be true")
    if str(train_cfg.get("early_stop_metric", "")) != (
        "val/product_smiles_token_acc"
    ):
        failures.append(
            "train.early_stop_metric must be val/product_smiles_token_acc"
        )
    if str(train_cfg.get("early_stop_mode", "")).lower() != "max":
        failures.append("train.early_stop_mode must be max")

    if locked:
        if formal_cfg.get("evaluation_policy") != "locked_best_test_once":
            failures.append(
                "locked Product evaluation_policy must be locked_best_test_once"
            )
        if str(train_cfg.get("eval_only_split", "")).lower() != "test":
            failures.append("locked Product train.eval_only_split must be test")
        decode_expectations = {
            "smiles_decode_beam_size": 5,
            "smiles_decode_topk": 5,
            "smiles_decode_finished_beam_size": 5,
            "smiles_decode_max_examples": 0,
            "smiles_final_decode_max_examples": 0,
        }
        for key, expected in decode_expectations.items():
            if int(product_cfg.get(key, -1)) != expected:
                failures.append(
                    f"locked Product product.{key} must be {expected}"
                )
        if not bool(product_cfg.get("decode_eval", False)):
            failures.append("locked Product product.decode_eval must be true")
        if bool(product_cfg.get("smiles_decode_dump_overwrite", True)):
            failures.append(
                "locked Product prediction dump overwrite must be false"
            )
    else:
        if (
            formal_cfg.get("evaluation_policy")
            != "validation_only_no_test_iteration"
        ):
            failures.append(
                "Product training evaluation_policy must be "
                "validation_only_no_test_iteration"
            )
        if str(train_cfg.get("final_eval_split", "val")).lower() != "val":
            failures.append("Product training final_eval_split must be val")
        if train_cfg.get("eval_only_split") not in (None, "", "val"):
            failures.append("Product training must not set a test eval_only_split")
        if bool(product_cfg.get("decode_eval", False)):
            failures.append(
                "Product training decode_eval must be false; test decoding is locked"
            )

    if failures:
        raise RuntimeError(
            "invalid staticzer-v2 Product config:\n- "
            + "\n- ".join(failures)
        )
    return {
        "schema": schema,
        "locked_test": locked,
        "ts_checkpoint_sha256": ts_sha,
        "cache_manifest_sha256": str(
            artifact_cfg["cache_manifest_sha256"]
        ).lower(),
        "cache_tree_sha256": str(artifact_cfg["cache_tree_sha256"]).lower(),
        "shared_frozen_prefix_sha256": str(
            artifact_cfg["shared_frozen_prefix_sha256"]
        ).lower(),
    }


def _prefix_tuple(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        return tuple(part.strip() for part in value.split(",") if part.strip())
    return tuple(str(item) for item in (value or ()))


def validate_energyprofile_v3_product_config(
    cfg: dict[str, Any],
) -> dict[str, Any] | None:
    """Fail closed unless Product is fully bound to the completed v3 TS/cache.

    The checked-in energyprofile-v3 Product file is a preparation recipe, not
    a runnable training config.  Real cache manifest, coverage, inventory-tree,
    and generator-config digests are unavailable until cache completion, so a
    pending recipe must be rejected before DDP or dataset construction.
    """

    if not _is_formal_energyprofile_v3_product_config(cfg):
        return None
    formal_cfg = dict(cfg.get("formal", {}) or {})
    artifact_cfg = dict(formal_cfg.get("artifact_contract", {}) or {})
    model_cfg = dict(cfg.get("model", {}) or {})
    product_cfg = dict(cfg.get("product", {}) or {})
    train_cfg = dict(cfg.get("train", {}) or {})
    data_cfg = dict(cfg.get("data", {}) or {})
    sampling_cfg = dict(formal_cfg.get("cache_sampling_contract", {}) or {})
    schema = str(formal_cfg.get("schema", "") or "")
    locked = schema == ENERGYPROFILE_V3_PRODUCT_LOCKED_SCHEMA

    failures: list[str] = []
    exact_formal = {
        "schema": (
            ENERGYPROFILE_V3_PRODUCT_LOCKED_SCHEMA
            if locked
            else ENERGYPROFILE_V3_PRODUCT_SCHEMA
        ),
        "model_name": ENERGYPROFILE_V3_MODEL_NAME,
        "implementation_namespace": ENERGYPROFILE_V3_IMPLEMENTATION_NAMESPACE,
        "materialization_status": "complete",
        "evaluation_policy": (
            "locked_best_test_once"
            if locked
            else "validation_only_no_test_iteration"
        ),
        "checkpoint_policy": (
            "locked_validation_selected_product_checkpoint"
            if locked
            else "validation_product_smiles_token_acc_only"
        ),
        "cache_config_schema": ENERGYPROFILE_V3_CACHE_CONFIG_SCHEMA,
        "cache_coverage_policy": "exact_complete_work_id_set",
        "expected_assigned_work_ids": (
            ENERGYPROFILE_V3_EXPECTED_ASSIGNED_WORK_IDS
        ),
        "ts_checkpoint_step": ENERGYPROFILE_V3_EXPECTED_TS_STEP,
        "energy_supervised_not_energy_conditioned": True,
    }
    for key, expected in exact_formal.items():
        if formal_cfg.get(key) != expected:
            failures.append(
                f"formal.{key} must be {expected!r}, got "
                f"{formal_cfg.get(key)!r}"
            )
    if int(cfg.get("seed", -1)) != ENERGYPROFILE_V3_EXPECTED_CACHE_SEED:
        failures.append(
            f"seed must be {ENERGYPROFILE_V3_EXPECTED_CACHE_SEED}"
        )

    exact_artifacts = {
        "ts_selection_artifact_sha256": (
            ENERGYPROFILE_V3_EXPECTED_TS_SELECTION_SHA256
        ),
        "ts_run_identity_sha256": (
            ENERGYPROFILE_V3_EXPECTED_TS_RUN_IDENTITY_SHA256
        ),
        "ts_source_manifest_sha256": (
            ENERGYPROFILE_V3_EXPECTED_TS_SOURCE_MANIFEST_SHA256
        ),
        "ts_config_sha256": ENERGYPROFILE_V3_EXPECTED_TS_CONFIG_SHA256,
        "ts_checkpoint_sha256": (
            ENERGYPROFILE_V3_EXPECTED_TS_CHECKPOINT_SHA256
        ),
    }
    for key, expected in exact_artifacts.items():
        actual = str(artifact_cfg.get(key, "") or "").lower()
        if actual != expected:
            failures.append(
                f"formal.artifact_contract.{key} must equal the completed "
                f"energyprofile-v3 artifact SHA256"
            )
    for key in (
        "shared_frozen_prefix_sha256",
        "cache_generator_config_sha256",
        "cache_manifest_sha256",
        "coverage_validation_sha256",
        "cache_tree_sha256",
        "split_indices_sha256",
        "product_initializer_sha256",
    ):
        if re.fullmatch(
            r"[0-9a-f]{64}", str(artifact_cfg.get(key, "") or "").lower()
        ) is None:
            failures.append(
                f"formal.artifact_contract.{key} must be a materialized SHA256"
            )

    exact_model = {
        "cross_pair_init_mode": "distance_rbf_plus_axial_residual",
        "use_static_reaction_latent": True,
        "use_one_shot_bond_attention": False,
        "use_static_bond_guidance": False,
        "use_reaction_mode_diffusion": False,
        "use_path_barrier_corrector": True,
        "path_corrector_energy_profile_supervision": True,
        "path_corrector_energy_auxiliary_only": True,
        "ts_geometry_process": "ddpm",
        "predict_type": "x0_residual",
        "strict_frozen_prefix_load": True,
        "freeze_shared_encoder": True,
        "freeze_ts_branch": True,
        "load_product_bond_require_complete_prefix_load": True,
    }
    for key, expected in exact_model.items():
        if model_cfg.get(key) != expected:
            failures.append(
                f"model.{key} must be {expected!r}, got {model_cfg.get(key)!r}"
            )
    if bool(model_cfg.get("use_product_bond_diffusion", False)):
        failures.append("model.use_product_bond_diffusion must be false")
    if model_cfg.get("load_additional_frozen_prefixes_from"):
        failures.append(
            "model.load_additional_frozen_prefixes_from must be empty"
        )
    if bool(model_cfg.get("path_corrector_energy_conditioning", False)):
        failures.append(
            "model.path_corrector_energy_conditioning must be false"
        )
    for key in (
        "load_frozen_prefixes",
        "freeze_parameter_prefixes",
        "freeze_hash_prefixes",
    ):
        values = _prefix_tuple(model_cfg.get(key))
        if values != ENERGYPROFILE_V3_FROZEN_PREFIXES:
            failures.append(
                f"model.{key} must exactly preserve "
                f"{list(ENERGYPROFILE_V3_FROZEN_PREFIXES)}, got {list(values)}"
            )
    if _prefix_tuple(train_cfg.get("frozen_eval_module_prefixes")) != (
        ENERGYPROFILE_V3_FROZEN_EVAL_MODULE_PREFIXES
    ):
        failures.append(
            "train.frozen_eval_module_prefixes must preserve all six v3 "
            "shared/Corrector modules"
        )

    ts_sha = ENERGYPROFILE_V3_EXPECTED_TS_CHECKPOINT_SHA256
    for key in (
        "load_frozen_prefix_expected_sha256",
        "load_frozen_prefix_from_sha256",
    ):
        if str(model_cfg.get(key, "") or "").lower() != ts_sha:
            failures.append(f"model.{key} must equal the v3 TS checkpoint SHA256")
    if str(product_cfg.get("ts_guide_checkpoint_sha256", "") or "").lower() != ts_sha:
        failures.append(
            "product.ts_guide_checkpoint_sha256 must equal the v3 TS checkpoint SHA256"
        )
    product_source_sha = str(
        artifact_cfg.get(
            "product_checkpoint_sha256"
            if locked
            else "product_initializer_sha256",
            "",
        )
        or ""
    ).lower()
    if str(model_cfg.get("load_product_bond_expected_sha256", "") or "").lower() != product_source_sha:
        failures.append(
            "model.load_product_bond_expected_sha256 must equal the selected "
            "Product checkpoint SHA256"
            if locked
            else "model.load_product_bond_expected_sha256 must equal the Product "
            "initializer artifact SHA256"
        )
    if locked:
        for key in (
            "product_checkpoint_sha256",
            "product_selection_artifact_sha256",
            "product_run_identity_sha256",
            "product_source_manifest_sha256",
            "product_config_sha256",
        ):
            if re.fullmatch(
                r"[0-9a-f]{64}",
                str(artifact_cfg.get(key, "") or "").lower(),
            ) is None:
                failures.append(
                    f"formal.artifact_contract.{key} must be a materialized SHA256"
                )
        if str(formal_cfg.get("product_checkpoint_sha256", "") or "").lower() != product_source_sha:
            failures.append(
                "formal.product_checkpoint_sha256 must equal the selected Product checkpoint"
            )
        if str(formal_cfg.get("product_selection_artifact_sha256", "") or "").lower() != str(
            artifact_cfg.get("product_selection_artifact_sha256", "") or ""
        ).lower():
            failures.append(
                "formal.product_selection_artifact_sha256 must match the artifact contract"
            )

    exact_sampling = {
        "sampler": "ddim",
        "geometry_nfe_per_candidate": 25,
        "num_candidates": 4,
        "selector": "geometry",
        "distance_projection": "none",
        "seed": ENERGYPROFILE_V3_EXPECTED_CACHE_SEED,
        "product_free_condition": "explicit_enzyme_reactant_whitelist",
        "bond_forward_count_per_candidate": None,
        "bond_diffusion_nfe": 0,
    }
    for key, expected in exact_sampling.items():
        if sampling_cfg.get(key) != expected:
            failures.append(
                f"formal.cache_sampling_contract.{key} must be {expected!r}"
            )
    if _staticzer_v2_contract_mismatches(
        sampling_cfg.get("static_reaction_latent")
    ):
        failures.append(
            "formal.cache_sampling_contract.static_reaction_latent must prove "
            "one E+R forward shared across candidates/steps"
        )

    if str(product_cfg.get("ts_guide_source", "") or "").lower() != "cache":
        failures.append("product.ts_guide_source must be cache")
    if not bool(product_cfg.get("ts_guide_cache_required", False)):
        failures.append("product.ts_guide_cache_required must be true")
    if float(product_cfg.get("ts_guide_oracle_prob", -1.0)) != 0.0:
        failures.append("product.ts_guide_oracle_prob must be 0")
    product_cache_dir = str(product_cfg.get("ts_guide_cache_dir", "") or "")
    data_cache_dir = str(data_cfg.get("ts_guidance_cache_dir", "") or "")
    if not product_cache_dir or Path(product_cache_dir).expanduser().resolve() != Path(
        data_cache_dir
    ).expanduser().resolve():
        failures.append(
            "Product/data TS-guidance cache directories must be identical and non-empty"
        )
    if not bool(data_cfg.get("ts_guidance_cache_required", False)):
        failures.append("data.ts_guidance_cache_required must be true")

    if bool(train_cfg.get("auto_resume", False)):
        failures.append("train.auto_resume must be false")
    if not bool(train_cfg.get("forbid_resume", False)):
        failures.append("train.forbid_resume must be true")
    if str(train_cfg.get("early_stop_metric", "")) != "val/product_smiles_token_acc":
        failures.append(
            "train.early_stop_metric must be val/product_smiles_token_acc"
        )
    if str(train_cfg.get("early_stop_mode", "")).lower() != "max":
        failures.append("train.early_stop_mode must be max")
    if locked:
        if str(train_cfg.get("final_eval_split", "")).lower() != "test":
            failures.append("locked Product train.final_eval_split must be test")
        if str(train_cfg.get("eval_only_split", "")).lower() != "test":
            failures.append("locked Product train.eval_only_split must be test")
        if bool(train_cfg.get("eval_extra_datasets", True)):
            failures.append(
                "locked Product train.eval_extra_datasets must be false"
            )
        if int(train_cfg.get("num_workers", -1)) != 0:
            failures.append("locked Product train.num_workers must be 0")
        decode_expectations = {
            "smiles_decode_beam_size": 5,
            "smiles_decode_topk": 5,
            "smiles_decode_finished_beam_size": 5,
            "smiles_decode_max_examples": 0,
            "smiles_final_decode_max_examples": 0,
            "smiles_decode_dump_max_examples": 12857,
        }
        for key, expected in decode_expectations.items():
            if int(product_cfg.get(key, -1)) != expected:
                failures.append(
                    f"locked Product product.{key} must be {expected}"
                )
        if not bool(product_cfg.get("decode_eval", False)):
            failures.append("locked Product product.decode_eval must be true")
        if bool(product_cfg.get("smiles_decode_dump_overwrite", True)):
            failures.append(
                "locked Product prediction dump overwrite must be false"
            )
    else:
        if str(train_cfg.get("final_eval_split", "val")).lower() != "val":
            failures.append("train.final_eval_split must be val")
        if train_cfg.get("eval_only_split") not in (None, "", "val"):
            failures.append("Product training must not set a test eval_only_split")
        if bool(product_cfg.get("decode_eval", False)):
            failures.append(
                "Product training decode_eval must be false; test decoding is locked later"
            )

    if failures:
        raise RuntimeError(
            "invalid energyprofile-v3 Product config:\n- "
            + "\n- ".join(failures)
        )
    return {
        "schema": schema,
        "locked_test": locked,
        "ts_checkpoint_sha256": ts_sha,
        "cache_manifest_sha256": str(
            artifact_cfg["cache_manifest_sha256"]
        ).lower(),
        "cache_tree_sha256": str(artifact_cfg["cache_tree_sha256"]).lower(),
        "shared_frozen_prefix_sha256": str(
            artifact_cfg["shared_frozen_prefix_sha256"]
        ).lower(),
    }


def _joint_v4_has_test_provenance(value: Any) -> bool:
    """Reject test-derived checkpoint-selection metadata recursively."""

    if isinstance(value, dict):
        for key, item in value.items():
            normalized = str(key).strip().lower()
            if normalized == "split" and str(item).strip().lower() == "test":
                return True
            if normalized == "test_used_for_selection":
                if item is not False:
                    return True
                continue
            if normalized.startswith("test/") or normalized.startswith("test_"):
                return True
            if _joint_v4_has_test_provenance(item):
                return True
    elif isinstance(value, (list, tuple)):
        return any(_joint_v4_has_test_provenance(item) for item in value)
    return False


def validate_joint_e2e_v4_product_config(
    cfg: dict[str, Any],
) -> dict[str, Any] | None:
    """Validate a Product run dynamically bound to the joint-e2e-v4 TS winner.

    Unlike the historical energyprofile-v3 validator, no checkpoint digest or
    step is compiled into the source.  The immutable validation-selection
    artifact is the authority; its checkpoint, TS config, and frozen pipeline
    manifest are rehashed and cross-checked before Product data construction.
    """

    if not _is_formal_joint_e2e_v4_product_config(cfg):
        return None
    formal_cfg = dict(cfg.get("formal", {}) or {})
    artifact_cfg = dict(formal_cfg.get("artifact_contract", {}) or {})
    model_cfg = dict(cfg.get("model", {}) or {})
    product_cfg = dict(cfg.get("product", {}) or {})
    train_cfg = dict(cfg.get("train", {}) or {})
    data_cfg = dict(cfg.get("data", {}) or {})
    sampling_cfg = dict(formal_cfg.get("cache_sampling_contract", {}) or {})
    schema = str(formal_cfg.get("schema", "") or "")
    locked = schema == JOINT_E2E_V4_PRODUCT_LOCKED_SCHEMA
    expected_schema = (
        JOINT_E2E_V4_PRODUCT_LOCKED_SCHEMA
        if locked
        else JOINT_E2E_V4_PRODUCT_SCHEMA
    )

    failures: list[str] = []
    expected_formal = {
        "schema": expected_schema,
        "model_name": ENERGYPROFILE_V3_MODEL_NAME,
        "implementation_namespace": JOINT_E2E_V4_IMPLEMENTATION_NAMESPACE,
        "materialization_status": "complete",
        "evaluation_policy": (
            "locked_best_test_once"
            if locked
            else "validation_only_no_test_iteration"
        ),
        "checkpoint_policy": (
            "locked_validation_selected_product_checkpoint"
            if locked
            else "validation_product_smiles_token_acc_only"
        ),
        "cache_config_schema": JOINT_E2E_V4_CACHE_CONFIG_SCHEMA,
        "cache_coverage_policy": "exact_complete_work_id_set",
        "expected_assigned_work_ids": JOINT_E2E_V4_EXPECTED_ASSIGNED_WORK_IDS,
        "energy_supervised_not_energy_conditioned": True,
    }
    for key, expected in expected_formal.items():
        if formal_cfg.get(key) != expected:
            failures.append(
                f"formal.{key} must be {expected!r}, got {formal_cfg.get(key)!r}"
            )
    if int(cfg.get("seed", -1)) != JOINT_E2E_V4_EXPECTED_CACHE_SEED:
        failures.append(
            f"seed must be {JOINT_E2E_V4_EXPECTED_CACHE_SEED}"
        )
    try:
        ts_step = int(formal_cfg.get("ts_checkpoint_step", -1))
    except (TypeError, ValueError):
        ts_step = -1
    if ts_step <= 0:
        failures.append("formal.ts_checkpoint_step must be positive")

    required_artifact_hashes = (
        "pipeline_manifest_sha256",
        "ts_selection_artifact_sha256",
        "ts_run_identity_sha256",
        "ts_source_manifest_sha256",
        "ts_config_sha256",
        "ts_checkpoint_sha256",
        "shared_frozen_prefix_sha256",
        "cache_generator_config_sha256",
        "cache_manifest_sha256",
        "coverage_validation_sha256",
        "cache_tree_sha256",
        "split_indices_sha256",
        "product_checkpoint_sha256" if locked else "product_initializer_sha256",
    )
    for key in required_artifact_hashes:
        if re.fullmatch(
            r"[0-9a-f]{64}", str(artifact_cfg.get(key, "") or "").lower()
        ) is None:
            failures.append(f"formal.artifact_contract.{key} must be a SHA256")

    exact_model = {
        "cross_pair_init_mode": "distance_rbf_plus_axial_residual",
        "use_static_reaction_latent": True,
        "use_one_shot_bond_attention": False,
        "use_static_bond_guidance": False,
        "use_reaction_mode_diffusion": False,
        "use_path_barrier_corrector": True,
        "path_corrector_energy_profile_supervision": True,
        "path_corrector_energy_auxiliary_only": True,
        "ts_geometry_process": "ddpm",
        "predict_type": "x0_residual",
        "strict_frozen_prefix_load": True,
        "freeze_shared_encoder": True,
        "freeze_ts_branch": True,
        "load_product_bond_require_complete_prefix_load": True,
    }
    for key, expected in exact_model.items():
        if model_cfg.get(key) != expected:
            failures.append(
                f"model.{key} must be {expected!r}, got {model_cfg.get(key)!r}"
            )
    if bool(model_cfg.get("path_corrector_energy_conditioning", False)):
        failures.append("model.path_corrector_energy_conditioning must be false")
    if bool(model_cfg.get("use_product_bond_diffusion", False)):
        failures.append("model.use_product_bond_diffusion must be false")
    if model_cfg.get("load_additional_frozen_prefixes_from"):
        failures.append("model.load_additional_frozen_prefixes_from must be empty")
    for key in (
        "load_frozen_prefixes",
        "freeze_parameter_prefixes",
        "freeze_hash_prefixes",
    ):
        if _prefix_tuple(model_cfg.get(key)) != JOINT_E2E_V4_FROZEN_PREFIXES:
            failures.append(
                f"model.{key} must preserve {list(JOINT_E2E_V4_FROZEN_PREFIXES)}"
            )
    if _prefix_tuple(train_cfg.get("frozen_eval_module_prefixes")) != (
        JOINT_E2E_V4_FROZEN_EVAL_MODULE_PREFIXES
    ):
        failures.append(
            "train.frozen_eval_module_prefixes must preserve all joint-v4 TS modules"
        )

    ts_sha = str(artifact_cfg.get("ts_checkpoint_sha256", "") or "").lower()
    for key in (
        "load_frozen_prefix_expected_sha256",
        "load_frozen_prefix_from_sha256",
    ):
        if str(model_cfg.get(key, "") or "").lower() != ts_sha:
            failures.append(f"model.{key} must equal the selected TS SHA256")
    if str(product_cfg.get("ts_guide_checkpoint_sha256", "") or "").lower() != ts_sha:
        failures.append(
            "product.ts_guide_checkpoint_sha256 must equal the selected TS SHA256"
        )
    product_source_sha = str(
        artifact_cfg.get(
            "product_checkpoint_sha256"
            if locked
            else "product_initializer_sha256",
            "",
        )
        or ""
    ).lower()
    if str(
        model_cfg.get("load_product_bond_expected_sha256", "") or ""
    ).lower() != product_source_sha:
        failures.append(
            "model.load_product_bond_expected_sha256 must equal the selected "
            "Product checkpoint SHA256"
            if locked
            else "model.load_product_bond_expected_sha256 must equal the Product "
            "initializer SHA256"
        )
    product_source_raw = model_cfg.get("load_product_bond_from")
    if not product_source_raw:
        failures.append("model.load_product_bond_from must be bound")
    if locked:
        for key in (
            "product_checkpoint_sha256",
            "product_selection_artifact_sha256",
            "product_run_identity_sha256",
            "product_source_manifest_sha256",
            "product_config_sha256",
        ):
            if re.fullmatch(
                r"[0-9a-f]{64}",
                str(artifact_cfg.get(key, "") or "").lower(),
            ) is None:
                failures.append(
                    f"formal.artifact_contract.{key} must be a SHA256"
                )
        if str(
            formal_cfg.get("product_checkpoint_sha256", "") or ""
        ).lower() != product_source_sha:
            failures.append(
                "formal.product_checkpoint_sha256 must equal the selected "
                "Product checkpoint SHA256"
            )
        if str(
            formal_cfg.get("product_selection_artifact_sha256", "") or ""
        ).lower() != str(
            artifact_cfg.get("product_selection_artifact_sha256", "") or ""
        ).lower():
            failures.append(
                "formal.product_selection_artifact_sha256 must match the "
                "artifact contract"
            )
        if str(
            formal_cfg.get("product_checkpoint_selection", "") or ""
        ) != "validation_product_smiles_token_acc_only":
            failures.append(
                "formal.product_checkpoint_selection must be validation-only"
            )

    exact_sampling = {
        "sampler": "ddim",
        "geometry_nfe_per_candidate": 25,
        "num_candidates": 4,
        "selector": "geometry",
        "distance_projection": "none",
        "seed": JOINT_E2E_V4_EXPECTED_CACHE_SEED,
        "product_free_condition": "explicit_enzyme_reactant_whitelist",
        "bond_forward_count_per_candidate": None,
        "bond_diffusion_nfe": 0,
    }
    for key, expected in exact_sampling.items():
        if sampling_cfg.get(key) != expected:
            failures.append(
                f"formal.cache_sampling_contract.{key} must be {expected!r}"
            )
    if _staticzer_v2_contract_mismatches(
        sampling_cfg.get("static_reaction_latent")
    ):
        failures.append(
            "formal.cache_sampling_contract.static_reaction_latent is invalid"
        )
    if str(product_cfg.get("ts_guide_source", "") or "").lower() != "cache":
        failures.append("product.ts_guide_source must be cache")
    if not bool(product_cfg.get("ts_guide_cache_required", False)):
        failures.append("product.ts_guide_cache_required must be true")
    if float(product_cfg.get("ts_guide_oracle_prob", -1.0)) != 0.0:
        failures.append("product.ts_guide_oracle_prob must be 0")
    product_cache = str(product_cfg.get("ts_guide_cache_dir", "") or "")
    data_cache = str(data_cfg.get("ts_guidance_cache_dir", "") or "")
    if not product_cache or Path(product_cache).expanduser().resolve() != Path(
        data_cache
    ).expanduser().resolve():
        failures.append("Product/data cache directories must be identical")
    if not bool(data_cfg.get("ts_guidance_cache_required", False)):
        failures.append("data.ts_guidance_cache_required must be true")
    if bool(train_cfg.get("auto_resume", False)) or not bool(
        train_cfg.get("forbid_resume", False)
    ):
        failures.append("Product must disable auto-resume and forbid resume")
    if str(train_cfg.get("early_stop_metric", "")) != "val/product_smiles_token_acc":
        failures.append(
            "train.early_stop_metric must be val/product_smiles_token_acc"
        )
    if str(train_cfg.get("early_stop_mode", "")).lower() != "max":
        failures.append("train.early_stop_mode must be max")
    if locked:
        locked_expectations = {
            "eval_only_split": "test",
            "final_eval_split": "test",
            "num_workers": 0,
        }
        for key, expected in locked_expectations.items():
            if train_cfg.get(key) != expected:
                failures.append(f"locked train.{key} must be {expected!r}")
        if bool(train_cfg.get("eval_extra_datasets", True)):
            failures.append("locked train.eval_extra_datasets must be false")
        for key, expected in {
            "smiles_decode_beam_size": 5,
            "smiles_decode_topk": 5,
            "smiles_decode_finished_beam_size": 5,
            "smiles_decode_max_examples": 0,
            "smiles_final_decode_max_examples": 0,
            "smiles_decode_dump_max_examples": 12857,
        }.items():
            if int(product_cfg.get(key, -1)) != expected:
                failures.append(f"locked product.{key} must be {expected}")
        if not bool(product_cfg.get("decode_eval", False)):
            failures.append("locked product.decode_eval must be true")
        if bool(product_cfg.get("smiles_decode_dump_overwrite", True)):
            failures.append("locked prediction dump overwrite must be false")
    else:
        if str(train_cfg.get("final_eval_split", "val")).lower() != "val":
            failures.append("Product training final_eval_split must be val")
        if train_cfg.get("eval_only_split") not in (None, "", "val"):
            failures.append("Product training must not expose test")
        if bool(product_cfg.get("decode_eval", False)):
            failures.append("Product training decode_eval must be false")

    if failures:
        raise RuntimeError(
            "invalid joint-e2e-v4 Product config:\n- " + "\n- ".join(failures)
        )

    selection_path = Path(
        str(formal_cfg.get("ts_selection_artifact_path", "") or "")
    ).expanduser().resolve(strict=True)
    pipeline_manifest_path = Path(
        str(formal_cfg.get("ts_pipeline_manifest_path", "") or "")
    ).expanduser().resolve(strict=True)
    ts_config_path = Path(
        str(formal_cfg.get("ts_config_path", "") or "")
    ).expanduser().resolve(strict=True)
    checkpoint_path = Path(
        str(model_cfg.get("load_frozen_prefix_from", "") or "")
    ).expanduser().resolve(strict=True)
    product_source_path = Path(str(product_source_raw or "")).expanduser()
    if not product_source_path.is_absolute():
        raise RuntimeError(
            "joint-v4 Product initializer/checkpoint path must be absolute"
        )
    product_source_path = product_source_path.resolve(strict=True)
    actual_hashes = {
        "ts_selection_artifact_sha256": _sha256_file(selection_path),
        "pipeline_manifest_sha256": _sha256_file(pipeline_manifest_path),
        "ts_config_sha256": _sha256_file(ts_config_path),
        "ts_checkpoint_sha256": _sha256_file(checkpoint_path),
        "product_source_sha256": _sha256_file(product_source_path),
    }
    for key, actual in actual_hashes.items():
        if key == "product_source_sha256":
            if actual != product_source_sha:
                raise RuntimeError(
                    "joint-v4 Product initializer/checkpoint changed after binding"
                )
            continue
        if str(artifact_cfg.get(key, "") or "").lower() != actual:
            raise RuntimeError(f"joint-v4 artifact changed after binding: {key}")

    if locked:
        product_selection_path = Path(
            str(formal_cfg.get("product_selection_artifact_path", "") or "")
        ).expanduser()
        if not product_selection_path.is_absolute():
            raise RuntimeError(
                "joint-v4 Product selection artifact path must be absolute"
            )
        product_selection_path = product_selection_path.resolve(strict=True)
        product_selection_sha = _sha256_file(product_selection_path)
        if product_selection_sha != str(
            artifact_cfg.get("product_selection_artifact_sha256", "") or ""
        ).lower():
            raise RuntimeError(
                "joint-v4 Product selection artifact changed after binding"
            )
        product_selection_artifact = _strict_json_object(
            product_selection_path
        )
        product_selection = dict(
            product_selection_artifact.get("selection", {}) or {}
        )
        product_checkpoint_binding = dict(
            product_selection_artifact.get("checkpoint", {}) or {}
        )
        product_config_binding = dict(
            product_selection_artifact.get("config", {}) or {}
        )
        if (
            product_selection_artifact.get("schema")
            != JOINT_E2E_V4_PRODUCT_SELECTION_SCHEMA
            or product_selection_artifact.get("status") != "complete"
        ):
            raise RuntimeError(
                "joint-v4 Product selection artifact has wrong schema/status"
            )
        expected_product_selection = {
            "metric": "val/product_smiles_token_acc",
            "mode": "max",
            "split": "val",
            "test_used_for_selection": False,
            "generation_used_for_selection": False,
        }
        for key, expected in expected_product_selection.items():
            if product_selection.get(key) != expected:
                raise RuntimeError(
                    "joint-v4 Product selection is not validation-only: "
                    f"{key}"
                )
        if _joint_v4_has_test_provenance(product_selection_artifact):
            raise RuntimeError(
                "joint-v4 Product selection contains test provenance"
            )
        product_training_config_path = Path(
            str(product_config_binding.get("path", ""))
        ).expanduser()
        if not product_training_config_path.is_absolute():
            raise RuntimeError(
                "joint-v4 Product training-config binding must be absolute"
            )
        product_training_config_path = product_training_config_path.resolve(
            strict=True
        )
        product_training_config_sha = _sha256_file(
            product_training_config_path
        )
        locked_product_checks = {
            "formal.product_checkpoint_path": Path(
                str(formal_cfg.get("product_checkpoint_path", ""))
            ).expanduser().resolve(strict=True)
            == product_source_path,
            "formal.product_checkpoint_step": int(
                formal_cfg.get("product_checkpoint_step", -1)
            )
            == int(product_checkpoint_binding.get("step", -2)),
            "checkpoint.path": Path(
                str(product_checkpoint_binding.get("path", ""))
            ).expanduser().resolve(strict=True)
            == product_source_path,
            "checkpoint.sha256": str(
                product_checkpoint_binding.get("sha256", "") or ""
            ).lower()
            == product_source_sha,
            "config.sha256": str(
                product_config_binding.get("sha256", "") or ""
            ).lower()
            == str(artifact_cfg.get("product_config_sha256", "") or "").lower(),
            "config.current_sha256": product_training_config_sha
            == str(artifact_cfg.get("product_config_sha256", "") or "").lower(),
            "selection.sha256": str(
                formal_cfg.get("product_selection_artifact_sha256", "") or ""
            ).lower()
            == product_selection_sha,
            "selection.run_identity_sha256": str(
                product_selection_artifact.get("run_identity_sha256", "") or ""
            ).lower()
            == str(
                artifact_cfg.get("product_run_identity_sha256", "") or ""
            ).lower(),
            "selection.source_manifest_sha256": str(
                product_selection_artifact.get(
                    "source_manifest_sha256", ""
                )
                or ""
            ).lower()
            == str(
                artifact_cfg.get("product_source_manifest_sha256", "") or ""
            ).lower(),
            "checkpoint.shared_frozen_prefix_sha256": str(
                product_checkpoint_binding.get(
                    "shared_frozen_prefix_sha256", ""
                )
                or ""
            ).lower()
            == str(
                artifact_cfg.get("shared_frozen_prefix_sha256", "") or ""
            ).lower(),
            "model.load_product_bond_expected_step": int(
                model_cfg.get("load_product_bond_expected_step", -1)
            )
            == int(product_checkpoint_binding.get("step", -2)),
        }
        bad_product_binding = [
            key for key, passed in locked_product_checks.items() if not passed
        ]
        if bad_product_binding:
            raise RuntimeError(
                "joint-v4 Product locked-selection binding failed: "
                f"{bad_product_binding}"
            )

    selection_artifact = _strict_json_object(selection_path)
    pipeline_manifest = _strict_json_object(pipeline_manifest_path)
    selection = dict(selection_artifact.get("selection", {}) or {})
    checkpoint_binding = dict(selection_artifact.get("checkpoint", {}) or {})
    if (
        selection_artifact.get("schema") != JOINT_E2E_V4_TS_SELECTION_SCHEMA
        or selection_artifact.get("status") != "complete"
    ):
        raise RuntimeError("joint-v4 TS selection artifact has wrong schema/status")
    expected_selection = {
        "metric": "val/infer_positive_rmsd_reflect_A_median",
        "mode": "min",
        "split": "val",
        "test_used_for_selection": False,
    }
    for key, expected in expected_selection.items():
        if selection.get(key) != expected:
            raise RuntimeError(
                f"joint-v4 TS selection is not validation-only: {key}"
            )
    if _joint_v4_has_test_provenance(selection_artifact):
        raise RuntimeError("joint-v4 TS selection contains test provenance")
    if (
        pipeline_manifest.get("schema")
        != JOINT_E2E_V4_PIPELINE_MANIFEST_SCHEMA
        or pipeline_manifest.get("status") != "frozen"
        or pipeline_manifest.get("implementation_namespace")
        != JOINT_E2E_V4_IMPLEMENTATION_NAMESPACE
    ):
        raise RuntimeError("joint-v4 pipeline manifest identity is invalid")

    run_identity = str(artifact_cfg["ts_run_identity_sha256"]).lower()
    source_identity = str(artifact_cfg["ts_source_manifest_sha256"]).lower()
    identity_checks = {
        "selection.run_identity_sha256": str(
            selection_artifact.get("run_identity_sha256", "")
        ).lower()
        == run_identity,
        "selection.source_manifest_sha256": str(
            selection_artifact.get("source_manifest_sha256", "")
        ).lower()
        == source_identity,
        "manifest.run_identity_sha256": str(
            pipeline_manifest.get("run_identity_sha256", "")
        ).lower()
        == run_identity,
        "manifest.source_manifest_sha256": str(
            pipeline_manifest.get("source_manifest_sha256", "")
        ).lower()
        == source_identity,
        "selection.config_path": Path(
            str(selection_artifact.get("config_path", ""))
        ).expanduser().resolve(strict=True)
        == ts_config_path,
        "selection.config_sha256": str(
            selection_artifact.get("config_sha256", "")
        ).lower()
        == actual_hashes["ts_config_sha256"],
        "manifest.config_path": Path(
            str(pipeline_manifest.get("config_path", ""))
        ).expanduser().resolve(strict=True)
        == ts_config_path,
        "manifest.config_sha256": str(
            pipeline_manifest.get("config_sha256", "")
        ).lower()
        == actual_hashes["ts_config_sha256"],
        "checkpoint.path": Path(
            str(checkpoint_binding.get("path", ""))
        ).expanduser().resolve(strict=True)
        == checkpoint_path,
        "checkpoint.sha256": str(
            checkpoint_binding.get("sha256", "")
        ).lower()
        == ts_sha,
        "checkpoint.step": int(checkpoint_binding.get("step", -1)) == ts_step,
    }
    bad_identity = [key for key, passed in identity_checks.items() if not passed]
    if bad_identity:
        raise RuntimeError(
            f"joint-v4 selection/manifest/checkpoint binding failed: {bad_identity}"
        )

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise RuntimeError("joint-v4 TS checkpoint is not a mapping")
    checkpoint_cfg = dict(checkpoint.get("config", {}) or {})
    checkpoint_formal = dict(checkpoint_cfg.get("formal", {}) or {})
    checkpoint_train = dict(checkpoint_cfg.get("train", {}) or {})
    checkpoint_validation = dict(checkpoint.get("validation_metrics", {}) or {})
    checkpoint_checks = {
        "formal.schema": checkpoint_formal.get("schema")
        == JOINT_E2E_V4_TS_CONFIG_SCHEMA,
        "formal.namespace": checkpoint_formal.get("implementation_namespace")
        == JOINT_E2E_V4_IMPLEMENTATION_NAMESPACE,
        "formal.selection": checkpoint_formal.get("checkpoint_policy")
        == "validation_geometry_only",
        "train.final_test_enabled": checkpoint_train.get("final_test_enabled")
        is False,
        "step": int(checkpoint.get("step", -1)) == ts_step,
        "best_step": int(checkpoint.get("best_step", -1)) == ts_step,
        "metric": checkpoint.get("checkpoint_metric")
        == "val/infer_positive_rmsd_reflect_A_median",
        "mode": str(checkpoint.get("checkpoint_mode", "")).lower() == "min",
        "config_sha256": str(checkpoint.get("config_sha256", "")).lower()
        == actual_hashes["ts_config_sha256"],
        "run_identity_sha256": str(
            checkpoint.get("run_identity_sha256", "")
        ).lower()
        == run_identity,
        "source_manifest_sha256": str(
            checkpoint.get("source_manifest_sha256", "")
        ).lower()
        == source_identity,
        "ema_saved_as_model": checkpoint.get("ema_saved_as_model") is True,
    }
    bad_checkpoint = [key for key, passed in checkpoint_checks.items() if not passed]
    if bad_checkpoint:
        raise RuntimeError(
            f"joint-v4 TS checkpoint is not the selected formal winner: {bad_checkpoint}"
        )
    if _joint_v4_has_test_provenance(checkpoint_validation):
        raise RuntimeError("joint-v4 TS checkpoint validation contains test provenance")
    try:
        selected_value = float(selection.get("value"))
        checkpoint_value = float(checkpoint.get("checkpoint_metric_raw"))
        validation_value = float(
            checkpoint_validation["val/infer_positive_rmsd_reflect_A_median"]
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("joint-v4 TS selection metric is incomplete") from exc
    if not (
        math.isfinite(selected_value)
        and math.isclose(selected_value, checkpoint_value, rel_tol=0.0, abs_tol=1e-12)
        and math.isclose(selected_value, validation_value, rel_tol=0.0, abs_tol=1e-12)
    ):
        raise RuntimeError("joint-v4 TS selection metric disagrees with best.pt")

    return {
        "schema": schema,
        "locked_test": locked,
        "ts_checkpoint_path": str(checkpoint_path),
        "ts_checkpoint_sha256": ts_sha,
        "ts_checkpoint_step": ts_step,
        "ts_selection_artifact_path": str(selection_path),
        "ts_selection_artifact_sha256": actual_hashes[
            "ts_selection_artifact_sha256"
        ],
        "pipeline_manifest_path": str(pipeline_manifest_path),
        "pipeline_manifest_sha256": actual_hashes["pipeline_manifest_sha256"],
        "cache_manifest_sha256": str(
            artifact_cfg["cache_manifest_sha256"]
        ).lower(),
        "cache_tree_sha256": str(artifact_cfg["cache_tree_sha256"]).lower(),
        "shared_frozen_prefix_sha256": str(
            artifact_cfg["shared_frozen_prefix_sha256"]
        ).lower(),
    }


def validate_joint_e2e_v4_product_cli(
    cfg: dict[str, Any], args: argparse.Namespace
) -> None:
    """Prevent CLI overrides from escaping the frozen Product protocol."""

    if not _is_formal_joint_e2e_v4_product_config(cfg):
        return
    formal = dict(cfg.get("formal", {}) or {})
    train = dict(cfg.get("train", {}) or {})
    locked = formal.get("schema") == JOINT_E2E_V4_PRODUCT_LOCKED_SCHEMA
    violations: list[str] = []
    if getattr(args, "output_dir", None) is not None:
        violations.append("--output-dir")
    if getattr(args, "max_steps", None) is not None:
        violations.append("--max-steps")
    if int(getattr(args, "num_batches", 0) or 0) != 0:
        violations.append("--num-batches")
    if bool(getattr(args, "overfit_batch", False)):
        violations.append("--overfit-batch")
    if bool(getattr(args, "skip_final_eval", False)):
        violations.append("--skip-final-eval")
    if bool(getattr(args, "precompute_ar_label_cache", False)):
        violations.append("--precompute-ar-label-cache")
    if getattr(args, "resume", None) is not None:
        violations.append("--resume")
    if bool(getattr(args, "auto_resume", False)):
        violations.append("--auto-resume")
    if getattr(args, "same_run_recovery_audit", None) is not None:
        violations.append("--same-run-recovery-audit")
    if bool(getattr(args, "eval_only", False)) is not locked:
        violations.append(
            "--eval-only is required for locked test and forbidden for training"
        )
    if violations:
        raise RuntimeError(
            "joint-e2e-v4 Product launch violates the frozen protocol: "
            + ", ".join(violations)
        )
    if locked:
        output_raw = str(train.get("output_dir", "") or "")
        if not output_raw:
            raise RuntimeError("joint-e2e-v4 locked Product lacks output_dir")
        output = Path(output_raw).expanduser().resolve()
        if output.exists() and any(output.iterdir()):
            raise RuntimeError(
                "joint-e2e-v4 Product locked-test output already exists; "
                "refusing a second test"
            )


def _declared_memres_ts_checkpoint_sha256(
    cfg: dict[str, Any],
) -> str:
    formal_cfg = dict(cfg.get("formal", {}) or {})
    artifact_cfg = dict(formal_cfg.get("artifact_contract", {}) or {})
    model_cfg = dict(cfg.get("model", {}) or {})
    product_cfg = dict(cfg.get("product", {}) or {})
    declarations = {
        "formal.artifact_contract.ts_checkpoint_sha256": artifact_cfg.get(
            "ts_checkpoint_sha256"
        ),
        "formal.ts_checkpoint_sha256": formal_cfg.get("ts_checkpoint_sha256"),
        "model.load_frozen_prefix_expected_sha256": model_cfg.get(
            "load_frozen_prefix_expected_sha256"
        ),
        "model.load_frozen_prefix_from_sha256": model_cfg.get(
            "load_frozen_prefix_from_sha256"
        ),
        "product.ts_guide_checkpoint_sha256": product_cfg.get(
            "ts_guide_checkpoint_sha256"
        ),
    }
    present = {
        key: str(value).lower()
        for key, value in declarations.items()
        if value is not None and str(value)
    }
    if not present:
        raise RuntimeError(
            "formal ZymPro-memres-attenbond Product config must declare the "
            "TS checkpoint SHA256 (prefer "
            "formal.artifact_contract.ts_checkpoint_sha256)"
        )
    invalid = {
        key: value
        for key, value in present.items()
        if re.fullmatch(r"[0-9a-f]{64}", value) is None
    }
    if invalid:
        raise RuntimeError(f"invalid declared TS checkpoint SHA256: {invalid}")
    unique = set(present.values())
    if len(unique) != 1:
        raise RuntimeError(
            "conflicting TS checkpoint SHA256 declarations in Product config: "
            f"{present}"
        )
    return next(iter(unique))


def audit_memres_attenbond_product_cache(
    cfg: dict[str, Any],
    cache_dir: Path,
) -> dict[str, Any]:
    """Fail-closed audit for the formal Product TS-guidance cache.

    The audit binds Product to the selected TS checkpoint and split, validates
    exact assigned coverage, and rehashes every cache archive.  It deliberately
    runs before dataset/model construction so neither training nor locked
    evaluation can silently consume an old or partial cache.
    """

    if not _is_formal_memres_attenbond_product_config(cfg):
        raise RuntimeError(
            "memres-attenbond cache audit called for a non-memres formal config"
        )

    formal_cfg = dict(cfg.get("formal", {}) or {})
    artifact_cfg = dict(formal_cfg.get("artifact_contract", {}) or {})
    model_cfg = dict(cfg.get("model", {}) or {})
    product_cfg = dict(cfg.get("product", {}) or {})
    data_cfg = dict(cfg.get("data", {}) or {})
    split_cfg = dict(cfg.get("split", {}) or {})
    is_staticzer_v2 = _is_formal_staticzer_v2_product_config(cfg)
    is_energyprofile_v3 = _is_formal_energyprofile_v3_product_config(cfg)
    is_joint_e2e_v4 = _is_formal_joint_e2e_v4_product_config(cfg)
    uses_static_reaction_cache = (
        is_staticzer_v2 or is_energyprofile_v3 or is_joint_e2e_v4
    )
    expected_protocol_model = (
        ENERGYPROFILE_V3_MODEL_NAME
        if is_energyprofile_v3 or is_joint_e2e_v4
        else "ZymPro-memres-attenbond"
    )

    source_name = str(product_cfg.get("ts_guide_source", "") or "").lower()
    if source_name not in {"cache", "cached", "precomputed"}:
        raise RuntimeError(
            "formal ZymPro-memres-attenbond Product must use a precomputed "
            "TS-guidance cache"
        )
    if not bool(
        product_cfg.get(
            "ts_guide_cache_required",
            data_cfg.get("ts_guidance_cache_required", False),
        )
    ):
        raise RuntimeError(
            "formal ZymPro-memres-attenbond Product cache must be required"
        )

    root = Path(cache_dir).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise RuntimeError(f"Product TS-guidance cache is not a directory: {root}")
    manifest_path = root / "CACHE_MANIFEST.json"
    inventory_path = root / "CACHE_MANIFEST.jsonl"
    coverage_path = root / "COVERAGE_VALIDATION.json"
    for required_path in (manifest_path, inventory_path, coverage_path):
        if not required_path.is_file():
            raise RuntimeError(
                "formal ZymPro-memres-attenbond cache is incomplete; missing "
                f"{required_path}"
            )

    expected_checkpoint_sha = _declared_memres_ts_checkpoint_sha256(cfg)
    checkpoint_raw = model_cfg.get("load_frozen_prefix_from")
    if not checkpoint_raw:
        raise RuntimeError(
            "formal Product config must set model.load_frozen_prefix_from"
        )
    checkpoint_path = (
        Path(str(checkpoint_raw)).expanduser().resolve(strict=True)
    )
    if not checkpoint_path.is_file():
        raise RuntimeError(
            f"configured TS checkpoint is not a file: {checkpoint_path}"
        )
    actual_checkpoint_sha = _sha256_file(checkpoint_path)
    if actual_checkpoint_sha != expected_checkpoint_sha:
        raise RuntimeError(
            "configured TS checkpoint SHA256 mismatch: "
            f"got {actual_checkpoint_sha}, expected {expected_checkpoint_sha}"
        )

    split_raw = split_cfg.get("indices_path")
    if not split_raw:
        raise RuntimeError(
            "formal Product config must declare split.indices_path"
        )
    split_path = Path(str(split_raw)).expanduser().resolve(strict=True)
    split_sha = _sha256_file(split_path)
    declared_split_sha = artifact_cfg.get("split_indices_sha256")
    if declared_split_sha and str(declared_split_sha).lower() != split_sha:
        raise RuntimeError(
            "configured Product split SHA256 disagrees with the declared "
            "artifact contract"
        )

    expected_assigned = formal_cfg.get("expected_assigned_work_ids")
    if expected_assigned is None:
        raise RuntimeError(
            "formal Product config must declare "
            "formal.expected_assigned_work_ids"
        )
    expected_assigned = int(expected_assigned)
    if expected_assigned <= 0:
        raise RuntimeError(
            "formal.expected_assigned_work_ids must be positive"
        )

    manifest = _strict_json_object(manifest_path)
    coverage_validation = _strict_json_object(coverage_path)
    if manifest.get("schema") != MEMRES_ATTENBOND_CACHE_MANIFEST_SCHEMA:
        raise RuntimeError(
            "unsupported Product cache manifest schema: "
            f"{manifest.get('schema')!r}"
        )
    manifest_root = Path(str(manifest.get("cache_dir", ""))).resolve()
    if manifest_root != root:
        raise RuntimeError(
            f"cache manifest directory mismatch: {manifest_root} != {root}"
        )

    manifest_checkpoint = dict(manifest.get("checkpoint", {}) or {})
    manifest_checkpoint_path = Path(
        str(manifest_checkpoint.get("path", ""))
    ).expanduser().resolve(strict=True)
    if manifest_checkpoint_path != checkpoint_path:
        raise RuntimeError(
            "cache was generated from a different TS checkpoint path: "
            f"{manifest_checkpoint_path} != {checkpoint_path}"
        )
    if (
        str(manifest_checkpoint.get("sha256", "")).lower()
        != expected_checkpoint_sha
    ):
        raise RuntimeError(
            "cache manifest TS checkpoint SHA256 does not match Product config"
        )

    manifest_split = dict(manifest.get("split_indices", {}) or {})
    manifest_split_path = Path(
        str(manifest_split.get("path", ""))
    ).expanduser().resolve(strict=True)
    if manifest_split_path != split_path:
        raise RuntimeError(
            "cache split path does not match Product split path: "
            f"{manifest_split_path} != {split_path}"
        )
    if str(manifest_split.get("sha256", "")).lower() != split_sha:
        raise RuntimeError(
            "cache split SHA256 does not match the configured Product split"
        )

    cache_generator_config = dict(manifest.get("config", {}) or {})
    cache_generator_config_path = Path(
        str(cache_generator_config.get("path", ""))
    ).expanduser().resolve(strict=True)
    if (
        _sha256_file(cache_generator_config_path)
        != str(cache_generator_config.get("sha256", "")).lower()
    ):
        raise RuntimeError(
            "cache-generator config changed after cache generation"
        )
    cache_generator_cfg = load_config(cache_generator_config_path)

    coverage = dict(manifest.get("coverage", {}) or {})
    coverage_fields = {
        "complete": coverage.get("complete") is True,
        "fraction": float(coverage.get("fraction", -1.0)) == 1.0,
        "expected_count": int(coverage.get("expected_count", -1))
        == expected_assigned,
        "present_expected_count": int(
            coverage.get("present_expected_count", -1)
        )
        == expected_assigned,
        "observed_npz_count": int(
            coverage.get("observed_npz_count", -1)
        )
        == expected_assigned,
        "missing_count": int(coverage.get("missing_count", -1)) == 0,
        "extra_count": int(coverage.get("extra_count", -1)) == 0,
        "missing_paths": coverage.get("missing_paths") == [],
        "extra_paths": coverage.get("extra_paths") == [],
    }
    failed_coverage = [
        key for key, passed in coverage_fields.items() if not passed
    ]
    if failed_coverage:
        raise RuntimeError(
            "cache manifest does not prove exact complete assigned coverage: "
            f"{failed_coverage}"
        )

    coverage_manifest_path = Path(
        str(manifest.get("coverage_validation_path", ""))
    ).expanduser().resolve(strict=True)
    if coverage_manifest_path != coverage_path:
        raise RuntimeError(
            "manifest points to a different coverage-validation file"
        )
    coverage_checks = {
        "status": coverage_validation.get("status") == "complete",
        "cache_files": int(coverage_validation.get("cache_files", -1))
        == expected_assigned,
        "expected_cache_files": int(
            coverage_validation.get("expected_cache_files", -1)
        )
        == expected_assigned,
        "coverage_fraction": float(
            coverage_validation.get("coverage_fraction", -1.0)
        )
        == 1.0,
        "missing_count": int(
            coverage_validation.get("missing_count", -1)
        )
        == 0,
        "extra_count": int(coverage_validation.get("extra_count", -1))
        == 0,
        "checkpoint_path": Path(
            str(coverage_validation.get("checkpoint_path", ""))
        ).expanduser().resolve(strict=True)
        == checkpoint_path,
        "checkpoint_sha256": str(
            coverage_validation.get("checkpoint_sha256", "")
        ).lower()
        == expected_checkpoint_sha,
        "split_indices_path": Path(
            str(coverage_validation.get("split_indices_path", ""))
        ).expanduser().resolve(strict=True)
        == split_path,
        "split_indices_sha256": str(
            coverage_validation.get("split_indices_sha256", "")
        ).lower()
        == split_sha,
        "bond_forward_count_per_candidate": (
            _legacy_bond_forward_contract_matches(
                coverage_validation.get(
                    "bond_forward_count_per_candidate"
                ),
                static_reaction_latent=uses_static_reaction_cache,
            )
        ),
        "bond_diffusion_nfe": int(
            coverage_validation.get("bond_diffusion_nfe", -1)
        )
        == 0,
    }
    failed_validation = [
        key for key, passed in coverage_checks.items() if not passed
    ]
    if failed_validation:
        raise RuntimeError(
            "COVERAGE_VALIDATION.json is incomplete or inconsistent: "
            f"{failed_validation}"
        )

    protocol = dict(manifest.get("protocol", {}) or {})
    protocol_checks = {
        "model": protocol.get("model") == expected_protocol_model,
        "split": str(protocol.get("split", "")).lower() == "assigned",
        "geometry_process": str(
            protocol.get("geometry_process", "")
        ).lower()
        == "ddpm",
        "bond_forward_count_per_candidate": (
            _legacy_bond_forward_contract_matches(
                protocol.get("bond_forward_count_per_candidate"),
                static_reaction_latent=uses_static_reaction_cache,
            )
        ),
        "bond_diffusion_nfe": int(protocol.get("bond_diffusion_nfe", -1))
        == 0,
    }
    failed_protocol = [
        key for key, passed in protocol_checks.items() if not passed
    ]
    if failed_protocol:
        protocol_name = (
            "once-per-E+R static reaction"
            if uses_static_reaction_cache
            else "legacy one-shot"
        )
        raise RuntimeError(
            f"cache protocol is not the required {protocol_name} "
            f"memres-attenbond protocol: {failed_protocol}"
        )

    if uses_static_reaction_cache:
        generator_formal = dict(
            cache_generator_cfg.get("formal", {}) or {}
        )
        generator_artifacts = dict(
            generator_formal.get("artifact_contract", {}) or {}
        )
        generator_model = dict(cache_generator_cfg.get("model", {}) or {})
        generator_train = dict(cache_generator_cfg.get("train", {}) or {})
        generator_sampling = dict(
            generator_formal.get("sampling_contract", {}) or {}
        )
        generator_static_mismatches = _staticzer_v2_contract_mismatches(
            generator_sampling.get("static_reaction_latent")
        )
        declared_generator_hash = str(
            artifact_cfg.get("cache_generator_config_sha256", "") or ""
        ).lower()
        actual_generator_hash = _sha256_file(cache_generator_config_path)
        if declared_generator_hash != actual_generator_hash:
            raise RuntimeError(
                "static-reaction Product artifact contract is not bound to the "
                "cache-generator config SHA256"
            )
        declared_coverage_hash = str(
            artifact_cfg.get("coverage_validation_sha256", "") or ""
        ).lower()
        actual_coverage_hash = _sha256_file(coverage_path)
        if declared_coverage_hash != actual_coverage_hash:
            raise RuntimeError(
                "static-reaction Product artifact contract is not bound to "
                "COVERAGE_VALIDATION.json"
            )
        declared_tree_hash = str(
            artifact_cfg.get("cache_tree_sha256", "") or ""
        ).lower()
        if declared_tree_hash != str(
            manifest.get("cache_tree_sha256", "") or ""
        ).lower():
            raise RuntimeError(
                "static-reaction Product artifact contract is not bound to the "
                "cache tree SHA256"
            )
        generator_hash_declarations = {
            str(value).lower()
            for value in (
                generator_artifacts.get("ts_checkpoint_sha256"),
                generator_formal.get("ts_checkpoint_sha256"),
                generator_formal.get(
                    "validation_selected_ts_checkpoint_sha256"
                ),
                generator_train.get("init_model_expected_sha256"),
            )
            if value not in (None, "")
        }
        if expected_checkpoint_sha not in generator_hash_declarations:
            raise RuntimeError(
                "static-reaction cache config is not bound to the selected TS "
                "checkpoint SHA256"
            )

        expected_generator_schema = (
            ENERGYPROFILE_V3_CACHE_CONFIG_SCHEMA
            if is_energyprofile_v3
            else (
                JOINT_E2E_V4_CACHE_CONFIG_SCHEMA
                if is_joint_e2e_v4
                else STATICZER_V2_CACHE_CONFIG_SCHEMA
            )
        )
        expected_generator_namespace = (
            ENERGYPROFILE_V3_IMPLEMENTATION_NAMESPACE
            if is_energyprofile_v3
            else (
                JOINT_E2E_V4_IMPLEMENTATION_NAMESPACE
                if is_joint_e2e_v4
                else "staticzer-v2-20260728"
            )
        )
        generator_contract = {
            "schema": generator_formal.get("schema")
            == expected_generator_schema,
            "model_name": generator_formal.get("model_name")
            == expected_protocol_model,
            "implementation_namespace": generator_formal.get(
                "implementation_namespace"
            )
            == expected_generator_namespace,
            "cache_key_mode": str(
                generator_formal.get("cache_key_mode", "")
            ).lower()
            == "work_id",
            "expected_assigned_work_ids": int(
                generator_formal.get("expected_assigned_work_ids", -1)
            )
            == expected_assigned,
            "output_dir": Path(
                str(generator_train.get("output_dir", ""))
            ).expanduser().resolve()
            == root,
            "cross_pair_init_mode": generator_model.get(
                "cross_pair_init_mode"
            )
            == "distance_rbf_plus_axial_residual",
            "use_static_reaction_latent": generator_model.get(
                "use_static_reaction_latent"
            )
            is True,
            "use_one_shot_bond_attention": generator_model.get(
                "use_one_shot_bond_attention"
            )
            is False,
            "use_static_bond_guidance": generator_model.get(
                "use_static_bond_guidance"
            )
            is False,
            "use_reaction_mode_diffusion": generator_model.get(
                "use_reaction_mode_diffusion"
            )
            is False,
            "geometry_process": str(
                generator_model.get("ts_geometry_process", "")
            ).lower()
            == "ddpm",
            "predict_type": str(
                generator_model.get("predict_type", "")
            ).lower()
            == "x0_residual",
            "sampling_legacy_bond_forward_is_null": (
                generator_sampling.get(
                    "bond_forward_count_per_candidate"
                )
                is None
            ),
            "sampling_static_reaction_contract": (
                not generator_static_mismatches
            ),
        }
        if is_energyprofile_v3 or is_joint_e2e_v4:
            generator_contract.update(
                {
                    "seed": int(cache_generator_cfg.get("seed", -1))
                    == (
                        JOINT_E2E_V4_EXPECTED_CACHE_SEED
                        if is_joint_e2e_v4
                        else ENERGYPROFILE_V3_EXPECTED_CACHE_SEED
                    ),
                    "sampling_seed": int(
                        generator_sampling.get("seed", -1)
                    )
                    == (
                        JOINT_E2E_V4_EXPECTED_CACHE_SEED
                        if is_joint_e2e_v4
                        else ENERGYPROFILE_V3_EXPECTED_CACHE_SEED
                    ),
                    "sampling_sampler": str(
                        generator_sampling.get("sampler", "")
                    ).lower()
                    == "ddim",
                    "sampling_geometry_nfe": int(
                        generator_sampling.get(
                            "geometry_nfe_per_candidate",
                            generator_sampling.get("nfe_per_candidate", -1),
                        )
                    )
                    == 25,
                    "sampling_num_candidates": int(
                        generator_sampling.get("num_candidates", -1)
                    )
                    == 4,
                    "sampling_selector": str(
                        generator_sampling.get("selector", "")
                    ).lower()
                    == "geometry",
                    "sampling_distance_projection": str(
                        generator_sampling.get("distance_projection", "")
                    ).lower()
                    == "none",
                    "sampling_product_free": generator_sampling.get(
                        "product_free_condition"
                    )
                    == "explicit_enzyme_reactant_whitelist",
                    "sampling_bond_diffusion_nfe": int(
                        generator_sampling.get("bond_diffusion_nfe", -1)
                    )
                    == 0,
                    "train_num_workers": int(
                        generator_train.get("num_workers", -1)
                    )
                    == 0,
                    "path_corrector_enabled": generator_model.get(
                        "use_path_barrier_corrector"
                    )
                    is True,
                    "energy_profile_supervision": generator_model.get(
                        "path_corrector_energy_profile_supervision"
                    )
                    is True,
                    "energy_auxiliary_only": generator_model.get(
                        "path_corrector_energy_auxiliary_only"
                    )
                    is True,
                    "not_energy_conditioned": not bool(
                        generator_model.get(
                            "path_corrector_energy_conditioning", False
                        )
                    ),
                }
            )
        if is_joint_e2e_v4:
            generator_contract.update(
                {
                    "pipeline_manifest_sha256": str(
                        generator_artifacts.get("pipeline_manifest_sha256", "")
                    ).lower()
                    == str(
                        artifact_cfg.get("pipeline_manifest_sha256", "")
                    ).lower(),
                    "ts_selection_artifact_sha256": str(
                        generator_artifacts.get(
                            "ts_selection_artifact_sha256", ""
                        )
                    ).lower()
                    == str(
                        artifact_cfg.get("ts_selection_artifact_sha256", "")
                    ).lower(),
                    "ts_run_identity_sha256": str(
                        generator_artifacts.get("ts_run_identity_sha256", "")
                    ).lower()
                    == str(
                        artifact_cfg.get("ts_run_identity_sha256", "")
                    ).lower(),
                    "ts_source_manifest_sha256": str(
                        generator_artifacts.get(
                            "ts_source_manifest_sha256", ""
                        )
                    ).lower()
                    == str(
                        artifact_cfg.get("ts_source_manifest_sha256", "")
                    ).lower(),
                    "ts_config_sha256": str(
                        generator_artifacts.get("ts_config_sha256", "")
                    ).lower()
                    == str(artifact_cfg.get("ts_config_sha256", "")).lower(),
                    "ts_checkpoint_sha256": str(
                        generator_artifacts.get("ts_checkpoint_sha256", "")
                    ).lower()
                    == expected_checkpoint_sha,
                }
            )
        failed_generator_contract = [
            key
            for key, passed in generator_contract.items()
            if not passed
        ]
        if failed_generator_contract:
            cache_variant = (
                "joint-e2e-v4"
                if is_joint_e2e_v4
                else (
                    "energyprofile-v3" if is_energyprofile_v3 else "staticzer-v2"
                )
            )
            raise RuntimeError(
                f"cache generator is not the unique {cache_variant} Product "
                f"cache config: {failed_generator_contract}"
            )

        protocol_static_mismatches = _staticzer_v2_contract_mismatches(
            protocol.get("static_reaction_latent")
        )
        coverage_static_mismatches = _staticzer_v2_contract_mismatches(
            coverage_validation.get("static_reaction_latent")
        )
        if protocol_static_mismatches or coverage_static_mismatches:
            raise RuntimeError(
                "cache does not prove a single static E+R reaction latent "
                "shared across candidates and geometry steps: "
                f"manifest={protocol_static_mismatches} "
                f"coverage={coverage_static_mismatches}"
            )
        static_protocol_checks = {
            "legacy_bond_forward_is_null": protocol.get(
                "bond_forward_count_per_candidate"
            )
            is None,
            "coverage_legacy_bond_forward_is_null": coverage_validation.get(
                "bond_forward_count_per_candidate"
            )
            is None,
            "cache_key_mode": str(
                protocol.get("cache_key_mode", "")
            ).lower()
            == "work_id",
            "sampler": str(protocol.get("sampler", "")).lower() == "ddim",
            "geometry_nfe_per_candidate": int(
                protocol.get("geometry_nfe_per_candidate", -1)
            )
            == 25,
            "num_candidates": int(protocol.get("num_candidates", -1)) == 4,
            "selector": str(protocol.get("selector", "")).lower()
            == "geometry",
            "product_free_condition": protocol.get(
                "product_free_condition"
            )
            == "explicit_enzyme_reactant_whitelist",
            "bond_predictor": protocol.get("bond_predictor")
            == "clean_bond_edit_from_static_reaction_latent",
            "coverage_sampler": str(
                coverage_validation.get("sampler", "")
            ).lower()
            == "ddim",
            "coverage_ddim_steps": int(
                coverage_validation.get("ddim_steps", -1)
            )
            == 25,
            "coverage_num_candidates": int(
                coverage_validation.get("num_candidates", -1)
            )
            == 4,
        }
        if is_energyprofile_v3 or is_joint_e2e_v4:
            expected_corrector_seed = (
                JOINT_E2E_V4_EXPECTED_CACHE_SEED
                if is_joint_e2e_v4
                else ENERGYPROFILE_V3_EXPECTED_CACHE_SEED
            )
            static_protocol_checks.update(
                {
                    "seed": int(protocol.get("seed", -1))
                    == expected_corrector_seed,
                    "num_workers": int(protocol.get("num_workers", -1)) == 0,
                    "distance_projection": str(
                        protocol.get("distance_projection", "")
                    ).lower()
                    == "none",
                    "coverage_selector": str(
                        coverage_validation.get("selector", "")
                    ).lower()
                    == "geometry",
                    "coverage_seed": int(
                        coverage_validation.get("seed", -1)
                    )
                    == expected_corrector_seed,
                    "coverage_num_workers": int(
                        coverage_validation.get("num_workers", -1)
                    )
                    == 0,
                    "coverage_distance_projection": str(
                        coverage_validation.get("distance_projection", "")
                    ).lower()
                    == "none",
                }
            )
        failed_static_protocol = [
            key
            for key, passed in static_protocol_checks.items()
            if not passed
        ]
        if failed_static_protocol:
            raise RuntimeError(
                "cache is not the locked formal DDIM25/K4 work-id "
                f"protocol: {failed_static_protocol}"
            )

    raw_inventory = inventory_path.read_text(encoding="utf-8")
    inventory_sha = hashlib.sha256(raw_inventory.encode("utf-8")).hexdigest()
    manifest_inventory = dict(manifest.get("inventory", {}) or {})
    declared_tree_sha = str(manifest.get("cache_tree_sha256", "")).lower()
    if not re.fullmatch(r"[0-9a-f]{64}", declared_tree_sha):
        raise RuntimeError("cache manifest has no valid tree SHA256")
    if inventory_sha != declared_tree_sha:
        raise RuntimeError(
            "CACHE_MANIFEST.jsonl SHA256 does not match cache_tree_sha256"
        )
    if (
        str(manifest_inventory.get("sha256", "")).lower()
        != declared_tree_sha
    ):
        raise RuntimeError(
            "cache inventory SHA256 disagrees with cache tree SHA256"
        )
    declared_inventory_path = Path(
        str(manifest_inventory.get("path", ""))
    ).expanduser().resolve(strict=True)
    if declared_inventory_path != inventory_path:
        raise RuntimeError("cache manifest points to a different JSONL inventory")

    inventory: list[dict[str, Any]] = []
    for line_number, line in enumerate(raw_inventory.splitlines(), start=1):
        if not line:
            raise RuntimeError(
                f"blank cache inventory line at {line_number}"
            )
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"invalid cache inventory JSON at line {line_number}: {exc}"
            ) from exc
        if not isinstance(item, dict):
            raise RuntimeError(
                f"cache inventory line {line_number} is not an object"
            )
        if _canonical_cache_inventory_line(item).rstrip("\n") != line:
            raise RuntimeError(
                f"cache inventory line {line_number} is not canonical"
            )
        inventory.append(item)
    if len(inventory) != expected_assigned:
        raise RuntimeError(
            "cache inventory count does not match assigned Product set: "
            f"{len(inventory)} != {expected_assigned}"
        )
    if int(manifest_inventory.get("entries", -1)) != len(inventory):
        raise RuntimeError("cache manifest inventory entry count mismatch")

    inventory_paths: set[str] = set()
    inventory_work_ids: list[int] = []
    for item in inventory:
        relative = str(item.get("path", ""))
        relative_path = Path(relative)
        if (
            not relative
            or relative_path.is_absolute()
            or len(relative_path.parts) != 1
            or relative_path.suffix != ".npz"
            or ".." in relative_path.parts
        ):
            raise RuntimeError(
                f"unsafe or noncanonical cache archive path: {relative!r}"
            )
        if relative in inventory_paths:
            raise RuntimeError(f"duplicate cache archive path: {relative}")
        inventory_paths.add(relative)
        archive_path = root / relative
        if (
            not archive_path.is_file()
            or archive_path.resolve().parent != root
        ):
            raise RuntimeError(f"cache archive is missing or unsafe: {archive_path}")
        actual_size = archive_path.stat().st_size
        if int(item.get("size_bytes", -1)) != actual_size:
            raise RuntimeError(f"cache archive size mismatch: {archive_path}")
        actual_archive_sha = _sha256_file(archive_path)
        if str(item.get("sha256", "")).lower() != actual_archive_sha:
            raise RuntimeError(
                f"cache archive SHA256 mismatch: {archive_path}"
            )
        item_work_id = int(item.get("work_id"))
        item_ekey = str(item.get("ekey", "") or "")
        if int(item.get("bond_diffusion_nfe", -1)) != 0:
            raise RuntimeError(
                f"cache inventory contains bond diffusion: {archive_path}"
            )
        if uses_static_reaction_cache:
            if LEGACY_BOND_FORWARD_ARCHIVE_KEY in item:
                raise RuntimeError(
                    "static cache inventory contains legacy "
                    f"{LEGACY_BOND_FORWARD_ARCHIVE_KEY}: {archive_path}"
                )
            item_forward_count = int(
                item.get(
                    STATICZER_V2_REACTION_FORWARD_ARCHIVE_KEY,
                    -1,
                )
            )
            if item_forward_count != 1:
                raise RuntimeError(
                    "static cache inventory does not prove "
                    f"{STATICZER_V2_REACTION_FORWARD_ARCHIVE_KEY}=1: "
                    f"{archive_path}"
                )
        else:
            if STATICZER_V2_REACTION_FORWARD_ARCHIVE_KEY in item:
                raise RuntimeError(
                    "legacy cache inventory contains static-only "
                    f"{STATICZER_V2_REACTION_FORWARD_ARCHIVE_KEY}: "
                    f"{archive_path}"
                )
            item_forward_count = int(
                item.get(LEGACY_BOND_FORWARD_ARCHIVE_KEY, -1)
            )
            if item_forward_count != 1:
                raise RuntimeError(
                    "legacy cache inventory does not prove "
                    f"{LEGACY_BOND_FORWARD_ARCHIVE_KEY}=1: {archive_path}"
                )
        try:
            with np.load(archive_path, allow_pickle=False) as payload:
                required_keys = {
                    "work_id",
                    "ekey",
                    "checkpoint_sha256",
                    "bond_diffusion_nfe",
                }
                required_forward_key = (
                    STATICZER_V2_REACTION_FORWARD_ARCHIVE_KEY
                    if uses_static_reaction_cache
                    else LEGACY_BOND_FORWARD_ARCHIVE_KEY
                )
                forbidden_forward_key = (
                    LEGACY_BOND_FORWARD_ARCHIVE_KEY
                    if uses_static_reaction_cache
                    else STATICZER_V2_REACTION_FORWARD_ARCHIVE_KEY
                )
                required_keys.add(required_forward_key)
                missing_keys = sorted(required_keys.difference(payload.files))
                if missing_keys:
                    raise RuntimeError(
                        f"cache archive lacks provenance keys {missing_keys}: "
                        f"{archive_path}"
                    )
                if forbidden_forward_key in payload.files:
                    raise RuntimeError(
                        "cache archive contains the wrong forward-count "
                        f"contract {forbidden_forward_key}: {archive_path}"
                    )
                embedded_work_id = int(
                    np.asarray(payload["work_id"]).reshape(-1)[0]
                )
                embedded_ekey = str(
                    np.asarray(payload["ekey"]).reshape(-1)[0]
                )
                embedded_checkpoint_sha = str(
                    np.asarray(payload["checkpoint_sha256"]).reshape(-1)[0]
                ).lower()
                embedded_forward_count = int(
                    np.asarray(
                        payload[required_forward_key]
                    ).reshape(-1)[0]
                )
                embedded_bond_nfe = int(
                    np.asarray(payload["bond_diffusion_nfe"]).reshape(-1)[0]
                )
        except (OSError, ValueError) as exc:
            raise RuntimeError(
                f"cannot verify cache archive {archive_path}: {exc}"
            ) from exc
        if embedded_work_id != item_work_id or embedded_ekey != item_ekey:
            raise RuntimeError(
                f"cache archive identity disagrees with inventory: {archive_path}"
            )
        if embedded_checkpoint_sha != expected_checkpoint_sha:
            raise RuntimeError(
                f"cache archive comes from a different TS checkpoint: "
                f"{archive_path}"
            )
        if (
            embedded_forward_count != 1
            or embedded_forward_count != item_forward_count
            or embedded_bond_nfe != 0
        ):
            protocol_name = (
                "one ReactionAttention forward per E+R"
                if uses_static_reaction_cache
                else "one-shot bond prediction per candidate"
            )
            raise RuntimeError(
                f"cache archive does not prove {protocol_name} with zero "
                f"bond-diffusion NFE: {archive_path}"
            )
        inventory_work_ids.append(item_work_id)

    actual_npz_paths = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*.npz")
        if path.is_file()
    }
    if actual_npz_paths != inventory_paths:
        missing = sorted(inventory_paths - actual_npz_paths)
        extra = sorted(actual_npz_paths - inventory_paths)
        raise RuntimeError(
            "cache archive tree differs from its inventory: "
            f"missing={missing[:5]} extra={extra[:5]}"
        )
    if len(set(inventory_work_ids)) != len(inventory_work_ids):
        raise RuntimeError("cache inventory contains duplicate work IDs")

    work_id_digest = _work_id_set_sha256(inventory_work_ids)
    manifest_work_ids = dict(manifest.get("work_id_set", {}) or {})
    work_id_checks = {
        "count": int(manifest_work_ids.get("count", -1))
        == expected_assigned,
        "expected_sha256": str(
            manifest_work_ids.get("expected_sha256", "")
        ).lower()
        == work_id_digest,
        "observed_sha256": str(
            manifest_work_ids.get("observed_sha256", "")
        ).lower()
        == work_id_digest,
        "coverage_sha256": str(
            coverage_validation.get("work_id_set_sha256", "")
        ).lower()
        == work_id_digest,
        "coverage_tree_sha256": str(
            coverage_validation.get("cache_tree_sha256", "")
        ).lower()
        == declared_tree_sha,
    }
    failed_work_ids = [
        key for key, passed in work_id_checks.items() if not passed
    ]
    if failed_work_ids:
        raise RuntimeError(
            "cache assigned work-ID/tree binding failed: "
            f"{failed_work_ids}"
        )

    declared_manifest_sha = artifact_cfg.get("cache_manifest_sha256")
    actual_manifest_sha = _sha256_file(manifest_path)
    if (
        declared_manifest_sha
        and str(declared_manifest_sha).lower() != actual_manifest_sha
    ):
        raise RuntimeError(
            "cache manifest SHA256 disagrees with the Product artifact contract"
        )

    report = {
        "status": "passed",
        "cache_dir": str(root),
        "assigned_work_ids": expected_assigned,
        "ts_checkpoint_path": str(checkpoint_path),
        "ts_checkpoint_sha256": expected_checkpoint_sha,
        "split_indices_path": str(split_path),
        "split_indices_sha256": split_sha,
        "cache_manifest_path": str(manifest_path),
        "cache_manifest_sha256": actual_manifest_sha,
        "coverage_validation_path": str(coverage_path),
        "coverage_validation_sha256": _sha256_file(coverage_path),
        "cache_tree_sha256": declared_tree_sha,
        "bond_forward_count_per_candidate": (
            None if uses_static_reaction_cache else 1
        ),
        "bond_diffusion_nfe": 0,
    }
    if uses_static_reaction_cache:
        report.update(
            {
                "cache_generator_config_path": str(
                    cache_generator_config_path
                ),
                "cache_generator_config_sha256": _sha256_file(
                    cache_generator_config_path
                ),
                "static_reaction_latent": dict(
                    STATICZER_V2_REACTION_CACHE_CONTRACT
                ),
                "reaction_attention_forward_delta_per_er_batch": 1,
                "shared_across_candidates": True,
                "shared_across_geometry_steps": True,
                "geometry_nfe_per_candidate": 25,
                "num_candidates": 4,
                "sampler": "ddim",
            }
        )
    return report


def distributed_memres_attenbond_product_cache_preflight(
    cfg: dict[str, Any],
    cache_dir: Path,
    *,
    distributed: bool,
    rank: int,
) -> dict[str, Any] | None:
    """Run the expensive cache audit once and broadcast pass/fail to all ranks."""

    if not _is_formal_memres_attenbond_product_config(cfg):
        return None
    payload: list[Any] = [None]
    if not distributed or rank == 0:
        try:
            payload[0] = {
                "report": audit_memres_attenbond_product_cache(cfg, cache_dir),
                "error": None,
            }
        except Exception as exc:
            payload[0] = {
                "report": None,
                "error": f"{type(exc).__name__}: {exc}",
            }
    if distributed:
        dist.broadcast_object_list(payload, src=0)
    result = dict(payload[0] or {})
    if result.get("error"):
        raise RuntimeError(
            "formal ZymPro-memres-attenbond Product cache preflight failed: "
            f"{result['error']}"
        )
    report = result.get("report")
    if not isinstance(report, dict):
        raise RuntimeError("Product cache preflight produced no audit report")
    return report


def hash_named_parameters(
    model: torch.nn.Module,
    prefixes: tuple[str, ...],
    *,
    exclude_prefixes: tuple[str, ...] = (),
) -> str:
    digest = hashlib.sha256()
    state = model.state_dict()
    for name in sorted(state):
        if not any(name.startswith(prefix) for prefix in prefixes):
            continue
        if exclude_prefixes and any(name.startswith(prefix) for prefix in exclude_prefixes):
            continue
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def frozen_prefix_status(model: torch.nn.Module, prefixes: tuple[str, ...]) -> dict[str, Any]:
    matching = 0
    trainable: list[str] = []
    with_grad: list[str] = []
    for name, parameter in model.named_parameters():
        if not any(name.startswith(prefix) for prefix in prefixes):
            continue
        matching += 1
        if parameter.requires_grad:
            trainable.append(name)
        if parameter.grad is not None:
            with_grad.append(name)
    if matching == 0:
        raise RuntimeError(f"frozen prefixes matched no parameters: {prefixes}")
    return {
        "method": "requires_grad_and_gradient_presence",
        "prefixes": list(prefixes),
        "matching_parameter_count": matching,
        "trainable_parameter_count": len(trainable),
        "parameters_with_grad_count": len(with_grad),
        "trainable_examples": trainable[:10],
        "gradient_examples": with_grad[:10],
        "unchanged": not trainable and not with_grad,
    }


def verify_frozen_prefix_hashes(
    before: str,
    after: str,
    prefixes: tuple[str, ...],
    *,
    strict: bool,
    all_ranks_unchanged: bool | None = None,
) -> bool:
    local_unchanged = str(before) == str(after)
    unchanged = local_unchanged if all_ranks_unchanged is None else bool(all_ranks_unchanged)
    if strict and not unchanged:
        raise RuntimeError(
            "frozen prefix hash mismatch at final verification: "
            f"prefixes={prefixes} local_unchanged={local_unchanged} "
            f"before={before} after={after}"
        )
    return unchanged


def build_final_eval_skipped_event(
    *,
    step: int,
    final_eval_split: str,
    best_step: int,
    selection_metric: str,
    selection_mode: str,
    selection_best_value: float,
    freeze_hash_unchanged: bool,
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
        "freeze_hash_unchanged": bool(freeze_hash_unchanged),
        "final_eval_skipped": True,
    }


def build_final_product_eval_config(product_cfg: dict[str, Any]) -> dict[str, Any]:
    final_product_cfg = dict(product_cfg)
    if "smiles_final_decode_max_examples" in final_product_cfg:
        final_product_cfg["smiles_decode_max_examples"] = int(
            final_product_cfg.get("smiles_final_decode_max_examples", 0) or 0
        )
    return final_product_cfg


def freeze_hash_prefixes_from_config(model_cfg: dict[str, Any]) -> tuple[str, ...]:
    explicit_hash = _parse_prefix_list(model_cfg.get("freeze_hash_prefixes", None))
    if explicit_hash:
        return explicit_hash
    prefixes: list[str] = []
    if bool(model_cfg.get("freeze_shared_encoder", True)):
        prefixes.append("memory.")
    if bool(model_cfg.get("freeze_ts_branch", True)):
        prefixes.append("ts.")
    prefixes.extend(_parse_prefix_list(model_cfg.get("freeze_parameter_prefixes", None)))
    return tuple(dict.fromkeys(prefixes or ["memory.", "ts."]))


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
    unfreeze_copy = bool(model_cfg.get("unfreeze_encoder_after_warmup", False))
    warmup = int(model_cfg.get("product_head_warmup_steps", 0) or 0)
    warmup_mode = str(model_cfg.get("product_encoder_warmup_mode", "requires_grad")).lower()
    set_module_trainable(model.memory, not freeze_shared)
    set_module_trainable(model.ts, not freeze_ts)
    if bool(model_cfg.get("freeze_unused_ts_final_pair_to_atom", True)):
        freeze_unused_ts_final_pair_to_atom(model)
    set_module_trainable(model.reaction_center_head, False)
    set_module_trainable(model.quality_head, False)
    set_module_trainable(model.coord_residual_head, False)
    reactant_unimol2_encoder = getattr(model, "reactant_unimol2_encoder", None)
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
    set_module_trainable(
        model.product_bond_head,
        (not bool(model_cfg.get("freeze_product_bond_head", False))) and not delta_action,
    )
    set_module_trainable(getattr(model, "product_delta_head", None), delta_action)
    set_module_trainable(getattr(model, "product_bond_state_emb", None), True)
    set_module_trainable(
        getattr(model, "product_delta_state_proj", None),
        delta_action and str(getattr(model, "product_delta_state_mode", "discrete")) == "continuous",
    )
    set_module_trainable(getattr(model, "product_ts_distance_proj", None), True)
    set_module_trainable(getattr(model, "product_ts_hidden_proj", None), True)
    set_module_trainable(getattr(model, "product_ts_delta_proj", None), True)
    set_module_trainable(getattr(model, "product_enzyme_adapter", None), True)
    set_module_trainable(getattr(model, "product_atom_source_adapter", None), True)
    set_module_trainable(getattr(model, "product_smiles_token_encoder", None), True)
    set_module_trainable(getattr(model, "product_token_ts_distance_proj", None), True)
    set_module_trainable(getattr(model, "product_token_ts_delta_proj", None), True)
    set_module_trainable(getattr(model, "product_token_enzyme_pair_proj", None), True)
    set_module_trainable(getattr(model, "product_token_enzyme_ee_pair_proj", None), True)
    set_module_trainable(getattr(model, "product_rc_head", None), True)
    set_module_trainable(getattr(model, "product_charge_head", None), True)
    set_module_trainable(getattr(model, "product_change_count_head", None), True)
    set_module_trainable(getattr(model, "product_degree_change_head", None), True)
    set_module_trainable(getattr(model, "product_quality_head", None), True)
    set_module_trainable(getattr(model, "product_editset_decoder", None), True)
    set_module_trainable(getattr(model, "product_ar_edit_decoder", None), True)
    set_module_trainable(getattr(model, "product_component_selector", None), True)
    set_module_trainable(getattr(model, "product_smiles_decoder", None), True)
    set_module_trainable(getattr(model, "product_set_edit_decoder", None), True)
    product_ar_decoder = getattr(model, "product_ar_edit_decoder", None)
    if product_ar_decoder is not None and bool(model_cfg.get("freeze_product_ar_quality_head", False)):
        set_module_trainable(getattr(product_ar_decoder, "quality_head", None), False)
    set_module_trainable(getattr(model, "product_geometry_head", None), True)
    set_module_trainable(getattr(model, "product_bond_condition_proj", None), True)
    if model.product_encoder is not None:
        trainable = bool(unfreeze_copy and (warmup_mode == "lr" or step >= warmup))
        set_module_trainable(model.product_encoder, trainable)
        if bool(model_cfg.get("freeze_product_encoder_noise_head", True)):
            set_module_trainable(getattr(model.product_encoder, "noise_head", None), False)
    train_prefixes_raw = model_cfg.get("train_product_parameter_prefixes", None)
    if train_prefixes_raw:
        if not isinstance(train_prefixes_raw, (list, tuple)):
            raise ValueError("model.train_product_parameter_prefixes must be a list of parameter-name prefixes")
        train_prefixes = tuple(str(prefix) for prefix in train_prefixes_raw if str(prefix))
        for name, param in model.named_parameters():
            if name.startswith("product_"):
                param.requires_grad = any(name.startswith(prefix) for prefix in train_prefixes)
        if model.product_encoder is not None and bool(model_cfg.get("freeze_product_encoder_noise_head", True)):
            set_module_trainable(getattr(model.product_encoder, "noise_head", None), False)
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
    if model.product_encoder is not None:
        model.sync_product_encoder_from_ts()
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
    current_by_prefix = {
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
    if model.product_encoder is not None and any(prefix == "ts." or prefix.startswith("ts.") for prefix in prefixes):
        model.sync_product_encoder_from_ts()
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
    frozen_prefixes: tuple[str, ...] = ("memory.", "ts.", "ts_feasibility_head."),
    verify_frozen_content: bool = True,
    expected_sha256: str | None = None,
    expected_step: int | None = None,
    expected_key_count: int | None = None,
    expected_inventory_sha256: str | None = None,
    require_complete_prefix_load: bool = False,
) -> dict[str, Any]:
    checkpoint_path = path.expanduser().resolve(strict=True)
    if expected_sha256:
        actual_sha256 = _sha256_file(checkpoint_path)
        if actual_sha256 != str(expected_sha256).lower():
            raise RuntimeError(
                "Product initializer SHA256 mismatch: "
                f"actual={actual_sha256} expected={expected_sha256}"
            )
    else:
        actual_sha256 = _sha256_file(checkpoint_path)
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(ckpt, dict) or not isinstance(ckpt.get("model"), dict):
        raise RuntimeError("Product initializer is not a model checkpoint")
    checkpoint_step = int(ckpt.get("step", -1))
    checkpoint_best_step = int(ckpt.get("best_step", checkpoint_step))
    if expected_step is not None and (
        checkpoint_step != int(expected_step)
        or checkpoint_best_step != checkpoint_step
    ):
        raise RuntimeError(
            "Product initializer step mismatch: "
            f"step={checkpoint_step} best_step={checkpoint_best_step} "
            f"expected={expected_step}"
        )
    embedded_cfg = ckpt.get("config")
    if expected_step is not None and (
        not isinstance(embedded_cfg, dict)
        or embedded_cfg.get("train", {}).get("task") != "product_smiles"
    ):
        raise RuntimeError(
            "audited public Product initializer lacks train.task=product_smiles"
        )
    raw_source = ckpt["model"]
    source: dict[str, torch.Tensor] = {}
    for raw_name, tensor in raw_source.items():
        clean_name = str(raw_name).removeprefix("module.")
        if clean_name in source:
            raise RuntimeError(
                f"duplicate normalized Product initializer key: {clean_name}"
            )
        if not torch.is_tensor(tensor):
            raise RuntimeError(
                f"Product initializer value is not a tensor: {clean_name}"
            )
        source[clean_name] = tensor
    current = model.state_dict()
    selected_source = {
        name: tensor
        for name, tensor in source.items()
        if any(name.startswith(prefix) for prefix in PRODUCT_CHECKPOINT_PREFIXES)
        and not (
            skip_prefixes
            and any(name.startswith(prefix) for prefix in skip_prefixes)
        )
    }
    inventory_digest = hashlib.sha256()
    for name in sorted(selected_source):
        tensor = selected_source[name]
        inventory_digest.update(
            f"{name}|{tuple(tensor.shape)}|{tensor.dtype}\n".encode("utf-8")
        )
    inventory_sha256 = inventory_digest.hexdigest()
    if expected_key_count is not None and len(selected_source) != int(
        expected_key_count
    ):
        raise RuntimeError(
            "Product initializer public key count mismatch: "
            f"actual={len(selected_source)} expected={expected_key_count}"
        )
    if (
        expected_inventory_sha256
        and inventory_sha256 != str(expected_inventory_sha256).lower()
    ):
        raise RuntimeError(
            "Product initializer public key inventory mismatch: "
            f"actual={inventory_sha256} expected={expected_inventory_sha256}"
        )
    filtered: dict[str, torch.Tensor] = {}
    skipped_shape = 0
    skipped_prefix = 0
    skipped_config = 0
    incompatible: list[dict[str, Any]] = []
    for clean_name, tensor in source.items():
        if not any(clean_name.startswith(prefix) for prefix in PRODUCT_CHECKPOINT_PREFIXES):
            skipped_prefix += 1
            continue
        if skip_prefixes and any(clean_name.startswith(prefix) for prefix in skip_prefixes):
            skipped_config += 1
            continue
        if clean_name not in current or tuple(current[clean_name].shape) != tuple(tensor.shape):
            skipped_shape += 1
            incompatible.append(
                {
                    "name": clean_name,
                    "checkpoint_shape": tuple(tensor.shape),
                    "model_shape": (
                        tuple(current[clean_name].shape)
                        if clean_name in current
                        else None
                    ),
                }
            )
            continue
        filtered[clean_name] = tensor
    if require_complete_prefix_load and (
        incompatible or len(filtered) != len(selected_source)
    ):
        raise RuntimeError(
            "Product initializer did not load its complete selected Product "
            f"prefix inventory: selected={len(selected_source)} "
            f"loaded={len(filtered)} incompatible={incompatible[:16]}"
        )
    if any(any(name.startswith(prefix) for prefix in frozen_prefixes) for name in filtered):
        raise RuntimeError("Product-only checkpoint filtering selected a frozen parameter")
    frozen_hash_before = hash_named_parameters(model, frozen_prefixes) if verify_frozen_content else None
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    if verify_frozen_content:
        frozen_hash_after = hash_named_parameters(model, frozen_prefixes)
        if frozen_hash_before != frozen_hash_after:
            raise RuntimeError(f"Product checkpoint load changed frozen parameters for prefixes={frozen_prefixes}")
    rank0_print(
        rank,
        (
            f"loaded Product-only weights from {checkpoint_path}; loaded={len(filtered)} "
            f"skipped_prefix={skipped_prefix} skipped_config={skipped_config} skipped_shape={skipped_shape} "
            f"missing={len(missing)} unexpected={len(unexpected)}"
        ),
    )
    return {
        "path": str(checkpoint_path),
        "sha256": actual_sha256,
        "step": checkpoint_step,
        "best_step": checkpoint_best_step,
        "selected_key_count": len(selected_source),
        "loaded_key_count": len(filtered),
        "inventory_sha256": inventory_sha256,
        "complete_prefix_load": not incompatible
        and len(filtered) == len(selected_source),
        "skipped_shape": skipped_shape,
    }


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


def add_product_bond_diffusion_metrics(
    metrics: dict[str, torch.Tensor],
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    if "product_bond_state" in out and "P_bond_type_matrix" in batch:
        state_raw = out["product_bond_state"].to(device=out["product_bond_logits"].device)
        valid = make_offdiag_mask(batch["R_atom_mask"].to(device=state_raw.device))
        if "bond_valid_mask" in batch:
            valid = valid & batch["bond_valid_mask"].to(device=state_raw.device).bool()
        denom = valid.sum().to(dtype=out["product_bond_logits"].dtype).clamp_min(1.0)
        if "product_delta_target" in out:
            target = out["product_delta_target"].to(device=state_raw.device).long()
            if state_raw.ndim == 4:
                keep = torch.zeros((*state_raw.shape[:-1], 1), device=state_raw.device, dtype=state_raw.dtype)
                state = torch.cat([keep, state_raw], dim=-1).argmax(dim=-1).long()
                metrics["product_delta_state_edit_mass"] = (
                    state_raw.abs().sum(dim=-1) * valid.to(dtype=state_raw.dtype)
                ).sum().to(dtype=out["product_bond_logits"].dtype) / denom
            else:
                state = state_raw.long()
            metrics["product_delta_state_corruption_rate"] = (
                ((state != target) & valid).sum().to(dtype=out["product_bond_logits"].dtype) / denom
            )
            metrics["product_delta_state_edit_rate"] = (
                ((state > 0) & valid).sum().to(dtype=out["product_bond_logits"].dtype) / denom
            )
        else:
            state = state_raw.long()
            target = batch["P_bond_type_matrix"].to(device=state.device).long()
            metrics["product_bond_corruption_rate"] = ((state != target) & valid).sum().to(dtype=out["product_bond_logits"].dtype) / denom
    if "product_bond_keep_prob" in out:
        metrics["product_bond_keep_prob"] = out["product_bond_keep_prob"].to(dtype=out["product_bond_logits"].dtype).mean()
    if "product_ts_guidance_used" in out:
        metrics["product_ts_guidance_used"] = out["product_ts_guidance_used"].to(dtype=out["product_bond_logits"].dtype)
    return metrics


def ensure_product_ar_batch_labels(
    batch: dict[str, Any],
    product_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
) -> dict[str, Any]:
    return ensure_dense_product_ar_labels(batch, **_product_ar_label_kwargs(product_cfg, model_cfg))


def _connected_components_from_adjacency(adj: torch.Tensor, valid: torch.Tensor) -> list[list[int]]:
    valid_cpu = valid.detach().cpu().bool()
    adj_cpu = adj.detach().cpu().bool()
    active = [int(i) for i in torch.nonzero(valid_cpu, as_tuple=False).flatten().tolist()]
    active_set = set(active)
    seen: set[int] = set()
    comps: list[list[int]] = []
    for start in active:
        if start in seen:
            continue
        stack = [start]
        seen.add(start)
        comp: list[int] = []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            nbrs = torch.nonzero(adj_cpu[cur], as_tuple=False).flatten().tolist()
            for raw in nbrs:
                nxt = int(raw)
                if nxt in active_set and nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        comps.append(sorted(comp))
    return comps


def _component_tensors_from_graph(
    *,
    adjacency: torch.Tensor,
    atom_valid: torch.Tensor,
    product_present: torch.Tensor | None,
    formed_atom_mask: torch.Tensor,
) -> dict[str, Any]:
    comps = _connected_components_from_adjacency(adjacency, atom_valid)
    if not comps:
        comps = [[int(i)] for i in torch.nonzero(atom_valid.detach().cpu().bool(), as_tuple=False).flatten().tolist()]
    n = int(atom_valid.shape[0])
    comp_count = max(1, len(comps))
    masks = torch.zeros((comp_count, n), dtype=torch.bool, device=atom_valid.device)
    features = torch.zeros((comp_count, 2), dtype=torch.float32, device=atom_valid.device)
    valid = torch.zeros((comp_count,), dtype=torch.bool, device=atom_valid.device)
    product_counts = torch.zeros((comp_count,), dtype=torch.long, device=atom_valid.device)
    active_count = int(atom_valid.detach().bool().sum().item())
    denom = float(max(active_count, 1))
    for cidx, comp in enumerate(comps):
        idx = torch.as_tensor(comp, device=atom_valid.device, dtype=torch.long)
        masks[cidx, idx] = True
        valid[cidx] = True
        features[cidx, 0] = float(len(comp)) / denom
        features[cidx, 1] = 1.0 if bool((formed_atom_mask[idx]).any().item()) else 0.0
        if product_present is not None:
            product_counts[cidx] = int(product_present[idx].to(dtype=torch.long).sum().item())
    sizes = masks.to(dtype=torch.long).sum(dim=-1)
    largest_idx = int(sizes.argmax().item()) if int(sizes.numel()) else 0
    if product_present is not None and bool((product_counts > 0).any().item()):
        target_idx = int(product_counts.argmax().item())
        gold_component_count = int((product_counts > 0).sum().item())
        has_target = True
    else:
        target_idx = largest_idx
        gold_component_count = 0
        has_target = False
    return {
        "masks": masks,
        "features": features,
        "valid": valid,
        "target_idx": target_idx,
        "largest_idx": largest_idx,
        "target_is_largest": target_idx == largest_idx,
        "gold_component_count": gold_component_count,
        "has_target": has_target,
        "components": comps,
    }


def add_product_component_batch_labels(
    batch: dict[str, Any],
    product_cfg: dict[str, Any],
) -> dict[str, Any]:
    if not bool(product_cfg.get("component_selection", product_cfg.get("use_product_component_selector", False))):
        return batch
    required = ("R_atom_mask", "R_bond_type_matrix", "product_ar_action_type", "product_ar_atom_i", "product_ar_atom_j", "product_ar_value", "product_ar_valid_mask")
    if not all(key in batch for key in required):
        return batch
    atom_mask = batch["R_atom_mask"].bool()
    reactant_bond = batch["R_bond_type_matrix"].long()
    product_present_raw = batch.get("product_atom_present_mask")
    product_present = product_present_raw.bool() & atom_mask if torch.is_tensor(product_present_raw) else None
    action = batch["product_ar_action_type"].long()
    atom_i = batch["product_ar_atom_i"].long()
    atom_j = batch["product_ar_atom_j"].long()
    value = batch["product_ar_value"].long()
    valid_steps = batch["product_ar_valid_mask"].bool()
    bsz, n = atom_mask.shape
    max_components = n
    comp_mask = torch.zeros((bsz, max_components, n), dtype=torch.bool, device=atom_mask.device)
    comp_features = torch.zeros((bsz, max_components, 2), dtype=torch.float32, device=atom_mask.device)
    comp_valid = torch.zeros((bsz, max_components), dtype=torch.bool, device=atom_mask.device)
    comp_target = torch.zeros((bsz,), dtype=torch.long, device=atom_mask.device)
    comp_largest = torch.zeros((bsz,), dtype=torch.long, device=atom_mask.device)
    comp_target_is_largest = torch.zeros((bsz,), dtype=torch.bool, device=atom_mask.device)
    comp_has_target = torch.zeros((bsz,), dtype=torch.bool, device=atom_mask.device)
    comp_gold_count = torch.zeros((bsz,), dtype=torch.float32, device=atom_mask.device)
    for bidx in range(bsz):
        adj = (reactant_bond[bidx] > 0) & atom_mask[bidx].view(-1, 1) & atom_mask[bidx].view(1, -1)
        adj = adj.clone()
        formed_atoms = torch.zeros((n,), dtype=torch.bool, device=atom_mask.device)
        step_ids = torch.nonzero(valid_steps[bidx] & (action[bidx] == AR_ACTION_BOND), as_tuple=False).flatten()
        for raw_sidx in step_ids.tolist():
            ai = int(atom_i[bidx, raw_sidx].clamp(0, max(0, n - 1)).item())
            aj = int(atom_j[bidx, raw_sidx].clamp(0, max(0, n - 1)).item())
            if ai == aj or not (bool(atom_mask[bidx, ai]) and bool(atom_mask[bidx, aj])):
                continue
            old_val = int(reactant_bond[bidx, ai, aj].clamp(0, 4).item())
            new_val = int(value[bidx, raw_sidx].clamp(0, 4).item())
            adj[ai, aj] = new_val > 0
            adj[aj, ai] = new_val > 0
            if old_val == 0 and new_val > 0:
                formed_atoms[ai] = True
                formed_atoms[aj] = True
        row = _component_tensors_from_graph(
            adjacency=adj,
            atom_valid=atom_mask[bidx],
            product_present=product_present[bidx] if product_present is not None else None,
            formed_atom_mask=formed_atoms,
        )
        c = min(max_components, int(row["valid"].shape[0]))
        comp_mask[bidx, :c] = row["masks"][:c]
        comp_features[bidx, :c] = row["features"][:c]
        comp_valid[bidx, :c] = row["valid"][:c]
        comp_target[bidx] = min(int(row["target_idx"]), c - 1)
        comp_largest[bidx] = min(int(row["largest_idx"]), c - 1)
        comp_target_is_largest[bidx] = bool(row["target_is_largest"])
        comp_has_target[bidx] = bool(row["has_target"])
        comp_gold_count[bidx] = float(row["gold_component_count"])
    batch["product_component_atom_mask"] = comp_mask
    batch["product_component_features"] = comp_features
    batch["product_component_valid_mask"] = comp_valid
    batch["product_component_target"] = comp_target
    batch["product_component_largest_idx"] = comp_largest
    batch["product_component_target_is_largest"] = comp_target_is_largest
    batch["product_component_has_target"] = comp_has_target
    batch["product_component_gold_components"] = comp_gold_count
    return batch


def _product_ar_label_kwargs(product_cfg: dict[str, Any], model_cfg: dict[str, Any]) -> dict[str, Any]:
    max_steps = int(
        product_cfg.get(
            "product_ar_max_steps",
            model_cfg.get("product_ar_max_steps", product_cfg.get("ar_max_steps", 64)),
        )
        or 64
    )
    return {
        "max_steps": max_steps,
        "charge_min": int(model_cfg.get("product_charge_min", -4)),
        "charge_max": int(model_cfg.get("product_charge_max", 4)),
        "include_atom_edits": bool(product_cfg.get("include_atom_edits", True)),
        "label_source": str(product_cfg.get("label_source", product_cfg.get("product_ar_label_source", "dense"))),
        "include_chiral_edits": bool(product_cfg.get("include_chiral_edits", True)),
        "include_stereo_edits": bool(product_cfg.get("include_stereo_edits", True)),
        "include_explicit_h_edits": bool(product_cfg.get("include_explicit_h_edits", True)),
        "explicit_h_max": int(
            product_cfg.get(
                "explicit_h_max",
                int(model_cfg.get("product_ar_num_explicit_h_classes", 8)) - 1,
            )
        ),
        "require_mapped": bool(product_cfg.get("require_mapped_ar_labels", False)),
        "strict_max_steps": bool(product_cfg.get("strict_max_steps", True)),
        "flat_pair_tokens": bool(
            product_cfg.get("flat_pair_tokens", product_cfg.get("product_ar_pair_token", model_cfg.get("product_ar_pair_token", False)))
        ),
        "canonical_order": bool(product_cfg.get("canonical_order", product_cfg.get("product_ar_canonical_order", False))),
        "edit_order_mode": str(product_cfg.get("product_ar_edit_order_mode", "atommap_first") or "atommap_first"),
        "bond_atom_order_mode": str(product_cfg.get("bond_atom_order_mode", "none") or "none"),
        "value_as_head": bool(product_cfg.get("product_ar_value_as_head", model_cfg.get("product_ar_value_as_head", False))),
    }


def _product_ar_scheduled_sampling_prob(
    product_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    step: int,
) -> float:
    spec = product_cfg.get("product_ar_scheduled_sampling", product_cfg.get("scheduled_sampling"))
    if spec is None:
        spec = train_cfg.get("product_ar_scheduled_sampling")
    if isinstance(spec, bool):
        if not spec:
            return 0.0
        spec = {}
    if spec is None:
        spec = {}
    if not isinstance(spec, dict):
        return float(spec)
    if spec.get("enabled") is False:
        return 0.0
    max_prob = float(
        spec.get(
            "max_prob",
            spec.get(
                "prob",
                product_cfg.get(
                    "product_ar_scheduled_sampling_max_prob",
                    train_cfg.get("product_ar_scheduled_sampling_max_prob", 0.0),
                ),
            ),
        )
        or 0.0
    )
    if max_prob <= 0.0:
        return 0.0
    start = int(spec.get("start_step", product_cfg.get("product_ar_scheduled_sampling_start_step", 0)) or 0)
    if "end_step" in spec or "product_ar_scheduled_sampling_end_step" in product_cfg:
        end = int(spec.get("end_step", product_cfg.get("product_ar_scheduled_sampling_end_step", start)) or start)
    else:
        ramp = int(
            spec.get(
                "ramp_steps",
                product_cfg.get(
                    "product_ar_scheduled_sampling_ramp_steps",
                    train_cfg.get("product_ar_scheduled_sampling_ramp_steps", 0),
                ),
            )
            or 0
        )
        end = start + max(0, ramp)
    if int(step) < start:
        return 0.0
    if end <= start:
        return max(0.0, min(1.0, max_prob))
    frac = min(1.0, max(0.0, float(int(step) - start) / float(end - start)))
    return max(0.0, min(1.0, max_prob * frac))


class ProductARLabelCollate:
    def __init__(self, product_cfg: dict[str, Any], model_cfg: dict[str, Any]) -> None:
        self.label_kwargs = _product_ar_label_kwargs(product_cfg, model_cfg)
        self.cache = ProductARLabelCache.from_config(product_cfg, self.label_kwargs)

    def __call__(self, samples: list[dict[str, Any]]) -> dict[str, Any]:
        batch = q15_stage1_collate(samples)
        if self.cache is not None:
            cached = self._cached_label_rows(samples)
            if cached is not None:
                _stack_product_ar_label_rows(batch, cached)
                return ensure_dense_product_ar_labels(batch, **self.label_kwargs)
        return ensure_dense_product_ar_labels(batch, **self.label_kwargs)

    def _cached_label_rows(self, samples: list[dict[str, Any]]) -> list[dict[str, torch.Tensor]] | None:
        assert self.cache is not None
        rxns: list[str] = []
        for sample in samples:
            rxn = str(sample.get("mapped_reaction_smiles", "") or "").strip()
            if not rxn:
                return None
            rxns.append(rxn)
        batch_cached = self.cache.get_many(rxns)
        rows: list[dict[str, torch.Tensor]] = []
        for sample, rxn in zip(samples, rxns, strict=True):
            row = batch_cached.get(rxn)
            if row is None:
                single = q15_stage1_collate([sample])
                labelled = ensure_dense_product_ar_labels(single, **self.label_kwargs)
                row = _extract_product_ar_label_row(labelled, 0)
                self.cache.put(rxn, row)
            rows.append(row)
        return rows


PRODUCT_AR_COMPOSITE_LABEL_KEYS = (
    "product_ar_action_type",
    "product_ar_atom_i",
    "product_ar_atom_j",
    "product_ar_value",
    "product_ar_valid_mask",
    "product_ar_edit_count",
    "product_ar_has_supervision",
    "product_ar_mapped_label_available",
    "product_ar_mapped_label_success",
)


def _ar_label_cache_metadata(label_kwargs: dict[str, Any]) -> dict[str, Any]:
    return {
        "version": 1,
        "format": "product_ar_composite_labels",
        "label_kwargs": {
            key: label_kwargs[key]
            for key in sorted(label_kwargs)
            if key
            not in {
                # Flat labels are intentionally rebuilt per batch because pair
                # token ids depend on the padded atom dimension of that batch.
                "flat_pair_tokens",
            }
        },
    }


def _normalise_ar_cache_mode(value: Any) -> str:
    if value is None:
        mode = "readwrite"
    elif isinstance(value, str) and not value.strip():
        mode = "readwrite"
    else:
        mode = str(value).strip().lower().replace("_", "-")
    if mode in {"off", "false", "none", "disabled", "disable"}:
        return "off"
    if mode in {"read", "readonly", "read-only", "ro"}:
        return "readonly"
    if mode in {"write", "readwrite", "read-write", "rw", "true", "enabled", "enable"}:
        return "readwrite"
    raise ValueError(f"unsupported Product AR label cache mode: {value}")


class ProductARLabelCache:
    """SQLite-backed cache for expensive mapped-SMILES Product AR labels.

    The cache stores only composite edit labels.  Flattened labels are rebuilt
    after collation because flat pair ids are encoded with the current batch's
    padded atom count.
    """

    def __init__(self, path: Path, *, label_kwargs: dict[str, Any], mode: str = "readwrite") -> None:
        self.path = Path(path)
        self.mode = _normalise_ar_cache_mode(mode)
        self.metadata = _ar_label_cache_metadata(label_kwargs)
        meta_text = json.dumps(self.metadata, sort_keys=True, separators=(",", ":"))
        self.meta_hash = hashlib.sha256(meta_text.encode("utf-8")).hexdigest()
        self._conn: sqlite3.Connection | None = None

    @classmethod
    def from_config(
        cls,
        product_cfg: dict[str, Any],
        label_kwargs: dict[str, Any],
    ) -> "ProductARLabelCache | None":
        raw_path = (
            product_cfg.get("ar_label_cache_path")
            or product_cfg.get("product_ar_label_cache_path")
            or product_cfg.get("ar_label_cache")
        )
        mode = _normalise_ar_cache_mode(
            product_cfg.get("ar_label_cache_mode", product_cfg.get("product_ar_label_cache_mode", "readwrite"))
        )
        if mode == "off" or not raw_path:
            return None
        if str(label_kwargs.get("label_source", "")).lower() not in {"mapped", "mapped_smiles", "b0", "gold_edits"}:
            return None
        return cls(Path(str(raw_path)), label_kwargs=label_kwargs, mode=mode)

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_conn"] = None
        return state

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def _connect(self) -> sqlite3.Connection | None:
        if self._conn is not None:
            return self._conn
        if self.mode == "readonly" and not self.path.exists():
            return None
        if self.mode == "readwrite":
            self.path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.path), timeout=60.0, isolation_level=None)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=60000")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS labels ("
                "cache_key TEXT PRIMARY KEY, "
                "meta_hash TEXT NOT NULL, "
                "rxn_hash TEXT NOT NULL, "
                "payload BLOB NOT NULL"
                ")"
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_labels_meta ON labels(meta_hash)")
        else:
            uri = f"file:{self.path.as_posix()}?mode=ro"
            conn = sqlite3.connect(uri, timeout=60.0, isolation_level=None, uri=True)
            conn.execute("PRAGMA busy_timeout=60000")
            conn.execute("PRAGMA query_only=ON")
            conn.execute("PRAGMA temp_store=MEMORY")
            conn.execute("PRAGMA mmap_size=34359738368")
        self._conn = conn
        return conn

    def key_for_reaction(self, mapped_reaction_smiles: str) -> tuple[str, str]:
        rxn_hash = hashlib.sha256(str(mapped_reaction_smiles).encode("utf-8")).hexdigest()
        cache_key = hashlib.sha256(f"{self.meta_hash}:{rxn_hash}".encode("utf-8")).hexdigest()
        return cache_key, rxn_hash

    def get(self, mapped_reaction_smiles: str) -> dict[str, torch.Tensor] | None:
        conn = self._connect()
        if conn is None:
            return None
        cache_key, _rxn_hash = self.key_for_reaction(mapped_reaction_smiles)
        row = conn.execute(
            "SELECT payload FROM labels WHERE cache_key=? AND meta_hash=?",
            (cache_key, self.meta_hash),
        ).fetchone()
        if row is None:
            return None
        return _unpack_product_ar_label_row(row[0])

    def get_many(self, mapped_reaction_smiles: list[str]) -> dict[str, dict[str, torch.Tensor]]:
        conn = self._connect()
        if conn is None or not mapped_reaction_smiles:
            return {}
        key_to_rxns: dict[str, list[str]] = {}
        for rxn in mapped_reaction_smiles:
            cache_key, _rxn_hash = self.key_for_reaction(rxn)
            key_to_rxns.setdefault(cache_key, []).append(rxn)
        found: dict[str, dict[str, torch.Tensor]] = {}
        keys = list(key_to_rxns)
        chunk_size = 500
        for start in range(0, len(keys), chunk_size):
            chunk = keys[start : start + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            rows = conn.execute(
                f"SELECT cache_key, payload FROM labels WHERE meta_hash=? AND cache_key IN ({placeholders})",
                (self.meta_hash, *chunk),
            ).fetchall()
            for cache_key, payload in rows:
                labels = _unpack_product_ar_label_row(payload)
                for rxn in key_to_rxns.get(str(cache_key), []):
                    found[rxn] = labels
        return found

    def put(self, mapped_reaction_smiles: str, labels: dict[str, torch.Tensor]) -> None:
        if self.mode != "readwrite":
            return
        conn = self._connect()
        if conn is None:
            return
        cache_key, rxn_hash = self.key_for_reaction(mapped_reaction_smiles)
        payload = _pack_product_ar_label_row(labels)
        conn.execute(
            "INSERT OR REPLACE INTO labels(cache_key, meta_hash, rxn_hash, payload) VALUES (?, ?, ?, ?)",
            (cache_key, self.meta_hash, rxn_hash, sqlite3.Binary(payload)),
        )

    def put_many(self, rows: list[tuple[str, dict[str, torch.Tensor]]]) -> None:
        if self.mode != "readwrite" or not rows:
            return
        conn = self._connect()
        if conn is None:
            return
        payload_rows = []
        for mapped_reaction_smiles, labels in rows:
            cache_key, rxn_hash = self.key_for_reaction(mapped_reaction_smiles)
            payload_rows.append((cache_key, self.meta_hash, rxn_hash, sqlite3.Binary(_pack_product_ar_label_row(labels))))
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.executemany(
                "INSERT OR REPLACE INTO labels(cache_key, meta_hash, rxn_hash, payload) VALUES (?, ?, ?, ?)",
                payload_rows,
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

    def put_payload_many(self, rows: list[tuple[str, str, bytes]]) -> None:
        if self.mode != "readwrite" or not rows:
            return
        conn = self._connect()
        if conn is None:
            return
        payload_rows = [
            (str(cache_key), self.meta_hash, str(rxn_hash), sqlite3.Binary(payload))
            for cache_key, rxn_hash, payload in rows
        ]
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.executemany(
                "INSERT OR REPLACE INTO labels(cache_key, meta_hash, rxn_hash, payload) VALUES (?, ?, ?, ?)",
                payload_rows,
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

    def existing_keys_for_reactions(self, mapped_reaction_smiles: list[str]) -> set[str]:
        conn = self._connect()
        if conn is None or not mapped_reaction_smiles:
            return set()
        keys = [self.key_for_reaction(rxn)[0] for rxn in mapped_reaction_smiles]
        found: set[str] = set()
        chunk_size = 500
        for start in range(0, len(keys), chunk_size):
            chunk = keys[start : start + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            query = f"SELECT cache_key FROM labels WHERE meta_hash=? AND cache_key IN ({placeholders})"
            for (cache_key,) in conn.execute(query, (self.meta_hash, *chunk)):
                found.add(str(cache_key))
        return found


def _extract_product_ar_label_row(batch: dict[str, Any], row_idx: int) -> dict[str, torch.Tensor]:
    row: dict[str, torch.Tensor] = {}
    for key in PRODUCT_AR_COMPOSITE_LABEL_KEYS:
        if key not in batch:
            continue
        value = batch[key]
        if not torch.is_tensor(value):
            continue
        row[key] = value[int(row_idx)].detach().cpu().clone()
    return row


def _pack_product_ar_label_row(labels: dict[str, torch.Tensor]) -> bytes:
    payload: dict[str, np.ndarray] = {}
    for key in PRODUCT_AR_COMPOSITE_LABEL_KEYS:
        value = labels.get(key)
        if value is None:
            continue
        payload[key] = value.detach().cpu().numpy()
    buffer = io.BytesIO()
    np.savez(buffer, **payload)
    return buffer.getvalue()


def _unpack_product_ar_label_row(payload: bytes) -> dict[str, torch.Tensor]:
    row: dict[str, torch.Tensor] = {}
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        for key in data.files:
            row[key] = torch.from_numpy(np.asarray(data[key])).clone()
    return row


def _stack_product_ar_label_rows(batch: dict[str, Any], rows: list[dict[str, torch.Tensor]]) -> None:
    if not rows:
        return
    for key in PRODUCT_AR_COMPOSITE_LABEL_KEYS:
        values = [row[key] for row in rows if key in row]
        if len(values) != len(rows):
            continue
        batch[key] = torch.stack(values, dim=0)


def _mapped_reaction_from_record(record: dict[str, Any]) -> str:
    for key in ("mapped_reaction_smiles", "mapped_rxn", "mapped", "reaction_smiles_mapped"):
        value = record.get(key)
        if value is not None:
            text = str(value).strip()
            if text:
                return text
    reactants = str(record.get("reactant_mapped_smiles") or record.get("reactants_mapped") or "").strip()
    products = str(record.get("product_mapped_smiles") or record.get("products_mapped") or "").strip()
    if reactants and products:
        return f"{reactants}>>{products}"
    return ""


def _mapped_reactions_from_dataset(dataset: Dataset) -> list[str] | None:
    if isinstance(dataset, Subset):
        base = dataset.dataset
        records = getattr(base, "records", None)
        if records is not None:
            return [_mapped_reaction_from_record(records[int(idx)]) for idx in dataset.indices]
        return None
    records = getattr(dataset, "records", None)
    if records is not None:
        return [_mapped_reaction_from_record(record) for record in records]
    return None


def _failure_product_ar_label_row(max_steps: int, *, mapped_available: bool) -> dict[str, torch.Tensor]:
    steps = int(max_steps)
    return {
        "product_ar_action_type": torch.full((steps,), AR_ACTION_STOP, dtype=torch.long),
        "product_ar_atom_i": torch.zeros((steps,), dtype=torch.long),
        "product_ar_atom_j": torch.zeros((steps,), dtype=torch.long),
        "product_ar_value": torch.zeros((steps,), dtype=torch.long),
        "product_ar_valid_mask": torch.zeros((steps,), dtype=torch.bool),
        "product_ar_edit_count": torch.tensor(0, dtype=torch.long),
        "product_ar_has_supervision": torch.tensor(False, dtype=torch.bool),
        "product_ar_mapped_label_available": torch.tensor(bool(mapped_available), dtype=torch.bool),
        "product_ar_mapped_label_success": torch.tensor(False, dtype=torch.bool),
    }


def _product_ar_label_row_from_mapped_reaction(
    mapped_reaction_smiles: str,
    label_kwargs: dict[str, Any],
) -> dict[str, torch.Tensor]:
    max_steps = int(label_kwargs["max_steps"])
    rxn = str(mapped_reaction_smiles or "").strip()
    if not rxn:
        if bool(label_kwargs.get("require_mapped", False)):
            raise RuntimeError("missing mapped_reaction_smiles for Product AR label cache row")
        return _failure_product_ar_label_row(max_steps, mapped_available=False)
    try:
        edits, map_to_axis = gold_edits_from_mapped_reaction(
            rxn,
            charge_min=int(label_kwargs.get("charge_min", -4)),
            charge_max=int(label_kwargs.get("charge_max", 4)),
            include_atom_edits=bool(label_kwargs.get("include_atom_edits", True)),
            include_chiral_edits=bool(label_kwargs.get("include_chiral_edits", True)),
            include_stereo_edits=bool(label_kwargs.get("include_stereo_edits", True)),
            include_explicit_h_edits=bool(label_kwargs.get("include_explicit_h_edits", True)),
            explicit_h_max=int(label_kwargs.get("explicit_h_max", 7)),
            include_stop=True,
            canonical_order=bool(label_kwargs.get("canonical_order", False)),
        )
        tensors = edits_to_ar_tensors(
            edits,
            map_to_axis,
            max_steps=max_steps,
            device=torch.device("cpu"),
            strict_max_steps=bool(label_kwargs.get("strict_max_steps", True)),
            bond_atom_order_mode=str(label_kwargs.get("bond_atom_order_mode", "none") or "none"),
            bond_atom_order_salt=rxn,
        )
    except Exception:
        if bool(label_kwargs.get("require_mapped", False)):
            raise
        return _failure_product_ar_label_row(max_steps, mapped_available=True)
    tensors["product_ar_edit_count"] = torch.tensor(int(tensors["product_ar_valid_mask"].sum().item()), dtype=torch.long)
    tensors["product_ar_has_supervision"] = torch.tensor(True, dtype=torch.bool)
    tensors["product_ar_mapped_label_available"] = torch.tensor(True, dtype=torch.bool)
    tensors["product_ar_mapped_label_success"] = torch.tensor(True, dtype=torch.bool)
    return tensors


def _build_product_ar_cache_chunk(args: tuple[list[str], dict[str, Any]]) -> list[tuple[str, dict[str, torch.Tensor]]]:
    rxns, label_kwargs = args
    rows: list[tuple[str, dict[str, torch.Tensor]]] = []
    for rxn in rxns:
        rows.append((rxn, _product_ar_label_row_from_mapped_reaction(rxn, label_kwargs)))
    return rows


def _build_product_ar_cache_payload_chunk(args: tuple[list[str], dict[str, Any], str]) -> list[tuple[str, str, bytes]]:
    rxns, label_kwargs, meta_hash = args
    rows: list[tuple[str, str, bytes]] = []
    for rxn in rxns:
        labels = _product_ar_label_row_from_mapped_reaction(rxn, label_kwargs)
        rxn_hash = hashlib.sha256(str(rxn).encode("utf-8")).hexdigest()
        cache_key = hashlib.sha256(f"{meta_hash}:{rxn_hash}".encode("utf-8")).hexdigest()
        rows.append((cache_key, rxn_hash, _pack_product_ar_label_row(labels)))
    return rows


def _precompute_product_ar_label_cache(
    datasets: list[tuple[str, Dataset]],
    collate: ProductARLabelCollate,
    *,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    persistent_workers: bool,
    prefetch_factor: int,
    worker_init_fn: Any,
    rank: int,
) -> None:
    if collate.cache is None:
        raise RuntimeError("Product AR label cache precompute requested but product.ar_label_cache_path is not configured")
    total = 0
    started = time.time()
    rank0_print(rank, f"precomputing Product AR label cache: path={collate.cache.path} datasets={len(datasets)}")
    for name, dataset in datasets:
        if len(dataset) <= 0:
            continue
        rxns = _mapped_reactions_from_dataset(dataset)
        count = 0
        if rxns is not None:
            missing = sum(1 for rxn in rxns if not str(rxn or "").strip())
            if missing and bool(collate.label_kwargs.get("require_mapped", False)):
                raise RuntimeError(f"Product AR label cache precompute dataset={name} has {missing} rows without mapped reaction")
            rxns = [str(rxn).strip() for rxn in rxns if str(rxn or "").strip()]
            seen: set[str] = set()
            unique_rxns: list[str] = []
            for rxn in rxns:
                if rxn in seen:
                    continue
                seen.add(rxn)
                unique_rxns.append(rxn)
            existing_keys = collate.cache.existing_keys_for_reactions(unique_rxns)
            pending = [rxn for rxn in unique_rxns if collate.cache.key_for_reaction(rxn)[0] not in existing_keys]
            rank0_print(
                rank,
                "precomputing Product AR label cache dataset="
                f"{name} rows={len(rxns)} unique={len(unique_rxns)} cached={len(unique_rxns) - len(pending)} pending={len(pending)}",
            )
            chunks = [pending[start : start + max(1, int(batch_size))] for start in range(0, len(pending), max(1, int(batch_size)))]
            if int(num_workers) > 0 and len(chunks) > 1:
                with ProcessPoolExecutor(max_workers=max(1, int(num_workers))) as pool:
                    futures = [
                        pool.submit(_build_product_ar_cache_payload_chunk, (chunk, collate.label_kwargs, collate.cache.meta_hash))
                        for chunk in chunks
                    ]
                    for future in as_completed(futures):
                        rows = future.result()
                        collate.cache.put_payload_many(rows)
                        count += len(rows)
                        if count and (count % max(1, int(batch_size)) == 0):
                            rank0_print(rank, f"Product AR label cache dataset={name} wrote={count}/{len(pending)}")
            else:
                for chunk in chunks:
                    rows = _build_product_ar_cache_chunk((chunk, collate.label_kwargs))
                    collate.cache.put_many(rows)
                    count += len(rows)
                    if count and (count % max(1, int(batch_size)) == 0):
                        rank0_print(rank, f"Product AR label cache dataset={name} wrote={count}/{len(pending)}")
            count = len(rxns)
        else:
            loader = DataLoader(
                dataset,
                batch_size=max(1, int(batch_size)),
                shuffle=False,
                num_workers=max(0, int(num_workers)),
                pin_memory=bool(pin_memory),
                persistent_workers=bool(persistent_workers) and int(num_workers) > 0,
                prefetch_factor=int(prefetch_factor) if int(num_workers) > 0 else None,
                collate_fn=collate,
                worker_init_fn=worker_init_fn,
                drop_last=False,
            )
            for batch in loader:
                count += int(batch["R_atom_mask"].shape[0])
        total += count
        rank0_print(rank, f"precomputed Product AR label cache dataset={name} rows={count}")
    elapsed = max(1.0e-6, time.time() - started)
    rank0_print(rank, f"Product AR label cache precompute done: rows={total} elapsed_sec={elapsed:.1f} rows_per_sec={total / elapsed:.2f}")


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
    model_cfg = model_cfg or {}
    mode = str(
        product_cfg.get(
            "product_smiles_target_mode",
            product_cfg.get("smiles_target_mode", model_cfg.get("product_smiles_target_mode", "full_product")),
        )
        or "full_product"
    ).lower()
    aliases = {
        "mapped": "mapped_only",
        "mapped_only": "mapped_only",
        "mapped_atoms": "mapped_only",
        "mapped_atoms_only": "mapped_only",
        "current": "full_product",
        "full": "full_product",
        "full_product": "full_product",
        "all_product": "full_product",
        "all_product_atoms": "full_product",
        "mt": "full_product",
        "molecular_transformer": "full_product",
        "opennmt": "full_product",
    }
    if mode not in aliases:
        raise ValueError(f"unsupported Product SMILES target mode: {mode!r}")
    return aliases[mode]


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
    mode = str(target_mode or "full_product").lower()
    if mode == "mapped_only":
        return canonical_product_smiles_from_mapped(products_mapped, isomeric=isomeric)
    if mode == "full_product":
        return canonical_full_product_smiles_from_mapped(products_mapped, isomeric=isomeric)
    raise ValueError(f"unsupported Product SMILES target mode: {target_mode!r}")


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


def ensure_product_smiles_candidate_scorer_batch(
    batch: dict[str, Any],
    loss_cfg: dict[str, Any],
) -> dict[str, Any]:
    candidate_loss_enabled = (
        float(loss_cfg.get("lambda_product_smiles_candidate_scorer_bce", 0.0) or 0.0) > 0.0
        or float(loss_cfg.get("lambda_product_smiles_candidate_scorer_list_ce", 0.0) or 0.0) > 0.0
    )
    if not candidate_loss_enabled:
        return batch
    if "product_smiles_candidate_token_id" in batch and "product_smiles_candidate_label" in batch:
        return batch
    token_ids = batch.get("product_smiles_token_id")
    if not isinstance(token_ids, torch.Tensor):
        return batch
    tokenizer = normalize_smiles_tokenizer(loss_cfg.get("product_smiles_tokenizer", loss_cfg.get("smiles_tokenizer")))
    built = _build_product_smiles_candidate_scorer_batch(
        batch,
        loss_cfg,
        device=token_ids.device,
        max_len=int(token_ids.shape[1]),
        tokenizer=tokenizer,
    )
    if built is None:
        return batch
    candidate_ids, candidate_valid, labels, slot_mask = built
    out = dict(batch)
    out["product_smiles_candidate_token_id"] = candidate_ids
    out["product_smiles_candidate_valid_mask"] = candidate_valid
    out["product_smiles_candidate_label"] = labels
    out["product_smiles_candidate_slot_mask"] = slot_mask
    out["product_smiles_candidate_scorer_detach_hidden"] = bool(
        loss_cfg.get("product_smiles_candidate_scorer_detach_hidden", False)
    )
    return out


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


def _product_set_masked_log_probs(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return F.log_softmax(logits.float().masked_fill(~mask, -1.0e9), dim=-1)


def compute_product_set_edit_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, Any],
    loss_cfg: dict[str, Any],
) -> dict[str, torch.Tensor]:
    from scipy.optimize import linear_sum_assignment

    action_logits = out["product_set_action_logits"]
    atom_logits = out["product_set_atom_logits"]
    pair_logits = out["product_set_pair_logits"]
    value_logits = out["product_set_value_logits"]
    device = action_logits.device
    bsz, num_slots, _ = action_logits.shape
    atom_mask = batch["R_atom_mask"].to(device=device).bool()
    action_gold = batch["product_ar_action_type"].to(device=device).long()
    atom_i_gold = batch["product_ar_atom_i"].to(device=device).long()
    atom_j_gold = batch["product_ar_atom_j"].to(device=device).long()
    value_gold = batch["product_ar_value"].to(device=device).long()
    valid_gold = batch["product_ar_valid_mask"].to(device=device).bool()
    noedit_weight = float(loss_cfg.get("product_set_noedit_weight", 0.1) or 0.1)
    action_balance = str(loss_cfg.get("product_set_action_balance", "balanced") or "balanced").lower()
    count_beta = float(loss_cfg.get("product_set_count_beta", 2.0) or 2.0)
    action_weight = torch.ones((AR_NUM_ACTIONS,), device=device, dtype=torch.float32)
    action_weight[AR_ACTION_STOP] = noedit_weight
    loss_action = action_logits.new_zeros(())
    loss_atom = action_logits.new_zeros(())
    loss_pair = action_logits.new_zeros(())
    loss_value = action_logits.new_zeros(())
    loss_count = action_logits.new_zeros(())
    loss_gold_nll = action_logits.new_zeros(())
    loss_rc = action_logits.new_zeros(())
    action_correct = action_logits.new_zeros(())
    atom_correct = action_logits.new_zeros(())
    pair_correct = action_logits.new_zeros(())
    value_correct = action_logits.new_zeros(())
    rc_f1 = action_logits.new_zeros(())
    rc_precision = action_logits.new_zeros(())
    rc_recall = action_logits.new_zeros(())
    rc_positive_rate = action_logits.new_zeros(())
    rc_pred_rate = action_logits.new_zeros(())
    rc_topk_recall = action_logits.new_zeros(())
    matched_total = action_logits.new_zeros(())
    atom_total = action_logits.new_zeros(())
    pair_total = action_logits.new_zeros(())
    value_total = action_logits.new_zeros(())
    gold_total = action_logits.new_zeros(())
    noedit_pred_total = action_logits.new_zeros(())
    noedit_pred_denom = action_logits.new_tensor(float(bsz * num_slots))
    count_pred_total = action_logits.new_zeros(())
    count_argmax_total = action_logits.new_zeros(())
    count_abs_error_total = action_logits.new_zeros(())
    gold_nll_total = action_logits.new_zeros(())
    for bidx in range(bsz):
        gold_mask = valid_gold[bidx] & (action_gold[bidx] != AR_ACTION_STOP)
        gold_indices = gold_mask.nonzero(as_tuple=False).flatten()
        gold_count = action_logits.new_tensor(float(gold_indices.numel()))
        gold_total = gold_total + gold_count
        action_target = torch.full((num_slots,), AR_ACTION_STOP, device=device, dtype=torch.long)
        matched_pairs: list[tuple[int, int]] = []
        if gold_indices.numel() > 0:
            atom_logp = _product_set_masked_log_probs(atom_logits[bidx], atom_mask[bidx].unsqueeze(0).expand(num_slots, -1))
            n_atoms = int(atom_logits.shape[-1])
            pair_valid = atom_mask[bidx].unsqueeze(0) & atom_mask[bidx].unsqueeze(1)
            pair_valid = pair_valid & (~torch.eye(n_atoms, device=device, dtype=torch.bool))
            pair_logp = _product_set_masked_log_probs(
                pair_logits[bidx].reshape(num_slots, -1),
                pair_valid.reshape(1, -1).expand(num_slots, -1),
            )
            action_logp = F.log_softmax(action_logits[bidx].float(), dim=-1)
            value_logp = F.log_softmax(value_logits[bidx].float(), dim=-1)
            costs = []
            for gold_pos in gold_indices.detach().cpu().tolist():
                action = int(action_gold[bidx, gold_pos].item())
                ai = int(atom_i_gold[bidx, gold_pos].item())
                aj = int(atom_j_gold[bidx, gold_pos].item())
                value = int(value_gold[bidx, gold_pos].item())
                action_cost = -action_logp[:, action]
                value_cost = -value_logp[:, max(0, min(value, value_logits.shape[-1] - 1))]
                if action in {AR_ACTION_BOND, AR_ACTION_STEREO}:
                    flat_ij = ai * n_atoms + aj
                    flat_ji = aj * n_atoms + ai
                    loc_logp = torch.maximum(pair_logp[:, flat_ij], pair_logp[:, flat_ji])
                else:
                    loc_logp = atom_logp[:, ai]
                total_cost = (
                    action_cost
                    + float(loss_cfg.get("product_set_match_locus_weight", 1.0) or 1.0) * (-loc_logp)
                    + float(loss_cfg.get("product_set_match_value_weight", 0.25) or 0.25) * value_cost
                )
                gold_nll = -torch.logsumexp(-total_cost, dim=0)
                loss_gold_nll = loss_gold_nll + gold_nll.to(dtype=action_logits.dtype)
                gold_nll_total = gold_nll_total + 1.0
                costs.append(total_cost.detach().cpu())
            cost_matrix = torch.stack(costs, dim=1).numpy()
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            for row, col in zip(row_ind.tolist(), col_ind.tolist(), strict=False):
                gold_pos = int(gold_indices[col].item())
                action_target[int(row)] = action_gold[bidx, gold_pos]
                matched_pairs.append((int(row), gold_pos))
        slot_action_ce = F.cross_entropy(action_logits[bidx].float(), action_target, reduction="none")
        if action_balance in {"balanced", "split", "posneg"}:
            pos_slots = action_target != AR_ACTION_STOP
            neg_slots = ~pos_slots
            pos_loss = slot_action_ce[pos_slots].mean() if bool(pos_slots.any()) else slot_action_ce.new_zeros(())
            neg_loss = slot_action_ce[neg_slots].mean() if bool(neg_slots.any()) else slot_action_ce.new_zeros(())
            loss_action = loss_action + pos_loss + noedit_weight * neg_loss
        else:
            loss_action = loss_action + F.cross_entropy(
                action_logits[bidx].float(),
                action_target,
                weight=action_weight,
                reduction="mean",
            )
        action_pred = action_logits[bidx].argmax(dim=-1)
        action_prob = F.softmax(action_logits[bidx].float(), dim=-1)
        pred_count = (1.0 - action_prob[:, AR_ACTION_STOP]).sum().to(dtype=action_logits.dtype)
        argmax_count = (action_pred != AR_ACTION_STOP).float().sum().to(dtype=action_logits.dtype)
        loss_count = loss_count + F.smooth_l1_loss(
            pred_count.view(1),
            gold_count.view(1),
            beta=count_beta,
            reduction="mean",
        )
        count_pred_total = count_pred_total + pred_count.detach()
        count_argmax_total = count_argmax_total + argmax_count.detach()
        count_abs_error_total = count_abs_error_total + (pred_count.detach() - gold_count).abs()
        noedit_pred_total = noedit_pred_total + (action_pred == AR_ACTION_STOP).float().sum()
        for slot_idx, gold_pos in matched_pairs:
            action = int(action_gold[bidx, gold_pos].item())
            ai = int(atom_i_gold[bidx, gold_pos].item())
            aj = int(atom_j_gold[bidx, gold_pos].item())
            value = int(value_gold[bidx, gold_pos].item())
            matched_total = matched_total + 1.0
            action_correct = action_correct + (action_pred[slot_idx] == action).float()
            value_target = torch.tensor(
                [max(0, min(value, value_logits.shape[-1] - 1))],
                device=device,
                dtype=torch.long,
            )
            loss_value = loss_value + F.cross_entropy(value_logits[bidx, slot_idx : slot_idx + 1].float(), value_target)
            value_pred = int(value_logits[bidx, slot_idx].argmax(dim=-1).item())
            value_correct = value_correct + float(value_pred == int(value_target.item()))
            value_total = value_total + 1.0
            if action in {AR_ACTION_BOND, AR_ACTION_STEREO}:
                n_atoms = int(atom_logits.shape[-1])
                pair_valid = atom_mask[bidx].unsqueeze(0) & atom_mask[bidx].unsqueeze(1)
                pair_valid = pair_valid & (~torch.eye(n_atoms, device=device, dtype=torch.bool))
                pair_flat = pair_logits[bidx, slot_idx].reshape(1, -1).float().masked_fill(
                    ~pair_valid.reshape(1, -1),
                    -1.0e9,
                )
                target_ij = torch.tensor([ai * n_atoms + aj], device=device, dtype=torch.long)
                target_ji = torch.tensor([aj * n_atoms + ai], device=device, dtype=torch.long)
                loss_pair = loss_pair + torch.minimum(
                    F.cross_entropy(pair_flat, target_ij),
                    F.cross_entropy(pair_flat, target_ji),
                )
                pred_flat = int(pair_flat.argmax(dim=-1).item())
                pred_i, pred_j = divmod(pred_flat, n_atoms)
                pair_correct = pair_correct + float({pred_i, pred_j} == {ai, aj})
                pair_total = pair_total + 1.0
            else:
                target_atom = torch.tensor([ai], device=device, dtype=torch.long)
                atom_slot_logits = atom_logits[bidx, slot_idx : slot_idx + 1].float().masked_fill(
                    ~atom_mask[bidx].view(1, -1),
                    -1.0e9,
                )
                loss_atom = loss_atom + F.cross_entropy(atom_slot_logits, target_atom)
                atom_correct = atom_correct + (atom_slot_logits.argmax(dim=-1) == ai).float().sum()
                atom_total = atom_total + 1.0
    batch_denom = action_logits.new_tensor(float(max(bsz, 1)))
    matched_denom = matched_total.clamp_min(1.0)
    atom_denom = atom_total.clamp_min(1.0)
    pair_denom = pair_total.clamp_min(1.0)
    value_denom = value_total.clamp_min(1.0)
    loss_action = loss_action / batch_denom
    loss_atom = loss_atom / atom_denom
    loss_pair = loss_pair / pair_denom
    loss_value = loss_value / value_denom
    loss_count = loss_count / batch_denom
    loss_gold_nll = loss_gold_nll / gold_nll_total.clamp_min(1.0)
    rc_logits = out.get("product_rc_logits")
    if rc_logits is not None:
        rc_logits = rc_logits.to(device=device, dtype=action_logits.dtype)
        n_atoms = int(rc_logits.shape[-1])
        atom_valid = atom_mask[:, :n_atoms]
        if "product_ar_has_supervision" in batch:
            atom_valid = atom_valid & batch["product_ar_has_supervision"].to(device=device).bool().view(-1, 1)
        rc_target = torch.zeros_like(atom_valid, dtype=torch.bool)
        action = action_gold
        atom_i = atom_i_gold.clamp(0, max(0, n_atoms - 1))
        atom_j = atom_j_gold.clamp(0, max(0, n_atoms - 1))
        ar_valid = valid_gold
        if "product_ar_has_supervision" in batch:
            ar_valid = ar_valid & batch["product_ar_has_supervision"].to(device=device).bool().view(-1, 1)
        non_stop = ar_valid & (action != AR_ACTION_STOP)
        two_atom = non_stop & ((action == AR_ACTION_BOND) | (action == AR_ACTION_STEREO))
        rows = torch.arange(action.shape[0], device=device).view(-1, 1).expand_as(action)
        if bool(non_stop.any()):
            rc_target[rows[non_stop], atom_i[non_stop]] = True
        if bool(two_atom.any()):
            rc_target[rows[two_atom], atom_j[two_atom]] = True
        pos_weight = float(
            loss_cfg.get(
                "product_set_rc_pos_weight",
                loss_cfg.get("product_ar_rc_pos_weight", loss_cfg.get("product_rc_pos_weight", 8.0)),
            )
            or 1.0
        )
        rc_values = F.binary_cross_entropy_with_logits(rc_logits.float(), rc_target.float(), reduction="none")
        rc_weights = torch.where(
            rc_target,
            torch.full_like(rc_logits, pos_weight, dtype=rc_logits.dtype),
            torch.ones_like(rc_logits, dtype=rc_logits.dtype),
        )
        rc_weights = rc_weights * atom_valid.to(dtype=rc_logits.dtype)
        loss_rc = (rc_values.to(dtype=rc_logits.dtype) * rc_weights).sum() / rc_weights.sum().clamp_min(1.0)
        threshold = float(
            loss_cfg.get(
                "product_set_rc_threshold",
                loss_cfg.get("product_ar_rc_threshold", loss_cfg.get("product_rc_threshold", 0.5)),
            )
            or 0.5
        )
        rc_pred = torch.sigmoid(rc_logits.detach()) >= threshold
        rc_tp = (rc_pred & rc_target & atom_valid).sum().to(dtype=action_logits.dtype)
        rc_fp = (rc_pred & (~rc_target) & atom_valid).sum().to(dtype=action_logits.dtype)
        rc_fn = ((~rc_pred) & rc_target & atom_valid).sum().to(dtype=action_logits.dtype)
        rc_precision = rc_tp / (rc_tp + rc_fp).clamp_min(1.0)
        rc_recall = rc_tp / (rc_tp + rc_fn).clamp_min(1.0)
        rc_f1 = (2.0 * rc_precision * rc_recall) / (rc_precision + rc_recall).clamp_min(1.0e-8)
        rc_positive_rate = (rc_target & atom_valid).sum().to(dtype=action_logits.dtype) / atom_valid.sum().to(
            dtype=action_logits.dtype
        ).clamp_min(1.0)
        rc_pred_rate = (rc_pred & atom_valid).sum().to(dtype=action_logits.dtype) / atom_valid.sum().to(
            dtype=action_logits.dtype
        ).clamp_min(1.0)
        topk = int(loss_cfg.get("product_set_rc_topk_metric_k", loss_cfg.get("decode_rc_topk", 16)) or 16)
        if topk > 0 and n_atoms > 0:
            topk_eff = max(1, min(topk, n_atoms))
            masked_rc = rc_logits.detach().masked_fill(~atom_valid, -1.0e9)
            top_idx = masked_rc.topk(topk_eff, dim=-1).indices
            top_mask = torch.zeros_like(atom_valid)
            top_mask.scatter_(1, top_idx, True)
            rc_topk_recall = (top_mask & rc_target & atom_valid).sum().to(dtype=action_logits.dtype) / (
                rc_target & atom_valid
            ).sum().to(dtype=action_logits.dtype).clamp_min(1.0)
    total = (
        float(loss_cfg.get("lambda_product_set_action", 1.0) or 1.0) * loss_action
        + float(loss_cfg.get("lambda_product_set_atom", 1.0) or 1.0) * loss_atom
        + float(loss_cfg.get("lambda_product_set_pair", 1.0) or 1.0) * loss_pair
        + float(loss_cfg.get("lambda_product_set_value", 1.0) or 1.0) * loss_value
        + float(loss_cfg.get("lambda_product_set_count", 0.0) or 0.0) * loss_count
        + float(loss_cfg.get("lambda_product_set_gold_nll", 0.0) or 0.0) * loss_gold_nll
        + float(
            loss_cfg.get(
                "lambda_product_set_rc_bce",
                loss_cfg.get("lambda_product_rc_bce", loss_cfg.get("lambda_product_ar_rc_bce", 0.0)),
            )
            or 0.0
        )
        * loss_rc
    )
    return {
        "loss": total,
        "loss_product_set_total": total,
        "loss_product_set_action_ce": loss_action,
        "loss_product_set_atom_ce": loss_atom,
        "loss_product_set_pair_ce": loss_pair,
        "loss_product_set_value_ce": loss_value,
        "loss_product_set_count": loss_count,
        "loss_product_set_gold_nll": loss_gold_nll,
        "loss_product_set_rc_bce": loss_rc,
        "product_set_action_acc": (action_correct / matched_denom).clamp(max=1.0),
        "product_set_atom_acc": atom_correct / atom_denom,
        "product_set_pair_acc": pair_correct / pair_denom,
        "product_set_value_acc": value_correct / value_denom,
        "product_set_rc_F1": rc_f1.detach(),
        "product_set_rc_precision": rc_precision.detach(),
        "product_set_rc_recall": rc_recall.detach(),
        "product_set_rc_positive_rate": rc_positive_rate.detach(),
        "product_set_rc_pred_rate": rc_pred_rate.detach(),
        "product_set_rc_topk_recall": rc_topk_recall.detach(),
        "product_set_gold_edits": gold_total / batch_denom,
        "product_set_matched_edits": matched_total / batch_denom,
        "product_set_noedit_pred_rate": noedit_pred_total / noedit_pred_denom.clamp_min(1.0),
        "product_set_count_pred": count_pred_total / batch_denom,
        "product_set_count_argmax": count_argmax_total / batch_denom,
        "product_set_count_abs_error": count_abs_error_total / batch_denom,
        "product_ts_guidance_used": out.get(
            "product_ts_guidance_used",
            torch.zeros((), device=device, dtype=action_logits.dtype),
        ),
    }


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


def _strip_product_ar_teacher(batch: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in batch.items()
        if not str(key).startswith("product_ar_") and not str(key).startswith("product_component_")
    }


def _split_mapped_fields(
    batch: dict[str, Any],
    bidx: int,
) -> tuple[str, str]:
    reactants = ""
    products = ""
    reactants_list = batch.get("reactants_mapped") or []
    products_list = batch.get("products_mapped") or []
    mapped_list = batch.get("mapped_reaction_smiles") or []
    if isinstance(reactants_list, str):
        reactants_list = [reactants_list]
    if isinstance(products_list, str):
        products_list = [products_list]
    if isinstance(mapped_list, str):
        mapped_list = [mapped_list]
    if bidx < len(reactants_list):
        reactants = str(reactants_list[bidx] or "").strip()
    if bidx < len(products_list):
        products = str(products_list[bidx] or "").strip()
    if (not reactants or not products) and bidx < len(mapped_list):
        mapped = str(mapped_list[bidx] or "").strip()
        if ">>" in mapped:
            left, right = mapped.split(">>", 1)
            reactants = reactants or left.strip()
            products = products or right.strip()
        elif mapped.count(">") == 2:
            parts = mapped.split(">")
            reactants = reactants or parts[0].strip()
            products = products or parts[2].strip()
    return reactants, products


def _axis_to_atom_maps(batch: dict[str, Any], bidx: int, n: int) -> list[int]:
    maps: list[int] = []
    raw = batch.get("atom_map")
    if torch.is_tensor(raw):
        values = raw[bidx, :n].detach().cpu().tolist()
    else:
        values = []
    for axis in range(int(n)):
        value = int(values[axis]) if axis < len(values) else 0
        maps.append(value if value > 0 else axis + 1)
    return maps


def _predicted_component_candidates(
    *,
    reactant_bond: torch.Tensor,
    atom_mask: torch.Tensor,
    axis_maps: list[int],
    edits: list[ProductEdit],
) -> dict[str, Any]:
    device = reactant_bond.device
    n = int(atom_mask.shape[-1])
    valid = atom_mask.reshape(-1).to(device=device).bool()[:n]
    bond = reactant_bond.reshape(-1, n, n)[0].to(device=device).long()
    adj = (bond > 0) & valid.view(-1, 1) & valid.view(1, -1)
    adj = adj.clone()
    map_to_axis = {int(amap): idx for idx, amap in enumerate(axis_maps) if int(amap) > 0}
    formed = torch.zeros((n,), dtype=torch.bool, device=device)
    for edit in edits:
        if int(edit.action_type) == AR_ACTION_STOP:
            break
        if int(edit.action_type) != AR_ACTION_BOND:
            continue
        ai = map_to_axis.get(int(edit.atom_map_i))
        aj = map_to_axis.get(int(edit.atom_map_j))
        if ai is None or aj is None or ai == aj or ai < 0 or aj < 0 or ai >= n or aj >= n:
            continue
        if not (bool(valid[ai]) and bool(valid[aj])):
            continue
        old_val = int(bond[ai, aj].clamp(0, 4).item())
        new_val = max(0, min(4, int(edit.value)))
        adj[ai, aj] = new_val > 0
        adj[aj, ai] = new_val > 0
        if old_val == 0 and new_val > 0:
            formed[ai] = True
            formed[aj] = True
    row = _component_tensors_from_graph(
        adjacency=adj,
        atom_valid=valid,
        product_present=None,
        formed_atom_mask=formed,
    )
    keep_maps: list[set[int]] = []
    for comp in row["components"]:
        keep_maps.append({int(axis_maps[idx]) for idx in comp if 0 <= idx < len(axis_maps) and int(axis_maps[idx]) > 0})
    return {
        "masks": row["masks"],
        "features": row["features"],
        "valid": row["valid"],
        "largest_idx": int(row["largest_idx"]),
        "keep_maps": keep_maps,
    }


def _topk_log_probs(logits: torch.Tensor, k: int, *, valid_min: float = -1.0e8) -> list[tuple[float, int]]:
    flat = logits.reshape(-1)
    valid = flat > float(valid_min)
    if not bool(valid.any()):
        return []
    log_probs = torch.log_softmax(flat.masked_fill(~valid, -1.0e9), dim=-1)
    top_k = min(max(1, int(k)), int(flat.numel()))
    values, indices = torch.topk(log_probs, k=top_k)
    out: list[tuple[float, int]] = []
    for value, index in zip(values.detach().cpu().tolist(), indices.detach().cpu().tolist(), strict=False):
        score = float(value)
        idx = int(index)
        if math.isfinite(score) and bool(valid[idx].item()):
            out.append((score, idx))
    return out


def _product_edit_from_prediction(
    action: int,
    atom_i: int,
    atom_j: int,
    value: int,
    axis_maps: list[int],
) -> ProductEdit:
    ai = int(atom_i)
    aj = int(atom_j)
    map_i = int(axis_maps[ai]) if 0 <= ai < len(axis_maps) else ai + 1
    map_j = int(axis_maps[aj]) if 0 <= aj < len(axis_maps) else aj + 1
    if int(action) == AR_ACTION_STOP:
        return ProductEdit(AR_ACTION_STOP)
    if int(action) == AR_ACTION_BOND:
        return ProductEdit(AR_ACTION_BOND, map_i, map_j, int(value))
    if int(action) == AR_ACTION_CHARGE:
        return ProductEdit(AR_ACTION_CHARGE, map_i, 0, int(value))
    if int(action) == AR_ACTION_CHIRAL:
        return ProductEdit(AR_ACTION_CHIRAL, map_i, 0, int(value))
    if int(action) == AR_ACTION_STEREO:
        return ProductEdit(AR_ACTION_STEREO, map_i, map_j, int(value))
    if int(action) == AR_ACTION_ATOM:
        return ProductEdit(AR_ACTION_ATOM, map_i, 0, int(value))
    if int(action) == AR_ACTION_EXPLICIT_H:
        return ProductEdit(AR_ACTION_EXPLICIT_H, map_i, 0, int(value), explicit_h_no_implicit=int(value) > 0)
    raise ValueError(f"unsupported Product AR action {action}")


def _flat_append_prefix(
    prefix_token: tuple[int, ...],
    prefix_atom: tuple[int, ...],
    prefix_is_atom: tuple[bool, ...],
    prefix_pair: tuple[int, ...] = tuple(),
    prefix_is_pair: tuple[bool, ...] = tuple(),
    *,
    token_id: int,
    atom_id: int = 0,
    is_atom: bool = False,
    pair_id: int = 0,
    is_pair: bool = False,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[bool, ...], tuple[int, ...], tuple[bool, ...]]:
    return (
        (*prefix_token, int(token_id)),
        (*prefix_atom, int(atom_id)),
        (*prefix_is_atom, bool(is_atom)),
        (*prefix_pair, int(pair_id)),
        (*prefix_is_pair, bool(is_pair)),
    )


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


def _component_logit_fusion_enabled(value: Any) -> bool:
    return str(value or "raw_sum").lower() in _COMPONENT_LOGIT_FUSION_MODES


@torch.no_grad()
def _decode_product_ar_flat_one(
    decoder: torch.nn.Module,
    *,
    pair: torch.Tensor,
    atom: torch.Tensor,
    atom_mask: torch.Tensor,
    reactant_bond: torch.Tensor | None = None,
    rc_logits: torch.Tensor | None = None,
    axis_maps: list[int],
    beam_size: int,
    max_steps: int,
    pair_topk: int,
    atom_topk: int,
    value_topk: int,
    stop_logit_bias: float = 0.0,
    min_edits_before_stop: int = 0,
    allow_drop_action: bool = True,
    rc_gating: bool = False,
    rc_topk: int = 16,
    rc_pair_mode: str = "both",
    rc_include_reactant_neighbors: bool = False,
    rc_bias_weight: float = 0.0,
    rc_atom_bias_weight: float | None = None,
    rc_pair_bias_weight: float | None = None,
    rc_bias_score: str = "prob",
    rc_pair_bias_mode: str = "mean",
    rc_bias_normalize: bool = False,
    pair_logit_fusion: str = "raw_sum",
    pair_dynamic_z_weight: float = 1.0,
    pair_static_z_weight: float = 1.0,
    pointer_logit_fusion: str = "raw_sum",
    pointer_dynamic_z_weight: float = 1.0,
    pointer_static_z_weight: float = 1.0,
    pointer_atom_prior_z_weight: float = 0.0,
    no_repeat_action_pair: bool = False,
    no_repeat_action_atom: bool = False,
    joint_pair_actions: bool = False,
    joint_pair_topk: int = 0,
    joint_pair_logprob_weight: float = 1.0,
    joint_pair_logit_bonus_weight: float = 0.0,
    joint_pair_logit_bonus_clamp: float = 4.0,
    joint_pair_targets: str = "bond",
    joint_pair_keep_plain_action: bool = False,
    length_norm_alpha: float = 0.0,
) -> list[dict[str, Any]]:
    device = atom.device
    beam = max(1, int(beam_size))
    max_steps = max(1, min(int(max_steps), int(getattr(decoder, "max_steps", max_steps))))
    action_ids = tuple(int(x) for x in FLAT_ACTION_TOKENS if bool(allow_drop_action) or int(x) != FLAT_TOKEN_DROP)

    beams: list[dict[str, Any]] = [
        {
            "score": 0.0,
            "prefix_token": tuple(),
            "prefix_atom": tuple(),
            "prefix_is_atom": tuple(),
            "prefix_pair": tuple(),
            "prefix_is_pair": tuple(),
            "edits": [],
            "used_action_pairs": tuple(),
            "used_action_atoms": tuple(),
            "state": {"expect": "action", "action_token": None, "atom_i": None},
            "stopped": False,
        }
    ]

    pair_base = pair.to(device=device)
    atom_base = atom.to(device=device)
    mask_base = atom_mask.to(device=device).bool()
    n = int(atom_base.shape[1])
    use_pair_tokens = bool(getattr(decoder, "uses_flat_pair_tokens", False))
    center_mask_base = mask_base.view(-1).clone()
    pair_gate_flat: torch.Tensor | None = None
    rc_score_base: torch.Tensor | None = None
    pair_bias_flat: torch.Tensor | None = None
    rc_atom_bias_weight = float(rc_bias_weight if rc_atom_bias_weight is None else rc_atom_bias_weight)
    rc_pair_bias_weight = float(rc_bias_weight if rc_pair_bias_weight is None else rc_pair_bias_weight)
    if float(rc_atom_bias_weight) != 0.0 or float(rc_pair_bias_weight) != 0.0:
        if rc_logits is None:
            raise RuntimeError("product.decode_rc_bias_weight != 0 requires product_rc_logits from the AR encoder")
        valid_atoms = mask_base.view(-1).bool()
        rc_row = rc_logits.to(device=device).reshape(-1)[:n].to(dtype=atom_base.dtype)
        if str(rc_bias_score or "prob").lower() in {"logit", "logits", "raw"}:
            rc_score_base = rc_row.clamp(-8.0, 8.0).masked_fill(~valid_atoms, 0.0)
        else:
            rc_score_base = torch.sigmoid(rc_row).masked_fill(~valid_atoms, 0.0)
        pair_score = rc_score_base.view(n, 1) + rc_score_base.view(1, n)
        if str(rc_pair_bias_mode or "mean").lower() in {"mean", "avg", "average"}:
            pair_score = 0.5 * pair_score
        if float(rc_pair_bias_weight) != 0.0:
            pair_bias_flat = pair_score.reshape(-1)
    if bool(rc_gating):
        if rc_logits is None:
            raise RuntimeError("product.decode_rc_gating=true requires product_rc_logits from the AR encoder")
        valid_atoms = mask_base.view(-1).bool()
        rc_row = rc_logits.to(device=device).reshape(-1)[:n].to(dtype=atom_base.dtype)
        valid_count = int(valid_atoms.sum().item())
        if valid_count > 0:
            topk_eff = max(1, min(int(rc_topk), valid_count))
            masked_rc = rc_row.masked_fill(~valid_atoms, -1.0e9)
            center_mask_base = torch.zeros_like(valid_atoms)
            center_mask_base.scatter_(0, masked_rc.topk(topk_eff).indices, True)
            if bool(rc_include_reactant_neighbors) and reactant_bond is not None:
                rb = reactant_bond.to(device=device).long().view(-1, n, n)[0]
                center_mask_base = center_mask_base | ((rb > 0) & center_mask_base.view(1, -1)).any(dim=1)
                center_mask_base = center_mask_base & valid_atoms
        pair_valid = valid_atoms.view(n, 1) & valid_atoms.view(1, n)
        mode = str(rc_pair_mode or "both").lower()
        if mode == "any":
            pair_center = center_mask_base.view(n, 1) | center_mask_base.view(1, n)
        else:
            pair_center = center_mask_base.view(n, 1) & center_mask_base.view(1, n)
        upper = torch.triu(torch.ones((n, n), device=device, dtype=torch.bool), diagonal=1)
        pair_gate_flat = (pair_valid & pair_center & upper).reshape(-1)
    memory_base = None
    if hasattr(decoder, "prepare_decode_memory") and hasattr(decoder, "next_logits_from_memory"):
        memory_base = decoder.prepare_decode_memory(pair_base, atom_base, mask_base)
    elif hasattr(decoder, "prepare_memory") and hasattr(decoder, "next_logits_from_memory"):
        memory_base = decoder.prepare_memory(pair_base, atom_base, mask_base)

    target_name = str(joint_pair_targets or "bond").lower()
    if target_name in {"bond", "bonds"}:
        joint_pair_action_ids = {FLAT_TOKEN_BOND}
    elif target_name in {"stereo"}:
        joint_pair_action_ids = {FLAT_TOKEN_STEREO}
    else:
        joint_pair_action_ids = {FLAT_TOKEN_BOND, FLAT_TOKEN_STEREO}
    joint_pair_topk_eff = int(joint_pair_topk) if int(joint_pair_topk or 0) > 0 else int(pair_topk)
    joint_pair_topk_eff = max(1, joint_pair_topk_eff)
    pair_component_fusion = _component_logit_fusion_enabled(pair_logit_fusion)
    pointer_component_fusion = _component_logit_fusion_enabled(pointer_logit_fusion)
    value_as_head_decode = bool(getattr(decoder, "value_as_head", False))
    needs_logit_components = bool(pair_component_fusion or pointer_component_fusion or value_as_head_decode)

    def _canonical_pair_id(pair_id: int) -> int:
        ai = int(pair_id) // n
        aj = int(pair_id) % n
        lo, hi = (ai, aj) if ai <= aj else (aj, ai)
        return int(lo * n + hi)

    def _mask_used_action_pairs(masked: torch.Tensor, item: dict[str, Any], action_token: int) -> torch.Tensor:
        if not bool(no_repeat_action_pair):
            return masked
        used = tuple(item.get("used_action_pairs", tuple()))
        if not used:
            return masked
        out = masked.clone()
        for used_action, used_pair in used:
            if int(used_action) == int(action_token):
                pair_id = _canonical_pair_id(int(used_pair))
                if 0 <= pair_id < int(out.numel()):
                    out[pair_id] = -1.0e9
        return out

    def _mask_used_action_atoms(masked: torch.Tensor, item: dict[str, Any], action_token: int) -> torch.Tensor:
        if not bool(no_repeat_action_atom) or int(action_token) not in {
            FLAT_TOKEN_CHARGE,
            FLAT_TOKEN_CHIRAL,
            FLAT_TOKEN_DROP,
            FLAT_TOKEN_EXPLICIT_H,
        }:
            return masked
        used = tuple(item.get("used_action_atoms", tuple()))
        if not used:
            return masked
        out = masked.clone()
        for used_action, used_atom in used:
            if int(used_action) == int(action_token):
                atom_id = int(used_atom)
                if 0 <= atom_id < int(out.numel()):
                    out[atom_id] = -1.0e9
        return out

    def _append_used_action_pair(item: dict[str, Any], action_token: int, ai: int, aj: int) -> tuple[tuple[int, int], ...]:
        used = tuple((int(a), int(p)) for a, p in item.get("used_action_pairs", tuple()))
        if int(action_token) not in {FLAT_TOKEN_BOND, FLAT_TOKEN_STEREO}:
            return used
        lo, hi = (int(ai), int(aj)) if int(ai) <= int(aj) else (int(aj), int(ai))
        return (*used, (int(action_token), int(lo * n + hi)))

    def _append_used_action_atom(item: dict[str, Any], action_token: int, atom_id: int) -> tuple[tuple[int, int], ...]:
        used = tuple((int(a), int(x)) for a, x in item.get("used_action_atoms", tuple()))
        if int(action_token) not in {FLAT_TOKEN_CHARGE, FLAT_TOKEN_CHIRAL, FLAT_TOKEN_DROP, FLAT_TOKEN_EXPLICIT_H}:
            return used
        return (*used, (int(action_token), int(atom_id)))

    def _expand_memory(base: Any, rows: int) -> Any:
        if isinstance(base, dict):
            return {key: value.expand(rows, *value.shape[1:]) for key, value in base.items()}
        return base.expand(rows, *base.shape[1:])

    for _ in range(max_steps):
        active = [idx for idx, item in enumerate(beams) if not bool(item["stopped"]) and float(item["score"]) > -1.0e8]
        if not active:
            break
        prefix_len = max((len(beams[idx]["prefix_token"]) for idx in active), default=0)
        prefix_token = torch.zeros((len(active), prefix_len), device=device, dtype=torch.long)
        prefix_atom = torch.zeros((len(active), prefix_len), device=device, dtype=torch.long)
        prefix_is_atom = torch.zeros((len(active), prefix_len), device=device, dtype=torch.bool)
        prefix_pair = torch.zeros((len(active), prefix_len), device=device, dtype=torch.long)
        prefix_is_pair = torch.zeros((len(active), prefix_len), device=device, dtype=torch.bool)
        for row, beam_idx in enumerate(active):
            item = beams[beam_idx]
            item_len = len(item["prefix_token"])
            if item_len:
                prefix_token[row, :item_len] = torch.as_tensor(
                    item["prefix_token"], device=device, dtype=torch.long
                )
                prefix_atom[row, :item_len] = torch.as_tensor(item["prefix_atom"], device=device, dtype=torch.long)
                prefix_is_atom[row, :item_len] = torch.as_tensor(
                    item["prefix_is_atom"], device=device, dtype=torch.bool
                )
                pair_values = item.get("prefix_pair", tuple())
                is_pair_values = item.get("prefix_is_pair", tuple())
                if pair_values:
                    prefix_pair[row, : len(pair_values)] = torch.as_tensor(
                        pair_values, device=device, dtype=torch.long
                    )
                if is_pair_values:
                    prefix_is_pair[row, : len(is_pair_values)] = torch.as_tensor(
                        is_pair_values,
                        device=device,
                        dtype=torch.bool,
                    )
        mask_batch = mask_base.expand(len(active), -1)
        logit_components: dict[str, torch.Tensor] | None = None
        if memory_base is not None:
            if needs_logit_components:
                token_logits, pointer_logits, pair_logits, logit_components = decoder.next_logits_from_memory(
                    _expand_memory(memory_base, len(active)),
                    mask_batch,
                    prefix_token_id=prefix_token,
                    prefix_atom=prefix_atom,
                    prefix_is_atom=prefix_is_atom,
                    prefix_pair=prefix_pair,
                    prefix_is_pair=prefix_is_pair,
                    return_components=True,
                )
            else:
                token_logits, pointer_logits, pair_logits = decoder.next_logits_from_memory(
                    _expand_memory(memory_base, len(active)),
                    mask_batch,
                    prefix_token_id=prefix_token,
                    prefix_atom=prefix_atom,
                    prefix_is_atom=prefix_is_atom,
                    prefix_pair=prefix_pair,
                    prefix_is_pair=prefix_is_pair,
                )
        else:
            if needs_logit_components:
                raise RuntimeError("component z-score decode requires decoder.next_logits_from_memory(return_components=True)")
            pair_batch = pair_base.expand(len(active), -1, -1, -1)
            atom_batch = atom_base.expand(len(active), -1, -1)
            token_logits, pointer_logits, pair_logits = decoder.next_logits(
                pair_batch,
                atom_batch,
                mask_batch,
                prefix_token_id=prefix_token,
                prefix_atom=prefix_atom,
                prefix_is_atom=prefix_is_atom,
                prefix_pair=prefix_pair,
                prefix_is_pair=prefix_is_pair,
            )
        if pointer_component_fusion:
            if logit_components is None:
                raise RuntimeError("pointer component z-score decode did not receive decoder logit components")
            pointer_dynamic_logits = logit_components.get("pointer_dynamic_logits")
            pointer_pair_bias_logits = logit_components.get("pointer_pair_bias_logits")
            pointer_atom_prior_logits = logit_components.get("pointer_atom_prior_logits")
            if pointer_dynamic_logits is None:
                raise RuntimeError("pointer component z-score decode requires dynamic pointer logits")
            if pointer_dynamic_logits.shape != pointer_logits.shape:
                raise RuntimeError(
                    "pointer component logits must match pointer logits: "
                    f"pointer={tuple(pointer_logits.shape)} dynamic={tuple(pointer_dynamic_logits.shape)}"
                )
            pointer_valid = mask_batch.bool()
            pointer_logits = float(pointer_dynamic_z_weight) * _masked_zscore_last(pointer_dynamic_logits, pointer_valid)
            if float(pointer_static_z_weight) != 0.0:
                if pointer_pair_bias_logits is None:
                    raise RuntimeError("nonzero pointer_static_z_weight requires pair-bias pointer logits")
                if pointer_pair_bias_logits.shape != pointer_logits.shape:
                    raise RuntimeError(
                        "pointer pair-bias logits must match pointer logits: "
                        f"pointer={tuple(pointer_logits.shape)} bias={tuple(pointer_pair_bias_logits.shape)}"
                    )
                pointer_logits = pointer_logits + float(pointer_static_z_weight) * _masked_zscore_last(
                    pointer_pair_bias_logits,
                    pointer_valid,
                )
            if float(pointer_atom_prior_z_weight) != 0.0:
                if pointer_atom_prior_logits is None:
                    raise RuntimeError("nonzero pointer_atom_prior_z_weight requires atom-locus prior logits")
                if pointer_atom_prior_logits.shape != pointer_logits.shape:
                    raise RuntimeError(
                        "pointer atom-prior logits must match pointer logits during decode: "
                        f"pointer={tuple(pointer_logits.shape)} atom_prior={tuple(pointer_atom_prior_logits.shape)}"
                    )
                pointer_logits = pointer_logits + float(pointer_atom_prior_z_weight) * _masked_zscore_last(
                    pointer_atom_prior_logits,
                    pointer_valid,
                )
            if float(rc_atom_bias_weight) != 0.0:
                if rc_score_base is None:
                    raise RuntimeError("pointer component z-score decode with nonzero RC weight requires product_rc_logits")
                pointer_logits = pointer_logits + float(rc_atom_bias_weight) * _masked_zscore_last(
                    rc_score_base.view(1, -1).expand_as(pointer_logits),
                    pointer_valid,
                )
            pointer_logits = pointer_logits.masked_fill(~pointer_valid, -1.0e9)
        if pair_component_fusion:
            if pair_logits is None:
                raise RuntimeError("pair component z-score decode requires pair logits")
            if logit_components is None:
                raise RuntimeError("pair component z-score decode did not receive decoder logit components")
            pair_dynamic_logits = logit_components.get("pair_dynamic_logits")
            pair_static_logits = logit_components.get("pair_static_logits")
            if pair_dynamic_logits is None or pair_static_logits is None:
                raise RuntimeError("pair component z-score decode requires dynamic and static pair logits")
            if pair_dynamic_logits.shape != pair_logits.shape:
                raise RuntimeError(
                    "pair dynamic logits must match pair logits: "
                    f"pair={tuple(pair_logits.shape)} dynamic={tuple(pair_dynamic_logits.shape)}"
                )
            if pair_static_logits.ndim == 1:
                pair_static_step = pair_static_logits.view(1, -1).expand_as(pair_logits)
            elif pair_static_logits.ndim == 2 and pair_static_logits.shape[0] == pair_logits.shape[0]:
                pair_static_step = pair_static_logits
            else:
                raise RuntimeError(
                    "pair static logits must be [K] or [B,K] during decode: "
                    f"static={tuple(pair_static_logits.shape)} pair={tuple(pair_logits.shape)}"
                )
            pair_valid = pair_logits > -1.0e8
            pair_logits = (
                float(pair_dynamic_z_weight) * _masked_zscore_last(pair_dynamic_logits, pair_valid)
                + float(pair_static_z_weight) * _masked_zscore_last(pair_static_step, pair_valid)
            )
            if float(rc_pair_bias_weight) != 0.0:
                if pair_bias_flat is None:
                    raise RuntimeError("pair component z-score decode with nonzero RC weight requires product_rc_logits")
                pair_logits = pair_logits + float(rc_pair_bias_weight) * _masked_zscore_last(
                    pair_bias_flat.view(1, -1).expand_as(pair_logits),
                    pair_valid,
                )
            pair_logits = pair_logits.masked_fill(~pair_valid, -1.0e9)
        if rc_score_base is not None:
            if bool(rc_bias_normalize):
                pointer_valid = mask_batch.bool()
                if float(rc_atom_bias_weight) != 0.0 and not pointer_component_fusion:
                    pointer_base = _masked_zscore_last(pointer_logits, pointer_valid)
                    pointer_rc = _masked_zscore_last(rc_score_base.view(1, -1).expand_as(pointer_logits), pointer_valid)
                    pointer_logits = (pointer_base + float(rc_atom_bias_weight) * pointer_rc).masked_fill(
                        ~pointer_valid,
                        -1.0e9,
                    )
            elif float(rc_atom_bias_weight) != 0.0 and not pointer_component_fusion:
                pointer_logits = pointer_logits + float(rc_atom_bias_weight) * rc_score_base.view(1, -1)
            if pair_logits is not None and pair_bias_flat is not None and not pair_component_fusion:
                if bool(rc_bias_normalize):
                    pair_valid = pair_logits > -1.0e8
                    pair_base = _masked_zscore_last(pair_logits, pair_valid)
                    pair_rc = _masked_zscore_last(pair_bias_flat.view(1, -1).expand_as(pair_logits), pair_valid)
                    pair_logits = (pair_base + float(rc_pair_bias_weight) * pair_rc).masked_fill(~pair_valid, -1.0e9)
                else:
                    pair_logits = pair_logits + float(rc_pair_bias_weight) * pair_bias_flat.view(1, -1)

        candidates: list[dict[str, Any]] = []
        for row, beam_idx in enumerate(active):
            item = beams[beam_idx]
            state = dict(item["state"])
            base_score = float(item["score"])
            expect = str(state.get("expect", "action"))
            if expect == "action":
                masked = token_logits[row].new_full(token_logits[row].shape, -1.0e9)
                masked[list(action_ids)] = token_logits[row, list(action_ids)]
                if len(item["edits"]) < int(min_edits_before_stop):
                    masked[FLAT_TOKEN_STOP] = -1.0e9
                elif float(stop_logit_bias) != 0.0:
                    masked[FLAT_TOKEN_STOP] = masked[FLAT_TOKEN_STOP] + float(stop_logit_bias)
                for lp, token_id in _topk_log_probs(masked, len(action_ids)):
                    if (
                        bool(joint_pair_actions)
                        and bool(use_pair_tokens)
                        and int(token_id) in joint_pair_action_ids
                        and pair_logits is not None
                    ):
                        pair_masked = pair_logits[row].clone()
                        if pair_gate_flat is not None:
                            pair_masked = pair_masked.masked_fill(~pair_gate_flat, -1.0e9)
                        pair_masked = _mask_used_action_pairs(pair_masked, item, int(token_id))
                        valid_pair_values = pair_masked[pair_masked > -1.0e8].float()
                        pair_center = valid_pair_values.mean() if valid_pair_values.numel() else pair_masked.new_tensor(0.0)
                        pair_scale = (
                            valid_pair_values.std(unbiased=False).clamp_min(1.0)
                            if valid_pair_values.numel() > 1
                            else pair_masked.new_tensor(1.0)
                        )
                        joint_added = False
                        for pair_lp, pair_id in _topk_log_probs(pair_masked, joint_pair_topk_eff):
                            action_prefix = _flat_append_prefix(
                                item["prefix_token"],
                                item["prefix_atom"],
                                item["prefix_is_atom"],
                                item.get("prefix_pair", tuple()),
                                item.get("prefix_is_pair", tuple()),
                                token_id=token_id,
                            )
                            pair_prefix = _flat_append_prefix(
                                action_prefix[0],
                                action_prefix[1],
                                action_prefix[2],
                                action_prefix[3],
                                action_prefix[4],
                                token_id=FLAT_TOKEN_ATOM_REF,
                                pair_id=pair_id,
                                is_pair=True,
                            )
                            pair_z = ((pair_masked.reshape(-1)[int(pair_id)].float() - pair_center) / pair_scale).clamp(
                                -float(joint_pair_logit_bonus_clamp),
                                float(joint_pair_logit_bonus_clamp),
                            )
                            ai = int(pair_id // n)
                            aj = int(pair_id % n)
                            candidates.append(
                                {
                                    "score": base_score
                                    + lp
                                    + float(joint_pair_logprob_weight) * pair_lp
                                    + float(joint_pair_logit_bonus_weight) * float(pair_z.item()),
                                    "prefix_token": pair_prefix[0],
                                    "prefix_atom": pair_prefix[1],
                                    "prefix_is_atom": pair_prefix[2],
                                    "prefix_pair": pair_prefix[3],
                                    "prefix_is_pair": pair_prefix[4],
                                    "edits": list(item["edits"]),
                                    "used_action_pairs": tuple(item.get("used_action_pairs", tuple())),
                                    "used_action_atoms": tuple(item.get("used_action_atoms", tuple())),
                                    "state": {
                                        "expect": "value",
                                        "action_token": int(token_id),
                                        "atom_i": ai,
                                        "atom_j": aj,
                                    },
                                    "stopped": False,
                                }
                            )
                            joint_added = True
                        if joint_added and not bool(joint_pair_keep_plain_action):
                            continue
                    new_prefix = _flat_append_prefix(
                        item["prefix_token"],
                        item["prefix_atom"],
                        item["prefix_is_atom"],
                        item.get("prefix_pair", tuple()),
                        item.get("prefix_is_pair", tuple()),
                        token_id=token_id,
                    )
                    if int(token_id) == FLAT_TOKEN_STOP:
                        candidates.append(
                            {
                                "score": base_score + lp,
                                "prefix_token": new_prefix[0],
                                "prefix_atom": new_prefix[1],
                                "prefix_is_atom": new_prefix[2],
                                "prefix_pair": new_prefix[3],
                                "prefix_is_pair": new_prefix[4],
                                "edits": [*item["edits"], ProductEdit(AR_ACTION_STOP)],
                                "used_action_pairs": tuple(item.get("used_action_pairs", tuple())),
                                "used_action_atoms": tuple(item.get("used_action_atoms", tuple())),
                                "state": {"expect": "action", "action_token": None, "atom_i": None},
                                "stopped": True,
                            }
                        )
                        continue
                    candidates.append(
                        {
                            "score": base_score + lp,
                            "prefix_token": new_prefix[0],
                            "prefix_atom": new_prefix[1],
                            "prefix_is_atom": new_prefix[2],
                            "prefix_pair": new_prefix[3],
                            "prefix_is_pair": new_prefix[4],
                            "edits": list(item["edits"]),
                            "used_action_pairs": tuple(item.get("used_action_pairs", tuple())),
                            "used_action_atoms": tuple(item.get("used_action_atoms", tuple())),
                            "state": {
                                "expect": "pair" if use_pair_tokens and int(token_id) in {FLAT_TOKEN_BOND, FLAT_TOKEN_STEREO} else "atom1",
                                "action_token": int(token_id),
                                "atom_i": None,
                            },
                            "stopped": False,
                        }
                    )
            elif expect == "pair":
                if pair_logits is None:
                    continue
                masked = pair_logits[row].clone()
                if pair_gate_flat is not None:
                    masked = masked.masked_fill(~pair_gate_flat, -1.0e9)
                action_token = int(state["action_token"])
                masked = _mask_used_action_pairs(masked, item, action_token)
                for lp, pair_id in _topk_log_probs(masked, int(pair_topk)):
                    ai = int(pair_id // n)
                    aj = int(pair_id % n)
                    new_prefix = _flat_append_prefix(
                        item["prefix_token"],
                        item["prefix_atom"],
                        item["prefix_is_atom"],
                        item.get("prefix_pair", tuple()),
                        item.get("prefix_is_pair", tuple()),
                        token_id=FLAT_TOKEN_ATOM_REF,
                        pair_id=pair_id,
                        is_pair=True,
                    )
                    candidates.append(
                        {
                            "score": base_score + lp,
                            "prefix_token": new_prefix[0],
                            "prefix_atom": new_prefix[1],
                            "prefix_is_atom": new_prefix[2],
                            "prefix_pair": new_prefix[3],
                            "prefix_is_pair": new_prefix[4],
                            "edits": list(item["edits"]),
                            "used_action_pairs": tuple(item.get("used_action_pairs", tuple())),
                            "used_action_atoms": tuple(item.get("used_action_atoms", tuple())),
                            "state": {
                                "expect": "value",
                                "action_token": action_token,
                                "atom_i": ai,
                                "atom_j": aj,
                            },
                            "stopped": False,
                        }
                    )
            elif expect in {"atom1", "atom2"}:
                masked = pointer_logits[row].clone()
                if bool(rc_gating):
                    masked = masked.masked_fill(~center_mask_base, -1.0e9)
                if expect == "atom2" and state.get("atom_i") is not None:
                    masked[int(state["atom_i"])] = -1.0e9
                if expect == "atom1":
                    masked = _mask_used_action_atoms(masked, item, int(state["action_token"]))
                for lp, atom_id in _topk_log_probs(masked, int(atom_topk)):
                    action_token = int(state["action_token"])
                    new_prefix = _flat_append_prefix(
                        item["prefix_token"],
                        item["prefix_atom"],
                        item["prefix_is_atom"],
                        item.get("prefix_pair", tuple()),
                        item.get("prefix_is_pair", tuple()),
                        token_id=FLAT_TOKEN_ATOM_REF,
                        atom_id=atom_id,
                        is_atom=True,
                    )
                    if expect == "atom1":
                        if action_token in {FLAT_TOKEN_BOND, FLAT_TOKEN_STEREO}:
                            next_state = {"expect": "atom2", "action_token": action_token, "atom_i": int(atom_id)}
                            next_edits = list(item["edits"])
                            next_used_action_atoms = tuple(item.get("used_action_atoms", tuple()))
                        elif action_token == FLAT_TOKEN_DROP:
                            edit = _product_edit_from_prediction(AR_ACTION_ATOM, int(atom_id), 0, 0, axis_maps)
                            next_state = {"expect": "action", "action_token": None, "atom_i": None}
                            next_edits = [*item["edits"], edit]
                            next_used_action_atoms = _append_used_action_atom(item, action_token, int(atom_id))
                        else:
                            next_state = {"expect": "value", "action_token": action_token, "atom_i": int(atom_id)}
                            next_edits = list(item["edits"])
                            next_used_action_atoms = tuple(item.get("used_action_atoms", tuple()))
                    else:
                        next_state = {
                            "expect": "value",
                            "action_token": action_token,
                            "atom_i": int(state["atom_i"]),
                            "atom_j": int(atom_id),
                        }
                        next_edits = list(item["edits"])
                        next_used_action_atoms = tuple(item.get("used_action_atoms", tuple()))
                    candidates.append(
                        {
                            "score": base_score + lp,
                            "prefix_token": new_prefix[0],
                            "prefix_atom": new_prefix[1],
                            "prefix_is_atom": new_prefix[2],
                            "prefix_pair": new_prefix[3],
                            "prefix_is_pair": new_prefix[4],
                            "edits": next_edits,
                            "used_action_pairs": tuple(item.get("used_action_pairs", tuple())),
                            "used_action_atoms": next_used_action_atoms,
                            "state": next_state,
                            "stopped": False,
                        }
                    )
            elif expect == "value":
                action_token = int(state["action_token"])
                if bool(value_as_head_decode):
                    if logit_components is None:
                        raise RuntimeError("product_ar_value_as_head decode requires value head logits")
                    if action_token == FLAT_TOKEN_BOND:
                        value_key = "bond_value_logits"
                    elif action_token == FLAT_TOKEN_CHARGE:
                        value_key = "charge_value_logits"
                    elif action_token == FLAT_TOKEN_CHIRAL:
                        value_key = "chiral_value_logits"
                    elif action_token == FLAT_TOKEN_STEREO:
                        value_key = "stereo_value_logits"
                    elif action_token == FLAT_TOKEN_EXPLICIT_H:
                        value_key = "explicit_h_value_logits"
                    else:
                        value_key = "atom_value_logits"
                    if value_key not in logit_components:
                        raise RuntimeError(f"product_ar_value_as_head decode missing {value_key}")
                    value_items = [
                        (lp, int(value), None)
                        for lp, value in _topk_log_probs(logit_components[value_key][row], int(value_topk), valid_min=-1.0e20)
                    ]
                else:
                    start, end = decoder.allowed_value_range_for_action(action_token)
                    if end <= start:
                        continue
                    masked = token_logits[row].new_full(token_logits[row].shape, -1.0e9)
                    masked[start:end] = token_logits[row, start:end]
                    value_items = [
                        (lp, decoder.token_value_for_action(action_token, token_id), int(token_id))
                        for lp, token_id in _topk_log_probs(masked, int(value_topk))
                    ]
                for lp, value, token_id in value_items:
                    action = decoder.token_to_ar_action(action_token)
                    ai = int(state.get("atom_i", 0))
                    aj = int(state.get("atom_j", 0))
                    edit = _product_edit_from_prediction(action, ai, aj, value, axis_maps)
                    used_action_pairs = _append_used_action_pair(item, action_token, ai, aj)
                    used_action_atoms = _append_used_action_atom(item, action_token, ai)
                    if bool(value_as_head_decode):
                        new_prefix = (
                            tuple(item["prefix_token"]),
                            tuple(item["prefix_atom"]),
                            tuple(item["prefix_is_atom"]),
                            tuple(item.get("prefix_pair", tuple())),
                            tuple(item.get("prefix_is_pair", tuple())),
                        )
                    else:
                        new_prefix = _flat_append_prefix(
                            item["prefix_token"],
                            item["prefix_atom"],
                            item["prefix_is_atom"],
                            item.get("prefix_pair", tuple()),
                            item.get("prefix_is_pair", tuple()),
                            token_id=int(token_id),
                        )
                    candidates.append(
                        {
                            "score": base_score + lp,
                            "prefix_token": new_prefix[0],
                            "prefix_atom": new_prefix[1],
                            "prefix_is_atom": new_prefix[2],
                            "prefix_pair": new_prefix[3],
                            "prefix_is_pair": new_prefix[4],
                            "edits": [*item["edits"], edit],
                            "used_action_pairs": used_action_pairs,
                            "used_action_atoms": used_action_atoms,
                            "state": {"expect": "action", "action_token": None, "atom_i": None},
                            "stopped": False,
                        }
                    )
        for item in beams:
            if bool(item["stopped"]) and float(item["score"]) > -1.0e8:
                candidates.append(item)
        if not candidates:
            break
        beams = sorted(candidates, key=lambda entry: float(entry["score"]), reverse=True)[:beam]
        if all(bool(item["stopped"]) for item in beams):
            break

    def _final_rank(item: dict[str, Any]) -> float:
        score = float(item["score"])
        alpha = float(length_norm_alpha)
        if alpha == 0.0:
            return score
        edit_count = max(1, sum(1 for edit in item["edits"] if int(edit.action_type) != AR_ACTION_STOP))
        return score / (float(edit_count) ** alpha)

    final_beams = sorted(
        [item for item in beams if float(item["score"]) > -1.0e8],
        key=_final_rank,
        reverse=True,
    )
    return [
        {
            "score": float(item["score"]),
            "norm_score": float(_final_rank(item)),
            "edits": list(item["edits"]),
            "stopped": bool(item["stopped"]),
        }
        for item in final_beams
    ]


@torch.no_grad()
def _decode_product_ar_one(
    decoder: torch.nn.Module,
    *,
    pair: torch.Tensor,
    atom: torch.Tensor,
    atom_mask: torch.Tensor,
    reactant_bond: torch.Tensor,
    reactant_charge: torch.Tensor | None,
    rc_logits: torch.Tensor | None = None,
    axis_maps: list[int],
    beam_size: int,
    max_steps: int,
    pair_topk: int,
    atom_topk: int,
    value_topk: int,
    stop_logit_bias: float = 0.0,
    min_edits_before_stop: int = 0,
    allow_drop_action: bool = True,
    rc_gating: bool = False,
    rc_topk: int = 16,
    rc_pair_mode: str = "both",
    rc_include_reactant_neighbors: bool = False,
    rc_bias_weight: float = 0.0,
    rc_atom_bias_weight: float | None = None,
    rc_pair_bias_weight: float | None = None,
    rc_bias_score: str = "prob",
    rc_pair_bias_mode: str = "mean",
    rc_bias_normalize: bool = False,
    pair_logit_fusion: str = "raw_sum",
    pair_dynamic_z_weight: float = 1.0,
    pair_static_z_weight: float = 1.0,
    pointer_logit_fusion: str = "raw_sum",
    pointer_dynamic_z_weight: float = 1.0,
    pointer_static_z_weight: float = 1.0,
    pointer_atom_prior_z_weight: float = 0.0,
    no_repeat_action_pair: bool = False,
    no_repeat_action_atom: bool = False,
    joint_pair_actions: bool = False,
    joint_pair_topk: int = 0,
    joint_pair_logprob_weight: float = 1.0,
    joint_pair_logit_bonus_weight: float = 0.0,
    joint_pair_logit_bonus_clamp: float = 4.0,
    joint_pair_targets: str = "bond",
    joint_pair_keep_plain_action: bool = False,
    length_norm_alpha: float = 0.0,
) -> list[dict[str, Any]]:
    if bool(getattr(decoder, "uses_flat_tokens", False)):
        return _decode_product_ar_flat_one(
            decoder,
            pair=pair,
            atom=atom,
            atom_mask=atom_mask,
            reactant_bond=reactant_bond,
            rc_logits=rc_logits,
            axis_maps=axis_maps,
            beam_size=beam_size,
            max_steps=max_steps,
            pair_topk=pair_topk,
            atom_topk=atom_topk,
            value_topk=value_topk,
            stop_logit_bias=float(stop_logit_bias),
            min_edits_before_stop=int(min_edits_before_stop),
            allow_drop_action=bool(allow_drop_action),
            rc_gating=bool(rc_gating),
            rc_topk=int(rc_topk),
            rc_pair_mode=str(rc_pair_mode),
            rc_include_reactant_neighbors=bool(rc_include_reactant_neighbors),
            rc_bias_weight=float(rc_bias_weight),
            rc_atom_bias_weight=rc_atom_bias_weight,
            rc_pair_bias_weight=rc_pair_bias_weight,
            rc_bias_score=str(rc_bias_score),
            rc_pair_bias_mode=str(rc_pair_bias_mode),
            rc_bias_normalize=bool(rc_bias_normalize),
            pair_logit_fusion=str(pair_logit_fusion),
            pair_dynamic_z_weight=float(pair_dynamic_z_weight),
            pair_static_z_weight=float(pair_static_z_weight),
            pointer_logit_fusion=str(pointer_logit_fusion),
            pointer_dynamic_z_weight=float(pointer_dynamic_z_weight),
            pointer_static_z_weight=float(pointer_static_z_weight),
            pointer_atom_prior_z_weight=float(pointer_atom_prior_z_weight),
            no_repeat_action_pair=bool(no_repeat_action_pair),
            no_repeat_action_atom=bool(no_repeat_action_atom),
            joint_pair_actions=bool(joint_pair_actions),
            joint_pair_topk=int(joint_pair_topk),
            joint_pair_logprob_weight=float(joint_pair_logprob_weight),
            joint_pair_logit_bonus_weight=float(joint_pair_logit_bonus_weight),
            joint_pair_logit_bonus_clamp=float(joint_pair_logit_bonus_clamp),
            joint_pair_targets=str(joint_pair_targets),
            joint_pair_keep_plain_action=bool(joint_pair_keep_plain_action),
            length_norm_alpha=float(length_norm_alpha),
        )
    device = atom.device
    n = int(atom.shape[1])
    beam = max(1, int(beam_size))
    current_bond = reactant_bond.to(device=device).long().clamp(0, int(decoder.num_bond_classes) - 1)
    current_bond = torch.maximum(current_bond, current_bond.transpose(1, 2))
    eye = torch.eye(n, device=device, dtype=torch.bool).view(1, n, n)
    current_bond = current_bond.masked_fill(eye, 0).repeat(beam, 1, 1)
    if reactant_charge is None:
        current_charge = torch.zeros((beam, n), device=device, dtype=torch.long)
    else:
        current_charge = reactant_charge.to(device=device).long().clamp(
            int(decoder.charge_min),
            int(decoder.charge_max),
        ).repeat(beam, 1)
    current_chiral = torch.zeros((beam, n), device=device, dtype=torch.long)
    current_stereo = torch.zeros((beam, n, n), device=device, dtype=torch.long)
    current_explicit_h = torch.zeros((beam, n), device=device, dtype=torch.long)
    current_present = atom_mask.to(device=device).long().clamp(0, 1).repeat(beam, 1)
    pair_beam = pair.repeat(beam, 1, 1, 1)
    atom_beam = atom.repeat(beam, 1, 1)
    mask_beam = atom_mask.to(device=device).bool().repeat(beam, 1)
    prev_action = torch.full((beam,), AR_ACTION_STOP, device=device, dtype=torch.long)
    scores = torch.full((beam,), -1.0e9, device=device, dtype=torch.float32)
    scores[0] = 0.0
    histories: list[list[ProductEdit]] = [[] for _ in range(beam)]
    stopped = [False for _ in range(beam)]

    max_steps = max(1, min(int(max_steps), int(decoder.max_steps)))
    for step in range(max_steps):
        active_indices = [idx for idx in range(beam) if float(scores[idx].item()) > -1.0e8 and not stopped[idx]]
        if not active_indices:
            break
        active = torch.as_tensor(active_indices, device=device, dtype=torch.long)
        logits = decoder.step_logits(
            pair_beam.index_select(0, active),
            atom_beam.index_select(0, active),
            mask_beam.index_select(0, active),
            current_bond=current_bond.index_select(0, active),
            current_charge=current_charge.index_select(0, active),
            current_chiral=current_chiral.index_select(0, active),
            current_stereo=current_stereo.index_select(0, active),
            current_explicit_h=current_explicit_h.index_select(0, active),
            current_atom_present=current_present.index_select(0, active),
            step_index=torch.full((len(active_indices),), int(step), device=device, dtype=torch.long),
            prev_action_type=prev_action.index_select(0, active),
        )
        candidates: list[tuple[float, int, int, int, int, int, ProductEdit, bool]] = []
        for beam_row, parent in enumerate(active_indices):
            base_score = float(scores[parent].item())
            action_items = _topk_log_probs(
                logits["action_type_logits"][beam_row],
                int(getattr(decoder, "num_action_topk", 7)) if hasattr(decoder, "num_action_topk") else 7,
                valid_min=-1.0e20,
            )
            pair_items = _topk_log_probs(logits["pair_select_logits"][beam_row], pair_topk)
            atom_items = _topk_log_probs(logits["atom_select_logits"][beam_row], atom_topk)
            for action_lp, action in action_items:
                if action == AR_ACTION_STOP:
                    edit = ProductEdit(AR_ACTION_STOP)
                    candidates.append((base_score + action_lp, parent, action, 0, 0, 0, edit, True))
                elif action in {AR_ACTION_BOND, AR_ACTION_STEREO}:
                    value_logits_name = "bond_value_logits" if action == AR_ACTION_BOND else "stereo_value_logits"
                    for pair_lp, flat_idx in pair_items:
                        ai = int(flat_idx // n)
                        aj = int(flat_idx % n)
                        value_items = _topk_log_probs(
                            logits[value_logits_name][beam_row, ai, aj],
                            value_topk,
                            valid_min=-1.0e20,
                        )
                        for value_lp, value in value_items:
                            edit = _product_edit_from_prediction(action, ai, aj, value, axis_maps)
                            candidates.append(
                                (base_score + action_lp + pair_lp + value_lp, parent, action, ai, aj, value, edit, False)
                            )
                elif action in {AR_ACTION_CHARGE, AR_ACTION_CHIRAL, AR_ACTION_ATOM, AR_ACTION_EXPLICIT_H}:
                    if action == AR_ACTION_CHARGE:
                        value_logits_name = "charge_value_logits"
                    elif action == AR_ACTION_CHIRAL:
                        value_logits_name = "chiral_value_logits"
                    elif action == AR_ACTION_EXPLICIT_H:
                        value_logits_name = "explicit_h_value_logits"
                    else:
                        value_logits_name = "atom_value_logits"
                    for atom_lp, ai in atom_items:
                        value_items = _topk_log_probs(
                            logits[value_logits_name][beam_row, ai],
                            value_topk,
                            valid_min=-1.0e20,
                        )
                        for value_lp, value in value_items:
                            edit = _product_edit_from_prediction(action, ai, 0, value, axis_maps)
                            candidates.append(
                                (base_score + action_lp + atom_lp + value_lp, parent, action, ai, 0, value, edit, False)
                            )
        for idx, was_stopped in enumerate(stopped):
            if was_stopped and float(scores[idx].item()) > -1.0e8:
                candidates.append((float(scores[idx].item()), idx, AR_ACTION_STOP, 0, 0, 0, ProductEdit(AR_ACTION_STOP), True))
        if not candidates:
            break
        candidates = sorted(candidates, key=lambda item: item[0], reverse=True)[:beam]
        parent_index = torch.as_tensor([item[1] for item in candidates], device=device, dtype=torch.long)
        action_tensor = torch.as_tensor([item[2] for item in candidates], device=device, dtype=torch.long)
        atom_i_tensor = torch.as_tensor([item[3] for item in candidates], device=device, dtype=torch.long)
        atom_j_tensor = torch.as_tensor([item[4] for item in candidates], device=device, dtype=torch.long)
        value_tensor = torch.as_tensor([item[5] for item in candidates], device=device, dtype=torch.long)
        current_bond = current_bond.index_select(0, parent_index)
        current_charge = current_charge.index_select(0, parent_index)
        current_chiral = current_chiral.index_select(0, parent_index)
        current_stereo = current_stereo.index_select(0, parent_index)
        current_explicit_h = current_explicit_h.index_select(0, parent_index)
        current_present = current_present.index_select(0, parent_index)
        (
            current_bond,
            current_charge,
            current_chiral,
            current_stereo,
            current_explicit_h,
            current_present,
        ) = decoder._apply_teacher_state(
            action_type=action_tensor,
            atom_i=atom_i_tensor,
            atom_j=atom_j_tensor,
            value=value_tensor,
            current_bond=current_bond,
            current_charge=current_charge,
            current_chiral=current_chiral,
            current_stereo=current_stereo,
            current_explicit_h=current_explicit_h,
            current_atom_present=current_present,
        )
        new_histories: list[list[ProductEdit]] = []
        new_stopped: list[bool] = []
        for item in candidates:
            parent = int(item[1])
            edit = item[6]
            is_stop = bool(item[7])
            if stopped[parent]:
                new_histories.append(list(histories[parent]))
                new_stopped.append(True)
            else:
                new_histories.append([*histories[parent], edit])
                new_stopped.append(is_stop)
        histories = new_histories
        stopped = new_stopped
        scores = torch.as_tensor([item[0] for item in candidates], device=device, dtype=torch.float32)
        prev_action = action_tensor
        if all(stopped):
            break
    def _final_rank(idx: int) -> float:
        score = float(scores[idx].item())
        alpha = float(length_norm_alpha)
        if alpha == 0.0:
            return score
        edit_count = max(1, sum(1 for edit in histories[idx] if int(edit.action_type) != AR_ACTION_STOP))
        return score / (float(edit_count) ** alpha)

    final_indices = sorted(
        [idx for idx in range(len(histories)) if float(scores[idx].item()) > -1.0e8],
        key=_final_rank,
        reverse=True,
    )
    return [
        {
            "score": float(scores[idx].item()),
            "norm_score": float(_final_rank(idx)),
            "edits": histories[idx],
            "stopped": bool(stopped[idx]),
        }
        for idx in final_indices
    ]


@torch.no_grad()
def product_ar_decode_smiles_counts(
    model: torch.nn.Module,
    batch: dict[str, Any],
    product_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
) -> torch.Tensor:
    device = batch["D_R"].device
    counts = torch.zeros((11,), device=device, dtype=torch.float64)
    base = model.module if hasattr(model, "module") else model
    if getattr(base, "product_ar_edit_decoder", None) is None:
        return counts
    decode_batch = _strip_product_ar_teacher(batch)
    decode_source = str(product_cfg.get("decode_ts_guide_source", "predicted") or "predicted").lower()
    if decode_source in {"same", "train", "training"}:
        decode_source = str(product_cfg.get("ts_guide_source", "predicted") or "predicted").lower()
    decode_oracle_prob = float(product_cfg.get("decode_ts_guide_oracle_prob", 0.0) or 0.0)
    if decode_source in {"oracle", "target", "ground_truth", "mixed"}:
        decode_source = "predicted"
        decode_oracle_prob = 0.0
    seed_out = base.forward_product_ar_edits(
        decode_batch,
        ts_guide_source=decode_source,
        ts_guide_mode=str(product_cfg.get("decode_ts_guide_mode", product_cfg.get("ts_guide_mode", "static_pair_bias"))),
        ts_guide_oracle_prob=decode_oracle_prob,
    )
    decoder = base.product_ar_edit_decoder
    pair = seed_out["H_T"]
    atom = seed_out["R_TS_final"]
    atom_mask = seed_out["R_atom_mask"]
    rc_logits = seed_out.get("product_rc_logits")
    reactant_bond = batch.get("R_bond_type_matrix")
    if reactant_bond is None:
        reactant_bond = torch.zeros_like(batch["D_R"], dtype=torch.long)
    reactant_charge = batch.get("formal_charge")
    beam_size = int(product_cfg.get("decode_beam_size", product_cfg.get("beam_size", 5)) or 5)
    topk = int(product_cfg.get("decode_topk", 5) or 5)
    max_steps = int(
        product_cfg.get(
            "decode_max_steps",
            product_cfg.get("product_ar_max_steps", model_cfg.get("product_ar_max_steps", getattr(decoder, "max_steps", 64))),
        )
        or getattr(decoder, "max_steps", 64)
    )
    pair_topk = int(product_cfg.get("decode_pair_topk", max(8, beam_size * 2)) or max(8, beam_size * 2))
    atom_topk = int(product_cfg.get("decode_atom_topk", max(8, beam_size * 2)) or max(8, beam_size * 2))
    value_topk = int(product_cfg.get("decode_value_topk", 3) or 3)
    decode_length_norm_alpha = float(product_cfg.get("decode_length_norm_alpha", 0.0) or 0.0)
    decode_rc_gating = bool(product_cfg.get("decode_rc_gating", product_cfg.get("reaction_center_gating", False)))
    if decode_rc_gating and rc_logits is None:
        raise RuntimeError("product.decode_rc_gating=true requires model.use_product_reaction_center_head=true")
    decode_rc_topk = int(product_cfg.get("decode_rc_topk", product_cfg.get("reaction_center_topk", 16)) or 16)
    decode_rc_pair_mode = str(product_cfg.get("decode_rc_pair_mode", "both") or "both")
    decode_rc_include_reactant_neighbors = bool(product_cfg.get("decode_rc_include_reactant_neighbors", False))
    allow_drop_action = bool(product_cfg.get("decode_allow_drop", product_cfg.get("include_atom_edits", True)))
    decode_rc_bias_weight = float(product_cfg.get("decode_rc_bias_weight", product_cfg.get("product_ar_rc_bias_weight", 0.0)) or 0.0)
    decode_rc_atom_bias_weight = float(
        product_cfg.get(
            "decode_rc_atom_bias_weight",
            product_cfg.get(
                "decode_rc_pointer_bias_weight",
                product_cfg.get("product_ar_rc_atom_bias_weight", decode_rc_bias_weight),
            ),
        )
        or 0.0
    )
    decode_rc_pair_bias_weight = float(
        product_cfg.get(
            "decode_rc_pair_bias_weight",
            product_cfg.get("product_ar_rc_pair_bias_weight", decode_rc_bias_weight),
        )
        or 0.0
    )
    decode_rc_bias_score = str(product_cfg.get("decode_rc_bias_score", product_cfg.get("product_ar_rc_bias_score", "prob")) or "prob")
    decode_rc_bias_normalize = bool(
        product_cfg.get("decode_rc_bias_normalize", product_cfg.get("product_ar_rc_bias_normalize", False))
    )
    decode_rc_pair_bias_mode = str(
        product_cfg.get("decode_rc_pair_bias_mode", product_cfg.get("product_ar_rc_pair_bias_mode", "mean")) or "mean"
    )
    decode_pair_logit_fusion = str(
        product_cfg.get(
            "decode_pair_logit_fusion",
            product_cfg.get("product_ar_pair_logit_fusion", model_cfg.get("product_ar_pair_logit_fusion", "raw_sum")),
        )
        or "raw_sum"
    )
    decode_pair_dynamic_z_weight = float(
        product_cfg.get(
            "decode_pair_dynamic_z_weight",
            product_cfg.get("product_ar_pair_dynamic_z_weight", model_cfg.get("product_ar_pair_dynamic_z_weight", 1.0)),
        )
        or 0.0
    )
    decode_pair_static_z_weight = float(
        product_cfg.get(
            "decode_pair_static_z_weight",
            product_cfg.get("product_ar_pair_static_z_weight", model_cfg.get("product_ar_pair_static_z_weight", 1.0)),
        )
        or 0.0
    )
    decode_pointer_logit_fusion = str(
        product_cfg.get(
            "decode_pointer_logit_fusion",
            product_cfg.get(
                "product_ar_pointer_logit_fusion",
                model_cfg.get("product_ar_pointer_logit_fusion", "raw_sum"),
            ),
        )
        or "raw_sum"
    )
    decode_pointer_dynamic_z_weight = float(
        product_cfg.get(
            "decode_pointer_dynamic_z_weight",
            product_cfg.get(
                "product_ar_pointer_dynamic_z_weight",
                model_cfg.get("product_ar_pointer_dynamic_z_weight", 1.0),
            ),
        )
        or 0.0
    )
    decode_pointer_static_z_weight = float(
        product_cfg.get(
            "decode_pointer_static_z_weight",
            product_cfg.get(
                "product_ar_pointer_static_z_weight",
                model_cfg.get("product_ar_pointer_static_z_weight", 1.0),
            ),
        )
        or 0.0
    )
    decode_pointer_atom_prior_z_weight = float(
        product_cfg.get(
            "decode_pointer_atom_prior_z_weight",
            product_cfg.get(
                "product_ar_pointer_atom_prior_z_weight",
                model_cfg.get("product_ar_pointer_atom_prior_z_weight", 0.0),
            ),
        )
        or 0.0
    )
    decode_no_repeat_action_pair = bool(
        product_cfg.get("decode_no_repeat_action_pair", product_cfg.get("product_ar_no_repeat_action_pair", False))
    )
    decode_no_repeat_action_atom = bool(
        product_cfg.get("decode_no_repeat_action_atom", product_cfg.get("product_ar_no_repeat_action_atom", False))
    )
    component_selection = bool(
        product_cfg.get("decode_component_selection", product_cfg.get("component_selection", False))
    )
    largest_component_baseline = bool(product_cfg.get("decode_largest_component_baseline", component_selection))
    if component_selection and getattr(base, "product_component_selector", None) is None:
        raise RuntimeError("product.decode_component_selection=true requires model.use_product_component_selector_head=true")
    bsz = int(atom.shape[0])
    for bidx in range(bsz):
        reactants_mapped, products_mapped = _split_mapped_fields(batch, bidx)
        if not reactants_mapped or not products_mapped:
            continue
        try:
            gold = canonical_product_smiles_from_mapped(products_mapped, isomeric=True)
        except Exception:
            continue
        axis_maps = _axis_to_atom_maps(batch, bidx, int(atom.shape[1]))
        candidates = _decode_product_ar_one(
            decoder,
            pair=pair[bidx : bidx + 1],
            atom=atom[bidx : bidx + 1],
            atom_mask=atom_mask[bidx : bidx + 1],
            reactant_bond=reactant_bond[bidx : bidx + 1],
            reactant_charge=reactant_charge[bidx : bidx + 1] if torch.is_tensor(reactant_charge) else None,
            rc_logits=rc_logits[bidx : bidx + 1] if torch.is_tensor(rc_logits) else None,
            axis_maps=axis_maps,
            beam_size=beam_size,
            max_steps=max_steps,
            pair_topk=pair_topk,
            atom_topk=atom_topk,
            value_topk=value_topk,
            stop_logit_bias=float(product_cfg.get("decode_stop_logit_bias", 0.0) or 0.0),
            min_edits_before_stop=int(product_cfg.get("decode_min_edits_before_stop", 0) or 0),
            allow_drop_action=allow_drop_action,
            rc_gating=decode_rc_gating,
            rc_topk=decode_rc_topk,
            rc_pair_mode=decode_rc_pair_mode,
            rc_include_reactant_neighbors=decode_rc_include_reactant_neighbors,
            rc_bias_weight=decode_rc_bias_weight,
            rc_atom_bias_weight=decode_rc_atom_bias_weight,
            rc_pair_bias_weight=decode_rc_pair_bias_weight,
            rc_bias_score=decode_rc_bias_score,
            rc_pair_bias_mode=decode_rc_pair_bias_mode,
            rc_bias_normalize=decode_rc_bias_normalize,
            pair_logit_fusion=decode_pair_logit_fusion,
            pair_dynamic_z_weight=decode_pair_dynamic_z_weight,
            pair_static_z_weight=decode_pair_static_z_weight,
            pointer_logit_fusion=decode_pointer_logit_fusion,
            pointer_dynamic_z_weight=decode_pointer_dynamic_z_weight,
            pointer_static_z_weight=decode_pointer_static_z_weight,
            pointer_atom_prior_z_weight=decode_pointer_atom_prior_z_weight,
            no_repeat_action_pair=decode_no_repeat_action_pair,
            no_repeat_action_atom=decode_no_repeat_action_atom,
            joint_pair_actions=bool(product_cfg.get("decode_joint_pair_actions", False)),
            joint_pair_topk=int(product_cfg.get("decode_joint_pair_topk", pair_topk) or pair_topk),
            joint_pair_logprob_weight=float(product_cfg.get("decode_joint_pair_logprob_weight", 1.0) or 0.0),
            joint_pair_logit_bonus_weight=float(product_cfg.get("decode_joint_pair_logit_bonus_weight", 0.0) or 0.0),
            joint_pair_logit_bonus_clamp=float(product_cfg.get("decode_joint_pair_logit_bonus_clamp", 4.0) or 4.0),
            joint_pair_targets=str(product_cfg.get("decode_joint_pair_targets", "bond") or "bond"),
            joint_pair_keep_plain_action=bool(product_cfg.get("decode_joint_pair_keep_plain_action", False)),
            length_norm_alpha=decode_length_norm_alpha,
        )
        if not candidates:
            continue
        counts[0] += 1.0
        top1_len = 0
        top1_stopped = False
        decoded: list[str | None] = []
        decoded_largest: list[str | None] = []
        for cand in candidates[:topk]:
            edits = cand["edits"]
            if cand is candidates[0]:
                top1_len = sum(1 for edit in edits if int(edit.action_type) != AR_ACTION_STOP)
                top1_stopped = any(int(edit.action_type) == AR_ACTION_STOP for edit in edits)
            keep_maps: set[int] | None = None
            largest_keep_maps: set[int] | None = None
            if component_selection or largest_component_baseline:
                try:
                    comp = _predicted_component_candidates(
                        reactant_bond=reactant_bond[bidx : bidx + 1],
                        atom_mask=atom_mask[bidx : bidx + 1],
                        axis_maps=axis_maps,
                        edits=edits,
                    )
                    if comp["keep_maps"]:
                        largest_idx = max(0, min(int(comp["largest_idx"]), len(comp["keep_maps"]) - 1))
                        largest_keep_maps = set(comp["keep_maps"][largest_idx])
                        if component_selection:
                            comp_logits = base.product_component_selector(
                                atom[bidx : bidx + 1],
                                comp["masks"].unsqueeze(0),
                                comp["features"].unsqueeze(0),
                                rc_logits=rc_logits[bidx : bidx + 1] if torch.is_tensor(rc_logits) else None,
                            )
                            comp_idx = int(comp_logits[0].argmax().item())
                            comp_idx = max(0, min(comp_idx, len(comp["keep_maps"]) - 1))
                            keep_maps = set(comp["keep_maps"][comp_idx])
                            counts[10] += 1.0
                except Exception:
                    keep_maps = None
                    largest_keep_maps = None
            try:
                if component_selection and keep_maps is None:
                    raise RuntimeError("component selection produced no product component")
                decoded.append(
                    canonical_product_smiles_from_edits(
                        reactants_mapped,
                        edits,
                        charge_min=int(model_cfg.get("product_charge_min", -4)),
                        keep_atom_maps=keep_maps,
                    )
                )
            except Exception:
                decoded.append(None)
            if largest_component_baseline:
                try:
                    decoded_largest.append(
                        canonical_product_smiles_from_edits(
                            reactants_mapped,
                            edits,
                            charge_min=int(model_cfg.get("product_charge_min", -4)),
                            keep_atom_maps=largest_keep_maps,
                        )
                    )
                except Exception:
                    decoded_largest.append(None)
        counts[4] += float(len(decoded))
        valid = [smiles for smiles in decoded if smiles]
        counts[3] += float(len(valid))
        counts[5] += 1.0 if top1_stopped else 0.0
        counts[6] += float(top1_len)
        if decoded and decoded[0] == gold:
            counts[1] += 1.0
        if any(smiles == gold for smiles in decoded):
            counts[2] += 1.0
        if decoded_largest:
            valid_largest = [smiles for smiles in decoded_largest if smiles]
            counts[9] += float(len(valid_largest))
            if decoded_largest[0] == gold:
                counts[7] += 1.0
            if any(smiles == gold for smiles in decoded_largest):
                counts[8] += 1.0
    return counts


def make_train_loss_cfg(loss_cfg: dict[str, Any], train_cfg: dict[str, Any]) -> dict[str, Any]:
    """Use cheap train-time diagnostics while keeping the optimization loss intact.

    Full Product edit-set/top-k diagnostics are still computed during eval. During
    training they can dominate wall time for the direct edit proposer, so this
    narrows only metric sweeps and optional detached diagnostics.
    """

    if not bool(train_cfg.get("fast_train_metrics", False)):
        return loss_cfg
    cfg = dict(loss_cfg)
    if "fast_train_change_thresholds" in train_cfg:
        cfg["change_thresholds"] = list(train_cfg.get("fast_train_change_thresholds") or [])
    else:
        cfg["change_thresholds"] = [0.70, 0.74, 0.78]
    if "fast_train_topk_change_values" in train_cfg:
        cfg["topk_change_values"] = list(train_cfg.get("fast_train_topk_change_values") or [])
    else:
        cfg["topk_change_values"] = [4, 8, 16]
    if not bool(train_cfg.get("fast_train_optional_diagnostics", False)):
        for key in (
            "log_adaptive_count_sources",
            "log_pool_coverage_metrics",
            "log_typed_pool_coverage_metrics",
            "log_product_editset_decode_metrics",
            "log_product_editset_coverage_metrics",
            "log_product_editset_topcount_metrics",
            "log_product_editset_candidate_set_metrics",
        ):
            cfg[key] = False
    fast_loss_overrides = {
        "fast_train_lambda_product_editset_candidate_set_exact": "lambda_product_editset_candidate_set_exact",
        "fast_train_product_editset_candidate_set_count_window": "product_editset_candidate_set_count_window",
        "fast_train_product_editset_candidate_set_count_top_classes": "product_editset_candidate_set_count_top_classes",
        "fast_train_product_editset_candidate_set_max_candidates": "product_editset_candidate_set_max_candidates",
        "fast_train_product_editset_candidate_set_max_decoded_candidates": "product_editset_candidate_set_max_decoded_candidates",
        "fast_train_product_editset_candidate_set_lane_combo_max_enumerate": "product_editset_candidate_set_lane_combo_max_enumerate",
        "fast_train_product_editset_candidate_set_formed_lane_combo_width": "product_editset_candidate_set_formed_lane_combo_width",
        "fast_train_product_editset_candidate_set_broken_lane_combo_width": "product_editset_candidate_set_broken_lane_combo_width",
        "fast_train_product_editset_candidate_set_order_lane_combo_width": "product_editset_candidate_set_order_lane_combo_width",
        "fast_train_product_editset_candidate_set_class_variant_max_extra": "product_editset_candidate_set_class_variant_max_extra",
        "fast_train_product_editset_candidate_set_class_variant_combo_pool": "product_editset_candidate_set_class_variant_combo_pool",
    }
    for train_key, loss_key in fast_loss_overrides.items():
        if train_key in train_cfg:
            cfg[loss_key] = train_cfg[train_key]
    if bool(train_cfg.get("skip_train_diagnostics", train_cfg.get("train_loss_only_metrics", False))):
        cfg["skip_diagnostics"] = True
    return cfg


def sample_product_eval_timesteps(model: torch.nn.Module, batch_size: int, device: torch.device, *, seed: int) -> torch.Tensor:
    base = model.module if hasattr(model, "module") else model
    scheduler = base.scheduler
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    mode = str(getattr(scheduler, "timestep_sampling", "uniform") or "uniform").lower()
    if mode in {"uniform", "randint"}:
        return torch.randint(0, int(scheduler.num_timesteps), (batch_size,), device=device, dtype=torch.long, generator=gen)
    if mode == "logit_normal_clean_biased":
        z = torch.randn((batch_size,), device=device, generator=gen) * float(scheduler.logit_normal_std) + float(scheduler.logit_normal_mean)
        u = 1.0 - torch.sigmoid(z)
        t = torch.clamp((u * float(int(scheduler.num_timesteps) - 1)).round(), 0, int(scheduler.num_timesteps) - 1).long()
        mix = float(getattr(scheduler, "uniform_mix_prob", 0.0) or 0.0)
        if mix > 0.0:
            uniform_t = torch.randint(0, int(scheduler.num_timesteps), (batch_size,), device=device, dtype=torch.long, generator=gen)
            use_uniform = torch.rand((batch_size,), device=device, generator=gen) < mix
            t = torch.where(use_uniform, uniform_t, t)
        return t
    return scheduler.sample_timesteps(batch_size, device)


def product_reactant_bond_state(model: torch.nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    base = model.module if hasattr(model, "module") else model
    num_classes = int(base.product_bond_head.head[-1].out_features) - 1
    if "R_bond_type_matrix" in batch:
        return base._clean_bond_matrix(batch["R_bond_type_matrix"].to(device=batch["D_R"].device), num_classes=num_classes)
    return torch.zeros_like(batch["P_bond_type_matrix"].to(device=batch["D_R"].device).long())


def product_uses_delta_action(model: torch.nn.Module) -> bool:
    base = model.module if hasattr(model, "module") else model
    return str(getattr(base, "product_bond_diffusion_target", "product_bonds")) == "delta_action"


def product_initial_bond_state(model: torch.nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    base = model.module if hasattr(model, "module") else model
    if product_uses_delta_action(model):
        shape = tuple(batch["P_bond_type_matrix"].shape)
        if str(getattr(base, "product_delta_state_mode", "discrete")) == "continuous":
            state = torch.zeros(
                (*shape, int(getattr(base, "product_delta_num_classes", 6)) - 1),
                device=batch["D_R"].device,
                dtype=batch["D_R"].dtype,
            )
            if "bond_valid_mask" in batch:
                valid = batch["bond_valid_mask"].to(device=state.device).bool()
                state = state.masked_fill(~valid.unsqueeze(-1), 0.0)
            return state
        return torch.zeros(shape, device=batch["D_R"].device, dtype=torch.long)
    return product_reactant_bond_state(model, batch)


def product_next_rollout_state(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    out: dict[str, torch.Tensor],
) -> torch.Tensor:
    base = model.module if hasattr(model, "module") else model
    if product_uses_delta_action(model):
        if "product_delta_logits" not in out:
            raise RuntimeError("delta_action Product diffusion requires product_delta_logits for rollout")
        delta_logits = out["product_delta_logits"]
        if str(getattr(base, "product_delta_state_mode", "discrete")) == "continuous":
            probs = torch.softmax(delta_logits.float(), dim=-1)[..., 1:].to(dtype=batch["D_R"].dtype)
            probs = 0.5 * (probs + probs.transpose(1, 2))
            n = probs.shape[1]
            eye = torch.eye(n, device=probs.device, dtype=torch.bool).view(1, n, n, 1)
            probs = probs.masked_fill(eye, 0.0)
            if "bond_valid_mask" in batch:
                valid = batch["bond_valid_mask"].to(device=probs.device).bool()
                probs = probs.masked_fill(~valid.unsqueeze(-1), 0.0)
            return probs.detach()
        actions = delta_logits.argmax(dim=-1)
        actions = base._clean_bond_matrix(actions, num_classes=int(getattr(base, "product_delta_num_classes", 6)) - 1)
        if "bond_valid_mask" in batch:
            valid = batch["bond_valid_mask"].to(device=actions.device).bool()
            actions = actions.masked_fill(~valid, 0)
        return actions.detach()
    pred = out["product_bond_logits"].argmax(dim=-1)
    return base._clean_bond_matrix(pred, num_classes=base.product_bond_head.head[-1].out_features - 1).detach()


def product_state_as_product_matrix(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    state: torch.Tensor,
) -> torch.Tensor:
    base = model.module if hasattr(model, "module") else model
    if not product_uses_delta_action(model):
        return state.long()
    if state.ndim == 4:
        keep = torch.zeros((*state.shape[:-1], 1), device=state.device, dtype=state.dtype)
        actions = torch.cat([keep, state], dim=-1).argmax(dim=-1).long()
    else:
        actions = state.long()
    return base.apply_product_delta_actions(product_reactant_bond_state(model, batch), actions)


def forward_product_reactant_start(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    product_cfg: dict[str, Any],
) -> dict[str, torch.Tensor]:
    base = model.module if hasattr(model, "module") else model
    base.scheduler.to(batch["D_R"].device)
    t = torch.full(
        (batch["D_R"].shape[0],),
        int(base.scheduler.num_timesteps) - 1,
        device=batch["D_R"].device,
        dtype=torch.long,
    )
    return model(
        batch,
        task="product_bond_diffusion",
        t=t,
        product_bond_state=product_initial_bond_state(model, batch),
        product_ts_guide_source=str(product_cfg.get("ts_guide_source", "predicted")),
        product_ts_guide_mode=str(product_cfg.get("ts_guide_mode", "static_pair_bias")),
        product_ts_guide_oracle_prob=float(product_cfg.get("ts_guide_oracle_prob", 0.0) or 0.0),
    )


def add_reactant_start_training_loss(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    metrics: dict[str, torch.Tensor],
    loss_cfg: dict[str, Any],
    product_cfg: dict[str, Any],
) -> dict[str, torch.Tensor]:
    weight = float(loss_cfg.get("lambda_product_reactant_start", loss_cfg.get("lambda_rollout_bond", 0.0)) or 0.0)
    if weight <= 0.0:
        return metrics
    rs_out = forward_product_reactant_start(model, batch, product_cfg=product_cfg)
    rs_metrics = compute_product_bond_loss(rs_out, batch, loss_cfg)
    rs_metrics = add_product_bond_diffusion_metrics(rs_metrics, rs_out, batch)
    updated = dict(metrics)
    updated["loss"] = metrics["loss"] + weight * rs_metrics["loss"]
    updated["loss_reactant_start"] = rs_metrics["loss"].detach()
    updated["reactant_start_aux_used"] = metrics["loss"].new_tensor(1.0)
    if "change_F1" in rs_metrics:
        updated["reactant_start_change_F1"] = rs_metrics["change_F1"].detach()
    if "change_F1_threshold_best" in rs_metrics:
        updated["reactant_start_change_F1_threshold_best"] = rs_metrics["change_F1_threshold_best"].detach()
    if "matrix_exact_match_threshold_best" in rs_metrics:
        updated["reactant_start_matrix_exact_match_threshold_best"] = rs_metrics["matrix_exact_match_threshold_best"].detach()
    if "product_bond_keep_prob" in rs_metrics:
        updated["reactant_start_keep_prob"] = rs_metrics["product_bond_keep_prob"].detach()
    return updated


def distributed_rank0_rand(device: torch.device) -> torch.Tensor:
    value = torch.rand((), device=device)
    if dist.is_available() and dist.is_initialized():
        if dist.get_rank() != 0:
            value = torch.empty((), device=device)
        dist.broadcast(value, src=0)
    return value


def distributed_rank0_randint(low: int, high: int, device: torch.device) -> torch.Tensor:
    value = torch.randint(int(low), int(high), (), device=device, dtype=torch.long)
    if dist.is_available() and dist.is_initialized():
        if dist.get_rank() != 0:
            value = torch.empty((), device=device, dtype=torch.long)
        dist.broadcast(value, src=0)
    return value


@torch.no_grad()
def product_rollout_prefix_state(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    product_cfg: dict[str, Any],
    prefix_steps: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Generate a target-free Product bond state after a short no-grad rollout prefix."""
    base = model.module if hasattr(model, "module") else model
    device = batch["D_R"].device
    module_modes = {module: bool(module.training) for module in base.modules()}
    base.eval()
    try:
        base.scheduler.to(device)
        max_t = int(base.scheduler.num_timesteps) - 1
        steps = max(1, int(product_cfg.get("categorical_eval_steps", product_cfg.get("categorical_inference_steps", 8)) or 1))
        values = np.linspace(max_t, 0, steps).round().astype(np.int64).tolist()
        deduped: list[int] = []
        for value in values:
            ivalue = int(max(0, min(max_t, value)))
            if not deduped or deduped[-1] != ivalue:
                deduped.append(ivalue)
        if not deduped or deduped[-1] != 0:
            deduped.append(0)
        max_prefix = max(0, len(deduped) - 1)
        used_steps = int(max(0, min(int(prefix_steps), max_prefix)))
        source = str(product_cfg.get("ts_guide_source", "predicted"))
        mode = str(product_cfg.get("ts_guide_mode", "static_pair_bias"))
        oracle_prob = float(product_cfg.get("ts_guide_oracle_prob", 0.0) or 0.0)
        state = product_initial_bond_state(model, batch)
        ts_pair_bias = None
        ts_distance = None
        if str(mode).lower() != "none":
            feature_batch = base.reactant_feature_batch(batch)
            memory = base.memory(feature_batch)
            ts_pair_bias, ts_distance = base.product_ts_guidance_pair_bias(
                batch,
                memory,
                source=source,
                mode=mode,
                oracle_prob=oracle_prob,
            )
        for t_value in deduped[:used_steps]:
            t = torch.full((state.shape[0],), int(t_value), device=device, dtype=torch.long)
            out = base.forward_product_bonds(
                batch,
                bond_state=state,
                t=t,
                ts_pair_bias=ts_pair_bias,
                ts_guide_distance=ts_distance,
                ts_guide_mode=mode,
            )
            state = product_next_rollout_state(model, batch, out)
        next_t = int(deduped[used_steps])
        t_next = torch.full((state.shape[0],), next_t, device=device, dtype=torch.long)
        return state.detach(), t_next, used_steps
    finally:
        for module, mode in module_modes.items():
            module.train(mode)


def add_rollout_prefix_training_loss(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    metrics: dict[str, torch.Tensor],
    loss_cfg: dict[str, Any],
    product_cfg: dict[str, Any],
) -> dict[str, torch.Tensor]:
    weight = float(loss_cfg.get("lambda_product_rollout_prefix", loss_cfg.get("lambda_rollout_prefix_bond", 0.0)) or 0.0)
    prob = float(product_cfg.get("train_rollout_prefix_prob", product_cfg.get("rollout_prefix_prob", 0.0)) or 0.0)
    if weight <= 0.0 or prob <= 0.0:
        return metrics
    device = batch["D_R"].device
    if bool(distributed_rank0_rand(device) >= prob):
        updated = dict(metrics)
        updated["rollout_prefix_used"] = metrics["loss"].new_tensor(0.0)
        return updated
    prefix_steps = int(product_cfg.get("train_rollout_prefix_steps", product_cfg.get("rollout_prefix_steps", 1)) or 1)
    if bool(product_cfg.get("train_rollout_prefix_random_steps", product_cfg.get("rollout_prefix_random_steps", True))):
        prefix_steps = int(distributed_rank0_randint(1, max(1, prefix_steps) + 1, device).item())
    prefix_state, prefix_t, used_steps = product_rollout_prefix_state(
        model,
        batch,
        product_cfg=product_cfg,
        prefix_steps=prefix_steps,
    )
    rp_out = model(
        batch,
        task="product_bond_diffusion",
        t=prefix_t,
        product_bond_state=prefix_state,
        product_ts_guide_source=str(product_cfg.get("ts_guide_source", "predicted")),
        product_ts_guide_mode=str(product_cfg.get("ts_guide_mode", "static_pair_bias")),
        product_ts_guide_oracle_prob=float(product_cfg.get("ts_guide_oracle_prob", 0.0) or 0.0),
    )
    rp_metrics = compute_product_bond_loss(rp_out, batch, loss_cfg)
    rp_metrics = add_product_bond_diffusion_metrics(rp_metrics, rp_out, batch)
    updated = dict(metrics)
    updated["loss"] = metrics["loss"] + weight * rp_metrics["loss"]
    updated["loss_rollout_prefix"] = rp_metrics["loss"].detach()
    updated["rollout_prefix_used"] = metrics["loss"].new_tensor(1.0)
    updated["rollout_prefix_steps"] = metrics["loss"].new_tensor(float(used_steps))
    prefix_product = product_state_as_product_matrix(model, batch, prefix_state)
    target = batch["P_bond_type_matrix"].to(device=prefix_product.device, dtype=prefix_product.dtype)
    valid = batch["bond_valid_mask"].to(device=prefix_product.device).bool()
    offdiag = ~torch.eye(prefix_product.shape[1], device=prefix_product.device, dtype=torch.bool).unsqueeze(0)
    state_mask = valid & offdiag
    denom = state_mask.float().sum().clamp_min(1.0)
    updated["rollout_prefix_state_acc"] = ((prefix_product == target) & state_mask).float().sum().detach() / denom
    updated["rollout_prefix_state_changed_rate"] = ((prefix_product != target) & state_mask).float().sum().detach() / denom
    if "change_F1" in rp_metrics:
        updated["rollout_prefix_change_F1"] = rp_metrics["change_F1"].detach()
    if "change_F1_threshold_best" in rp_metrics:
        updated["rollout_prefix_change_F1_threshold_best"] = rp_metrics["change_F1_threshold_best"].detach()
    if "matrix_exact_match_threshold_best" in rp_metrics:
        updated["rollout_prefix_matrix_exact_match_threshold_best"] = rp_metrics["matrix_exact_match_threshold_best"].detach()
    if "product_bond_keep_prob" in rp_metrics:
        updated["rollout_prefix_keep_prob"] = rp_metrics["product_bond_keep_prob"].detach()
    return updated


def maybe_add_ts_aux_loss(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    metrics: dict[str, torch.Tensor],
    loss_cfg: dict[str, Any],
    *,
    distance_scale: float,
) -> dict[str, torch.Tensor]:
    """Optionally add TS auxiliary loss for mixed-modality Product batches.

    TS-missing samples are kept in the Product batch, but `compute_ts_training_losses`
    masks them out via `batch["has_ts"]`. This keeps the all-SMILES Product path
    from silently treating D_R placeholders as TS labels.
    """
    lambda_ts_aux = float(loss_cfg.get("lambda_ts_aux", 0.0) or 0.0)
    if lambda_ts_aux <= 0.0:
        return metrics
    if "has_ts" in batch and not bool(batch["has_ts"].to(device=next(iter(metrics.values())).device).bool().any()):
        zero = metrics["loss"] * 0.0
        updated = dict(metrics)
        updated["loss_product_bond_total"] = metrics["loss"].detach()
        updated["loss_ts_aux"] = zero
        updated["ts_aux_has_ts_rate"] = zero
        return updated
    ts_model = model.module if hasattr(model, "module") else model
    ts_out = ts_model(batch, task="ts")
    ts_losses = compute_ts_training_losses(
        ts_out,
        batch,
        loss_cfg,
        distance_scale=float(distance_scale),
        rec_weight=float(loss_cfg.get("lambda_ts_rec", 1.0)),
    )
    updated = dict(metrics)
    product_loss = metrics["loss"]
    aux_loss = float(lambda_ts_aux) * ts_losses["loss"]
    updated["loss"] = product_loss + aux_loss
    updated["loss_product_bond_total"] = product_loss.detach()
    updated["loss_ts_aux"] = aux_loss
    if "has_ts" in batch:
        updated["ts_aux_has_ts_rate"] = batch["has_ts"].to(device=product_loss.device, dtype=product_loss.dtype).mean()
    else:
        updated["ts_aux_has_ts_rate"] = product_loss.new_tensor(1.0)
    for src_key, dst_key in (
        ("loss_ts_rec", "ts_aux_loss_ts_rec"),
        ("loss_delta", "ts_aux_loss_delta"),
        ("loss_ts_ddpm", "ts_aux_loss_ts_ddpm"),
        ("loss_lddt", "ts_aux_loss_lddt"),
        ("model_minus_reactant_copy_rmse_A", "ts_aux_model_minus_reactant_copy_rmse_A"),
    ):
        if src_key in ts_losses:
            updated[dst_key] = ts_losses[src_key].detach()
    return updated


@torch.no_grad()
def sample_product_bond_logits(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    product_cfg: dict[str, Any],
    device: torch.device,
    seed: int,
) -> dict[str, torch.Tensor]:
    base = model.module if hasattr(model, "module") else model
    was_training = bool(base.training)
    base.eval()
    try:
        base.scheduler.to(device)
        max_t = int(base.scheduler.num_timesteps) - 1
        steps = max(1, int(product_cfg.get("categorical_eval_steps", product_cfg.get("categorical_inference_steps", 8)) or 1))
        source = str(product_cfg.get("ts_guide_source", "predicted"))
        mode = str(product_cfg.get("ts_guide_mode", "static_pair_bias"))
        oracle_prob = float(product_cfg.get("ts_guide_oracle_prob", 0.0) or 0.0)
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))
        state = product_initial_bond_state(base, batch)
        ts_pair_bias = None
        ts_distance = None
        if str(mode).lower() != "none":
            feature_batch = base.reactant_feature_batch(batch)
            memory = base.memory(feature_batch)
            ts_pair_bias, ts_distance = base.product_ts_guidance_pair_bias(
                batch,
                memory,
                source=source,
                mode=mode,
                oracle_prob=oracle_prob,
            )
        values = np.linspace(max_t, 0, steps).round().astype(np.int64).tolist()
        deduped: list[int] = []
        for value in values:
            ivalue = int(max(0, min(max_t, value)))
            if not deduped or deduped[-1] != ivalue:
                deduped.append(ivalue)
        if not deduped or deduped[-1] != 0:
            deduped.append(0)
        out: dict[str, torch.Tensor] | None = None
        for t_value in deduped:
            t = torch.full((state.shape[0],), int(t_value), device=device, dtype=torch.long)
            out = base.forward_product_bonds(
                batch,
                bond_state=state,
                t=t,
                ts_pair_bias=ts_pair_bias,
                ts_guide_distance=ts_distance,
                ts_guide_mode=mode,
            )
            state = product_next_rollout_state(base, batch, out)
        assert out is not None
        out["product_bond_state"] = state
        if product_uses_delta_action(base):
            num_classes = int(base.product_bond_head.head[-1].out_features)
            target = base._clean_bond_matrix(
                batch["P_bond_type_matrix"].to(device=device),
                num_classes=num_classes - 1,
            )
            reactant = product_reactant_bond_state(base, batch)
            out["product_delta_target"] = base.product_delta_action_target(reactant, target)
        return out
    finally:
        if was_training:
            base.train()


@torch.no_grad()
def sample_product_distances(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    device: torch.device,
    ddim_steps: int,
    seed: int,
    clip_min: float,
    clip_max: float,
    teacher_force_bonds: bool = False,
) -> torch.Tensor:
    base = model.module if hasattr(model, "module") else model
    base.eval()
    base.scheduler.to(device)
    feature_batch = base.reactant_feature_batch(batch)
    memory = base.memory(feature_batch)
    atom_mask = memory["R_atom_mask"]
    pair_mask = atom_mask[:, :, None].bool() & atom_mask[:, None, :].bool()
    shape = tuple(batch["D_P"].shape)
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    xt = sample_symmetric_noise(shape, device=device, dtype=batch["D_P"].dtype, generator=gen)
    xt = symmetrize_zero_diagonal(xt) * pair_mask.to(xt.dtype)
    bond_logits = None
    if getattr(base, "product_bond_head", None) is not None and not bool(teacher_force_bonds):
        bond_logits = base.forward_product_bonds(batch)["product_bond_logits"].detach()
    max_t = int(base.scheduler.num_timesteps) - 1
    step_values = np.linspace(max_t, 0, int(ddim_steps)).round().astype(np.int64).tolist()
    deduped: list[int] = []
    for value in step_values:
        ivalue = int(max(0, min(max_t, value)))
        if not deduped or deduped[-1] != ivalue:
            deduped.append(ivalue)
    if not deduped or deduped[-1] != 0:
        deduped.append(0)
    pred_x0 = xt
    pred_distance = xt
    for idx, t_value in enumerate(deduped):
        t = torch.full((shape[0],), int(t_value), device=device, dtype=torch.long)
        out = base.denoise_product_state(
            batch,
            memory=memory,
            p_t=xt,
            t=t,
            product_bond_logits=bond_logits,
            teacher_force_bonds=bool(teacher_force_bonds),
        )
        pred_x0 = symmetrize_zero_diagonal(out["product_diffusion_x0_hat"]) * pair_mask.to(xt.dtype)
        pred_distance = out["D_hat_P"].clamp(float(clip_min), float(clip_max))
        pred_distance = symmetrize_zero_diagonal(pred_distance) * pair_mask.to(pred_distance.dtype)
        if idx == len(deduped) - 1:
            break
        prev_t = deduped[idx + 1]
        ab_prev = base.scheduler.alpha_bar(torch.full((shape[0],), prev_t, device=device, dtype=torch.long)).to(dtype=xt.dtype)
        view = (shape[0],) + (1,) * (xt.ndim - 1)
        xt = ab_prev.sqrt().view(view) * pred_x0 + (1.0 - ab_prev).sqrt().view(view) * out["eps_hat_P"]
        xt = symmetrize_zero_diagonal(xt) * pair_mask.to(xt.dtype)
    return pred_distance


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_cfg: dict[str, Any],
    *,
    distributed: bool,
    task: str = "bond",
    product_cfg: dict[str, Any] | None = None,
    seed: int = 17,
    eval_mode: str = "rollout",
    max_examples: int = 0,
    max_batches: int = 0,
    feature_dims: dict[str, int] | None = None,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    product_cfg = product_cfg or {}
    sums = torch.zeros((len(BOND_METRIC_KEYS) + 1,), device=device, dtype=torch.float64)
    seen = 0
    per_rank_example_limit = 0
    if max_examples and max_examples > 0:
        world = dist.get_world_size() if distributed and dist.is_initialized() else 1
        per_rank_example_limit = max(1, int(math.ceil(float(max_examples) / float(max(world, 1)))))
    for batch_idx, raw_batch in enumerate(loader):
        if max_batches and max_batches > 0 and batch_idx >= max_batches:
            break
        if per_rank_example_limit and seen >= per_rank_example_limit:
            break
        batch = to_device(raw_batch, device)
        if feature_dims is not None:
            batch = pad_batch_feature_dims(batch, feature_dims)
        if task == "categorical_bond_diffusion":
            mode = str(eval_mode or "rollout").lower()
            if mode in {"rollout", "sample", "deploy"}:
                out = sample_product_bond_logits(
                    model,
                    batch,
                    product_cfg=product_cfg,
                    device=device,
                    seed=int(seed) + seen,
                )
            elif mode in {"teacher_forced", "teacher", "tf"}:
                base = model.module if hasattr(model, "module") else model
                base.scheduler.to(device)
                t = sample_product_eval_timesteps(model, batch["D_R"].shape[0], device, seed=int(seed) + seen)
                gen = torch.Generator(device=device)
                gen.manual_seed(int(seed) + seen + 7919)
                bond_state, _keep = base.q_sample_product_bonds(batch, t, generator=gen)
                out = model(
                    batch,
                    task="product_bond_diffusion",
                    t=t,
                    product_bond_state=bond_state,
                    product_ts_guide_source=str(product_cfg.get("ts_guide_source", "predicted")),
                    product_ts_guide_mode=str(product_cfg.get("ts_guide_mode", "static_pair_bias")),
                    product_ts_guide_oracle_prob=float(product_cfg.get("ts_guide_oracle_prob", 0.0) or 0.0),
                )
            elif mode in {"reactant_start", "reactant", "br"}:
                out = forward_product_reactant_start(model, batch, product_cfg=product_cfg)
            else:
                raise ValueError(f"unsupported Product bond eval_mode: {eval_mode}")
        else:
            direct_bond_state = None
            direct_state_mode = str(product_cfg.get("direct_bond_state", "reactant") or "reactant").lower()
            if direct_state_mode in {"reactant", "r", "b_r", "br"}:
                direct_bond_state = product_reactant_bond_state(model, batch)
            elif direct_state_mode not in {"none", "off", "false"}:
                raise ValueError(f"unsupported product.direct_bond_state: {direct_state_mode}")
            out = model(
                batch,
                task="product_bonds",
                product_bond_state=direct_bond_state,
                product_ts_guide_source=str(product_cfg.get("ts_guide_source", "predicted")),
                product_ts_guide_mode=str(product_cfg.get("ts_guide_mode", "static_pair_bias")),
                product_ts_guide_oracle_prob=float(product_cfg.get("ts_guide_oracle_prob", 0.0) or 0.0),
            )
        metrics = compute_product_bond_loss(out, batch, loss_cfg)
        metrics = add_product_bond_diffusion_metrics(metrics, out, batch)
        metrics = maybe_add_ts_aux_loss(
            model,
            batch,
            metrics,
            loss_cfg,
            distance_scale=float(loss_cfg.get("distance_scale", 10.0) or 10.0),
        )
        bsz = float(batch["R_atom_mask"].shape[0])
        seen += int(bsz)
        for idx, key in enumerate(BOND_METRIC_KEYS):
            if key in metrics:
                value = metrics[key].detach().double()
                sums[idx] += value if key in BOND_RAW_SUM_KEYS else value * bsz
        sums[-1] += bsz
    if distributed:
        dist.all_reduce(sums, op=dist.ReduceOp.SUM)
    denom = sums[-1].clamp_min(1.0)
    out_metrics = {
        key: (sums[idx].item() if key in BOND_RAW_SUM_KEYS else (sums[idx] / denom).item())
        for idx, key in enumerate(BOND_METRIC_KEYS)
    }
    if {"change_tp", "change_fp", "change_fn"}.issubset(out_metrics):
        tp_g = float(out_metrics["change_tp"])
        fp_g = float(out_metrics["change_fp"])
        fn_g = float(out_metrics["change_fn"])
        precision_g = tp_g / max(tp_g + fp_g, 1.0)
        recall_g = tp_g / max(tp_g + fn_g, 1.0)
        out_metrics["change_global_precision"] = precision_g
        out_metrics["change_global_recall"] = recall_g
        out_metrics["change_global_F1"] = (
            2.0 * precision_g * recall_g / max(precision_g + recall_g, 1.0e-12)
        )
    out_metrics["examples"] = denom.item()
    if was_training:
        model.train()
    return out_metrics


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
def _decode_product_smiles_one(
    base: ZymProModel,
    atom_memory: torch.Tensor,
    atom_mask: torch.Tensor,
    pair_memory: torch.Tensor,
    product_cfg: dict[str, Any],
    source_token_ids: torch.Tensor | None = None,
    source_valid_mask: torch.Tensor | None = None,
    source_token_atom_mask: torch.Tensor | None = None,
) -> tuple[list[str], int, float]:
    decoder = getattr(base, "product_smiles_decoder", None)
    if decoder is None:
        raise RuntimeError("Product SMILES decoder is not enabled")
    source_ids_2d = source_token_ids.unsqueeze(0) if isinstance(source_token_ids, torch.Tensor) and source_token_ids.ndim == 1 else source_token_ids
    source_mask_2d = (
        source_valid_mask.unsqueeze(0)
        if isinstance(source_valid_mask, torch.Tensor) and source_valid_mask.ndim == 1
        else source_valid_mask
    )
    source_atom_mask_3d = (
        source_token_atom_mask.unsqueeze(0)
        if isinstance(source_token_atom_mask, torch.Tensor) and source_token_atom_mask.ndim == 2
        else source_token_atom_mask
    )
    prepare_kwargs: dict[str, Any] = {
        "pair_memory": pair_memory.unsqueeze(0),
        "source_token_ids": source_ids_2d,
        "source_valid_mask": source_mask_2d,
    }
    if source_atom_mask_3d is not None:
        prepare_kwargs["source_token_atom_mask"] = source_atom_mask_3d
    decode_memory = decoder.prepare_decode_memory(
        atom_memory.unsqueeze(0),
        atom_mask.unsqueeze(0),
        **prepare_kwargs,
    )
    return _decode_product_smiles_batch_from_memory(decoder, decode_memory, atom_memory.device, product_cfg)[0]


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


def _product_set_value_classes_for_action(action: int, model_cfg: dict[str, Any]) -> int:
    if int(action) == AR_ACTION_BOND:
        return int(model_cfg.get("product_bond_num_classes", 5))
    if int(action) == AR_ACTION_CHARGE:
        return int(model_cfg.get("product_charge_max", 4)) - int(model_cfg.get("product_charge_min", -4)) + 1
    if int(action) == AR_ACTION_CHIRAL:
        return int(model_cfg.get("product_ar_num_chiral_classes", 4))
    if int(action) == AR_ACTION_STEREO:
        return int(model_cfg.get("product_ar_num_stereo_classes", 6))
    if int(action) == AR_ACTION_ATOM:
        return 2
    if int(action) == AR_ACTION_EXPLICIT_H:
        return int(model_cfg.get("product_ar_num_explicit_h_classes", 8))
    return 1


@torch.no_grad()
def _decode_product_set_one(
    out: dict[str, torch.Tensor],
    batch: dict[str, Any],
    bidx: int,
    product_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    action_logits = out["product_set_action_logits"][bidx]
    atom_logits = out["product_set_atom_logits"][bidx]
    pair_logits = out["product_set_pair_logits"][bidx]
    value_logits = out["product_set_value_logits"][bidx]
    atom_mask = out["R_atom_mask"][bidx].bool()
    n_atoms = int(atom_logits.shape[-1])
    axis_maps = _axis_to_atom_maps(batch, bidx, n_atoms)
    rc_logits = out.get("product_rc_logits")
    center_mask = atom_mask.clone()
    if bool(product_cfg.get("decode_rc_gating", product_cfg.get("reaction_center_gating", False))):
        if rc_logits is None:
            raise RuntimeError("product.decode_rc_gating=true requires model.use_product_reaction_center_head=true")
        k = max(1, int(product_cfg.get("decode_rc_topk", product_cfg.get("reaction_center_topk", 16)) or 16))
        scores = rc_logits[bidx].float().masked_fill(~atom_mask, -1.0e9)
        top_idx = torch.topk(scores, k=min(k, int(atom_mask.sum().item()))).indices
        center_mask = torch.zeros_like(atom_mask)
        center_mask[top_idx] = True
    pair_mask = center_mask.unsqueeze(0) & center_mask.unsqueeze(1)
    pair_mask = pair_mask & (~torch.eye(n_atoms, device=pair_mask.device, dtype=torch.bool))
    atom_logp_all = _product_set_masked_log_probs(atom_logits, center_mask.unsqueeze(0).expand(atom_logits.shape[0], -1))
    pair_logp_all = _product_set_masked_log_probs(
        pair_logits.reshape(pair_logits.shape[0], -1),
        pair_mask.reshape(1, -1).expand(pair_logits.shape[0], -1),
    )
    action_logp = F.log_softmax(action_logits.float(), dim=-1)
    value_logp = F.log_softmax(value_logits.float(), dim=-1)
    slot_edits: list[tuple[int, float, ProductEdit]] = []
    for slot_idx in range(int(action_logits.shape[0])):
        nonempty_logp = action_logp[slot_idx, 1:]
        action_offset = int(nonempty_logp.argmax(dim=-1).item()) + 1
        action_score = float(nonempty_logp[action_offset - 1].item())
        if not math.isfinite(action_score):
            continue
        value_classes = max(1, min(_product_set_value_classes_for_action(action_offset, model_cfg), int(value_logits.shape[-1])))
        value_slice = value_logp[slot_idx, :value_classes]
        value = int(value_slice.argmax(dim=-1).item())
        value_score = float(value_slice[value].item())
        if action_offset in {AR_ACTION_BOND, AR_ACTION_STEREO}:
            pair_flat = int(pair_logp_all[slot_idx].argmax(dim=-1).item())
            atom_i, atom_j = divmod(pair_flat, n_atoms)
            loc_score = float(pair_logp_all[slot_idx, pair_flat].item())
        else:
            atom_i = int(atom_logp_all[slot_idx].argmax(dim=-1).item())
            atom_j = 0
            loc_score = float(atom_logp_all[slot_idx, atom_i].item())
        if not (math.isfinite(loc_score) and math.isfinite(value_score)):
            continue
        edit = _product_edit_from_prediction(action_offset, atom_i, atom_j, value, axis_maps)
        slot_edits.append((slot_idx, action_score + loc_score + 0.25 * value_score, edit))
    slot_edits.sort(key=lambda item: item[1], reverse=True)
    max_edits = max(1, int(product_cfg.get("decode_max_edits", product_cfg.get("product_set_num_slots", len(slot_edits))) or len(slot_edits)))
    slot_edits = slot_edits[:max_edits]
    if not slot_edits:
        return [{"score": 0.0, "edits": [ProductEdit(AR_ACTION_STOP)]}]
    topk = max(1, int(product_cfg.get("decode_topk", 5) or 5))
    action_prob = F.softmax(action_logits.float(), dim=-1)
    argmax_nonempty = int((action_logits.argmax(dim=-1) != AR_ACTION_STOP).sum().item())
    expected_nonempty = int(round(float((1.0 - action_prob[:, AR_ACTION_STOP]).sum().item())))
    count_mode = str(product_cfg.get("decode_count_mode", "expected") or "expected").lower()
    if count_mode == "argmax":
        pred_nonempty = argmax_nonempty
    elif count_mode == "max":
        pred_nonempty = max(argmax_nonempty, expected_nonempty)
    else:
        pred_nonempty = expected_nonempty
    count_candidates = []
    count_window = max(0, int(product_cfg.get("decode_count_window", product_cfg.get("product_set_decode_count_window", 2)) or 0))
    if pred_nonempty > 0:
        center = min(pred_nonempty, len(slot_edits))
        count_candidates.append(center)
        for delta in range(1, count_window + 1):
            if center - delta >= 1:
                count_candidates.append(center - delta)
            if center + delta <= len(slot_edits):
                count_candidates.append(center + delta)
    for count in range(1, min(len(slot_edits), topk) + 1):
        count_candidates.append(count)
    unique_counts = []
    for count in count_candidates:
        if count not in unique_counts:
            unique_counts.append(count)
    candidates: list[dict[str, Any]] = []
    for count in unique_counts[:topk]:
        selected = slot_edits[:count]
        selected_slots = {slot_idx for slot_idx, _score, _edit in selected}
        edits = [edit for _slot_idx, _score, edit in selected]
        selected_score = sum(score for _slot_idx, score, _edit in selected)
        noedit_score = sum(
            float(action_logp[slot_idx, AR_ACTION_STOP].item())
            for slot_idx in range(int(action_logits.shape[0]))
            if slot_idx not in selected_slots
        )
        score = float(selected_score + noedit_score)
        candidates.append({"score": score, "edits": edits})
    return candidates[:topk]


@torch.no_grad()
def product_set_decode_smiles_counts(
    model: torch.nn.Module,
    batch: dict[str, Any],
    product_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
) -> torch.Tensor:
    device = batch["D_R"].device
    counts = torch.zeros((6,), device=device, dtype=torch.float64)
    base = model.module if hasattr(model, "module") else model
    decode_batch = _strip_product_ar_teacher(batch)
    out = base.forward_product_set_edits(
        decode_batch,
        ts_guide_source=str(product_cfg.get("ts_guide_source", "predicted")),
        ts_guide_mode=str(product_cfg.get("ts_guide_mode", "static_pair_bias")),
        ts_guide_oracle_prob=float(product_cfg.get("ts_guide_oracle_prob", 0.0) or 0.0),
    )
    bsz = int(out["R_TS_final"].shape[0])
    topk = max(1, int(product_cfg.get("decode_topk", 5) or 5))
    for bidx in range(bsz):
        reactants_mapped, products_mapped = _split_mapped_fields(batch, bidx)
        if not reactants_mapped or not products_mapped:
            continue
        try:
            gold = canonical_product_smiles_from_mapped(products_mapped, isomeric=True)
        except Exception:
            continue
        candidates = _decode_product_set_one(out, batch, bidx, product_cfg, model_cfg)
        if not candidates:
            continue
        decoded: list[str | None] = []
        for cand in candidates[:topk]:
            try:
                decoded.append(
                    canonical_product_smiles_from_edits(
                        reactants_mapped,
                        cand["edits"],
                        charge_min=int(model_cfg.get("product_charge_min", -4)),
                    )
                )
            except Exception:
                decoded.append(None)
        counts[0] += 1.0
        counts[3] += float(sum(1 for smiles in decoded if smiles))
        counts[4] += float(len(decoded))
        counts[5] += float(len(candidates[0]["edits"])) if candidates else 0.0
        if decoded and decoded[0] == gold:
            counts[1] += 1.0
        if any(smiles == gold for smiles in decoded):
            counts[2] += 1.0
    return counts


@torch.no_grad()
def evaluate_set_edits(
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
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    sums = torch.zeros((len(BOND_METRIC_KEYS) + 1,), device=device, dtype=torch.float64)
    decode_counts = torch.zeros((6,), device=device, dtype=torch.float64)
    raw_counts = torch.zeros((2,), device=device, dtype=torch.float64)
    seen_metric_keys: set[str] = set()
    seen = 0
    per_rank_example_limit = 0
    if max_examples and max_examples > 0:
        world = dist.get_world_size() if distributed and dist.is_initialized() else 1
        per_rank_example_limit = max(1, int(math.ceil(float(max_examples) / float(max(world, 1)))))
    for batch_idx, raw_batch in enumerate(loader):
        if max_batches and max_batches > 0 and batch_idx >= max_batches:
            break
        if per_rank_example_limit and seen >= per_rank_example_limit:
            break
        batch = to_device(raw_batch, device)
        if feature_dims is not None:
            batch = pad_batch_feature_dims(batch, feature_dims)
        batch = ensure_product_ar_batch_labels(batch, product_cfg, model_cfg)
        batch = add_product_component_batch_labels(batch, product_cfg)
        out = model(
            batch,
            task="product_set_edits",
            product_ts_guide_source=str(product_cfg.get("ts_guide_source", "predicted")),
            product_ts_guide_mode=str(product_cfg.get("ts_guide_mode", "static_pair_bias")),
            product_ts_guide_oracle_prob=float(product_cfg.get("ts_guide_oracle_prob", 0.0) or 0.0),
        )
        metrics = compute_product_set_edit_loss(out, batch, loss_cfg)
        if bool(product_cfg.get("decode_eval", True)):
            decode_counts += product_set_decode_smiles_counts(model, batch, product_cfg, model_cfg)
        bsz = float(batch["R_atom_mask"].shape[0])
        seen += int(bsz)
        for idx, key in enumerate(BOND_METRIC_KEYS):
            if key in metrics:
                metric_value = metrics[key].detach().double()
                if metric_value.numel() != 1:
                    raise RuntimeError(
                        f"product set metric {key!r} must be scalar, got shape {tuple(metric_value.shape)}"
                    )
                sums[idx] += metric_value.reshape(()) * bsz
                seen_metric_keys.add(key)
        sums[-1] += bsz
    if distributed:
        dist.all_reduce(sums, op=dist.ReduceOp.SUM)
        dist.all_reduce(decode_counts, op=dist.ReduceOp.SUM)
    denom = sums[-1].clamp_min(1.0)
    out_metrics = {
        key: (sums[idx] / denom).item()
        for idx, key in enumerate(BOND_METRIC_KEYS)
        if key in seen_metric_keys
    }
    out_metrics["examples"] = denom.item()
    decode_examples = float(decode_counts[0].item())
    if decode_examples > 0.0:
        candidate_count = max(float(decode_counts[4].item()), 1.0)
        out_metrics["product_set_smiles_top1_exact"] = float(decode_counts[1].item()) / decode_examples
        out_metrics["product_set_smiles_top5_exact"] = float(decode_counts[2].item()) / decode_examples
        out_metrics["product_set_smiles_valid_rate"] = float(decode_counts[3].item()) / candidate_count
        out_metrics["product_set_decode_candidate_mean"] = float(decode_counts[4].item()) / decode_examples
        out_metrics["product_set_decode_edit_mean"] = float(decode_counts[5].item()) / decode_examples
        out_metrics["product_set_decode_examples"] = decode_examples
    if was_training:
        model.train()
    return out_metrics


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
    sums = torch.zeros((len(BOND_METRIC_KEYS) + 1,), device=device, dtype=torch.float64)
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
        nonlocal decode_max_len_counts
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
            decode_batch = None
        elif decode_limit > 0:
            per_rank_decode_limit = max(1, int(math.ceil(float(decode_limit) / float(max(world, 1)))))
            remaining_decode = per_rank_decode_limit - decode_seen
            if remaining_decode <= 0:
                decode_batch = None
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
        batch = ensure_product_smiles_candidate_scorer_batch(batch, loss_cfg)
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
        for idx, key in enumerate(BOND_METRIC_KEYS):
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
        for idx, key in enumerate(BOND_METRIC_KEYS)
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
                batch = ensure_product_smiles_candidate_scorer_batch(batch, loss_cfg)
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


@torch.no_grad()
def evaluate_ar(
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
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    sums = torch.zeros((len(BOND_METRIC_KEYS) + 1,), device=device, dtype=torch.float64)
    decode_counts = torch.zeros((11,), device=device, dtype=torch.float64)
    seen_metric_keys: set[str] = set()
    seen = 0
    per_rank_example_limit = 0
    if max_examples and max_examples > 0:
        world = dist.get_world_size() if distributed and dist.is_initialized() else 1
        per_rank_example_limit = max(1, int(math.ceil(float(max_examples) / float(max(world, 1)))))
    for batch_idx, raw_batch in enumerate(loader):
        if max_batches and max_batches > 0 and batch_idx >= max_batches:
            break
        if per_rank_example_limit and seen >= per_rank_example_limit:
            break
        batch = to_device(raw_batch, device)
        if feature_dims is not None:
            batch = pad_batch_feature_dims(batch, feature_dims)
        batch = ensure_product_ar_batch_labels(batch, product_cfg, model_cfg)
        batch = add_product_component_batch_labels(batch, product_cfg)
        out = model(
            batch,
            task="product_ar_edits",
            product_ts_guide_source=str(product_cfg.get("ts_guide_source", "predicted")),
            product_ts_guide_mode=str(product_cfg.get("ts_guide_mode", "static_pair_bias")),
            product_ts_guide_oracle_prob=float(product_cfg.get("ts_guide_oracle_prob", 0.0) or 0.0),
        )
        metrics = compute_product_ar_edit_loss(out, batch, loss_cfg)
        if "product_ar_teacher_steps_used" in out:
            metrics["product_ar_teacher_steps_used"] = out["product_ar_teacher_steps_used"]
        if "product_ar_flat_teacher_steps_used" in out:
            metrics["product_ar_flat_teacher_steps_used"] = out["product_ar_flat_teacher_steps_used"]
        if bool(product_cfg.get("decode_eval", product_cfg.get("ar_decode_eval", False))):
            decode_counts += product_ar_decode_smiles_counts(model, batch, product_cfg, model_cfg)
        bsz = float(batch["R_atom_mask"].shape[0])
        seen += int(bsz)
        for idx, key in enumerate(BOND_METRIC_KEYS):
            if key in metrics:
                sums[idx] += metrics[key].detach().double() * bsz
                seen_metric_keys.add(key)
        sums[-1] += bsz
    if distributed:
        dist.all_reduce(sums, op=dist.ReduceOp.SUM)
        dist.all_reduce(decode_counts, op=dist.ReduceOp.SUM)
    denom = sums[-1].clamp_min(1.0)
    out_metrics = {
        key: (sums[idx] / denom).item()
        for idx, key in enumerate(BOND_METRIC_KEYS)
        if key in seen_metric_keys
    }
    out_metrics["examples"] = denom.item()
    decode_examples = float(decode_counts[0].item())
    if decode_examples > 0.0:
        candidate_count = max(float(decode_counts[4].item()), 1.0)
        out_metrics["product_ar_smiles_top1_exact"] = float(decode_counts[1].item()) / decode_examples
        out_metrics["product_ar_smiles_top5_exact"] = float(decode_counts[2].item()) / decode_examples
        out_metrics["product_ar_smiles_valid_rate"] = float(decode_counts[3].item()) / candidate_count
        out_metrics["product_ar_decode_stop_rate"] = float(decode_counts[5].item()) / decode_examples
        out_metrics["product_ar_decode_len_mean"] = float(decode_counts[6].item()) / decode_examples
        out_metrics["product_ar_decode_candidate_mean"] = float(decode_counts[4].item()) / decode_examples
        out_metrics["product_ar_largest_component_top1_exact"] = float(decode_counts[7].item()) / decode_examples
        out_metrics["product_ar_largest_component_top5_exact"] = float(decode_counts[8].item()) / decode_examples
        out_metrics["product_ar_largest_component_valid_rate"] = float(decode_counts[9].item()) / candidate_count
        out_metrics["product_ar_component_decode_used_rate"] = float(decode_counts[10].item()) / candidate_count
        out_metrics["product_ar_decode_examples"] = decode_examples
    if was_training:
        model.train()
    return out_metrics


@torch.no_grad()
def evaluate_geometry(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_cfg: dict[str, Any],
    *,
    distributed: bool,
    distance_scale: float,
    teacher_force_bonds: bool = False,
    infer_ddim_steps: int = 0,
    infer_seed: int = 20260530,
    infer_max_examples: int = 0,
    max_product_distance_A: float = 80.0,
    feature_dims: dict[str, int] | None = None,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    sums = torch.zeros((len(PRODUCT_GEOMETRY_METRIC_KEYS) + 1,), device=device, dtype=torch.float64)
    base = model.module if hasattr(model, "module") else model
    infer_rmse: list[float] = []
    infer_copy_rmse: list[float] = []
    seen_for_infer = 0
    for raw_batch in loader:
        batch = to_device(raw_batch, device)
        if feature_dims is not None:
            batch = pad_batch_feature_dims(batch, feature_dims)
        bond_logits = None
        if getattr(base, "product_bond_head", None) is not None and not bool(teacher_force_bonds):
            bond_out = base.forward_product_bonds(batch)
            bond_logits = bond_out["product_bond_logits"].detach()
        out = model(
            batch,
            task="product_geometry",
            product_bond_logits=bond_logits,
            teacher_force_bonds=bool(teacher_force_bonds),
        )
        if bond_logits is not None:
            out["product_bond_logits"] = bond_logits
        metrics = compute_product_geometry_loss(out, batch, loss_cfg, distance_scale=float(distance_scale))
        bsz = float(batch["R_atom_mask"].shape[0])
        for idx, key in enumerate(PRODUCT_GEOMETRY_METRIC_KEYS):
            if key in metrics:
                sums[idx] += metrics[key].detach().double() * bsz
        sums[-1] += bsz
        if int(infer_ddim_steps) > 0 and (int(infer_max_examples) <= 0 or seen_for_infer < int(infer_max_examples)):
            pred = sample_product_distances(
                model,
                batch,
                device=device,
                ddim_steps=int(infer_ddim_steps),
                seed=int(infer_seed) + int(seen_for_infer) * 1009,
                clip_min=0.0,
                clip_max=float(max_product_distance_A) / float(distance_scale),
                teacher_force_bonds=bool(teacher_force_bonds),
            )
            target = batch["D_P"].to(device=pred.device, dtype=pred.dtype)
            reactant = batch["D_R"].to(device=pred.device, dtype=pred.dtype)
            atom_mask = batch["R_atom_mask"].to(device=pred.device).bool()
            pair_mask = make_offdiag_mask(atom_mask)
            per_item = ((pred - target).pow(2) * pair_mask.to(dtype=pred.dtype)).flatten(1).sum(dim=1)
            copy_item = ((reactant - target).pow(2) * pair_mask.to(dtype=pred.dtype)).flatten(1).sum(dim=1)
            denom = pair_mask.to(dtype=pred.dtype).flatten(1).sum(dim=1).clamp_min(1.0)
            values = (per_item / denom).clamp_min(0.0).sqrt() * float(distance_scale)
            copy_values = (copy_item / denom).clamp_min(0.0).sqrt() * float(distance_scale)
            for value, copy_value in zip(values.detach().cpu().tolist(), copy_values.detach().cpu().tolist(), strict=False):
                if int(infer_max_examples) > 0 and seen_for_infer >= int(infer_max_examples):
                    break
                infer_rmse.append(float(value))
                infer_copy_rmse.append(float(copy_value))
                seen_for_infer += 1
    if distributed:
        dist.all_reduce(sums, op=dist.ReduceOp.SUM)
        gathered_rmse: list[list[float]] = [list() for _ in range(dist.get_world_size())]
        gathered_copy: list[list[float]] = [list() for _ in range(dist.get_world_size())]
        dist.all_gather_object(gathered_rmse, infer_rmse)
        dist.all_gather_object(gathered_copy, infer_copy_rmse)
        infer_rmse = [float(v) for part in gathered_rmse for v in part]
        infer_copy_rmse = [float(v) for part in gathered_copy for v in part]
    denom = sums[-1].clamp_min(1.0)
    out_metrics = {key: (sums[idx] / denom).item() for idx, key in enumerate(PRODUCT_GEOMETRY_METRIC_KEYS)}
    out_metrics["examples"] = denom.item()
    if infer_rmse:
        arr = np.asarray(infer_rmse, dtype=np.float64)
        copy_arr = np.asarray(infer_copy_rmse, dtype=np.float64)
        out_metrics["infer_product_dist_rmse_A_median"] = float(np.median(arr))
        out_metrics["infer_product_dist_rmse_A_mean"] = float(arr.mean())
        out_metrics["infer_product_reactant_copy_rmse_A_median"] = float(np.median(copy_arr))
        out_metrics["infer_product_model_minus_reactant_copy_A_median"] = float(np.median(arr) - np.median(copy_arr))
        out_metrics["infer_examples"] = float(arr.size)
    if was_training:
        model.train()
    return out_metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Train or evaluate ZymPro product generation.")
    parser.add_argument("--config", type=Path, default=Path("configs/product.yaml"))
    parser.add_argument("--overfit-batch", "--overfit_batch", action="store_true")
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
        "--same-run-recovery-audit",
        type=Path,
        default=None,
        help=(
            "Absolute immutable audit for a fail-closed same-run Product "
            "recovery. Requires an explicit periodic --resume checkpoint."
        ),
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Load the configured/resumed checkpoint, run the standard validation pass, and exit without training.",
    )
    parser.add_argument(
        "--precompute-ar-label-cache",
        action="store_true",
        help="Build the configured Product AR mapped-label cache, then exit before model training.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    validate_staticzer_v2_product_config(cfg)
    validate_energyprofile_v3_product_config(cfg)
    validate_joint_e2e_v4_product_config(cfg)
    validate_joint_e2e_v4_product_cli(cfg, args)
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
    validate_product_resume_request(
        train_cfg,
        resume_path=args.resume,
        auto_resume=bool(args.auto_resume or train_cfg.get("auto_resume", False)),
        recovery_audit_path=args.same_run_recovery_audit,
    )
    task = str(train_cfg.get("task", "bond")).lower()
    if task in {"categorical", "categorical_bond", "bond_diffusion", "product_bond_diffusion"}:
        task = "categorical_bond_diffusion"
    if task in {"ar", "product_ar", "product_ar_edits", "typed_ar_edits"}:
        task = "ar_edits"
    if task in {"smiles", "product_smiles", "smiles_ar", "product_smiles_ar"}:
        task = "smiles_ar"
    if task in {"set", "product_set", "set_edits", "product_set_edits", "edit_set_slots", "product_edit_set"}:
        task = "set_edits"
    if task not in {"bond", "geometry", "categorical_bond_diffusion", "ar_edits", "smiles_ar", "set_edits"}:
        raise ValueError(f"unsupported product train task: {task}")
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
    if task == "geometry":
        data_cfg["include_product_distance"] = True
    max_product_distance_A = float(data_cfg.pop("max_product_distance_A", data_cfg.get("max_ts_distance", 80.0)))
    model_cfg = dict(cfg.get("model", {}))
    model_cfg["use_product_bond_head"] = bool(
        model_cfg.get("use_product_bond_head", False) or task in {"bond", "categorical_bond_diffusion", "geometry"}
    )
    if task == "ar_edits":
        model_cfg["use_product_ar_edit_decoder"] = True
        model_cfg.setdefault("use_product_bond_head", False)
        model_cfg["product_ar_max_steps"] = int(
            product_cfg.get("product_ar_max_steps", model_cfg.get("product_ar_max_steps", product_cfg.get("ar_max_steps", 64)))
            or 64
        )
        model_cfg["product_ar_value_as_head"] = bool(
            product_cfg.get("product_ar_value_as_head", model_cfg.get("product_ar_value_as_head", False))
        )
    if task == "smiles_ar":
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
        formal_cfg = dict(cfg.get("formal", {}) or {})
        if _is_formal_memres_attenbond_product_config(cfg):
            if bool(model_cfg.get("use_product_bond_diffusion", False)):
                raise RuntimeError(
                    "formal ZymPro-memres-attenbond Product forbids Product bond diffusion"
                )
            if bool(model_cfg.get("use_reaction_mode_diffusion", False)):
                raise RuntimeError(
                    "formal ZymPro-memres-attenbond Product forbids reaction-mode/bond diffusion"
                )
            required_initializer_fields = (
                "load_product_bond_from",
                "load_product_bond_expected_sha256",
                "load_product_bond_expected_step",
                "load_product_bond_expected_key_count",
                "load_product_bond_expected_inventory_sha256",
            )
            missing_initializer_fields = [
                key
                for key in required_initializer_fields
                if model_cfg.get(key) in (None, "")
            ]
            if missing_initializer_fields:
                raise RuntimeError(
                    "formal ZymPro-memres-attenbond Product lacks fail-closed "
                    f"initializer fields: {missing_initializer_fields}"
                )
            if not bool(
                model_cfg.get(
                    "load_product_bond_require_complete_prefix_load",
                    False,
                )
            ):
                raise RuntimeError(
                    "formal ZymPro-memres-attenbond Product requires a complete "
                    "Product-prefix initializer load"
                )
            declared_product_sha = str(
                formal_cfg.get(
                    "product_checkpoint_sha256",
                    formal_cfg.get("product_initializer_sha256", ""),
                )
                or ""
            ).lower()
            configured_product_sha = str(
                model_cfg.get("load_product_bond_expected_sha256", "") or ""
            ).lower()
            if (
                re.fullmatch(r"[0-9a-f]{64}", declared_product_sha) is None
                or configured_product_sha != declared_product_sha
            ):
                raise RuntimeError(
                    "formal Product checkpoint/initializer SHA256 declaration "
                    "does not match model.load_product_bond_expected_sha256"
                )
        if bool(formal_cfg.get("forbid_smiles_atom_init", False)) and bool(
            model_cfg.get("product_smiles_token_encoder_atom_init", False)
        ):
            raise ValueError(
                "formal.forbid_smiles_atom_init=true requires Product AR token atom initialization to be disabled"
            )
        if bool(formal_cfg.get("mt_aligned_ar_objective", False)):
            loss_cfg_raw = dict(cfg.get("loss", {}) or {})
            checks: list[tuple[bool, str]] = [
                (
                    _product_smiles_target_mode(product_cfg, model_cfg) == "full_product",
                    "Product AR target must be full_product",
                ),
                (
                    not bool(model_cfg.get("product_smiles_token_encoder_atom_init", False)),
                    "Product AR token atom initialization must be disabled",
                ),
                (
                    str(model_cfg.get("product_smiles_source_copy_mode", "none")).lower() == "none",
                    "Product AR source copy must be disabled",
                ),
                (
                    float(loss_cfg_raw.get("product_smiles_eos_weight", 1.0) or 1.0) == 1.0,
                    "Product AR EOS loss weight must be 1.0",
                ),
                (
                    float(loss_cfg_raw.get("product_smiles_stereo_token_weight", 1.0) or 1.0) == 1.0,
                    "Product AR stereo token loss weight must be 1.0",
                ),
                (
                    int(product_cfg.get("smiles_decode_beam_size", 5) or 5) == 5,
                    "Product AR primary beam size must be 5",
                ),
                (
                    int(product_cfg.get("smiles_decode_topk", 5) or 5) == 5,
                    "Product AR per-beam top-k must be 5",
                ),
                (
                    float(product_cfg.get("smiles_decode_length_penalty", 0.0) or 0.0) == 0.0,
                    "Product AR length penalty must be disabled",
                ),
                (
                    str(product_cfg.get("smiles_decode_final_rerank", "beam") or "beam").lower()
                    in {"beam", "score", "none", "off", "false"},
                    "Product AR final reranking must use the model beam score",
                ),
                (
                    not bool(product_cfg.get("smiles_decode_lexical_mask", False)),
                    "Product AR lexical/grammar masking must be disabled",
                ),
                (
                    not bool(product_cfg.get("smiles_decode_unique_canonical", False)),
                    "Product AR canonical candidate deduplication must be disabled",
                ),
                (
                    str(train_cfg.get("early_stop_metric", "")) == "val/product_smiles_token_acc",
                    "Product AR checkpoint selection must use val/product_smiles_token_acc",
                ),
            ]
            for passed, message in checks:
                if not passed:
                    raise ValueError(f"formal.mt_aligned_ar_objective violation: {message}")
    if task == "set_edits":
        model_cfg["use_product_set_edit_decoder"] = True
        model_cfg.setdefault("use_product_bond_head", False)
        model_cfg["product_set_num_slots"] = int(
            product_cfg.get("product_set_num_slots", model_cfg.get("product_set_num_slots", product_cfg.get("set_num_slots", 16)))
            or 16
        )
        model_cfg["product_set_num_layers"] = int(
            product_cfg.get("product_set_num_layers", model_cfg.get("product_set_num_layers", 3)) or 3
        )
        model_cfg["product_set_num_heads"] = int(
            product_cfg.get("product_set_num_heads", model_cfg.get("product_set_num_heads", 8)) or 8
        )
        model_cfg["product_set_hidden_mult"] = float(
            product_cfg.get("product_set_hidden_mult", model_cfg.get("product_set_hidden_mult", 4.0)) or 4.0
        )
        model_cfg["product_set_dropout"] = float(
            product_cfg.get("product_set_dropout", model_cfg.get("product_set_dropout", 0.05)) or 0.05
        )
        model_cfg["product_set_num_value_classes"] = int(
            product_cfg.get("product_set_num_value_classes", model_cfg.get("product_set_num_value_classes", 9)) or 9
        )
        if bool(product_cfg.get("decode_rc_gating", product_cfg.get("reaction_center_gating", False))) or float(
            cfg.get("loss", {}).get("lambda_product_set_rc_bce", 0.0) or 0.0
        ) > 0.0:
            model_cfg["use_product_reaction_center_head"] = True
    if task in {"bond", "categorical_bond_diffusion", "ar_edits", "smiles_ar", "set_edits"}:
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
            cache_preflight = (
                distributed_memres_attenbond_product_cache_preflight(
                    cfg,
                    Path(cache_dir),
                    distributed=distributed,
                    rank=rank,
                )
            )
            if cache_preflight is not None:
                rank0_print(
                    rank,
                    "formal memres-attenbond Product cache preflight passed: "
                    f"assigned={cache_preflight['assigned_work_ids']} "
                    f"checkpoint_sha256={cache_preflight['ts_checkpoint_sha256']} "
                    f"tree_sha256={cache_preflight['cache_tree_sha256']}",
                )
        if (
            _is_formal_memres_attenbond_product_config(cfg)
            and source_name not in {"cache", "cached", "precomputed"}
        ):
            raise RuntimeError(
                "formal ZymPro-memres-attenbond Product config must consume "
                "the freshly generated, audited TS-guidance cache"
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
    if task == "categorical_bond_diffusion":
        model_cfg["use_product_bond_diffusion"] = True
    if task == "geometry":
        model_cfg["use_product_geometry_head"] = True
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
        if args.overfit_batch:
            raise ValueError("data.external_only=true does not use --overfit-batch; set max_records in each external spec")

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
    if len(dataset) == 0 and not (allow_empty_base_train and extra_train_specs and not args.overfit_batch):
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
    if args.overfit_batch:
        n = int(train_cfg.get("batch_size", 8)) * max(1, int(args.num_batches or 1))
        splits = {"train": list(range(min(n, len(dataset)))), "val": list(range(min(n, len(dataset)))), "test": list(range(min(n, len(dataset))))}
    elif fixed_external_splits is not None:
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
    default_external_task = "product_geometry" if task == "geometry" else "product"
    fixed_mixed_overfit = bool(train_cfg.get("fixed_mixed_overfit_sources", False))
    fixed_extra_val_datasets: list[tuple[str, Dataset]] = []
    fixed_extra_test_datasets: list[tuple[str, Dataset]] = []
    if fixed_mixed_overfit:
        if args.overfit_batch:
            raise ValueError("fixed_mixed_overfit_sources cannot be combined with --overfit-batch")
        counts_cfg = _cfg_mapping(train_cfg.get("fixed_mixed_overfit_source_examples", {}))
        total_examples = int(train_cfg.get("fixed_mixed_overfit_total_examples", 256) or 256)
        default_counts = {
            "enzyme": max(1, int(round(total_examples * 2.0 / 6.0))),
            "uspto_mit": max(1, int(round(total_examples * 3.0 / 6.0))),
            "rgd1": max(1, total_examples - max(1, int(round(total_examples * 2.0 / 6.0))) - max(1, int(round(total_examples * 3.0 / 6.0)))),
        }
        source_defaults = {"enzyme": total_examples, "uspto_mit": 0, "rgd1": 0} if counts_cfg else default_counts
        source_counts = {
            "enzyme": int(_lookup_cfg_number(counts_cfg, "enzyme", source_defaults["enzyme"])),
            "uspto_mit": int(_lookup_cfg_number(counts_cfg, "uspto_mit", source_defaults["uspto_mit"])),
            "rgd1": int(_lookup_cfg_number(counts_cfg, "rgd1", source_defaults["rgd1"])),
        }
        fixed_seed = int(train_cfg.get("fixed_mixed_overfit_seed", train_cfg.get("eval_subset_seed", cfg.get("seed", 17))))
        fixed_strategy = str(train_cfg.get("fixed_mixed_overfit_subset_strategy", "stratified") or "stratified")

        def _fixed_subset_for_source(
            source_name: str,
            source_dataset: Dataset,
            *,
            limit: int,
            seed_offset: int,
        ) -> Subset:
            if limit <= 0:
                raise ValueError(f"fixed_mixed_overfit source={source_name} has non-positive count: {limit}")
            if len(source_dataset) < limit:
                raise ValueError(
                    f"fixed_mixed_overfit source={source_name} requested {limit} examples but dataset has {len(source_dataset)}"
                )
            selected = select_eval_indices(
                source_dataset,  # type: ignore[arg-type]
                list(range(len(source_dataset))),
                max_examples=limit,
                seed=fixed_seed + int(seed_offset),
                strategy=fixed_strategy,
            )
            if len(selected) != limit:
                raise RuntimeError(
                    f"fixed_mixed_overfit source={source_name} selected {len(selected)} examples, expected {limit}"
                )
            return Subset(source_dataset, selected)

        base_subset = _fixed_subset_for_source("enzyme", dataset, limit=source_counts["enzyme"], seed_offset=0)
        fixed_train_parts: list[Dataset] = [base_subset]
        val_subset = base_subset
        full_val_subset = base_subset
        test_subset = base_subset
        train_subset = base_subset
        ar_cache_prewarm_datasets = [
            ("enzyme_overfit_trainval", base_subset),
        ]
        extra_dataset_info.append(
            {"name": "enzyme_overfit", "split": "train=val=test", "size": len(base_subset), "weight": None, "spec": "fixed_mixed_overfit"}
        )
        seen_sources = {"enzyme"}
        for spec_idx, raw_spec in enumerate(extra_train_specs):
            spec = dict(raw_spec)
            spec.pop("weight", None)
            spec.pop("sampling_weight", None)
            ds = build_external_q15_dataset(spec, default_split="train", default_task=default_external_task)
            raw_name = str(raw_spec.get("name") or raw_spec.get("type") or f"external_{spec_idx}")
            source_key = _val_source_key_from_extra_name(raw_name)
            if source_key not in source_counts:
                continue
            limit = source_counts[source_key]
            seed_offset = int(hashlib.sha1(str(raw_name).encode("utf-8")).hexdigest()[:8], 16) % 100000
            subset = _fixed_subset_for_source(source_key, ds, limit=limit, seed_offset=seed_offset)
            fixed_train_parts.append(subset)
            fixed_extra_val_datasets.append((f"{raw_name}_overfit_val", subset))
            fixed_extra_test_datasets.append((f"{raw_name}_overfit_test", subset))
            ar_cache_prewarm_datasets.append((f"{raw_name}_overfit_trainval", subset))
            extra_dataset_info.append(
                {"name": f"{raw_name}_overfit", "split": "train=val=test", "size": len(subset), "weight": None, "spec": raw_spec}
            )
            seen_sources.add(source_key)
        missing_sources = {key for key, value in source_counts.items() if int(value) > 0} - seen_sources
        if missing_sources:
            raise ValueError(f"fixed_mixed_overfit_sources missing configured sources: {sorted(missing_sources)}")
        train_dataset = ConcatDataset(fixed_train_parts)
        rank0_print(
            rank,
            "fixed mixed overfit enabled: "
            f"counts={source_counts} total_train={len(train_dataset)} strategy={fixed_strategy} seed={fixed_seed}",
        )
    if extra_train_specs and not args.overfit_batch and not fixed_mixed_overfit:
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
        if not raw_specs or args.overfit_batch or fixed_mixed_overfit:
            return eval_datasets
        for spec_idx, raw_spec in enumerate(raw_specs):
            spec = dict(raw_spec)
            ds = build_external_q15_dataset(spec, default_split=default_split, default_task=default_external_task)
            name = str(raw_spec.get("name") or raw_spec.get("type") or f"external_{default_split}_{spec_idx}")
            eval_datasets.append((name, ds))
            extra_dataset_info.append({"name": name, "split": default_split, "size": len(ds), "weight": None, "spec": raw_spec})
        return eval_datasets

    extra_val_datasets = (
        fixed_extra_val_datasets if fixed_mixed_overfit else build_extra_eval_datasets(extra_val_specs, default_split="val")
    )
    extra_test_datasets = (
        fixed_extra_test_datasets if fixed_mixed_overfit else build_extra_eval_datasets(extra_test_specs, default_split="test")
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
    ar_labels_in_collate = task == "ar_edits" and bool(product_cfg.get("precompute_labels_in_collate", True))
    set_labels_in_collate = task == "set_edits" and bool(product_cfg.get("precompute_labels_in_collate", True))
    smiles_labels_in_collate = task == "smiles_ar" and bool(product_cfg.get("precompute_labels_in_collate", True))
    if ar_labels_in_collate or set_labels_in_collate:
        product_collate_fn = ProductARLabelCollate(product_cfg, model_cfg)
    elif smiles_labels_in_collate:
        product_collate_fn = ProductSMILESLabelCollate(product_cfg, model_cfg, is_train=False)
    else:
        product_collate_fn = q15_stage1_collate
    train_product_collate_fn = (
        ProductSMILESLabelCollate(product_cfg, model_cfg, is_train=True) if smiles_labels_in_collate else product_collate_fn
    )
    worker_init_fn = make_worker_init_fn(train_cfg, rank=rank, world_size=world_size)
    if ar_labels_in_collate:
        rank0_print(rank, "Product AR labels will be built in DataLoader collate workers")
        if isinstance(product_collate_fn, ProductARLabelCollate) and product_collate_fn.cache is not None:
            rank0_print(
                rank,
                "Product AR label cache enabled: "
                f"path={product_collate_fn.cache.path} mode={product_collate_fn.cache.mode} "
                f"meta={product_collate_fn.cache.meta_hash[:12]}",
            )
    if set_labels_in_collate:
        rank0_print(rank, "Product set-edit labels will be built in DataLoader collate workers")
    if smiles_labels_in_collate:
        rank0_print(rank, "Product SMILES labels will be built in DataLoader collate workers")
    if args.precompute_ar_label_cache:
        if not ar_labels_in_collate or not isinstance(product_collate_fn, ProductARLabelCollate):
            raise RuntimeError("--precompute-ar-label-cache requires train.task=ar_edits with collate labels enabled")
        if product_collate_fn.cache is not None:
            product_collate_fn.cache.close()
            product_collate_fn.cache.mode = "readwrite"
        if distributed and rank != 0:
            ddp_barrier(local_rank)
            cleanup_distributed(distributed)
            return 0
        _precompute_product_ar_label_cache(
            ar_cache_prewarm_datasets,
            product_collate_fn,
            batch_size=int(product_cfg.get("ar_label_cache_precompute_batch_size", train_cfg.get("batch_size", 64)) or 64),
            num_workers=int(product_cfg.get("ar_label_cache_precompute_workers", train_cfg.get("num_workers", 0)) or 0),
            pin_memory=False,
            persistent_workers=bool(product_cfg.get("ar_label_cache_precompute_persistent_workers", False)),
            prefetch_factor=int(product_cfg.get("ar_label_cache_precompute_prefetch_factor", train_cfg.get("prefetch_factor", 2)) or 2),
            worker_init_fn=worker_init_fn,
            rank=rank,
        )
        if distributed:
            ddp_barrier(local_rank)
        cleanup_distributed(distributed)
        return 0

    def make_loader(
        subset: Dataset,
        *,
        is_train: bool,
    ) -> tuple[DataLoader, DistributedSampler | AtomBucketDistributedBatchSampler | WeightedDistributedSampler | None]:
        batch_size = int(train_cfg.get("batch_size", 32) if is_train else train_cfg.get("eval_batch_size", train_cfg.get("batch_size", 32)))
        shuffle = bool(train_cfg.get("shuffle", True)) if is_train and not args.overfit_batch else False
        sampler = None
        sample_weights = None
        supports_subset_records = isinstance(subset, Subset)
        group_balance = bool(is_train and train_cfg.get("balance_by_mapped_reaction", False) and not args.overfit_batch and supports_subset_records)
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
    model = ZymProModel(**dims, **init_model_cfg).to(device)
    seed_all(int(cfg.get("seed", 17)) + rank)
    frozen_hash_prefixes = freeze_hash_prefixes_from_config(model_cfg)
    artifact_digests_disabled = bool(train_cfg.get("disable_artifact_digests", False))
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
            frozen_prefixes=frozen_hash_prefixes,
            verify_frozen_content=not artifact_digests_disabled,
            expected_sha256=(
                str(model_cfg.get("load_product_bond_expected_sha256"))
                if model_cfg.get("load_product_bond_expected_sha256")
                else None
            ),
            expected_step=(
                int(model_cfg["load_product_bond_expected_step"])
                if model_cfg.get("load_product_bond_expected_step") is not None
                else None
            ),
            expected_key_count=(
                int(model_cfg["load_product_bond_expected_key_count"])
                if model_cfg.get("load_product_bond_expected_key_count") is not None
                else None
            ),
            expected_inventory_sha256=(
                str(model_cfg.get("load_product_bond_expected_inventory_sha256"))
                if model_cfg.get("load_product_bond_expected_inventory_sha256")
                else None
            ),
            require_complete_prefix_load=bool(
                model_cfg.get(
                    "load_product_bond_require_complete_prefix_load",
                    False,
                )
            ),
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
    assert_all_non_unizyme_trainable(model, train_cfg, rank=rank)
    freeze_status_before = frozen_prefix_status(model, frozen_hash_prefixes)
    if not bool(freeze_status_before["unchanged"]):
        raise RuntimeError(f"frozen prefix configuration is invalid before training: {freeze_status_before}")
    freeze_hash_before = "disabled" if artifact_digests_disabled else hash_named_parameters(model, frozen_hash_prefixes)
    opt = make_optimizer(model, train_cfg, model_cfg)
    assert_trainable_unimol2_ready(model, opt, first_batch, train_cfg, model_cfg, rank=rank)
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

    explicit_product_recovery_contract: dict[str, Any] | None = None
    if args.same_run_recovery_audit is not None:
        if rank == 0:
            explicit_product_recovery_contract = verify_explicit_product_recovery_audit(
                args.same_run_recovery_audit,
                config_path=args.config,
                cfg=cfg,
                output_dir=out_dir,
                resume_path=args.resume,
                world_size=world_size,
                loader_length=steps_per_epoch,
            )
        if distributed:
            payload: list[dict[str, Any] | None] = [explicit_product_recovery_contract]
            dist.broadcast_object_list(payload, src=0)
            explicit_product_recovery_contract = payload[0]
        if explicit_product_recovery_contract is None:
            raise RuntimeError("Product recovery audit verification returned no contract")
        rank0_print(
            rank,
            "verified explicit same-run Product recovery: "
            f"step={explicit_product_recovery_contract['resume_step']} "
            f"audit_sha256={explicit_product_recovery_contract['audit_sha256']}",
        )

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
    geometry_teacher_force_bonds = bool(
        train_cfg.get(
            "product_geometry_teacher_force_bonds",
            model_cfg.get("product_geometry_teacher_force_bonds", False),
        )
    )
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
        force_recovery_optimizer = explicit_product_recovery_contract is not None
        if force_recovery_optimizer and "optimizer" not in ckpt:
            raise RuntimeError("audited Product recovery checkpoint lacks optimizer state")
        if "optimizer" in ckpt and (
            force_recovery_optimizer or bool(train_cfg.get("resume_load_optimizer", True))
        ):
            try:
                opt.load_state_dict(ckpt["optimizer"])
            except ValueError as exc:
                if force_recovery_optimizer or not bool(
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
        if explicit_product_recovery_contract is not None:
            loaded_model_sha = hash_state_prefixes(model.state_dict(), ("",))
            loaded_optimizer_sha = _nested_state_sha256(opt.state_dict())
            if loaded_model_sha != explicit_product_recovery_contract["model_sha256"]:
                raise RuntimeError(
                    "audited Product recovery loaded model state differs from checkpoint"
                )
            if loaded_optimizer_sha != explicit_product_recovery_contract["optimizer_sha256"]:
                raise RuntimeError(
                    "audited Product recovery loaded optimizer state differs from checkpoint"
                )
            optimizer_inner = opt.state_dict().get("state")
            if not isinstance(optimizer_inner, dict) or len(optimizer_inner) != int(
                explicit_product_recovery_contract["optimizer_state_count"]
            ):
                raise RuntimeError(
                    "audited Product recovery loaded optimizer-state count changed"
                )
        resume_eval_state_raw = (
            explicit_product_recovery_contract["eval_state_path"]
            if explicit_product_recovery_contract is not None
            else train_cfg.get("resume_eval_state_path")
        )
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
        if explicit_product_recovery_contract is not None:
            if step != int(explicit_product_recovery_contract["resume_step"]):
                raise RuntimeError("audited Product recovery resumed at the wrong step")
            if resume_info is not None:
                resume_info.update(
                    {
                        "same_run_recovery_audit": explicit_product_recovery_contract[
                            "audit_path"
                        ],
                        "same_run_recovery_audit_sha256": explicit_product_recovery_contract[
                            "audit_sha256"
                        ],
                        "rng_future_bitwise_identical": explicit_product_recovery_contract[
                            "rng_future_bitwise_identical"
                        ],
                    }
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
            freeze_status_before = frozen_prefix_status(model, frozen_hash_prefixes)
            freeze_hash_before = "disabled" if artifact_digests_disabled else hash_named_parameters(model, frozen_hash_prefixes)
            rank0_print(rank, f"updated frozen prefix verification after post-resume reload prefixes={list(frozen_hash_prefixes)}")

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
                    "freeze_hash_before": freeze_hash_before,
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
    if explicit_product_recovery_contract is not None:
        if epoch != int(
            explicit_product_recovery_contract["expected_resume_epoch"]
        ) or resume_batch_offset != int(
            explicit_product_recovery_contract["expected_resume_batch_offset"]
        ):
            raise RuntimeError(
                "audited Product recovery runtime loader position changed: "
                f"epoch={epoch} offset={resume_batch_offset}"
            )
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
    if rank == 0 and explicit_product_recovery_contract is not None:
        recovery_row = {
            "event": "resume_verified",
            "schema": EXPLICIT_PRODUCT_RECOVERY_SCHEMA,
            "step": int(step),
            "next_step": int(explicit_product_recovery_contract["expected_next_step"]),
            "resume_epoch": int(epoch),
            "resume_batch_offset": int(resume_batch_offset),
            "audit_sha256": explicit_product_recovery_contract["audit_sha256"],
            "optimizer_sha256": explicit_product_recovery_contract[
                "optimizer_sha256"
            ],
            "rng_future_bitwise_identical": explicit_product_recovery_contract[
                "rng_future_bitwise_identical"
            ],
            "timestamp_unix": time.time(),
        }
        append_event(
            Path(str(explicit_product_recovery_contract["ledger_path"])),
            recovery_row,
        )
        append_event(
            events_path,
            {
                "split": "recovery",
                **{key: value for key, value in recovery_row.items() if key != "event"},
            },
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
        if task == "ar_edits":
            return evaluate_ar(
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
            )
        if task == "smiles_ar":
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
        if task == "set_edits":
            return evaluate_set_edits(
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
            )
        if task in {"bond", "categorical_bond_diffusion"}:
            seed_base = int(cfg.get("seed", 17)) + int(step) + int(seed_offset)
            if task == "categorical_bond_diffusion":
                rollout_metrics = evaluate(
                    train_model,
                    eval_loader,
                    device,
                    loss_cfg,
                    distributed=distributed,
                    task=task,
                    product_cfg=product_cfg,
                    seed=seed_base,
                    eval_mode="rollout",
                    max_examples=val_eval_max_examples,
                    max_batches=val_eval_max_batches,
                    feature_dims=dims,
                )
                out_metrics = dict(rollout_metrics)
                out_metrics.update({f"rollout_{key}": value for key, value in rollout_metrics.items()})
                if bool(train_cfg.get("eval_teacher_forced", True)):
                    teacher_metrics = evaluate(
                        train_model,
                        eval_loader,
                        device,
                        loss_cfg,
                        distributed=distributed,
                        task=task,
                        product_cfg=product_cfg,
                        seed=seed_base + 1009,
                        eval_mode="teacher_forced",
                        max_examples=val_eval_max_examples,
                        max_batches=val_eval_max_batches,
                        feature_dims=dims,
                    )
                    out_metrics.update({f"teacher_forced_{key}": value for key, value in teacher_metrics.items()})
                if bool(train_cfg.get("eval_reactant_start", True)):
                    reactant_metrics = evaluate(
                        train_model,
                        eval_loader,
                        device,
                        loss_cfg,
                        distributed=distributed,
                        task=task,
                        product_cfg=product_cfg,
                        seed=seed_base + 2003,
                        eval_mode="reactant_start",
                        max_examples=val_eval_max_examples,
                        max_batches=val_eval_max_batches,
                        feature_dims=dims,
                    )
                    out_metrics.update({f"reactant_start_{key}": value for key, value in reactant_metrics.items()})
                return out_metrics
            return evaluate(
                train_model,
                eval_loader,
                device,
                loss_cfg,
                distributed=distributed,
                task=task,
                product_cfg=product_cfg,
                seed=seed_base,
                max_examples=val_eval_max_examples,
                max_batches=val_eval_max_batches,
                feature_dims=dims,
            )
        return evaluate_geometry(
            train_model,
            eval_loader,
            device,
            loss_cfg,
            distributed=distributed,
            distance_scale=distance_scale,
            teacher_force_bonds=geometry_teacher_force_bonds,
            infer_ddim_steps=int(train_cfg.get("product_inference_ddim_steps", 0)),
            infer_seed=int(cfg.get("seed", 17)) + int(step) + int(seed_offset),
            infer_max_examples=int(train_cfg.get("product_inference_max_examples", 0)),
            max_product_distance_A=max_product_distance_A,
            feature_dims=dims,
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
        main_val_metrics = dict(val_metrics)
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
            if extra_metrics_by_source:
                row.update(
                    build_product_ar_source_val_row(
                        main_metrics=main_val_metrics,
                        extra_metrics_by_source=extra_metrics_by_source,
                        train_cfg=train_cfg,
                    )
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
            enforce_unimol2_raw_batch(batch, train_cfg, step=step)
            amp_context = torch.autocast(device_type=device.type, dtype=autocast_dtype) if autocast_enabled else nullcontext()
            sync_context = (
                train_model.no_sync()
                if distributed and grad_accum_steps > 1 and not accum_boundary and hasattr(train_model, "no_sync")
                else nullcontext()
            )
            with sync_context, amp_context:
                if task == "bond":
                    direct_bond_state = None
                    direct_state_mode = str(product_cfg.get("direct_bond_state", "reactant") or "reactant").lower()
                    if direct_state_mode in {"reactant", "r", "b_r", "br"}:
                        direct_bond_state = product_reactant_bond_state(train_model, batch)
                    elif direct_state_mode not in {"none", "off", "false"}:
                        raise ValueError(f"unsupported product.direct_bond_state: {direct_state_mode}")
                    out = train_model(
                        batch,
                        task="product_bonds",
                        product_bond_state=direct_bond_state,
                        product_ts_guide_source=str(product_cfg.get("ts_guide_source", "predicted")),
                        product_ts_guide_mode=str(product_cfg.get("ts_guide_mode", "static_pair_bias")),
                        product_ts_guide_oracle_prob=float(product_cfg.get("ts_guide_oracle_prob", 0.0) or 0.0),
                    )
                    metrics = compute_product_bond_loss(out, batch, train_loss_cfg)
                    metrics = add_product_bond_diffusion_metrics(metrics, out, batch)
                elif task == "categorical_bond_diffusion":
                    train_reactant_state_prob = float(
                        product_cfg.get(
                            "train_reactant_state_prob",
                            train_cfg.get("product_train_reactant_state_prob", 0.0),
                        )
                        or 0.0
                    )
                    forced_t = None
                    forced_bond_state = None
                    train_reactant_state_used = False
                    if train_reactant_state_prob > 0.0:
                        use_hard = bool(torch.rand((), device=device) < train_reactant_state_prob)
                        if use_hard:
                            base_model = train_model.module if hasattr(train_model, "module") else train_model
                            base_model.scheduler.to(device)
                            forced_t = torch.full(
                                (batch["D_R"].shape[0],),
                                int(base_model.scheduler.num_timesteps) - 1,
                                device=device,
                                dtype=torch.long,
                            )
                            forced_bond_state = product_initial_bond_state(train_model, batch)
                            train_reactant_state_used = True
                    out = train_model(
                        batch,
                        task="product_bond_diffusion",
                        t=forced_t,
                        product_bond_state=forced_bond_state,
                        product_ts_guide_source=str(product_cfg.get("ts_guide_source", "predicted")),
                        product_ts_guide_mode=str(product_cfg.get("ts_guide_mode", "static_pair_bias")),
                        product_ts_guide_oracle_prob=float(product_cfg.get("ts_guide_oracle_prob", 0.0) or 0.0),
                    )
                    metrics = compute_product_bond_loss(out, batch, train_loss_cfg)
                    metrics = add_product_bond_diffusion_metrics(metrics, out, batch)
                    metrics["product_train_reactant_state_used"] = metrics["loss"].new_tensor(1.0 if train_reactant_state_used else 0.0)
                    metrics = add_reactant_start_training_loss(
                        train_model,
                        batch,
                        metrics,
                        train_loss_cfg,
                        product_cfg,
                    )
                    if not bool(train_cfg.get("sequential_rollout_prefix_backward", False)):
                        metrics = add_rollout_prefix_training_loss(
                            train_model,
                            batch,
                            metrics,
                            train_loss_cfg,
                            product_cfg,
                        )
                elif task == "ar_edits":
                    batch = ensure_product_ar_batch_labels(batch, product_cfg, model_cfg)
                    batch = add_product_component_batch_labels(batch, product_cfg)
                    ss_prob = _product_ar_scheduled_sampling_prob(product_cfg, train_cfg, step)
                    batch["product_ar_scheduled_sampling_prob"] = torch.tensor(
                        ss_prob,
                        device=batch["D_R"].device,
                        dtype=batch["D_R"].dtype,
                    )
                    out = train_model(
                        batch,
                        task="product_ar_edits",
                        product_ts_guide_source=str(product_cfg.get("ts_guide_source", "predicted")),
                        product_ts_guide_mode=str(product_cfg.get("ts_guide_mode", "static_pair_bias")),
                        product_ts_guide_oracle_prob=float(product_cfg.get("ts_guide_oracle_prob", 0.0) or 0.0),
                    )
                    metrics = compute_product_ar_edit_loss(out, batch, train_loss_cfg)
                    if "product_ar_teacher_steps_used" in out:
                        metrics["product_ar_teacher_steps_used"] = out["product_ar_teacher_steps_used"]
                    if "product_ar_flat_teacher_steps_used" in out:
                        metrics["product_ar_flat_teacher_steps_used"] = out["product_ar_flat_teacher_steps_used"]
                elif task == "smiles_ar":
                    batch = ensure_product_smiles_batch_labels(batch, product_cfg, model_cfg)
                    batch = ensure_product_smiles_candidate_scorer_batch(batch, train_loss_cfg)
                    set_product_smiles_copy_step(train_model, step)
                    out = train_model(
                        batch,
                        task="product_smiles",
                        product_ts_guide_source=str(product_cfg.get("ts_guide_source", "predicted")),
                        product_ts_guide_mode=str(product_cfg.get("ts_guide_mode", "static_pair_bias")),
                        product_ts_guide_oracle_prob=float(product_cfg.get("ts_guide_oracle_prob", 0.0) or 0.0),
                    )
                    metrics = compute_product_smiles_loss(out, batch, train_loss_cfg)
                elif task == "set_edits":
                    batch = ensure_product_ar_batch_labels(batch, product_cfg, model_cfg)
                    out = train_model(
                        batch,
                        task="product_set_edits",
                        product_ts_guide_source=str(product_cfg.get("ts_guide_source", "predicted")),
                        product_ts_guide_mode=str(product_cfg.get("ts_guide_mode", "static_pair_bias")),
                        product_ts_guide_oracle_prob=float(product_cfg.get("ts_guide_oracle_prob", 0.0) or 0.0),
                    )
                    metrics = compute_product_set_edit_loss(out, batch, train_loss_cfg)
                else:
                    bond_logits = None
                    if not geometry_teacher_force_bonds:
                        with torch.no_grad():
                            bond_out = model.forward_product_bonds(batch)
                            bond_logits = bond_out["product_bond_logits"].detach()
                    out = train_model(
                        batch,
                        task="product_geometry",
                        product_bond_logits=bond_logits,
                        teacher_force_bonds=geometry_teacher_force_bonds,
                    )
                    if bond_logits is not None:
                        out["product_bond_logits"] = bond_logits
                    metrics = compute_product_geometry_loss(out, batch, loss_cfg, distance_scale=distance_scale)
                if task in {"bond", "categorical_bond_diffusion"}:
                    metrics = maybe_add_ts_aux_loss(
                        train_model,
                        batch,
                        metrics,
                        train_loss_cfg,
                        distance_scale=distance_scale,
                    )
            loss = metrics["loss"]
            force_use = zero_force_use_loss(
                model,
                enabled=bool(train_cfg.get("ddp_force_use_all_trainable_params", False)),
            )
            if force_use is not None:
                loss = loss + force_use
            (loss / float(grad_accum_steps)).backward()
            if task == "categorical_bond_diffusion" and bool(train_cfg.get("sequential_rollout_prefix_backward", False)):
                with amp_context:
                    prefix_metrics = add_rollout_prefix_training_loss(
                        train_model,
                        batch,
                        {"loss": loss.detach().new_zeros(())},
                        train_loss_cfg,
                        product_cfg,
                    )
                prefix_loss = prefix_metrics.get("loss")
                if prefix_loss is not None and bool(getattr(prefix_loss, "requires_grad", False)):
                    (prefix_loss / float(grad_accum_steps)).backward()
                merged_metrics = dict(metrics)
                if "loss" in prefix_metrics:
                    merged_metrics["loss"] = metrics["loss"].detach() + prefix_metrics["loss"].detach()
                for key, value in prefix_metrics.items():
                    if key == "loss":
                        continue
                    if key.startswith("rollout_prefix"):
                        merged_metrics[key] = value.detach() if torch.is_tensor(value) else value
                metrics = merged_metrics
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
                rollout_probe_every = int(train_cfg.get("train_rollout_probe_every", 0) or 0)
                if rank == 0 and task == "categorical_bond_diffusion" and rollout_probe_every > 0 and step % rollout_probe_every == 0:
                    with torch.no_grad():
                        probe_out = sample_product_bond_logits(
                            model,
                            batch,
                            product_cfg=product_cfg,
                            device=device,
                            seed=int(cfg.get("seed", 17)) + step + 12345,
                        )
                        probe_metrics = compute_product_bond_loss(probe_out, batch, loss_cfg)
                        probe_metrics = add_product_bond_diffusion_metrics(probe_metrics, probe_out, batch)
                    for probe_key in (
                        "loss",
                        "change_F1_threshold_best",
                        "topk_k8_F1",
                        "adaptive_k_F1",
                        "matrix_exact_match_threshold_best",
                    ):
                        if probe_key in probe_metrics:
                            rollout_probe_metrics[f"rollout_probe_{probe_key}"] = float(probe_metrics[probe_key].detach().cpu())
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
                        if key in (BOND_METRIC_KEYS if task in {"bond", "categorical_bond_diffusion", "ar_edits", "smiles_ar", "set_edits"} else PRODUCT_GEOMETRY_METRIC_KEYS)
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
                prune_checkpoints(
                    out_dir,
                    keep_checkpoints,
                    protected_names=(
                        tuple(
                            explicit_product_recovery_contract[
                                "protected_checkpoint_names"
                            ]
                        )
                        if explicit_product_recovery_contract is not None
                        else ()
                    ),
                )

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
                if task == "ar_edits":
                    val_metrics = evaluate_ar(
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
                    )
                elif task == "smiles_ar":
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
                elif task == "set_edits":
                    val_metrics = evaluate_set_edits(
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
                    )
                elif task in {"bond", "categorical_bond_diffusion"}:
                    if task == "categorical_bond_diffusion":
                        rollout_metrics = evaluate(
                            train_model,
                            val_loader,
                            device,
                            loss_cfg,
                            distributed=distributed,
                            task=task,
                            product_cfg=product_cfg,
                            seed=int(cfg.get("seed", 17)) + step,
                            eval_mode="rollout",
                            max_examples=val_eval_max_examples,
                            max_batches=val_eval_max_batches,
                        )
                        val_metrics = dict(rollout_metrics)
                        val_metrics.update({f"rollout_{key}": value for key, value in rollout_metrics.items()})
                        if bool(train_cfg.get("eval_teacher_forced", True)):
                            teacher_metrics = evaluate(
                                train_model,
                                val_loader,
                                device,
                                loss_cfg,
                                distributed=distributed,
                                task=task,
                                product_cfg=product_cfg,
                                seed=int(cfg.get("seed", 17)) + step + 1009,
                                eval_mode="teacher_forced",
                                max_examples=val_eval_max_examples,
                                max_batches=val_eval_max_batches,
                                feature_dims=dims,
                            )
                            val_metrics.update({f"teacher_forced_{key}": value for key, value in teacher_metrics.items()})
                        if bool(train_cfg.get("eval_reactant_start", True)):
                            reactant_metrics = evaluate(
                                train_model,
                                val_loader,
                                device,
                                loss_cfg,
                                distributed=distributed,
                                task=task,
                                product_cfg=product_cfg,
                                seed=int(cfg.get("seed", 17)) + step + 2003,
                                eval_mode="reactant_start",
                                max_examples=val_eval_max_examples,
                                max_batches=val_eval_max_batches,
                                feature_dims=dims,
                            )
                            val_metrics.update({f"reactant_start_{key}": value for key, value in reactant_metrics.items()})
                    else:
                        val_metrics = evaluate(
                            train_model,
                            val_loader,
                            device,
                            loss_cfg,
                            distributed=distributed,
                            task=task,
                            product_cfg=product_cfg,
                            seed=int(cfg.get("seed", 17)) + step,
                            max_examples=val_eval_max_examples,
                            max_batches=val_eval_max_batches,
                            feature_dims=dims,
                        )
                else:
                    val_metrics = evaluate_geometry(
                        train_model,
                        val_loader,
                        device,
                        loss_cfg,
                        distributed=distributed,
                        distance_scale=distance_scale,
                        teacher_force_bonds=geometry_teacher_force_bonds,
                        infer_ddim_steps=int(train_cfg.get("product_inference_ddim_steps", 0)),
                        infer_seed=int(cfg.get("seed", 17)) + step,
                        infer_max_examples=int(train_cfg.get("product_inference_max_examples", 0)),
                        max_product_distance_A=max_product_distance_A,
                        feature_dims=dims,
                    )
                main_val_metrics = dict(val_metrics)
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
                        if task == "ar_edits":
                            extra_metrics = evaluate_ar(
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
                        elif task == "smiles_ar":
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
                        elif task == "set_edits":
                            extra_metrics = evaluate_set_edits(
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
                        elif task in {"bond", "categorical_bond_diffusion"}:
                            extra_eval_mode = None
                            if task == "categorical_bond_diffusion":
                                extra_eval_mode = str(train_cfg.get("extra_eval_mode", "reactant_start") or "reactant_start")
                            extra_metrics = evaluate(
                                train_model,
                                extra_loader,
                                device,
                                loss_cfg,
                                distributed=distributed,
                                task=task,
                                product_cfg=product_cfg,
                                seed=int(cfg.get("seed", 17)) + step + 3001,
                                eval_mode=extra_eval_mode,
                                max_examples=extra_eval_max_examples,
                                max_batches=extra_eval_max_batches,
                                feature_dims=dims,
                            )
                        else:
                            extra_metrics = evaluate_geometry(
                                train_model,
                                extra_loader,
                                device,
                                loss_cfg,
                                distributed=distributed,
                                distance_scale=distance_scale,
                                teacher_force_bonds=geometry_teacher_force_bonds,
                                infer_ddim_steps=int(train_cfg.get("product_inference_ddim_steps", 0)),
                                infer_seed=int(cfg.get("seed", 17)) + step + 3001,
                                infer_max_examples=extra_eval_max_examples,
                                max_product_distance_A=max_product_distance_A,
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
                    if task == "ar_edits" and extra_metrics_by_source:
                        row.update(
                            build_product_ar_source_val_row(
                                main_metrics=main_val_metrics,
                                extra_metrics_by_source=extra_metrics_by_source,
                                train_cfg=train_cfg,
                            )
                        )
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
            if args.num_batches and not args.overfit_batch and step >= args.num_batches:
                break
        if stopped_early or (args.num_batches and not args.overfit_batch and step >= args.num_batches):
            break
        epoch += 1

    strict_frozen_verification = bool(model_cfg.get("strict_frozen_prefix_load", False))

    def all_ranks_hash_unchanged(local_unchanged: bool) -> bool:
        if not distributed:
            return bool(local_unchanged)
        unchanged_tensor = torch.tensor(
            [1 if local_unchanged else 0],
            device=device,
            dtype=torch.int64,
        )
        dist.all_reduce(unchanged_tensor, op=dist.ReduceOp.MIN)
        return bool(int(unchanged_tensor.item()))

    freeze_status_after_training = frozen_prefix_status(model, frozen_hash_prefixes)
    if artifact_digests_disabled:
        freeze_hash_after_training = "disabled"
        freeze_hash_unchanged = all_ranks_hash_unchanged(bool(freeze_status_after_training["unchanged"]))
        if not freeze_hash_unchanged:
            raise RuntimeError(f"frozen prefixes became trainable or received gradients: {freeze_status_after_training}")
    else:
        freeze_hash_after_training = hash_named_parameters(model, frozen_hash_prefixes)
        freeze_hash_unchanged = all_ranks_hash_unchanged(freeze_hash_before == freeze_hash_after_training)
        verify_frozen_prefix_hashes(
            freeze_hash_before,
            freeze_hash_after_training,
            frozen_hash_prefixes,
            strict=strict_frozen_verification,
            all_ranks_unchanged=freeze_hash_unchanged,
        )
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
    freeze_status_after = frozen_prefix_status(model, frozen_hash_prefixes)
    if artifact_digests_disabled:
        freeze_hash_after = "disabled"
        freeze_hash_unchanged = all_ranks_hash_unchanged(bool(freeze_status_after["unchanged"]))
        if not freeze_hash_unchanged:
            raise RuntimeError(f"frozen prefixes failed final state verification: {freeze_status_after}")
    else:
        freeze_hash_after = hash_named_parameters(model, frozen_hash_prefixes)
        freeze_hash_unchanged = all_ranks_hash_unchanged(freeze_hash_before == freeze_hash_after)
        verify_frozen_prefix_hashes(
            freeze_hash_before,
            freeze_hash_after,
            frozen_hash_prefixes,
            strict=strict_frozen_verification,
            all_ranks_unchanged=freeze_hash_unchanged,
        )
    if rank == 0:
        freeze_status_path = out_dir / ("freeze_status.json" if artifact_digests_disabled else "freeze_hashes.json")
        freeze_status_path.write_text(
            json.dumps(
                {
                    "frozen_prefixes": list(frozen_hash_prefixes),
                    "strict": strict_frozen_verification,
                    "verification_method": (
                        "requires_grad_and_gradient_presence"
                        if artifact_digests_disabled
                        else "parameter_content_digest"
                    ),
                    "content_digests_computed": not artifact_digests_disabled,
                    "before": freeze_hash_before,
                    "after_training": freeze_hash_after_training,
                    "after_best_reload": freeze_hash_after,
                    "after": freeze_hash_after,
                    "unchanged": freeze_hash_unchanged,
                    "status_before": freeze_status_before,
                    "status_after_training": freeze_status_after_training,
                    "status_after_best_reload": freeze_status_after,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
    if distributed:
        ddp_barrier(local_rank)
    final_eval_split = str(train_cfg.get("final_eval_split", train_cfg.get("test_eval_split", "test")) or "test").lower()
    final_eval_max_examples = int(
        train_cfg.get("final_eval_max_examples", train_cfg.get("test_eval_max_examples", 0)) or 0
    )
    final_eval_max_batches = int(
        train_cfg.get("final_eval_max_batches", train_cfg.get("test_eval_max_batches", 0)) or 0
    )
    final_product_cfg = (
        build_final_product_eval_config(product_cfg)
        if task == "smiles_ar"
        else product_cfg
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
                freeze_hash_unchanged=freeze_hash_unchanged,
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
    if task == "ar_edits":
        test_metrics = evaluate_ar(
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
    elif task == "smiles_ar":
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
    elif task == "set_edits":
        test_metrics = evaluate_set_edits(
            train_model,
            final_eval_loader,
            device,
            loss_cfg,
            distributed=distributed,
            product_cfg=product_cfg,
            model_cfg=model_cfg,
            max_examples=final_eval_max_examples,
            max_batches=final_eval_max_batches,
            feature_dims=dims,
        )
    elif task in {"bond", "categorical_bond_diffusion"}:
        if task == "categorical_bond_diffusion":
            rollout_metrics = evaluate(
                train_model,
                final_eval_loader,
                device,
                loss_cfg,
                distributed=distributed,
                task=task,
                product_cfg=product_cfg,
                seed=int(cfg.get("seed", 17)) + step + 100000,
                eval_mode="rollout",
                max_examples=final_eval_max_examples,
                max_batches=final_eval_max_batches,
            )
            test_metrics = dict(rollout_metrics)
            test_metrics.update({f"rollout_{key}": value for key, value in rollout_metrics.items()})
            if bool(train_cfg.get("eval_teacher_forced", True)):
                teacher_metrics = evaluate(
                    train_model,
                    final_eval_loader,
                    device,
                    loss_cfg,
                    distributed=distributed,
                    task=task,
                    product_cfg=final_product_cfg,
                    seed=int(cfg.get("seed", 17)) + step + 101009,
                    eval_mode="teacher_forced",
                    max_examples=final_eval_max_examples,
                    max_batches=final_eval_max_batches,
                    feature_dims=dims,
                )
                test_metrics.update({f"teacher_forced_{key}": value for key, value in teacher_metrics.items()})
            if bool(train_cfg.get("eval_reactant_start", True)):
                reactant_metrics = evaluate(
                    train_model,
                    final_eval_loader,
                    device,
                    loss_cfg,
                    distributed=distributed,
                    task=task,
                    product_cfg=product_cfg,
                    seed=int(cfg.get("seed", 17)) + step + 102003,
                    eval_mode="reactant_start",
                    max_examples=final_eval_max_examples,
                    max_batches=final_eval_max_batches,
                    feature_dims=dims,
                )
                test_metrics.update({f"reactant_start_{key}": value for key, value in reactant_metrics.items()})
        else:
            test_metrics = evaluate(
                train_model,
                final_eval_loader,
                device,
                loss_cfg,
                distributed=distributed,
                task=task,
                product_cfg=product_cfg,
                seed=int(cfg.get("seed", 17)) + step + 100000,
                max_examples=final_eval_max_examples,
                max_batches=final_eval_max_batches,
                feature_dims=dims,
            )
    else:
        test_metrics = evaluate_geometry(
            train_model,
            final_eval_loader,
            device,
            loss_cfg,
            distributed=distributed,
            distance_scale=distance_scale,
            teacher_force_bonds=geometry_teacher_force_bonds,
            infer_ddim_steps=int(train_cfg.get("product_inference_ddim_steps", 0)),
            infer_seed=int(cfg.get("seed", 17)) + step,
            infer_max_examples=int(train_cfg.get("product_inference_max_examples", 0)),
            max_product_distance_A=max_product_distance_A,
            feature_dims=dims,
        )
    extra_final_loaders = {"val": extra_val_loaders, "test": extra_test_loaders}.get(final_eval_split, [])
    if extra_final_loaders and bool(train_cfg.get("eval_extra_datasets", True)):
        extra_final_max_examples = int(train_cfg.get("extra_final_eval_max_examples", final_eval_max_examples) or 0)
        extra_final_max_batches = int(train_cfg.get("extra_final_eval_max_batches", final_eval_max_batches) or 0)
        for extra_name, extra_loader in extra_final_loaders:
            safe_name = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in str(extra_name))
            if task == "ar_edits":
                extra_metrics = evaluate_ar(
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
            elif task == "smiles_ar":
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
            elif task == "set_edits":
                extra_metrics = evaluate_set_edits(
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
            elif task in {"bond", "categorical_bond_diffusion"}:
                extra_eval_mode = None
                if task == "categorical_bond_diffusion":
                    extra_eval_mode = str(train_cfg.get("extra_eval_mode", "reactant_start") or "reactant_start")
                extra_metrics = evaluate(
                    train_model,
                    extra_loader,
                    device,
                    loss_cfg,
                    distributed=distributed,
                    task=task,
                    product_cfg=product_cfg,
                    seed=int(cfg.get("seed", 17)) + step + 200000,
                    eval_mode=extra_eval_mode,
                    max_examples=extra_final_max_examples,
                    max_batches=extra_final_max_batches,
                    feature_dims=dims,
                )
            else:
                extra_metrics = evaluate_geometry(
                    train_model,
                    extra_loader,
                    device,
                    loss_cfg,
                    distributed=distributed,
                    distance_scale=distance_scale,
                    teacher_force_bonds=geometry_teacher_force_bonds,
                    infer_ddim_steps=int(train_cfg.get("product_inference_ddim_steps", 0)),
                    infer_seed=int(cfg.get("seed", 17)) + step + 200000,
                    infer_max_examples=extra_final_max_examples,
                    max_product_distance_A=max_product_distance_A,
                    feature_dims=dims,
                )
            test_metrics.update({f"extra/{safe_name}/{key}": value for key, value in extra_metrics.items()})
    if rank == 0:
        row = {
            "step": step,
            "split": final_eval_split,
            "best_step": best_step,
            "best_metric": best_metric,
            "freeze_hash_unchanged": freeze_hash_unchanged,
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
