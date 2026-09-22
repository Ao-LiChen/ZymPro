"""Evaluation metrics for RMCD's six-state clean reaction mode.

The clean action vocabulary is::

    KEEP, DELETE, SET_SINGLE, SET_DOUBLE, SET_TRIPLE, SET_AROMATIC

All metrics are computed only on valid pairs in the strict upper triangle.
Consequently, diagonal entries, lower-triangle mirrors, and padded pairs never
contribute.  Distribution predictions use their six-way argmax for typed
action metrics, while edit-vs-KEEP metrics threshold the aggregate edit
probability ``1 - p(KEEP)``.

``RMCDModeMetricAccumulator`` keeps additive sufficient statistics for typed
metrics, probability calibration, and compact score/label rows for exact
edit-pair average precision.  Its payloads can be gathered across workers or
written batch-by-batch and merged later without depending on scikit-learn.

Categorical Brier is the per-pair sum over all six squared class errors.
Probability-calibration metrics are undefined for sampled-action inputs.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Literal

import torch


REACTION_MODE_ACTION_NAMES = (
    "KEEP",
    "DELETE",
    "SET_SINGLE",
    "SET_DOUBLE",
    "SET_TRIPLE",
    "SET_AROMATIC",
)
REACTION_MODE_NUM_CLEAN_ACTIONS = len(REACTION_MODE_ACTION_NAMES)
REACTION_MODE_KEEP_INDEX = 0
REACTION_EDIT_GROUP_NAMES = (
    "forming",
    "breaking",
    "bond_order_change",
)

PredictionKind = Literal["auto", "logits", "probabilities", "actions"]


def _as_detached_tensor(value: Any, *, name: str) -> torch.Tensor:
    try:
        tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be convertible to a torch.Tensor") from exc
    return tensor.detach()


def _validate_threshold(threshold: float) -> float:
    value = float(threshold)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"edit threshold must lie in [0, 1], got {threshold!r}")
    return value


def _canonical_distribution(
    prediction: torch.Tensor,
    target_shape: tuple[int, int, int],
    *,
    class_dim: int,
) -> torch.Tensor:
    if prediction.ndim != 4:
        raise ValueError(
            "distribution predictions must have rank four "
            f"([B,N,N,6] by default), got {tuple(prediction.shape)}"
        )
    normalized_dim = int(class_dim)
    if normalized_dim < 0:
        normalized_dim += prediction.ndim
    if normalized_dim < 0 or normalized_dim >= prediction.ndim:
        raise ValueError(f"class_dim={class_dim} is invalid for a rank-four prediction")
    if prediction.shape[normalized_dim] != REACTION_MODE_NUM_CLEAN_ACTIONS:
        raise ValueError(
            f"reaction-mode class dimension must have size {REACTION_MODE_NUM_CLEAN_ACTIONS}, "
            f"got {prediction.shape[normalized_dim]}"
        )
    canonical = prediction.movedim(normalized_dim, -1)
    if tuple(canonical.shape[:-1]) != target_shape:
        raise ValueError(
            "prediction and target pair shapes differ: "
            f"{tuple(canonical.shape[:-1])} versus {target_shape}"
        )
    return canonical


def _looks_like_probabilities(rows: torch.Tensor) -> bool:
    if rows.numel() == 0:
        return False
    rows64 = rows.to(dtype=torch.float64)
    if not bool(torch.isfinite(rows64).all()):
        return False
    if bool((rows64 < -1.0e-6).any()) or bool((rows64 > 1.0 + 1.0e-6).any()):
        return False
    sums = rows64.sum(dim=-1)
    return bool(torch.allclose(sums, torch.ones_like(sums), rtol=1.0e-4, atol=1.0e-6))


def _distribution_probabilities(rows: torch.Tensor, *, kind: PredictionKind) -> torch.Tensor:
    if rows.dtype == torch.bool or rows.dtype.is_complex:
        raise TypeError(f"{kind} predictions require a real floating dtype, got {rows.dtype}")
    rows64 = rows.to(dtype=torch.float64)
    if rows64.numel() and not bool(torch.isfinite(rows64).all()):
        raise ValueError("reaction-mode predictions contain a non-finite value on a valid pair")

    resolved_kind = kind
    if kind == "auto":
        resolved_kind = "probabilities" if _looks_like_probabilities(rows64) else "logits"
    if resolved_kind == "logits":
        return torch.softmax(rows64, dim=-1)
    if resolved_kind != "probabilities":
        raise ValueError(f"unsupported distribution prediction kind: {kind!r}")
    if rows64.numel() and bool((rows64 < -1.0e-6).any()):
        raise ValueError("reaction-mode probabilities must be non-negative")
    rows64 = rows64.clamp_min(0.0)
    denominator = rows64.sum(dim=-1, keepdim=True)
    if denominator.numel() and bool((denominator <= 0.0).any()):
        raise ValueError("reaction-mode probability rows must have positive mass")
    return rows64 / denominator


def _safe_ratio(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return float(numerator) / float(denominator)


def _f1_from_counts(true_positive: int, predicted: int, support: int) -> float | None:
    if support <= 0:
        return None
    denominator = int(predicted) + int(support)
    if denominator <= 0:
        return 0.0
    return float(2 * int(true_positive)) / float(denominator)


def _average_precision_with_ties(scores: torch.Tensor, labels: torch.Tensor) -> float | None:
    """Non-interpolated average precision, treating equal scores as one threshold."""
    if scores.ndim != 1 or labels.ndim != 1 or scores.shape != labels.shape:
        raise ValueError("PR-AUC scores and labels must be same-length rank-one tensors")
    if scores.numel() == 0:
        return None
    scores64 = scores.to(device="cpu", dtype=torch.float64)
    labels_bool = labels.to(device="cpu", dtype=torch.bool)
    if not bool(torch.isfinite(scores64).all()):
        raise ValueError("PR-AUC scores contain a non-finite value")
    positive_count = int(labels_bool.sum().item())
    if positive_count <= 0:
        return None

    order = torch.argsort(scores64, descending=True, stable=True)
    sorted_scores = scores64[order]
    sorted_labels = labels_bool[order].to(dtype=torch.int64)
    _, group_counts = torch.unique_consecutive(sorted_scores, return_counts=True)
    group_ends = torch.cumsum(group_counts, dim=0)
    cumulative_true_positive = torch.cumsum(sorted_labels, dim=0)
    group_true_positive = cumulative_true_positive[group_ends - 1]
    previous_true_positive = torch.cat(
        (torch.zeros(1, dtype=torch.int64), group_true_positive[:-1]),
        dim=0,
    )
    positive_in_group = group_true_positive - previous_true_positive
    precision = group_true_positive.to(torch.float64) / group_ends.to(torch.float64)
    ap = (
        positive_in_group.to(torch.float64)
        * precision
        / float(positive_count)
    ).sum()
    return float(ap.item())


class RMCDModeMetricAccumulator:
    """Cross-batch accumulator for six-class RMCD reaction-mode metrics."""

    payload_version = 3
    supported_payload_versions = (1, 2, 3)

    def __init__(self, *, edit_threshold: float = 0.5) -> None:
        self.edit_threshold = _validate_threshold(edit_threshold)
        self._confusion = torch.zeros(
            REACTION_MODE_NUM_CLEAN_ACTIONS,
            REACTION_MODE_NUM_CLEAN_ACTIONS,
            dtype=torch.int64,
        )
        self._binary_tp = 0
        self._binary_fp = 0
        self._binary_fn = 0
        self._binary_tn = 0
        self._exact_correct = 0
        self._exact_total = 0
        self._edit_scores: list[torch.Tensor] = []
        self._edit_labels: list[torch.Tensor] = []
        self._calibration_pair_count = 0
        self._calibration_target_edit_count = 0
        self._categorical_nll_sum = 0.0
        self._categorical_brier_sum = 0.0
        self._binary_edit_brier_sum = 0.0
        self._predicted_edit_probability_sum = 0.0
        self._reaction_group_counts = {
            name: {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
            for name in REACTION_EDIT_GROUP_NAMES
        }
        self._reaction_group_observed_molecules = 0
        self._reaction_group_missing_molecules = 0
        self._reaction_group_pair_count = 0

    @property
    def num_pairs(self) -> int:
        return int(self._confusion.sum().item())

    @property
    def num_molecules(self) -> int:
        return int(self._exact_total)

    def update(
        self,
        prediction: Any,
        target_actions: Any,
        valid_pair_mask: Any,
        *,
        prediction_kind: PredictionKind = "auto",
        class_dim: int = -1,
        reactant_bonds: Any | None = None,
    ) -> "RMCDModeMetricAccumulator":
        """Add one batch.

        Args:
            prediction: ``[B,N,N,6]`` logits/probabilities (or another layout
                selected by ``class_dim``), or integer sampled actions
                ``[B,N,N]``.
            target_actions: Integer clean actions ``[B,N,N]``.
            valid_pair_mask: Pair validity mask ``[B,N,N]``.  This method
                additionally intersects it with ``i < j``.
            prediction_kind: Explicitly select logits, probabilities, or
                actions.  ``auto`` uses rank three for actions and recognizes
                normalized probability rows; all other rank-four inputs are
                treated as logits.
            class_dim: Class axis for distribution predictions.
            reactant_bonds: Optional reactant bond-type matrix ``[B,N,N]``
                using 0 for no bond and 1--4 for the clean bond types.  Integer
                tensors and floating tensors containing exactly integer-valued
                categories are accepted.  When supplied, forming, breaking,
                and bond-order-change precision/recall/F1 are accumulated.
                Omitting it preserves the legacy API and leaves those grouped
                metrics unavailable.
        """
        if prediction_kind not in {"auto", "logits", "probabilities", "actions"}:
            raise ValueError(f"unsupported prediction_kind: {prediction_kind!r}")
        target = _as_detached_tensor(target_actions, name="target_actions")
        valid = _as_detached_tensor(valid_pair_mask, name="valid_pair_mask")
        pred = _as_detached_tensor(prediction, name="prediction")
        reactant = (
            None
            if reactant_bonds is None
            else _as_detached_tensor(reactant_bonds, name="reactant_bonds")
        )

        if target.ndim != 3 or target.shape[-1] != target.shape[-2]:
            raise ValueError(f"target_actions must have shape [B,N,N], got {tuple(target.shape)}")
        if tuple(valid.shape) != tuple(target.shape):
            raise ValueError(
                f"valid_pair_mask must match target_actions, got {tuple(valid.shape)} "
                f"and {tuple(target.shape)}"
            )
        if target.dtype == torch.bool or target.dtype.is_floating_point or target.dtype.is_complex:
            raise TypeError(f"target_actions must use an integer dtype, got {target.dtype}")
        if reactant is not None:
            if tuple(reactant.shape) != tuple(target.shape):
                raise ValueError(
                    "reactant_bonds must match target_actions, got "
                    f"{tuple(reactant.shape)} and {tuple(target.shape)}"
                )
            if reactant.dtype == torch.bool or reactant.dtype.is_complex:
                raise TypeError(
                    "reactant_bonds must use an integer dtype or an exactly "
                    f"integer-valued floating dtype, got {reactant.dtype}"
                )
            if reactant.dtype.is_floating_point:
                if reactant.numel() and not bool(torch.isfinite(reactant).all()):
                    raise ValueError("reactant_bonds contains a non-finite value")
                rounded_reactant = reactant.round()
                if reactant.numel() and not bool(torch.equal(reactant, rounded_reactant)):
                    raise ValueError(
                        "floating reactant_bonds must contain exactly integer-valued "
                        "bond categories"
                    )
                reactant = rounded_reactant

        batch_size, num_atoms, _ = target.shape
        upper = torch.ones((num_atoms, num_atoms), device=valid.device, dtype=torch.bool).triu(1)
        pair_mask = valid.to(dtype=torch.bool) & upper.unsqueeze(0)
        target_on_mask = target.to(device=pair_mask.device, dtype=torch.long)[pair_mask]
        if target_on_mask.numel() and (
            bool((target_on_mask < 0).any())
            or bool((target_on_mask >= REACTION_MODE_NUM_CLEAN_ACTIONS).any())
        ):
            raise ValueError("target_actions contains an action outside [0, 5] on a valid upper pair")
        reactant_on_mask: torch.Tensor | None = None
        if reactant is not None:
            reactant_on_mask = reactant.to(
                device=pair_mask.device,
                dtype=torch.long,
            )[pair_mask]
            if reactant_on_mask.numel() and (
                bool((reactant_on_mask < 0).any())
                or bool((reactant_on_mask > 4).any())
            ):
                raise ValueError(
                    "reactant_bonds contains a bond type outside [0, 4] "
                    "on a valid upper pair"
                )

        resolved_kind: PredictionKind
        if prediction_kind == "auto":
            resolved_kind = "actions" if pred.ndim == 3 else "auto"
        else:
            resolved_kind = prediction_kind

        if resolved_kind == "actions":
            if tuple(pred.shape) != tuple(target.shape):
                raise ValueError(
                    f"sampled actions must match target shape {tuple(target.shape)}, "
                    f"got {tuple(pred.shape)}"
                )
            if pred.dtype == torch.bool or pred.dtype.is_floating_point or pred.dtype.is_complex:
                raise TypeError(f"sampled actions must use an integer dtype, got {pred.dtype}")
            predicted_actions = pred.to(device=pair_mask.device, dtype=torch.long)[pair_mask]
            if predicted_actions.numel() and (
                bool((predicted_actions < 0).any())
                or bool((predicted_actions >= REACTION_MODE_NUM_CLEAN_ACTIONS).any())
            ):
                raise ValueError("sampled actions contains an action outside [0, 5] on a valid upper pair")
            edit_scores = predicted_actions.ne(REACTION_MODE_KEEP_INDEX).to(dtype=torch.float64)
        else:
            if resolved_kind == "actions":
                raise AssertionError("unreachable")
            distribution = _canonical_distribution(
                pred,
                tuple(target.shape),
                class_dim=class_dim,
            ).to(device=pair_mask.device)
            rows = distribution[pair_mask]
            probabilities = _distribution_probabilities(rows, kind=resolved_kind)
            predicted_actions = probabilities.argmax(dim=-1)
            edit_scores = (1.0 - probabilities[:, REACTION_MODE_KEEP_INDEX]).clamp(0.0, 1.0)
            if target_on_mask.numel():
                target_for_probability = target_on_mask.to(
                    device=probabilities.device,
                    dtype=torch.long,
                )
                target_probability = probabilities.gather(
                    1,
                    target_for_probability.unsqueeze(1),
                ).squeeze(1)
                categorical_nll = -target_probability.clamp_min(
                    torch.finfo(probabilities.dtype).tiny
                ).log()
                categorical_brier = (
                    probabilities.square().sum(dim=-1)
                    - 2.0 * target_probability
                    + 1.0
                ).clamp_min(0.0)
                target_edit = target_for_probability.ne(
                    REACTION_MODE_KEEP_INDEX
                ).to(dtype=probabilities.dtype)
                binary_edit_brier = (edit_scores - target_edit).square()
                calibration_sums = torch.stack(
                    (
                        categorical_nll.sum(),
                        categorical_brier.sum(),
                        binary_edit_brier.sum(),
                        edit_scores.sum(),
                    )
                ).detach().to(device="cpu", dtype=torch.float64)
                self._calibration_pair_count += int(target_for_probability.numel())
                self._calibration_target_edit_count += int(target_edit.sum().item())
                self._categorical_nll_sum += float(calibration_sums[0].item())
                self._categorical_brier_sum += float(calibration_sums[1].item())
                self._binary_edit_brier_sum += float(calibration_sums[2].item())
                self._predicted_edit_probability_sum += float(
                    calibration_sums[3].item()
                )

        target_cpu = target_on_mask.to(device="cpu", dtype=torch.long)
        predicted_cpu = predicted_actions.to(device="cpu", dtype=torch.long)
        score_cpu = edit_scores.to(device="cpu", dtype=torch.float64)
        label_cpu = target_cpu.ne(REACTION_MODE_KEEP_INDEX)
        predicted_edit = score_cpu >= self.edit_threshold

        if target_cpu.numel():
            flat_confusion_index = (
                target_cpu * REACTION_MODE_NUM_CLEAN_ACTIONS + predicted_cpu
            )
            confusion = torch.bincount(
                flat_confusion_index,
                minlength=REACTION_MODE_NUM_CLEAN_ACTIONS**2,
            ).reshape(REACTION_MODE_NUM_CLEAN_ACTIONS, REACTION_MODE_NUM_CLEAN_ACTIONS)
            self._confusion += confusion
            self._binary_tp += int((predicted_edit & label_cpu).sum().item())
            self._binary_fp += int((predicted_edit & ~label_cpu).sum().item())
            self._binary_fn += int((~predicted_edit & label_cpu).sum().item())
            self._binary_tn += int((~predicted_edit & ~label_cpu).sum().item())
            self._edit_scores.append(score_cpu.clone())
            self._edit_labels.append(label_cpu.clone())

        if reactant_on_mask is None:
            self._reaction_group_missing_molecules += int(batch_size)
        else:
            self._reaction_group_observed_molecules += int(batch_size)
            self._reaction_group_pair_count += int(target_cpu.numel())
            reactant_cpu = reactant_on_mask.to(device="cpu", dtype=torch.long)
            has_reactant_bond = reactant_cpu.ne(0)
            target_sets_bond = target_cpu.ge(2)
            predicted_sets_bond = predicted_cpu.ge(2)
            target_groups = {
                "forming": ~has_reactant_bond & target_sets_bond,
                "breaking": has_reactant_bond & target_cpu.eq(1),
                "bond_order_change": (
                    has_reactant_bond
                    & target_sets_bond
                    & target_cpu.sub(1).ne(reactant_cpu)
                ),
            }
            predicted_groups = {
                "forming": ~has_reactant_bond & predicted_sets_bond,
                "breaking": has_reactant_bond & predicted_cpu.eq(1),
                "bond_order_change": (
                    has_reactant_bond
                    & predicted_sets_bond
                    & predicted_cpu.sub(1).ne(reactant_cpu)
                ),
            }
            for name in REACTION_EDIT_GROUP_NAMES:
                target_group = target_groups[name]
                predicted_group = predicted_groups[name]
                counts = self._reaction_group_counts[name]
                counts["tp"] += int((predicted_group & target_group).sum().item())
                counts["fp"] += int((predicted_group & ~target_group).sum().item())
                counts["fn"] += int((~predicted_group & target_group).sum().item())
                counts["tn"] += int((~predicted_group & ~target_group).sum().item())

        # Exact-set correctness is molecule-level, including molecules with no
        # valid pairs (whose empty edit set is correctly predicted).
        predicted_matrix = torch.zeros_like(
            target.to(device=pair_mask.device, dtype=torch.long)
        )
        predicted_matrix[pair_mask] = predicted_actions.to(device=pair_mask.device)
        mismatches = (
            predicted_matrix.ne(target.to(device=pair_mask.device, dtype=torch.long))
            & pair_mask
        )
        exact = ~mismatches.reshape(batch_size, -1).any(dim=-1)
        self._exact_correct += int(exact.sum().item())
        self._exact_total += int(batch_size)
        return self

    def merge_(self, other: "RMCDModeMetricAccumulator") -> "RMCDModeMetricAccumulator":
        """Merge another accumulator in place."""
        if not isinstance(other, RMCDModeMetricAccumulator):
            raise TypeError("other must be an RMCDModeMetricAccumulator")
        if self.edit_threshold != other.edit_threshold:
            raise ValueError(
                "cannot merge RMCD mode metrics with different edit thresholds: "
                f"{self.edit_threshold} and {other.edit_threshold}"
            )
        self._confusion += other._confusion
        self._binary_tp += int(other._binary_tp)
        self._binary_fp += int(other._binary_fp)
        self._binary_fn += int(other._binary_fn)
        self._binary_tn += int(other._binary_tn)
        self._exact_correct += int(other._exact_correct)
        self._exact_total += int(other._exact_total)
        self._edit_scores.extend(chunk.clone() for chunk in other._edit_scores)
        self._edit_labels.extend(chunk.clone() for chunk in other._edit_labels)
        self._calibration_pair_count += int(other._calibration_pair_count)
        self._calibration_target_edit_count += int(
            other._calibration_target_edit_count
        )
        self._categorical_nll_sum += float(other._categorical_nll_sum)
        self._categorical_brier_sum += float(other._categorical_brier_sum)
        self._binary_edit_brier_sum += float(other._binary_edit_brier_sum)
        self._predicted_edit_probability_sum += float(
            other._predicted_edit_probability_sum
        )
        for name in REACTION_EDIT_GROUP_NAMES:
            for count_name in ("tp", "fp", "fn", "tn"):
                self._reaction_group_counts[name][count_name] += int(
                    other._reaction_group_counts[name][count_name]
                )
        self._reaction_group_observed_molecules += int(
            other._reaction_group_observed_molecules
        )
        self._reaction_group_missing_molecules += int(
            other._reaction_group_missing_molecules
        )
        self._reaction_group_pair_count += int(other._reaction_group_pair_count)
        return self

    def to_payload(self, *, json_safe: bool = False) -> dict[str, Any]:
        """Return a mergeable payload for batch files or distributed gather."""
        scores = (
            torch.cat(self._edit_scores)
            if self._edit_scores
            else torch.empty(0, dtype=torch.float64)
        )
        labels = (
            torch.cat(self._edit_labels)
            if self._edit_labels
            else torch.empty(0, dtype=torch.bool)
        )
        payload: dict[str, Any] = {
            "version": self.payload_version,
            "edit_threshold": self.edit_threshold,
            "confusion": self._confusion.clone(),
            "binary_counts": {
                "tp": self._binary_tp,
                "fp": self._binary_fp,
                "fn": self._binary_fn,
                "tn": self._binary_tn,
            },
            "exact_correct": self._exact_correct,
            "exact_total": self._exact_total,
            "edit_scores": scores,
            "edit_labels": labels,
            "calibration_sums": {
                "pair_count": self._calibration_pair_count,
                "target_edit_count": self._calibration_target_edit_count,
                "categorical_nll": self._categorical_nll_sum,
                "categorical_brier": self._categorical_brier_sum,
                "binary_edit_brier": self._binary_edit_brier_sum,
                "predicted_edit_probability": self._predicted_edit_probability_sum,
            },
            "reaction_group_counts": {
                name: dict(self._reaction_group_counts[name])
                for name in REACTION_EDIT_GROUP_NAMES
            },
            "reaction_group_coverage": {
                "observed_molecules": self._reaction_group_observed_molecules,
                "missing_molecules": self._reaction_group_missing_molecules,
                "pair_count": self._reaction_group_pair_count,
            },
        }
        if json_safe:
            payload["confusion"] = payload["confusion"].tolist()
            payload["edit_scores"] = payload["edit_scores"].tolist()
            payload["edit_labels"] = [
                bool(value) for value in payload["edit_labels"].tolist()
            ]
        return payload

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "RMCDModeMetricAccumulator":
        """Validate and restore one payload."""
        payload_version = int(payload.get("version", -1))
        if payload_version not in cls.supported_payload_versions:
            raise ValueError(f"unsupported RMCD metric payload version: {payload.get('version')!r}")
        result = cls(edit_threshold=float(payload["edit_threshold"]))
        confusion = torch.as_tensor(payload["confusion"], dtype=torch.int64, device="cpu")
        if confusion.shape != (
            REACTION_MODE_NUM_CLEAN_ACTIONS,
            REACTION_MODE_NUM_CLEAN_ACTIONS,
        ):
            raise ValueError(f"payload confusion matrix has invalid shape {tuple(confusion.shape)}")
        if bool((confusion < 0).any()):
            raise ValueError("payload confusion counts must be non-negative")

        binary = payload["binary_counts"]
        if not isinstance(binary, Mapping):
            raise TypeError("payload binary_counts must be a mapping")
        binary_values = {
            key: int(binary[key])
            for key in ("tp", "fp", "fn", "tn")
        }
        if any(value < 0 for value in binary_values.values()):
            raise ValueError("payload binary counts must be non-negative")
        scores = torch.as_tensor(payload["edit_scores"], dtype=torch.float64, device="cpu")
        labels = torch.as_tensor(payload["edit_labels"], dtype=torch.bool, device="cpu")
        if scores.ndim != 1 or labels.ndim != 1 or scores.shape != labels.shape:
            raise ValueError("payload edit_scores/edit_labels must be same-length rank-one arrays")
        if scores.numel() and not bool(torch.isfinite(scores).all()):
            raise ValueError("payload edit_scores contains a non-finite value")
        if int(confusion.sum().item()) != int(scores.numel()):
            raise ValueError("payload pair counts disagree between confusion and PR rows")
        if sum(binary_values.values()) != int(scores.numel()):
            raise ValueError("payload pair counts disagree between binary counts and PR rows")

        exact_correct = int(payload["exact_correct"])
        exact_total = int(payload["exact_total"])
        if exact_correct < 0 or exact_total < 0 or exact_correct > exact_total:
            raise ValueError("payload exact-set counts are invalid")

        if payload_version >= 2:
            calibration = payload.get("calibration_sums")
            if not isinstance(calibration, Mapping):
                raise TypeError("payload calibration_sums must be a mapping")
            calibration_pair_count = int(calibration["pair_count"])
            calibration_target_edit_count = int(calibration["target_edit_count"])
            calibration_values = {
                key: float(calibration[key])
                for key in (
                    "categorical_nll",
                    "categorical_brier",
                    "binary_edit_brier",
                    "predicted_edit_probability",
                )
            }
            if calibration_pair_count < 0 or calibration_pair_count > int(scores.numel()):
                raise ValueError("payload calibration pair count is invalid")
            if (
                calibration_target_edit_count < 0
                or calibration_target_edit_count > calibration_pair_count
            ):
                raise ValueError("payload calibration target edit count is invalid")
            calibration_tensor = torch.tensor(
                tuple(calibration_values.values()),
                dtype=torch.float64,
            )
            if not bool(torch.isfinite(calibration_tensor).all()):
                raise ValueError("payload calibration sums must be finite")
            if any(value < 0.0 for value in calibration_values.values()):
                raise ValueError("payload calibration sums must be non-negative")
            predicted_edit_probability = calibration_values[
                "predicted_edit_probability"
            ]
            if predicted_edit_probability > float(calibration_pair_count) + 1.0e-6:
                raise ValueError(
                    "payload predicted edit probability exceeds calibration pair count"
                )
        else:
            calibration_pair_count = 0
            calibration_target_edit_count = 0
            calibration_values = {
                "categorical_nll": 0.0,
                "categorical_brier": 0.0,
                "binary_edit_brier": 0.0,
                "predicted_edit_probability": 0.0,
            }

        if payload_version >= 3:
            raw_group_counts = payload.get("reaction_group_counts")
            raw_group_coverage = payload.get("reaction_group_coverage")
            if not isinstance(raw_group_counts, Mapping):
                raise TypeError("payload reaction_group_counts must be a mapping")
            if not isinstance(raw_group_coverage, Mapping):
                raise TypeError("payload reaction_group_coverage must be a mapping")
            reaction_group_counts: dict[str, dict[str, int]] = {}
            for name in REACTION_EDIT_GROUP_NAMES:
                raw_counts = raw_group_counts.get(name)
                if not isinstance(raw_counts, Mapping):
                    raise TypeError(
                        f"payload reaction_group_counts[{name!r}] must be a mapping"
                    )
                counts = {
                    count_name: int(raw_counts[count_name])
                    for count_name in ("tp", "fp", "fn", "tn")
                }
                if any(value < 0 for value in counts.values()):
                    raise ValueError(
                        f"payload {name} reaction-group counts must be non-negative"
                    )
                reaction_group_counts[name] = counts
            reaction_group_observed_molecules = int(
                raw_group_coverage["observed_molecules"]
            )
            reaction_group_missing_molecules = int(
                raw_group_coverage["missing_molecules"]
            )
            reaction_group_pair_count = int(raw_group_coverage["pair_count"])
            if (
                reaction_group_observed_molecules < 0
                or reaction_group_missing_molecules < 0
                or reaction_group_pair_count < 0
            ):
                raise ValueError("payload reaction-group coverage must be non-negative")
            if (
                reaction_group_observed_molecules
                + reaction_group_missing_molecules
                != exact_total
            ):
                raise ValueError(
                    "payload reaction-group molecule coverage disagrees with "
                    "exact-set molecule count"
                )
            if reaction_group_pair_count > int(scores.numel()):
                raise ValueError(
                    "payload reaction-group pair coverage exceeds total pair count"
                )
            for name, counts in reaction_group_counts.items():
                if sum(counts.values()) != reaction_group_pair_count:
                    raise ValueError(
                        f"payload {name} reaction-group counts disagree with "
                        "reaction-group pair coverage"
                    )
        else:
            reaction_group_counts = {
                name: {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
                for name in REACTION_EDIT_GROUP_NAMES
            }
            reaction_group_observed_molecules = 0
            reaction_group_missing_molecules = exact_total
            reaction_group_pair_count = 0

        result._confusion = confusion.clone()
        result._binary_tp = binary_values["tp"]
        result._binary_fp = binary_values["fp"]
        result._binary_fn = binary_values["fn"]
        result._binary_tn = binary_values["tn"]
        result._exact_correct = exact_correct
        result._exact_total = exact_total
        result._calibration_pair_count = calibration_pair_count
        result._calibration_target_edit_count = calibration_target_edit_count
        result._categorical_nll_sum = calibration_values["categorical_nll"]
        result._categorical_brier_sum = calibration_values["categorical_brier"]
        result._binary_edit_brier_sum = calibration_values["binary_edit_brier"]
        result._predicted_edit_probability_sum = calibration_values[
            "predicted_edit_probability"
        ]
        result._reaction_group_counts = reaction_group_counts
        result._reaction_group_observed_molecules = (
            reaction_group_observed_molecules
        )
        result._reaction_group_missing_molecules = reaction_group_missing_molecules
        result._reaction_group_pair_count = reaction_group_pair_count
        if scores.numel():
            result._edit_scores.append(scores.clone())
            result._edit_labels.append(labels.clone())
        return result

    @classmethod
    def merge_payloads(
        cls,
        payloads: Iterable[Mapping[str, Any]],
    ) -> "RMCDModeMetricAccumulator":
        """Restore and merge worker/batch payloads."""
        iterator = iter(payloads)
        try:
            first = next(iterator)
        except StopIteration:
            return cls()
        result = cls.from_payload(first)
        for payload in iterator:
            result.merge_(cls.from_payload(payload))
        return result

    def compute(self) -> dict[str, Any]:
        """Compute a JSON-compatible metric dictionary."""
        confusion = self._confusion
        correct = int(torch.diagonal(confusion).sum().item())
        target_support = confusion.sum(dim=1)
        predicted_support = confusion.sum(dim=0)
        per_class: dict[str, dict[str, Any]] = {}
        edit_class_f1: list[float] = []
        for class_index, class_name in enumerate(REACTION_MODE_ACTION_NAMES):
            support = int(target_support[class_index].item())
            predicted = int(predicted_support[class_index].item())
            true_positive = int(confusion[class_index, class_index].item())
            precision = _safe_ratio(true_positive, predicted)
            recall = _safe_ratio(true_positive, support)
            f1 = _f1_from_counts(true_positive, predicted, support)
            per_class[class_name] = {
                "index": class_index,
                "support": support,
                "predicted": predicted,
                "true_positive": true_positive,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
            if class_index != REACTION_MODE_KEEP_INDEX and f1 is not None:
                edit_class_f1.append(f1)

        edit_precision = _safe_ratio(
            self._binary_tp,
            self._binary_tp + self._binary_fp,
        )
        edit_recall = _safe_ratio(
            self._binary_tp,
            self._binary_tp + self._binary_fn,
        )
        if edit_recall is None:
            edit_f1 = None
        elif edit_precision is None:
            edit_f1 = 0.0
        elif edit_precision + edit_recall <= 0.0:
            edit_f1 = 0.0
        else:
            edit_f1 = 2.0 * edit_precision * edit_recall / (edit_precision + edit_recall)

        scores = (
            torch.cat(self._edit_scores)
            if self._edit_scores
            else torch.empty(0, dtype=torch.float64)
        )
        labels = (
            torch.cat(self._edit_labels)
            if self._edit_labels
            else torch.empty(0, dtype=torch.bool)
        )
        calibration_pair_count = int(self._calibration_pair_count)
        if calibration_pair_count > 0:
            categorical_nll = (
                self._categorical_nll_sum / calibration_pair_count
            )
            categorical_brier = (
                self._categorical_brier_sum / calibration_pair_count
            )
            binary_edit_brier = (
                self._binary_edit_brier_sum / calibration_pair_count
            )
            mean_predicted_edit_probability = (
                self._predicted_edit_probability_sum / calibration_pair_count
            )
            expected_edit_count = self._predicted_edit_probability_sum
            target_edit_rate = (
                float(self._calibration_target_edit_count)
                / float(calibration_pair_count)
            )
            expected_to_target_edit_count_ratio = (
                expected_edit_count / float(self._calibration_target_edit_count)
                if self._calibration_target_edit_count > 0
                else None
            )
        else:
            categorical_nll = None
            categorical_brier = None
            binary_edit_brier = None
            mean_predicted_edit_probability = None
            expected_edit_count = None
            target_edit_rate = None
            expected_to_target_edit_count_ratio = None
        num_target_edits = self._binary_tp + self._binary_fn
        num_predicted_edits = self._binary_tp + self._binary_fp
        threshold_predicted_to_target_edit_count_ratio = _safe_ratio(
            num_predicted_edits,
            num_target_edits,
        )
        argmax_num_target_edits = int(target_support[1:].sum().item())
        argmax_num_predicted_edits = int(predicted_support[1:].sum().item())
        predicted_to_target_edit_count_ratio = _safe_ratio(
            argmax_num_predicted_edits,
            argmax_num_target_edits,
        )
        reaction_group_metrics_available = (
            self.num_molecules > 0
            and self._reaction_group_missing_molecules == 0
            and self._reaction_group_observed_molecules == self.num_molecules
        )
        reaction_edit_groups: dict[str, dict[str, Any]] = {}
        for name in REACTION_EDIT_GROUP_NAMES:
            counts = self._reaction_group_counts[name]
            if reaction_group_metrics_available:
                predicted_count = counts["tp"] + counts["fp"]
                support = counts["tp"] + counts["fn"]
                precision = _safe_ratio(counts["tp"], predicted_count)
                recall = _safe_ratio(counts["tp"], support)
                f1 = _f1_from_counts(counts["tp"], predicted_count, support)
                reaction_edit_groups[name] = {
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "support": support,
                    "predicted": predicted_count,
                    "true_positive": counts["tp"],
                }
            else:
                reaction_edit_groups[name] = {
                    "precision": None,
                    "recall": None,
                    "f1": None,
                    "support": None,
                    "predicted": None,
                    "true_positive": None,
                }
        pair_action_accuracy = _safe_ratio(correct, self.num_pairs)
        return {
            "edit_pr_auc": _average_precision_with_ties(scores, labels),
            "edit_precision": edit_precision,
            "edit_recall": edit_recall,
            "edit_f1": edit_f1,
            "edit_threshold": self.edit_threshold,
            "macro_edit_class_f1": (
                sum(edit_class_f1) / len(edit_class_f1)
                if edit_class_f1
                else None
            ),
            "per_class": per_class,
            "exact_edit_set_accuracy": _safe_ratio(
                self._exact_correct,
                self._exact_total,
            ),
            # Pair action accuracy is retained only as an auxiliary diagnostic;
            # edit-centric metrics above are the primary bond metrics.
            "pair_action_accuracy": pair_action_accuracy,
            "mode_action_accuracy": pair_action_accuracy,
            "num_pairs": self.num_pairs,
            "num_molecules": self.num_molecules,
            "num_target_edits": num_target_edits,
            "num_predicted_edits": num_predicted_edits,
            "argmax_num_target_edits": argmax_num_target_edits,
            "argmax_num_predicted_edits": argmax_num_predicted_edits,
            "predicted_to_target_edit_count_ratio": (
                predicted_to_target_edit_count_ratio
            ),
            "threshold_predicted_to_target_edit_count_ratio": (
                threshold_predicted_to_target_edit_count_ratio
            ),
            "reaction_edit_group_metrics_available": (
                reaction_group_metrics_available
            ),
            "reaction_edit_group_observed_molecules": (
                self._reaction_group_observed_molecules
            ),
            "reaction_edit_group_missing_molecules": (
                self._reaction_group_missing_molecules
            ),
            "reaction_edit_group_pair_count": self._reaction_group_pair_count,
            "reaction_edit_groups": reaction_edit_groups,
            "forming_precision": reaction_edit_groups["forming"]["precision"],
            "forming_recall": reaction_edit_groups["forming"]["recall"],
            "forming_f1": reaction_edit_groups["forming"]["f1"],
            "breaking_precision": reaction_edit_groups["breaking"]["precision"],
            "breaking_recall": reaction_edit_groups["breaking"]["recall"],
            "breaking_f1": reaction_edit_groups["breaking"]["f1"],
            "bond_order_change_precision": reaction_edit_groups[
                "bond_order_change"
            ]["precision"],
            "bond_order_change_recall": reaction_edit_groups[
                "bond_order_change"
            ]["recall"],
            "bond_order_change_f1": reaction_edit_groups[
                "bond_order_change"
            ]["f1"],
            "categorical_nll": categorical_nll,
            "categorical_brier": categorical_brier,
            "binary_edit_brier": binary_edit_brier,
            "mean_predicted_edit_probability": mean_predicted_edit_probability,
            "total_predicted_edit_probability": expected_edit_count,
            "expected_edit_count": expected_edit_count,
            "target_edit_rate": target_edit_rate,
            "expected_to_target_edit_count_ratio": expected_to_target_edit_count_ratio,
            "num_probability_pairs": calibration_pair_count,
            "binary_counts": {
                "tp": self._binary_tp,
                "fp": self._binary_fp,
                "fn": self._binary_fn,
                "tn": self._binary_tn,
            },
            "confusion_matrix": confusion.tolist(),
        }


def clean_action_classification_report(
    accumulator: RMCDModeMetricAccumulator,
) -> dict[str, Any]:
    """Return the complete clean-action report.

    The legacy six-class fields remain derived from argmax predictions.  The
    report also retains all edit-centric metrics from :meth:`compute`, including
    PR-AUC, binary edit precision/recall/F1, edit-count ratio, and optional
    reactant-aware forming/breaking/bond-order-change metrics.
    """
    if not isinstance(accumulator, RMCDModeMetricAccumulator):
        raise TypeError("accumulator must be an RMCDModeMetricAccumulator")
    payload = accumulator.to_payload(json_safe=False)
    confusion = torch.as_tensor(
        payload["confusion"],
        dtype=torch.int64,
        device="cpu",
    )
    true_support = confusion.sum(dim=1)
    predicted_support = confusion.sum(dim=0)
    total = int(confusion.sum().item())
    correct = int(torch.diagonal(confusion).sum().item())
    per_class: dict[str, dict[str, Any]] = {}
    f1_values: list[float] = []
    for class_idx, class_name in enumerate(REACTION_MODE_ACTION_NAMES):
        support = int(true_support[class_idx].item())
        predicted = int(predicted_support[class_idx].item())
        true_positive = int(confusion[class_idx, class_idx].item())
        precision = (
            float(true_positive) / float(predicted) if predicted > 0 else 0.0
        )
        recall = (
            float(true_positive) / float(support) if support > 0 else 0.0
        )
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall > 0.0
            else 0.0
        )
        per_class[class_name] = {
            "index": int(class_idx),
            "support": support,
            "predicted": predicted,
            "true_positive": true_positive,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
        f1_values.append(f1)
    predicted_keep_count = int(predicted_support[REACTION_MODE_KEEP_INDEX].item())
    true_keep_count = int(true_support[REACTION_MODE_KEEP_INDEX].item())
    base_metrics = accumulator.compute()
    report = dict(base_metrics)
    report.update({
        "class_labels": list(REACTION_MODE_ACTION_NAMES),
        "confusion_matrix": confusion.tolist(),
        "overall_accuracy": float(correct) / float(total) if total > 0 else 0.0,
        "macro_f1": sum(f1_values) / float(len(f1_values)),
        "non_keep_macro_f1": sum(f1_values[1:]) / float(len(f1_values) - 1),
        "per_class": per_class,
        "exact_edit_set_accuracy": float(
            base_metrics.get("exact_edit_set_accuracy") or 0.0
        ),
        "pair_count": total,
        "molecule_count": int(accumulator.num_molecules),
        "predicted_keep_count": predicted_keep_count,
        "true_keep_count": true_keep_count,
        "predicted_keep_rate": (
            float(predicted_keep_count) / float(total) if total > 0 else 0.0
        ),
        "true_keep_rate": (
            float(true_keep_count) / float(total) if total > 0 else 0.0
        ),
        "predicted_edit_count": total - predicted_keep_count,
        "true_edit_count": total - true_keep_count,
        "categorical_nll": base_metrics.get("categorical_nll"),
        "categorical_brier": base_metrics.get("categorical_brier"),
    })
    return report


def compute_rmcd_mode_metrics(
    prediction: Any,
    target_actions: Any,
    valid_pair_mask: Any,
    *,
    prediction_kind: PredictionKind = "auto",
    edit_threshold: float = 0.5,
    class_dim: int = -1,
    reactant_bonds: Any | None = None,
) -> dict[str, Any]:
    """Compute RMCD reaction-mode metrics for one tensor batch."""
    accumulator = RMCDModeMetricAccumulator(edit_threshold=edit_threshold)
    accumulator.update(
        prediction,
        target_actions,
        valid_pair_mask,
        prediction_kind=prediction_kind,
        class_dim=class_dim,
        reactant_bonds=reactant_bonds,
    )
    return accumulator.compute()


def compute_rmcd_mode_metrics_from_payloads(
    payloads: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """Merge batch/worker payloads and compute final metrics."""
    return RMCDModeMetricAccumulator.merge_payloads(payloads).compute()


__all__ = [
    "REACTION_MODE_ACTION_NAMES",
    "REACTION_EDIT_GROUP_NAMES",
    "REACTION_MODE_KEEP_INDEX",
    "REACTION_MODE_NUM_CLEAN_ACTIONS",
    "RMCDModeMetricAccumulator",
    "clean_action_classification_report",
    "compute_rmcd_mode_metrics",
    "compute_rmcd_mode_metrics_from_payloads",
]
