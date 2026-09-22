from __future__ import annotations

import argparse
import json
import math
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


TARGET_FREE_CANDIDATE_KEYS = (
    "geometry_score",
    "score",
    "mds_stress_A",
    "reactant_local_mae_A",
    "bond_hinge_A",
    "confidence_pseudo_nll",
    "confidence_relative_probability",
    "selector_geometry_rank",
    "selector_confidence_rank",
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
)

CONTEXT_FEATURE_KEYS = (
    "n_atoms",
    "n_finite_ts_atoms",
    "num_candidates",
    "num_model_candidates",
    "num_reference_candidates",
)

SOURCE_NAMES = ("model", "reactant_copy", "midpoint_rp")


@dataclass
class SelectorMetaModel:
    model: Any
    feature_names: list[str]
    label_metric: str
    training_stats: dict[str, Any]
    model_type: str = "hist_gradient"
    version: int = 1


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rows.append(json.loads(line))
    return rows


def save_selector_meta(selector: SelectorMetaModel, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(selector, handle)


def load_selector_meta(path: Path) -> SelectorMetaModel:
    with path.open("rb") as handle:
        selector = pickle.load(handle)
    if not isinstance(selector, SelectorMetaModel):
        raise TypeError(f"selector meta file does not contain SelectorMetaModel: {path}")
    return selector


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(out):
        return float(default)
    return out


def _candidate_source_features(source: str) -> dict[str, float]:
    source = str(source or "")
    return {
        "source_is_model": 1.0 if source.startswith("model_") or source == "model" else 0.0,
        "source_is_reactant_copy": 1.0 if source == "reactant_copy" else 0.0,
        "source_is_midpoint_rp": 1.0 if source == "midpoint_rp" else 0.0,
    }


def _row_context(row_context: dict[str, Any] | None, candidate_scores: list[dict[str, Any]]) -> dict[str, Any]:
    row_context = dict(row_context or {})
    row_context.setdefault("num_candidates", len(candidate_scores))
    model_count = sum(1 for item in candidate_scores if str(item.get("candidate_source", "")).startswith("model_"))
    row_context.setdefault("num_model_candidates", model_count)
    row_context.setdefault("num_reference_candidates", max(0, len(candidate_scores) - model_count))
    return row_context


def build_feature_dicts(
    candidate_scores: list[dict[str, Any]],
    row_context: dict[str, Any] | None = None,
) -> list[dict[str, float]]:
    """Build strictly target-free features for candidate selection.

    This function intentionally ignores any `eval/*`, baseline, oracle, and
    target-derived row keys. Those keys can exist in eval JSONL for reporting,
    but must not influence deployable selection.
    """
    ctx = _row_context(row_context, candidate_scores)
    geometry_by_source = {
        str(item.get("candidate_source", "")): _safe_float(item.get("geometry_score", item.get("score", np.nan)), np.nan)
        for item in candidate_scores
    }
    conf_by_source = {
        str(item.get("candidate_source", "")): _safe_float(item.get("confidence_pseudo_nll", np.nan), np.nan)
        for item in candidate_scores
    }
    reactant_geometry = geometry_by_source.get("reactant_copy", np.nan)
    reactant_conf = conf_by_source.get("reactant_copy", np.nan)
    model_geometries = [
        _safe_float(item.get("geometry_score", item.get("score", np.nan)), np.nan)
        for item in candidate_scores
        if str(item.get("candidate_source", "")).startswith("model_")
    ]
    model_confs = [
        _safe_float(item.get("confidence_pseudo_nll", np.nan), np.nan)
        for item in candidate_scores
        if str(item.get("candidate_source", "")).startswith("model_")
    ]
    finite_model_geo = [x for x in model_geometries if math.isfinite(x)]
    finite_model_conf = [x for x in model_confs if math.isfinite(x)]
    model_best_geo = min(finite_model_geo) if finite_model_geo else np.nan
    model_best_conf = min(finite_model_conf) if finite_model_conf else np.nan

    feature_dicts: list[dict[str, float]] = []
    denom = max(len(candidate_scores) - 1, 1)
    for list_idx, item in enumerate(candidate_scores):
        candidate_idx = int(item.get("candidate_idx", list_idx))
        source = str(item.get("candidate_source", ""))
        feats: dict[str, float] = {}
        for key in TARGET_FREE_CANDIDATE_KEYS:
            feats[key] = _safe_float(item.get(key, np.nan), 0.0)
            feats[f"{key}_is_finite"] = 1.0 if math.isfinite(_safe_float(item.get(key, np.nan), np.nan)) else 0.0
        for key in CONTEXT_FEATURE_KEYS:
            feats[key] = _safe_float(ctx.get(key, 0.0), 0.0)
        feats["candidate_idx_norm"] = float(candidate_idx) / float(denom)
        feats["candidate_list_idx_norm"] = float(list_idx) / float(denom)
        feats.update(_candidate_source_features(source))
        candidate_geometry = _safe_float(item.get("geometry_score", item.get("score", np.nan)), np.nan)
        candidate_conf = _safe_float(item.get("confidence_pseudo_nll", np.nan), np.nan)
        feats["geometry_minus_reactant"] = (
            candidate_geometry - reactant_geometry
            if math.isfinite(candidate_geometry) and math.isfinite(reactant_geometry)
            else 0.0
        )
        feats["confidence_minus_reactant"] = (
            candidate_conf - reactant_conf if math.isfinite(candidate_conf) and math.isfinite(reactant_conf) else 0.0
        )
        feats["model_best_geometry_minus_reactant"] = (
            model_best_geo - reactant_geometry
            if math.isfinite(model_best_geo) and math.isfinite(reactant_geometry)
            else 0.0
        )
        feats["model_best_confidence_minus_reactant"] = (
            model_best_conf - reactant_conf if math.isfinite(model_best_conf) and math.isfinite(reactant_conf) else 0.0
        )
        feature_dicts.append(feats)
    return feature_dicts


def feature_matrix_from_dicts(
    feature_dicts: list[dict[str, float]],
    feature_names: list[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    if feature_names is None:
        feature_names = sorted({key for feats in feature_dicts for key in feats})
    x = np.asarray(
        [[_safe_float(feats.get(name, 0.0), 0.0) for name in feature_names] for feats in feature_dicts],
        dtype=np.float32,
    )
    return x, list(feature_names)


def _metric_key(label_metric: str) -> str:
    metric = str(label_metric or "rmsd_reflect_A")
    return metric if metric.startswith("eval/") else f"eval/{metric}"


def oracle_best_candidate_idx(candidate_scores: list[dict[str, Any]], *, label_metric: str) -> int | None:
    key = _metric_key(label_metric)
    best_idx: int | None = None
    best_value = float("inf")
    for list_idx, item in enumerate(candidate_scores):
        value = _safe_float(item.get(key, np.nan), np.nan)
        if math.isfinite(value) and value < best_value:
            best_value = value
            best_idx = int(item.get("candidate_idx", list_idx))
    return best_idx


def rows_to_training_arrays(
    rows: list[dict[str, Any]],
    *,
    label_metric: str,
    feature_names: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], list[tuple[int, int]]]:
    feature_dicts_all: list[dict[str, float]] = []
    labels: list[int] = []
    row_candidate_ids: list[tuple[int, int]] = []
    for row_idx, row in enumerate(rows):
        candidate_scores = list(row.get("candidate_scores") or [])
        if not candidate_scores:
            continue
        oracle_idx = oracle_best_candidate_idx(candidate_scores, label_metric=label_metric)
        if oracle_idx is None:
            continue
        feats = build_feature_dicts(candidate_scores, row)
        for item, feat in zip(candidate_scores, feats):
            candidate_idx = int(item.get("candidate_idx", len(row_candidate_ids)))
            feature_dicts_all.append(feat)
            labels.append(1 if candidate_idx == oracle_idx else 0)
            row_candidate_ids.append((row_idx, candidate_idx))
    x, names = feature_matrix_from_dicts(feature_dicts_all, feature_names)
    return x, np.asarray(labels, dtype=np.int64), names, row_candidate_ids


def fit_selector_meta(
    rows: list[dict[str, Any]],
    *,
    label_metric: str = "rmsd_reflect_A",
    model_type: str = "hist_gradient",
    random_state: int = 20260530,
) -> SelectorMetaModel:
    x, y, feature_names, _ = rows_to_training_arrays(rows, label_metric=label_metric)
    if x.shape[0] == 0 or y.sum() == 0:
        raise ValueError("no positive oracle labels available for selector meta training")
    model_type = str(model_type or "random_forest").lower()
    if model_type == "logistic":
        clf: Any = Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "logreg",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=2000,
                        random_state=int(random_state),
                        solver="lbfgs",
                    ),
                ),
            ]
        )
    elif model_type in {"hist_gradient", "hgb", "gradient_boosting"}:
        clf = HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=200,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=0.01,
            class_weight="balanced",
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=12,
            random_state=int(random_state),
        )
        model_type = "hist_gradient"
    elif model_type in {"random_forest", "rf"}:
        clf = RandomForestClassifier(
            n_estimators=120,
            max_depth=8,
            min_samples_leaf=8,
            class_weight="balanced_subsample",
            n_jobs=8,
            random_state=int(random_state),
        )
        model_type = "random_forest"
    else:
        raise ValueError(f"unsupported selector meta model_type: {model_type}")
    clf.fit(x, y)
    stats = {
        "num_rows": int(len(rows)),
        "num_candidates": int(x.shape[0]),
        "positive_candidates": int(y.sum()),
        "label_metric": str(label_metric),
        "model_type": str(model_type),
        "random_state": int(random_state),
    }
    return SelectorMetaModel(
        model=clf,
        feature_names=feature_names,
        label_metric=str(label_metric),
        training_stats=stats,
        model_type=str(model_type),
    )


def apply_selector_meta(
    selector: SelectorMetaModel,
    candidate_scores: list[dict[str, Any]],
    row_context: dict[str, Any] | None = None,
) -> tuple[int, list[dict[str, Any]]]:
    if not candidate_scores:
        return 0, candidate_scores
    feature_dicts = build_feature_dicts(candidate_scores, row_context)
    x, _ = feature_matrix_from_dicts(feature_dicts, selector.feature_names)
    if hasattr(selector.model, "predict_proba"):
        probs = selector.model.predict_proba(x)[:, 1]
    else:
        raw = selector.model.decision_function(x)
        probs = 1.0 / (1.0 + np.exp(-raw))
    best_list_idx = int(np.nanargmax(probs))
    for list_idx, (item, prob) in enumerate(zip(candidate_scores, probs)):
        p = float(np.nan_to_num(prob, nan=0.0, posinf=1.0, neginf=0.0))
        item["meta_selector_probability"] = p
        item["meta_selector_score"] = -p
        item["meta_selector_rank_feature_count"] = int(len(selector.feature_names))
        item["meta_selector_list_idx"] = int(list_idx)
    best_idx = int(candidate_scores[best_list_idx].get("candidate_idx", best_list_idx))
    return best_idx, candidate_scores


def summarize_values(values: list[float]) -> dict[str, float]:
    arr = np.asarray([x for x in values if math.isfinite(float(x))], dtype=np.float64)
    if arr.size == 0:
        return {"count": 0, "mean": float("nan"), "median": float("nan")}
    return {"count": int(arr.size), "mean": float(arr.mean()), "median": float(np.median(arr))}


def evaluate_selector_meta_on_rows(selector: SelectorMetaModel, rows: list[dict[str, Any]]) -> dict[str, Any]:
    selected_rows: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}
    for row in rows:
        candidate_scores = [dict(item) for item in row.get("candidate_scores") or []]
        if not candidate_scores:
            continue
        best_idx, scored = apply_selector_meta(selector, candidate_scores, row)
        best_item = next(
            (item for item in scored if int(item.get("candidate_idx", -1)) == int(best_idx)),
            scored[0],
        )
        source = str(best_item.get("candidate_source", f"candidate_{best_idx}"))
        source_counts[source] = source_counts.get(source, 0) + 1
        selected_rows.append({"row": row, "candidate": best_item, "source": source})
    report: dict[str, Any] = {
        "num_rows": int(len(rows)),
        "num_selected": int(len(selected_rows)),
        "selector_training_stats": selector.training_stats,
        "source_counts": source_counts,
        "metrics": {},
    }
    metric_names = [
        "dist_rmse_A",
        "dist_mae_A",
        "rmsd_reflect_A",
        "rmsd_no_reflect_A",
    ]
    for metric in metric_names:
        selected_values = [_safe_float(item["candidate"].get(f"eval/{metric}", np.nan), np.nan) for item in selected_rows]
        hand_values = [_safe_float(item["row"].get(metric, np.nan), np.nan) for item in selected_rows]
        reactant_values = [
            _safe_float(item["row"].get(f"baseline/reactant_copy/{metric}", np.nan), np.nan)
            for item in selected_rows
        ]
        oracle_values = [
            min(
                (
                    value
                    for value in [
                        _safe_float(candidate.get(f"eval/{metric}", np.nan), np.nan)
                        for candidate in item["row"].get("candidate_scores", [])
                    ]
                    if math.isfinite(value)
                ),
                default=float("nan"),
            )
            for item in selected_rows
        ]
        report["metrics"][f"meta/{metric}"] = summarize_values(selected_values)
        report["metrics"][f"hand/{metric}"] = summarize_values(hand_values)
        report["metrics"][f"reactant_copy/{metric}"] = summarize_values(reactant_values)
        report["metrics"][f"oracle/{metric}"] = summarize_values(oracle_values)
        wins = [
            float(sel < base)
            for sel, base in zip(selected_values, reactant_values)
            if math.isfinite(sel) and math.isfinite(base)
        ]
        report["metrics"][f"meta_win_vs_reactant/{metric}"] = summarize_values(wins)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Fit/evaluate target-free TS candidate meta-selector.")
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    fit_parser = subparsers.add_parser("fit")
    fit_parser.add_argument("--input", type=Path, required=True)
    fit_parser.add_argument("--output", type=Path, required=True)
    fit_parser.add_argument("--label-metric", default="rmsd_reflect_A")
    fit_parser.add_argument(
        "--model-type",
        choices=["hist_gradient", "random_forest", "logistic"],
        default="hist_gradient",
    )
    fit_parser.add_argument("--random-state", type=int, default=20260530)
    fit_parser.add_argument("--report-json", type=Path, default=None)

    eval_parser = subparsers.add_parser("eval")
    eval_parser.add_argument("--input", type=Path, required=True)
    eval_parser.add_argument("--model", type=Path, required=True)
    eval_parser.add_argument("--output-json", type=Path, default=None)

    args = parser.parse_args()
    if args.cmd == "fit":
        rows = load_jsonl(args.input)
        selector = fit_selector_meta(
            rows,
            label_metric=str(args.label_metric),
            model_type=str(args.model_type),
            random_state=int(args.random_state),
        )
        save_selector_meta(selector, args.output)
        report = evaluate_selector_meta_on_rows(selector, rows)
        report["model_path"] = str(args.output)
        if args.report_json:
            args.report_json.parent.mkdir(parents=True, exist_ok=True)
            args.report_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(report, sort_keys=True), flush=True)
        return 0
    if args.cmd == "eval":
        rows = load_jsonl(args.input)
        selector = load_selector_meta(args.model)
        report = evaluate_selector_meta_on_rows(selector, rows)
        report["model_path"] = str(args.model)
        if args.output_json:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(report, sort_keys=True), flush=True)
        return 0
    raise ValueError(f"unsupported command: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
