from __future__ import annotations

import csv
import json
import math
import random
import re
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, Subset

from zympro.models.feature_extractors import (
    ENZYME_CONTEXT_KEYS,
    ENZYME_CONTEXT_META_DIM,
    ENZYME_CONTEXT_TOKEN_COUNT,
    ENZYME_GLOBAL_META_KEYS,
    ENZYME_GLOBAL_REP_KEYS,
    ENZYME_RESIDUE_FEATURE_KEYS,
    FrozenEnzymeConfig,
    FrozenEnzymePocketEncoder,
    FrozenReactantConfig,
    FrozenReactantUniMolEncoder,
)
from zympro.training.path_corrector_data import VerifiedPathCache
from zympro.training.discriminator_protocol import load_split_negative_pool
from zympro.training.feature_tables import EnzymeFeatureTable, ReactantFeatureTable


DEFAULT_R_ATOM_DIM = 768
DEFAULT_R_PAIR_DIM = 512
DEFAULT_E_RES_DIM = 34
DEFAULT_E_PAIR_DIM = 1

DUAL_GLOBAL_REP_KEYS = (
    "R_molformer_global_rep",
    "E_esm2_3b_global_rep",
)

MORGAN_REP_KEY = "R_morgan_fingerprint"

_ATOM_MAP_RE = re.compile(r"\[[^\[\]]*:(\d+)\]")
_EXTXYZ_ENERGY_RE = re.compile(r"\benergy(?:_(?:kcal_mol|ev))?=([-+0-9.eE]+)", re.IGNORECASE)

_ATOMIC_MASS_BY_Z = np.zeros((119,), dtype=np.float32)
for _z, _mass in {
    1: 1.008,
    3: 6.94,
    4: 9.0122,
    5: 10.81,
    6: 12.011,
    7: 14.007,
    8: 15.999,
    9: 18.998,
    11: 22.990,
    12: 24.305,
    13: 26.982,
    14: 28.085,
    15: 30.974,
    16: 32.06,
    17: 35.45,
    19: 39.098,
    20: 40.078,
    26: 55.845,
    29: 63.546,
    30: 65.38,
    34: 78.971,
    35: 79.904,
    53: 126.904,
}.items():
    _ATOMIC_MASS_BY_Z[_z] = np.float32(_mass)


def atomic_masses_from_numbers(atomic_numbers: np.ndarray, atom_mask: np.ndarray | None = None) -> np.ndarray:
    z = np.asarray(atomic_numbers, dtype=np.int64).reshape(-1)
    masses = np.where(
        (z >= 0) & (z < _ATOMIC_MASS_BY_Z.shape[0]) & (_ATOMIC_MASS_BY_Z[np.clip(z, 0, _ATOMIC_MASS_BY_Z.shape[0] - 1)] > 0),
        _ATOMIC_MASS_BY_Z[np.clip(z, 0, _ATOMIC_MASS_BY_Z.shape[0] - 1)],
        np.maximum(z.astype(np.float32), 1.0),
    ).astype(np.float32)
    if atom_mask is not None:
        masses = masses * np.asarray(atom_mask, dtype=np.float32).reshape(-1)
    return masses


def reactant_component_features(
    bond_matrix: np.ndarray,
    atom_mask: np.ndarray,
    atomic_numbers: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Return connected-component masks and molecular-mass weights for reactant atoms."""
    atom_mask = np.asarray(atom_mask, dtype=np.bool_).reshape(-1)
    n = int(atom_mask.shape[0])
    bonds = np.asarray(bond_matrix, dtype=np.float32)[:n, :n]
    connected = (bonds > 0) & atom_mask[:, None] & atom_mask[None, :]
    np.fill_diagonal(connected, False)
    if atomic_numbers is None:
        atomic_numbers = np.ones((n,), dtype=np.int64)
    atom_mass = atomic_masses_from_numbers(np.asarray(atomic_numbers)[:n], atom_mask=atom_mask)
    component_id = np.full((n,), -1, dtype=np.int64)
    component_atom_mask = np.zeros((n, n), dtype=np.bool_)
    component_mass = np.zeros((n,), dtype=np.float32)
    component_atom_count = np.zeros((n,), dtype=np.float32)
    same_component_pair_mask = np.zeros((n, n), dtype=np.bool_)
    component_pair_weight = np.zeros((n, n), dtype=np.float32)
    component_atom_count_pair_weight = np.zeros((n, n), dtype=np.float32)
    visited = np.zeros((n,), dtype=np.bool_)
    comp_idx = 0
    valid_atoms = np.flatnonzero(atom_mask)
    for start in valid_atoms.tolist():
        if visited[start]:
            continue
        stack = [int(start)]
        members: list[int] = []
        visited[start] = True
        while stack:
            cur = stack.pop()
            members.append(cur)
            nbrs = np.flatnonzero(connected[cur])
            for nb in nbrs.tolist():
                if not visited[nb]:
                    visited[nb] = True
                    stack.append(int(nb))
        members_arr = np.asarray(members, dtype=np.int64)
        component_id[members_arr] = comp_idx
        component_atom_mask[comp_idx, members_arr] = True
        atom_count = float(members_arr.shape[0])
        component_atom_count[comp_idx] = np.float32(atom_count)
        mass = float(atom_mass[members_arr].sum())
        if not np.isfinite(mass) or mass <= 0.0:
            mass = float(max(1, members_arr.shape[0]))
        component_mass[comp_idx] = np.float32(mass)
        if members_arr.shape[0] >= 2:
            pair = np.zeros((n, n), dtype=np.bool_)
            pair[np.ix_(members_arr, members_arr)] = True
            np.fill_diagonal(pair, False)
            pair_count = int(pair.sum())
            if pair_count > 0:
                same_component_pair_mask |= pair
                component_pair_weight[pair] = np.float32(mass / float(pair_count))
                component_atom_count_pair_weight[pair] = np.float32(atom_count / float(pair_count))
        comp_idx += 1
    return {
        "component_id": component_id,
        "component_atom_mask": component_atom_mask,
        "component_mass": component_mass,
        "component_atom_count": component_atom_count,
        "same_component_pair_mask": same_component_pair_mask,
        "component_pair_weight": component_pair_weight,
        "component_atom_count_pair_weight": component_atom_count_pair_weight,
        "atom_mass": atom_mass.astype(np.float32),
        "component_count": np.asarray(comp_idx, dtype=np.int64),
        "intra_component_pair_count": np.asarray(same_component_pair_mask.sum(), dtype=np.float32),
    }


def mapped_smiles_atom_map_order(smiles: Any) -> np.ndarray:
    """Return atom-map numbers in bracket-token order without importing RDKit."""
    if isinstance(smiles, np.ndarray):
        smiles = smiles.reshape(-1)[0] if smiles.size else ""
    if isinstance(smiles, bytes):
        smiles = smiles.decode("utf-8", errors="ignore")
    text = str(smiles)
    return np.asarray([int(match.group(1)) for match in _ATOM_MAP_RE.finditer(text)], dtype=np.int64)


_RMCD_PRODUCT_FREE_EXACT_KEYS = frozenset(
    {
        "D_P",
        "D_TS",
        "P_xyz",
        "P_bond_type_matrix",
        "RC_atom_mask",
        "TS_xyz",
        "mapped_reaction_smiles",
        "products_mapped",
    }
)


def rmcd_product_free_forbidden_keys(batch: dict[str, Any]) -> tuple[str, ...]:
    """Return target/oracle keys that must not cross the RMCD inference boundary."""

    return tuple(
        sorted(
            str(key)
            for key in batch
            if str(key) in _RMCD_PRODUCT_FREE_EXACT_KEYS
            or str(key).startswith("P_")
            or str(key).startswith("product_")
        )
    )


def validate_rmcd_product_free_batch(batch: dict[str, Any]) -> None:
    """Hard-fail when a batch still contains Product or target-TS oracle fields."""

    forbidden = rmcd_product_free_forbidden_keys(batch)
    if forbidden:
        raise ValueError(f"RMCD product-free batch contains forbidden target/oracle fields: {list(forbidden)}")


def strip_rmcd_product_free_batch(
    batch: dict[str, Any],
    *,
    validate: bool = True,
) -> dict[str, Any]:
    """Return a shallow condition-only copy without mutating the caller's batch."""

    stripped = {
        key: value
        for key, value in batch.items()
        if not (
            str(key) in _RMCD_PRODUCT_FREE_EXACT_KEYS
            or str(key).startswith("P_")
            or str(key).startswith("product_")
        )
    }
    if validate:
        validate_rmcd_product_free_batch(stripped)
    return stripped


def pairwise_distance(coords: np.ndarray, fallback_n: int | None = None, fill: float = 40.0) -> np.ndarray:
    coords = np.asarray(coords, dtype=np.float32)
    if coords.ndim != 2 or coords.shape[-1] != 3 or coords.shape[0] == 0:
        n = int(fallback_n or 0)
        out = np.full((n, n), fill, dtype=np.float32)
        np.fill_diagonal(out, 0.0)
        return out
    valid = np.isfinite(coords).all(axis=-1)
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.linalg.norm(diff, axis=-1).astype(np.float32)
    dist[~(valid[:, None] & valid[None, :])] = fill
    np.fill_diagonal(dist, 0.0)
    return 0.5 * (dist + dist.T)


def cross_distance(a: np.ndarray, b: np.ndarray, fill: float = 40.0) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if a.ndim != 2 or b.ndim != 2 or a.shape[-1] != 3 or b.shape[-1] != 3 or b.shape[0] == 0:
        return np.full((a.shape[0] if a.ndim == 2 else 0, b.shape[0] if b.ndim == 2 else 0), fill, dtype=np.float32)
    valid_a = np.isfinite(a).all(axis=-1)
    valid_b = np.isfinite(b).all(axis=-1) & (np.abs(b).sum(axis=-1) > 0)
    diff = a[:, None, :] - b[None, :, :]
    dist = np.linalg.norm(diff, axis=-1).astype(np.float32)
    dist[~(valid_a[:, None] & valid_b[None, :])] = fill
    return dist


def _align_product_vector(
    values: np.ndarray,
    reactant_maps: np.ndarray | None,
    product_maps: np.ndarray | None,
    n_atoms: int,
    fill: float = np.nan,
) -> np.ndarray:
    values = np.asarray(values)
    out = np.full((n_atoms,), fill, dtype=np.float32)
    if reactant_maps is not None and product_maps is not None:
        p_index = {int(m): i for i, m in enumerate(np.asarray(product_maps, dtype=np.int64).tolist()) if int(m) > 0}
        used = False
        for i, m in enumerate(np.asarray(reactant_maps, dtype=np.int64).tolist()[:n_atoms]):
            j = p_index.get(int(m))
            if j is not None and j < values.shape[0]:
                out[i] = float(values[j])
                used = True
        if used:
            return out
    if values.shape[0] >= n_atoms:
        out[:] = values[:n_atoms].astype(np.float32)
    return out


def _normalize_tier(value: Any) -> str:
    text = "missing" if value is None else str(value).strip()
    return text if text else "missing"


def _symmetrize_distance_matrix(distance: np.ndarray, *, max_value: float | None = None) -> np.ndarray:
    d = np.asarray(distance, dtype=np.float32)
    if d.ndim != 2 or d.shape[0] != d.shape[1]:
        raise ValueError(f"expected square distance matrix, got shape={tuple(d.shape)}")
    d = np.nan_to_num(d, nan=0.0, posinf=float(max_value or 40.0), neginf=0.0).astype(np.float32, copy=False)
    d = 0.5 * (d + d.T)
    if max_value is not None:
        d = np.clip(d, 0.0, float(max_value))
    else:
        d = np.clip(d, 0.0, None)
    np.fill_diagonal(d, 0.0)
    return d.astype(np.float32, copy=False)


def _load_ts_guidance_distance(
    path: Path,
    *,
    key: str,
    distance_scale: float,
    max_ts_distance: float | None,
) -> np.ndarray:
    with np.load(path, allow_pickle=False) as z:
        if key in z:
            d = np.asarray(z[key], dtype=np.float32)
        elif "D_hat_TS" in z:
            d = np.asarray(z["D_hat_TS"], dtype=np.float32)
        elif "D_TS_GUIDE" in z:
            d = np.asarray(z["D_TS_GUIDE"], dtype=np.float32)
        elif "D_hat_TS_A" in z:
            d = np.asarray(z["D_hat_TS_A"], dtype=np.float32) / float(distance_scale)
        else:
            raise KeyError(f"TS guidance cache {path} has no key {key!r}, D_hat_TS, D_TS_GUIDE, or D_hat_TS_A")
        stored_scale = float(np.asarray(z["distance_scale"]).reshape(-1)[0]) if "distance_scale" in z else float(distance_scale)
        unit_value = np.asarray(z["unit"]).reshape(-1)[0] if "unit" in z else "normalized"
        unit = unit_value.decode("utf-8") if isinstance(unit_value, bytes) else str(unit_value)
    if unit.lower() in {"a", "angstrom", "angstroms"}:
        d = d / float(distance_scale)
    elif abs(stored_scale - float(distance_scale)) > 1.0e-6:
        # Cached normalized distances are relative to their stored scale.
        d = d * (stored_scale / float(distance_scale))
    max_norm = None if max_ts_distance is None else float(max_ts_distance) / float(distance_scale)
    return _symmetrize_distance_matrix(d, max_value=max_norm)


def _safe_cache_component(value: Any) -> str:
    text = str(value or "")
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)[:160] or "missing"


def _load_ts_candidate_cache(
    path: Path,
    *,
    key: str,
    distance_scale: float,
    max_ts_distance: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    distance = _load_ts_guidance_distance(
        path,
        key=key,
        distance_scale=distance_scale,
        max_ts_distance=max_ts_distance,
    )
    scalars = np.zeros((8,), dtype=np.float32)
    metadata: dict[str, Any] = {}
    with np.load(path, allow_pickle=False) as z:
        if "ts_candidate_scalar_features" in z:
            raw = np.asarray(z["ts_candidate_scalar_features"], dtype=np.float32).reshape(-1)
            scalars[: min(8, raw.shape[0])] = raw[:8]
            return distance, np.nan_to_num(scalars, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        if "metadata_json" in z:
            raw_meta = np.asarray(z["metadata_json"]).reshape(-1)[0]
            if isinstance(raw_meta, bytes):
                raw_meta = raw_meta.decode("utf-8", errors="replace")
            try:
                metadata = json.loads(str(raw_meta))
            except Exception:
                metadata = {}
        top_level = {
            "selector_score": float(np.asarray(z["selector_score"]).reshape(-1)[0])
            if "selector_score" in z
            else None,
            "geometry_score": float(np.asarray(z["geometry_score"]).reshape(-1)[0])
            if "geometry_score" in z
            else None,
            "confidence_score": float(np.asarray(z["confidence_score"]).reshape(-1)[0])
            if "confidence_score" in z
            else None,
        }
    fields = (
        top_level.get("selector_score"),
        top_level.get("geometry_score"),
        top_level.get("confidence_score"),
        metadata.get("selector_score"),
        metadata.get("geometry_score"),
        metadata.get("confidence_score"),
        metadata.get("projection_stress_A"),
        metadata.get("consistency_score", metadata.get("candidate_consistency")),
    )
    for i, value in enumerate(fields):
        try:
            scalars[i] = float(value) if value is not None else 0.0
        except (TypeError, ValueError):
            scalars[i] = 0.0
    return distance, np.nan_to_num(scalars, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _align_product_coords(
    coords: np.ndarray,
    reactant_maps: np.ndarray | None,
    product_maps: np.ndarray | None,
    n_atoms: int,
) -> np.ndarray:
    coords = np.asarray(coords, dtype=np.float32)
    out = np.full((n_atoms, 3), np.nan, dtype=np.float32)
    if coords.ndim != 2 or coords.shape[-1] != 3:
        return out
    if reactant_maps is not None and product_maps is not None:
        p_index = {int(m): i for i, m in enumerate(np.asarray(product_maps, dtype=np.int64).tolist()) if int(m) > 0}
        used = False
        for i, m in enumerate(np.asarray(reactant_maps, dtype=np.int64).tolist()[:n_atoms]):
            j = p_index.get(int(m))
            if j is not None and j < coords.shape[0]:
                out[i] = coords[j]
                used = True
        if used:
            return out
    if coords.shape[0] >= n_atoms:
        out[:] = coords[:n_atoms]
    return out


def _align_product_matrix(
    matrix: np.ndarray,
    reactant_maps: np.ndarray | None,
    product_maps: np.ndarray | None,
    n_atoms: int,
    fill: float = 0.0,
) -> np.ndarray:
    matrix = np.asarray(matrix)
    out = np.full((n_atoms, n_atoms), fill, dtype=np.float32)
    if reactant_maps is not None and product_maps is not None:
        p_index = {int(m): i for i, m in enumerate(np.asarray(product_maps, dtype=np.int64).tolist()) if int(m) > 0}
        r_maps = np.asarray(reactant_maps, dtype=np.int64).tolist()[:n_atoms]
        used = False
        for i, mi in enumerate(r_maps):
            pi = p_index.get(int(mi))
            if pi is None or pi >= matrix.shape[0]:
                continue
            for j, mj in enumerate(r_maps):
                pj = p_index.get(int(mj))
                if pj is None or pj >= matrix.shape[1]:
                    continue
                out[i, j] = float(matrix[pi, pj])
                used = True
        if used:
            return out
    if matrix.shape[0] >= n_atoms and matrix.shape[1] >= n_atoms:
        out[:, :] = matrix[:n_atoms, :n_atoms].astype(np.float32)
    return out


def reaction_center_mask_from_features(features: dict[str, np.ndarray], n_atoms: int) -> np.ndarray:
    """Loss-only reaction-center proxy from reactant/product graph changes."""
    rc = np.zeros((n_atoms,), dtype=np.bool_)
    reactant_maps = np.asarray(features["atom_map"])[:n_atoms] if "atom_map" in features else None
    product_maps = np.asarray(features["product_atom_map"]) if "product_atom_map" in features else None
    if "R_bond_type_matrix" in features and "P_bond_type_matrix" in features:
        r_bond = np.asarray(features["R_bond_type_matrix"], dtype=np.float32)[:n_atoms, :n_atoms]
        p_bond = _align_product_matrix(features["P_bond_type_matrix"], reactant_maps, product_maps, n_atoms)
        changed = np.abs(r_bond - p_bond) > 1.0e-4
        np.fill_diagonal(changed, False)
        rc |= changed.any(axis=0) | changed.any(axis=1)
    if "formal_charge" in features and "product_formal_charge" in features:
        r_charge = np.asarray(features["formal_charge"], dtype=np.float32)[:n_atoms]
        p_charge = _align_product_vector(features["product_formal_charge"], reactant_maps, product_maps, n_atoms)
        rc |= np.isfinite(p_charge) & (np.abs(r_charge - p_charge) > 1.0e-4)
    return rc


@lru_cache(maxsize=4096)
def _load_extxyz_frames_with_meta(path_text: str) -> tuple[tuple[int, np.ndarray, str], ...]:
    path = Path(path_text)
    if not path.exists():
        return ()
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    frames: list[tuple[int, np.ndarray, str]] = []
    i = 0
    frame_idx = 0
    while i < len(lines):
        try:
            n_atoms = int(lines[i].strip())
        except ValueError:
            i += 1
            continue
        if i + 2 + n_atoms > len(lines):
            break
        comment = lines[i + 1]
        coords: list[list[float]] = []
        for line in lines[i + 2 : i + 2 + n_atoms]:
            parts = line.split()
            if len(parts) < 4:
                coords = []
                break
            try:
                coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
            except ValueError:
                coords = []
                break
        if coords:
            frames.append((frame_idx, np.asarray(coords, dtype=np.float32), comment))
        i += n_atoms + 2
        frame_idx += 1
    return tuple(frames)


def _load_extxyz_frames(path_text: str) -> tuple[np.ndarray, ...]:
    return tuple(frame for _, frame, _ in _load_extxyz_frames_with_meta(path_text))


def _extxyz_comment_energy(comment: str) -> float | None:
    match = _EXTXYZ_ENERGY_RE.search(str(comment or ""))
    if match is None:
        return None
    try:
        value = float(match.group(1))
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _select_path_center_position(
    frames: list[tuple[int, np.ndarray, str]],
    *,
    center_mode: str,
    require_energy: bool,
) -> int | None:
    if not frames:
        return None
    mode = str(center_mode or "middle").lower()
    if mode in {"energy_peak", "peak", "energy"}:
        positions = range(1, len(frames) - 1) if len(frames) > 2 else range(len(frames))
        scored: list[tuple[float, int]] = []
        for pos in positions:
            energy = _extxyz_comment_energy(frames[pos][2])
            if energy is not None:
                scored.append((energy, pos))
        if scored:
            return max(scored, key=lambda item: item[0])[1]
        if require_energy:
            return None
    return len(frames) // 2


def choose_ts_xyz(
    primary_xyz: np.ndarray,
    ts_npz: Any,
    ts_meta: dict[str, Any] | None,
    *,
    mode: str,
    path_neighbor_window: int,
    path_sample_prob: float,
    require_full_path_ok: bool,
    path_center_mode: str = "middle",
    path_energy_peak_require_comment: bool = False,
) -> tuple[np.ndarray, str]:
    """Choose the TS supervision target; current release usually has one target."""
    mode = str(mode or "primary").lower()
    candidates: list[tuple[np.ndarray, str]] = [(primary_xyz, "primary")]
    for key in ("ts_xyz_candidates", "ts_xyzs", "path_ts_xyz"):
        if key in ts_npz.files:
            arr = np.asarray(ts_npz[key], dtype=np.float32)
            if arr.ndim == 3 and arr.shape[1:] == primary_xyz.shape:
                candidates.extend((arr[i], f"{key}:{i}") for i in range(arr.shape[0]))
    if ts_meta is not None and mode in {"path_peak_neighbors", "mixed"}:
        full_path_ok = bool(ts_meta.get("full_path_ok", ts_meta.get("ts_full_path_ok", False)))
        path_file = ts_meta.get("path_file")
        if path_file and (full_path_ok or not require_full_path_ok):
            frames = [
                (idx, frame, comment)
                for idx, frame, comment in _load_extxyz_frames_with_meta(str(path_file))
                if frame.shape == primary_xyz.shape
            ]
            if frames:
                center = _select_path_center_position(
                    frames,
                    center_mode=path_center_mode,
                    require_energy=bool(path_energy_peak_require_comment),
                )
                if center is not None:
                    lo = max(0, center - int(path_neighbor_window))
                    hi = min(len(frames), center + int(path_neighbor_window) + 1)
                    center_idx = frames[center][0]
                    for i in range(lo, hi):
                        frame_idx, frame, _ = frames[i]
                        source = f"path_frame:{frame_idx}:center_{path_center_mode}:{center_idx}"
                        candidates.append((frame, source))
    if mode == "primary" or len(candidates) == 1:
        return primary_xyz.astype(np.float32), "primary"
    if mode == "mixed" and random.random() >= float(path_sample_prob):
        return primary_xyz.astype(np.float32), "primary"
    pool = candidates[1:] if mode in {"random_candidate", "path_peak_neighbors"} and len(candidates) > 1 else candidates
    xyz, source = random.choice(pool)
    return xyz.astype(np.float32), source


class Q15Stage1Dataset(Dataset):
    def __init__(
        self,
        work_units: str | Path,
        unimol_output_dir: str | Path,
        ts_feature_dir: str | Path,
        enzyme_feature_dir: str | Path,
        molecule_feature_dir: str | Path | None = None,
        graph_feature_dir: str | Path | None = None,
        packed_feature_lmdb: str | Path | None = None,
        enzyme_feature_require_precomputed: bool = False,
        enzyme_feature_required_global_keys: list[str] | tuple[str, ...] | None = None,
        max_atoms: int = 96,
        max_pocket_residues: int = 256,
        max_records: int | None = None,
        require_engineering_ok: bool = True,
        distance_scale: float = 10.0,
        max_ts_distance: float | None = 40.0,
        sort_by_atoms: bool = False,
        ts_sample_mode: str = "primary",
        ts_path_neighbor_window: int = 1,
        ts_path_sample_prob: float = 0.0,
        ts_path_require_full_path_ok: bool = False,
        ts_path_center_mode: str = "middle",
        ts_path_energy_peak_require_comment: bool = False,
        exclude_validation_tiers: list[str] | tuple[str, ...] | None = None,
        allowed_validation_tiers: list[str] | tuple[str, ...] | None = None,
        tier_loss_weights: dict[str, float] | None = None,
        ts_geometry_quality_weights: dict[str, float] | None = None,
        weak_copy_rmse_min_A: float | None = None,
        weak_copy_rmse_low_weight: float = 1.0,
        weak_copy_rmse_max_A: float | None = None,
        weak_copy_rmse_high_weight: float = 1.0,
        include_product_distance: bool = True,
        include_product_bonds: bool = False,
        residual_target_scale_A: float | None = None,
        record_cache_path: str | Path | None = None,
        record_cache_trust_existing: bool = False,
        write_record_cache: bool = False,
        ts_guidance_cache_dir: str | Path | None = None,
        ts_guidance_cache_key: str = "D_hat_TS",
        ts_guidance_cache_required: bool = False,
        ts_guidance_cache_defer_required_check_to_getitem: bool = False,
        ts_candidate_cache_dir: str | Path | None = None,
        ts_candidate_cache_key: str = "D_hat_TS",
        ts_candidate_cache_required: bool = False,
        ts_candidate_cache_pair_keyed: bool = True,
        use_all_mapped_smiles_for_product: bool = False,
        allow_ts_missing_product_samples: bool = False,
        product_smiles_source: str = "mapped",
        product_only_include_tiers: list[str] | tuple[str, ...] | None = None,
        product_only_exclude_tiers: list[str] | tuple[str, ...] | None = None,
        product_parse_mapped_smiles_on_the_fly: bool = False,
        product_require_molecule_features: bool = True,
        product_require_unimol_atom_order_match: bool = False,
        require_molecule_reactant_xyz: bool = False,
        product_smiles_canonical_cache_path: str | Path | None = None,
        product_smiles_canonical_cache_required: bool = False,
        align_unimol_to_molecule_atom_map: bool = False,
        strict_unimol_atom_map_alignment: bool = True,
        include_product_fields: bool = True,
        molformer_reactant_matrix_path: str | Path | None = None,
        molformer_reactant_valid_path: str | Path | None = None,
        esm2_3b_enzyme_matrix_path: str | Path | None = None,
        esm2_3b_enzyme_ekeys_path: str | Path | None = None,
        morgan_reactant_matrix_path: str | Path | None = None,
        morgan_reactant_valid_path: str | Path | None = None,
        corrector_path_manifest: str | Path | None = None,
        corrector_path_manifest_sha256: str | None = None,
        corrector_path_cache_required: bool = False,
    ) -> None:
        self.work_units = Path(work_units)
        self.ts_feature_dir = Path(ts_feature_dir)
        self.molecule_feature_dir = Path(molecule_feature_dir) if molecule_feature_dir else None
        self.packed_feature_lmdb = Path(packed_feature_lmdb) if packed_feature_lmdb else None
        self.distance_scale = float(distance_scale)
        self.max_ts_distance = max_ts_distance
        self.ts_sample_mode = str(ts_sample_mode)
        self.ts_path_neighbor_window = int(ts_path_neighbor_window)
        self.ts_path_sample_prob = float(ts_path_sample_prob)
        self.ts_path_require_full_path_ok = bool(ts_path_require_full_path_ok)
        self.ts_path_center_mode = str(ts_path_center_mode or "middle")
        self.ts_path_energy_peak_require_comment = bool(ts_path_energy_peak_require_comment)
        self.exclude_validation_tiers = {_normalize_tier(x) for x in (exclude_validation_tiers or [])}
        self.allowed_validation_tiers = {_normalize_tier(x) for x in (allowed_validation_tiers or [])}
        self.tier_loss_weights = {_normalize_tier(k): float(v) for k, v in (tier_loss_weights or {}).items()}
        default_geometry_quality_weights = {
            "validation_passed": 1.0,
            "single_peak_selected_local_max": 1.0,
            "engineering_only_weak": 0.3,
        }
        supplied_geometry_quality_weights = dict(
            ts_geometry_quality_weights or default_geometry_quality_weights
        )
        missing_geometry_quality_weights = sorted(
            set(default_geometry_quality_weights) - set(supplied_geometry_quality_weights)
        )
        if missing_geometry_quality_weights:
            raise ValueError(
                "ts_geometry_quality_weights is missing required categories: "
                f"{missing_geometry_quality_weights}"
            )
        self.ts_geometry_quality_weights = {
            key: float(supplied_geometry_quality_weights[key])
            for key in default_geometry_quality_weights
        }
        self.weak_copy_rmse_min_A = None if weak_copy_rmse_min_A is None else float(weak_copy_rmse_min_A)
        self.weak_copy_rmse_low_weight = float(weak_copy_rmse_low_weight)
        self.weak_copy_rmse_max_A = None if weak_copy_rmse_max_A is None else float(weak_copy_rmse_max_A)
        self.weak_copy_rmse_high_weight = float(weak_copy_rmse_high_weight)
        self.include_product_distance = bool(include_product_distance)
        self.include_product_bonds = bool(include_product_bonds)
        self.residual_target_scale_A = None if residual_target_scale_A is None else float(residual_target_scale_A)
        self.corrector_path_cache_required = bool(corrector_path_cache_required)
        self.corrector_path_cache = (
            VerifiedPathCache(
                corrector_path_manifest,
                expected_sha256=corrector_path_manifest_sha256,
                require_cache_files=self.corrector_path_cache_required,
                require_expected_sha256=self.corrector_path_cache_required,
            )
            if corrector_path_manifest
            else None
        )
        if self.corrector_path_cache_required and self.corrector_path_cache is None:
            raise ValueError(
                "corrector_path_cache_required=true requires corrector_path_manifest"
            )
        if self.corrector_path_cache is not None and self.residual_target_scale_A is None:
            raise ValueError(
                "corrector path supervision requires residual_target_scale_A"
            )
        self.ts_guidance_cache_dir = Path(ts_guidance_cache_dir) if ts_guidance_cache_dir else None
        self.ts_guidance_cache_key = str(ts_guidance_cache_key or "D_hat_TS")
        self.ts_guidance_cache_required = bool(ts_guidance_cache_required)
        self.ts_guidance_cache_defer_required_check_to_getitem = bool(
            ts_guidance_cache_defer_required_check_to_getitem
        )
        self.ts_candidate_cache_dir = Path(ts_candidate_cache_dir) if ts_candidate_cache_dir else None
        self.ts_candidate_cache_key = str(ts_candidate_cache_key or "D_hat_TS")
        self.ts_candidate_cache_required = bool(ts_candidate_cache_required)
        self.ts_candidate_cache_pair_keyed = bool(ts_candidate_cache_pair_keyed)
        self.use_all_mapped_smiles_for_product = bool(use_all_mapped_smiles_for_product)
        self.allow_ts_missing_product_samples = bool(allow_ts_missing_product_samples)
        self.product_smiles_source = str(product_smiles_source or "mapped")
        self.product_only_include_tiers = (
            None if product_only_include_tiers is None else {_normalize_tier(x) for x in product_only_include_tiers}
        )
        self.product_only_exclude_tiers = (
            None if product_only_exclude_tiers is None else {_normalize_tier(x) for x in product_only_exclude_tiers}
        )
        self.product_parse_mapped_smiles_on_the_fly = bool(product_parse_mapped_smiles_on_the_fly)
        self.product_require_molecule_features = bool(product_require_molecule_features)
        self.product_require_unimol_atom_order_match = bool(product_require_unimol_atom_order_match)
        self.require_molecule_reactant_xyz = bool(require_molecule_reactant_xyz)
        self.align_unimol_to_molecule_atom_map = bool(align_unimol_to_molecule_atom_map)
        self.strict_unimol_atom_map_alignment = bool(strict_unimol_atom_map_alignment)
        self.include_product_fields = bool(include_product_fields)
        self.product_smiles_canonical_cache_path = (
            Path(product_smiles_canonical_cache_path) if product_smiles_canonical_cache_path else None
        )
        self.product_smiles_canonical_cache_required = bool(product_smiles_canonical_cache_required)
        if not self.include_product_fields and self.product_smiles_canonical_cache_required:
            raise ValueError(
                "include_product_fields=false is incompatible with product_smiles_canonical_cache_required=true"
            )
        if self.product_smiles_canonical_cache_required and self.product_smiles_canonical_cache_path is None:
            raise ValueError(
                "product_smiles_canonical_cache_required=true requires product_smiles_canonical_cache_path"
            )
        self.product_smiles_canonical_cache: dict[
            int,
            tuple[str, str, tuple[tuple[int, ...], ...]],
        ] = {}
        if self.include_product_fields and self.product_smiles_canonical_cache_path is not None:
            if not self.product_smiles_canonical_cache_path.is_file():
                raise FileNotFoundError(
                    f"missing Product SMILES canonical cache: {self.product_smiles_canonical_cache_path}"
                )
            with self.product_smiles_canonical_cache_path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    entry = json.loads(line)
                    work_id = int(entry["work_id"])
                    if work_id in self.product_smiles_canonical_cache:
                        raise ValueError(
                            f"duplicate work_id={work_id} in Product SMILES canonical cache "
                            f"at line={line_number}"
                        )
                    target = str(entry.get("product_smiles_target", "") or "")
                    source = str(entry.get("reactant_smiles_source", "") or "")
                    raw_groups = entry.get("reactant_smiles_token_atom_maps")
                    if not target or not source or not isinstance(raw_groups, list):
                        raise ValueError(
                            f"invalid Product SMILES canonical cache entry work_id={work_id} line={line_number}"
                        )
                    groups = tuple(tuple(int(atom_map) for atom_map in group) for group in raw_groups)
                    self.product_smiles_canonical_cache[work_id] = (target, source, groups)
        self.enzyme_feature_require_precomputed = bool(enzyme_feature_require_precomputed)
        self.enzyme_feature_required_global_keys = tuple(
            str(key) for key in (enzyme_feature_required_global_keys or ())
        )
        self.reactant_encoder = FrozenReactantUniMolEncoder(
            FrozenReactantConfig(
                unimol_output_dir=Path(unimol_output_dir),
                graph_feature_dir=Path(graph_feature_dir) if graph_feature_dir else None,
                molecule_feature_dir=Path(molecule_feature_dir) if molecule_feature_dir else None,
                packed_feature_lmdb=self.packed_feature_lmdb,
                require_molecule_reactant_xyz=self.require_molecule_reactant_xyz,
                align_unimol_to_molecule_atom_map=self.align_unimol_to_molecule_atom_map,
                strict_unimol_atom_map_alignment=self.strict_unimol_atom_map_alignment,
                include_product_fields=self.include_product_fields,
            )
        )
        self.enzyme_encoder = FrozenEnzymePocketEncoder(
            FrozenEnzymeConfig(
                enzyme_feature_dir=Path(enzyme_feature_dir),
                max_pocket_residues=max_pocket_residues,
                packed_feature_lmdb=self.packed_feature_lmdb,
                require_precomputed=self.enzyme_feature_require_precomputed,
                required_global_rep_keys=self.enzyme_feature_required_global_keys,
            )
        )
        dual_global_paths = (
            molformer_reactant_matrix_path,
            molformer_reactant_valid_path,
            esm2_3b_enzyme_matrix_path,
            esm2_3b_enzyme_ekeys_path,
        )
        if any(path is not None for path in dual_global_paths) and not all(
            path is not None for path in dual_global_paths
        ):
            raise ValueError(
                "MolFormer/ESM2-3B dual-global inputs require all four cache paths"
            )
        self.molformer_reactant_table = None
        self.esm2_3b_enzyme_table = None
        if all(path is not None for path in dual_global_paths):
            self.molformer_reactant_table = ReactantFeatureTable(
                matrix_path=molformer_reactant_matrix_path,
                valid_path=molformer_reactant_valid_path,
            )
            self.esm2_3b_enzyme_table = EnzymeFeatureTable(
                matrix_path=esm2_3b_enzyme_matrix_path,
                ekeys_path=esm2_3b_enzyme_ekeys_path,
            )
            if self.molformer_reactant_table.feature_dim != 768:
                raise ValueError(
                    "MolFormer reactant cache must have feature dimension 768"
                )
            if self.esm2_3b_enzyme_table.feature_dim != 2560:
                raise ValueError(
                    "ESM2-t36-3B enzyme cache must have feature dimension 2560"
                )
        morgan_paths = (
            morgan_reactant_matrix_path,
            morgan_reactant_valid_path,
        )
        if any(path is not None for path in morgan_paths) and not all(
            path is not None for path in morgan_paths
        ):
            raise ValueError(
                "Morgan reactant input requires both matrix and valid-mask paths"
            )
        self.morgan_reactant_table = None
        if all(path is not None for path in morgan_paths):
            self.morgan_reactant_table = ReactantFeatureTable(
                matrix_path=morgan_reactant_matrix_path,
                valid_path=morgan_reactant_valid_path,
            )
            if self.morgan_reactant_table.feature_dim != 2048:
                raise ValueError(
                    "Morgan chiral r=2 reactant cache must have feature dimension 2048"
                )
        self.records: list[dict[str, Any]] = []
        cache_path = Path(record_cache_path) if record_cache_path else None
        all_product_mode = (
            self.include_product_fields
            and self.use_all_mapped_smiles_for_product
            and self.include_product_bonds
        )
        cache_meta_path = cache_path.with_suffix(cache_path.suffix + ".meta.json") if cache_path is not None else None
        expected_cache_meta = {
            "record_cache_schema_version": 2,
            "work_units": str(self.work_units),
            "unimol_output_dir": str(Path(unimol_output_dir)),
            "graph_feature_dir": str(Path(graph_feature_dir)) if graph_feature_dir else None,
            "ts_feature_dir": str(self.ts_feature_dir),
            "enzyme_feature_dir": str(Path(enzyme_feature_dir)),
            "enzyme_feature_require_precomputed": bool(self.enzyme_feature_require_precomputed),
            "enzyme_feature_required_global_keys": list(
                self.enzyme_feature_required_global_keys
            ),
            "molecule_feature_dir": str(self.molecule_feature_dir) if self.molecule_feature_dir is not None else None,
            "molecule_feature_dir_mtime_ns": (
                int(self.molecule_feature_dir.stat().st_mtime_ns)
                if self.molecule_feature_dir is not None and self.molecule_feature_dir.exists()
                else None
            ),
            "max_atoms": int(max_atoms),
            "max_records": int(max_records),
            "max_pocket_residues": int(max_pocket_residues),
            "require_engineering_ok": bool(require_engineering_ok),
            "ts_sample_mode": str(self.ts_sample_mode),
            "ts_path_neighbor_window": int(self.ts_path_neighbor_window),
            "ts_path_sample_prob": float(self.ts_path_sample_prob),
            "ts_path_require_full_path_ok": bool(self.ts_path_require_full_path_ok),
            "ts_path_center_mode": str(self.ts_path_center_mode),
            "ts_path_energy_peak_require_comment": bool(self.ts_path_energy_peak_require_comment),
            "include_product_distance": bool(include_product_distance),
            "include_product_bonds": bool(self.include_product_bonds),
            "use_all_mapped_smiles_for_product": bool(self.use_all_mapped_smiles_for_product),
            "allow_ts_missing_product_samples": bool(self.allow_ts_missing_product_samples),
            "product_smiles_source": str(self.product_smiles_source),
            "product_only_include_tiers": sorted(self.product_only_include_tiers) if self.product_only_include_tiers is not None else None,
            "product_only_exclude_tiers": sorted(self.product_only_exclude_tiers) if self.product_only_exclude_tiers is not None else None,
            "product_parse_mapped_smiles_on_the_fly": bool(self.product_parse_mapped_smiles_on_the_fly),
            "product_require_molecule_features": bool(self.product_require_molecule_features),
            "product_require_unimol_atom_order_match": bool(self.product_require_unimol_atom_order_match),
            "require_molecule_reactant_xyz": bool(self.require_molecule_reactant_xyz),
            "align_unimol_to_molecule_atom_map": bool(self.align_unimol_to_molecule_atom_map),
            "strict_unimol_atom_map_alignment": bool(self.strict_unimol_atom_map_alignment),
            "include_product_fields": bool(self.include_product_fields),
            "product_smiles_canonical_cache_path": (
                str(self.product_smiles_canonical_cache_path)
                if self.product_smiles_canonical_cache_path is not None
                else None
            ),
            "product_smiles_canonical_cache_required": bool(self.product_smiles_canonical_cache_required),
            "ts_guidance_cache_dir": str(self.ts_guidance_cache_dir) if self.ts_guidance_cache_dir is not None else None,
            "ts_guidance_cache_key": str(self.ts_guidance_cache_key),
            "ts_guidance_cache_required": bool(self.ts_guidance_cache_required),
            "ts_guidance_cache_defer_required_check_to_getitem": bool(
                self.ts_guidance_cache_defer_required_check_to_getitem
            ),
            "ts_candidate_cache_dir": str(self.ts_candidate_cache_dir) if self.ts_candidate_cache_dir is not None else None,
            "ts_candidate_cache_key": str(self.ts_candidate_cache_key),
            "ts_candidate_cache_required": bool(self.ts_candidate_cache_required),
            "ts_candidate_cache_pair_keyed": bool(self.ts_candidate_cache_pair_keyed),
        }
        cache_is_valid = bool(cache_path is not None and cache_path.exists())
        if cache_is_valid:
            if bool(record_cache_trust_existing):
                cache_is_valid = True
            else:
                try:
                    cache_meta = json.loads(cache_meta_path.read_text(encoding="utf-8")) if cache_meta_path is not None else {}
                except Exception:
                    cache_meta = {}
                cache_is_valid = cache_meta == expected_cache_meta
        if cache_path is not None and cache_path.exists() and cache_is_valid:
            with cache_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    self.records.append(json.loads(line))
                    if max_records and len(self.records) >= max_records:
                        break
            if (
                self.ts_guidance_cache_required
                and self.ts_guidance_cache_dir is not None
                and not self.ts_guidance_cache_defer_required_check_to_getitem
            ):
                self.records = [
                    row for row in self.records if self._ts_guidance_cache_path(int(row["work_id"])).exists()
                ]
            if self.ts_candidate_cache_required and self.ts_candidate_cache_dir is not None:
                self.records = [
                    row
                    for row in self.records
                    if self._ts_candidate_cache_path(int(row["work_id"]), str(row.get("ekey", ""))).exists()
                ]
            return
        enzyme_feature_ok_cache: dict[str, bool] = {}
        with self.work_units.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                all_product_mode = (
                    self.include_product_fields
                    and self.use_all_mapped_smiles_for_product
                    and self.include_product_bonds
                )
                if require_engineering_ok and not (
                    all_product_mode and self.allow_ts_missing_product_samples
                ) and not bool(row.get("ts_engineering_ok")):
                    continue
                tier = _normalize_tier(row.get("ts_validation_tier", row.get("validation_tier")))
                allowed_tiers = (
                    self.product_only_include_tiers
                    if all_product_mode and self.product_only_include_tiers is not None
                    else self.allowed_validation_tiers
                )
                excluded_tiers = (
                    self.product_only_exclude_tiers
                    if all_product_mode and self.product_only_exclude_tiers is not None
                    else self.exclude_validation_tiers
                )
                if allowed_tiers and tier not in allowed_tiers:
                    continue
                if tier in excluded_tiers:
                    continue
                work_id = int(row["work_id"])
                ekey = str(row.get("ekey") or "")
                if not ekey:
                    continue
                unimol_path = Path(unimol_output_dir) / f"{work_id}.npz"
                ts_path = self.ts_feature_dir / f"{work_id}.npz"
                mol_path = self.molecule_feature_dir / f"{work_id}.npz" if self.molecule_feature_dir is not None else None
                has_unimol_feature = unimol_path.exists() or self._packed_feature_exists("unimol", work_id)
                if not has_unimol_feature:
                    continue
                has_ts_feature = ts_path.exists()
                if not has_ts_feature and not (all_product_mode and self.allow_ts_missing_product_samples):
                    continue
                enzyme_path = Path(enzyme_feature_dir) / f"{ekey}.npz"
                if ekey not in enzyme_feature_ok_cache:
                    enzyme_feature_ok_cache[ekey] = self._enzyme_feature_is_usable(
                        enzyme_path,
                        ekey=ekey,
                        require_precomputed=self.enzyme_feature_require_precomputed,
                    )
                if not enzyme_feature_ok_cache[ekey]:
                    continue
                has_product_feature = bool(
                    mol_path is not None
                    and (mol_path.exists() or self._packed_feature_exists("molecule", work_id))
                )
                if all_product_mode:
                    can_parse_product = self.product_parse_mapped_smiles_on_the_fly and bool(row.get(self.product_smiles_source))
                    if self.product_require_molecule_features and not has_product_feature and not can_parse_product:
                        continue
                    if (
                        self.product_require_unimol_atom_order_match
                        and has_product_feature
                        and mol_path is not None
                        and not self._unimol_molecule_atom_order_match(unimol_path, mol_path, work_id=work_id)
                    ):
                        continue
                if self.ts_guidance_cache_required and self.ts_guidance_cache_dir is not None:
                    if not self._ts_guidance_cache_path(work_id).exists():
                        continue
                if self.ts_candidate_cache_required and self.ts_candidate_cache_dir is not None:
                    if not self._ts_candidate_cache_path(work_id, ekey).exists():
                        continue
                try:
                    if has_ts_feature:
                        ts_z = np.load(ts_path, allow_pickle=False)
                        n_atoms = int(np.asarray(ts_z["ts_xyz"]).shape[0])
                    elif has_product_feature and mol_path is not None:
                        mol_z = self._load_npz_mapping("molecule", work_id, mol_path)
                        if mol_z is None:
                            raise FileNotFoundError(f"missing molecule feature for work_id={work_id}: {mol_path}")
                        try:
                            n_atoms = int(np.asarray(mol_z["reactant_map_nums"]).shape[0])
                        finally:
                            self._close_npz_mapping(mol_z)
                    else:
                        uni_z = self._load_npz_mapping("unimol", work_id, unimol_path)
                        if uni_z is None:
                            raise FileNotFoundError(f"missing UniMol feature for work_id={work_id}: {unimol_path}")
                        try:
                            if "n_atoms_model" in uni_z:
                                n_atoms = int(np.asarray(uni_z["n_atoms_model"]).reshape(-1)[0])
                            else:
                                n_atoms = int(np.asarray(uni_z["atomic_reprs"]).shape[0])
                        finally:
                            self._close_npz_mapping(uni_z)
                except Exception:
                    continue
                if n_atoms <= 1 or n_atoms > max_atoms:
                    continue
                row["_q15_n_atoms"] = n_atoms
                row["_q15_has_ts"] = bool(has_ts_feature)
                row["_q15_has_product_bond"] = bool(has_product_feature or self.product_parse_mapped_smiles_on_the_fly)
                self.records.append(row)
                if max_records and len(self.records) >= max_records:
                    break
        if sort_by_atoms:
            self.records.sort(key=lambda item: (int(item.get("_q15_n_atoms") or 0), int(item.get("work_id") or 0)))
        if cache_path is not None and write_record_cache:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
            with tmp_path.open("w", encoding="utf-8") as handle:
                for row in self.records:
                    handle.write(json.dumps(row, sort_keys=True) + "\n")
            tmp_path.replace(cache_path)
            if cache_meta_path is not None:
                cache_meta_path.write_text(
                    json.dumps(expected_cache_meta, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )

    def __len__(self) -> int:
        return len(self.records)

    def _ts_guidance_cache_path(self, work_id: int) -> Path:
        if self.ts_guidance_cache_dir is None:
            raise RuntimeError("ts_guidance_cache_dir is not configured")
        return self.ts_guidance_cache_dir / f"{int(work_id)}.npz"

    def _ts_candidate_cache_path(self, work_id: int, ekey: str | None = None) -> Path:
        if self.ts_candidate_cache_dir is None:
            raise RuntimeError("ts_candidate_cache_dir is not configured")
        if self.ts_candidate_cache_pair_keyed:
            return self.ts_candidate_cache_dir / f"{int(work_id)}__{_safe_cache_component(ekey)}.npz"
        return self.ts_candidate_cache_dir / f"{int(work_id)}.npz"

    def attach_ts_candidate_cache(
        self,
        sample: dict[str, Any],
        *,
        work_id: int | None = None,
        ekey: str | None = None,
    ) -> None:
        """Attach frozen rollout candidate features for the current reactant/enzyme pair."""
        if self.ts_candidate_cache_dir is None:
            return
        wid = int(sample.get("work_id", work_id if work_id is not None else -1))
        enzyme_key = str(sample.get("ekey", ekey if ekey is not None else ""))
        cache_path = self._ts_candidate_cache_path(wid, enzyme_key)
        if cache_path.exists():
            d_candidate, scalars = _load_ts_candidate_cache(
                cache_path,
                key=self.ts_candidate_cache_key,
                distance_scale=self.distance_scale,
                max_ts_distance=self.max_ts_distance,
            )
            n = int(np.asarray(sample["D_R"]).shape[0])
            sample["ts_candidate_D_hat"] = d_candidate[:n, :n].astype(np.float32)
            sample["ts_candidate_scalar_features"] = scalars.astype(np.float32)
            sample["has_ts_candidate"] = True
        elif self.ts_candidate_cache_required:
            raise FileNotFoundError(
                f"missing TS candidate cache for work_id={wid} ekey={enzyme_key}: {cache_path}"
            )

    def _packed_feature_exists(self, namespace: str, item_id: int | str) -> bool:
        store = self.reactant_encoder.packed_store or self.enzyme_encoder.packed_store
        return bool(store is not None and store.exists(namespace, item_id))

    def _load_npz_mapping(self, namespace: str, item_id: int | str, path: Path) -> Any | None:
        if path.exists():
            return np.load(path, allow_pickle=False)
        store = self.reactant_encoder.packed_store or self.enzyme_encoder.packed_store
        if store is None:
            return None
        return store.load_npz(namespace, item_id)

    @staticmethod
    def _close_npz_mapping(z: Any) -> None:
        close = getattr(z, "close", None)
        if callable(close):
            close()

    def _enzyme_feature_is_usable(self, path: Path, *, ekey: str, require_precomputed: bool) -> bool:
        if path.exists():
            return self._enzyme_feature_file_is_usable(path, require_precomputed=require_precomputed)
        z = self._load_npz_mapping("enzyme", ekey, path)
        if z is None:
            return False
        try:
            return self._enzyme_feature_npz_is_usable(z, require_precomputed=require_precomputed)
        finally:
            self._close_npz_mapping(z)

    @staticmethod
    def _enzyme_feature_file_is_usable(path: Path, *, require_precomputed: bool) -> bool:
        if not path.exists():
            return False
        z = None
        try:
            z = np.load(path, allow_pickle=False)
            return Q15Stage1Dataset._enzyme_feature_npz_is_usable(z, require_precomputed=require_precomputed)
        except Exception:
            return False
        finally:
            if z is not None:
                Q15Stage1Dataset._close_npz_mapping(z)

    @staticmethod
    def _enzyme_feature_npz_is_usable(z: Any, *, require_precomputed: bool) -> bool:
        if not require_precomputed:
            return True
        try:
            if "E_res_rep" not in z.files and "residue_reprs" not in z.files:
                return False
            if "E_pair_rep" not in z.files or "E_coords" not in z.files:
                return False
            rep_key = "E_res_rep" if "E_res_rep" in z.files else "residue_reprs"
            n_res = int(np.asarray(z[rep_key]).shape[0])
            e_pair = np.asarray(z["E_pair_rep"])
            e_coords = np.asarray(z["E_coords"])
            return bool(
                n_res > 0
                and e_pair.ndim in {2, 3}
                and e_pair.shape[0] == n_res
                and e_pair.shape[1] == n_res
                and e_coords.ndim == 2
                and e_coords.shape[0] == n_res
                and e_coords.shape[1] == 3
            )
        except Exception:
            return False

    def _unimol_molecule_atom_order_match(self, unimol_path: Path, molecule_path: Path, *, work_id: int) -> bool:
        uni_z = None
        mol_z = None
        try:
            uni_z = self._load_npz_mapping("unimol", work_id, unimol_path)
            mol_z = self._load_npz_mapping("molecule", work_id, molecule_path)
            if uni_z is None or mol_z is None:
                return False
            symbol_key = "atomic_symbol" if "atomic_symbol" in uni_z.files else "atomic_symbol_token"
            if symbol_key not in uni_z.files or "reactant_atom_nums" not in mol_z.files:
                return False
            uni_atoms = np.asarray(uni_z[symbol_key], dtype=np.int64)
            mol_atoms = np.asarray(mol_z["reactant_atom_nums"], dtype=np.int64)
            if "reactant_map_nums" in mol_z.files and "reactant_smiles" in uni_z.files:
                uni_maps = mapped_smiles_atom_map_order(uni_z["reactant_smiles"])
                mol_maps = np.asarray(mol_z["reactant_map_nums"], dtype=np.int64)
                if uni_maps.size and not (uni_maps.shape == mol_maps.shape and np.array_equal(uni_maps, mol_maps)):
                    return False
        except Exception:
            return False
        finally:
            if uni_z is not None:
                self._close_npz_mapping(uni_z)
            if mol_z is not None:
                self._close_npz_mapping(mol_z)
        return bool(uni_atoms.shape == mol_atoms.shape and np.array_equal(uni_atoms, mol_atoms))

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.records[idx]
        work_id = int(row["work_id"])
        ekey = str(row["ekey"])
        r = self.reactant_encoder.load_cached(work_id)
        e = self.enzyme_encoder.load_cached(ekey)
        ts_path = self.ts_feature_dir / f"{work_id}.npz"
        has_ts = bool(ts_path.exists())
        ts_meta = None
        if has_ts:
            ts_z = np.load(ts_path, allow_pickle=False)
            ts_json_path = self.ts_feature_dir / f"{work_id}.json"
            if ts_json_path.exists():
                try:
                    ts_meta = json.loads(ts_json_path.read_text(encoding="utf-8"))
                except Exception:
                    ts_meta = None
            ts_xyz, ts_source = choose_ts_xyz(
                np.asarray(ts_z["ts_xyz"], dtype=np.float32),
                ts_z,
                ts_meta,
                mode=self.ts_sample_mode,
                path_neighbor_window=self.ts_path_neighbor_window,
                path_sample_prob=self.ts_path_sample_prob,
                require_full_path_ok=self.ts_path_require_full_path_ok,
                path_center_mode=self.ts_path_center_mode,
                path_energy_peak_require_comment=self.ts_path_energy_peak_require_comment,
            )
            n = int(ts_xyz.shape[0])
        else:
            if not (self.use_all_mapped_smiles_for_product and self.allow_ts_missing_product_samples):
                raise FileNotFoundError(f"missing TS feature for work_id={work_id}: {ts_path}")
            n = int(np.asarray(r["R_atom_rep"]).shape[0])
            ts_xyz = np.full((n, 3), np.nan, dtype=np.float32)
            ts_source = "missing_ts"
        has_valid_ts_geometry = bool(
            has_ts
            and ts_xyz.ndim == 2
            and ts_xyz.shape == (n, 3)
            and np.isfinite(ts_xyz).all()
        )
        r_atom = np.asarray(r["R_atom_rep"], dtype=np.float32)[:n]
        r_pair = np.asarray(r["R_pair_rep"], dtype=np.float32)[:n, :n]
        r_mask = np.ones(n, dtype=np.bool_)
        r_global = np.asarray(r["R_global_rep"], dtype=np.float32).reshape(-1)
        if "R_xyz" in r:
            r_xyz = np.asarray(r["R_xyz"], dtype=np.float32)[:n]
        else:
            r_xyz = np.full((n, 3), np.nan, dtype=np.float32)
        p_xyz = None
        product_features = dict(r)
        product_feature_source = (
            "molecule_features"
            if self.include_product_fields and "P_bond_type_matrix" in product_features
            else ""
        )
        if (
            self.include_product_fields
            and self.include_product_bonds
            and "P_bond_type_matrix" not in product_features
            and self.product_parse_mapped_smiles_on_the_fly
        ):
            from zympro.training.mapped_smiles_features import mapped_reaction_to_molecule_features

            parsed = mapped_reaction_to_molecule_features(str(row.get(self.product_smiles_source) or ""))
            product_features.update(
                {
                    "atomic_number": parsed["reactant_atom_nums"],
                    "atom_map": parsed["reactant_map_nums"],
                    "formal_charge": parsed["reactant_formal_charges"],
                    "gasteiger_charge": parsed["reactant_gasteiger_charges"],
                    "R_bond_type_matrix": parsed["reactant_bond_type_matrix"],
                    "R_shortest_path_matrix": parsed["reactant_shortest_path_matrix"],
                    "product_atom_map": parsed["product_map_nums"],
                    "product_formal_charge": parsed["product_formal_charges"],
                    "P_bond_type_matrix": parsed["product_bond_type_matrix"],
                    "P_shortest_path_matrix": parsed["product_shortest_path_matrix"],
                }
            )
            product_feature_source = "mapped_smiles"
        reactant_maps = np.asarray(product_features["atom_map"])[:n] if "atom_map" in product_features else None
        product_maps = np.asarray(product_features["product_atom_map"]) if "product_atom_map" in product_features else None
        if self.include_product_fields and self.include_product_distance and "P_xyz" in r:
            p_xyz = _align_product_coords(np.asarray(r["P_xyz"], dtype=np.float32), reactant_maps, product_maps, n)
        p_bond = None
        p_charge = None
        if self.include_product_fields and self.include_product_bonds and "P_bond_type_matrix" in product_features:
            p_bond = _align_product_matrix(
                np.asarray(product_features["P_bond_type_matrix"], dtype=np.float32),
                reactant_maps,
                product_maps,
                n,
                fill=0.0,
            )
            if "product_formal_charge" in product_features:
                p_charge = _align_product_vector(
                    np.asarray(product_features["product_formal_charge"], dtype=np.float32),
                    reactant_maps,
                    product_maps,
                    n,
                    fill=0.0,
                )
        mapped_reaction_smiles = ""
        reactants_mapped = ""
        reagents_mapped = ""
        products_mapped = ""
        if self.include_product_fields:
            mapped_reaction_smiles = str(row.get(self.product_smiles_source) or "")
            if ">>" in mapped_reaction_smiles:
                reactants_mapped, products_mapped = mapped_reaction_smiles.split(">>", 1)
            elif mapped_reaction_smiles.count(">") == 2:
                parts = mapped_reaction_smiles.split(">")
                reactants_mapped, reagents_mapped, products_mapped = parts[0], parts[1], parts[2]
        e_res = np.asarray(e["E_res_rep"], dtype=np.float32)
        e_pair = np.asarray(e["E_pair_rep"], dtype=np.float32)
        e_mask = np.asarray(e["E_pocket_mask"], dtype=np.bool_)
        e_global = np.asarray(e["E_global_rep"], dtype=np.float32).reshape(-1)
        e_coords = np.asarray(e.get("E_coords", np.zeros((e_res.shape[0], 3), dtype=np.float32)), dtype=np.float32)[: e_res.shape[0]]
        d_r = pairwise_distance(r_xyz, fallback_n=n) / self.distance_scale
        if has_valid_ts_geometry:
            d_ts = pairwise_distance(ts_xyz, fallback_n=n)
            if self.max_ts_distance is not None:
                d_ts = np.clip(d_ts, 0.0, float(self.max_ts_distance))
            d_ts = d_ts / self.distance_scale
        else:
            d_ts = d_r.copy()
        d_p = pairwise_distance(p_xyz, fallback_n=n) / self.distance_scale if p_xyz is not None else None
        d_re = cross_distance(r_xyz, e_coords) / self.distance_scale
        ts_metadata = ts_meta or {}
        tier = _normalize_tier(
            ts_metadata.get(
                "validation_tier",
                ts_metadata.get(
                    "ts_validation_tier",
                    row.get("ts_validation_tier", row.get("validation_tier")),
                ),
            )
        )
        validation_passed = bool(ts_metadata.get("validation_passed", row.get("validation_passed", False)))
        energy_single_peak = bool(ts_metadata.get("energy_single_peak", row.get("energy_single_peak", False)))
        selected_is_local_max = bool(
            ts_metadata.get("selected_is_local_max", row.get("selected_is_local_max", False))
        )
        if validation_passed:
            rmcd_geometry_quality_weight = 1.0
            ts_geometry_quality_category = "validation_passed"
        elif energy_single_peak and selected_is_local_max:
            rmcd_geometry_quality_weight = 0.5
            ts_geometry_quality_category = "single_peak_selected_local_max"
        else:
            rmcd_geometry_quality_weight = 0.1
            ts_geometry_quality_category = "engineering_only_weak"
        ts_geometry_quality_weight = self.ts_geometry_quality_weights[
            ts_geometry_quality_category
        ]
        tier_weight = float(self.tier_loss_weights.get(tier, self.tier_loss_weights.get("*", 1.0)))
        offdiag = ~np.eye(n, dtype=np.bool_)
        copy_diff_A = (d_r[offdiag] - d_ts[offdiag]) * self.distance_scale
        reactant_copy_rmse_A = float(np.sqrt(np.mean(np.square(copy_diff_A)))) if copy_diff_A.size else 0.0
        if has_ts and tier == "weak_candidate":
            if self.weak_copy_rmse_min_A is not None and reactant_copy_rmse_A < self.weak_copy_rmse_min_A:
                tier_weight *= self.weak_copy_rmse_low_weight
            if self.weak_copy_rmse_max_A is not None and reactant_copy_rmse_A > self.weak_copy_rmse_max_A:
                tier_weight *= self.weak_copy_rmse_high_weight
        dual_global_features: dict[str, np.ndarray] = {}
        if self.molformer_reactant_table is not None:
            assert self.esm2_3b_enzyme_table is not None
            dual_global_features = {
                "R_molformer_global_rep": self.molformer_reactant_table.get(work_id),
                "E_esm2_3b_global_rep": self.esm2_3b_enzyme_table.get(ekey),
            }
        morgan_features: dict[str, np.ndarray] = {}
        if self.morgan_reactant_table is not None:
            morgan_features[MORGAN_REP_KEY] = self.morgan_reactant_table.get(
                work_id
            )
        sample: dict[str, Any] = {
            "work_id": work_id,
            "ekey": ekey,
            "sample_id": str(row.get("sample_id", work_id)),
            "data_source": str(row.get("data_source", "enzyme_q15")),
            "mix_source": str(row.get("mix_source", row.get("data_source", "enzyme_q15"))),
            "R_atom_rep": r_atom,
            "R_pair_rep": r_pair,
            "R_atom_mask": r_mask,
            "R_global_rep": r_global,
            "E_res_rep": e_res,
            "E_pair_rep": e_pair,
            "E_pocket_mask": e_mask,
            "E_global_rep": e_global,
            "R_xyz": r_xyz.astype(np.float32),
            "TS_xyz": ts_xyz.astype(np.float32),
            "D_R": d_r.astype(np.float32),
            "D_RE": d_re.astype(np.float32),
            "D_TS": d_ts.astype(np.float32),
            "RC_atom_mask": reaction_center_mask_from_features(product_features, n),
            "ts_target_source": ts_source,
            "ts_validation_tier": tier,
            "tier_loss_weight": np.float32(tier_weight),
            "has_ts": bool(has_ts),
            "has_valid_ts_geometry": has_valid_ts_geometry,
            "has_enzyme": bool(np.asarray(e_mask, dtype=np.bool_).any()),
            "enzyme_label_hash": np.int64(_stable_int_id(ekey)),
            "has_product_bond": bool(p_bond is not None),
            "has_ts_guidance": False,
            "ts_chemistry_ok": bool(ts_metadata.get("chemistry_ok", row.get("ts_chemistry_ok", False))),
            "ts_full_path_ok": bool(ts_metadata.get("full_path_ok", row.get("ts_full_path_ok", False))),
            "validation_passed": validation_passed,
            "energy_single_peak": energy_single_peak,
            "selected_is_local_max": selected_is_local_max,
            "rmcd_geometry_quality_weight": np.float32(rmcd_geometry_quality_weight),
            "ts_geometry_quality_category": ts_geometry_quality_category,
            "ts_geometry_quality_weight": np.float32(ts_geometry_quality_weight),
            "engineering_ok": bool(ts_metadata.get("engineering_ok", row.get("ts_engineering_ok", False))),
            "path_file": str((ts_meta or {}).get("path_file", row.get("path_file", "")) or ""),
            "validation_path": str((ts_meta or {}).get("validation_path", row.get("validation_path", "")) or ""),
            "reactant_copy_rmse_A": np.float32(reactant_copy_rmse_A),
            **dual_global_features,
            **morgan_features,
        }
        for key in ENZYME_GLOBAL_REP_KEYS[1:]:
            if key in e:
                sample[key] = np.asarray(e[key], dtype=np.float32).reshape(-1)
        for key in ENZYME_GLOBAL_META_KEYS:
            if key in e:
                sample[key] = np.asarray(e[key], dtype=np.float32).reshape(-1)
        for key in ENZYME_CONTEXT_KEYS:
            if key in e:
                dtype = np.bool_ if key == "E_context_mask" else np.float32
                sample[key] = np.asarray(e[key], dtype=dtype)
        for key in ENZYME_RESIDUE_FEATURE_KEYS:
            if key in e:
                sample[key] = np.asarray(e[key], dtype=np.float32)
        for key in (
            "R_atom_axis_source_map",
            "R_atom_axis_target_map",
            "R_atom_axis_permutation",
            "R_atom_axis_inverse_permutation",
            "R_atom_axis_reordered",
            "R_atom_axis_alignment_status",
            "R_atom_axis_alignment_reason",
        ):
            if key in r:
                sample[key] = np.asarray(r[key])
        if self.include_product_fields:
            sample.update(
                {
                    "product_feature_source": product_feature_source,
                    "mapped_reaction_smiles": mapped_reaction_smiles,
                    "reactants_mapped": reactants_mapped,
                    "reagents_mapped": reagents_mapped,
                    "product_smiles_source_mapped": (
                        f"{reactants_mapped}>{reagents_mapped}"
                        if reactants_mapped or reagents_mapped
                        else ""
                    ),
                    "products_mapped": products_mapped,
                }
            )
        if self.include_product_fields and self.product_smiles_canonical_cache_path is not None:
            cached_smiles = self.product_smiles_canonical_cache.get(work_id)
            if cached_smiles is None:
                if self.product_smiles_canonical_cache_required:
                    raise FileNotFoundError(
                        "missing required Product SMILES canonical cache entry for "
                        f"work_id={work_id}: {self.product_smiles_canonical_cache_path}"
                    )
            else:
                cached_target, cached_source, cached_groups = cached_smiles
                sample["product_smiles_cached_target"] = cached_target
                sample["reactant_smiles_cached_source"] = cached_source
                sample["reactant_smiles_cached_token_atom_maps"] = cached_groups
                sample["product_smiles_canonical_cache_used"] = True
        if d_p is not None:
            sample["D_P"] = d_p.astype(np.float32)
            sample["P_xyz"] = p_xyz.astype(np.float32)
        if self.ts_guidance_cache_dir is not None:
            cache_path = self._ts_guidance_cache_path(work_id)
            if cache_path.exists():
                d_guide = _load_ts_guidance_distance(
                    cache_path,
                    key=self.ts_guidance_cache_key,
                    distance_scale=self.distance_scale,
                    max_ts_distance=self.max_ts_distance,
                )
                sample["D_TS_GUIDE"] = d_guide[:n, :n].astype(np.float32)
                sample["has_ts_guidance"] = True
            elif self.ts_guidance_cache_required:
                raise FileNotFoundError(f"missing TS guidance cache for work_id={work_id}: {cache_path}")
        self.attach_ts_candidate_cache(sample, work_id=work_id, ekey=ekey)
        if p_bond is not None:
            p_bond = np.rint(np.clip(p_bond, 0, 4)).astype(np.int64)
            p_bond = np.maximum(p_bond, p_bond.T)
            np.fill_diagonal(p_bond, 0)
            sample["P_bond_type_matrix"] = p_bond
            bond_valid = np.ones((n, n), dtype=np.bool_)
            np.fill_diagonal(bond_valid, False)
            sample["bond_valid_mask"] = bond_valid
        if p_charge is not None:
            sample["product_formal_charge"] = np.rint(p_charge).astype(np.int64)
        for key in (
            "atomic_number",
            "formal_charge",
            "gasteiger_charge",
            "atom_map",
            "R_node_attr",
        ):
            if key in product_features:
                sample[key] = np.asarray(product_features[key])[:n]
        if "R_bond_type_matrix" in product_features:
            sample["R_bond_type_matrix"] = np.asarray(product_features["R_bond_type_matrix"])[:n, :n]
        shortest_path = product_features.get("R_shortest_path_matrix", product_features.get("R_shortest_path"))
        if shortest_path is not None:
            sample["R_shortest_path_matrix"] = np.asarray(shortest_path)[:n, :n]
        if all(key in r for key in ("R_atom_feat", "R_edge_feat", "R_shortest_path", "R_degree", "R_pair_type", "R_attn_bias")):
            sample["R_unimol2_src_token"] = np.asarray(r.get("R_atomic_symbol", product_features.get("atomic_number")), dtype=np.int64)[:n]
            sample["R_unimol2_src_pos"] = np.asarray(r_xyz, dtype=np.float32)[:n]
            sample["R_unimol2_atom_feat"] = np.asarray(r["R_atom_feat"], dtype=np.int64)[:n]
            sample["R_unimol2_atom_mask"] = np.asarray(r.get("R_atom_mask", np.ones(n, dtype=np.bool_)), dtype=np.bool_)[:n]
            sample["R_unimol2_edge_feat"] = np.asarray(r["R_edge_feat"], dtype=np.int64)[:n, :n]
            sample["R_unimol2_shortest_path"] = np.asarray(r["R_shortest_path"], dtype=np.int64)[:n, :n]
            sample["R_unimol2_degree"] = np.asarray(r["R_degree"], dtype=np.int64)[:n]
            sample["R_unimol2_pair_type"] = np.asarray(r["R_pair_type"], dtype=np.int64)[:n, :n]
            attn_bias = np.asarray(r["R_attn_bias"], dtype=np.float32)
            sample["R_unimol2_attn_bias"] = attn_bias[: n + 1, : n + 1]
            sample["R_unimol2_raw_available"] = True
        if self.corrector_path_cache is not None:
            path_supervision = self.corrector_path_cache.load(
                work_id,
                n_atoms=n,
                residual_target_scale_A=float(self.residual_target_scale_A),
            )
            if path_supervision is not None:
                sample.update(path_supervision)
            else:
                sample["corrector_path_supervision_mask"] = np.bool_(False)
        return sample


def _stable_u64(text: str) -> int:
    value = 1469598103934665603
    for byte in str(text).encode("utf-8"):
        value ^= int(byte)
        value = (value * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return value


def _stable_int_id(text: str, *, modulo: int = 2_000_000_000) -> int:
    return _stable_u64(str(text)) % int(modulo)


def _read_csv_records(path: str | Path, max_records: int | None = None) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            records.append(dict(row))
            if max_records and len(records) >= int(max_records):
                break
    return records


def _as_scalar_text(value: Any, default: str = "") -> str:
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return default
        value = value.reshape(-1)[0]
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="ignore")
    if value is None:
        return default
    text = str(value)
    return text if text else default


def _remap_ts_datahub_path(path_value: str | Path, ts_root: Path) -> Path:
    """Resolve transferred dense-record paths against the local dataset root."""
    path = Path(str(path_value))
    if path.exists():
        return path
    text = str(path)
    marker = "data/ts_datahub/"
    if marker in text:
        rel = text.split(marker, 1)[1]
        candidate = ts_root / rel
        if candidate.exists():
            return candidate
    # Product-only dense memmap records may be copied between machines while
    # keeping absolute array paths from the source host.  Re-anchor the shard
    # path to the local records root when the standard dataset directory marker
    # is present.
    dense_marker = "dense_q15_memmap_v2_condition/"
    if dense_marker in text:
        rel = text.split(dense_marker, 1)[1]
        candidate = ts_root / rel
        if candidate.exists():
            return candidate
    arrays_marker = "/arrays/"
    if arrays_marker in text:
        rel = "arrays/" + text.split(arrays_marker, 1)[1]
        candidate = ts_root / rel
        if candidate.exists():
            return candidate
    return path


def _dense_common_sample(
    *,
    work_id: int,
    sample_id: str,
    data_source: str,
    r_atom: np.ndarray,
    r_pair: np.ndarray,
    e_res: np.ndarray,
    e_pair: np.ndarray,
    e_mask: np.ndarray,
    r_xyz: np.ndarray,
    ts_xyz: np.ndarray,
    d_r: np.ndarray,
    d_ts: np.ndarray,
    d_re: np.ndarray,
    rc_atom_mask: np.ndarray,
    tier: str,
    tier_loss_weight: float,
    distance_scale: float,
    ekey: str = "external_none",
    has_ts: bool = True,
    has_enzyme: bool = False,
    enzyme_label_hash: int = 0,
    has_product_bond: bool = False,
) -> dict[str, Any]:
    n = int(np.asarray(d_r).shape[0])
    offdiag = ~np.eye(n, dtype=np.bool_)
    copy_diff_A = (np.asarray(d_r, dtype=np.float32)[offdiag] - np.asarray(d_ts, dtype=np.float32)[offdiag]) * float(distance_scale)
    reactant_copy_rmse_A = float(np.sqrt(np.mean(np.square(copy_diff_A)))) if copy_diff_A.size else 0.0
    return {
        "work_id": int(work_id),
        "ekey": str(ekey),
        "sample_id": str(sample_id),
        "data_source": str(data_source),
        "mix_source": str(data_source),
        "R_atom_rep": np.asarray(r_atom, dtype=np.float32),
        "R_pair_rep": np.asarray(r_pair, dtype=np.float32),
        "R_atom_mask": np.ones((n,), dtype=np.bool_),
        "E_res_rep": np.asarray(e_res, dtype=np.float32),
        "E_pair_rep": np.asarray(e_pair, dtype=np.float32),
        "E_pocket_mask": np.asarray(e_mask, dtype=np.bool_),
        "R_xyz": np.asarray(r_xyz, dtype=np.float32),
        "TS_xyz": np.asarray(ts_xyz, dtype=np.float32),
        "D_R": np.asarray(d_r, dtype=np.float32),
        "D_RE": np.asarray(d_re, dtype=np.float32),
        "D_TS": np.asarray(d_ts, dtype=np.float32),
        "RC_atom_mask": np.asarray(rc_atom_mask, dtype=np.bool_),
        "ts_target_source": str(data_source),
        "ts_validation_tier": str(tier),
        "tier_loss_weight": np.float32(tier_loss_weight),
        "has_ts": bool(has_ts),
        "has_enzyme": bool(has_enzyme),
        "enzyme_label_hash": np.int64(enzyme_label_hash),
        "has_product_bond": bool(has_product_bond),
        "has_ts_guidance": False,
        "reactant_copy_rmse_A": np.float32(reactant_copy_rmse_A),
        "product_feature_source": "",
        "ts_chemistry_ok": True,
        "ts_full_path_ok": False,
        "validation_passed": True,
        "engineering_ok": True,
        "path_file": "",
        "validation_path": "",
    }


class Q15DenseArrayDataset(Dataset):
    """Adapter for standardized dense NPZ records such as TS gold datahub."""

    def __init__(
        self,
        records_csv: str | Path | None = None,
        *,
        root: str | Path | None = None,
        split: str = "train",
        source_datasets: list[str] | tuple[str, ...] | None = None,
        max_atoms: int = 96,
        max_records: int | None = None,
        distance_scale: float = 10.0,
        include_ts: bool = True,
        include_product_distance: bool = False,
        include_product_bonds: bool = False,
        require_product_bonds: bool = False,
        require_product_distance: bool = False,
        unimol2_raw_feature_dir: str | Path | None = None,
        tier_loss_weight: float = 1.0,
        data_source_label: str = "ts_datahub",
    ) -> None:
        if records_csv is None:
            if root is None:
                root = Path("data/ts_datahub")
            records_csv = Path(root) / "metadata" / f"{split}_records.csv"
        self.records_csv = Path(records_csv)
        self.distance_scale = float(distance_scale)
        self.include_ts = bool(include_ts)
        self.include_product_distance = bool(include_product_distance)
        self.include_product_bonds = bool(include_product_bonds)
        self.require_product_bonds = bool(require_product_bonds)
        self.require_product_distance = bool(require_product_distance)
        self.unimol2_raw_feature_dir = Path(unimol2_raw_feature_dir) if unimol2_raw_feature_dir else None
        self.tier_loss_weight = float(tier_loss_weight)
        self.data_source_label = str(data_source_label)
        self.ts_root = self.records_csv.parent.parent
        allowed_sources = {str(x).lower() for x in (source_datasets or [])}
        self.records: list[dict[str, str]] = []
        kept = 0
        with self.records_csv.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                if allowed_sources and str(row.get("source_dataset", "")).lower() not in allowed_sources:
                    continue
                try:
                    n_atoms = int(float(row.get("n_atoms", "0") or 0))
                except ValueError:
                    continue
                if n_atoms <= 1 or n_atoms > int(max_atoms):
                    continue
                if self.require_product_bonds and not row.get("product_mapped_smiles"):
                    continue
                if self.require_product_distance and not row.get("product_xyz_path"):
                    continue
                array_path = _remap_ts_datahub_path(row.get("array_path", ""), self.ts_root)
                if not array_path.exists():
                    continue
                row["_q15_n_atoms"] = str(n_atoms)
                row["array_path"] = str(array_path)
                self.records.append(dict(row))
                kept += 1
                if max_records and kept >= int(max_records):
                    break
        if not self.records:
            raise RuntimeError(f"Q15DenseArrayDataset is empty after filters: {self.records_csv}")

    def __len__(self) -> int:
        return len(self.records)

    @staticmethod
    @lru_cache(maxsize=4096)
    def _shard_key_exists(shard_dir: str, key: str) -> bool:
        return (Path(shard_dir) / f"{key}.npy").exists()

    @staticmethod
    @lru_cache(maxsize=512)
    def _load_shard_array(shard_dir: str, key: str) -> np.ndarray:
        return np.load(Path(shard_dir) / f"{key}.npy", mmap_mode="r")

    @staticmethod
    def _row_uses_memmap_shard(row: dict[str, str]) -> bool:
        return str(row.get("array_storage", "")).lower() == "memmap_shard" or bool(str(row.get("shard_index", "")).strip())

    def _has_dense_key(self, row: dict[str, str], key: str, npz_files: set[str] | None = None) -> bool:
        if self._row_uses_memmap_shard(row):
            return self._shard_key_exists(str(row["array_path"]), key)
        return bool(npz_files is not None and key in npz_files)

    def _get_dense_array(
        self,
        row: dict[str, str],
        key: str,
        *,
        dtype: np.dtype | type | None = None,
        npz_obj: Any | None = None,
    ) -> np.ndarray:
        if self._row_uses_memmap_shard(row):
            idx = int(row.get("shard_index", "0") or 0)
            value = self._load_shard_array(str(row["array_path"]), key)[idx]
        else:
            if npz_obj is None:
                raise RuntimeError("npz_obj is required for per-sample dense arrays")
            value = npz_obj[key]
        return np.asarray(value, dtype=dtype) if dtype is not None else np.asarray(value)

    def _unimol2_sidecar_path(self, row: dict[str, str], sample_id: str) -> Path | None:
        if self.unimol2_raw_feature_dir is None:
            return None
        source = str(row.get("source_dataset", "") or "").lower()
        candidates = []
        if source:
            candidates.append(self.unimol2_raw_feature_dir / source / f"{sample_id}.npz")
        candidates.append(self.unimol2_raw_feature_dir / f"{sample_id}.npz")
        for path in candidates:
            if path.exists():
                return path
        return None

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.records[idx]
        npz_obj = None
        npz_files: set[str] | None = None
        if not self._row_uses_memmap_shard(row):
            npz_obj = np.load(row["array_path"], allow_pickle=False)
            npz_files = set(npz_obj.files)
        try:
            if self._has_dense_key(row, "R_atom_mask", npz_files):
                n = int(np.asarray(self._get_dense_array(row, "R_atom_mask", npz_obj=npz_obj)).shape[0])
            else:
                n = int(row.get("_q15_n_atoms", row.get("n_atoms", 0)) or 0)
            n = min(n, int(row.get("_q15_n_atoms", row.get("n_atoms", n)) or n))
            sample_id = str(row.get("sample_id") or f"dense_{idx}")
            source = str(row.get("source_dataset") or self.data_source_label)
            tier = str(row.get("quality_tier") or "gold")
            r_xyz = self._get_dense_array(row, "R_xyz", dtype=np.float32, npz_obj=npz_obj)[:n]
            ts_xyz = (
                self._get_dense_array(row, "TS_xyz", dtype=np.float32, npz_obj=npz_obj)[:n]
                if self.include_ts and self._has_dense_key(row, "TS_xyz", npz_files)
                else r_xyz.copy()
            )
            e_res = (
                self._get_dense_array(row, "E_res_rep", dtype=np.float32, npz_obj=npz_obj)
                if self._has_dense_key(row, "E_res_rep", npz_files)
                else np.zeros((1, DEFAULT_E_RES_DIM), dtype=np.float32)
            )
            e_pair = (
                self._get_dense_array(row, "E_pair_rep", dtype=np.float32, npz_obj=npz_obj)
                if self._has_dense_key(row, "E_pair_rep", npz_files)
                else np.zeros((1, 1, DEFAULT_E_PAIR_DIM), dtype=np.float32)
            )
            e_mask = (
                self._get_dense_array(row, "E_pocket_mask", dtype=np.bool_, npz_obj=npz_obj)
                if self._has_dense_key(row, "E_pocket_mask", npz_files)
                else np.zeros((e_res.shape[0],), dtype=np.bool_)
            )
            e_coords = (
                self._get_dense_array(row, "E_coords", dtype=np.float32, npz_obj=npz_obj)
                if self._has_dense_key(row, "E_coords", npz_files)
                else np.zeros((e_res.shape[0], 3), dtype=np.float32)
            )
            d_re = cross_distance(r_xyz, e_coords) / self.distance_scale
            sample = _dense_common_sample(
                work_id=_stable_int_id(f"{self.data_source_label}:{sample_id}"),
                sample_id=sample_id,
                data_source=f"{self.data_source_label}:{source}",
                r_atom=(
                    self._get_dense_array(row, "R_atom_rep", dtype=np.float32, npz_obj=npz_obj)[:n]
                    if self._has_dense_key(row, "R_atom_rep", npz_files)
                    else np.zeros((n, DEFAULT_R_ATOM_DIM), dtype=np.float32)
                ),
                r_pair=(
                    self._get_dense_array(row, "R_pair_rep", dtype=np.float32, npz_obj=npz_obj)[:n, :n]
                    if self._has_dense_key(row, "R_pair_rep", npz_files)
                    else np.zeros((n, n, DEFAULT_R_PAIR_DIM), dtype=np.float32)
                ),
                e_res=e_res,
                e_pair=e_pair,
                e_mask=e_mask,
                r_xyz=r_xyz,
                ts_xyz=ts_xyz,
                d_r=(
                    self._get_dense_array(row, "D_R", dtype=np.float32, npz_obj=npz_obj)[:n, :n]
                    if self._has_dense_key(row, "D_R", npz_files)
                    else pairwise_distance(r_xyz, fallback_n=n) / self.distance_scale
                ),
                d_ts=(
                    self._get_dense_array(row, "D_TS", dtype=np.float32, npz_obj=npz_obj)[:n, :n]
                    if self.include_ts and self._has_dense_key(row, "D_TS", npz_files)
                    else pairwise_distance(ts_xyz, fallback_n=n) / self.distance_scale
                ),
                d_re=d_re.astype(np.float32),
                rc_atom_mask=(
                    self._get_dense_array(row, "RC_atom_mask", dtype=np.bool_, npz_obj=npz_obj)[:n]
                    if self._has_dense_key(row, "RC_atom_mask", npz_files)
                    else np.zeros((n,), dtype=np.bool_)
                ),
                tier=tier,
                tier_loss_weight=self.tier_loss_weight,
                distance_scale=self.distance_scale,
                ekey="external_ts_datahub",
                has_ts=bool(self.include_ts),
                has_product_bond=False,
            )
            for key in ("atomic_number", "formal_charge", "atom_map", "product_atom_present_mask"):
                if self._has_dense_key(row, key, npz_files):
                    sample[key] = self._get_dense_array(row, key, npz_obj=npz_obj)[:n]
            if self._has_dense_key(row, "R_bond_type_matrix", npz_files):
                sample["R_bond_type_matrix"] = self._get_dense_array(row, "R_bond_type_matrix", dtype=np.float32, npz_obj=npz_obj)[:n, :n]
            dense_unimol2_keys = {
                "R_unimol2_src_token": ("R_unimol2_src_token", (slice(None, n),), np.int64),
                "R_unimol2_src_pos": ("R_unimol2_src_pos", (slice(None, n), slice(None)), np.float32),
                "R_unimol2_atom_feat": ("R_unimol2_atom_feat", (slice(None, n), slice(None)), np.int64),
                "R_unimol2_atom_mask": ("R_unimol2_atom_mask", (slice(None, n),), np.bool_),
                "R_unimol2_edge_feat": ("R_unimol2_edge_feat", (slice(None, n), slice(None, n), slice(None)), np.int64),
                "R_unimol2_shortest_path": ("R_unimol2_shortest_path", (slice(None, n), slice(None, n)), np.int64),
                "R_unimol2_degree": ("R_unimol2_degree", (slice(None, n),), np.int64),
                "R_unimol2_pair_type": ("R_unimol2_pair_type", (slice(None, n), slice(None, n), slice(None)), np.int64),
                "R_unimol2_attn_bias": ("R_unimol2_attn_bias", (slice(None, n + 1), slice(None, n + 1)), np.float32),
            }
            dense_has_unimol2 = all(self._has_dense_key(row, key, npz_files) for key in dense_unimol2_keys)
            if dense_has_unimol2:
                for out_key, (src_key, slc, dtype) in dense_unimol2_keys.items():
                    sample[out_key] = self._get_dense_array(row, src_key, dtype=dtype, npz_obj=npz_obj)[slc]
                sample["R_unimol2_raw_available"] = True
            elif self.unimol2_raw_feature_dir is not None:
                sidecar_path = self._unimol2_sidecar_path(row, sample_id)
                if sidecar_path is not None:
                    with np.load(sidecar_path, allow_pickle=False) as raw_npz:
                        raw_files = set(raw_npz.files)
                        if all(src_key in raw_files for src_key, _, _ in dense_unimol2_keys.values()):
                            for out_key, (src_key, slc, dtype) in dense_unimol2_keys.items():
                                sample[out_key] = np.asarray(raw_npz[src_key], dtype=dtype)[slc]
                            sample["R_unimol2_raw_available"] = True
                            sample["R_unimol2_raw_feature_path"] = str(sidecar_path)
            if self.include_product_distance and self._has_dense_key(row, "D_P", npz_files):
                d_p = self._get_dense_array(row, "D_P", dtype=np.float32, npz_obj=npz_obj)[:n, :n]
                if np.isfinite(d_p).any():
                    sample["D_P"] = d_p
                    if self._has_dense_key(row, "P_xyz", npz_files):
                        sample["P_xyz"] = self._get_dense_array(row, "P_xyz", dtype=np.float32, npz_obj=npz_obj)[:n]
            if self.include_product_bonds and self._has_dense_key(row, "P_bond_type_matrix", npz_files):
                p_bond = self._get_dense_array(row, "P_bond_type_matrix", dtype=np.int64, npz_obj=npz_obj)[:n, :n]
                p_bond = np.maximum(p_bond, p_bond.T)
                np.fill_diagonal(p_bond, 0)
                sample["P_bond_type_matrix"] = p_bond
                sample["has_product_bond"] = True
                sample["product_feature_source"] = "ts_datahub"
                if self._has_dense_key(row, "bond_valid_mask", npz_files):
                    sample["bond_valid_mask"] = self._get_dense_array(row, "bond_valid_mask", dtype=np.bool_, npz_obj=npz_obj)[:n, :n]
                else:
                    bond_valid = np.ones((n, n), dtype=np.bool_)
                    np.fill_diagonal(bond_valid, False)
                    sample["bond_valid_mask"] = bond_valid
                if self._has_dense_key(row, "product_formal_charge", npz_files):
                    sample["product_formal_charge"] = self._get_dense_array(row, "product_formal_charge", dtype=np.int64, npz_obj=npz_obj)[:n]
            mapped_rxn = str(row.get("mapped_rxn") or row.get("mapped_reaction_smiles") or "").strip()
            reactants_mapped = str(row.get("reactant_mapped_smiles") or row.get("reactants_mapped") or "").strip()
            products_mapped = str(row.get("product_mapped_smiles") or row.get("products_mapped") or "").strip()
            if not mapped_rxn and reactants_mapped and products_mapped:
                mapped_rxn = f"{reactants_mapped}>>{products_mapped}"
            if mapped_rxn:
                sample["mapped_reaction_smiles"] = mapped_rxn
                if not reactants_mapped or not products_mapped:
                    if ">>" in mapped_rxn:
                        reactants_mapped, products_mapped = mapped_rxn.split(">>", 1)
                    elif mapped_rxn.count(">") == 2:
                        parts = mapped_rxn.split(">")
                        reactants_mapped, products_mapped = parts[0], parts[2]
                sample["reactants_mapped"] = reactants_mapped
                sample["products_mapped"] = products_mapped
        finally:
            if npz_obj is not None:
                npz_obj.close()
        if "R_bond_type_matrix" in sample and "R_shortest_path_matrix" not in sample:
            sample["R_shortest_path_matrix"] = shortest_path_from_bonds(sample["R_bond_type_matrix"])
        return sample


def _require_rdkit() -> Any:
    try:
        from rdkit import Chem
    except Exception as exc:  # pragma: no cover - depends on runtime env
        raise RuntimeError("RDKit is required for Q15USPTOProductDataset") from exc
    return Chem


def _rdkit_bond_class(bond: Any) -> int:
    Chem = _require_rdkit()
    bond_type = bond.GetBondType()
    if bond_type == Chem.BondType.SINGLE:
        return 1
    if bond_type == Chem.BondType.DOUBLE:
        return 2
    if bond_type == Chem.BondType.TRIPLE:
        return 3
    if bond_type == Chem.BondType.AROMATIC:
        return 4
    value = float(bond.GetBondTypeAsDouble())
    if value >= 2.5:
        return 3
    if value >= 1.5:
        return 2
    return 1


_UNIMOL2_ALLOWABLE_FEATURES = {
    "possible_atomic_num_list": list(range(1, 119)) + ["misc"],
    "possible_chirality_list": [
        "CHI_UNSPECIFIED",
        "CHI_TETRAHEDRAL_CW",
        "CHI_TETRAHEDRAL_CCW",
        "CHI_TRIGONALBIPYRAMIDAL",
        "CHI_OCTAHEDRAL",
        "CHI_SQUAREPLANAR",
        "CHI_OTHER",
    ],
    "possible_degree_list": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, "misc"],
    "possible_formal_charge_list": [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, "misc"],
    "possible_numH_list": [0, 1, 2, 3, 4, 5, 6, 7, 8, "misc"],
    "possible_number_radical_e_list": [0, 1, 2, 3, 4, "misc"],
    "possible_hybridization_list": ["SP", "SP2", "SP3", "SP3D", "SP3D2", "misc"],
    "possible_is_aromatic_list": [False, True],
    "possible_is_in_ring_list": [False, True],
    "possible_bond_type_list": ["SINGLE", "DOUBLE", "TRIPLE", "AROMATIC", "misc"],
    "possible_bond_stereo_list": [
        "STEREONONE",
        "STEREOZ",
        "STEREOE",
        "STEREOCIS",
        "STEREOTRANS",
        "STEREOANY",
    ],
    "possible_is_conjugated_list": [False, True],
}


def _safe_feature_index(values: list[Any], value: Any) -> int:
    try:
        return values.index(value)
    except ValueError:
        return len(values) - 1


def _unimol2_atom_feature_vector(atom: Any) -> list[int]:
    return [
        _safe_feature_index(_UNIMOL2_ALLOWABLE_FEATURES["possible_atomic_num_list"], int(atom.GetAtomicNum())),
        _UNIMOL2_ALLOWABLE_FEATURES["possible_chirality_list"].index(str(atom.GetChiralTag())),
        _safe_feature_index(_UNIMOL2_ALLOWABLE_FEATURES["possible_degree_list"], int(atom.GetTotalDegree())),
        _safe_feature_index(_UNIMOL2_ALLOWABLE_FEATURES["possible_formal_charge_list"], int(atom.GetFormalCharge())),
        _safe_feature_index(_UNIMOL2_ALLOWABLE_FEATURES["possible_numH_list"], int(atom.GetTotalNumHs())),
        _safe_feature_index(_UNIMOL2_ALLOWABLE_FEATURES["possible_number_radical_e_list"], int(atom.GetNumRadicalElectrons())),
        _safe_feature_index(_UNIMOL2_ALLOWABLE_FEATURES["possible_hybridization_list"], str(atom.GetHybridization())),
        _UNIMOL2_ALLOWABLE_FEATURES["possible_is_aromatic_list"].index(bool(atom.GetIsAromatic())),
        _UNIMOL2_ALLOWABLE_FEATURES["possible_is_in_ring_list"].index(bool(atom.IsInRing())),
    ]


def _unimol2_bond_feature_vector(bond: Any) -> list[int]:
    return [
        _safe_feature_index(_UNIMOL2_ALLOWABLE_FEATURES["possible_bond_type_list"], str(bond.GetBondType())),
        _UNIMOL2_ALLOWABLE_FEATURES["possible_bond_stereo_list"].index(str(bond.GetStereo())),
        _UNIMOL2_ALLOWABLE_FEATURES["possible_is_conjugated_list"].index(bool(bond.GetIsConjugated())),
    ]


def _unimol2_single_embedding(x: np.ndarray, sizes: list[int]) -> np.ndarray:
    out = np.asarray(x, dtype=np.int64).copy()
    if out.shape[-1] != len(sizes):
        raise ValueError(f"UniMolV2 feature width {out.shape[-1]} does not match expected {len(sizes)}")
    offset = 1
    for i, size in enumerate(sizes):
        if bool((out[..., i] >= int(size)).any()):
            raise ValueError(f"UniMolV2 feature column {i} exceeds embedding size {size}")
        out[..., i] += offset
        offset += int(size)
    return out


def _unimol2_shortest_path(adj: np.ndarray) -> np.ndarray:
    dist = np.asarray(adj, dtype=np.int32).copy()
    n = int(dist.shape[0])
    dist[dist == 0] = 510
    np.fill_diagonal(dist, 0)
    for k in range(n):
        dist = np.minimum(dist, dist[:, k, None] + dist[None, k, :])
    dist[dist >= 510] = 510
    return dist


def _unimol2_raw_features_from_axis_mol(
    mol: Any,
    atom_indices: list[int],
    *,
    r_xyz: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    n = len(atom_indices)
    if n <= 0:
        raise ValueError("cannot build UniMolV2 raw features for empty atom axis")
    axis_by_mol_idx = {int(mol_idx): axis_idx for axis_idx, mol_idx in enumerate(atom_indices)}
    node_attr = np.asarray(
        [_unimol2_atom_feature_vector(mol.GetAtomWithIdx(int(mol_idx))) for mol_idx in atom_indices],
        dtype=np.int64,
    )
    edges: list[tuple[int, int]] = []
    edge_values: list[list[int]] = []
    for bond in mol.GetBonds():
        begin = int(bond.GetBeginAtomIdx())
        end = int(bond.GetEndAtomIdx())
        if begin not in axis_by_mol_idx or end not in axis_by_mol_idx:
            continue
        i = axis_by_mol_idx[begin]
        j = axis_by_mol_idx[end]
        value = _unimol2_bond_feature_vector(bond)
        edges.append((i, j))
        edge_values.append(value)
        edges.append((j, i))
        edge_values.append(value)
    if edges:
        edge_index = np.asarray(edges, dtype=np.int64).T
        edge_attr = np.asarray(edge_values, dtype=np.int64)
    else:
        edge_index = np.empty((2, 0), dtype=np.int64)
        edge_attr = np.empty((0, 3), dtype=np.int64)

    atom_feat = _unimol2_single_embedding(node_attr[:, 1:], [16 for _ in range(8)]) + 2
    adj = np.zeros((n, n), dtype=np.int32)
    if edge_index.shape[1] > 0:
        adj[edge_index[0], edge_index[1]] = 1
    degree = adj.sum(axis=-1).astype(np.int64) + 2
    edge_feat = np.zeros((n, n, 3), dtype=np.int64)
    if edge_attr.shape[0] > 0:
        edge_feat[edge_index[0], edge_index[1]] = _unimol2_single_embedding(edge_attr, [16, 16, 16]) + 1
    edge_feat = edge_feat + 2
    shortest_path = _unimol2_shortest_path(adj).astype(np.int64) + 1
    atoms = atom_feat[:, 0].astype(np.int64)
    pair_type = np.stack(
        [
            np.repeat(atoms[:, None], n, axis=1),
            np.repeat(atoms[None, :], n, axis=0),
        ],
        axis=-1,
    )
    pair_type = _unimol2_single_embedding(pair_type, [128, 128]).astype(np.int64)
    coords = np.zeros((n, 3), dtype=np.float32)
    if r_xyz is not None:
        raw_coords = np.asarray(r_xyz, dtype=np.float32)
        if raw_coords.shape == (n, 3) and np.isfinite(raw_coords).all():
            coords = raw_coords
    return {
        "R_unimol2_src_token": np.asarray(
            [mol.GetAtomWithIdx(int(mol_idx)).GetAtomicNum() for mol_idx in atom_indices],
            dtype=np.int64,
        ),
        "R_unimol2_src_pos": coords,
        "R_unimol2_atom_feat": atom_feat.astype(np.int64),
        "R_unimol2_atom_mask": np.ones((n,), dtype=np.bool_),
        "R_unimol2_edge_feat": edge_feat.astype(np.int64),
        "R_unimol2_shortest_path": shortest_path.astype(np.int64),
        "R_unimol2_degree": degree.astype(np.int64),
        "R_unimol2_pair_type": pair_type.astype(np.int64),
        "R_unimol2_attn_bias": np.zeros((n + 1, n + 1), dtype=np.float32),
        "R_unimol2_raw_available": True,
    }


def _mol_from_mapped_smiles(smiles: str) -> Any:
    Chem = _require_rdkit()
    mol = Chem.MolFromSmiles(str(smiles), sanitize=False)
    if mol is None:
        raise ValueError(f"RDKit failed to parse mapped SMILES: {smiles[:120]}")
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        mol.UpdatePropertyCache(strict=False)
    return mol


def _mapped_atom_axis(mol: Any) -> tuple[list[int], dict[int, int]]:
    maps: list[int] = []
    atom_indices: list[int] = []
    for atom in mol.GetAtoms():
        amap = int(atom.GetAtomMapNum())
        if amap <= 0:
            continue
        maps.append(amap)
        atom_indices.append(int(atom.GetIdx()))
    if len(set(maps)) != len(maps):
        raise ValueError("duplicate positive atom-map number in reactants")
    return atom_indices, {amap: i for i, amap in enumerate(maps)}


def _bond_matrix_for_axis(mol: Any, map_to_axis: dict[int, int]) -> np.ndarray:
    n = len(map_to_axis)
    out = np.zeros((n, n), dtype=np.int64)
    for bond in mol.GetBonds():
        a = bond.GetBeginAtom()
        b = bond.GetEndAtom()
        ma = int(a.GetAtomMapNum())
        mb = int(b.GetAtomMapNum())
        if ma not in map_to_axis or mb not in map_to_axis:
            continue
        i = map_to_axis[ma]
        j = map_to_axis[mb]
        cls = int(_rdkit_bond_class(bond))
        out[i, j] = cls
        out[j, i] = cls
    np.fill_diagonal(out, 0)
    return out


def shortest_path_from_bonds(bonds: np.ndarray) -> np.ndarray:
    bonds = np.asarray(bonds)
    n = int(bonds.shape[0])
    dist_mat = np.full((n, n), 1.0e6, dtype=np.float32)
    np.fill_diagonal(dist_mat, 0.0)
    edges = np.asarray(bonds[:n, :n]) > 0
    dist_mat[edges] = 1.0
    for k in range(n):
        dist_mat = np.minimum(dist_mat, dist_mat[:, k : k + 1] + dist_mat[k : k + 1, :])
    return dist_mat


def _pseudo_distance_from_shortest_path(shortest: np.ndarray, *, distance_scale: float) -> np.ndarray:
    shortest = np.asarray(shortest, dtype=np.float32)
    out = np.full(shortest.shape, 40.0, dtype=np.float32)
    finite = np.isfinite(shortest) & (shortest < 1.0e5)
    out[finite] = np.minimum(shortest[finite] * 1.5, 40.0)
    np.fill_diagonal(out, 0.0)
    return out / float(distance_scale)


class Q15USPTOProductDataset(Dataset):
    """Product-only adapter for official atom-mapped USPTO-MIT split CSVs."""

    def __init__(
        self,
        csv_path: str | Path | None = None,
        *,
        root: str | Path = "data/USPTO-MIT-480K-Mapped",
        split: str = "train",
        max_atoms: int = 96,
        max_records: int | None = None,
        distance_scale: float = 10.0,
        prefilter: bool = True,
        data_source_label: str = "uspto_mit",
        tier_loss_weight: float = 1.0,
        max_prefilter_failures: int = 1000000,
        product_reagent_condition: bool = False,
        reagent_condition_max_atoms: int = 96,
        reagent_condition_feature_dir: str | Path | None = None,
        strict_getitem: bool = False,
        token_only: bool = False,
    ) -> None:
        if csv_path is None:
            csv_path = Path(root) / "processed" / f"{split}.csv"
        self.csv_path = Path(csv_path)
        self.max_atoms = int(max_atoms)
        self.distance_scale = float(distance_scale)
        self.data_source_label = str(data_source_label)
        self.tier_loss_weight = float(tier_loss_weight)
        self.product_reagent_condition = bool(product_reagent_condition)
        self.strict_getitem = bool(strict_getitem)
        self.token_only = bool(token_only)
        if self.token_only and self.product_reagent_condition:
            raise ValueError("token_only USPTO Product data cannot enable reagent feature conditioning")
        self.reagent_condition_max_atoms = max(1, int(reagent_condition_max_atoms))
        self.reagent_condition_feature_dir = Path(reagent_condition_feature_dir) if reagent_condition_feature_dir else None
        rows = _read_csv_records(self.csv_path)
        if self.product_reagent_condition and rows:
            required_columns = ("mixed_precursors_mapped", "reagents_mapped")
            missing_columns = [key for key in required_columns if key not in rows[0]]
            if missing_columns:
                raise KeyError(
                    "product_reagent_condition=true requires separated USPTO-MIT fields "
                    f"{required_columns}; missing {missing_columns} in {self.csv_path}"
                )
        if max_records:
            rows = rows[: int(max_records)]
        self.records: list[dict[str, str]] = []
        self.drop_counts: dict[str, int] = {}
        if prefilter:
            failures = 0
            for row in rows:
                try:
                    meta = self._row_meta(row)
                except Exception as exc:
                    key = exc.__class__.__name__
                    self.drop_counts[key] = self.drop_counts.get(key, 0) + 1
                    failures += 1
                    if failures > int(max_prefilter_failures):
                        break
                    continue
                row["_q15_n_atoms"] = str(meta["n_atoms"])
                row["_q15_work_id"] = str(self._row_work_id(row))
                self.records.append(row)
        else:
            self.records = rows
            for row in self.records:
                row["_q15_work_id"] = str(self._row_work_id(row))
        if not self.records:
            raise RuntimeError(f"Q15USPTOProductDataset is empty after filters: {self.csv_path}")

    def _reagent_condition_from_cache(self, sample_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if self.reagent_condition_feature_dir is None:
            return None
        path = self.reagent_condition_feature_dir / f"{sample_id}.npz"
        if not path.exists():
            return None
        with np.load(path, allow_pickle=False) as z:
            if "E_res_rep" not in z.files:
                return None
            e_res = np.asarray(z["E_res_rep"], dtype=np.float32)
            e_pair = np.asarray(z["E_pair_rep"], dtype=np.float32) if "E_pair_rep" in z.files else np.zeros(
                (e_res.shape[0], e_res.shape[0], DEFAULT_E_PAIR_DIM),
                dtype=np.float32,
            )
            e_mask = np.asarray(z["E_pocket_mask"], dtype=np.bool_) if "E_pocket_mask" in z.files else np.ones(
                (e_res.shape[0],),
                dtype=np.bool_,
            )
        return e_res, e_pair, e_mask

    def _reagent_condition_from_smiles(self, reagents_mapped: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not str(reagents_mapped or "").strip():
            return (
                np.zeros((1, DEFAULT_E_RES_DIM), dtype=np.float32),
                np.zeros((1, 1, DEFAULT_E_PAIR_DIM), dtype=np.float32),
                np.zeros((1,), dtype=np.bool_),
            )
        mol = _mol_from_mapped_smiles(str(reagents_mapped))
        atoms = list(mol.GetAtoms())[: self.reagent_condition_max_atoms]
        if not atoms:
            return (
                np.zeros((1, DEFAULT_E_RES_DIM), dtype=np.float32),
                np.zeros((1, 1, DEFAULT_E_PAIR_DIM), dtype=np.float32),
                np.zeros((1,), dtype=np.bool_),
            )
        e_res = np.zeros((len(atoms), DEFAULT_E_RES_DIM), dtype=np.float32)
        for idx, atom in enumerate(atoms):
            atomic_num = int(atom.GetAtomicNum())
            formal_charge = int(atom.GetFormalCharge())
            degree = int(atom.GetDegree())
            total_valence = int(atom.GetTotalValence())
            hybrid = str(atom.GetHybridization()).split(".")[-1]
            e_res[idx, 0] = atomic_num / 100.0
            e_res[idx, 1] = formal_charge / 8.0
            e_res[idx, 2] = degree / 8.0
            e_res[idx, 3] = total_valence / 8.0
            e_res[idx, 4] = 1.0 if atom.GetIsAromatic() else 0.0
            e_res[idx, 5] = 1.0 if atom.IsInRing() else 0.0
            e_res[idx, 6] = float(atom.GetMass()) / 200.0
            for offset, name in enumerate(("SP", "SP2", "SP3", "SP3D", "SP3D2")):
                if hybrid == name and 7 + offset < DEFAULT_E_RES_DIM:
                    e_res[idx, 7 + offset] = 1.0
            map_num = int(atom.GetAtomMapNum())
            if 12 < DEFAULT_E_RES_DIM:
                e_res[idx, 12] = min(float(max(map_num, 0)), 999.0) / 999.0
        e_pair = np.zeros((len(atoms), len(atoms), DEFAULT_E_PAIR_DIM), dtype=np.float32)
        e_mask = np.ones((len(atoms),), dtype=np.bool_)
        return e_res, e_pair, e_mask

    def _reagent_condition_arrays(self, row: dict[str, str], sample_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cached = self._reagent_condition_from_cache(sample_id)
        if cached is not None:
            return cached
        if "reagents_mapped" not in row:
            raise KeyError("product_reagent_condition=true requires reagents_mapped in separated USPTO-MIT rows")
        return self._reagent_condition_from_smiles(str(row["reagents_mapped"]))

    def _reactant_graph_smiles(self, row: dict[str, str]) -> str:
        mixed = str(row.get("mixed_precursors_mapped", "") or "").strip()
        if self.product_reagent_condition:
            if "mixed_precursors_mapped" not in row:
                raise KeyError(
                    "product_reagent_condition=true requires mixed_precursors_mapped in separated USPTO-MIT rows"
                )
            if not mixed:
                raise ValueError(
                    "product_reagent_condition=true requires non-empty mixed_precursors_mapped for graph input"
                )
            return mixed
        if mixed:
            return mixed
        return str(row.get("reactants_mapped", "") or "").strip()

    def _row_meta(self, row: dict[str, str]) -> dict[str, int]:
        r_mol = _mol_from_mapped_smiles(self._reactant_graph_smiles(row))
        p_mol = _mol_from_mapped_smiles(row["products_mapped"])
        atom_indices, map_to_axis = _mapped_atom_axis(r_mol)
        product_maps = [int(atom.GetAtomMapNum()) for atom in p_mol.GetAtoms() if int(atom.GetAtomMapNum()) > 0]
        if not atom_indices:
            raise ValueError("no positive reactant atom maps")
        if len(atom_indices) > self.max_atoms:
            raise ValueError("too many mapped reactant atoms")
        if len(set(product_maps)) != len(product_maps):
            raise ValueError("duplicate positive atom-map number in product")
        if any(amap not in map_to_axis for amap in product_maps):
            raise ValueError("product contains atom map absent from reactants")
        return {"n_atoms": len(atom_indices)}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if self.strict_getitem:
            return self._make_sample(self.records[idx])
        for offset in range(min(len(self.records), 16)):
            row = self.records[(idx + offset) % len(self.records)]
            try:
                return self._make_sample(row)
            except Exception:
                continue
        return self._make_sample(self.records[idx])

    def _row_work_id(self, row: dict[str, str]) -> int:
        sample_id = str(row.get("reaction_id") or f"uspto_{row.get('split', 'split')}_{row.get('split_index', '0')}")
        return _stable_int_id(f"{self.data_source_label}:{sample_id}")

    def _make_sample(self, row: dict[str, str]) -> dict[str, Any]:
        if self.token_only:
            return self._make_token_only_sample(row)
        reactant_graph_smiles = self._reactant_graph_smiles(row)
        r_mol = _mol_from_mapped_smiles(reactant_graph_smiles)
        p_mol = _mol_from_mapped_smiles(row["products_mapped"])
        atom_indices, map_to_axis = _mapped_atom_axis(r_mol)
        n = len(atom_indices)
        if n <= 1 or n > self.max_atoms:
            raise ValueError("invalid mapped reactant atom count")
        product_map_to_atom = {int(atom.GetAtomMapNum()): atom for atom in p_mol.GetAtoms() if int(atom.GetAtomMapNum()) > 0}
        if any(amap not in map_to_axis for amap in product_map_to_atom):
            raise ValueError("product contains atom map absent from reactants")
        r_bond = _bond_matrix_for_axis(r_mol, map_to_axis)
        p_bond = _bond_matrix_for_axis(p_mol, map_to_axis)
        shortest = shortest_path_from_bonds(r_bond)
        d_r = _pseudo_distance_from_shortest_path(shortest, distance_scale=self.distance_scale)
        r_xyz = np.full((n, 3), np.nan, dtype=np.float32)
        ts_xyz = np.full((n, 3), np.nan, dtype=np.float32)
        atomic_number = np.zeros((n,), dtype=np.int64)
        formal_charge = np.zeros((n,), dtype=np.int64)
        product_charge = np.zeros((n,), dtype=np.int64)
        product_present = np.zeros((n,), dtype=np.bool_)
        atom_map = np.zeros((n,), dtype=np.int64)
        node_attr = np.zeros((n, 9), dtype=np.int64)
        for amap, axis_idx in map_to_axis.items():
            atom = r_mol.GetAtomWithIdx(atom_indices[axis_idx])
            atomic_number[axis_idx] = int(atom.GetAtomicNum())
            formal_charge[axis_idx] = int(atom.GetFormalCharge())
            atom_map[axis_idx] = int(amap)
            node_attr[axis_idx, 7] = 1 if atom.GetIsAromatic() else 0
            p_atom = product_map_to_atom.get(int(amap))
            product_charge[axis_idx] = int(p_atom.GetFormalCharge()) if p_atom is not None else 0
            product_present[axis_idx] = p_atom is not None
        center_pair = np.zeros((n, n), dtype=np.bool_)
        rc_atom = np.zeros((n,), dtype=np.bool_)
        for pair in re.split(r"[;,]\s*", str(row.get("reaction_center", ""))):
            if not pair or "-" not in pair:
                continue
            left, right = pair.split("-", 1)
            try:
                ma = int(left)
                mb = int(right)
            except ValueError:
                continue
            if ma in map_to_axis:
                rc_atom[map_to_axis[ma]] = True
            if mb in map_to_axis:
                rc_atom[map_to_axis[mb]] = True
            if ma in map_to_axis and mb in map_to_axis:
                ia = map_to_axis[ma]
                ib = map_to_axis[mb]
                center_pair[ia, ib] = True
                center_pair[ib, ia] = True
        product_pair = product_present[:, None] & product_present[None, :]
        bond_valid = product_pair | center_pair
        np.fill_diagonal(bond_valid, False)
        p_bond = np.where(bond_valid, p_bond, r_bond).astype(np.int64, copy=False)
        changed = np.asarray(r_bond != p_bond)
        np.fill_diagonal(changed, False)
        rc_atom |= changed.any(axis=0) | changed.any(axis=1)
        sample_id = str(row.get("reaction_id") or f"uspto_{row.get('split', 'split')}_{row.get('split_index', '0')}")
        if self.product_reagent_condition:
            e_res, e_pair, e_mask = self._reagent_condition_arrays(row, sample_id)
        else:
            e_res = np.zeros((1, DEFAULT_E_RES_DIM), dtype=np.float32)
            e_pair = np.zeros((1, 1, DEFAULT_E_PAIR_DIM), dtype=np.float32)
            e_mask = np.zeros((1,), dtype=np.bool_)
        d_re = np.full((n, max(1, int(e_res.shape[0]))), 4.0, dtype=np.float32)
        sample = _dense_common_sample(
            work_id=self._row_work_id(row),
            sample_id=sample_id,
            data_source=self.data_source_label,
            r_atom=np.zeros((n, DEFAULT_R_ATOM_DIM), dtype=np.float32),
            r_pair=np.zeros((n, n, DEFAULT_R_PAIR_DIM), dtype=np.float32),
            e_res=e_res,
            e_pair=e_pair,
            e_mask=e_mask,
            r_xyz=r_xyz,
            ts_xyz=ts_xyz,
            d_r=d_r,
            d_ts=d_r,
            d_re=d_re,
            rc_atom_mask=rc_atom,
            tier="product_only",
            tier_loss_weight=self.tier_loss_weight,
            distance_scale=self.distance_scale,
            ekey="external_uspto_mit",
            has_ts=False,
            has_product_bond=True,
        )
        sample.update(
            {
                "atomic_number": atomic_number,
                "formal_charge": formal_charge,
                "product_formal_charge": product_charge,
                "product_atom_present_mask": product_present,
                "atom_map": atom_map,
                "R_node_attr": node_attr,
                "R_bond_type_matrix": r_bond.astype(np.float32),
                "P_bond_type_matrix": p_bond.astype(np.int64),
                "R_shortest_path_matrix": shortest,
                "product_feature_source": "uspto_mit_mapped_smiles",
                "reagent_condition_enabled": bool(self.product_reagent_condition),
                "reagent_condition_feature_source": "cache" if self.reagent_condition_feature_dir else "rdkit_atom_fallback",
                "mapped_reaction_smiles": f"{reactant_graph_smiles}>>{row['products_mapped']}",
                "reactants_mapped": reactant_graph_smiles,
                "reactants_core_mapped": str(row.get("reactants_mapped", "")),
                "reagents_mapped": str(row.get("reagents_mapped", "")),
                "product_smiles_source_mapped": (
                    f"{str(row.get('reactants_mapped', reactant_graph_smiles) or reactant_graph_smiles)}>"
                    f"{str(row.get('reagents_mapped', '') or '')}"
                ),
                "products_mapped": str(row["products_mapped"]),
            }
        )
        sample.update(_unimol2_raw_features_from_axis_mol(r_mol, atom_indices, r_xyz=r_xyz))
        sample["bond_valid_mask"] = bond_valid
        return sample

    def _make_token_only_sample(self, row: dict[str, str]) -> dict[str, Any]:
        sample_id = str(
            row.get("reaction_id")
            or f"uspto_{row.get('split', 'split')}_{row.get('split_index', '0')}"
        )
        reactants_mapped = str(row.get("reactants_mapped", "") or "").strip()
        reagents_mapped = str(row.get("reagents_mapped", "") or "").strip()
        mixed_mapped = str(row.get("mixed_precursors_mapped", "") or "").strip()
        products_mapped = str(row.get("products_mapped", "") or "").strip()
        if not reactants_mapped or not products_mapped:
            raise ValueError("token_only USPTO Product sample requires reactants_mapped and products_mapped")
        graph_source = mixed_mapped or reactants_mapped
        zeros_1 = np.zeros((1,), dtype=np.float32)
        zeros_11 = np.zeros((1, 1), dtype=np.float32)
        sample = _dense_common_sample(
            work_id=self._row_work_id(row),
            sample_id=sample_id,
            data_source=self.data_source_label,
            r_atom=np.zeros((1, 1), dtype=np.float32),
            r_pair=np.zeros((1, 1, 1), dtype=np.float32),
            e_res=np.zeros((1, 1), dtype=np.float32),
            e_pair=np.zeros((1, 1, 1), dtype=np.float32),
            e_mask=np.zeros((1,), dtype=np.bool_),
            r_xyz=np.full((1, 3), np.nan, dtype=np.float32),
            ts_xyz=np.full((1, 3), np.nan, dtype=np.float32),
            d_r=zeros_11,
            d_ts=zeros_11,
            d_re=zeros_11,
            rc_atom_mask=zeros_1.astype(np.bool_),
            tier="product_only",
            tier_loss_weight=self.tier_loss_weight,
            distance_scale=self.distance_scale,
            ekey="external_uspto_mit_token_only",
            has_ts=False,
            has_product_bond=False,
        )
        sample.update(
            {
                "product_feature_source": "uspto_mit_token_only",
                "mapped_reaction_smiles": f"{graph_source}>>{products_mapped}",
                "reactants_mapped": graph_source,
                "reactants_core_mapped": reactants_mapped,
                "reagents_mapped": reagents_mapped,
                "product_smiles_source_mapped": f"{reactants_mapped}>{reagents_mapped}",
                "products_mapped": products_mapped,
            }
        )
        return sample


class Q15FixedSplitConcatDataset(Dataset):
    """Concatenate independently released train/val/test datasets without re-splitting."""

    def __init__(self, split_datasets: dict[str, Dataset]) -> None:
        required = ("train", "val", "test")
        missing = [name for name in required if name not in split_datasets]
        if missing:
            raise ValueError(f"fixed split dataset is missing splits: {missing}")
        self.split_names = required
        self.datasets = [split_datasets[name] for name in required]
        if any(len(dataset) <= 0 for dataset in self.datasets):
            raise ValueError("fixed split dataset cannot contain an empty split")
        self.cumulative_sizes: list[int] = []
        self.split_indices: dict[str, list[int]] = {}
        self.records: list[dict[str, Any]] = []
        offset = 0
        for name, dataset in zip(self.split_names, self.datasets, strict=True):
            size = len(dataset)
            self.split_indices[name] = list(range(offset, offset + size))
            records = getattr(dataset, "records", None)
            if records is None or len(records) != size:
                raise ValueError(f"fixed split dataset {name!r} must expose one record per sample")
            self.records.extend(records)
            offset += size
            self.cumulative_sizes.append(offset)
        labels = {str(getattr(dataset, "data_source_label", "")) for dataset in self.datasets}
        self.data_source_label = labels.pop() if len(labels) == 1 else "fixed_split_external"

    def __len__(self) -> int:
        return self.cumulative_sizes[-1]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        index = int(idx)
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        dataset_idx = bisect_right(self.cumulative_sizes, index)
        previous = 0 if dataset_idx == 0 else self.cumulative_sizes[dataset_idx - 1]
        return self.datasets[dataset_idx][index - previous]

    def work_id_at(self, idx: int) -> int:
        record = self.records[int(idx)]
        value = record.get("work_id", record.get("_q15_work_id"))
        if value is None or str(value) == "":
            raise RuntimeError(f"fixed split record {idx} has no persisted work ID")
        return int(value)


class RatioMixedDataset(Dataset):
    """Deterministic weighted mixture with epoch-aware sampling."""

    def __init__(
        self,
        datasets: list[Dataset],
        *,
        weights: list[float] | tuple[float, ...] | None = None,
        epoch_size: int | None = None,
        seed: int = 17,
        names: list[str] | tuple[str, ...] | None = None,
        source_group_size: int = 1,
        full_epoch: bool = False,
    ) -> None:
        if not datasets:
            raise ValueError("RatioMixedDataset requires at least one dataset")
        if any(len(ds) <= 0 for ds in datasets):
            raise ValueError("RatioMixedDataset cannot mix empty datasets")
        self.datasets = list(datasets)
        raw_weights = [1.0] * len(datasets) if weights is None else [float(w) for w in weights]
        if len(raw_weights) != len(self.datasets):
            raise ValueError("weights length must match datasets length")
        total = sum(max(0.0, w) for w in raw_weights)
        if total <= 0:
            raise ValueError("at least one mixture weight must be positive")
        acc = 0.0
        self.cumulative: list[float] = []
        for weight in raw_weights:
            acc += max(0.0, weight) / total
            self.cumulative.append(acc)
        self.cumulative[-1] = 1.0
        self.full_epoch = bool(full_epoch)
        self.dataset_lengths = [len(ds) for ds in self.datasets]
        self.dataset_offsets: list[int] = []
        offset = 0
        for length in self.dataset_lengths:
            self.dataset_offsets.append(offset)
            offset += int(length)
        self.total_size = int(offset)
        self.epoch_size = self.total_size if self.full_epoch else (int(epoch_size) if epoch_size else self.total_size)
        self.seed = int(seed)
        self.names = list(names) if names is not None else [f"dataset_{i}" for i in range(len(datasets))]
        self._shared_epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        self.source_group_size = max(1, int(source_group_size or 1))

    def __len__(self) -> int:
        return self.epoch_size

    def set_epoch(self, epoch: int) -> None:
        self._shared_epoch.fill_(int(epoch))

    def _hash_float(self, idx: int, salt: str) -> float:
        epoch = int(self._shared_epoch.item())
        value = _stable_u64(f"{self.seed}:{epoch}:{idx}:{salt}")
        return value / float(2**64)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if self.full_epoch:
            local_idx = int(idx) % self.total_size
            source_idx = 0
            for i, offset in enumerate(self.dataset_offsets):
                if local_idx < offset + self.dataset_lengths[i]:
                    source_idx = i
                    break
            item_idx = local_idx - self.dataset_offsets[source_idx]
            sample = dict(self.datasets[source_idx][item_idx])
            sample["mix_source"] = self.names[source_idx]
            if "data_source" not in sample:
                sample["data_source"] = self.names[source_idx]
            return sample
        source_key = int(idx) // self.source_group_size
        r = self._hash_float(source_key, "source")
        source_idx = 0
        for i, cutoff in enumerate(self.cumulative):
            if r <= cutoff:
                source_idx = i
                break
        ds = self.datasets[source_idx]
        sample_r = self._hash_float(int(idx), "item")
        item_idx = int(sample_r * len(ds)) % len(ds)
        sample = dict(ds[item_idx])
        sample["mix_source"] = self.names[source_idx]
        if "data_source" not in sample:
            sample["data_source"] = self.names[source_idx]
        return sample


class TSContrastiveECNegativeGroupDataset(Dataset):
    """Return one positive TS sample plus EC-tier wrong-enzyme negatives.

    The negative samples keep the same reactant but replace enzyme context with a
    manifest-selected wrong enzyme. Their TS target is reactant-copy
    (`D_TS == D_R`) for schema correctness. Whether they contribute to absolute
    copy losses is controlled in the loss config, not by this dataset wrapper.
    """

    q15_returns_groups = True

    def __init__(
        self,
        base_dataset: Dataset,
        *,
        manifest_path: str | Path,
        negative_pool_path: str | Path | None = None,
        negative_pool_split: str | None = None,
        levels: list[str] | tuple[str, ...] = ("L1", "L2", "L3"),
        seed: int = 17,
        negative_tier_loss_weight: float = 0.0,
        drop_cross_geometry: bool = True,
        force_full_enzyme_mask: bool = True,
        data_source_label: str = "enzyme_ec_negative",
        return_groups: bool = True,
        resample_negatives_by_epoch: bool = False,
        negatives_per_level: int = 1,
        negative_pool_sampling_mode: str = "legacy",
        skip_missing_flat_negatives: bool = False,
        enzyme_feature_source_index_path: str | Path | None = None,
        match_enzyme_feature_source: bool = False,
        drop_source_unmatched_groups: bool = False,
        role_balanced_multiview: bool = False,
        role_balanced_views_per_query: int = 2,
        role_balanced_view_source_patterns: list[str] | tuple[str, ...] = ("same", "balanced"),
        role_balanced_max_candidates_per_level: int = 32,
        role_balanced_aux_view_fraction: float = 1.0,
        role_balanced_sampling_mode: str = "multiview",
        role_balanced_query_macro_fraction: float = 0.1,
        role_balanced_query_macro_pattern: str = "balanced",
        role_balanced_assignment_mode: str = "weighted_race",
    ) -> None:
        self.base_dataset = base_dataset
        self.manifest_path = Path(manifest_path)
        self.negative_pool = (
            load_split_negative_pool(negative_pool_path, str(negative_pool_split))
            if negative_pool_path is not None and negative_pool_split is not None
            else None
        )
        self.levels = [str(x) for x in levels]
        self.seed = int(seed)
        # A normal Python integer is copied into DataLoader workers. A shared
        # tensor lets persistent workers observe the parent process's epoch.
        self._shared_epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        self.negative_tier_loss_weight = float(negative_tier_loss_weight)
        self.drop_cross_geometry = bool(drop_cross_geometry)
        self.force_full_enzyme_mask = bool(force_full_enzyme_mask)
        self.data_source_label = str(data_source_label)
        self.return_groups = bool(return_groups)
        self.resample_negatives_by_epoch = bool(resample_negatives_by_epoch)
        self.negatives_per_level = int(negatives_per_level)
        if self.negatives_per_level < 1:
            raise ValueError("negatives_per_level must be at least 1")
        self.negative_pool_sampling_mode = str(negative_pool_sampling_mode).strip().lower()
        if self.negative_pool_sampling_mode not in {
            "legacy",
            "successive_ppswor_without_replacement",
        }:
            raise ValueError(
                "negative_pool_sampling_mode must be legacy or "
                "successive_ppswor_without_replacement"
            )
        if (
            self.negative_pool_sampling_mode == "successive_ppswor_without_replacement"
            and self.negative_pool is None
        ):
            raise ValueError("without-replacement variable-K sampling requires a negative pool")
        self.match_enzyme_feature_source = bool(match_enzyme_feature_source)
        self.drop_source_unmatched_groups = bool(drop_source_unmatched_groups)
        self.role_balanced_multiview = bool(role_balanced_multiview)
        self.role_balanced_views_per_query = int(role_balanced_views_per_query)
        self.role_balanced_view_source_patterns = tuple(
            str(pattern).strip().lower()
            for pattern in role_balanced_view_source_patterns
        )
        self.role_balanced_max_candidates_per_level = int(
            role_balanced_max_candidates_per_level
        )
        self.role_balanced_aux_view_fraction = float(role_balanced_aux_view_fraction)
        self.role_balanced_sampling_mode = str(role_balanced_sampling_mode).strip().lower()
        self.role_balanced_query_macro_fraction = float(role_balanced_query_macro_fraction)
        self.role_balanced_query_macro_pattern = str(
            role_balanced_query_macro_pattern
        ).strip().lower()
        self.role_balanced_assignment_mode = str(
            role_balanced_assignment_mode
        ).strip().lower()
        if self.role_balanced_multiview:
            if not self.return_groups:
                raise ValueError("role-balanced multiview sampling requires return_groups=true")
            if self.negatives_per_level != 1:
                raise ValueError("role-balanced multiview sampling requires exactly one negative per EC level")
            if self.levels != ["L1", "L2", "L3"]:
                raise ValueError("role-balanced multiview sampling requires levels=[L1,L2,L3]")
            if self.role_balanced_max_candidates_per_level < 1:
                raise ValueError("role_balanced_max_candidates_per_level must be positive")
            allowed_patterns = {"original", "same", "balanced", "mixed", "any", "different"}
            if self.role_balanced_sampling_mode == "multiview":
                if self.role_balanced_views_per_query < 1:
                    raise ValueError("role_balanced_views_per_query must be positive")
                if len(self.role_balanced_view_source_patterns) != self.role_balanced_views_per_query:
                    raise ValueError(
                        "role_balanced_view_source_patterns must contain one pattern per view"
                    )
                if not 0.0 <= self.role_balanced_aux_view_fraction <= 1.0:
                    raise ValueError("role_balanced_aux_view_fraction must be in [0,1]")
                invalid_patterns = sorted(
                    set(self.role_balanced_view_source_patterns) - allowed_patterns
                )
                if invalid_patterns:
                    raise ValueError(f"unsupported role-balanced source patterns: {invalid_patterns}")
            elif self.role_balanced_sampling_mode == "query_macro_rotation":
                if not 0.0 <= self.role_balanced_query_macro_fraction <= 1.0:
                    raise ValueError("role_balanced_query_macro_fraction must be in [0,1]")
                if self.role_balanced_query_macro_pattern not in allowed_patterns - {"original"}:
                    raise ValueError(
                        "role_balanced_query_macro_pattern must be one of "
                        "same, balanced, mixed, any, different"
                    )
            elif self.role_balanced_sampling_mode == "hybrid_one_tier":
                if self.role_balanced_views_per_query != 1:
                    raise ValueError(
                        "hybrid_one_tier sampling requires role_balanced_views_per_query=1"
                    )
            else:
                raise ValueError(
                    "role_balanced_sampling_mode must be multiview, "
                    "query_macro_rotation, or hybrid_one_tier"
                )
            allowed_assignment_modes = {"weighted_race", "convex_precomputed"}
            if self.role_balanced_assignment_mode not in allowed_assignment_modes:
                raise ValueError(
                    "role_balanced_assignment_mode must be weighted_race or convex_precomputed"
                )
            convex_patterns = self.role_balanced_view_source_patterns in {
                ("any",),
                ("original", "any"),
            }
            if self.role_balanced_assignment_mode == "convex_precomputed" and not (
                (
                    self.role_balanced_sampling_mode == "multiview"
                    and convex_patterns
                )
                or self.role_balanced_sampling_mode == "hybrid_one_tier"
            ):
                raise ValueError(
                    "convex_precomputed role assignment requires hybrid_one_tier, "
                    "or multiview with source_patterns=[any] or [original,any]"
                )
            if (
                self.role_balanced_sampling_mode == "hybrid_one_tier"
                and self.role_balanced_assignment_mode != "convex_precomputed"
            ):
                raise ValueError(
                    "hybrid_one_tier sampling requires convex_precomputed assignment"
                )
            if self.match_enzyme_feature_source:
                raise ValueError(
                    "role-balanced multiview sampling replaces legacy match_enzyme_feature_source"
                )
        # Clean role-balanced candidates come only from train positives. Modes
        # that deliberately retain original negatives also load the train row
        # from the existing manifest with the historical fixed K=1 rule.
        needs_original_manifest = self.role_balanced_multiview and (
            self.role_balanced_sampling_mode
            in {"query_macro_rotation", "hybrid_one_tier"}
            or "original" in self.role_balanced_view_source_patterns
        )
        self.manifest = (
            {}
            if self.role_balanced_multiview and not needs_original_manifest
            else self._load_manifest(self.manifest_path)
        )
        if self.drop_source_unmatched_groups and not self.match_enzyme_feature_source:
            raise ValueError(
                "drop_source_unmatched_groups requires match_enzyme_feature_source=true"
            )
        self.enzyme_feature_source_index_path = (
            Path(enzyme_feature_source_index_path)
            if enzyme_feature_source_index_path is not None
            else None
        )
        if self.match_enzyme_feature_source and self.enzyme_feature_source_index_path is None:
            raise ValueError(
                "match_enzyme_feature_source requires enzyme_feature_source_index_path"
            )
        self.enzyme_feature_sources = (
            self._load_feature_source_index(self.enzyme_feature_source_index_path)
            if self.enzyme_feature_source_index_path is not None
            else {}
        )
        if self.role_balanced_sampling_mode == "query_macro_rotation":
            source_patterns = (self.role_balanced_query_macro_pattern,)
        elif self.role_balanced_sampling_mode == "hybrid_one_tier":
            source_patterns = ("any",)
        else:
            source_patterns = self.role_balanced_view_source_patterns
        if self.role_balanced_multiview and any(
            pattern in {"same", "balanced", "different"}
            for pattern in source_patterns
        ) and not self.enzyme_feature_sources:
            raise ValueError(
                "role-balanced source-pattern views require enzyme_feature_source_index_path"
            )
        self._positive_ekey_by_work_id: dict[int, str] = {}
        if self.match_enzyme_feature_source:
            for base_idx in range(len(self.base_dataset)):
                self._positive_ekey_by_work_id.setdefault(
                    self._base_work_id(base_idx), self._base_ekey(base_idx)
                )
        self._base_indices = list(range(len(self.base_dataset)))
        self.source_match_stats: dict[str, Any] = {
            "raw_groups": len(self._base_indices),
            "retained_groups": len(self._base_indices),
            "dropped_groups": 0,
            "missing_positive_source": 0,
            "insufficient_by_level": {str(level): 0 for level in self.levels},
        }
        if self.match_enzyme_feature_source:
            self._initialize_source_matched_groups()
        self.role_balance_stats: dict[str, Any] = {}
        if self.role_balanced_multiview:
            self._initialize_role_balanced_training()
        self.q15_returns_groups = self.return_groups
        self.skip_missing_flat_negatives = bool(skip_missing_flat_negatives)
        self._flat_slots: list[tuple[int, int, int]] | None = None
        self.flat_missing_counts: dict[str, int] = {}
        if not self.return_groups and (
            self.skip_missing_flat_negatives
            or self.negatives_per_level > 1
            or self.match_enzyme_feature_source
        ):
            self._flat_slots = self._build_flat_slots()

    def __len__(self) -> int:
        if self.return_groups:
            if self.role_balanced_multiview:
                return len(self._role_balanced_view_slots)
            return len(self._base_indices)
        if self._flat_slots is not None:
            return len(self._flat_slots)
        return len(self.base_dataset) * (1 + len(self.levels) * self.negatives_per_level)

    @staticmethod
    def _load_feature_source_index(path: Path) -> dict[str, str]:
        if not path.exists():
            raise FileNotFoundError(f"enzyme feature-source index does not exist: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("enzyme feature-source index must be a JSON object")
        raw_sources = payload.get("sources", payload)
        if not isinstance(raw_sources, dict):
            raise ValueError("enzyme feature-source index 'sources' must be a JSON object")
        sources: dict[str, str] = {}
        for raw_ekey, raw_source in raw_sources.items():
            if isinstance(raw_source, dict):
                raw_source = raw_source.get(
                    "site_only_parent_pocket_source",
                    raw_source.get("pocket_source", raw_source.get("source")),
                )
            if raw_source is None:
                continue
            ekey = str(raw_ekey).strip()
            source = str(raw_source).strip()
            if ekey and source:
                sources[ekey] = source
        return sources

    @staticmethod
    def _candidate_list(row: dict[str, Any], level: str) -> list[str]:
        candidates = row.get("candidates", row.get("negatives", row.get("negative_candidates", {})))
        raw: Any = None
        if isinstance(candidates, dict):
            raw = candidates.get(level)
        if raw is None:
            raw = row.get(level)
        if raw is None:
            raw = row.get(f"{level}_ekeys", row.get(f"{level}_candidates"))
        if raw is None:
            return []
        if isinstance(raw, str):
            return [raw] if raw.strip() else []
        if isinstance(raw, (list, tuple, np.ndarray)):
            return [str(x) for x in raw if str(x)]
        return [str(raw)]

    @classmethod
    def _load_manifest(cls, path: Path) -> dict[int, dict[str, list[str]]]:
        if not path.exists():
            raise FileNotFoundError(f"TS EC-negative manifest does not exist: {path}")
        out: dict[int, dict[str, list[str]]] = {}
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if "work_id" not in row:
                    continue
                work_id = int(row["work_id"])
                by_level: dict[str, list[str]] = {}
                for level in ("L1", "L2", "L3"):
                    items = cls._candidate_list(row, level)
                    if items:
                        by_level[level] = items
                if by_level:
                    out[work_id] = by_level
        return out

    def set_epoch(self, epoch: int) -> None:
        self._shared_epoch.fill_(int(epoch))
        if hasattr(self.base_dataset, "set_epoch"):
            self.base_dataset.set_epoch(epoch)  # type: ignore[attr-defined]

    def _root_dataset(self) -> Any:
        ds: Any = self.base_dataset
        while hasattr(ds, "dataset"):
            ds = ds.dataset
        return ds

    def _base_work_id(self, idx: int) -> int:
        ds: Any = self.base_dataset
        mapped_idx = int(idx)
        while isinstance(ds, Subset):
            mapped_idx = int(ds.indices[mapped_idx])
            ds = ds.dataset
        records = getattr(ds, "records", None)
        if records is not None and 0 <= mapped_idx < len(records):
            return int(records[mapped_idx]["work_id"])
        return int(self.base_dataset[idx]["work_id"])

    def _base_ekey(self, idx: int) -> str:
        ds: Any = self.base_dataset
        mapped_idx = int(idx)
        while isinstance(ds, Subset):
            mapped_idx = int(ds.indices[mapped_idx])
            ds = ds.dataset
        records = getattr(ds, "records", None)
        if records is not None and 0 <= mapped_idx < len(records):
            ekey = records[mapped_idx].get("ekey")
            if ekey is not None:
                return str(ekey)
        return str(self.base_dataset[idx]["ekey"])

    def _base_record(self, idx: int) -> dict[str, Any]:
        ds: Any = self.base_dataset
        mapped_idx = int(idx)
        while isinstance(ds, Subset):
            mapped_idx = int(ds.indices[mapped_idx])
            ds = ds.dataset
        records = getattr(ds, "records", None)
        if records is not None and 0 <= mapped_idx < len(records):
            return dict(records[mapped_idx])
        return dict(self.base_dataset[idx])

    @staticmethod
    def _parse_ec_levels(value: Any) -> tuple[str, str, str, str] | None:
        parts = [part.strip() for part in str(value or "").split(".")]
        if len(parts) < 4 or any(not part or part in {"-", "?", "nan", "None"} for part in parts[:4]):
            return None
        return tuple(parts[:4])  # type: ignore[return-value]

    @staticmethod
    def _reaction_left(value: Any) -> str:
        text = str(value or "").strip()
        if ">>" in text:
            return text.split(">>", 1)[0].strip()
        if text.count(">") == 2:
            return text.split(">", 1)[0].strip()
        return text

    def _fixed_original_manifest_ekey(self, work_id: int, level: str) -> str | None:
        """Return the historical manifest/FNV K=1 candidate at epoch zero."""

        candidates = self.manifest.get(int(work_id), {}).get(str(level), [])
        if not candidates:
            return None
        offset = _stable_u64(f"{self.seed}:0:{int(work_id)}:{level}") % len(candidates)
        return str(candidates[offset])

    def _initialize_role_balanced_training(self) -> None:
        """Build EC-tier pools from train positives and balance negative roles.

        Every enzyme and every known-positive exclusion comes from
        ``base_dataset``.  Since train_ts passes the train Subset here, held-out
        labels and the fixed validation/test manifest are outside this index.
        """

        all_base_indices = tuple(self._base_indices)
        entries: list[dict[str, Any]] = []
        ecs_by_ekey: dict[str, set[tuple[str, str, str, str]]] = {}
        known_by_reaction: dict[str, set[str]] = {}
        known_by_reactant: dict[str, set[str]] = {}
        positive_exposure: dict[str, int] = {}
        positive_source_exposure: dict[str, int] = {}
        for base_idx in self._base_indices:
            row = self._base_record(base_idx)
            ekey = str(row.get("ekey") or "").strip()
            ec = self._parse_ec_levels(row.get("ec_num"))
            if not ekey or ec is None:
                continue
            reaction = str(
                row.get("mapped")
                or row.get("mapped_reaction_smiles")
                or row.get("unmapped")
                or row.get("unmapped_reaction_smiles")
                or ""
            ).strip()
            reactant = self._reaction_left(reaction)
            reaction_key = reaction or f"work_id:{self._base_work_id(base_idx)}"
            reactant_key = reactant or reaction_key
            entries.append(
                {
                    "base_idx": int(base_idx),
                    "ekey": ekey,
                    "ec": ec,
                    "reaction_key": reaction_key,
                    "reactant_key": reactant_key,
                }
            )
            ecs_by_ekey.setdefault(ekey, set()).add(ec)
            known_by_reaction.setdefault(reaction_key, set()).add(ekey)
            known_by_reactant.setdefault(reactant_key, set()).add(ekey)
            positive_exposure[ekey] = positive_exposure.get(ekey, 0) + 1
            source = self.enzyme_feature_sources.get(ekey)
            if source is not None:
                positive_source_exposure[source] = positive_source_exposure.get(source, 0) + 1

        by_ec1: dict[tuple[str], set[str]] = {}
        by_ec2: dict[tuple[str, str], set[str]] = {}
        by_ec3: dict[tuple[str, str, str], set[str]] = {}
        by_ec4: dict[tuple[str, str, str, str], set[str]] = {}
        for ekey, ecs in ecs_by_ekey.items():
            for ec in ecs:
                by_ec1.setdefault((ec[0],), set()).add(ekey)
                by_ec2.setdefault((ec[0], ec[1]), set()).add(ekey)
                by_ec3.setdefault((ec[0], ec[1], ec[2]), set()).add(ekey)
                by_ec4.setdefault(ec, set()).add(ekey)

        known_exclusions_by_base_idx: dict[int, set[str]] = {}
        for entry in entries:
            exclude = set(known_by_reaction[entry["reaction_key"]])
            exclude.update(known_by_reactant[entry["reactant_key"]])
            exclude.add(str(entry["ekey"]))
            known_exclusions_by_base_idx[int(entry["base_idx"])] = exclude

        pools: dict[int, dict[str, list[str]]] = {}
        retained: list[int] = []
        missing_by_level = {level: 0 for level in self.levels}
        excluded_known_positive_occurrences = 0
        tier_pool_cache: dict[
            tuple[str, str, str, str], dict[str, tuple[str, ...]]
        ] = {}
        tier_pool_set_cache: dict[
            tuple[str, str, str, str], dict[str, set[str]]
        ] = {}
        for entry in entries:
            base_idx = int(entry["base_idx"])
            ec = entry["ec"]
            exclude = known_exclusions_by_base_idx[base_idx]
            if ec not in tier_pool_cache:
                raw_sets = {
                    "L1": by_ec1.get((ec[0],), set()) - by_ec2.get((ec[0], ec[1]), set()),
                    "L2": by_ec2.get((ec[0], ec[1]), set()) - by_ec3.get((ec[0], ec[1], ec[2]), set()),
                    "L3": by_ec3.get((ec[0], ec[1], ec[2]), set()) - by_ec4.get(ec, set()),
                }
                tier_pool_set_cache[ec] = raw_sets
                tier_pool_cache[ec] = {
                    level: tuple(sorted(values)) for level, values in raw_sets.items()
                }
            raw_pools = tier_pool_cache[ec]
            raw_pool_sets = tier_pool_set_cache[ec]
            by_level: dict[str, list[str]] = {}
            sufficient = True
            for level in self.levels:
                raw = raw_pools[str(level)]
                excluded_known_positive_occurrences += len(
                    raw_pool_sets[str(level)] & exclude
                )
                values: list[str] = []
                if raw:
                    work_id = self._base_work_id(base_idx)
                    start = _stable_u64(
                        f"{self.seed}:role-pool:{work_id}:{level}"
                    ) % len(raw)
                    for offset in range(len(raw)):
                        ekey = str(raw[(start + offset) % len(raw)])
                        if ekey in exclude:
                            continue
                        values.append(ekey)
                        if len(values) >= self.role_balanced_max_candidates_per_level:
                            break
                if not values:
                    missing_by_level[str(level)] += 1
                    sufficient = False
                by_level[str(level)] = values
            if sufficient:
                retained.append(base_idx)
                pools[base_idx] = by_level

        if self.role_balanced_sampling_mode == "query_macro_rotation":
            self._initialize_query_macro_rotation(
                all_base_indices=all_base_indices,
                pools=pools,
                known_exclusions_by_base_idx=known_exclusions_by_base_idx,
                positive_exposure=positive_exposure,
                positive_source_exposure=positive_source_exposure,
                missing_by_level=missing_by_level,
                excluded_known_positive_occurrences=excluded_known_positive_occurrences,
            )
            return

        original_selection: dict[int, dict[str, str]] = {}
        original_missing_by_level = {level: 0 for level in self.levels}
        original_known_positive_by_level = {level: 0 for level in self.levels}
        original_duplicate_tier_queries = 0
        hybrid_one_tier = self.role_balanced_sampling_mode == "hybrid_one_tier"
        dual_view_convex = (
            self.role_balanced_assignment_mode == "convex_precomputed"
            and self.role_balanced_view_source_patterns == ("original", "any")
        )
        if hybrid_one_tier or "original" in self.role_balanced_view_source_patterns:
            original_retained: list[int] = []
            original_candidates = (
                [int(entry["base_idx"]) for entry in entries]
                if dual_view_convex or hybrid_one_tier
                else retained
            )
            for base_idx in original_candidates:
                work_id = self._base_work_id(base_idx)
                exclusions = known_exclusions_by_base_idx[base_idx]
                selected_by_level: dict[str, str] = {}
                sufficient = True
                for level in self.levels:
                    selected = self._fixed_original_manifest_ekey(work_id, str(level))
                    if selected is None:
                        original_missing_by_level[str(level)] += 1
                        sufficient = False
                    elif selected in exclusions:
                        original_known_positive_by_level[str(level)] += 1
                        sufficient = False
                    else:
                        selected_by_level[str(level)] = selected
                if sufficient and len(set(selected_by_level.values())) != len(self.levels):
                    original_duplicate_tier_queries += 1
                    sufficient = False
                if sufficient:
                    original_retained.append(base_idx)
                    original_selection[base_idx] = selected_by_level
            retained = original_retained
            pools = {
                base_idx: pools[base_idx]
                for base_idx in retained
                if base_idx in pools
            }

        self._base_indices = retained
        self._role_balanced_pools = pools
        self._role_original_manifest_selection = original_selection
        self._role_known_positive_exclusions = known_exclusions_by_base_idx
        self._role_positive_exposure = positive_exposure
        self._role_positive_source_exposure = positive_source_exposure
        if hybrid_one_tier:
            view_slots = [(int(base_idx), 0) for base_idx in retained]
            view_counts = {"hybrid_one_tier": len(view_slots)}
            ordered_hybrid_queries = sorted(
                pools,
                key=lambda base_idx: (
                    _stable_u64(
                        f"{self.seed}:hybrid-tier-rank:"
                        f"{self._base_work_id(base_idx)}:{base_idx}"
                    ),
                    int(base_idx),
                ),
            )
            self._role_hybrid_tier_rank = {
                int(base_idx): int(rank)
                for rank, base_idx in enumerate(ordered_hybrid_queries)
            }
        else:
            has_original_view = "original" in self.role_balanced_view_source_patterns
            view_slots = []
            view_counts = {
                pattern: 0 for pattern in self.role_balanced_view_source_patterns
            }
            for base_idx in retained:
                for view_id, source_pattern in enumerate(
                    self.role_balanced_view_source_patterns
                ):
                    if source_pattern != "original" and base_idx not in pools:
                        continue
                    if (
                        has_original_view
                        and source_pattern != "original"
                        and not self._role_aux_view_selected(base_idx, view_id)
                    ):
                        continue
                    view_slots.append((base_idx, view_id))
                    view_counts[source_pattern] += 1
        self._role_balanced_view_slots = view_slots
        candidate_opportunities: dict[str, int] = {}
        source_pattern_fallback_slots = 0
        candidate_view_slots = (
            [(int(base_idx), 0, "any") for base_idx in pools]
            if hybrid_one_tier
            else [
                (
                    int(base_idx),
                    int(view_id),
                    self.role_balanced_view_source_patterns[int(view_id)],
                )
                for base_idx, view_id in view_slots
            ]
        )
        for base_idx, view_id, source_pattern in candidate_view_slots:
            if source_pattern == "original":
                continue
            for level in self.levels:
                base_candidates = list(pools[base_idx][str(level)])
                if source_pattern in {"same", "different"}:
                    pattern_candidates = self._role_candidate_pool(
                        base_idx, str(level), source_pattern
                    )
                    if not pattern_candidates:
                        source_pattern_fallback_slots += 1
                        pattern_candidates = base_candidates
                else:
                    # balanced/mixed views rotate source targets by epoch;
                    # every base candidate is an eligible opportunity.
                    pattern_candidates = base_candidates
                for ekey in pattern_candidates:
                    candidate_opportunities[ekey] = candidate_opportunities.get(ekey, 0) + 1
        self._role_candidate_opportunities = candidate_opportunities
        if self.role_balanced_assignment_mode == "convex_precomputed":
            self._initialize_role_convex_assignments()
        distinct_positive = len(positive_exposure)
        self.role_balance_stats = {
            "sampling_mode": self.role_balanced_sampling_mode,
            "assignment_mode": self.role_balanced_assignment_mode,
            "raw_train_queries": len(entries),
            "retained_train_queries": len(retained),
            "dropped_train_queries": len(entries) - len(retained),
            "views_per_query": 1 if hybrid_one_tier else self.role_balanced_views_per_query,
            "aux_view_fraction": 1.0 if hybrid_one_tier else self.role_balanced_aux_view_fraction,
            "max_candidates_per_level": self.role_balanced_max_candidates_per_level,
            "train_views": len(view_slots),
            "view_counts": view_counts,
            "source_patterns": (
                ["original", "any_one_tier"]
                if hybrid_one_tier
                else list(self.role_balanced_view_source_patterns)
            ),
            "train_positive_enzymes": distinct_positive,
            "candidate_enzymes": len({ekey for pools_by_level in pools.values() for values in pools_by_level.values() for ekey in values}),
            "balanced_eligible_queries": len(pools),
            "balanced_missing_queries": len(retained) - len(pools),
            "missing_by_level": missing_by_level,
            "known_positive_exclusions": excluded_known_positive_occurrences,
            "source_pattern_fallback_slots": source_pattern_fallback_slots,
            "positive_source_exposure": dict(sorted(positive_source_exposure.items())),
            "positive_exposure_min": min(positive_exposure.values(), default=0),
            "positive_exposure_max": max(positive_exposure.values(), default=0),
            "candidate_opportunity_min": min(candidate_opportunities.values(), default=0),
            "candidate_opportunity_max": max(candidate_opportunities.values(), default=0),
            "original_missing_by_level": original_missing_by_level,
            "original_known_positive_by_level": original_known_positive_by_level,
            "original_duplicate_tier_queries": original_duplicate_tier_queries,
            "hybrid_clean_level_counts_epoch0": (
                {
                    level: sum(
                        self._role_hybrid_clean_level(base_idx, epoch=0) == level
                        for base_idx in pools
                    )
                    for level in self.levels
                }
                if hybrid_one_tier
                else {}
            ),
            "hybrid_clean_negative_fraction": (
                float(len(pools)) / float(max(1, len(retained) * len(self.levels)))
                if hybrid_one_tier
                else 0.0
            ),
            "assignment_exposure_by_level": getattr(
                self, "_role_convex_assignment_stats", {}
            ),
        }

    def _initialize_query_macro_rotation(
        self,
        *,
        all_base_indices: tuple[int, ...],
        pools: dict[int, dict[str, list[str]]],
        known_exclusions_by_base_idx: dict[int, set[str]],
        positive_exposure: dict[str, int],
        positive_source_exposure: dict[str, int],
        missing_by_level: dict[str, int],
        excluded_known_positive_occurrences: int,
    ) -> None:
        """Keep one query slot and rotate a small balanced replacement macro-view."""

        original_selection: dict[int, dict[str, str]] = {}
        original_missing_by_level = {level: 0 for level in self.levels}
        retained: list[int] = []
        for base_idx in all_base_indices:
            work_id = self._base_work_id(base_idx)
            selected_by_level: dict[str, str] = {}
            for level in self.levels:
                selected = self._fixed_original_manifest_ekey(work_id, str(level))
                if selected is None:
                    original_missing_by_level[str(level)] += 1
                    break
                selected_by_level[str(level)] = selected
            if len(selected_by_level) == len(self.levels):
                retained.append(base_idx)
                original_selection[base_idx] = selected_by_level

        balanced_pools = {
            base_idx: pools[base_idx]
            for base_idx in retained
            if base_idx in pools
        }
        self._base_indices = retained
        self._role_balanced_pools = balanced_pools
        self._role_original_manifest_selection = original_selection
        self._role_known_positive_exclusions = known_exclusions_by_base_idx
        self._role_positive_exposure = positive_exposure
        self._role_positive_source_exposure = positive_source_exposure
        self._role_balanced_view_slots = [(base_idx, 0) for base_idx in retained]

        ordered = sorted(
            retained,
            key=lambda base_idx: (
                _stable_u64(
                    f"{self.seed}:query-macro-order:"
                    f"{self._base_work_id(base_idx)}:{self._base_ekey(base_idx)}"
                ),
                int(base_idx),
            ),
        )
        self._role_query_macro_rank = {
            base_idx: rank for rank, base_idx in enumerate(ordered)
        }
        self._role_query_macro_count = min(
            len(ordered),
            int(
                math.floor(
                    len(ordered) * self.role_balanced_query_macro_fraction + 0.5
                )
            ),
        )

        candidate_opportunities: dict[str, int] = {}
        source_pattern_fallback_slots = 0
        for base_idx in balanced_pools:
            for level in self.levels:
                base_candidates = list(balanced_pools[base_idx][str(level)])
                if self.role_balanced_query_macro_pattern in {"same", "different"}:
                    pattern_candidates = self._role_candidate_pool(
                        base_idx,
                        str(level),
                        self.role_balanced_query_macro_pattern,
                    )
                    if not pattern_candidates:
                        source_pattern_fallback_slots += 1
                        pattern_candidates = base_candidates
                else:
                    pattern_candidates = base_candidates
                for ekey in pattern_candidates:
                    candidate_opportunities[ekey] = (
                        candidate_opportunities.get(ekey, 0) + 1
                    )
        self._role_candidate_opportunities = candidate_opportunities

        scheduled_epoch0 = {
            base_idx
            for base_idx in retained
            if self._role_query_macro_scheduled(base_idx, epoch=0)
        }
        balanced_epoch0 = scheduled_epoch0 & set(balanced_pools)
        fallback_epoch0 = scheduled_epoch0 - balanced_epoch0
        balanced_fraction_epoch0 = (
            float(len(balanced_epoch0)) / float(len(retained)) if retained else 0.0
        )
        candidate_enzymes = {
            ekey
            for pools_by_level in balanced_pools.values()
            for values in pools_by_level.values()
            for ekey in values
        }
        self.role_balance_stats = {
            "sampling_mode": self.role_balanced_sampling_mode,
            "assignment_mode": self.role_balanced_assignment_mode,
            "raw_train_queries": len(all_base_indices),
            "retained_train_queries": len(retained),
            "dropped_train_queries": len(all_base_indices) - len(retained),
            "original_complete_queries": len(retained),
            "balanced_eligible_queries": len(balanced_pools),
            "balanced_missing_queries": len(retained) - len(balanced_pools),
            "views_per_query": 1,
            "aux_view_fraction": 0.0,
            "max_candidates_per_level": self.role_balanced_max_candidates_per_level,
            "train_views": len(retained),
            "view_counts": {
                "original": len(retained) - len(balanced_epoch0),
                self.role_balanced_query_macro_pattern: len(balanced_epoch0),
            },
            "source_patterns": ["original", self.role_balanced_query_macro_pattern],
            "query_macro_fraction": self.role_balanced_query_macro_fraction,
            "query_macro_requested_epoch0": len(scheduled_epoch0),
            "query_macro_balanced_epoch0": len(balanced_epoch0),
            "query_macro_fallback_original_epoch0": len(fallback_epoch0),
            "query_macro_balanced_fraction_epoch0": balanced_fraction_epoch0,
            "train_positive_enzymes": len(positive_exposure),
            "candidate_enzymes": len(candidate_enzymes),
            "missing_by_level": missing_by_level,
            "known_positive_exclusions": excluded_known_positive_occurrences,
            "source_pattern_fallback_slots": source_pattern_fallback_slots,
            "positive_source_exposure": dict(sorted(positive_source_exposure.items())),
            "positive_exposure_min": min(positive_exposure.values(), default=0),
            "positive_exposure_max": max(positive_exposure.values(), default=0),
            "candidate_opportunity_min": min(candidate_opportunities.values(), default=0),
            "candidate_opportunity_max": max(candidate_opportunities.values(), default=0),
            "original_missing_by_level": original_missing_by_level,
            "original_known_positive_by_level": {level: 0 for level in self.levels},
            "original_duplicate_tier_queries": 0,
        }

    def _role_query_macro_scheduled(self, base_idx: int, *, epoch: int) -> bool:
        count = int(getattr(self, "_role_query_macro_count", 0))
        total = len(getattr(self, "_role_query_macro_rank", {}))
        if count <= 0 or total <= 0:
            return False
        rank = self._role_query_macro_rank[int(base_idx)]
        return (rank - int(epoch) * count) % total < count

    def _role_query_macro_uses_balanced(self, base_idx: int) -> bool:
        epoch = int(self._shared_epoch.item()) if self.resample_negatives_by_epoch else 0
        return (
            int(base_idx) in self._role_balanced_pools
            and self._role_query_macro_scheduled(int(base_idx), epoch=epoch)
        )

    def _role_hybrid_clean_level(
        self,
        base_idx: int,
        *,
        epoch: int | None = None,
    ) -> str | None:
        rank = getattr(self, "_role_hybrid_tier_rank", {}).get(int(base_idx))
        if rank is None:
            return None
        if epoch is None:
            epoch = int(self._shared_epoch.item()) if self.resample_negatives_by_epoch else 0
        return str(self.levels[(int(rank) + int(epoch)) % len(self.levels)])

    def _role_aux_view_selected(self, base_idx: int, view_id: int) -> bool:
        fraction = self.role_balanced_aux_view_fraction
        if fraction <= 0.0:
            return False
        if fraction >= 1.0:
            return True
        work_id = self._base_work_id(base_idx)
        ekey = self._base_ekey(base_idx)
        draw = _stable_u64(
            f"{self.seed}:aux-view:{work_id}:{ekey}:{int(view_id)}"
        )
        return (float(draw) + 0.5) / float(2**64) < fraction

    def _role_candidate_pool(self, base_idx: int, level: str, source_pattern: str) -> list[str]:
        candidates = list(self._role_balanced_pools.get(int(base_idx), {}).get(str(level), []))
        if not candidates or source_pattern in {"any", "mixed", "balanced"}:
            return candidates
        positive = self._base_ekey(base_idx)
        positive_source = self.enzyme_feature_sources.get(positive)
        if positive_source is None:
            return candidates if source_pattern == "balanced" else []
        same = [ekey for ekey in candidates if self.enzyme_feature_sources.get(ekey) == positive_source]
        different = [ekey for ekey in candidates if self.enzyme_feature_sources.get(ekey) != positive_source]
        if source_pattern == "same":
            return same
        if source_pattern == "different":
            return different
        return candidates

    def _initialize_role_convex_assignments(self) -> None:
        """Precompute train-only tier assignments near positive-role exposure targets.

        A squared-deviation objective keeps feasible negative exposure near the
        train-positive marginal.  When a strict EC-tier pool makes that marginal
        infeasible, its linear marginal cost distributes the unavoidable excess
        instead of amplifying it through per-query probability normalization.
        Epoch changes only permute assigned candidate slots among queries with
        exactly the same candidate set, so every rotated assignment stays valid.
        """

        self._role_convex_signature_slots: dict[
            tuple[str, int], tuple[tuple[str, ...], int]
        ] = {}
        self._role_convex_query_positions: dict[
            tuple[int, str], tuple[tuple[str, int], int]
        ] = {}
        stats: dict[str, dict[str, float | int]] = {}
        # Convex exposure targets belong to the clean candidate slots. Fixed
        # manifest negatives do not participate in this assignment objective.
        if self.role_balanced_sampling_mode == "hybrid_one_tier":
            base_indices = sorted(self._role_balanced_pools)
        else:
            base_indices = [
                int(base_idx)
                for base_idx, view_id in self._role_balanced_view_slots
                if self.role_balanced_view_source_patterns[int(view_id)] == "any"
            ]

        def convex_candidates(base_idx: int, level: str) -> list[str]:
            candidates = list(self._role_balanced_pools[int(base_idx)][str(level)])
            if self.role_balanced_sampling_mode != "hybrid_one_tier":
                return candidates
            original = self._role_original_manifest_selection[int(base_idx)][str(level)]
            alternatives = [ekey for ekey in candidates if ekey != original]
            return alternatives or candidates

        for level in self.levels:
            level = str(level)
            candidate_union = {
                str(ekey)
                for base_idx in base_indices
                for ekey in convex_candidates(int(base_idx), level)
            }
            positive_total = sum(
                max(1, int(self._role_positive_exposure.get(ekey, 1)))
                for ekey in candidate_union
            )
            target_scale = float(len(base_indices)) / float(max(1, positive_total))
            targets = {
                ekey: target_scale
                * float(max(1, int(self._role_positive_exposure.get(ekey, 1))))
                for ekey in candidate_union
            }
            assigned: dict[str, int] = {}
            assigned_by_query: dict[int, str] = {}
            ordered_queries = sorted(
                base_indices,
                key=lambda base_idx: (
                    _stable_u64(
                        f"{self.seed}:convex-order:{level}:"
                        f"{self._base_work_id(base_idx)}:{base_idx}"
                    ),
                    int(base_idx),
                ),
            )
            for base_idx in ordered_queries:
                work_id = self._base_work_id(base_idx)
                candidates = convex_candidates(int(base_idx), level)
                selected = min(
                    candidates,
                    key=lambda ekey: (
                        2.0
                        * (
                            float(assigned.get(str(ekey), 0))
                            - float(targets[str(ekey)])
                        )
                        + 1.0,
                        _stable_u64(
                            f"{self.seed}:convex-tie:{level}:{work_id}:{ekey}"
                        ),
                        str(ekey),
                    ),
                )
                selected = str(selected)
                assigned[selected] = assigned.get(selected, 0) + 1
                assigned_by_query[int(base_idx)] = selected

            queries_by_signature: dict[tuple[str, ...], list[int]] = {}
            for base_idx in base_indices:
                signature = tuple(sorted(convex_candidates(int(base_idx), level)))
                queries_by_signature.setdefault(signature, []).append(int(base_idx))

            for signature_id, signature in enumerate(sorted(queries_by_signature)):
                signature_queries = sorted(
                    queries_by_signature[signature],
                    key=lambda base_idx: (
                        _stable_u64(
                            f"{self.seed}:convex-query-rank:{level}:"
                            f"{self._base_work_id(base_idx)}:{base_idx}"
                        ),
                        int(base_idx),
                    ),
                )
                occurrence: dict[str, int] = {}
                decorated_slots: list[tuple[int, str, int]] = []
                signature_token = ",".join(signature)
                for base_idx in signature_queries:
                    ekey = assigned_by_query[int(base_idx)]
                    occurrence_index = occurrence.get(ekey, 0)
                    occurrence[ekey] = occurrence_index + 1
                    decorated_slots.append(
                        (
                            _stable_u64(
                                f"{self.seed}:convex-slot:{level}:{signature_token}:"
                                f"{ekey}:{occurrence_index}"
                            ),
                            ekey,
                            occurrence_index,
                        )
                    )
                slots = tuple(
                    ekey
                    for _, ekey, _ in sorted(
                        decorated_slots,
                        key=lambda item: (item[0], item[1], item[2]),
                    )
                )
                signature_key = (level, int(signature_id))
                if len(slots) <= 1:
                    epoch_stride = 0
                else:
                    epoch_stride = 1 + int(
                        _stable_u64(
                            f"{self.seed}:convex-epoch-stride:{level}:{signature_token}"
                        )
                        % (len(slots) - 1)
                    )
                    while math.gcd(epoch_stride, len(slots)) != 1:
                        epoch_stride = 1 + epoch_stride % (len(slots) - 1)
                self._role_convex_signature_slots[signature_key] = (
                    slots,
                    int(epoch_stride),
                )
                for query_rank, base_idx in enumerate(signature_queries):
                    self._role_convex_query_positions[(int(base_idx), level)] = (
                        signature_key,
                        int(query_rank),
                    )

            exposure_values = sorted(assigned.values(), reverse=True)
            assigned_total = sum(exposure_values)
            stats[level] = {
                "target_scale": target_scale,
                "unique": len(exposure_values),
                "max": max(exposure_values, default=0),
                "top10_fraction": (
                    float(sum(exposure_values[:10])) / float(assigned_total)
                    if assigned_total
                    else 0.0
                ),
            }

        self._role_convex_assignment_stats = stats

    def _choose_role_convex_assignment(self, base_idx: int, level: str) -> str:
        signature_key, query_rank = self._role_convex_query_positions[
            (int(base_idx), str(level))
        ]
        slots, epoch_stride = self._role_convex_signature_slots[signature_key]
        epoch = int(self._shared_epoch.item()) if self.resample_negatives_by_epoch else 0
        slot_index = (int(query_rank) + int(epoch) * int(epoch_stride)) % len(slots)
        return str(slots[slot_index])

    def _choose_role_balanced_ekey(
        self,
        *,
        base_idx: int,
        level: str,
        view_id: int,
        source_pattern: str,
    ) -> str | None:
        if self.role_balanced_assignment_mode == "convex_precomputed":
            return self._choose_role_convex_assignment(base_idx, level)
        candidates = self._role_candidate_pool(base_idx, level, source_pattern)
        epoch = int(self._shared_epoch.item()) if self.resample_negatives_by_epoch else 0
        work_id = self._base_work_id(base_idx)
        if candidates and source_pattern in {"balanced", "mixed"}:
            by_source: dict[str, list[str]] = {}
            for ekey in candidates:
                source = self.enzyme_feature_sources.get(ekey)
                if source is not None:
                    by_source.setdefault(source, []).append(ekey)
            if by_source:
                # Match the train-positive source marginal instead of making
                # "different source" a negative-label shortcut.
                target_source = min(
                    by_source,
                    key=lambda source: self._weighted_race_key(
                        name=source,
                        weight=max(1, self._role_positive_source_exposure.get(source, 1)),
                        salt=f"source:{epoch}:{work_id}:{view_id}:{level}",
                    ),
                )
                candidates = by_source[target_source]
        if not candidates:
            # Source-pattern coverage is not always complete.  Preserve the
            # valid four-way view by falling back to the train-only tier pool.
            candidates = list(self._role_balanced_pools.get(int(base_idx), {}).get(str(level), []))
        if not candidates:
            return None
        offset = _stable_u64(f"{self.seed}:{epoch}:{work_id}:{view_id}:{level}") % len(candidates)
        rotated = candidates[offset:] + candidates[:offset]
        # Minimum (negative exposure / positive exposure) is an online-free,
        # deterministic role-balancing target.  The hash rotation resolves
        # ties without concentrating every query on the same enzyme.
        return min(
            rotated,
            key=lambda ekey: (
                self._role_balanced_sampling_key(
                    ekey,
                    epoch=epoch,
                    work_id=work_id,
                    view_id=view_id,
                    level=str(level),
                ),
                str(ekey),
            ),
        )

    def _role_balanced_sampling_key(
        self,
        ekey: str,
        *,
        epoch: int,
        work_id: int,
        view_id: int,
        level: str,
    ) -> float:
        """Weighted deterministic race targeting positive-role exposure.

        If an enzyme occurs ``w`` times as a train positive, its expected
        negative exposure is also proportional to ``w``.  This removes the
        extreme identity skew without changing the loss weights.
        """

        positive_target = max(1, int(self._role_positive_exposure.get(str(ekey), 1)))
        opportunity = max(1, int(self._role_candidate_opportunities.get(str(ekey), 1)))
        return self._weighted_race_key(
            name=str(ekey),
            weight=float(positive_target) / float(opportunity),
            salt=f"candidate:{epoch}:{work_id}:{view_id}:{level}",
        )

    def _weighted_race_key(self, *, name: str, weight: float, salt: str) -> float:
        raw = _stable_u64(f"{self.seed}:{salt}:{name}")
        uniform = (float(raw) + 1.0) / (float(2**64) + 1.0)
        return -math.log(uniform) / max(float(weight), 1e-12)

    def _candidate_pool(
        self,
        work_id: int,
        level: str,
        *,
        positive_ekey: str | None = None,
    ) -> list[str]:
        if self.negative_pool is not None:
            return list(self.negative_pool.candidate_ekeys(int(work_id), str(level)))
        candidates = self.manifest.get(int(work_id), {}).get(str(level), [])
        if not self.match_enzyme_feature_source:
            return candidates
        if positive_ekey is None:
            positive_ekey = self._positive_ekey_by_work_id.get(int(work_id))
        positive_source = self.enzyme_feature_sources.get(str(positive_ekey))
        if positive_source is None:
            return []
        return [
            str(ekey)
            for ekey in candidates
            if self.enzyme_feature_sources.get(str(ekey)) == positive_source
        ]

    def _initialize_source_matched_groups(self) -> None:
        retained: list[int] = []
        insufficient_by_level = {str(level): 0 for level in self.levels}
        missing_positive_source = 0
        for base_idx in self._base_indices:
            work_id = self._base_work_id(base_idx)
            positive_ekey = self._base_ekey(base_idx)
            if positive_ekey not in self.enzyme_feature_sources:
                missing_positive_source += 1
            sufficient = True
            for level in self.levels:
                candidates = self._candidate_pool(
                    work_id,
                    str(level),
                    positive_ekey=positive_ekey,
                )
                if len(candidates) < self.negatives_per_level:
                    insufficient_by_level[str(level)] += 1
                    sufficient = False
            if sufficient or not self.drop_source_unmatched_groups:
                retained.append(base_idx)
        self._base_indices = retained
        raw_groups = int(self.source_match_stats["raw_groups"])
        self.source_match_stats.update(
            {
                "retained_groups": len(retained),
                "dropped_groups": raw_groups - len(retained),
                "missing_positive_source": missing_positive_source,
                "insufficient_by_level": insufficient_by_level,
            }
        )

    def _build_flat_slots(self) -> list[tuple[int, int, int]]:
        slots: list[tuple[int, int, int]] = []
        missing_counts = {str(level): 0 for level in self.levels}
        for base_idx in self._base_indices:
            slots.append((base_idx, 0, 0))
            work_id = self._base_work_id(base_idx)
            positive_ekey = self._base_ekey(base_idx)
            for level_id, level in enumerate(self.levels, start=1):
                candidates = self._candidate_pool(
                    work_id,
                    str(level),
                    positive_ekey=positive_ekey,
                )
                if candidates:
                    for candidate_slot in range(min(self.negatives_per_level, len(candidates))):
                        slots.append((base_idx, level_id, candidate_slot))
                else:
                    missing_counts[str(level)] = missing_counts.get(str(level), 0) + 1
        self.flat_missing_counts = missing_counts
        return slots

    def _choose_ekeys(
        self,
        work_id: int,
        level: str,
        idx: int,
        *,
        count: int | None = None,
        positive_ekey: str | None = None,
    ) -> list[str]:
        epoch_key = int(self._shared_epoch.item()) if self.resample_negatives_by_epoch else 0
        requested = self.negatives_per_level if count is None else int(count)
        if (
            self.negative_pool is not None
            and self.negative_pool_sampling_mode
            == "successive_ppswor_without_replacement"
            and not self.match_enzyme_feature_source
        ):
            return list(
                self.negative_pool.select_ekeys(
                    seed=self.seed,
                    epoch=epoch_key,
                    work_id=work_id,
                    level=level,
                    count=requested,
                )
            )
        if self.negative_pool is not None and requested == 1 and not self.match_enzyme_feature_source:
            return [
                self.negative_pool.select_ekey(
                    seed=self.seed,
                    epoch=epoch_key,
                    work_id=work_id,
                    level=level,
                )
            ]
        candidates = self._candidate_pool(
            work_id,
            str(level),
            positive_ekey=positive_ekey,
        )
        if not candidates:
            return []
        take = min(max(requested, 0), len(candidates))
        if take == 0:
            return []
        if take == 1:
            # Reproducible epoch-keyed random draw, shared with the retrieval
            # baseline protocol.  Validation/test keep epoch zero; training
            # changes by epoch without depending on worker or DDP shard order.
            offset_key = f"{self.seed}:{epoch_key}:{work_id}:{level}"
            offset = _stable_u64(offset_key) % len(candidates)
            return [str(candidates[offset])]

        # Multi-negative legacy callers retain non-repeating cyclic blocks.
        offset_key = f"{self.seed}:0:{work_id}:{level}"
        offset = _stable_u64(offset_key) % len(candidates)
        start = (offset + epoch_key * take) % len(candidates)
        return [str(candidates[(start + slot) % len(candidates)]) for slot in range(take)]

    def _choose_ekey(self, work_id: int, level: str, idx: int) -> str | None:
        selected = self._choose_ekeys(work_id, level, idx, count=1)
        return selected[0] if selected else None

    def _load_enzyme(self, ekey: str) -> dict[str, np.ndarray]:
        root = self._root_dataset()
        encoder = getattr(root, "enzyme_encoder", None)
        if encoder is None or not hasattr(encoder, "load_cached"):
            raise AttributeError("base dataset does not expose enzyme_encoder.load_cached")
        return encoder.load_cached(str(ekey))

    def _negative_sample(self, positive: dict[str, Any], *, level: str, level_id: int, ekey: str, idx: int) -> dict[str, Any]:
        neg = dict(positive)
        enzyme = self._load_enzyme(ekey)
        e_res = np.asarray(enzyme["E_res_rep"], dtype=np.float32)
        e_pair = np.asarray(enzyme["E_pair_rep"], dtype=np.float32)
        e_mask = np.asarray(enzyme["E_pocket_mask"], dtype=np.bool_)
        e_global = np.asarray(
            enzyme.get("E_global_rep", e_res.mean(axis=0, dtype=np.float32)),
            dtype=np.float32,
        ).reshape(-1)
        if self.force_full_enzyme_mask:
            e_mask = np.ones((e_res.shape[0],), dtype=np.bool_)
        neg["ekey"] = str(ekey)
        neg["E_res_rep"] = e_res
        neg["E_pair_rep"] = e_pair
        neg["E_pocket_mask"] = e_mask
        neg["E_global_rep"] = e_global
        for key in ENZYME_GLOBAL_REP_KEYS[1:]:
            if key in enzyme:
                neg[key] = np.asarray(enzyme[key], dtype=np.float32).reshape(-1)
            else:
                neg.pop(key, None)
        for key in ENZYME_GLOBAL_META_KEYS:
            if key in enzyme:
                neg[key] = np.asarray(enzyme[key], dtype=np.float32).reshape(-1)
            else:
                neg.pop(key, None)
        for key in ENZYME_CONTEXT_KEYS:
            if key in enzyme:
                dtype = np.bool_ if key == "E_context_mask" else np.float32
                neg[key] = np.asarray(enzyme[key], dtype=dtype)
            else:
                neg.pop(key, None)
        for key in ENZYME_RESIDUE_FEATURE_KEYS:
            if key in enzyme:
                neg[key] = np.asarray(enzyme[key], dtype=np.float32)
            else:
                neg.pop(key, None)
        dual_global_enzyme_table = getattr(
            self._root_dataset(), "esm2_3b_enzyme_table", None
        )
        if dual_global_enzyme_table is not None:
            neg["E_esm2_3b_global_rep"] = dual_global_enzyme_table.get(str(ekey))
        neg["D_TS"] = np.asarray(positive["D_R"], dtype=np.float32).copy()
        if "R_xyz" in positive:
            neg["TS_xyz"] = np.asarray(positive["R_xyz"], dtype=np.float32).copy()
        if self.drop_cross_geometry:
            neg["D_RE"] = np.zeros(
                (int(np.asarray(positive["D_R"]).shape[0]), int(e_res.shape[0])),
                dtype=np.float32,
            )
        elif "E_coords" in enzyme and "R_xyz" in positive:
            root = self._root_dataset()
            scale = float(getattr(root, "distance_scale", 10.0))
            neg["D_RE"] = cross_distance(np.asarray(positive["R_xyz"], dtype=np.float32), np.asarray(enzyme["E_coords"], dtype=np.float32)) / scale
        neg["data_source"] = self.data_source_label
        neg["mix_source"] = self.data_source_label
        neg["sample_id"] = f"{positive.get('sample_id', positive.get('work_id', idx))}:neg:{level}:{ekey}"
        neg["ts_target_source"] = f"ec_negative_{level}"
        neg["ts_validation_tier"] = f"ec_negative_{level}"
        neg["tier_loss_weight"] = np.float32(self.negative_tier_loss_weight)
        neg["has_ts"] = True
        neg["has_enzyme"] = bool(e_mask.any())
        neg["enzyme_label_hash"] = np.int64(_stable_int_id(ekey))
        neg["reactant_copy_rmse_A"] = np.float32(0.0)
        for key in ("ts_candidate_D_hat", "ts_candidate_scalar_features", "has_ts_candidate"):
            neg.pop(key, None)
        root = self._root_dataset()
        if hasattr(root, "attach_ts_candidate_cache"):
            root.attach_ts_candidate_cache(neg, work_id=int(positive.get("work_id", idx)), ekey=str(ekey))
        neg["ts_contrastive_group_id"] = np.int64(_stable_int_id(f"{positive.get('work_id', idx)}:{idx}"))
        neg["ts_contrastive_is_positive"] = False
        neg["ts_contrastive_ec_level"] = str(level)
        neg["ts_contrastive_ec_level_id"] = np.int64(level_id)
        return neg

    def _positive_sample(self, idx: int) -> dict[str, Any]:
        positive = dict(self.base_dataset[idx])
        work_id = int(positive["work_id"])
        group_id = np.int64(_stable_int_id(f"{work_id}:{idx}"))
        positive["ts_contrastive_group_id"] = group_id
        positive["ts_contrastive_is_positive"] = True
        positive["ts_contrastive_ec_level"] = "positive"
        positive["ts_contrastive_ec_level_id"] = np.int64(0)
        if self.drop_cross_geometry and "D_RE" in positive:
            positive["D_RE"] = np.zeros_like(np.asarray(positive["D_RE"], dtype=np.float32))
        if self.force_full_enzyme_mask and "E_pocket_mask" in positive:
            positive["E_pocket_mask"] = np.ones_like(np.asarray(positive["E_pocket_mask"], dtype=np.bool_))
            e_res = np.asarray(positive.get("E_res_rep", []))
            positive["has_enzyme"] = bool(e_res.ndim >= 2 and e_res.shape[0] > 0)
        return positive

    def __getitem__(self, idx: int) -> list[dict[str, Any]] | dict[str, Any]:
        if not self.return_groups:
            if self._flat_slots is not None:
                base_idx, level_id, candidate_slot = self._flat_slots[int(idx)]
            else:
                n_slots = 1 + len(self.levels) * self.negatives_per_level
                base_idx = int(idx) // n_slots
                slot = int(idx) % n_slots
                if slot == 0:
                    level_id = 0
                    candidate_slot = 0
                else:
                    level_id = (slot - 1) // self.negatives_per_level + 1
                    candidate_slot = (slot - 1) % self.negatives_per_level
            positive = self._positive_sample(base_idx)
            if level_id == 0:
                return positive
            level = self.levels[level_id - 1]
            work_id = int(positive["work_id"])
            selected = self._choose_ekeys(
                work_id,
                str(level),
                base_idx,
                positive_ekey=str(positive["ekey"]),
            )
            if candidate_slot >= len(selected):
                if self.skip_missing_flat_negatives:
                    raise RuntimeError(f"missing EC-negative candidate for work_id={work_id} level={level}")
                # Missing candidates should be rare for the curated manifest.
                # Return the positive rather than crashing a long training job.
                return positive
            ekey = selected[candidate_slot]
            return self._negative_sample(positive, level=str(level), level_id=level_id, ekey=ekey, idx=base_idx)

        if self.role_balanced_multiview:
            base_idx, view_id = self._role_balanced_view_slots[int(idx)]
            positive = self._positive_sample(base_idx)
            work_id = int(positive["work_id"])
            clean_level: str | None = None
            if self.role_balanced_sampling_mode == "hybrid_one_tier":
                view_id = 0
                source_pattern = "hybrid_one_tier"
                clean_level = self._role_hybrid_clean_level(base_idx)
            elif self.role_balanced_sampling_mode == "query_macro_rotation":
                use_balanced = self._role_query_macro_uses_balanced(base_idx)
                source_pattern = (
                    self.role_balanced_query_macro_pattern if use_balanced else "original"
                )
                view_id = int(use_balanced)
            else:
                source_pattern = self.role_balanced_view_source_patterns[view_id]
            group_token = (
                "hybrid-one-tier"
                if self.role_balanced_sampling_mode == "hybrid_one_tier"
                else f"view:{view_id}"
            )
            group_id = np.int64(
                _stable_int_id(f"{work_id}:{base_idx}:{group_token}")
            )
            positive["ts_contrastive_group_id"] = group_id
            positive["ts_contrastive_view_id"] = np.int64(view_id)
            group = [positive]
            for level_id, level in enumerate(self.levels, start=1):
                if (
                    self.role_balanced_sampling_mode == "hybrid_one_tier"
                    and str(level) == clean_level
                ):
                    ekey = self._choose_role_balanced_ekey(
                        base_idx=base_idx,
                        level=str(level),
                        view_id=0,
                        source_pattern="any",
                    )
                elif source_pattern in {"original", "hybrid_one_tier"}:
                    ekey = self._role_original_manifest_selection[base_idx][str(level)]
                else:
                    ekey = self._choose_role_balanced_ekey(
                        base_idx=base_idx,
                        level=str(level),
                        view_id=view_id,
                        source_pattern=source_pattern,
                    )
                if ekey is None:
                    raise RuntimeError(
                        f"role-balanced train query lacks {level} candidate: work_id={work_id}"
                    )
                negative = self._negative_sample(
                    positive,
                    level=str(level),
                    level_id=level_id,
                    ekey=ekey,
                    idx=base_idx,
                )
                negative["ts_contrastive_group_id"] = group_id
                negative["ts_contrastive_view_id"] = np.int64(view_id)
                group.append(negative)
            return group

        base_idx = self._base_indices[int(idx)]
        positive = self._positive_sample(base_idx)
        work_id = int(positive["work_id"])
        group = [positive]
        for level_id, level in enumerate(self.levels, start=1):
            for ekey in self._choose_ekeys(
                work_id,
                str(level),
                base_idx,
                positive_ekey=str(positive["ekey"]),
            ):
                group.append(
                    self._negative_sample(
                        positive,
                        level=str(level),
                        level_id=level_id,
                        ekey=ekey,
                        idx=base_idx,
                    )
                )
        if (
            self.negative_pool_sampling_mode
            == "successive_ppswor_without_replacement"
            and not 6 <= len(group) <= 10
        ):
            raise RuntimeError(
                f"variable-K group must contain 6..10 actual candidates; "
                f"work_id={work_id} candidates={len(group)}"
            )
        return group


def build_external_q15_dataset(spec: dict[str, Any], *, default_split: str, default_task: str) -> Dataset:
    spec = dict(spec)
    dataset_type = str(spec.pop("type", spec.pop("dataset_type", ""))).lower()
    split = str(spec.pop("split", default_split))
    if dataset_type in {"ts_datahub", "dense", "dense_array", "q15_dense_array"}:
        return Q15DenseArrayDataset(
            records_csv=spec.pop("records_csv", None),
            root=spec.pop("root", None),
            split=split,
            source_datasets=spec.pop("source_datasets", None),
            max_atoms=int(spec.pop("max_atoms", 96)),
            max_records=spec.pop("max_records", None),
            distance_scale=float(spec.pop("distance_scale", 10.0)),
            include_ts=bool(spec.pop("include_ts", True)),
            include_product_distance=bool(spec.pop("include_product_distance", default_task == "product_geometry")),
            include_product_bonds=bool(spec.pop("include_product_bonds", default_task.startswith("product"))),
            require_product_bonds=bool(spec.pop("require_product_bonds", default_task.startswith("product"))),
            require_product_distance=bool(spec.pop("require_product_distance", default_task == "product_geometry")),
            unimol2_raw_feature_dir=spec.pop("unimol2_raw_feature_dir", None),
            tier_loss_weight=float(spec.pop("tier_loss_weight", spec.pop("loss_weight", 1.0))),
            data_source_label=str(spec.pop("data_source_label", "ts_datahub")),
        )
    if dataset_type in {"uspto_mit", "uspto", "uspto_product"}:
        return Q15USPTOProductDataset(
            csv_path=spec.pop("csv_path", None),
            root=spec.pop("root", "data/USPTO-MIT-480K-Mapped"),
            split=split,
            max_atoms=int(spec.pop("max_atoms", 96)),
            max_records=spec.pop("max_records", None),
            distance_scale=float(spec.pop("distance_scale", 10.0)),
            prefilter=bool(spec.pop("prefilter", True)),
            data_source_label=str(spec.pop("data_source_label", "uspto_mit")),
            tier_loss_weight=float(spec.pop("tier_loss_weight", spec.pop("loss_weight", 1.0))),
            product_reagent_condition=bool(spec.pop("product_reagent_condition", spec.pop("reagent_condition", False))),
            reagent_condition_max_atoms=int(spec.pop("reagent_condition_max_atoms", 96)),
            reagent_condition_feature_dir=spec.pop("reagent_condition_feature_dir", None),
            strict_getitem=bool(spec.pop("strict_getitem", False)),
            token_only=bool(spec.pop("token_only", False)),
        )
    raise ValueError(f"unsupported external dataset type: {dataset_type}")


def _pad_array(arr: np.ndarray, shape: tuple[int, ...], dtype: np.dtype | None = None) -> np.ndarray:
    out = np.zeros(shape, dtype=dtype or arr.dtype)
    slices = tuple(slice(0, min(arr.shape[i], shape[i])) for i in range(arr.ndim))
    out[slices] = arr[slices]
    return out


def q15_stage1_collate(samples: list[dict[str, Any]]) -> dict[str, torch.Tensor | list[Any]]:
    if not samples:
        raise ValueError("empty batch")
    bsz = len(samples)
    max_r = max(s["R_atom_rep"].shape[0] for s in samples)
    max_e = max(s["E_res_rep"].shape[0] for s in samples)
    r_atom_dim = max(s["R_atom_rep"].shape[-1] for s in samples)
    r_pair_dim = max(s["R_pair_rep"].shape[-1] for s in samples)
    e_res_dim = max(s["E_res_rep"].shape[-1] for s in samples)
    e_pair_dim = max(s["E_pair_rep"].shape[-1] for s in samples)
    batch_np: dict[str, np.ndarray] = {
        "R_atom_rep": np.zeros((bsz, max_r, r_atom_dim), dtype=np.float32),
        "R_pair_rep": np.zeros((bsz, max_r, max_r, r_pair_dim), dtype=np.float32),
        "R_atom_mask": np.zeros((bsz, max_r), dtype=np.bool_),
        "E_res_rep": np.zeros((bsz, max_e, e_res_dim), dtype=np.float32),
        "E_pair_rep": np.zeros((bsz, max_e, max_e, e_pair_dim), dtype=np.float32),
        "E_pocket_mask": np.zeros((bsz, max_e), dtype=np.bool_),
        "R_xyz": np.full((bsz, max_r, 3), np.nan, dtype=np.float32),
        "TS_xyz": np.full((bsz, max_r, 3), np.nan, dtype=np.float32),
        "D_R": np.full((bsz, max_r, max_r), 4.0, dtype=np.float32),
        "D_RE": np.full((bsz, max_r, max_e), 4.0, dtype=np.float32),
        "D_TS": np.zeros((bsz, max_r, max_r), dtype=np.float32),
        "RC_atom_mask": np.zeros((bsz, max_r), dtype=np.bool_),
        "tier_loss_weight": np.ones((bsz,), dtype=np.float32),
        "rmcd_geometry_quality_weight": np.ones((bsz,), dtype=np.float32),
        "ts_geometry_quality_weight": np.ones((bsz,), dtype=np.float32),
        "has_ts": np.zeros((bsz,), dtype=np.bool_),
        "has_valid_ts_geometry": np.zeros((bsz,), dtype=np.bool_),
        "validation_passed": np.zeros((bsz,), dtype=np.bool_),
        "energy_single_peak": np.zeros((bsz,), dtype=np.bool_),
        "selected_is_local_max": np.zeros((bsz,), dtype=np.bool_),
        "has_enzyme": np.zeros((bsz,), dtype=np.bool_),
        "enzyme_label_hash": np.zeros((bsz,), dtype=np.int64),
        "has_product_bond": np.zeros((bsz,), dtype=np.bool_),
        "has_ts_guidance": np.zeros((bsz,), dtype=np.bool_),
        "has_ts_candidate": np.zeros((bsz,), dtype=np.bool_),
    }
    has_dual_global = any(
        any(key in sample for key in DUAL_GLOBAL_REP_KEYS) for sample in samples
    )
    if has_dual_global:
        missing_dual_global = [
            (index, key)
            for index, sample in enumerate(samples)
            for key in DUAL_GLOBAL_REP_KEYS
            if key not in sample
        ]
        if missing_dual_global:
            raise KeyError(
                f"mixed or incomplete MolFormer/ESM2-3B features: {missing_dual_global[:8]}"
            )
    has_morgan = any(MORGAN_REP_KEY in sample for sample in samples)
    if has_morgan and any(MORGAN_REP_KEY not in sample for sample in samples):
        raise KeyError("mixed or incomplete Morgan reactant features")
    for key in (
        "R_global_rep",
        *ENZYME_GLOBAL_REP_KEYS,
        *ENZYME_GLOBAL_META_KEYS,
        *DUAL_GLOBAL_REP_KEYS,
        MORGAN_REP_KEY,
    ):
        vectors = [np.asarray(sample[key], dtype=np.float32).reshape(-1) for sample in samples if key in sample]
        if vectors:
            batch_np[key] = np.zeros((bsz, max(vector.shape[0] for vector in vectors)), dtype=np.float32)
    if any("E_site_head_prob" in sample for sample in samples):
        for index, sample in enumerate(samples):
            if "E_site_head_prob" not in sample:
                continue
            expected_shape = (int(sample["E_res_rep"].shape[0]), 2)
            actual_shape = tuple(np.asarray(sample["E_site_head_prob"]).shape)
            if actual_shape != expected_shape:
                raise ValueError(
                    f"E_site_head_prob must align with E_res_rep rows: "
                    f"sample={index}, shape={actual_shape}, expected={expected_shape}"
                )
        batch_np["E_site_head_prob"] = np.zeros((bsz, max_e, 2), dtype=np.float32)
    if any("E_pocket_indices" in sample for sample in samples):
        for index, sample in enumerate(samples):
            if "E_pocket_indices" not in sample:
                continue
            expected_shape = (int(sample["E_res_rep"].shape[0]),)
            actual_shape = tuple(np.asarray(sample["E_pocket_indices"]).shape)
            if actual_shape != expected_shape:
                raise ValueError(
                    "E_pocket_indices must align with E_res_rep rows: "
                    f"sample={index}, shape={actual_shape}, expected={expected_shape}"
                )
        batch_np["E_pocket_indices"] = np.zeros((bsz, max_e), dtype=np.float32)
    if any("E_awsem_residue_energy" in sample for sample in samples):
        for index, sample in enumerate(samples):
            if "E_awsem_residue_energy" not in sample:
                continue
            expected_shape = (int(sample["E_res_rep"].shape[0]), 3)
            actual_shape = tuple(np.asarray(sample["E_awsem_residue_energy"]).shape)
            if actual_shape != expected_shape:
                raise ValueError(
                    "E_awsem_residue_energy must align with E_res_rep rows: "
                    f"sample={index}, shape={actual_shape}, expected={expected_shape}"
                )
        batch_np["E_awsem_residue_energy"] = np.zeros((bsz, max_e, 3), dtype=np.float32)
    has_enzyme_context = any(any(key in sample for key in ENZYME_CONTEXT_KEYS) for sample in samples)
    if has_enzyme_context:
        missing_context = [
            (index, key)
            for index, sample in enumerate(samples)
            for key in ENZYME_CONTEXT_KEYS
            if key not in sample
        ]
        if missing_context:
            raise KeyError(f"mixed or incomplete hierarchical enzyme context: {missing_context[:8]}")
        context_dim = max(int(np.asarray(sample["E_context_rep"]).shape[-1]) for sample in samples)
        batch_np["E_context_rep"] = np.zeros(
            (bsz, ENZYME_CONTEXT_TOKEN_COUNT, context_dim),
            dtype=np.float32,
        )
        batch_np["E_context_mask"] = np.zeros(
            (bsz, ENZYME_CONTEXT_TOKEN_COUNT),
            dtype=np.bool_,
        )
        batch_np["E_context_meta"] = np.zeros(
            (bsz, ENZYME_CONTEXT_TOKEN_COUNT, ENZYME_CONTEXT_META_DIM),
            dtype=np.float32,
        )
    if any("D_P" in s for s in samples):
        batch_np["D_P"] = np.full((bsz, max_r, max_r), 4.0, dtype=np.float32)
    if any("D_TS_GUIDE" in s for s in samples):
        batch_np["D_TS_GUIDE"] = np.full((bsz, max_r, max_r), 4.0, dtype=np.float32)
    if any("ts_candidate_D_hat" in s for s in samples):
        batch_np["ts_candidate_D_hat"] = np.full((bsz, max_r, max_r), 4.0, dtype=np.float32)
    if any("ts_candidate_scalar_features" in s for s in samples):
        scalar_dim = max(
            int(np.asarray(s.get("ts_candidate_scalar_features", np.zeros((0,), dtype=np.float32))).reshape(-1).shape[0])
            for s in samples
        )
        batch_np["ts_candidate_scalar_features"] = np.zeros((bsz, max(1, scalar_dim)), dtype=np.float32)
    if any("P_xyz" in s for s in samples):
        batch_np["P_xyz"] = np.full((bsz, max_r, 3), np.nan, dtype=np.float32)
    if any("P_bond_type_matrix" in s for s in samples):
        batch_np["P_bond_type_matrix"] = np.zeros((bsz, max_r, max_r), dtype=np.int64)
        batch_np["bond_valid_mask"] = np.zeros((bsz, max_r, max_r), dtype=np.bool_)
    has_corrector_path = any(
        "corrector_path_supervision_mask" in sample for sample in samples
    )
    if has_corrector_path:
        path_frame_count = max(
            [
                int(np.asarray(sample["corrector_path_xyz_A"]).shape[0])
                for sample in samples
                if "corrector_path_xyz_A" in sample
            ]
            or [1]
        )
        batch_np["corrector_path_xyz_A"] = np.zeros(
            (bsz, path_frame_count, max_r, 3), dtype=np.float32
        )
        batch_np["corrector_path_delta"] = np.zeros(
            (bsz, path_frame_count, max_r, max_r), dtype=np.float32
        )
        batch_np["corrector_path_energy_eV"] = np.zeros(
            (bsz, path_frame_count), dtype=np.float32
        )
        batch_np["corrector_path_arc_A"] = np.zeros(
            (bsz, path_frame_count), dtype=np.float32
        )
        batch_np["corrector_path_frame_mask"] = np.zeros(
            (bsz, path_frame_count), dtype=np.bool_
        )
        batch_np["corrector_path_barrier_index"] = np.zeros(
            (bsz,), dtype=np.int64
        )
        batch_np["corrector_path_supervision_mask"] = np.zeros(
            (bsz,), dtype=np.bool_
        )
    has_ts_contrastive = any("ts_contrastive_group_id" in s for s in samples)
    if has_ts_contrastive:
        batch_np["ts_contrastive_group_id"] = np.zeros((bsz,), dtype=np.int64)
        batch_np["ts_contrastive_is_positive"] = np.ones((bsz,), dtype=np.bool_)
        batch_np["ts_contrastive_ec_level_id"] = np.zeros((bsz,), dtype=np.int64)
    optional_1d = ["atomic_number", "formal_charge", "product_formal_charge", "atom_map", "product_atom_present_mask"]
    for key in optional_1d:
        if any(key in s for s in samples):
            batch_np[key] = np.zeros((bsz, max_r), dtype=np.int64)
    if any("gasteiger_charge" in s for s in samples):
        batch_np["gasteiger_charge"] = np.zeros((bsz, max_r), dtype=np.float32)
    if any("R_node_attr" in s for s in samples):
        node_dim = max(s["R_node_attr"].shape[-1] for s in samples if "R_node_attr" in s)
        batch_np["R_node_attr"] = np.zeros((bsz, max_r, node_dim), dtype=np.int64)
    has_reactant_components = any("R_bond_type_matrix" in s for s in samples)
    if has_reactant_components:
        batch_np["R_bond_type_matrix"] = np.zeros((bsz, max_r, max_r), dtype=np.float32)
        batch_np["R_component_id"] = np.full((bsz, max_r), -1, dtype=np.int64)
        batch_np["R_component_atom_mask"] = np.zeros((bsz, max_r, max_r), dtype=np.bool_)
        batch_np["R_component_mass"] = np.zeros((bsz, max_r), dtype=np.float32)
        batch_np["R_component_atom_count"] = np.zeros((bsz, max_r), dtype=np.float32)
        batch_np["R_same_component_pair_mask"] = np.zeros((bsz, max_r, max_r), dtype=np.bool_)
        batch_np["R_component_pair_weight"] = np.zeros((bsz, max_r, max_r), dtype=np.float32)
        batch_np["R_component_atom_count_pair_weight"] = np.zeros((bsz, max_r, max_r), dtype=np.float32)
        batch_np["R_atom_mass"] = np.zeros((bsz, max_r), dtype=np.float32)
        batch_np["R_component_count"] = np.zeros((bsz,), dtype=np.int64)
        batch_np["R_intra_component_pair_count"] = np.zeros((bsz,), dtype=np.float32)
    if any("R_shortest_path_matrix" in s for s in samples):
        batch_np["R_shortest_path_matrix"] = np.full((bsz, max_r, max_r), 1.0e6, dtype=np.float32)
    unimol2_raw_keys = (
        "R_unimol2_src_token",
        "R_unimol2_src_pos",
        "R_unimol2_atom_feat",
        "R_unimol2_atom_mask",
        "R_unimol2_edge_feat",
        "R_unimol2_shortest_path",
        "R_unimol2_degree",
        "R_unimol2_pair_type",
        "R_unimol2_attn_bias",
    )
    include_unimol2_raw = any("R_unimol2_raw_available" in s or any(key in s for key in unimol2_raw_keys) for s in samples)
    if include_unimol2_raw:
        batch_np["R_unimol2_src_token"] = np.zeros((bsz, max_r), dtype=np.int64)
        batch_np["R_unimol2_src_pos"] = np.zeros((bsz, max_r, 3), dtype=np.float32)
        batch_np["R_unimol2_atom_feat"] = np.ones((bsz, max_r, 8), dtype=np.int64)
        batch_np["R_unimol2_atom_mask"] = np.zeros((bsz, max_r), dtype=np.bool_)
        batch_np["R_unimol2_edge_feat"] = np.ones((bsz, max_r, max_r, 3), dtype=np.int64)
        batch_np["R_unimol2_shortest_path"] = np.full((bsz, max_r, max_r), 510, dtype=np.int64)
        batch_np["R_unimol2_degree"] = np.ones((bsz, max_r), dtype=np.int64)
        batch_np["R_unimol2_pair_type"] = np.zeros((bsz, max_r, max_r, 2), dtype=np.int64)
        batch_np["R_unimol2_attn_bias"] = np.zeros((bsz, max_r + 1, max_r + 1), dtype=np.float32)
        batch_np["R_unimol2_raw_available"] = np.zeros((bsz,), dtype=np.bool_)

    work_ids: list[int] = []
    ekeys: list[str] = []
    ts_target_sources: list[str] = []
    ts_validation_tiers: list[str] = []
    path_files: list[str] = []
    validation_paths: list[str] = []
    product_feature_sources: list[str] = []
    sample_ids: list[str] = []
    data_sources: list[str] = []
    mix_sources: list[str] = []
    mapped_reaction_smiles: list[str] = []
    reactants_mapped: list[str] = []
    reagents_mapped: list[str] = []
    product_smiles_source_mapped: list[str] = []
    products_mapped: list[str] = []
    product_smiles_cached_targets: list[str] = []
    reactant_smiles_cached_sources: list[str] = []
    reactant_smiles_cached_token_atom_maps: list[tuple[tuple[int, ...], ...]] = []
    product_smiles_canonical_cache_used: list[bool] = []
    ts_contrastive_ec_levels: list[str] = []
    for i, sample in enumerate(samples):
        nr = sample["R_atom_rep"].shape[0]
        ne = sample["E_res_rep"].shape[0]
        work_ids.append(int(sample["work_id"]))
        ekeys.append(str(sample["ekey"]))
        ts_target_sources.append(str(sample.get("ts_target_source", "primary")))
        ts_validation_tiers.append(str(sample.get("ts_validation_tier", "missing")))
        path_files.append(str(sample.get("path_file", "")))
        validation_paths.append(str(sample.get("validation_path", "")))
        product_feature_sources.append(str(sample.get("product_feature_source", "")))
        sample_ids.append(str(sample.get("sample_id", sample.get("work_id", ""))))
        data_sources.append(str(sample.get("data_source", "enzyme_q15")))
        mix_sources.append(str(sample.get("mix_source", sample.get("data_source", "enzyme_q15"))))
        mapped_reaction_smiles.append(str(sample.get("mapped_reaction_smiles", "")))
        reactants_mapped.append(str(sample.get("reactants_mapped", "")))
        reagents_mapped.append(str(sample.get("reagents_mapped", "")))
        product_smiles_source_mapped.append(str(sample.get("product_smiles_source_mapped", "")))
        products_mapped.append(str(sample.get("products_mapped", "")))
        product_smiles_cached_targets.append(str(sample.get("product_smiles_cached_target", "")))
        reactant_smiles_cached_sources.append(str(sample.get("reactant_smiles_cached_source", "")))
        reactant_smiles_cached_token_atom_maps.append(
            tuple(
                tuple(int(atom_map) for atom_map in group)
                for group in sample.get("reactant_smiles_cached_token_atom_maps", ())
            )
        )
        product_smiles_canonical_cache_used.append(bool(sample.get("product_smiles_canonical_cache_used", False)))
        if has_ts_contrastive:
            batch_np["ts_contrastive_group_id"][i] = int(sample.get("ts_contrastive_group_id", 0))
            batch_np["ts_contrastive_is_positive"][i] = bool(sample.get("ts_contrastive_is_positive", True))
            batch_np["ts_contrastive_ec_level_id"][i] = int(sample.get("ts_contrastive_ec_level_id", 0))
            ts_contrastive_ec_levels.append(str(sample.get("ts_contrastive_ec_level", "positive")))
        ra_dim = sample["R_atom_rep"].shape[-1]
        rp_dim = sample["R_pair_rep"].shape[-1]
        er_dim = sample["E_res_rep"].shape[-1]
        ep_dim = sample["E_pair_rep"].shape[-1]
        batch_np["R_atom_rep"][i, :nr, :ra_dim] = sample["R_atom_rep"]
        batch_np["R_pair_rep"][i, :nr, :nr, :rp_dim] = sample["R_pair_rep"]
        batch_np["R_atom_mask"][i, :nr] = sample["R_atom_mask"]
        batch_np["E_res_rep"][i, :ne, :er_dim] = sample["E_res_rep"]
        batch_np["E_pair_rep"][i, :ne, :ne, :ep_dim] = sample["E_pair_rep"]
        batch_np["E_pocket_mask"][i, :ne] = sample["E_pocket_mask"]
        if "E_site_head_prob" in batch_np and "E_site_head_prob" in sample:
            batch_np["E_site_head_prob"][i, :ne] = sample["E_site_head_prob"]
        if "E_pocket_indices" in batch_np and "E_pocket_indices" in sample:
            batch_np["E_pocket_indices"][i, :ne] = sample["E_pocket_indices"]
        if "E_awsem_residue_energy" in batch_np and "E_awsem_residue_energy" in sample:
            batch_np["E_awsem_residue_energy"][i, :ne] = sample["E_awsem_residue_energy"]
        for key in (
            "R_global_rep",
            *ENZYME_GLOBAL_REP_KEYS,
            *ENZYME_GLOBAL_META_KEYS,
            *DUAL_GLOBAL_REP_KEYS,
            MORGAN_REP_KEY,
        ):
            if key in batch_np and key in sample:
                vector = np.asarray(sample[key], dtype=np.float32).reshape(-1)
                batch_np[key][i, : vector.shape[0]] = vector
        if has_enzyme_context:
            context = np.asarray(sample["E_context_rep"], dtype=np.float32)
            context_mask = np.asarray(sample["E_context_mask"], dtype=np.bool_)
            context_meta = np.asarray(sample["E_context_meta"], dtype=np.float32)
            if (
                context.shape[0] != ENZYME_CONTEXT_TOKEN_COUNT
                or context_mask.shape != (ENZYME_CONTEXT_TOKEN_COUNT,)
                or context_meta.shape != (ENZYME_CONTEXT_TOKEN_COUNT, ENZYME_CONTEXT_META_DIM)
            ):
                raise ValueError(
                    "hierarchical enzyme context must have shapes "
                    f"[16,C], [16], [16,6]; got {context.shape}, {context_mask.shape}, {context_meta.shape}"
                )
            batch_np["E_context_rep"][i, :, : context.shape[-1]] = context
            batch_np["E_context_mask"][i] = context_mask
            batch_np["E_context_meta"][i] = context_meta
        if "R_xyz" in sample:
            batch_np["R_xyz"][i, :nr] = sample["R_xyz"]
        if "TS_xyz" in sample:
            batch_np["TS_xyz"][i, :nr] = sample["TS_xyz"]
        batch_np["D_R"][i, :nr, :nr] = sample["D_R"]
        batch_np["D_RE"][i, :nr, :ne] = sample["D_RE"]
        batch_np["D_TS"][i, :nr, :nr] = sample["D_TS"]
        batch_np["RC_atom_mask"][i, :nr] = sample["RC_atom_mask"]
        batch_np["tier_loss_weight"][i] = float(sample.get("tier_loss_weight", 1.0))
        batch_np["rmcd_geometry_quality_weight"][i] = float(
            sample.get("rmcd_geometry_quality_weight", 1.0)
        )
        batch_np["ts_geometry_quality_weight"][i] = float(
            sample.get("ts_geometry_quality_weight", 1.0)
        )
        batch_np["has_ts"][i] = bool(sample.get("has_ts", True))
        batch_np["has_valid_ts_geometry"][i] = bool(
            sample.get("has_valid_ts_geometry", sample.get("has_ts", True))
        )
        batch_np["validation_passed"][i] = bool(sample.get("validation_passed", False))
        batch_np["energy_single_peak"][i] = bool(sample.get("energy_single_peak", False))
        batch_np["selected_is_local_max"][i] = bool(sample.get("selected_is_local_max", False))
        batch_np["has_enzyme"][i] = bool(sample.get("has_enzyme", False))
        batch_np["enzyme_label_hash"][i] = int(sample.get("enzyme_label_hash", 0))
        batch_np["has_product_bond"][i] = bool(sample.get("has_product_bond", "P_bond_type_matrix" in sample))
        batch_np["has_ts_guidance"][i] = bool(sample.get("has_ts_guidance", "D_TS_GUIDE" in sample))
        batch_np["has_ts_candidate"][i] = bool(sample.get("has_ts_candidate", "ts_candidate_D_hat" in sample))
        if "D_P" in batch_np and "D_P" in sample:
            batch_np["D_P"][i, :nr, :nr] = sample["D_P"]
        if "D_TS_GUIDE" in batch_np:
            if "D_TS_GUIDE" in sample:
                batch_np["D_TS_GUIDE"][i, :nr, :nr] = sample["D_TS_GUIDE"]
            else:
                batch_np["D_TS_GUIDE"][i, :nr, :nr] = sample["D_R"]
        if "ts_candidate_D_hat" in batch_np:
            if "ts_candidate_D_hat" in sample:
                batch_np["ts_candidate_D_hat"][i, :nr, :nr] = sample["ts_candidate_D_hat"]
            else:
                batch_np["ts_candidate_D_hat"][i, :nr, :nr] = sample["D_R"]
        if "ts_candidate_scalar_features" in batch_np and "ts_candidate_scalar_features" in sample:
            scalar = np.asarray(sample["ts_candidate_scalar_features"], dtype=np.float32).reshape(-1)
            batch_np["ts_candidate_scalar_features"][i, : min(scalar.shape[0], batch_np["ts_candidate_scalar_features"].shape[1])] = scalar[
                : batch_np["ts_candidate_scalar_features"].shape[1]
            ]
        if "P_xyz" in batch_np and "P_xyz" in sample:
            batch_np["P_xyz"][i, :nr] = sample["P_xyz"]
        if has_corrector_path:
            path_valid = bool(sample.get("corrector_path_supervision_mask", False))
            batch_np["corrector_path_supervision_mask"][i] = path_valid
            if path_valid:
                xyz_path = np.asarray(
                    sample["corrector_path_xyz_A"], dtype=np.float32
                )
                delta_path = np.asarray(
                    sample["corrector_path_delta"], dtype=np.float32
                )
                energy_path = np.asarray(
                    sample["corrector_path_energy_eV"], dtype=np.float32
                )
                arc_path = np.asarray(
                    sample["corrector_path_arc_A"], dtype=np.float32
                )
                frame_path = np.asarray(
                    sample["corrector_path_frame_mask"], dtype=np.bool_
                )
                n_frames = int(xyz_path.shape[0])
                if n_frames > int(batch_np["corrector_path_xyz_A"].shape[1]):
                    raise ValueError("corrector path frame count exceeds collate allocation")
                batch_np["corrector_path_xyz_A"][i, :n_frames, :nr] = xyz_path[
                    :n_frames, :nr
                ]
                batch_np["corrector_path_delta"][i, :n_frames, :nr, :nr] = (
                    delta_path[:n_frames, :nr, :nr]
                )
                batch_np["corrector_path_energy_eV"][i, :n_frames] = energy_path[
                    :n_frames
                ]
                batch_np["corrector_path_arc_A"][i, :n_frames] = arc_path[
                    :n_frames
                ]
                batch_np["corrector_path_frame_mask"][i, :n_frames] = frame_path[
                    :n_frames
                ]
                batch_np["corrector_path_barrier_index"][i] = int(
                    sample["corrector_path_barrier_index"]
                )
        if "P_bond_type_matrix" in batch_np and "P_bond_type_matrix" in sample:
            batch_np["P_bond_type_matrix"][i, :nr, :nr] = sample["P_bond_type_matrix"]
        if "bond_valid_mask" in batch_np and "bond_valid_mask" in sample:
            batch_np["bond_valid_mask"][i, :nr, :nr] = sample["bond_valid_mask"]
        for key in optional_1d:
            if key in batch_np and key in sample:
                batch_np[key][i, :nr] = sample[key]
        if "gasteiger_charge" in batch_np and "gasteiger_charge" in sample:
            batch_np["gasteiger_charge"][i, :nr] = sample["gasteiger_charge"]
        if "R_node_attr" in batch_np and "R_node_attr" in sample:
            nd = sample["R_node_attr"].shape[-1]
            batch_np["R_node_attr"][i, :nr, :nd] = sample["R_node_attr"]
        if "R_bond_type_matrix" in batch_np and "R_bond_type_matrix" in sample:
            batch_np["R_bond_type_matrix"][i, :nr, :nr] = sample["R_bond_type_matrix"]
            comp = reactant_component_features(
                sample["R_bond_type_matrix"],
                sample["R_atom_mask"],
                atomic_numbers=np.asarray(sample.get("atomic_number", np.ones((nr,), dtype=np.int64)))[:nr],
            )
            batch_np["R_component_id"][i, :nr] = comp["component_id"]
            batch_np["R_component_atom_mask"][i, :nr, :nr] = comp["component_atom_mask"]
            batch_np["R_component_mass"][i, :nr] = comp["component_mass"]
            batch_np["R_component_atom_count"][i, :nr] = comp["component_atom_count"]
            batch_np["R_same_component_pair_mask"][i, :nr, :nr] = comp["same_component_pair_mask"]
            batch_np["R_component_pair_weight"][i, :nr, :nr] = comp["component_pair_weight"]
            batch_np["R_component_atom_count_pair_weight"][i, :nr, :nr] = comp["component_atom_count_pair_weight"]
            batch_np["R_atom_mass"][i, :nr] = comp["atom_mass"]
            batch_np["R_component_count"][i] = int(comp["component_count"])
            batch_np["R_intra_component_pair_count"][i] = float(comp["intra_component_pair_count"])
        if "R_shortest_path_matrix" in batch_np and "R_shortest_path_matrix" in sample:
            batch_np["R_shortest_path_matrix"][i, :nr, :nr] = sample["R_shortest_path_matrix"]
        if include_unimol2_raw and bool(sample.get("R_unimol2_raw_available", False)):
            batch_np["R_unimol2_raw_available"][i] = True
            batch_np["R_unimol2_src_token"][i, :nr] = sample["R_unimol2_src_token"][:nr]
            batch_np["R_unimol2_src_pos"][i, :nr] = sample["R_unimol2_src_pos"][:nr]
            batch_np["R_unimol2_atom_feat"][i, :nr] = sample["R_unimol2_atom_feat"][:nr]
            batch_np["R_unimol2_atom_mask"][i, :nr] = sample["R_unimol2_atom_mask"][:nr]
            batch_np["R_unimol2_edge_feat"][i, :nr, :nr] = sample["R_unimol2_edge_feat"][:nr, :nr]
            batch_np["R_unimol2_shortest_path"][i, :nr, :nr] = sample["R_unimol2_shortest_path"][:nr, :nr]
            batch_np["R_unimol2_degree"][i, :nr] = sample["R_unimol2_degree"][:nr]
            batch_np["R_unimol2_pair_type"][i, :nr, :nr] = sample["R_unimol2_pair_type"][:nr, :nr]
            attn = sample["R_unimol2_attn_bias"][: nr + 1, : nr + 1]
            batch_np["R_unimol2_attn_bias"][i, : attn.shape[0], : attn.shape[1]] = attn

    batch: dict[str, torch.Tensor | list[Any]] = {
        key: torch.from_numpy(value) if value.dtype != np.bool_ else torch.from_numpy(value.astype(np.bool_))
        for key, value in batch_np.items()
    }
    batch["work_id"] = work_ids
    batch["ekey"] = ekeys
    batch["ts_target_source"] = ts_target_sources
    batch["ts_validation_tier"] = ts_validation_tiers
    batch["path_file"] = path_files
    batch["validation_path"] = validation_paths
    batch["sample_id"] = sample_ids
    batch["data_source"] = data_sources
    batch["mix_source"] = mix_sources
    if any("product_feature_source" in sample for sample in samples):
        batch["product_feature_source"] = product_feature_sources
    if any("mapped_reaction_smiles" in sample for sample in samples):
        batch["mapped_reaction_smiles"] = mapped_reaction_smiles
    if any("reactants_mapped" in sample for sample in samples):
        batch["reactants_mapped"] = reactants_mapped
    if any("reagents_mapped" in sample for sample in samples):
        batch["reagents_mapped"] = reagents_mapped
    if any("product_smiles_source_mapped" in sample for sample in samples):
        batch["product_smiles_source_mapped"] = product_smiles_source_mapped
    if any("products_mapped" in sample for sample in samples):
        batch["products_mapped"] = products_mapped
    if any("product_smiles_cached_target" in sample for sample in samples):
        batch["product_smiles_cached_target"] = product_smiles_cached_targets
    if any("reactant_smiles_cached_source" in sample for sample in samples):
        batch["reactant_smiles_cached_source"] = reactant_smiles_cached_sources
    if any("reactant_smiles_cached_token_atom_maps" in sample for sample in samples):
        batch["reactant_smiles_cached_token_atom_maps"] = reactant_smiles_cached_token_atom_maps
    if any("product_smiles_canonical_cache_used" in sample for sample in samples):
        batch["product_smiles_canonical_cache_used"] = torch.tensor(
            product_smiles_canonical_cache_used,
            dtype=torch.bool,
        )
    if has_ts_contrastive:
        batch["ts_contrastive_ec_level"] = ts_contrastive_ec_levels
    return batch


def q15_stage1_group_collate(groups: list[Any]) -> dict[str, torch.Tensor | list[Any]]:
    """Collate datasets that return a positive sample plus grouped negatives."""
    flat: list[dict[str, Any]] = []
    group_ptr = [0]
    for item in groups:
        if isinstance(item, (list, tuple)):
            flat.extend(dict(sample) for sample in item)
            group_ptr.append(group_ptr[-1] + len(item))
        else:
            flat.append(dict(item))
            group_ptr.append(group_ptr[-1] + 1)
    batch = q15_stage1_collate(flat)
    batch["ts_contrastive_group_ptr"] = torch.tensor(group_ptr, dtype=torch.long)
    return batch
