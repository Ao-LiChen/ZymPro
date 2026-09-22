from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from zympro.training.packed_features import PackedFeatureStore


_ATOM_MAP_RE = re.compile(r"\[[^\[\]]*:(\d+)\]")


def _global_vector(value: Any, *, key: str, source: Path) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float32).reshape(-1)
    if vector.size == 0:
        raise ValueError(f"empty {key} in feature file {source}")
    return vector


def _explicit_global_vector(path: Path, key: str) -> np.ndarray | None:
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as explicit:
        if key not in explicit.files:
            return None
        return _global_vector(explicit[key], key=key, source=path)


class AtomMapAlignmentError(ValueError):
    """Raised when a UniMol source axis cannot be aligned to the molecule axis."""

    def __init__(self, message: str, diagnostics: dict[str, Any]) -> None:
        self.diagnostics = dict(diagnostics)
        super().__init__(f"{message}; diagnostics={self.diagnostics}")


def mapped_smiles_atom_maps(smiles: Any) -> np.ndarray:
    """Return positive atom maps in bracket-token order, matching cached UniMol atoms."""

    if isinstance(smiles, np.ndarray):
        smiles = smiles.reshape(-1)[0] if smiles.size else ""
    if isinstance(smiles, bytes):
        smiles = smiles.decode("utf-8", errors="ignore")
    return np.asarray([int(match.group(1)) for match in _ATOM_MAP_RE.finditer(str(smiles))], dtype=np.int64)


def build_atom_map_axis_permutation(
    source_maps: np.ndarray,
    target_maps: np.ndarray,
    *,
    source_atomic_numbers: np.ndarray | None = None,
    target_atomic_numbers: np.ndarray | None = None,
    work_id: int | str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build ``perm[target_index] = source_index`` with strict map/element checks."""

    source = np.asarray(source_maps, dtype=np.int64).reshape(-1)
    target = np.asarray(target_maps, dtype=np.int64).reshape(-1)
    diagnostics: dict[str, Any] = {
        "work_id": None if work_id is None else int(work_id),
        "source_count": int(source.size),
        "target_count": int(target.size),
        "source_maps": source.tolist(),
        "target_maps": target.tolist(),
    }

    def fail(reason: str) -> None:
        diagnostics["reason"] = reason
        raise AtomMapAlignmentError("invalid UniMol-to-molecule atom-map alignment", diagnostics)

    if source.size == 0 or target.size == 0:
        fail("empty_atom_maps")
    if source.shape != target.shape:
        fail("atom_count_mismatch")
    if bool(np.any(source <= 0)) or bool(np.any(target <= 0)):
        fail("nonpositive_atom_map")
    source_unique, source_counts = np.unique(source, return_counts=True)
    target_unique, target_counts = np.unique(target, return_counts=True)
    source_duplicates = source_unique[source_counts > 1]
    target_duplicates = target_unique[target_counts > 1]
    if source_duplicates.size or target_duplicates.size:
        diagnostics["source_duplicates"] = source_duplicates.tolist()
        diagnostics["target_duplicates"] = target_duplicates.tolist()
        fail("nonunique_atom_map")
    if set(source.tolist()) != set(target.tolist()):
        diagnostics["missing_from_source"] = sorted(set(target.tolist()) - set(source.tolist()))
        diagnostics["missing_from_target"] = sorted(set(source.tolist()) - set(target.tolist()))
        fail("atom_map_set_mismatch")

    source_index = {int(atom_map): idx for idx, atom_map in enumerate(source.tolist())}
    permutation = np.asarray([source_index[int(atom_map)] for atom_map in target.tolist()], dtype=np.int64)
    diagnostics["permutation_target_to_source"] = permutation.tolist()
    diagnostics["reordered"] = bool(not np.array_equal(permutation, np.arange(target.size, dtype=np.int64)))

    if source_atomic_numbers is not None or target_atomic_numbers is not None:
        if source_atomic_numbers is None or target_atomic_numbers is None:
            fail("missing_atomic_numbers")
        source_z = np.asarray(source_atomic_numbers, dtype=np.int64).reshape(-1)
        target_z = np.asarray(target_atomic_numbers, dtype=np.int64).reshape(-1)
        diagnostics["source_atomic_number_count"] = int(source_z.size)
        diagnostics["target_atomic_number_count"] = int(target_z.size)
        if source_z.shape != source.shape or target_z.shape != target.shape:
            fail("atomic_number_count_mismatch")
        aligned_source_z = source_z[permutation]
        if not np.array_equal(aligned_source_z, target_z):
            mismatch = np.flatnonzero(aligned_source_z != target_z)
            diagnostics["element_mismatch_target_indices"] = mismatch.tolist()
            diagnostics["aligned_source_atomic_numbers"] = aligned_source_z.tolist()
            diagnostics["target_atomic_numbers"] = target_z.tolist()
            fail("element_mismatch")

    diagnostics["reason"] = "ok"
    return permutation, diagnostics


def _reorder_unimol_graph_axis(
    features: dict[str, np.ndarray],
    source_axis_keys: set[str],
    permutation: np.ndarray,
) -> None:
    """Reorder only registered UniMol/graph tensors; molecule tensors are excluded."""

    permutation = np.asarray(permutation, dtype=np.int64)
    n_atoms = int(permutation.size)
    inverse = np.empty_like(permutation)
    inverse[permutation] = np.arange(n_atoms, dtype=np.int64)
    updates: dict[str, np.ndarray] = {}
    for key in tuple(source_axis_keys):
        if key not in features:
            continue
        value = np.asarray(features[key])
        if key.endswith("edge_index"):
            if value.ndim != 2 or value.shape[0] != 2:
                raise ValueError(f"{key} must have shape [2, num_edges], got {value.shape}")
            if value.size and (int(value.min()) < 0 or int(value.max()) >= n_atoms):
                raise ValueError(f"{key} contains an atom index outside [0, {n_atoms})")
            updates[key] = inverse[value.astype(np.int64, copy=False)]
        elif key.endswith("edge_attr"):
            # Edge attributes retain their row order; transformed edge_index values
            # continue to address the same edges.
            continue
        elif key.endswith("attn_bias") and value.ndim >= 2 and value.shape[:2] == (n_atoms + 1, n_atoms + 1):
            with_cls = np.concatenate((np.zeros((1,), dtype=np.int64), permutation + 1))
            updates[key] = value[np.ix_(with_cls, with_cls)]
        elif value.ndim >= 2 and value.shape[0] == n_atoms and value.shape[1] == n_atoms:
            updates[key] = value[np.ix_(permutation, permutation)]
        elif value.ndim >= 1 and value.shape[0] == n_atoms:
            updates[key] = value[permutation]
    features.update(updates)


@dataclass
class FrozenReactantConfig:
    unimol_output_dir: str | Path
    graph_feature_dir: str | Path | None = None
    molecule_feature_dir: str | Path | None = None
    packed_feature_lmdb: str | Path | None = None
    allow_on_the_fly: bool = False
    require_molecule_reactant_xyz: bool = False
    align_unimol_to_molecule_atom_map: bool = False
    strict_unimol_atom_map_alignment: bool = True
    include_product_fields: bool = True


class FrozenReactantUniMolEncoder(nn.Module):
    """Frozen UniMolV2 reactant feature loader.

    The production path is cached NPZ files generated by
    scripts/run_unimol2_reactant_model_outputs.py. The optional on-the-fly
    hook is deliberately separated from the trainable model and must be called
    under eval/no_grad if implemented later.
    """

    def __init__(self, cfg: FrozenReactantConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.unimol_output_dir = Path(cfg.unimol_output_dir)
        self.graph_feature_dir = Path(cfg.graph_feature_dir) if cfg.graph_feature_dir else None
        self.molecule_feature_dir = Path(cfg.molecule_feature_dir) if cfg.molecule_feature_dir else None
        self.packed_store = PackedFeatureStore(cfg.packed_feature_lmdb) if cfg.packed_feature_lmdb else None
        self.requires_grad_(False)
        self.eval()

    def forward(self, work_id: int | str) -> dict[str, np.ndarray]:
        return self.load_cached(work_id)

    @torch.no_grad()
    def load_cached(self, work_id: int | str) -> dict[str, np.ndarray]:
        packed_unimol = self.packed_store.load_npz("unimol", int(work_id)) if self.packed_store is not None else None
        path = self.unimol_output_dir / f"{int(work_id)}.npz"
        if packed_unimol is None and not path.exists():
            if self.cfg.allow_on_the_fly:
                return self.extract_on_the_fly(work_id)
            raise FileNotFoundError(f"missing UniMolV2 cached reactant features: {path}")
        z = packed_unimol if packed_unimol is not None else np.load(path, allow_pickle=False)
        atomic_reprs = np.asarray(z["atomic_reprs"], dtype=np.float32)
        r_global = (
            _global_vector(z["cls_repr"], key="cls_repr", source=path)
            if "cls_repr" in z.files
            else None
        )
        if r_global is None and packed_unimol is not None:
            # Packed caches may predate the global field while the canonical
            # per-sample cache has already been regenerated.
            r_global = _explicit_global_vector(path, "cls_repr")
        if r_global is None:
            r_global = atomic_reprs.mean(axis=0, dtype=np.float32)
        symbol_key = "atomic_symbol" if "atomic_symbol" in z.files else "atomic_symbol_token"
        out: dict[str, np.ndarray] = {
            "R_atom_rep": atomic_reprs,
            "R_pair_rep": np.asarray(z["pair_repr"], dtype=np.float32),
            "R_atom_mask": np.ones(int(atomic_reprs.shape[0]), dtype=np.bool_),
            "R_atomic_symbol": np.asarray(z[symbol_key], dtype=np.int64),
            "R_global_rep": r_global.astype(np.float32, copy=False),
        }
        if self.graph_feature_dir:
            packed_graph = self.packed_store.load_npz("graph", int(work_id)) if self.packed_store is not None else None
            graph_path = self.graph_feature_dir / f"{int(work_id)}.npz"
            if packed_graph is not None or graph_path.exists():
                g = packed_graph if packed_graph is not None else np.load(graph_path, allow_pickle=False)
                for key in (
                    "node_attr",
                    "edge_index",
                    "edge_attr",
                    "atom_feat",
                    "atom_mask",
                    "edge_feat",
                    "shortest_path",
                    "degree",
                    "pair_type",
                    "attn_bias",
                ):
                    if key in g:
                        out[f"R_{key}"] = np.asarray(g[key])
        source_axis_keys = set(out)
        loaded_molecule_path: Path | None = None
        molecule_has_valid_reactant_xyz = False
        molecule_reactant_maps: np.ndarray | None = None
        molecule_reactant_atomic_numbers: np.ndarray | None = None
        atom_axis_permutation: np.ndarray | None = None
        if self.molecule_feature_dir:
            mol_path = self.molecule_feature_dir / f"{int(work_id)}.npz"
            # Explicit molecule files are allowed to overlay packed Product
            # features, e.g. to provide FlowDock/GSM-aligned reactant_xyz.
            packed_mol = None if mol_path.exists() else (
                self.packed_store.load_npz("molecule", int(work_id)) if self.packed_store is not None else None
            )
            if packed_mol is not None or mol_path.exists():
                loaded_molecule_path = mol_path if mol_path.exists() else None
                m = np.load(mol_path, allow_pickle=False) if mol_path.exists() else packed_mol
                key_map = {
                    "reactant_atom_nums": "atomic_number",
                    "reactant_map_nums": "atom_map",
                    "reactant_formal_charges": "formal_charge",
                    "reactant_gasteiger_charges": "gasteiger_charge",
                    "reactant_bond_type_matrix": "R_bond_type_matrix",
                    "reactant_shortest_path_matrix": "R_shortest_path_matrix",
                    "reactant_xyz": "R_xyz",
                }
                if self.cfg.include_product_fields:
                    key_map.update(
                        {
                            "product_map_nums": "product_atom_map",
                            "product_formal_charges": "product_formal_charge",
                            "product_bond_type_matrix": "P_bond_type_matrix",
                            "product_shortest_path_matrix": "P_shortest_path_matrix",
                            "product_xyz": "P_xyz",
                        }
                    )
                for src, dst in key_map.items():
                    if src in m:
                        value = np.asarray(m[src])
                        if src in {"reactant_xyz", "product_xyz"} and (
                            value.ndim != 2 or value.shape[-1] != 3 or value.shape[0] == 0
                        ):
                            continue
                        if src == "reactant_xyz":
                            molecule_has_valid_reactant_xyz = True
                        out[dst] = value
                if "reactant_map_nums" in m:
                    molecule_reactant_maps = np.asarray(m["reactant_map_nums"], dtype=np.int64)
                if "reactant_atom_nums" in m:
                    molecule_reactant_atomic_numbers = np.asarray(m["reactant_atom_nums"], dtype=np.int64)
                if hasattr(m, "close"):
                    m.close()
        if self.cfg.align_unimol_to_molecule_atom_map:
            diagnostics: dict[str, Any]
            try:
                if molecule_reactant_maps is None:
                    raise AtomMapAlignmentError(
                        "missing molecule reactant_map_nums for atom-axis alignment",
                        {"work_id": int(work_id), "reason": "missing_target_atom_maps"},
                    )
                if "reactant_smiles" not in z.files:
                    raise AtomMapAlignmentError(
                        "missing UniMol reactant_smiles for atom-axis alignment",
                        {"work_id": int(work_id), "reason": "missing_source_reactant_smiles"},
                    )
                source_atomic_numbers = (
                    np.asarray(z["atomic_symbol"], dtype=np.int64) if "atomic_symbol" in z.files else None
                )
                atom_axis_permutation, diagnostics = build_atom_map_axis_permutation(
                    mapped_smiles_atom_maps(z["reactant_smiles"]),
                    molecule_reactant_maps,
                    source_atomic_numbers=source_atomic_numbers,
                    target_atomic_numbers=molecule_reactant_atomic_numbers,
                    work_id=work_id,
                )
                _reorder_unimol_graph_axis(out, source_axis_keys, atom_axis_permutation)
            except (AtomMapAlignmentError, ValueError) as exc:
                diagnostics = getattr(
                    exc,
                    "diagnostics",
                    {"work_id": int(work_id), "reason": "tensor_reorder_error", "error": str(exc)},
                )
                if self.cfg.strict_unimol_atom_map_alignment:
                    if isinstance(exc, AtomMapAlignmentError):
                        raise
                    raise AtomMapAlignmentError("failed to reorder UniMol/graph atom axis", diagnostics) from exc
                out["R_atom_axis_alignment_status"] = np.asarray(["skipped_invalid"], dtype=np.str_)
                out["R_atom_axis_alignment_reason"] = np.asarray(
                    [str(diagnostics.get("reason", "unknown"))],
                    dtype=np.str_,
                )
            else:
                inverse = np.empty_like(atom_axis_permutation)
                inverse[atom_axis_permutation] = np.arange(atom_axis_permutation.size, dtype=np.int64)
                out["R_atom_axis_source_map"] = np.asarray(diagnostics["source_maps"], dtype=np.int64)
                out["R_atom_axis_target_map"] = np.asarray(diagnostics["target_maps"], dtype=np.int64)
                out["R_atom_axis_permutation"] = atom_axis_permutation
                out["R_atom_axis_inverse_permutation"] = inverse
                out["R_atom_axis_reordered"] = np.asarray([bool(diagnostics["reordered"])], dtype=np.bool_)
                out["R_atom_axis_alignment_status"] = np.asarray(["aligned"], dtype=np.str_)
        if self.cfg.require_molecule_reactant_xyz and not molecule_has_valid_reactant_xyz:
            source = loaded_molecule_path if loaded_molecule_path is not None else (
                self.molecule_feature_dir / f"{int(work_id)}.npz" if self.molecule_feature_dir else "<unset>"
            )
            raise FileNotFoundError(f"missing required molecule reactant_xyz for work_id={work_id}: {source}")
        if "R_xyz" not in out and "atomic_coords" in z.files:
            atomic_coords = np.asarray(z["atomic_coords"], dtype=np.float32)
            if atom_axis_permutation is not None:
                atomic_coords = atomic_coords[atom_axis_permutation]
            out["R_xyz"] = atomic_coords
        return out

    @torch.no_grad()
    def extract_on_the_fly(self, work_id: int | str) -> dict[str, np.ndarray]:
        raise NotImplementedError(
            "on-the-fly UniMolV2 extraction is intentionally a separate hook; "
            "use cached features for ZymPro Stage 1."
        )


@dataclass
class FrozenEnzymeConfig:
    enzyme_feature_dir: str | Path
    max_pocket_residues: int = 256
    aa_vocab_size: int = 32
    packed_feature_lmdb: str | Path | None = None
    require_precomputed: bool = False
    required_global_rep_keys: tuple[str, ...] = ()


ENZYME_GLOBAL_REP_KEYS = (
    "E_global_rep",
    "E_active_global_rep",
    "E_binding_global_rep",
    "E_awsem_global_energy",
)
ENZYME_GLOBAL_META_KEYS = ("E_sequence_meta",)
ENZYME_SEQUENCE_META_DIM = 21
_ENZYME_GLOBAL_CACHE_KEYS = {
    "E_awsem_global_energy": "awsem_global_energy",
}
ENZYME_CONTEXT_KEYS = (
    "E_context_rep",
    "E_context_mask",
    "E_context_meta",
)
ENZYME_RESIDUE_FEATURE_KEYS = (
    "E_site_head_prob",
    "E_pocket_indices",
    "E_awsem_residue_energy",
)
ENZYME_CONTEXT_TOKEN_COUNT = 16
ENZYME_CONTEXT_META_DIM = 6


def _enzyme_context_arrays(z: Any, *, source: Path) -> dict[str, np.ndarray]:
    keys = set(getattr(z, "files", z.keys() if hasattr(z, "keys") else ()))
    present = [key for key in ENZYME_CONTEXT_KEYS if key in keys]
    if not present:
        return {}
    if len(present) != len(ENZYME_CONTEXT_KEYS):
        missing = sorted(set(ENZYME_CONTEXT_KEYS) - set(present))
        raise KeyError(f"incomplete hierarchical enzyme context in {source}: missing={missing}")
    context = np.asarray(z["E_context_rep"], dtype=np.float32)
    mask = np.asarray(z["E_context_mask"], dtype=np.bool_)
    meta = np.asarray(z["E_context_meta"], dtype=np.float32)
    expected_tokens = ENZYME_CONTEXT_TOKEN_COUNT
    if context.ndim != 2 or context.shape[0] != expected_tokens:
        raise ValueError(f"invalid E_context_rep in {source}: shape={tuple(context.shape)}")
    if mask.shape != (expected_tokens,):
        raise ValueError(f"invalid E_context_mask in {source}: shape={tuple(mask.shape)}")
    if meta.shape != (expected_tokens, ENZYME_CONTEXT_META_DIM):
        raise ValueError(f"invalid E_context_meta in {source}: shape={tuple(meta.shape)}")
    if not mask.any():
        raise ValueError(f"empty E_context_mask in {source}")
    return {
        "E_context_rep": context,
        "E_context_mask": mask,
        "E_context_meta": meta,
    }


class FrozenEnzymePocketEncoder(nn.Module):
    """Frozen enzyme pocket feature loader.

    If precomputed residue representations from the trained enzyme encoder are
    present in the NPZ, they are used. Legacy one-hot features are only allowed
    when ``require_precomputed`` is false.
    """

    def __init__(self, cfg: FrozenEnzymeConfig) -> None:
        super().__init__()
        self.cfg = cfg
        unsupported = sorted(set(cfg.required_global_rep_keys) - set(ENZYME_GLOBAL_REP_KEYS))
        if unsupported:
            raise ValueError(f"unsupported required enzyme global representations: {unsupported}")
        self.enzyme_feature_dir = Path(cfg.enzyme_feature_dir)
        self.packed_store = PackedFeatureStore(cfg.packed_feature_lmdb) if cfg.packed_feature_lmdb else None
        self.requires_grad_(False)
        self.eval()

    def forward(self, ekey: str) -> dict[str, np.ndarray]:
        return self.load_cached(ekey)

    @torch.no_grad()
    def load_cached(self, ekey: str) -> dict[str, np.ndarray]:
        packed = self.packed_store.load_npz("enzyme", ekey) if self.packed_store is not None else None
        path = self.enzyme_feature_dir / f"{ekey}.npz"
        if packed is None and not path.exists():
            raise FileNotFoundError(f"missing enzyme feature file: {path}")
        z = packed if packed is not None else np.load(path, allow_pickle=False)
        if packed is not None and self.cfg.require_precomputed and path.exists():
            keys = set(getattr(z, "files", z.keys() if hasattr(z, "keys") else ()))
            has_precomputed_schema = (
                ("E_res_rep" in keys or "residue_reprs" in keys)
                and "E_pair_rep" in keys
                and ("E_coords" in keys or "site_coords" in keys)
            )
            has_required_globals = all(
                _ENZYME_GLOBAL_CACHE_KEYS.get(key, key) in keys
                for key in self.cfg.required_global_rep_keys
            )
            if not has_precomputed_schema or not has_required_globals:
                z = np.load(path, allow_pickle=False)
        if "E_res_rep" in z or "residue_reprs" in z:
            rep_key = "E_res_rep" if "E_res_rep" in z else "residue_reprs"
            e_res = np.asarray(z[rep_key], dtype=np.float32)
            if e_res.ndim != 2 or e_res.shape[0] == 0:
                raise ValueError(f"invalid E_res_rep in enzyme feature file {path}: shape={tuple(e_res.shape)}")
            e_global = (
                _global_vector(z["E_global_rep"], key="E_global_rep", source=path)
                if "E_global_rep" in z
                else None
            )
            if e_global is None and packed is not None and z is packed:
                # Keep the packed pocket tensors, but recover a newer global
                # representation from the canonical cache when available.
                e_global = _explicit_global_vector(path, "E_global_rep")
            if e_global is None:
                # Compute this before strict pocket-mask filtering so the
                # fallback represents every residue row present in the cache.
                e_global = e_res.mean(axis=0, dtype=np.float32)
            global_reps: dict[str, np.ndarray] = {
                "E_global_rep": e_global.astype(np.float32, copy=False),
            }
            for key in ENZYME_GLOBAL_REP_KEYS[1:]:
                cache_key = _ENZYME_GLOBAL_CACHE_KEYS.get(key, key)
                value = (
                    _global_vector(z[cache_key], key=key, source=path)
                    if cache_key in z
                    else None
                )
                if value is None and packed is not None and z is packed:
                    value = _explicit_global_vector(path, cache_key)
                if value is not None:
                    global_reps[key] = value.astype(np.float32, copy=False)
            missing_globals = [
                key for key in self.cfg.required_global_rep_keys if key not in global_reps
            ]
            if missing_globals:
                raise KeyError(
                    f"enzyme feature file {path} is missing required full-sequence "
                    f"representations: {missing_globals}"
                )
            context_arrays = _enzyme_context_arrays(z, source=path)
            if not context_arrays and packed is not None and z is packed and path.exists():
                with np.load(path, allow_pickle=False) as explicit:
                    context_arrays = _enzyme_context_arrays(explicit, source=path)
            if "E_pocket_mask" in z:
                mask = np.asarray(z["E_pocket_mask"], dtype=np.bool_)[: e_res.shape[0]]
            else:
                mask = np.ones(e_res.shape[0], dtype=np.bool_)
            residue_features: dict[str, np.ndarray] = {}
            global_meta: dict[str, np.ndarray] = {}
            if "E_sequence_meta" in z:
                sequence_meta = np.asarray(z["E_sequence_meta"], dtype=np.float32).reshape(-1)
                if sequence_meta.shape != (ENZYME_SEQUENCE_META_DIM,):
                    raise ValueError(
                        f"invalid E_sequence_meta in enzyme feature file {path}: "
                        f"shape={tuple(sequence_meta.shape)}, expected=({ENZYME_SEQUENCE_META_DIM},)"
                    )
                global_meta["E_sequence_meta"] = sequence_meta
            if "E_site_head_prob" in z:
                site_head_prob = np.asarray(z["E_site_head_prob"], dtype=np.float32)
                if site_head_prob.shape != (e_res.shape[0], 2):
                    raise ValueError(
                        f"invalid E_site_head_prob in enzyme feature file {path}: "
                        f"shape={tuple(site_head_prob.shape)}, expected=({e_res.shape[0]}, 2)"
                    )
                residue_features["E_site_head_prob"] = site_head_prob
            if "E_pocket_indices" in z:
                pocket_indices = np.asarray(z["E_pocket_indices"], dtype=np.float32).reshape(-1)
                if pocket_indices.shape != (e_res.shape[0],):
                    raise ValueError(
                        f"invalid E_pocket_indices in enzyme feature file {path}: "
                        f"shape={tuple(pocket_indices.shape)}, expected=({e_res.shape[0]},)"
                    )
                residue_features["E_pocket_indices"] = pocket_indices
            if "energy_residue" in z:
                residue_energy = np.asarray(z["energy_residue"], dtype=np.float32)
                if residue_energy.shape != (e_res.shape[0], 3):
                    raise ValueError(
                        f"invalid energy_residue in enzyme feature file {path}: "
                        f"shape={tuple(residue_energy.shape)}, expected=({e_res.shape[0]}, 3)"
                    )
                residue_features["E_awsem_residue_energy"] = residue_energy
            if self.cfg.require_precomputed and "E_pair_rep" not in z:
                raise KeyError(f"strict enzyme feature file {path} is missing E_pair_rep")
            e_pair = np.asarray(z["E_pair_rep"], dtype=np.float32) if "E_pair_rep" in z else self._pair_from_coords(z, e_res.shape[0])
            if e_pair.ndim == 2:
                e_pair = e_pair[..., None]
            if e_pair.ndim != 3 or e_pair.shape[0] != e_res.shape[0] or e_pair.shape[1] != e_res.shape[0]:
                raise ValueError(
                    f"invalid E_pair_rep in enzyme feature file {path}: "
                    f"shape={tuple(e_pair.shape)}, expected=({e_res.shape[0]}, {e_res.shape[0]}, C)"
                )
            if "E_coords" in z:
                coords = np.asarray(z["E_coords"], dtype=np.float32)
            elif "site_coords" in z:
                coords = np.asarray(z["site_coords"], dtype=np.float32)
            else:
                if self.cfg.require_precomputed:
                    raise KeyError(f"strict enzyme feature file {path} is missing E_coords")
                coords = np.zeros((e_res.shape[0], 3), dtype=np.float32)
            if coords.ndim != 2 or coords.shape[-1] != 3:
                raise ValueError(f"invalid E_coords in enzyme feature file {path}: shape={tuple(coords.shape)}")
            coords = coords[: e_res.shape[0]]
            if coords.shape[0] != e_res.shape[0]:
                if self.cfg.require_precomputed:
                    raise ValueError(
                        f"strict enzyme feature file {path} has mismatched E_coords rows: "
                        f"{coords.shape[0]} vs E_res_rep {e_res.shape[0]}"
                    )
                coords = np.pad(coords, ((0, e_res.shape[0] - coords.shape[0]), (0, 0)), mode="constant")
            if mask.shape[0] != e_res.shape[0]:
                raise ValueError(
                    f"invalid E_pocket_mask in enzyme feature file {path}: "
                    f"shape={tuple(mask.shape)}, expected=({e_res.shape[0]},)"
                )
            if self.cfg.require_precomputed:
                keep = np.nonzero(mask.astype(np.bool_))[0]
                if keep.size == 0:
                    raise ValueError(f"strict enzyme feature file {path} has empty E_pocket_mask")
                if keep.size > int(self.cfg.max_pocket_residues):
                    raise ValueError(
                        f"strict enzyme feature file {path} has {keep.size} site residues, "
                        f"exceeding max_pocket_residues={int(self.cfg.max_pocket_residues)}"
                    )
                e_res = e_res[keep]
                e_pair = e_pair[np.ix_(keep, keep, np.arange(e_pair.shape[-1]))]
                coords = coords[keep]
                residue_features = {
                    key: value[keep]
                    for key, value in residue_features.items()
                }
                mask = np.ones((keep.size,), dtype=np.bool_)
            return {
                "E_res_rep": e_res,
                "E_pair_rep": e_pair,
                "E_pocket_mask": mask,
                "E_coords": coords[: e_res.shape[0]],
                **residue_features,
                **global_reps,
                **global_meta,
                **context_arrays,
            }

        if self.cfg.require_precomputed:
            raise KeyError(
                f"strict enzyme feature file {path} has no E_res_rep/residue_reprs; "
                "legacy sequence_ids fallback is disabled"
            )

        seq = np.asarray(z["sequence_ids"], dtype=np.int64)
        site_mask = np.asarray(z.get("site_mask", np.zeros_like(seq)), dtype=np.bool_)
        if site_mask.any():
            idx = np.nonzero(site_mask)[0]
        else:
            idx = np.arange(seq.shape[0])
        idx = idx[: self.cfg.max_pocket_residues]
        if idx.size == 0:
            idx = np.arange(min(seq.shape[0], self.cfg.max_pocket_residues))
        pocket_seq = seq[idx]
        one_hot = np.eye(self.cfg.aa_vocab_size, dtype=np.float32)[np.clip(pocket_seq, 0, self.cfg.aa_vocab_size - 1)]
        site_flag = site_mask[idx].astype(np.float32)[:, None] if seq.shape[0] else np.zeros((0, 1), dtype=np.float32)
        rel_pos = (idx.astype(np.float32) / max(float(seq.shape[0] - 1), 1.0))[:, None]
        e_res = np.concatenate([one_hot, site_flag, rel_pos], axis=-1).astype(np.float32)

        coords = np.zeros((idx.shape[0], 3), dtype=np.float32)
        if "site_coords" in z and site_mask.any():
            site_coords = np.asarray(z["site_coords"], dtype=np.float32)
            if site_coords.shape[0] == np.count_nonzero(site_mask):
                selected_site_order = {int(pos): order for order, pos in enumerate(np.nonzero(site_mask)[0])}
                for out_i, pos in enumerate(idx):
                    order = selected_site_order.get(int(pos))
                    if order is not None and order < site_coords.shape[0]:
                        coords[out_i] = site_coords[order]
        e_pair = self._pair_from_array(coords)
        e_global = (
            _global_vector(z["E_global_rep"], key="E_global_rep", source=path)
            if "E_global_rep" in z
            else e_res.mean(axis=0, dtype=np.float32)
        )
        if self.cfg.required_global_rep_keys:
            missing_globals = [
                key
                for key in self.cfg.required_global_rep_keys
                if key != "E_global_rep"
            ]
            if missing_globals:
                raise KeyError(
                    f"enzyme feature file {path} is missing required full-sequence "
                    f"representations: {missing_globals}"
                )
        return {
            "E_res_rep": e_res,
            "E_pair_rep": e_pair,
            "E_pocket_mask": np.ones(e_res.shape[0], dtype=np.bool_),
            "E_coords": coords,
            "E_pocket_indices": idx.astype(np.int32),
            "E_global_rep": e_global.astype(np.float32, copy=False),
        }

    def _pair_from_coords(self, z: Any, n: int) -> np.ndarray:
        if "site_coords" in z:
            coords = np.asarray(z["site_coords"], dtype=np.float32)[:n]
            if coords.shape[0] == n:
                return self._pair_from_array(coords)
        return np.zeros((n, n, 1), dtype=np.float32)

    @staticmethod
    def _pair_from_array(coords: np.ndarray) -> np.ndarray:
        if coords.size == 0:
            return np.zeros((0, 0, 1), dtype=np.float32)
        valid = np.isfinite(coords).all(axis=-1) & (np.abs(coords).sum(axis=-1) > 0)
        diff = coords[:, None, :] - coords[None, :, :]
        dist = np.linalg.norm(diff, axis=-1).astype(np.float32)
        dist[~(valid[:, None] & valid[None, :])] = 80.0
        return dist[..., None]


class AtomFeatureEmbedder(nn.Module):
    """Optional discrete atom chemistry embeddings added to UniMol atom tracks."""

    def __init__(
        self,
        out_dim: int,
        use_atomic_number: bool = True,
        use_charge: bool = True,
        use_chirality: bool = False,
        use_aromatic_ring: bool = True,
        use_graph_metadata: bool = False,
    ) -> None:
        super().__init__()
        self.use_atomic_number = use_atomic_number
        self.use_charge = use_charge
        self.use_chirality = use_chirality
        self.use_aromatic_ring = use_aromatic_ring
        self.use_graph_metadata = bool(use_graph_metadata)
        self.atomic_number_emb = nn.Embedding(128, out_dim) if use_atomic_number else None
        self.charge_emb = nn.Embedding(16, out_dim) if use_charge else None
        self.chirality_emb = nn.Embedding(8, out_dim) if use_chirality else None
        self.aromatic_emb = nn.Embedding(4, out_dim) if use_aromatic_ring else None
        # R_node_attr follows the cached UniMol2 graph schema:
        # [atomic number, chirality, total degree, formal charge, total H,
        #  radical electrons, hybridization, aromatic, in ring].  These fields
        # are explicit reactant inputs, independent of Product and labels.
        self.degree_emb = nn.Embedding(12, out_dim) if self.use_graph_metadata else None
        self.total_h_emb = nn.Embedding(10, out_dim) if self.use_graph_metadata else None
        self.radical_emb = nn.Embedding(6, out_dim) if self.use_graph_metadata else None
        self.hybridization_emb = nn.Embedding(6, out_dim) if self.use_graph_metadata else None
        self.ring_emb = nn.Embedding(2, out_dim) if self.use_graph_metadata else None
        if self.chirality_emb is not None:
            # Older checkpoints do not contain this optional table.  Start the
            # new additive chemistry path as an exact no-op; it remains fully
            # trainable after loading.
            nn.init.zeros_(self.chirality_emb.weight)
        for module in (
            self.degree_emb,
            self.total_h_emb,
            self.radical_emb,
            self.hybridization_emb,
            self.ring_emb,
        ):
            if module is not None:
                # Preserve the inherited scorer exactly when this additive
                # input path is first enabled from an older checkpoint.
                nn.init.zeros_(module.weight)

    def forward(self, features: dict[str, torch.Tensor], n_atoms: int) -> torch.Tensor:
        device = next(self.parameters()).device
        out = torch.zeros((*features["R_atom_rep"].shape[:2], self.output_dim), device=device)
        return out

    @property
    def output_dim(self) -> int:
        for module in (
            self.atomic_number_emb,
            self.charge_emb,
            self.chirality_emb,
            self.aromatic_emb,
            self.degree_emb,
            self.total_h_emb,
            self.radical_emb,
            self.hybridization_emb,
            self.ring_emb,
        ):
            if module is not None:
                return module.embedding_dim
        return 0


def build_atom_feature_embedding(embedder: AtomFeatureEmbedder | None, batch: dict[str, torch.Tensor]) -> torch.Tensor | None:
    if embedder is None:
        return None
    bsz, n_atoms, _ = batch["R_atom_rep"].shape
    device = batch["R_atom_rep"].device
    out = torch.zeros((bsz, n_atoms, embedder.output_dim), device=device, dtype=batch["R_atom_rep"].dtype)
    if embedder.atomic_number_emb is not None and "atomic_number" in batch:
        out = out + embedder.atomic_number_emb(batch["atomic_number"].clamp(0, 127).long())
    if embedder.charge_emb is not None and "formal_charge" in batch:
        charge = (batch["formal_charge"].long() + 8).clamp(0, 15)
        out = out + embedder.charge_emb(charge)
    if embedder.chirality_emb is not None:
        chirality = batch.get("chirality")
        if chirality is None and "R_node_attr" in batch and batch["R_node_attr"].shape[-1] > 1:
            # node_attr column 1 is chirality in zympro.training.data UniMol2 features.
            chirality = batch["R_node_attr"][..., 1]
        if chirality is not None:
            out = out + embedder.chirality_emb(chirality.clamp(0, 7).long())
    if embedder.aromatic_emb is not None and "R_node_attr" in batch:
        # node_attr column 7 is is_aromatic in scripts/build_unimol2_reactant_features.py.
        aromatic = batch["R_node_attr"][..., 7].clamp(0, 3).long()
        out = out + embedder.aromatic_emb(aromatic)
    graph_modules = (
        embedder.degree_emb,
        embedder.total_h_emb,
        embedder.radical_emb,
        embedder.hybridization_emb,
        embedder.ring_emb,
    )
    if any(module is not None for module in graph_modules):
        if "R_node_attr" not in batch:
            raise KeyError("reactant graph atom metadata requires R_node_attr")
        node_attr = batch["R_node_attr"]
        if node_attr.ndim != 3 or int(node_attr.shape[-1]) < 9:
            raise ValueError(
                "R_node_attr must have shape [batch,atom,>=9] for reactant "
                f"graph atom metadata, got={tuple(node_attr.shape)}"
            )
        graph_delta = torch.zeros_like(out)
        if embedder.degree_emb is not None:
            graph_delta = graph_delta + embedder.degree_emb(node_attr[..., 2].clamp(0, 11).long())
        if embedder.total_h_emb is not None:
            graph_delta = graph_delta + embedder.total_h_emb(node_attr[..., 4].clamp(0, 9).long())
        if embedder.radical_emb is not None:
            graph_delta = graph_delta + embedder.radical_emb(node_attr[..., 5].clamp(0, 5).long())
        if embedder.hybridization_emb is not None:
            graph_delta = graph_delta + embedder.hybridization_emb(node_attr[..., 6].clamp(0, 5).long())
        if embedder.ring_emb is not None:
            graph_delta = graph_delta + embedder.ring_emb(node_attr[..., 8].clamp(0, 1).long())
        atom_mask = batch["R_atom_mask"].to(device=device).bool()
        graph_delta = graph_delta * atom_mask.unsqueeze(-1).to(dtype=graph_delta.dtype)
        out = out + graph_delta
    return out
