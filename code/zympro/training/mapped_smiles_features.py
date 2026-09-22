from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np


def _load_rdkit() -> Any:
    try:
        from rdkit import Chem, RDLogger
    except Exception as exc:  # pragma: no cover - depends on optional env
        raise RuntimeError(
            "RDKit is required for mapped-SMILES feature generation. "
            "Use a Python environment with rdkit installed, or precompute molecule_features/*.npz."
        ) from exc
    RDLogger.DisableLog("rdApp.*")
    return Chem


def split_mapped_reaction(mapped_reaction_smiles: str) -> tuple[str, str]:
    text = str(mapped_reaction_smiles or "").strip()
    if ">>" in text:
        left, right = text.split(">>", 1)
        return left.strip(), right.strip()
    parts = text.split(">")
    if len(parts) == 3:
        return parts[0].strip(), parts[2].strip()
    raise ValueError("mapped reaction SMILES must contain '>>' or a three-part reaction SMILES")


def _mol_from_smiles(smiles: str) -> Any:
    Chem = _load_rdkit()
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        return mol
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        raise ValueError("RDKit failed to parse SMILES")
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        # Keep the unsanitized molecule for atom maps and explicit bond orders.
        pass
    return mol


def _bond_class(bond: Any) -> int:
    Chem = _load_rdkit()
    btype = bond.GetBondType()
    if btype == Chem.rdchem.BondType.SINGLE:
        return 1
    if btype == Chem.rdchem.BondType.DOUBLE:
        return 2
    if btype == Chem.rdchem.BondType.TRIPLE:
        return 3
    if btype == Chem.rdchem.BondType.AROMATIC:
        return 4
    value = float(bond.GetBondTypeAsDouble())
    if abs(value - 1.0) < 0.25:
        return 1
    if abs(value - 2.0) < 0.25:
        return 2
    if abs(value - 3.0) < 0.25:
        return 3
    if abs(value - 1.5) < 0.25:
        return 4
    return 1


def _shortest_path_matrix(n_atoms: int, bonds: list[tuple[int, int]]) -> np.ndarray:
    large = np.iinfo(np.int16).max
    out = np.full((n_atoms, n_atoms), large, dtype=np.int16)
    adj: list[list[int]] = [[] for _ in range(n_atoms)]
    for i, j in bonds:
        if 0 <= i < n_atoms and 0 <= j < n_atoms:
            adj[i].append(j)
            adj[j].append(i)
    for src in range(n_atoms):
        out[src, src] = 0
        queue: deque[int] = deque([src])
        while queue:
            cur = queue.popleft()
            next_dist = int(out[src, cur]) + 1
            for nbr in adj[cur]:
                if out[src, nbr] == large:
                    out[src, nbr] = np.int16(min(next_dist, large))
                    queue.append(nbr)
    return out


def _side_features(smiles: str, *, require_unique_maps: bool = True) -> dict[str, np.ndarray]:
    mol = _mol_from_smiles(smiles)
    atoms = [atom for atom in mol.GetAtoms() if int(atom.GetAtomMapNum()) > 0]
    if not atoms:
        raise ValueError("no positive atom-map numbers on side")
    atom_indices = [int(atom.GetIdx()) for atom in atoms]
    index_to_out = {idx: i for i, idx in enumerate(atom_indices)}
    map_nums = np.asarray([int(atom.GetAtomMapNum()) for atom in atoms], dtype=np.int32)
    if require_unique_maps and len(set(map_nums.tolist())) != int(map_nums.shape[0]):
        raise ValueError("duplicate atom-map numbers on side")
    atom_nums = np.asarray([int(atom.GetAtomicNum()) for atom in atoms], dtype=np.int16)
    charges = np.asarray([int(atom.GetFormalCharge()) for atom in atoms], dtype=np.int16)
    n = int(map_nums.shape[0])
    bond = np.zeros((n, n), dtype=np.int8)
    bond_edges: list[tuple[int, int]] = []
    for b in mol.GetBonds():
        begin = int(b.GetBeginAtomIdx())
        end = int(b.GetEndAtomIdx())
        if begin not in index_to_out or end not in index_to_out:
            continue
        i = index_to_out[begin]
        j = index_to_out[end]
        cls = np.int8(_bond_class(b))
        bond[i, j] = cls
        bond[j, i] = cls
        bond_edges.append((i, j))
    shortest = _shortest_path_matrix(n, bond_edges)
    return {
        "atom_nums": atom_nums,
        "map_nums": map_nums,
        "formal_charges": charges,
        "gasteiger_charges": np.zeros((n,), dtype=np.float32),
        "bond_type_matrix": bond,
        "shortest_path_matrix": shortest,
    }


def mapped_reaction_to_molecule_features(
    mapped_reaction_smiles: str,
    *,
    require_unique_maps: bool = True,
    require_matching_maps: bool = True,
    require_matching_atom_nums: bool = False,
) -> dict[str, np.ndarray]:
    reactants, products = split_mapped_reaction(mapped_reaction_smiles)
    r = _side_features(reactants, require_unique_maps=require_unique_maps)
    p = _side_features(products, require_unique_maps=require_unique_maps)
    r_maps = set(int(x) for x in r["map_nums"].tolist())
    p_maps = set(int(x) for x in p["map_nums"].tolist())
    if require_matching_maps and r_maps != p_maps:
        missing_p = sorted(r_maps - p_maps)[:8]
        missing_r = sorted(p_maps - r_maps)[:8]
        raise ValueError(f"reactant/product atom-map sets differ; missing_product={missing_p}, missing_reactant={missing_r}")
    if require_matching_atom_nums:
        p_by_map = {int(m): int(z) for m, z in zip(p["map_nums"].tolist(), p["atom_nums"].tolist(), strict=False)}
        mismatches = [
            int(m)
            for m, z in zip(r["map_nums"].tolist(), r["atom_nums"].tolist(), strict=False)
            if int(m) in p_by_map and int(p_by_map[int(m)]) != int(z)
        ]
        if mismatches:
            raise ValueError(f"reactant/product atom numbers differ for atom maps {mismatches[:8]}")
    return {
        "reactant_atom_nums": r["atom_nums"],
        "reactant_map_nums": r["map_nums"],
        "reactant_formal_charges": r["formal_charges"],
        "reactant_gasteiger_charges": r["gasteiger_charges"],
        "reactant_bond_type_matrix": r["bond_type_matrix"],
        "reactant_shortest_path_matrix": r["shortest_path_matrix"],
        "product_atom_nums": p["atom_nums"],
        "product_map_nums": p["map_nums"],
        "product_formal_charges": p["formal_charges"],
        "product_gasteiger_charges": p["gasteiger_charges"],
        "product_bond_type_matrix": p["bond_type_matrix"],
        "product_shortest_path_matrix": p["shortest_path_matrix"],
        "reactant_xyz": np.zeros((0, 3), dtype=np.float32),
        "product_xyz": np.zeros((0, 3), dtype=np.float32),
    }


def write_molecule_feature_npz(path: str, features: dict[str, np.ndarray]) -> None:
    np.savez_compressed(path, **features)
