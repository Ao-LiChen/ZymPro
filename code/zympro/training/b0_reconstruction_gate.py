from __future__ import annotations

import argparse

import csv

import json

import sys

from collections import Counter, defaultdict

from dataclasses import dataclass, field

from itertools import chain

from pathlib import Path

from typing import Any, Iterable, Sequence

from zympro.training.mapped_smiles_features import split_mapped_reaction

def _load_rdkit() -> Any:
    try:
        from rdkit import Chem, RDLogger
    except Exception as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("RDKit is required for B0 reconstruction gate") from exc
    RDLogger.DisableLog("rdApp.*")
    return Chem

Chem = _load_rdkit()

@dataclass(frozen=True)
class BondEdit:
    map_a: int
    map_b: int
    bond_class: int

@dataclass(frozen=True)
class ChargeEdit:
    atom_map: int
    formal_charge: int

@dataclass(frozen=True)
class ExplicitHEdit:
    atom_map: int
    num_explicit_h: int
    no_implicit: bool

@dataclass(frozen=True)
class CipEdit:
    atom_map: int
    target_cip: str | None

@dataclass(frozen=True)
class StereoEdit:
    map_a: int
    map_b: int
    product_begin_map: int
    product_end_map: int
    stereo: Any
    stereo_atom_maps: tuple[int, int] | None
    bond_dir: Any

@dataclass
class GoldEditSet:
    bond_edits: list[BondEdit] = field(default_factory=list)
    charge_edits: list[ChargeEdit] = field(default_factory=list)
    explicit_h_edits: list[ExplicitHEdit] = field(default_factory=list)
    cip_edits: list[CipEdit] = field(default_factory=list)
    stereo_edits: list[StereoEdit] = field(default_factory=list)
    product_maps: set[int] = field(default_factory=set)
    valence_changed_maps: set[int] = field(default_factory=set)

def _mol_from_smiles(smiles: str, *, sanitize: bool = True) -> Any:
    params = Chem.SmilesParserParams()
    params.sanitize = bool(sanitize)
    # Atom-mapped reaction SMILES can contain real mapped hydrogen fragments.
    # RDKit removes explicit H by default, which silently destroys atom-set
    # and explicit-H reconstruction checks.
    params.removeHs = False
    mol = Chem.MolFromSmiles(str(smiles), params)
    if mol is not None:
        return mol
    params.sanitize = False
    mol = Chem.MolFromSmiles(str(smiles), params)
    if mol is None:
        raise ValueError("rdkit_parse_failed")
    if not sanitize:
        mol.UpdatePropertyCache(strict=False)
        return mol
    try:
        Chem.SanitizeMol(mol)
    except Exception as exc:
        # Atom-mapped reaction corpora include valid hypervalent reagents
        # such as iodine oxidants. RDKit's strict property sanitization rejects
        # those reactant fragments even when the mapped product component is
        # ordinary and labels are well-defined. Keep the molecular graph and run
        # the remaining sanitization passes so bond/stereo/aromatic state is
        # initialized for edit extraction.
        if "valence" not in str(exc).lower():
            raise
        mol.UpdatePropertyCache(strict=False)
        sanitize_ops = Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES
        Chem.SanitizeMol(mol, sanitizeOps=sanitize_ops)
    return mol

def _mapped_atoms(mol: Any) -> dict[int, Any]:
    out: dict[int, Any] = {}
    for atom in mol.GetAtoms():
        amap = int(atom.GetAtomMapNum())
        if amap <= 0:
            continue
        if amap in out:
            raise ValueError(f"duplicate_atom_map:{amap}")
        out[amap] = atom
    if not out:
        raise ValueError("no_positive_atom_maps")
    return out

def _map_to_idx(mol: Any) -> dict[int, int]:
    return {
        int(atom.GetAtomMapNum()): int(atom.GetIdx())
        for atom in mol.GetAtoms()
        if int(atom.GetAtomMapNum()) > 0
    }

def _canonical_from_mol(mol: Any, *, isomeric: bool = True) -> str:
    out = Chem.Mol(mol)
    for atom in out.GetAtoms():
        atom.SetAtomMapNum(0)
    Chem.AssignStereochemistry(out, cleanIt=True, force=True)
    return Chem.MolToSmiles(out, isomericSmiles=bool(isomeric), canonical=True)

def _canonical_mapped_only_from_mol(mol: Any, *, isomeric: bool = True) -> str:
    rw = Chem.RWMol(Chem.Mol(mol))
    drop = [
        int(atom.GetIdx())
        for atom in rw.GetMol().GetAtoms()
        if int(atom.GetAtomMapNum()) <= 0
    ]
    for idx in sorted(drop, reverse=True):
        rw.RemoveAtom(int(idx))
    out = rw.GetMol()
    out.UpdatePropertyCache(strict=False)
    try:
        Chem.SanitizeMol(out)
    except Exception as exc:
        # Some mapped corpora contain product-side valence states that RDKit
        # rejects during strict property sanitization but can still serialize
        # deterministically after the remaining sanitization passes.
        if "valence" not in str(exc).lower():
            raise
        sanitize_ops = Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES
        Chem.SanitizeMol(out, sanitizeOps=sanitize_ops)
    return _canonical_from_mol(out, isomeric=isomeric)

def _bond_class(bond: Any | None) -> int:
    if bond is None:
        return 0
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
    if abs(value - 1.5) < 0.25:
        return 4
    if abs(value - 3.0) < 0.25:
        return 3
    if abs(value - 2.0) < 0.25:
        return 2
    return 1

def _target_cip_by_map(mol: Any) -> dict[int, str]:
    target = Chem.Mol(mol)
    Chem.AssignStereochemistry(target, cleanIt=True, force=True)
    out: dict[int, str] = {}
    for atom in target.GetAtoms():
        amap = int(atom.GetAtomMapNum())
        if amap <= 0:
            continue
        if atom.HasProp("_CIPCode"):
            out[amap] = str(atom.GetProp("_CIPCode"))
    return out

def _bond_stereo_atom_maps(bond: Any) -> tuple[int, int] | None:
    stereo_atoms = tuple(int(x) for x in bond.GetStereoAtoms())
    if len(stereo_atoms) != 2:
        return None
    mol = bond.GetOwningMol()
    left = int(mol.GetAtomWithIdx(stereo_atoms[0]).GetAtomMapNum())
    right = int(mol.GetAtomWithIdx(stereo_atoms[1]).GetAtomMapNum())
    if left <= 0 or right <= 0:
        return None
    return (left, right)

def _set_cip_chirality(mol: Any, map_to_idx: dict[int, int], target_cip: dict[int, str]) -> tuple[str, ...]:
    warnings: list[str] = []
    for amap, idx in map_to_idx.items():
        atom = mol.GetAtomWithIdx(int(idx))
        want = target_cip.get(int(amap))
        if want is None:
            atom.SetChiralTag(Chem.rdchem.ChiralType.CHI_UNSPECIFIED)
            continue
        matched = False
        for tag in (
            Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
            Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
        ):
            atom.SetChiralTag(tag)
            Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
            atom_after = mol.GetAtomWithIdx(int(idx))
            got = atom_after.GetProp("_CIPCode") if atom_after.HasProp("_CIPCode") else None
            if got == want:
                matched = True
                break
        if not matched:
            warnings.append(f"cip_unmatched:{amap}:{want}")
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    return tuple(warnings)

def _stereo_state(bond: Any | None) -> tuple[Any, tuple[int, int] | None, Any]:
    if bond is None:
        return (Chem.rdchem.BondStereo.STEREONONE, None, Chem.rdchem.BondDir.NONE)
    stereo = bond.GetStereo()
    stereo_maps = _bond_stereo_atom_maps(bond)
    return (stereo, stereo_maps, bond.GetBondDir())

def _bond_endpoint_maps(bond: Any) -> tuple[int, int]:
    mol = bond.GetOwningMol()
    begin_map = int(mol.GetAtomWithIdx(int(bond.GetBeginAtomIdx())).GetAtomMapNum())
    end_map = int(mol.GetAtomWithIdx(int(bond.GetEndAtomIdx())).GetAtomMapNum())
    return begin_map, end_map

def extract_gold_edits(reactants_mapped: str, products_mapped: str) -> tuple[GoldEditSet, Any, Any]:
    r_mol = _mol_from_smiles(reactants_mapped)
    p_mol = _mol_from_smiles(products_mapped)
    r_atoms = _mapped_atoms(r_mol)
    p_atoms = _mapped_atoms(p_mol)
    extra_product_maps = sorted(set(p_atoms) - set(r_atoms))
    if extra_product_maps:
        raise ValueError("product_map_absent_from_reactant")

    edits = GoldEditSet(product_maps=set(p_atoms))
    reactant_maps = sorted(r_atoms)
    present = sorted(set(r_atoms) & set(p_atoms))

    for i, amap_i in enumerate(reactant_maps):
        for amap_j in reactant_maps[i + 1 :]:
            rb = r_mol.GetBondBetweenAtoms(int(r_atoms[amap_i].GetIdx()), int(r_atoms[amap_j].GetIdx()))
            pb = None
            if amap_i in p_atoms and amap_j in p_atoms:
                pb = p_mol.GetBondBetweenAtoms(int(p_atoms[amap_i].GetIdx()), int(p_atoms[amap_j].GetIdx()))
            r_class = _bond_class(rb)
            p_class = _bond_class(pb)
            if r_class != p_class:
                edits.bond_edits.append(BondEdit(int(amap_i), int(amap_j), int(p_class)))
                edits.valence_changed_maps.update((int(amap_i), int(amap_j)))

            r_stereo, _, r_dir = _stereo_state(rb)
            p_stereo, p_stereo_maps, p_dir = _stereo_state(pb)
            if pb is not None and (
                r_stereo != p_stereo
                or r_dir != p_dir
                or p_stereo != Chem.rdchem.BondStereo.STEREONONE
                or p_dir != Chem.rdchem.BondDir.NONE
            ):
                p_begin_map, p_end_map = _bond_endpoint_maps(pb)
                edits.stereo_edits.append(
                    StereoEdit(
                        int(amap_i),
                        int(amap_j),
                        int(p_begin_map),
                        int(p_end_map),
                        p_stereo,
                        p_stereo_maps,
                        p_dir,
                    )
                )

    r_cip = _target_cip_by_map(r_mol)
    p_cip = _target_cip_by_map(p_mol)
    for amap in present:
        ra = r_atoms[int(amap)]
        pa = p_atoms[int(amap)]
        if int(ra.GetFormalCharge()) != int(pa.GetFormalCharge()):
            edits.charge_edits.append(ChargeEdit(int(amap), int(pa.GetFormalCharge())))
            edits.valence_changed_maps.add(int(amap))
        explicit_h_changed = (
            int(ra.GetNumExplicitHs()) != int(pa.GetNumExplicitHs())
            or bool(ra.GetNoImplicit()) != bool(pa.GetNoImplicit())
        )
        is_aromatic_hetero_h = (
            bool(pa.GetIsAromatic())
            and int(pa.GetAtomicNum()) != 6
            and int(pa.GetNumExplicitHs()) > 0
        )
        if explicit_h_changed or is_aromatic_hetero_h:
            edits.explicit_h_edits.append(
                ExplicitHEdit(
                    int(amap),
                    int(pa.GetNumExplicitHs()),
                    bool(pa.GetNoImplicit()),
                )
            )
        if r_cip.get(int(amap)) != p_cip.get(int(amap)):
            edits.cip_edits.append(CipEdit(int(amap), p_cip.get(int(amap))))

    return edits, r_mol, p_mol

def _refresh_aromatic_flags_from_bonds(mol: Any) -> None:
    aromatic_atoms: set[int] = set()
    for bond in mol.GetBonds():
        if bond.GetBondType() == Chem.rdchem.BondType.AROMATIC or bool(bond.GetIsAromatic()):
            bond.SetIsAromatic(True)
            aromatic_atoms.add(int(bond.GetBeginAtomIdx()))
            aromatic_atoms.add(int(bond.GetEndAtomIdx()))
        else:
            bond.SetIsAromatic(False)
    for atom in mol.GetAtoms():
        atom.SetIsAromatic(int(atom.GetIdx()) in aromatic_atoms)
