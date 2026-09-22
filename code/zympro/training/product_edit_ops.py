from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any

import torch

from zympro.models.product_ar_edit_decoder import (
    AR_ACTION_ATOM,
    AR_ACTION_BOND,
    AR_ACTION_CHARGE,
    AR_ACTION_CHIRAL,
    AR_ACTION_EXPLICIT_H,
    AR_ACTION_STEREO,
    AR_ACTION_STOP,
    flatten_composite_ar_labels,
)
from zympro.training import b0_reconstruction_gate as b0
from zympro.training.mapped_smiles_features import split_mapped_reaction


@dataclass(frozen=True)
class ProductEdit:
    action_type: int
    atom_map_i: int = 0
    atom_map_j: int = 0
    value: int = 0
    stereo_atom_maps: tuple[int, int, int, int] | None = None
    cip_target: str | None = None
    explicit_h_no_implicit: bool = False
    bond_dir: Any | None = None


def _edit_atom_maps(edit: ProductEdit) -> tuple[int, ...]:
    maps: list[int] = []
    if int(edit.atom_map_i) > 0:
        maps.append(int(edit.atom_map_i))
    if int(edit.atom_map_j) > 0:
        maps.append(int(edit.atom_map_j))
    if edit.stereo_atom_maps is not None:
        maps.extend(int(x) for x in edit.stereo_atom_maps if int(x) > 0)
    return tuple(sorted(set(maps)))


def _map_pair_key(a: int, b: int) -> tuple[int, int]:
    ai = int(a)
    aj = int(b)
    return (ai, aj) if ai <= aj else (aj, ai)


def _canonical_edit_bucket(edit: ProductEdit, reactant_bond_class: dict[tuple[int, int], int]) -> int:
    action = int(edit.action_type)
    if action == AR_ACTION_BOND:
        return 10
    if action == AR_ACTION_CHARGE:
        return 20
    if action == AR_ACTION_EXPLICIT_H:
        return 30
    if action == AR_ACTION_CHIRAL:
        return 40
    if action == AR_ACTION_STEREO:
        return 50
    if action == AR_ACTION_ATOM:
        return 60
    return 70


def _canonical_edit_order_key(
    edit: ProductEdit,
    reactant_bond_class: dict[tuple[int, int], int],
    *,
    edit_order_mode: str = "atommap_first",
) -> tuple[Any, ...]:
    if int(edit.action_type) == AR_ACTION_STOP:
        return (10**9, 99, tuple(), 0)
    atoms = _edit_atom_maps(edit)
    center = atoms[0] if atoms else 10**9
    action = int(edit.action_type)
    bucket = _canonical_edit_bucket(edit, reactant_bond_class)
    mode = str(edit_order_mode or "atommap_first").lower()
    if mode in {"type_first", "bucket_first", "phase_first"}:
        old_value = int(reactant_bond_class.get(_map_pair_key(edit.atom_map_i, edit.atom_map_j), 0))
        return (bucket, action, old_value, int(edit.value), atoms)
    return (center, bucket, atoms, int(edit.value))


def _canonicalize_edit_order(
    edits: list[ProductEdit],
    *,
    reactant_bond_class: dict[tuple[int, int], int] | None = None,
    include_stop: bool = True,
    edit_order_mode: str = "atommap_first",
) -> list[ProductEdit]:
    reactant_bond_class = reactant_bond_class or {}
    stop_edits = [edit for edit in edits if int(edit.action_type) == AR_ACTION_STOP]
    body = [edit for edit in edits if int(edit.action_type) != AR_ACTION_STOP]
    body = sorted(
        body,
        key=lambda edit: _canonical_edit_order_key(
            edit,
            reactant_bond_class,
            edit_order_mode=edit_order_mode,
        ),
    )
    if include_stop and stop_edits:
        return [*body, ProductEdit(AR_ACTION_STOP)]
    return body


def _maybe_swap_bond_atoms(
    edit: ProductEdit,
    *,
    mode: str,
    salt: str,
    index: int,
) -> ProductEdit:
    if int(edit.action_type) != AR_ACTION_BOND:
        return edit
    mode_norm = str(mode or "none").lower()
    ai = int(edit.atom_map_i)
    aj = int(edit.atom_map_j)
    if mode_norm in {"canonical", "sorted", "sort"}:
        do_swap = ai > aj
    elif mode_norm in {"hash_swap", "deterministic_random", "random_hash"}:
        key = f"{salt}|{index}|{ai}|{aj}|{int(edit.value)}".encode("utf-8")
        do_swap = bool(hashlib.blake2b(key, digest_size=1).digest()[0] & 1)
    else:
        do_swap = False
    if not do_swap:
        return edit
    return ProductEdit(
        action_type=int(edit.action_type),
        atom_map_i=aj,
        atom_map_j=ai,
        value=int(edit.value),
        stereo_atom_maps=edit.stereo_atom_maps,
        cip_target=edit.cip_target,
        explicit_h_no_implicit=edit.explicit_h_no_implicit,
        bond_dir=edit.bond_dir,
    )


def _load_rdkit() -> Any:
    try:
        from rdkit import Chem, RDLogger
    except Exception as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("RDKit is required for mapped-SMILES Product edit extraction") from exc
    RDLogger.DisableLog("rdApp.*")
    return Chem


def _mol_from_smiles(smiles: str) -> Any:
    Chem = _load_rdkit()
    mol = Chem.MolFromSmiles(str(smiles), sanitize=False)
    if mol is None:
        raise ValueError("RDKit failed to parse mapped SMILES")
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        mol.UpdatePropertyCache(strict=False)
    return mol


def _mapped_atoms(mol: Any) -> dict[int, Any]:
    out: dict[int, Any] = {}
    for atom in mol.GetAtoms():
        amap = int(atom.GetAtomMapNum())
        if amap <= 0:
            continue
        if amap in out:
            raise ValueError(f"duplicate atom map {amap}")
        out[amap] = atom
    if not out:
        raise ValueError("mapped molecule has no positive atom maps")
    return out


def _bond_class(bond: Any | None) -> int:
    if bond is None:
        return 0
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
    if abs(value - 1.5) < 0.25:
        return 4
    if abs(value - 3.0) < 0.25:
        return 3
    if abs(value - 2.0) < 0.25:
        return 2
    return 1


def _bond_type_from_class(value: int) -> Any:
    Chem = _load_rdkit()
    cls = int(value)
    if cls == 1:
        return Chem.rdchem.BondType.SINGLE
    if cls == 2:
        return Chem.rdchem.BondType.DOUBLE
    if cls == 3:
        return Chem.rdchem.BondType.TRIPLE
    if cls == 4:
        return Chem.rdchem.BondType.AROMATIC
    raise ValueError(f"bond class {value} cannot be converted to an RDKit bond type")


def _chiral_class(atom: Any | None) -> int:
    if atom is None:
        return 0
    Chem = _load_rdkit()
    tag = atom.GetChiralTag()
    if tag == Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW:
        return 1
    if tag == Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW:
        return 2
    if tag == Chem.rdchem.ChiralType.CHI_OTHER:
        return 3
    return 0


def _chiral_type_from_class(value: int) -> Any:
    Chem = _load_rdkit()
    cls = int(value)
    if cls == 1:
        return Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW
    if cls == 2:
        return Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW
    if cls == 3:
        return Chem.rdchem.ChiralType.CHI_OTHER
    return Chem.rdchem.ChiralType.CHI_UNSPECIFIED


def _stereo_class(bond: Any | None) -> int:
    if bond is None:
        return 0
    Chem = _load_rdkit()
    stereo = bond.GetStereo()
    mapping = {
        Chem.rdchem.BondStereo.STEREOANY: 1,
        Chem.rdchem.BondStereo.STEREOZ: 2,
        Chem.rdchem.BondStereo.STEREOE: 3,
        Chem.rdchem.BondStereo.STEREOCIS: 4,
        Chem.rdchem.BondStereo.STEREOTRANS: 5,
    }
    return int(mapping.get(stereo, 0))


def _stereo_from_class(value: int) -> Any:
    Chem = _load_rdkit()
    mapping = {
        1: Chem.rdchem.BondStereo.STEREOANY,
        2: Chem.rdchem.BondStereo.STEREOZ,
        3: Chem.rdchem.BondStereo.STEREOE,
        4: Chem.rdchem.BondStereo.STEREOCIS,
        5: Chem.rdchem.BondStereo.STEREOTRANS,
    }
    return mapping.get(int(value), Chem.rdchem.BondStereo.STEREONONE)


def _bond_between(mol: Any, atom_a: Any, atom_b: Any) -> Any | None:
    return mol.GetBondBetweenAtoms(int(atom_a.GetIdx()), int(atom_b.GetIdx()))


def _bond_stereo_atom_maps(bond: Any | None) -> tuple[int, int, int, int] | None:
    if bond is None:
        return None
    stereo_atoms = tuple(int(x) for x in bond.GetStereoAtoms())
    if len(stereo_atoms) != 2:
        return None
    mol = bond.GetOwningMol()
    a0 = int(mol.GetAtomWithIdx(stereo_atoms[0]).GetAtomMapNum())
    a1 = int(bond.GetBeginAtom().GetAtomMapNum())
    a2 = int(bond.GetEndAtom().GetAtomMapNum())
    a3 = int(mol.GetAtomWithIdx(stereo_atoms[1]).GetAtomMapNum())
    if min(a0, a1, a2, a3) <= 0:
        return None
    return (a0, a1, a2, a3)


def _axis_map_from_reactants(reactants_mapped: str) -> dict[int, int]:
    mol = b0._mol_from_smiles(reactants_mapped)
    maps = [int(atom.GetAtomMapNum()) for atom in mol.GetAtoms() if int(atom.GetAtomMapNum()) > 0]
    return {amap: idx for idx, amap in enumerate(maps)}


def _cip_class(target_cip: str | None) -> int:
    if target_cip == "R":
        return 1
    if target_cip == "S":
        return 2
    if target_cip:
        return 3
    return 0


def _cip_target_from_class(value: int) -> str | None:
    if int(value) == 1:
        return "R"
    if int(value) == 2:
        return "S"
    return None


def _stereo_class_from_rdkit(stereo: Any) -> int:
    Chem = _load_rdkit()
    mapping = {
        Chem.rdchem.BondStereo.STEREOANY: 1,
        Chem.rdchem.BondStereo.STEREOZ: 2,
        Chem.rdchem.BondStereo.STEREOE: 3,
        Chem.rdchem.BondStereo.STEREOCIS: 4,
        Chem.rdchem.BondStereo.STEREOTRANS: 5,
    }
    return int(mapping.get(stereo, 0))


def _bond_dir_from_name(name: str | None) -> Any:
    Chem = _load_rdkit()
    if not name:
        return None
    return getattr(Chem.rdchem.BondDir, str(name), None)


def gold_edits_from_mapped_reaction(
    mapped_reaction_smiles: str,
    *,
    charge_min: int = -4,
    charge_max: int = 4,
    include_atom_edits: bool = True,
    include_chiral_edits: bool = True,
    include_stereo_edits: bool = True,
    include_explicit_h_edits: bool = True,
    explicit_h_max: int = 7,
    include_stop: bool = True,
    canonical_order: bool = False,
    edit_order_mode: str = "atommap_first",
) -> tuple[list[ProductEdit], dict[int, int]]:
    reactants, products = split_mapped_reaction(mapped_reaction_smiles)
    b0_edits, r_mol, _p_mol = b0.extract_gold_edits(reactants, products)
    r_atoms = b0._mapped_atoms(r_mol)
    reactant_maps = [int(atom.GetAtomMapNum()) for atom in r_mol.GetAtoms() if int(atom.GetAtomMapNum()) > 0]
    map_to_axis = _axis_map_from_reactants(reactants)
    edits: list[ProductEdit] = []
    reactant_bond_class: dict[tuple[int, int], int] = {}
    for edit in b0_edits.bond_edits:
        atom_a = r_atoms.get(int(edit.map_a))
        atom_b = r_atoms.get(int(edit.map_b))
        if atom_a is not None and atom_b is not None:
            reactant_bond_class[_map_pair_key(int(edit.map_a), int(edit.map_b))] = _bond_class(
                _bond_between(r_mol, atom_a, atom_b)
            )
        edits.append(ProductEdit(AR_ACTION_BOND, int(edit.map_a), int(edit.map_b), int(edit.bond_class)))
    for edit in b0_edits.charge_edits:
        value = max(0, min(int(charge_max) - int(charge_min), int(edit.formal_charge) - int(charge_min)))
        edits.append(ProductEdit(AR_ACTION_CHARGE, int(edit.atom_map), 0, int(value)))
    if include_explicit_h_edits:
        for edit in b0_edits.explicit_h_edits:
            value = max(0, min(int(explicit_h_max), int(edit.num_explicit_h)))
            edits.append(
                ProductEdit(
                    AR_ACTION_EXPLICIT_H,
                    int(edit.atom_map),
                    0,
                    int(value),
                    explicit_h_no_implicit=bool(edit.no_implicit),
                )
            )
    if include_chiral_edits:
        for edit in b0_edits.cip_edits:
            edits.append(
                ProductEdit(
                    AR_ACTION_CHIRAL,
                    int(edit.atom_map),
                    0,
                    _cip_class(edit.target_cip),
                    cip_target=edit.target_cip,
                )
            )
    if include_stereo_edits:
        for edit in b0_edits.stereo_edits:
            stereo_maps = None
            if edit.stereo_atom_maps is not None:
                stereo_maps = (
                    int(edit.stereo_atom_maps[0]),
                    int(edit.product_begin_map),
                    int(edit.product_end_map),
                    int(edit.stereo_atom_maps[1]),
                )
            edits.append(
                ProductEdit(
                    AR_ACTION_STEREO,
                    int(edit.map_a),
                    int(edit.map_b),
                    _stereo_class_from_rdkit(edit.stereo),
                    stereo_atom_maps=stereo_maps,
                    bond_dir=str(edit.bond_dir).split(".")[-1],
                )
            )
    if include_atom_edits:
        for amap in reactant_maps:
            if int(amap) not in b0_edits.product_maps and int(amap) in r_atoms:
                edits.append(ProductEdit(AR_ACTION_ATOM, int(amap), 0, 0))
    if bool(canonical_order):
        edits = _canonicalize_edit_order(
            edits,
            reactant_bond_class=reactant_bond_class,
            include_stop=False,
            edit_order_mode=edit_order_mode,
        )
    if include_stop:
        edits.append(ProductEdit(AR_ACTION_STOP))
    return edits, map_to_axis


def clear_atom_maps(mol: Any) -> None:
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)


def canonical_product_smiles_from_edits(
    reactants_mapped: str,
    edits: list[ProductEdit],
    *,
    charge_min: int = -4,
    keep_atom_maps: set[int] | None = None,
) -> str:
    Chem = _load_rdkit()
    mol = Chem.RWMol(b0._mol_from_smiles(reactants_mapped))
    map_to_idx = {
        int(atom.GetAtomMapNum()): int(atom.GetIdx())
        for atom in mol.GetAtoms()
        if int(atom.GetAtomMapNum()) > 0
    }
    delete_maps: list[int] = []
    valence_changed_maps: set[int] = set()
    explicit_h_maps: set[int] = set()
    cip_targets: dict[int, str] = {}
    for edit in edits:
        if int(edit.action_type) == AR_ACTION_STOP:
            break
        if int(edit.action_type) == AR_ACTION_ATOM and int(edit.value) == 0:
            delete_maps.append(int(edit.atom_map_i))
            continue
        if int(edit.atom_map_i) not in map_to_idx:
            raise ValueError(f"edit references absent atom map {edit.atom_map_i}")
        i = map_to_idx[int(edit.atom_map_i)]
        if int(edit.action_type) == AR_ACTION_BOND:
            if int(edit.atom_map_j) not in map_to_idx:
                raise ValueError(f"bond edit references absent atom map {edit.atom_map_j}")
            j = map_to_idx[int(edit.atom_map_j)]
            old = mol.GetBondBetweenAtoms(i, j)
            if old is not None:
                mol.RemoveBond(i, j)
            if int(edit.value) > 0:
                mol.AddBond(i, j, _bond_type_from_class(int(edit.value)))
                bond = mol.GetBondBetweenAtoms(i, j)
                if bond is not None and int(edit.value) == 4:
                    bond.SetIsAromatic(True)
            valence_changed_maps.update((int(edit.atom_map_i), int(edit.atom_map_j)))
        elif int(edit.action_type) == AR_ACTION_CHARGE:
            mol.GetAtomWithIdx(i).SetFormalCharge(int(edit.value) + int(charge_min))
            valence_changed_maps.add(int(edit.atom_map_i))
        elif int(edit.action_type) == AR_ACTION_CHIRAL:
            target = edit.cip_target if edit.cip_target is not None else _cip_target_from_class(int(edit.value))
            if target is not None:
                cip_targets[int(edit.atom_map_i)] = target
            else:
                mol.GetAtomWithIdx(i).SetChiralTag(Chem.rdchem.ChiralType.CHI_UNSPECIFIED)
        elif int(edit.action_type) == AR_ACTION_EXPLICIT_H:
            atom = mol.GetAtomWithIdx(i)
            atom.SetNumExplicitHs(max(0, int(edit.value)))
            atom.SetNoImplicit(bool(edit.explicit_h_no_implicit or int(edit.value) > 0))
            explicit_h_maps.add(int(edit.atom_map_i))
        elif int(edit.action_type) == AR_ACTION_STEREO:
            if int(edit.atom_map_j) not in map_to_idx:
                raise ValueError(f"stereo edit references absent atom map {edit.atom_map_j}")
            j = map_to_idx[int(edit.atom_map_j)]
            bond = mol.GetBondBetweenAtoms(i, j)
            if bond is not None:
                direction = _bond_dir_from_name(str(edit.bond_dir) if edit.bond_dir is not None else "")
                if direction is not None:
                    bond.SetBondDir(direction)
                bond.SetStereo(Chem.rdchem.BondStereo.STEREONONE)
                if edit.stereo_atom_maps is not None:
                    stereo_idx = [map_to_idx.get(int(x), -1) for x in edit.stereo_atom_maps]
                    if min(stereo_idx) >= 0:
                        bond.SetStereoAtoms(int(stereo_idx[0]), int(stereo_idx[3]))
                        bond.SetStereo(_stereo_from_class(int(edit.value)))
                else:
                    left = [a.GetIdx() for a in mol.GetAtomWithIdx(i).GetNeighbors() if int(a.GetIdx()) != int(j)]
                    right = [a.GetIdx() for a in mol.GetAtomWithIdx(j).GetNeighbors() if int(a.GetIdx()) != int(i)]
                    if left and right:
                        bond.SetStereoAtoms(int(left[0]), int(right[0]))
                        bond.SetStereo(_stereo_from_class(int(edit.value)))
    b0._refresh_aromatic_flags_from_bonds(mol)
    for amap in sorted(valence_changed_maps):
        if amap in explicit_h_maps:
            continue
        idx = map_to_idx.get(int(amap))
        if idx is None:
            continue
        atom = mol.GetAtomWithIdx(int(idx))
        atom.SetNumExplicitHs(0)
        atom.SetNoImplicit(False)
    if keep_atom_maps is not None:
        keep = {int(m) for m in keep_atom_maps if int(m) > 0}
        for amap in list(map_to_idx):
            if int(amap) not in keep:
                delete_maps.append(int(amap))
    delete_indices = sorted((map_to_idx[m] for m in set(delete_maps) if m in map_to_idx), reverse=True)
    for atom_idx in delete_indices:
        mol.RemoveAtom(int(atom_idx))
    out = mol.GetMol()
    out.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(out)
    final_map_to_idx = b0._map_to_idx(out)
    if cip_targets:
        complete_cip_targets = b0._target_cip_by_map(out)
        complete_cip_targets.update(cip_targets)
        b0._set_cip_chirality(out, final_map_to_idx, complete_cip_targets)
    clear_atom_maps(out)
    return Chem.MolToSmiles(out, isomericSmiles=True, canonical=True)


def canonical_product_smiles_from_mapped(products_mapped: str, *, isomeric: bool = True) -> str:
    mol = b0._mol_from_smiles(products_mapped)
    return b0._canonical_mapped_only_from_mol(mol, isomeric=isomeric)


def canonical_full_product_smiles_from_mapped(products_mapped: str, *, isomeric: bool = True) -> str:
    mol = b0._mol_from_smiles(products_mapped)
    return b0._canonical_from_mol(mol, isomeric=isomeric)


def edits_to_ar_tensors(
    edits: list[ProductEdit],
    map_to_axis: dict[int, int],
    *,
    max_steps: int,
    device: torch.device | None = None,
    strict_max_steps: bool = True,
    bond_atom_order_mode: str = "none",
    bond_atom_order_salt: str = "",
) -> dict[str, torch.Tensor]:
    steps = int(max_steps)
    if len(edits) > steps:
        if strict_max_steps:
            raise RuntimeError(f"Product AR edit sequence length {len(edits)} exceeds max_steps={steps}")
        edits = list(edits[: steps - 1]) + [ProductEdit(AR_ACTION_STOP)]
    action = torch.full((steps,), AR_ACTION_STOP, dtype=torch.long, device=device)
    atom_i = torch.zeros((steps,), dtype=torch.long, device=device)
    atom_j = torch.zeros((steps,), dtype=torch.long, device=device)
    value = torch.zeros((steps,), dtype=torch.long, device=device)
    valid = torch.zeros((steps,), dtype=torch.bool, device=device)
    for idx, raw_edit in enumerate(edits):
        edit = _maybe_swap_bond_atoms(
            raw_edit,
            mode=bond_atom_order_mode,
            salt=bond_atom_order_salt,
            index=idx,
        )
        action[idx] = int(edit.action_type)
        atom_i[idx] = int(map_to_axis.get(int(edit.atom_map_i), 0))
        atom_j[idx] = int(map_to_axis.get(int(edit.atom_map_j), 0))
        value[idx] = int(edit.value)
        valid[idx] = True
    return {
        "product_ar_action_type": action,
        "product_ar_atom_i": atom_i,
        "product_ar_atom_j": atom_j,
        "product_ar_value": value,
        "product_ar_valid_mask": valid,
    }


def mapped_product_ar_labels(
    batch: dict[str, Any],
    *,
    max_steps: int,
    charge_min: int = -4,
    charge_max: int = 4,
    include_atom_edits: bool = True,
    include_chiral_edits: bool = True,
    include_stereo_edits: bool = True,
    include_explicit_h_edits: bool = True,
    explicit_h_max: int = 7,
    strict_max_steps: bool = True,
    require_mapped: bool = False,
    canonical_order: bool = False,
    edit_order_mode: str = "atommap_first",
    bond_atom_order_mode: str = "none",
) -> dict[str, torch.Tensor]:
    dense = dense_product_ar_labels(
        batch,
        max_steps=max_steps,
        charge_min=charge_min,
        charge_max=charge_max,
        include_atom_edits=include_atom_edits,
        strict_max_steps=strict_max_steps,
    )
    mapped = batch.get("mapped_reaction_smiles") or []
    if isinstance(mapped, str):
        mapped = [mapped]
    bsz = int(dense["product_ar_action_type"].shape[0])
    action = dense["product_ar_action_type"].clone()
    atom_i = dense["product_ar_atom_i"].clone()
    atom_j = dense["product_ar_atom_j"].clone()
    value = dense["product_ar_value"].clone()
    valid = dense["product_ar_valid_mask"].clone()
    edit_count = dense["product_ar_edit_count"].clone()
    has_supervision = dense["product_ar_has_supervision"].clone()
    mapped_success = torch.zeros((bsz,), device=action.device, dtype=torch.bool)
    mapped_available = torch.zeros((bsz,), device=action.device, dtype=torch.bool)
    for bidx in range(bsz):
        rxn = str(mapped[bidx] if bidx < len(mapped) else "").strip()
        if not rxn:
            if require_mapped:
                raise RuntimeError(f"missing mapped_reaction_smiles for Product AR label row {bidx}")
            continue
        mapped_available[bidx] = True
        try:
            edits, map_to_axis = gold_edits_from_mapped_reaction(
                rxn,
                charge_min=charge_min,
                charge_max=charge_max,
                include_atom_edits=include_atom_edits,
                include_chiral_edits=include_chiral_edits,
                include_stereo_edits=include_stereo_edits,
                include_explicit_h_edits=include_explicit_h_edits,
                explicit_h_max=explicit_h_max,
                include_stop=True,
                canonical_order=canonical_order,
                edit_order_mode=edit_order_mode,
            )
            tensors = edits_to_ar_tensors(
                edits,
                map_to_axis,
                max_steps=max_steps,
                device=action.device,
                strict_max_steps=strict_max_steps,
                bond_atom_order_mode=bond_atom_order_mode,
                bond_atom_order_salt=rxn,
            )
        except Exception as exc:
            if require_mapped:
                raise RuntimeError(f"failed to build mapped Product AR labels for row {bidx}: {exc}") from exc
            has_supervision[bidx] = False
            valid[bidx] = False
            edit_count[bidx] = 0
            continue
        action[bidx] = tensors["product_ar_action_type"]
        atom_i[bidx] = tensors["product_ar_atom_i"]
        atom_j[bidx] = tensors["product_ar_atom_j"]
        value[bidx] = tensors["product_ar_value"]
        valid[bidx] = tensors["product_ar_valid_mask"]
        edit_count[bidx] = int(tensors["product_ar_valid_mask"].sum().item())
        has_supervision[bidx] = True
        mapped_success[bidx] = True
    return {
        "product_ar_action_type": action,
        "product_ar_atom_i": atom_i,
        "product_ar_atom_j": atom_j,
        "product_ar_value": value,
        "product_ar_valid_mask": valid,
        "product_ar_edit_count": edit_count,
        "product_ar_has_supervision": has_supervision,
        "product_ar_mapped_label_available": mapped_available,
        "product_ar_mapped_label_success": mapped_success,
    }


def dense_product_ar_labels(
    batch: dict[str, Any],
    *,
    max_steps: int,
    charge_min: int = -4,
    charge_max: int = 4,
    include_atom_edits: bool = True,
    strict_max_steps: bool = True,
) -> dict[str, torch.Tensor]:
    if "P_bond_type_matrix" not in batch:
        raise KeyError("dense Product AR labels require batch['P_bond_type_matrix']")
    product_bond = batch["P_bond_type_matrix"].long()
    device = product_bond.device
    reactant_bond = batch.get("R_bond_type_matrix")
    if reactant_bond is None:
        reactant_bond = torch.zeros_like(product_bond)
    reactant_bond = reactant_bond.to(device=device).long()
    atom_mask = batch["R_atom_mask"].to(device=device).bool()
    product_present = batch.get("product_atom_present_mask")
    if product_present is None:
        product_present = atom_mask
    else:
        product_present = product_present.to(device=device).bool() & atom_mask
    reactant_charge = batch.get("formal_charge")
    if reactant_charge is None:
        reactant_charge = torch.zeros_like(atom_mask, dtype=torch.long)
    reactant_charge = reactant_charge.to(device=device).long()
    product_charge = batch.get("product_formal_charge")
    if product_charge is None:
        product_charge = reactant_charge
    product_charge = product_charge.to(device=device).long()
    bond_valid = batch.get("bond_valid_mask")
    if bond_valid is None:
        bond_valid = atom_mask[:, :, None] & atom_mask[:, None, :]
    bond_valid = bond_valid.to(device=device).bool()

    bsz, n, _ = product_bond.shape
    max_steps_int = int(max_steps)
    action = torch.full((bsz, max_steps_int), AR_ACTION_STOP, dtype=torch.long, device=device)
    atom_i = torch.zeros((bsz, max_steps_int), dtype=torch.long, device=device)
    atom_j = torch.zeros((bsz, max_steps_int), dtype=torch.long, device=device)
    value = torch.zeros((bsz, max_steps_int), dtype=torch.long, device=device)
    valid = torch.zeros((bsz, max_steps_int), dtype=torch.bool, device=device)
    edit_count = torch.zeros((bsz,), dtype=torch.long, device=device)

    for bidx in range(bsz):
        edits: list[tuple[int, int, int, int]] = []
        active = torch.nonzero(atom_mask[bidx], as_tuple=False).flatten().tolist()
        for offset, i in enumerate(active):
            for j in active[offset + 1 :]:
                if not bool(bond_valid[bidx, i, j]):
                    continue
                if not (bool(product_present[bidx, i]) and bool(product_present[bidx, j])):
                    continue
                r_val = int(reactant_bond[bidx, i, j].clamp(0, 4).item())
                p_val = int(product_bond[bidx, i, j].clamp(0, 4).item())
                if r_val != p_val:
                    edits.append((AR_ACTION_BOND, int(i), int(j), p_val))
        for i in active:
            if not bool(product_present[bidx, i]):
                continue
            r_charge = int(reactant_charge[bidx, i].item())
            p_charge = int(product_charge[bidx, i].item())
            if r_charge != p_charge:
                cls = max(0, min(int(charge_max) - int(charge_min), p_charge - int(charge_min)))
                edits.append((AR_ACTION_CHARGE, int(i), 0, int(cls)))
        if include_atom_edits:
            for i in active:
                if not bool(product_present[bidx, i]):
                    edits.append((AR_ACTION_ATOM, int(i), 0, 0))
        edits.append((AR_ACTION_STOP, 0, 0, 0))
        if len(edits) > max_steps_int:
            if strict_max_steps:
                raise RuntimeError(
                    f"Product AR dense edit sequence length {len(edits)} exceeds max_steps={max_steps_int}"
                )
            edits = edits[: max_steps_int - 1] + [(AR_ACTION_STOP, 0, 0, 0)]
        edit_count[bidx] = int(len(edits))
        for sidx, (atype, ai, aj, aval) in enumerate(edits):
            action[bidx, sidx] = int(atype)
            atom_i[bidx, sidx] = int(ai)
            atom_j[bidx, sidx] = int(aj)
            value[bidx, sidx] = int(aval)
            valid[bidx, sidx] = True

    return {
        "product_ar_action_type": action,
        "product_ar_atom_i": atom_i,
        "product_ar_atom_j": atom_j,
        "product_ar_value": value,
        "product_ar_valid_mask": valid,
        "product_ar_edit_count": edit_count,
        "product_ar_has_supervision": torch.ones((bsz,), device=device, dtype=torch.bool),
    }


def ensure_dense_product_ar_labels(
    batch: dict[str, Any],
    *,
    max_steps: int,
    charge_min: int = -4,
    charge_max: int = 4,
    include_atom_edits: bool = True,
    label_source: str = "dense",
    include_chiral_edits: bool = True,
    include_stereo_edits: bool = True,
    include_explicit_h_edits: bool = True,
    explicit_h_max: int = 7,
    require_mapped: bool = False,
    strict_max_steps: bool = True,
    flat_pair_tokens: bool = False,
    canonical_order: bool = False,
    edit_order_mode: str = "atommap_first",
    bond_atom_order_mode: str = "none",
    value_as_head: bool = False,
) -> dict[str, Any]:
    def _ensure_flat_labels(existing: dict[str, Any]) -> dict[str, Any]:
        existing_value_as_head = bool(existing.get("product_ar_value_as_head", False))
        if "product_ar_flat_token_id" in existing and (
            not bool(flat_pair_tokens) or "product_ar_flat_is_pair" in existing
        ) and existing_value_as_head == bool(value_as_head):
            return existing
        required = (
            "product_ar_action_type",
            "product_ar_atom_i",
            "product_ar_atom_j",
            "product_ar_value",
            "product_ar_valid_mask",
        )
        if not all(key in existing for key in required):
            return existing
        flat = flatten_composite_ar_labels(
            action_type=existing["product_ar_action_type"],
            atom_i=existing["product_ar_atom_i"],
            atom_j=existing["product_ar_atom_j"],
            value=existing["product_ar_value"],
            valid_mask=existing["product_ar_valid_mask"],
            max_tokens=max_steps,
            use_pair_tokens=bool(flat_pair_tokens),
            num_atoms=int(batch["R_atom_mask"].shape[1]) if "R_atom_mask" in batch else None,
            strict=strict_max_steps,
            value_as_head=bool(value_as_head),
        )
        existing.update(flat)
        return existing

    if "product_ar_action_type" in batch:
        return _ensure_flat_labels(batch)
    if str(label_source or "dense").lower() in {"mapped", "mapped_smiles", "b0", "gold_edits"}:
        labels = mapped_product_ar_labels(
            batch,
            max_steps=max_steps,
            charge_min=charge_min,
            charge_max=charge_max,
            include_atom_edits=include_atom_edits,
            include_chiral_edits=include_chiral_edits,
            include_stereo_edits=include_stereo_edits,
            include_explicit_h_edits=include_explicit_h_edits,
            explicit_h_max=explicit_h_max,
            require_mapped=require_mapped,
            strict_max_steps=strict_max_steps,
            canonical_order=canonical_order,
            edit_order_mode=edit_order_mode,
            bond_atom_order_mode=bond_atom_order_mode,
        )
    else:
        labels = dense_product_ar_labels(
            batch,
            max_steps=max_steps,
            charge_min=charge_min,
            charge_max=charge_max,
            include_atom_edits=include_atom_edits,
            strict_max_steps=strict_max_steps,
        )
    batch.update(labels)
    return _ensure_flat_labels(batch)
