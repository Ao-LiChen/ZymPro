from __future__ import annotations

from typing import Any
from rdkit import Chem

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

def _canonical_from_mol(mol: Any, *, isomeric: bool = True) -> str:
    out = Chem.Mol(mol)
    for atom in out.GetAtoms():
        atom.SetAtomMapNum(0)
    Chem.AssignStereochemistry(out, cleanIt=True, force=True)
    return Chem.MolToSmiles(out, isomericSmiles=bool(isomeric), canonical=True)


def canonical_product_smiles(products_mapped: str, *, isomeric: bool = True) -> str:
    return _canonical_from_mol(_mol_from_smiles(products_mapped), isomeric=isomeric)
