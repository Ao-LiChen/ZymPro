from __future__ import annotations
from pathlib import Path
import numpy as np
import torch


REACTION_KEYS = ("R_global", "R_atom_pool", "R_pair_pool", "R_meta")

ENZYME_KEYS = (
    "E_global",
    "E_context_pool",
    "E_active_global",
    "E_binding_global",
    "E_site_pool",
    "E_structure_meta",
)

class ReactionFeatureStore:
    def __init__(self, pooled_cache_dir: Path, set_cache_dir: Path, split: str) -> None:
        pooled_path = pooled_cache_dir / f"{split}_reactants.npz"
        with np.load(pooled_path, allow_pickle=False) as source:
            pooled_work_id = np.asarray(source["work_id"], dtype=np.int64).copy()
            self.pooled = {key: np.asarray(source[key]).copy() for key in REACTION_KEYS}

        self.work_id = np.load(set_cache_dir / f"{split}_work_id.npy", mmap_mode="r")
        self.atom_offsets = np.load(
            set_cache_dir / f"{split}_atom_offsets.npy", mmap_mode="r"
        )
        self.atom_tokens = np.load(
            set_cache_dir / f"{split}_atom_tokens.npy", mmap_mode="r"
        )
        self.atom_token_dim = int(self.atom_tokens.shape[-1])
        bonded_pair_path = set_cache_dir / f"{split}_bonded_pair_mean.npy"
        self.bonded_pair_mean = (
            np.load(bonded_pair_path, mmap_mode="r")
            if bonded_pair_path.exists()
            else None
        )
        self.bonded_pair_dim = (
            int(self.bonded_pair_mean.shape[-1])
            if self.bonded_pair_mean is not None
            else 0
        )
        self.component_offsets = np.load(
            set_cache_dir / f"{split}_component_offsets.npy", mmap_mode="r"
        )
        self.component_tokens = np.load(
            set_cache_dir / f"{split}_component_tokens.npy", mmap_mode="r"
        )
        if not np.array_equal(pooled_work_id, self.work_id):
            raise ValueError(f"{split} pooled/ragged work-id order differs")
        row_count = len(pooled_work_id)
        if self.atom_offsets.shape != (row_count + 1,):
            raise ValueError(f"{split} atom offsets do not cover all rows")
        if self.component_offsets.shape != (row_count + 1,):
            raise ValueError(f"{split} component offsets do not cover all rows")
        if self.bonded_pair_mean is not None and self.bonded_pair_mean.shape[0] != len(
            self.atom_tokens
        ):
            raise ValueError(f"{split} bonded-pair rows differ from atom-token rows")

    def build(
        self,
        rows: np.ndarray,
        candidate_width: int,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        features: dict[str, torch.Tensor] = {}
        for key in REACTION_KEYS:
            value = _float_to_device(self.pooled[key][rows], device)
            features[key] = value[:, None, :].expand(-1, candidate_width, -1)

        atom_lengths = self.atom_offsets[rows + 1] - self.atom_offsets[rows]
        component_lengths = self.component_offsets[rows + 1] - self.component_offsets[rows]
        max_atoms = max(int(atom_lengths.max(initial=0)), 1)
        max_components = max(int(component_lengths.max(initial=0)), 1)
        atom_values = np.zeros(
            (len(rows), max_atoms, self.atom_tokens.shape[-1]), dtype=np.float16
        )
        atom_mask = np.zeros((len(rows), max_atoms), dtype=np.bool_)
        bonded_pair_values = (
            np.zeros(
                (len(rows), max_atoms, self.bonded_pair_dim), dtype=np.float16
            )
            if self.bonded_pair_mean is not None
            else None
        )
        component_values = np.zeros(
            (len(rows), max_components, self.component_tokens.shape[-1]), dtype=np.float16
        )
        component_mask = np.zeros((len(rows), max_components), dtype=np.bool_)
        for batch_row, source_row_value in enumerate(rows.tolist()):
            source_row = int(source_row_value)
            atom_start = int(self.atom_offsets[source_row])
            atom_stop = int(self.atom_offsets[source_row + 1])
            component_start = int(self.component_offsets[source_row])
            component_stop = int(self.component_offsets[source_row + 1])
            atom_count = atom_stop - atom_start
            component_count = component_stop - component_start
            atom_values[batch_row, :atom_count] = self.atom_tokens[atom_start:atom_stop]
            if bonded_pair_values is not None:
                bonded_pair_values[batch_row, :atom_count] = self.bonded_pair_mean[
                    atom_start:atom_stop
                ]
            atom_mask[batch_row, :atom_count] = True
            component_values[batch_row, :component_count] = self.component_tokens[
                component_start:component_stop
            ]
            component_mask[batch_row, :component_count] = True

        atom = _float_to_device(atom_values, device)
        atom_valid = _mask_to_device(atom_mask, device)
        component = _float_to_device(component_values, device)
        component_valid = _mask_to_device(component_mask, device)
        features["R_atom_tokens"] = atom[:, None].expand(-1, candidate_width, -1, -1)
        features["R_atom_mask"] = atom_valid[:, None].expand(-1, candidate_width, -1)
        if bonded_pair_values is not None:
            bonded_pair = _float_to_device(bonded_pair_values, device)
            features["R_bonded_pair_mean"] = bonded_pair[:, None].expand(
                -1, candidate_width, -1, -1
            )
        features["R_component_tokens"] = component[:, None].expand(
            -1, candidate_width, -1, -1
        )
        features["R_component_mask"] = component_valid[:, None].expand(
            -1, candidate_width, -1
        )
        return features

class EnzymeFeatureStore:
    RICH_KEYS = (
        "E_res_tokens",
        "E_res_mask",
        "E_pair_rep",
        "E_context_tokens",
        "E_context_mask",
    )

    def __init__(
        self,
        pooled_cache_dir: Path,
        set_cache_dir: Path,
        full_sequence_cache_dir: Path | None = None,
    ) -> None:
        pooled_path = pooled_cache_dir / "enzymes.npz"
        with np.load(pooled_path, allow_pickle=False) as source:
            pooled_ekey = np.asarray(source["ekey"]).copy()
            self.pooled = {key: np.asarray(source[key]).copy() for key in ENZYME_KEYS}
        rich_ekey = np.load(set_cache_dir / "enzyme_ekey.npy", mmap_mode="r")
        if not np.array_equal(pooled_ekey, rich_ekey):
            raise ValueError("pooled/rich enzyme-key order differs")
        self.rich = {
            key: np.load(set_cache_dir / f"{key}.npy", mmap_mode="r")
            for key in self.RICH_KEYS
        }
        self.count = len(pooled_ekey)
        if any(array.shape[0] != self.count for array in self.rich.values()):
            raise ValueError("rich enzyme arrays have different row counts")
        self.full_sequence: dict[str, np.ndarray] | None = None
        if full_sequence_cache_dir is not None:
            full_ekey = np.load(
                full_sequence_cache_dir / "enzyme_ekey.npy", mmap_mode="r"
            )
            if not np.array_equal(pooled_ekey, full_ekey):
                raise ValueError("pooled/full-sequence enzyme-key order differs")
            self.full_sequence = {
                "E_full_tokens": np.load(
                    full_sequence_cache_dir / "E_full_tokens.npy", mmap_mode="r"
                ),
                "E_full_mask": np.load(
                    full_sequence_cache_dir / "E_full_mask.npy", mmap_mode="r"
                ),
            }
            if any(
                array.shape[0] != self.count
                for array in self.full_sequence.values()
            ):
                raise ValueError("full-sequence arrays have different row counts")

    def build(
        self, enzyme_indices: np.ndarray, device: torch.device
    ) -> dict[str, torch.Tensor]:
        features = {
            key: _float_to_device(self.pooled[key][enzyme_indices], device)
            for key in ENZYME_KEYS
        }
        features["E_res_tokens"] = _float_to_device(
            self.rich["E_res_tokens"][enzyme_indices], device
        )
        features["E_res_mask"] = _mask_to_device(
            self.rich["E_res_mask"][enzyme_indices], device
        )
        features["E_pair_rep"] = _float_to_device(
            self.rich["E_pair_rep"][enzyme_indices], device
        )
        features["E_context_tokens"] = _float_to_device(
            self.rich["E_context_tokens"][enzyme_indices], device
        )
        features["E_context_mask"] = _mask_to_device(
            self.rich["E_context_mask"][enzyme_indices], device
        )
        if self.full_sequence is not None:
            features["E_full_tokens"] = _float_to_device(
                self.full_sequence["E_full_tokens"][enzyme_indices], device
            )
            features["E_full_mask"] = _mask_to_device(
                self.full_sequence["E_full_mask"][enzyme_indices], device
            )
        return features

def _float_to_device(value: np.ndarray, device: torch.device) -> torch.Tensor:
    array = np.ascontiguousarray(value)
    dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32
    return torch.from_numpy(array).to(device=device, dtype=dtype)

def _mask_to_device(value: np.ndarray, device: torch.device) -> torch.Tensor:
    array = np.ascontiguousarray(value, dtype=np.bool_)
    return torch.from_numpy(array).to(device=device)
