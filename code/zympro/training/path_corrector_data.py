from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


PATH_CORRECTOR_CACHE_SCHEMA = "zympro_corrector_verified_gsm_path_cache_v2"


class PathCache:
    """Load GSM trajectories selected for Corrector supervision."""

    def __init__(
        self,
        manifest_path: str | Path,
        *,
        require_cache_files: bool = True,
    ) -> None:
        self.manifest_path = Path(manifest_path).resolve()
        if not self.manifest_path.is_file():
            raise FileNotFoundError(
                f"missing GSM path manifest: {self.manifest_path}"
            )
        self.entries: dict[int, dict[str, Any]] = {}
        self.valid_entries: dict[int, dict[str, Any]] = {}
        with self.manifest_path.open("r", encoding="utf-8") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                if not raw_line.strip():
                    continue
                row = json.loads(raw_line)
                if not isinstance(row, dict) or "work_id" not in row:
                    raise ValueError(
                        "invalid GSM path manifest row at "
                        f"line={line_number}"
                    )
                if row.get("schema") != PATH_CORRECTOR_CACHE_SCHEMA:
                    raise ValueError(
                        "GSM path manifest schema mismatch at "
                        f"line={line_number}: expected={PATH_CORRECTOR_CACHE_SCHEMA!r} "
                        f"actual={row.get('schema')!r}"
                    )
                work_id = int(row["work_id"])
                if work_id in self.entries:
                    raise ValueError(
                        f"duplicate work_id={work_id} in {self.manifest_path}"
                    )
                self.entries[work_id] = row
                if not bool(row.get("path_loss_mask", False)):
                    continue
                cache_value = row.get("cache_npz")
                if not cache_value:
                    raise ValueError(
                        f"GSM path work_id={work_id} has no cache_npz"
                    )
                if "record_index" not in row or "barrier_index" not in row:
                    raise ValueError(
                        "GSM path manifest row missing mapping for "
                        f"work_id={work_id}"
                    )
                cache_path = Path(str(cache_value))
                if not cache_path.is_absolute():
                    cache_path = (self.manifest_path.parent / cache_path).resolve()
                row = {**row, "cache_npz": str(cache_path)}
                if require_cache_files and not cache_path.is_file():
                    raise FileNotFoundError(
                        f"missing GSM path cache work_id={work_id}: {cache_path}"
                    )
                self.valid_entries[work_id] = row

    def __len__(self) -> int:
        return len(self.valid_entries)

    def load(
        self,
        work_id: int,
        *,
        n_atoms: int,
        residual_target_scale_A: float,
    ) -> dict[str, np.ndarray | np.generic] | None:
        row = self.valid_entries.get(int(work_id))
        if row is None:
            return None
        scale = float(residual_target_scale_A)
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("residual_target_scale_A must be finite and positive")
        cache_path = Path(str(row["cache_npz"]))
        with np.load(cache_path, allow_pickle=False) as payload:
            required = {
                "path_xyz_A",
                "path_delta_A",
                "path_energy_eV",
                "path_arc_A",
                "barrier_index",
                "frame_mask",
                "work_id",
                "record_index",
            }
            missing = sorted(required - set(payload.files))
            if missing:
                raise KeyError(
                    f"GSM path cache work_id={work_id} missing keys: {missing}"
                )
            xyz = np.asarray(payload["path_xyz_A"], dtype=np.float32)
            delta_A = np.asarray(payload["path_delta_A"], dtype=np.float32)
            energy = np.asarray(payload["path_energy_eV"], dtype=np.float32)
            arc = np.asarray(payload["path_arc_A"], dtype=np.float32)
            frame_mask = np.asarray(payload["frame_mask"], dtype=np.bool_)
            barrier = int(np.asarray(payload["barrier_index"]).reshape(()))
            payload_work_id = int(np.asarray(payload["work_id"]).reshape(()))
            payload_record_index = int(np.asarray(payload["record_index"]).reshape(()))

        if payload_work_id != int(work_id):
            raise ValueError(
                "GSM path cache work_id mapping mismatch: "
                f"manifest={int(work_id)} payload={payload_work_id}"
            )
        if payload_record_index != int(row["record_index"]):
            raise ValueError(
                "GSM path cache record_index mapping mismatch: "
                f"work_id={work_id} manifest={int(row['record_index'])} "
                f"payload={payload_record_index}"
            )
        if barrier != int(row["barrier_index"]):
            raise ValueError(
                "GSM path cache barrier_index mapping mismatch: "
                f"work_id={work_id} manifest={int(row['barrier_index'])} "
                f"payload={barrier}"
            )

        if xyz.ndim != 3 or xyz.shape[1:] != (int(n_atoms), 3):
            raise ValueError(
                f"GSM path xyz shape mismatch work_id={work_id}: "
                f"expected [K,{int(n_atoms)},3], got {xyz.shape}"
            )
        frame_count = int(xyz.shape[0])
        if delta_A.shape != (frame_count, int(n_atoms), int(n_atoms)):
            raise ValueError(
                f"GSM path delta shape mismatch work_id={work_id}: "
                f"got {delta_A.shape}"
            )
        if energy.shape != (frame_count,) or arc.shape != (frame_count,):
            raise ValueError(
                f"GSM path scalar shape mismatch work_id={work_id}"
            )
        if frame_mask.shape != (frame_count,):
            raise ValueError(
                f"GSM path frame_mask shape mismatch work_id={work_id}"
            )
        if not 0 < barrier < frame_count - 1 or not bool(frame_mask[barrier]):
            raise ValueError(
                f"invalid internal barrier_index={barrier} work_id={work_id}"
            )
        if not (
            np.isfinite(xyz[frame_mask]).all()
            and np.isfinite(delta_A[frame_mask]).all()
            and np.isfinite(energy[frame_mask]).all()
            and np.isfinite(arc[frame_mask]).all()
        ):
            raise ValueError(f"non-finite GSM path values work_id={work_id}")
        symmetry_error = float(
            np.max(np.abs(delta_A - np.swapaxes(delta_A, 1, 2)))
        )
        diagonal_error = float(
            np.max(np.abs(np.diagonal(delta_A, axis1=1, axis2=2)))
        )
        if symmetry_error > 1.0e-5 or diagonal_error > 1.0e-5:
            raise ValueError(
                f"invalid path_delta_A symmetry work_id={work_id}: "
                f"sym={symmetry_error} diag={diagonal_error}"
            )
        return {
            "corrector_path_xyz_A": xyz,
            "corrector_path_delta": delta_A / np.float32(scale),
            "corrector_path_energy_eV": energy,
            "corrector_path_arc_A": arc,
            "corrector_path_frame_mask": frame_mask,
            "corrector_path_barrier_index": np.int64(barrier),
            "corrector_path_supervision_mask": np.bool_(True),
        }
