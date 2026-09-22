from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np


PATH_CORRECTOR_CACHE_SCHEMA = "zympro_corrector_verified_gsm_path_cache_v2"


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class VerifiedPathCache:
    """Read-only index for canonical GSM trajectories.

    The cache is deliberately separate from the released TS features.  Only
    rows with ``path_loss_mask=true`` are exposed as supervision; rejected
    rows remain in the manifest for coverage and failure-mode auditing.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        *,
        expected_sha256: str | None = None,
        require_cache_files: bool = True,
        require_expected_sha256: bool = False,
    ) -> None:
        self.manifest_path = Path(manifest_path).resolve()
        if not self.manifest_path.is_file():
            raise FileNotFoundError(
                f"missing verified path manifest: {self.manifest_path}"
            )
        self.manifest_sha256 = file_sha256(self.manifest_path)
        expected = str(expected_sha256 or "").strip().lower()
        if require_expected_sha256 and re.fullmatch(r"[0-9a-f]{64}", expected) is None:
            raise ValueError(
                "corrector_path_cache_required=true requires a non-empty "
                "64-hex corrector_path_manifest_sha256"
            )
        if expected and re.fullmatch(r"[0-9a-f]{64}", expected) is None:
            raise ValueError(
                "corrector_path_manifest_sha256 must be a 64-hex SHA256 digest"
            )
        if expected and self.manifest_sha256 != expected:
            raise RuntimeError(
                "verified path manifest SHA256 mismatch: "
                f"expected={expected} actual={self.manifest_sha256}"
            )

        self.entries: dict[int, dict[str, Any]] = {}
        self.valid_entries: dict[int, dict[str, Any]] = {}
        self._verified_cache_files: set[int] = set()
        with self.manifest_path.open("r", encoding="utf-8") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                if not raw_line.strip():
                    continue
                row = json.loads(raw_line)
                if not isinstance(row, dict) or "work_id" not in row:
                    raise ValueError(
                        "invalid verified path manifest row at "
                        f"line={line_number}"
                    )
                if row.get("schema") != PATH_CORRECTOR_CACHE_SCHEMA:
                    raise ValueError(
                        "verified path manifest schema mismatch at "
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
                        f"verified path work_id={work_id} has no cache_npz"
                    )
                cache_sha256 = str(row.get("cache_npz_sha256") or "").strip().lower()
                if len(cache_sha256) != 64 or any(
                    character not in "0123456789abcdef" for character in cache_sha256
                ):
                    raise ValueError(
                        f"verified path work_id={work_id} has invalid cache_npz_sha256"
                    )
                if "record_index" not in row or "barrier_index" not in row:
                    raise ValueError(
                        "verified path manifest row missing provenance for "
                        f"work_id={work_id}"
                    )
                cache_path = Path(str(cache_value))
                if not cache_path.is_absolute():
                    cache_path = (self.manifest_path.parent / cache_path).resolve()
                row = {**row, "cache_npz": str(cache_path)}
                if require_cache_files and not cache_path.is_file():
                    raise FileNotFoundError(
                        f"missing verified path cache work_id={work_id}: {cache_path}"
                    )
                self.valid_entries[work_id] = row

        # Formal training constructs the dataset in the main process before
        # DataLoader workers are forked.  Eagerly authenticating every eligible
        # NPZ here both fails closed before the first optimizer step and lets
        # workers inherit the completed verification set, instead of hashing
        # the same files again on every worker/epoch when workers are not
        # persistent.
        if require_cache_files:
            for work_id, row in self.valid_entries.items():
                cache_path = Path(str(row["cache_npz"]))
                expected_cache_sha256 = str(row["cache_npz_sha256"]).lower()
                actual_cache_sha256 = file_sha256(cache_path)
                if actual_cache_sha256 != expected_cache_sha256:
                    raise RuntimeError(
                        "verified path cache SHA256 mismatch during startup: "
                        f"work_id={work_id} expected={expected_cache_sha256} "
                        f"actual={actual_cache_sha256}"
                    )
                self._verified_cache_files.add(int(work_id))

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
        if int(work_id) not in self._verified_cache_files:
            expected_cache_sha256 = str(row["cache_npz_sha256"]).lower()
            actual_cache_sha256 = file_sha256(cache_path)
            if actual_cache_sha256 != expected_cache_sha256:
                raise RuntimeError(
                    "verified path cache SHA256 mismatch: "
                    f"work_id={work_id} expected={expected_cache_sha256} "
                    f"actual={actual_cache_sha256}"
                )
            self._verified_cache_files.add(int(work_id))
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
                    f"verified path cache work_id={work_id} missing keys: {missing}"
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
                "verified path cache work_id provenance mismatch: "
                f"manifest={int(work_id)} payload={payload_work_id}"
            )
        if payload_record_index != int(row["record_index"]):
            raise ValueError(
                "verified path cache record_index provenance mismatch: "
                f"work_id={work_id} manifest={int(row['record_index'])} "
                f"payload={payload_record_index}"
            )
        if barrier != int(row["barrier_index"]):
            raise ValueError(
                "verified path cache barrier_index provenance mismatch: "
                f"work_id={work_id} manifest={int(row['barrier_index'])} "
                f"payload={barrier}"
            )

        if xyz.ndim != 3 or xyz.shape[1:] != (int(n_atoms), 3):
            raise ValueError(
                f"verified path xyz shape mismatch work_id={work_id}: "
                f"expected [K,{int(n_atoms)},3], got {xyz.shape}"
            )
        frame_count = int(xyz.shape[0])
        if delta_A.shape != (frame_count, int(n_atoms), int(n_atoms)):
            raise ValueError(
                f"verified path delta shape mismatch work_id={work_id}: "
                f"got {delta_A.shape}"
            )
        if energy.shape != (frame_count,) or arc.shape != (frame_count,):
            raise ValueError(
                f"verified path scalar shape mismatch work_id={work_id}"
            )
        if frame_mask.shape != (frame_count,):
            raise ValueError(
                f"verified path frame_mask shape mismatch work_id={work_id}"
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
            raise ValueError(f"non-finite verified path values work_id={work_id}")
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
