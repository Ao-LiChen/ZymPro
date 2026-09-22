from __future__ import annotations
import json
from pathlib import Path
import numpy as np


class EnzymeFeatureTable:
    def __init__(self, *, matrix_path: str | Path, ekeys_path: str | Path) -> None:
        self.matrix_path = Path(matrix_path)
        self.ekeys_path = Path(ekeys_path)
        with self.ekeys_path.open("r", encoding="utf-8") as handle:
            ekeys = [str(value) for value in json.load(handle)]
        if len(ekeys) != len(set(ekeys)):
            raise RuntimeError("enzyme feature table contains duplicate ekeys")
        self.row_by_ekey = {ekey: row for row, ekey in enumerate(ekeys)}
        self._matrix: np.ndarray | None = None

    def _open(self) -> np.ndarray:
        if self._matrix is None:
            matrix = np.load(self.matrix_path, mmap_mode="r")
            if matrix.ndim != 2 or matrix.shape[0] != len(self.row_by_ekey):
                raise RuntimeError(
                    f"invalid enzyme feature table shape={matrix.shape}, ekeys={len(self.row_by_ekey)}"
                )
            self._matrix = matrix
        return self._matrix

    @property
    def feature_dim(self) -> int:
        return int(self._open().shape[1])

    def contains(self, ekey: str) -> bool:
        return str(ekey) in self.row_by_ekey

    def get(self, ekey: str) -> np.ndarray:
        row = self.row_by_ekey.get(str(ekey))
        if row is None:
            raise KeyError(f"enzyme feature table is missing ekey={ekey}")
        return np.asarray(self._open()[row], dtype=np.float32).copy()

class ReactantFeatureTable:
    def __init__(self, *, matrix_path: str | Path, valid_path: str | Path) -> None:
        self.matrix_path = Path(matrix_path)
        self.valid_path = Path(valid_path)
        self._matrix: np.ndarray | None = None
        self._valid: np.ndarray | None = None

    def _open(self) -> tuple[np.ndarray, np.ndarray]:
        if self._matrix is None:
            self._matrix = np.load(self.matrix_path, mmap_mode="r")
            self._valid = np.load(self.valid_path, mmap_mode="r")
            if self._matrix.ndim != 2 or self._valid.ndim != 1:
                raise RuntimeError("invalid reactant feature table rank")
            if self._matrix.shape[0] != self._valid.shape[0]:
                raise RuntimeError("reactant feature matrix and valid mask have different row counts")
        assert self._valid is not None
        return self._matrix, self._valid

    @property
    def feature_dim(self) -> int:
        return int(self._open()[0].shape[1])

    def contains(self, work_id: int) -> bool:
        matrix, valid = self._open()
        return 0 <= int(work_id) < matrix.shape[0] and bool(valid[int(work_id)])

    def get(self, work_id: int) -> np.ndarray:
        if not self.contains(int(work_id)):
            raise KeyError(f"reactant feature table is missing work_id={work_id}")
        return np.asarray(self._open()[0][int(work_id)], dtype=np.float32).copy()
