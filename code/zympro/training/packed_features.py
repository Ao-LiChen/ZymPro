"""Lossless, deduplicated feature cache used by the public asset ZIPs."""
from __future__ import annotations
import json
from functools import lru_cache
from pathlib import Path
import numpy as np

class PackedNpzDict(dict):
    @property
    def files(self):
        return list(self)

@lru_cache(maxsize=4)
def _index(path):
    with (Path(path) / 'index.json').open() as handle:
        return json.load(handle)['entries']

class PackedFeatureStore:
    """Repeated reactants reference one losslessly compressed NPZ object.

    The historical config field ``packed_feature_lmdb`` names this directory.
    No quantization or lossy compression is applied; LMDB is not required.
    """
    def __init__(self, path, *, readahead=False):
        self.path = Path(path)
        self.entries = _index(str(self.path.resolve()))

    def exists(self, namespace, item_id):
        return f'{namespace}:{item_id}' in self.entries

    def load_npz(self, namespace, item_id):
        filename = self.entries.get(f'{namespace}:{item_id}')
        if filename is None:
            return None
        with np.load(self.path / filename, allow_pickle=False) as source:
            return PackedNpzDict({key: np.asarray(source[key]) for key in source.files})
