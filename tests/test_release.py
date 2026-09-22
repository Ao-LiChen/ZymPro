"""Small release tests; no checkpoints or training data required."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from summarize_product import canonical, summarize
from zympro.training.packed_features import PackedFeatureStore


class ReleaseTests(unittest.TestCase):
    def test_shared_cache_preserves_values_and_dtype(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            value = np.arange(12, dtype=np.float16).reshape(3,4)
            np.savez_compressed(root / 'object.npz', atom=value)
            (root / 'index.json').write_text(json.dumps({'entries': {
                'unimol:1': 'object.npz', 'unimol:2': 'object.npz'}}))
            store = PackedFeatureStore(root)
            self.assertTrue(store.exists('unimol', 1))
            self.assertIsNone(store.load_npz('unimol', 3))
            for work_id in (1,2):
                result = store.load_npz('unimol', work_id)
                self.assertEqual(result.files, ['atom'])
                self.assertEqual(result['atom'].dtype, np.float16)
                np.testing.assert_array_equal(result['atom'], value)

    def test_canonical_full_product(self):
        self.assertEqual(canonical('[CH3:2][OH:9]'), canonical('CO'))
        self.assertEqual(canonical('O.CC'), canonical('CC.O'))
        self.assertNotEqual(canonical('C[C@H](O)F'), canonical('C[C@@H](O)F'))
        self.assertIsNone(canonical(''))
        self.assertIsNone(canonical('not_a_smiles'))

    def test_metrics_use_candidates_and_deduplicate_padding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [
                {'work_id': 1, 'target': 'CO', 'candidates': ['CO','C','O']},
                {'work_id': 2, 'target': 'CC', 'candidates': ['','CO','CC']},
            ]
            (root / 'predictions.rank0.jsonl').write_text('\n'.join(map(json.dumps, rows))+'\n')
            (root / 'predictions.rank1.jsonl').write_text(json.dumps(rows[0])+'\n')
            result = summarize(root)
            self.assertEqual(result['examples'], 2)
            self.assertEqual(result['table'], {'Top-1':50., 'Top-3':100., 'Top-5':100.})


if __name__ == '__main__':
    unittest.main()
