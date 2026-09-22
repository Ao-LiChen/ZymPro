"""Compact-cache selection and Uni-Mol tensor extraction, without model assets."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from zympro.encoders.prepare_reactants import encode_reactant, pending_inputs, selected_work_ids


class PrepareReactantsTests(unittest.TestCase):
    def test_selection_keeps_fixed_work_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'ts_indices.json'
            path.write_text(json.dumps({'splits': {
                'train': {'work_ids': [2, 8]}, 'val': {'work_ids': [10]},
                'test': {'work_ids': [19]}}}))
            self.assertEqual(selected_work_ids(tmp, ['ts'], ['train', 'val']), {2, 8, 10})

    def test_deduplicate_inputs_and_preserve_cached_test_entries(self):
        inputs = {'unimol:1': 'a.npz', 'unimol:2': 'a.npz', 'unimol:3': 'b.npz'}
        features = {'unimol:3': 'test-b.npz', 'graph:1': 'g.npz'}
        self.assertEqual(pending_inputs(inputs, features, {1, 2, 3}),
                         [('a.npz', ['unimol:1', 'unimol:2'])])
        self.assertEqual(pending_inputs(inputs, features, {3}), [])
        self.assertEqual(features['unimol:3'], 'test-b.npz')
        with self.assertRaises(KeyError):
            pending_inputs(inputs, features, {4})

    def test_encoder_output_axis_and_dtype(self):
        raw = {'atomic_symbol': np.array([6, 8]), 'atomic_coords': np.zeros((2, 3)),
               'reactant_smiles': np.array(['CO'])}
        graph = {'node_attr': np.array([[5], [7]]), 'atom_feat': np.zeros((2, 8)),
                 'atom_mask': np.ones(2), 'edge_feat': np.zeros((2, 2, 3)),
                 'shortest_path': np.ones((2, 2)), 'degree': np.ones(2),
                 'pair_type': np.zeros((2, 2, 2)), 'attn_bias': np.zeros((3, 3))}
        atom = torch.arange(12).reshape(1, 3, 4).float()
        pair = torch.arange(18).reshape(1, 3, 3, 2).float()
        def model(data, features_only):
            self.assertTrue(features_only)
            self.assertEqual(data['src_token'].dtype, torch.int64)
            self.assertEqual(data['src_pos'].dtype, torch.float32)
            return atom, pair
        result = encode_reactant(model, raw, graph, 'cpu')
        np.testing.assert_array_equal(result['cls_repr'], atom[0, 0].numpy())
        np.testing.assert_array_equal(result['atomic_reprs'], atom[0, 1:].numpy())
        np.testing.assert_array_equal(result['pair_repr'], pair[0, 1:, 1:].numpy())
        self.assertEqual(result['pair_repr'].dtype, np.float16)
        graph['node_attr'][0, 0] = 7
        with self.assertRaises(ValueError):
            encode_reactant(model, raw, graph, 'cpu')


if __name__ == '__main__':
    unittest.main()
