"""Generate shared Uni-Mol2 caches from the released conformers and graphs."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from zympro.training.packed_features import PackedFeatureStore


def selected_work_ids(split_dir, tasks, splits):
    work_ids = set()
    for task in tasks:
        with (Path(split_dir) / f'{task}_indices.json').open() as handle:
            index = json.load(handle)['splits']
        for split in splits:
            work_ids.update(int(value) for value in index[split]['work_ids'])
    return work_ids


def pending_inputs(input_entries, feature_entries, work_ids):
    """Select each missing conformer once; retain all of its reaction aliases."""
    aliases = defaultdict(list)
    for key, filename in input_entries.items():
        aliases[filename].append(key)
    wanted = {f'unimol:{int(work_id)}' for work_id in work_ids}
    missing = wanted - input_entries.keys()
    if missing:
        raise KeyError(f'Missing reactant inputs: {sorted(missing)[:5]}')
    filenames = {input_entries[key] for key in wanted if key not in feature_entries}
    return [(filename, aliases[filename]) for filename in sorted(filenames)]


@torch.inference_mode()
def encode_reactant(model, raw, graph, device):
    symbols = np.asarray(raw['atomic_symbol'], dtype=np.int64)
    coords = np.asarray(raw['atomic_coords'], dtype=np.float32)
    n = len(symbols)
    if coords.shape != (n, 3) or graph['atom_feat'].shape != (n, 8):
        raise ValueError('Reactant coordinates and graph must share the atom axis')
    # The graph's OGB atomic-number category is zero-based; src_token uses Z.
    if not np.array_equal(np.asarray(graph['node_attr'])[:, 0] + 1, symbols):
        raise ValueError('Reactant graph and conformer have different atom ordering')
    arrays = {'src_token': symbols, 'src_pos': coords}
    arrays.update({key: graph[key] for key in (
        'atom_feat', 'atom_mask', 'edge_feat', 'shortest_path',
        'degree', 'pair_type', 'attn_bias')})
    data = {key: torch.as_tensor(value, device=device).unsqueeze(0)
            for key, value in arrays.items()}
    for key in data:
        data[key] = data[key].float() if key in {'src_pos', 'attn_bias'} else data[key].long()
    atom, pair = model(data, features_only=True)
    return {
        'reactant_smiles': np.asarray(raw['reactant_smiles']),
        'atomic_symbol': symbols,
        'atomic_symbol_token': symbols.astype(np.int16),
        'atomic_coords': coords,
        'cls_repr': atom[0, 0].float().cpu().numpy().astype(np.float16),
        'atomic_reprs': atom[0, 1:n + 1].float().cpu().numpy().astype(np.float16),
        'pair_repr': pair[0, 1:n + 1, 1:n + 1].float().cpu().numpy().astype(np.float16),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=['all', 'ts', 'ranking', 'product'], default='all')
    parser.add_argument('--split', nargs='+', choices=['train', 'val', 'test'],
                        default=['train', 'val', 'test'])
    parser.add_argument('--checkpoint', type=Path, default=Path('checkpoints/unimol2_84m.pt'))
    parser.add_argument('--input-dir', type=Path, default=Path('data/features/unimol_inputs'))
    parser.add_argument('--feature-store', type=Path, default=Path('data/features/packed'))
    parser.add_argument('--split-dir', type=Path, default=Path('data/splits'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--limit', type=int, default=0, help='Prepare at most this many unique conformers.')
    parser.add_argument('--dry-run', action='store_true', help='Show counts without loading a model or writing features.')
    args = parser.parse_args()
    tasks = ['ts', 'ranking', 'product'] if args.task == 'all' else [args.task]
    work_ids = selected_work_ids(args.split_dir, tasks, args.split)
    with (args.input_dir / 'index.json').open() as handle:
        inputs = json.load(handle)['entries']
    index_path = args.feature_store / 'index.json'
    with index_path.open() as handle:
        index = json.load(handle)
    pending = pending_inputs(inputs, index['entries'], work_ids)
    print(json.dumps({'reactions': len(work_ids), 'missing_unique_conformers': len(pending),
                      'cached_reactions': sum(f'unimol:{w}' in index['entries'] for w in work_ids)}), flush=True)
    if args.dry_run or not pending:
        return
    if args.limit:
        pending = pending[:args.limit]
    from zympro.encoders.load import load_unimol2
    torch.set_num_threads(4)
    model = load_unimol2(args.checkpoint, device=args.device)
    store = PackedFeatureStore(args.feature_store)
    for number, (filename, aliases) in enumerate(pending, 1):
        relative = f'generated/{Path(filename).stem}.npz'
        target = args.feature_store / relative
        # Completed objects survive an interrupted run; publish aliases below.
        if not target.exists():
            work_id = int(aliases[0].split(':', 1)[1])
            graph = store.load_npz('graph', work_id)
            if graph is None:
                raise FileNotFoundError(f'Missing graph for work_id={work_id}')
            with np.load(args.input_dir / filename, allow_pickle=False) as raw:
                features = encode_reactant(model, raw, graph, args.device)
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix('.tmp')
            with temporary.open('wb') as handle:
                np.savez_compressed(handle, **features)
            temporary.replace(target)
        for key in aliases:
            index['entries'].setdefault(key, relative)
        if number % 100 == 0 or number == len(pending):
            temporary = index_path.with_suffix('.tmp')
            temporary.write_text(json.dumps(index, separators=(',', ':')) + '\n')
            temporary.replace(index_path)
            print(json.dumps({'prepared_unique_conformers': number, 'total': len(pending)}), flush=True)


if __name__ == '__main__':
    main()
