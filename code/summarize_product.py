"""Compute full-product Top-k exact match from generated prediction JSONL files."""
import argparse
import json
from pathlib import Path
from rdkit import Chem
from rdkit import RDLogger


def canonical(smiles):
    text = str(smiles).strip()
    if not text:
        return None
    molecule = Chem.MolFromSmiles(text)
    if molecule is None or molecule.GetNumAtoms() == 0:
        return None
    for atom in molecule.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


def summarize(directory):
    shards = sorted(directory.glob('predictions.rank*.jsonl'))
    paths = shards or [directory / 'predictions.jsonl']
    rows = {}
    hits = {1: 0, 3: 0, 5: 0}
    for path in paths:
        with path.open() as handle:
            for line in handle:
                row = json.loads(line)
                key = row['work_id']
                if key in rows:
                    # Distributed sampler padding can repeat the final record.
                    if rows[key]['candidates'] != row['candidates']:
                        raise ValueError(f'Conflicting duplicate predictions for work_id={key}')
                    continue
                rows[key] = row
                target = canonical(row.get('canonical_target') or row['target'])
                if target is None:
                    raise ValueError(f'Invalid reference product for work_id={key}')
                candidates = [canonical(x) for x in row['candidates'][:5]]
                for k in hits:
                    hits[k] += int(target is not None and target in candidates[:k])
    if not rows:
        raise ValueError('No generated predictions were found')
    result = {'examples': len(rows), 'correct': {f'Top-{k}': v for k,v in hits.items()},
              'table': {f'Top-{k}': 100 * v / len(rows) for k,v in hits.items()}}
    (directory / 'table_metrics.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prediction-dir', type=Path, default=Path('outputs/product_test'))
    args = parser.parse_args()
    RDLogger.DisableLog('rdApp.*')
    print(json.dumps(summarize(args.prediction_dir), indent=2))
