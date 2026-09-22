"""Train and evaluate the released independent ZymPro compatibility scorer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from zympro.models.hierarchical_interaction_set_scorer import HierarchicalInteractionSetScorer
from zympro.models.pair_ts_contrastive_scorer import FrozenTSExtractor, PairTSContrastiveScorer
from zympro.training.data import Q15Stage1Dataset, TSContrastiveECNegativeGroupDataset, q15_stage1_group_collate
from zympro.training.ranking_features import ReactionFeatureStore, EnzymeFeatureStore
from zympro.training.train_ts import compute_ts_discrimination_metrics, load_config, seed_all, split_indices_for_dataset, to_device


class PairFeatures:
    def __init__(self, root: Path, split: str):
        self.reactants = ReactionFeatureStore(root / 'pooled', root / 'set', split)
        self.enzymes = EnzymeFeatureStore(root / 'pooled', root / 'set', root / 'full')
        self.work_rows = {int(w): i for i,w in enumerate(self.reactants.work_id)}
        self.enzyme_rows = {str(e): i for i,e in enumerate(np.load(root / 'set/enzyme_ekey.npy'))}

    def build(self, raw, device):
        works = np.asarray([self.work_rows[int(w)] for w in raw['work_id']], dtype=np.int64)
        enzymes = np.asarray([self.enzyme_rows[str(e)] for e in raw['ekey']], dtype=np.int64)
        out = {k: v[:, 0] for k,v in self.reactants.build(works, 1, device).items()}
        out.update({k: v[:, 0] for k,v in self.enzymes.build(enzymes[:, None], device).items()})
        # The published rglobal_only checkpoint does not consume fingerprints.
        out['R_ecfp6'] = torch.zeros((len(works), 1), device=device)
        return out


def model_from_assets(cfg, training=False, from_scratch=False):
    assets = cfg['assets']
    saved = torch.load(assets['checkpoint'], map_location='cpu', weights_only=False)
    scalar = HierarchicalInteractionSetScorer(**saved['pair_scorer_config'])
    trunk = FrozenTSExtractor.from_geometry_checkpoint(checkpoint_path=assets['geometry_checkpoint'])
    model = PairTSContrastiveScorer(pair_scorer=scalar, ts_extractor=trunk,
                                   pair_input_mode='rglobal_only', dropout=0.1)
    if not training:
        model.load_trainable_state_dict(saved['trainable_model'], strict=True)
    elif not from_scratch:
        init = torch.load(assets['initializer'], map_location='cpu', weights_only=False)
        model.pair_scorer.load_state_dict(init['model'], strict=True)
    return model, saved['pair_scorer_config']


def make_loader(cfg, split, *, batch_size, workers, limit=0):
    root = Path(cfg['assets']['test_cache' if split == 'test' else 'trainval_cache'])
    data = dict(cfg['data'])
    data['enzyme_feature_dir'] = str(root / 'enzyme_features')
    dataset = Q15Stage1Dataset(**data)
    indices = split_indices_for_dataset(dataset, cfg, int(cfg['seed']))[split]
    if limit:
        indices = indices[:limit]
    neg = cfg['ts_ec_negatives']
    groups = TSContrastiveECNegativeGroupDataset(
        Subset(dataset, indices), manifest_path=neg['manifest_path'],
        levels=('L1', 'L2', 'L3'), seed=int(neg.get('seed', cfg['seed'])),
        negative_tier_loss_weight=0.0,
        drop_cross_geometry=bool(neg.get('drop_cross_geometry', True)),
        force_full_enzyme_mask=bool(neg.get('force_full_enzyme_mask', False)),
        data_source_label='enzyme_ec_negative', return_groups=True,
        resample_negatives_by_epoch=split == 'train', negatives_per_level=1,
        skip_missing_flat_negatives=False,
    )
    groups.set_epoch(0)
    loader = DataLoader(groups, batch_size=batch_size, shuffle=split == 'train',
                        num_workers=workers, collate_fn=q15_stage1_group_collate,
                        pin_memory=False)
    return loader, PairFeatures(root, split)


def score_batch(model, features, raw, device):
    pair = features.build(raw, device)
    batch = to_device(dict(raw), device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                        enabled=device.type == 'cuda'):
        return model(pair, batch, return_components=True)


@torch.no_grad()
def evaluate(model, loader, features, device, output=None):
    model.eval()
    rows = []
    writer = output.open('w') if output is not None else None
    try:
        for batch_index, raw in enumerate(loader):
            scores, components = score_batch(model, features, raw, device)
            values = scores.float().cpu().tolist()
            for i,value in enumerate(values):
                row = {'work_id': int(raw['work_id'][i]), 'candidate_ekey': str(raw['ekey'][i]),
                       'group_id': int(raw['ts_contrastive_group_id'].reshape(-1)[i]),
                       'ec_level_id': int(raw['ts_contrastive_ec_level_id'].reshape(-1)[i]),
                       'is_positive': bool(raw['ts_contrastive_is_positive'].reshape(-1)[i]),
                       'score': value}
                rows.append(row)
                if writer:
                    writer.write(json.dumps(row) + '\n')
            if batch_index % 50 == 0:
                print(json.dumps({'batches': batch_index + 1, 'pairs': len(rows)}), flush=True)
    finally:
        if writer:
            writer.close()
    return compute_ts_discrimination_metrics(rows)


def table_metrics(metrics):
    columns = {'Top-1': 'rank_acc', 'MRR': 'group_mrr', 'Hits@2': 'group_hits_at_2',
               'ROC-AUC': 'auc', 'PR-AUC': 'aupr', 'BEDROC85': 'bedroc85',
               'BEDROC20': 'bedroc20', 'EF0.05': 'ef0_05', 'EF0.1': 'ef0_10'}
    return {k: metrics['ts_disc_' + v] * (1 if k.startswith('EF') else 100)
            for k,v in columns.items()}


def main(training=False):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=Path('configs/ranking.yaml'))
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--split', choices=['val', 'test'], default='test')
    p.add_argument('--batch-size', type=int)
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--limit-groups', type=int, default=0)
    p.add_argument('--max-steps', type=int, default=0)
    p.add_argument('--from-scratch', action='store_true', help='Initialize the independent pair scorer randomly.')
    p.add_argument('--output-dir', type=Path)
    args = p.parse_args()
    cfg = load_config(args.config)
    if args.checkpoint:
        cfg['assets']['checkpoint'] = str(args.checkpoint)
    train_cfg = cfg['train']
    seed_all(int(cfg['seed']))
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    model, scalar_cfg = model_from_assets(cfg, training, args.from_scratch)
    model = model.to(device)
    out = args.output_dir or Path('outputs/ranking_train' if training else f'outputs/ranking_{args.split}')
    out.mkdir(parents=True, exist_ok=True)
    if not training:
        loader, features = make_loader(cfg, args.split,
                                      batch_size=args.batch_size or train_cfg['eval_batch_size'],
                                      workers=args.num_workers, limit=args.limit_groups)
        metrics = evaluate(model, loader, features, device, out / 'predictions.jsonl')
        payload = {'split': args.split, 'groups': len(loader.dataset), 'table': table_metrics(metrics),
                   'metrics': metrics, 'precision': 'bf16' if device.type == 'cuda' else 'float32'}
        (out / 'metrics.json').write_text(json.dumps(payload, indent=2) + '\n')
        print(json.dumps(payload, indent=2))
        return

    train_loader, train_features = make_loader(cfg, 'train',
        batch_size=args.batch_size or train_cfg['batch_size'], workers=args.num_workers,
        limit=args.limit_groups)
    val_loader, val_features = make_loader(cfg, 'val', batch_size=train_cfg['eval_batch_size'],
                                          workers=args.num_workers, limit=args.limit_groups)
    optimizer = torch.optim.AdamW([
        {'params': model.pair_scorer.parameters(), 'lr': train_cfg['lr_pair']},
        {'params': model.ts_readout.parameters(), 'lr': train_cfg['lr_readout']},
    ], weight_decay=train_cfg['weight_decay'])
    best = (-float('inf'),) * 3
    stale = step = 0
    for epoch in range(train_cfg['max_epochs']):
        train_loader.dataset.set_epoch(epoch)
        for raw in train_loader:
            model.train()
            optimizer.zero_grad(set_to_none=True)
            scores, _ = score_batch(model, train_features, raw, device)
            grouped = scores.reshape(-1, 4).float()
            target = raw['ts_contrastive_is_positive'].reshape(-1, 4).long().argmax(dim=1).to(device)
            loss = F.cross_entropy(grouped, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), train_cfg['grad_clip'])
            optimizer.step()
            step += 1
            if step == 1 or step % 100 == 0:
                print(json.dumps({'step': step, 'loss': float(loss)}), flush=True)
            if step % train_cfg['validate_every'] == 0:
                metrics = evaluate(model, val_loader, val_features, device)
                score = tuple(metrics['ts_disc_' + k] for k in ('rank_acc', 'group_mrr', 'group_hits_at_2'))
                stale = 0 if score > best else stale + 1
                if score > best:
                    best = score
                    torch.save({'format': 'zympro_ranking_v1', 'trainable_model': model.trainable_state_dict(),
                                'pair_scorer_config': scalar_cfg, 'step': step, 'validation': metrics}, out / 'best.pt')
                if stale >= train_cfg['early_stop_patience']:
                    return
            if args.max_steps and step >= args.max_steps:
                torch.save({'format': 'zympro_ranking_v1', 'trainable_model': model.trainable_state_dict(),
                            'pair_scorer_config': scalar_cfg, 'step': step}, out / 'last.pt')
                return


if __name__ == '__main__':
    main()
