"""Generate enzyme/reactant-conditioned TS guidance for product training."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from zympro.models.pair_ts_contrastive_scorer import FrozenTSExtractor
from zympro.training.data import Q15Stage1Dataset, q15_stage1_collate
from zympro.training.cache_ts_guidance import _sample_cache_candidate_payloads, _candidate_scalar_features
from zympro.training.eval_ts_inference import RMCD_INFERENCE_ALLOWED_KEYS, rmcd_inference_condition, geometry_rerank_score, apply_candidate_selector
from zympro.training.train_ts import load_config, split_indices_for_dataset, to_device, seed_all


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/product.yaml'))
    parser.add_argument('--checkpoint', type=Path, default=Path('checkpoints/ts.pt'))
    parser.add_argument('--enzyme-features', type=Path, default=Path('data/features/enzyme_pocket128'))
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/new_ts_guidance'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--max-examples', type=int, default=0)
    parser.add_argument('--seed', type=int, default=20260705)
    parser.add_argument('--ddim-steps', type=int, default=25)
    parser.add_argument('--num-candidates', type=int, default=4)
    args = parser.parse_args()
    cfg = load_config(args.config)
    data = dict(cfg['data'])
    data.update(enzyme_feature_dir=str(args.enzyme_features), max_pocket_residues=128,
                include_product_fields=False, include_product_bonds=False,
                include_product_distance=False, product_smiles_canonical_cache_path=None,
                product_smiles_canonical_cache_required=False, ts_guidance_cache_dir=None,
                ts_guidance_cache_required=False, corrector_path_manifest=None,
                corrector_path_cache_required=False)
    dataset = Q15Stage1Dataset(**data)
    splits = split_indices_for_dataset(dataset, cfg, int(cfg['seed']))
    indices = sorted({i for values in splits.values() for i in values})
    if args.max_examples:
        indices = indices[:args.max_examples]
    loader = DataLoader(Subset(dataset, indices), batch_size=args.batch_size,
                        num_workers=args.num_workers, collate_fn=q15_stage1_collate)
    device = torch.device(args.device)
    seed_all(args.seed)
    torch.set_num_threads(4)
    model = FrozenTSExtractor.from_geometry_checkpoint(checkpoint_path=args.checkpoint).geometry_model.to(device).eval()
    scale = float(data.get('distance_scale', 10))
    max_distance = float(data.get('max_ts_distance', 40))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for batch_index, raw in enumerate(loader):
        # Public records also contain pooled downstream-only enzyme features.
        # Select the TS sampler's explicit E/R input schema before validation.
        inputs = {k:v for k,v in raw.items() if k in RMCD_INFERENCE_ALLOWED_KEYS}
        condition = rmcd_inference_condition(to_device(inputs, device))
        candidates = _sample_cache_candidate_payloads(model, condition, device=device,
            num_candidates=args.num_candidates, ddim_steps=args.ddim_steps,
            seed_base=args.seed + batch_index * 1009, clip_min=0,
            clip_max=max_distance / scale, initial_noise_scale=1,
            flow_steps=None, flow_solver='heun')
        predicted = np.stack([c['distance'].float().cpu().numpy() for c in candidates])
        masks = condition['R_atom_mask'].cpu().numpy().astype(bool)
        reactant = condition['D_R'].float().cpu().numpy() * scale
        bonds = condition.get('R_bond_type_matrix')
        if bonds is not None: bonds = bonds.cpu().numpy()
        for row, work_id in enumerate(raw['work_id']):
            target = args.output_dir / f'{int(work_id)}.npz'
            if target.exists():
                raise FileExistsError(f'Choose an empty output directory: {target}')
            n = int(masks[row].sum())
            distances, scores = [], []
            for k in range(len(candidates)):
                d = predicted[k, row, :n, :n] * scale
                d = np.clip((d + d.T) * 0.5, 0, max_distance)
                np.fill_diagonal(d, 0)
                distances.append(d)
                score, parts = geometry_rerank_score(d, reactant_d=reactant[row,:n,:n],
                    bond_matrix=bonds[row,:n,:n] if bonds is not None else None,
                    reaction_mode_actions=None, local_cutoff_A=6)
                scores.append({'candidate_idx': k, 'geometry_score': float(score),
                               'score': float(score), **parts})
            selected, scores = apply_candidate_selector(scores, None, selector='geometry',
                                                        geometry_weight=1, confidence_weight=1)
            item = scores[selected]
            d_norm = distances[selected] / scale
            np.savez_compressed(target, D_hat_TS=d_norm, D_TS_GUIDE=d_norm,
                D_hat_TS_A=distances[selected], distance_scale=np.asarray([scale], np.float32),
                unit=np.asarray(['normalized']), work_id=np.asarray([int(work_id)]),
                ekey=np.asarray([str(raw['ekey'][row])]),
                ts_candidate_scalar_features=_candidate_scalar_features(item, projection_stress=0),
                selector_score=np.asarray([item.get('selector_score', item['score'])], np.float32),
                reaction_attention_forward_count_per_er=np.asarray([1]),
                bond_diffusion_nfe=np.asarray([0]))
            written += 1
        if batch_index % 10 == 0:
            print(json.dumps({'written': written, 'total': len(indices)}), flush=True)
    print(f'Wrote {written} TS guidance records to {args.output_dir}')


if __name__ == '__main__':
    main()
