# Training and evaluation settings

## Task configuration

Evaluation loads the supplied task checkpoints. Training uses the settings below
and selects checkpoints on the validation split.

| Task | Batch per GPU | Optimizer / learning rate | Selection |
| --- | ---: | --- | --- |
| TS | 8 | AdamW, 5e-6; Corrector core ×4 and gate ×0.5 | Validation coordinate RMSD; EMA 0.9995; patience 16 |
| Ranking | 8 reaction groups | AdamW, pair scorer 2e-7 and TS readout 1e-4 | Validation Top-1, then MRR and Hits@2; patience 8 |
| Product | 24 | AdamW, 1e-4 | Validation token accuracy; patience 16 |

The YAML files are authoritative for all remaining settings. Batch size is per
GPU; changing the GPU count changes the global batch unless accumulation is
adjusted. TS and product support `torchrun`; the streamlined ranking trainer is
single-GPU.

## Evaluation inputs

Keep each task's records, split indices, features and checkpoint together.
Ranking uses one positive enzyme and three EC-stratified negatives per reaction.
Its scores are independent pair scores from the frozen TS branch and trainable
readout. Product uses beam size five, with stereochemistry and all product
components retained during canonicalization. Invalid decoded SMILES count as
incorrect predictions. The summary tool computes Top-k exact match by
canonicalizing the generated and target SMILES.

The test recipe decodes during the metric pass and prefetches features with two
data-loader workers. This avoids a second traversal of the large pair-feature
cache; it leaves the split, batch size and beam search unchanged. Put the cache
on fast local storage when available.

The asset bundle contains the two pretrained encoders and the fixed features
for both downstream test sets. Evaluation uses the standard task environment.
Before training, run `code/prepare_reactant_features.py` to generate missing
Uni-Mol2 outputs from the supplied conformers and graph inputs. Task-specific
UniZyme outputs and energy/path supervision are already included.

## Archived checkpoint results

The published repository summaries are point estimates from archived predictions
restricted to the current test manifests. The September 25 refresh updates
documentation and Figure 3; it does not retrain or re-evaluate checkpoints.
Selection history and unresolved evaluation questions are recorded in
[dataset version notes](DATASET_VERSION.md).

Ranking metrics use 6,118 test groups. Product metrics use all 9,519
saved five-candidate predictions in the product-disjoint test split.

Small package tests can be run without downloading the assets:

```bash
python -m unittest discover -s tests -v
```

The asset ZIPs contain model weights, losslessly compressed test features and
training inputs. Extract them into the repository root; see [data layout](../data/README.md).
