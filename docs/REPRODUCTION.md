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

The two pretrained encoders are supplied separately, while the standard recipes
consume frozen cached encoder outputs. Thus the standard task environment does
not require optional encoder-preprocessing packages.

## Checkpoint checks

Ranking evaluation covered all 7,173 test groups. Product inference matched the
saved five-candidate outputs on 2,400 reactions; the reported Product scores were
recomputed from all 12,857 saved predictions.

Small package tests can be run without downloading the assets:

```bash
python -m unittest discover -s tests -v
```

The asset ZIPs contain model weights and losslessly compressed data. Extract
the independent archives into the repository root; see [data layout](../data/README.md).
