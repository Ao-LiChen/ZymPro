# Reproduction notes

## Checkpoints versus retraining

The evaluation commands load the selected trained checkpoints. The training
commands initialize and optimize the corresponding ZymPro task, using fixed
validation data for checkpoint selection. They are not a promise that a new
training run on different hardware will reach identical last decimals.

| Task | Batch per GPU | Optimizer / learning rate | Selection |
| --- | ---: | --- | --- |
| TS | 8 | AdamW, 5e-6; Corrector core ×4 and gate ×0.5 | Validation coordinate RMSD; EMA 0.9995; patience 16 |
| Ranking | 8 reaction groups | AdamW, pair scorer 2e-7 and TS readout 1e-4 | Validation Top-1, then MRR and Hits@2; patience 8 |
| Product | 24 | AdamW, 1e-4 | Validation token accuracy; patience 16 |

The YAML files are authoritative for all remaining settings. Batch size is per
GPU; changing the GPU count changes the global batch unless accumulation is
adjusted. TS and product support `torchrun`; the streamlined ranking trainer is
single-GPU. The ranking validation schedule is the release recipe, rather than
an optimizer-resume snapshot of the selected training run.

## Evaluation inputs

Keep each task's records, split indices, features and checkpoint together.
Ranking uses one positive enzyme and three EC-stratified negatives per reaction.
Its scores are independent pair scores from the frozen TS branch and trainable
readout. Product uses beam size five, with stereochemistry and all product
components retained during canonicalization. Invalid decoded SMILES count as
incorrect predictions. The summary tool computes metrics from generated SMILES,
not from stored correctness flags.

The two pretrained encoders are supplied separately, while the standard recipes
consume frozen cached encoder outputs. Thus the standard task environment does
not require optional encoder-preprocessing packages.

## Release verification

The sanitized TS, UniZyme, Uni-Mol2 and ranking weights were checked against
their model architectures. The released ranking code was evaluated on all 7,173
test groups. Product table means were independently recomputed from all 12,857
archived generated predictions. Twelve fresh product decodes using the compact
public assets matched all five canonical candidates in those archived records.
Representative compact-cache tensors were compared elementwise, including
dtypes, with the original features. All three training entry points completed
an optimization step. TS path-supervised validation exercised nonzero Return
and Advance losses and Corrector gradients. The TS-guidance CLI was also tested
on two reactions. These short training checks are not full retraining or a
variance study.

Small package tests can be run without downloading the assets:

```bash
python -m unittest discover -s tests -v
```

The asset ZIPs are generated outside Git. They omit optimizer states, private
machine paths, experiment logs, duplicated checkpoints and unrelated models.
ZIP integrity is checked before delivery; the release contains no lossy feature
quantization. Independent ZIP files can be extracted in any order into the
repository root.
