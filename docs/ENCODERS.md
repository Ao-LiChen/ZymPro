# Encoders

Both pretrained task encoders are supplied in the compact asset ZIP. The enzyme
encoder is the optimized UniZyme checkpoint used by ZymPro. Both downstream test
sets include their fixed encoder outputs, so their evaluation commands run with
the standard task environment. Before training, prepare missing reactant features
with `python code/prepare_reactant_features.py --device cuda:0` after installing
the optional Uni-Core dependency below.

```python
from zympro.encoders.load import load_unizyme, load_unimol2

enzyme_encoder = load_unizyme('checkpoints/unizyme_encoder.pt', device='cuda')
reactant_encoder = load_unimol2('checkpoints/unimol2_84m.pt', device='cuda')
```

For the second command, install the optional Uni-Core dependency **after** PyTorch:

```bash
pip install --no-build-isolation -r requirements-encoders.txt
```

The UniZyme enzyme encoder consumes frozen ESM-C 600M residue embeddings
(1,152 dimensions), residue-level energy features and structure coordinates.
Its learned hidden size is 1,024 with six layers. The archive contains the
trained UniZyme encoder, not the separately licensed ESM-C foundation weights.
Generating embeddings for new sequences requires the upstream
[ESM-C package and access terms](https://github.com/evolutionaryscale/esm).
The supplied task-specific caches already contain the enzyme outputs and energy
features used by ZymPro, so these inputs do not need to be recomputed for task
training or evaluation.

The reactant encoder is Uni-Mol2 84M (768-dimensional atom states and
512-dimensional pair states). The minimal model implementation under
`code/zympro/encoders/unimol2/` is adapted from
[the official Uni-Mol repository](https://github.com/deepmodeling/Uni-Mol),
with its MIT license and copyright retained. Model mathematics are unchanged;
imports are restricted to the encoder layers.

Raw encoder inputs and outputs follow their `forward` signatures. The released
task data additionally fixes atom-map ordering, reactant coordinates, residue
selection and canonical SMILES; a newly generated conformer is not a substitute
for those fixed evaluation inputs.

The compact bundle stores the full reactant conformers and graph inputs, while
large Uni-Mol2 output tensors are included only for reactants used by the two
downstream test sets (and other reactions sharing exactly the same features).
The preparation command runs the frozen 84M model on each missing unique
conformer, stores atom/pair/CLS representations and updates the shared index.
It reuses existing test objects instead of replacing them.
