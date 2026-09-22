# Encoders

Both pretrained task encoders are supplied in the checkpoint ZIP. The standard
training and evaluation commands use their cached outputs, so Uni-Core and ESM-C
are not needed to reproduce the downstream tables.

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
The supplied feature caches already contain the enzyme outputs used by ZymPro.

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
