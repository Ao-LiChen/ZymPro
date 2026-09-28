# Encoders

The [Zenodo release](https://zenodo.org/records/22892719) includes the UniZyme
enzyme encoder, Uni-Mol2 84M reactant encoder and task-specific enzyme features.
Install the encoder dependencies after PyTorch:

```bash
pip install --no-build-isolation -r requirements-encoders.txt
```

```python
from zympro.encoders.load import load_unizyme, load_unimol2

enzyme_encoder = load_unizyme('checkpoints/unizyme_encoder.pt', device='cuda')
reactant_encoder = load_unimol2('checkpoints/unimol2_84m.pt', device='cuda')
```

UniZyme consumes ESM-C 600M residue embeddings, residue energy features and
coordinates. To encode new enzyme sequences, obtain the ESM-C weights under
the [upstream access terms](https://github.com/evolutionaryscale/esm).
Uni-Mol2 consumes the supplied reactant conformers and graph features.
