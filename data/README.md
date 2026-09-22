# Data and checkpoints

Download the separately distributed ZymPro asset ZIPs and extract **all required
parts into the repository root**. Each archive is an ordinary independent ZIP;
no `.z01` concatenation is needed. Numerical arrays retain their original dtypes.

| Archive group | Required for |
| --- | --- |
| `checkpoints` | Released models and downstream training initializers |
| `core-data` + all `reactant-features` parts | TS, ranking and product tasks |
| All `ranking-features` parts | Compatibility ranking |
| `uspto-pretraining` | Optional product-decoder pretraining from scratch |

The 18 ZIPs total 118.97 GB and contain about 122.40 GB of files after extraction.
Budget for both while unpacking. Archive sizes and file counts are listed in
[the asset manifest](../docs/assets.json); download links will follow the separate
asset upload.

Expected layout:

```text
checkpoints/
  unizyme_encoder.pt
  unimol2_84m.pt
  ts.pt
  ranking.pt
  ranking_init.pt
  product.pt
  product_pretrain.pt
data/
  work_units.jsonl
  splits/                 # Fixed task records, indices and negative candidates
  features/
    packed/               # index.json and deduplicated NPZ objects
    molecule/             # TS-training coordinates
    molecule_aligned/     # Downstream reactant coordinates
    enzyme_pocket128/
    enzyme_site32/
    ts/
  paths/                  # Training-only reaction-process supervision
  product_ts_guidance/   # Generated TS distances from the released TS weights
  ranking/
    trainval/             # pooled/, set/, full/, enzyme_features/
    test/
  uspto_mit/              # Optional product-decoder pretraining data
```

The fixed reaction/work IDs are dataset indices, not server identities. Model
features and scientific annotations are retained; server paths, run logs and
optimizer copies are excluded. Products and reaction paths are supervision,
not inference inputs to the compatibility scorer. Product evaluation uses
the full canonical product SMILES and the supplied RDKit-compatible target cache.

For exact table replay, use the provided task splits, negative-candidate manifest,
task-specific enzyme features, TS guidance and checkpoint together. The ranking
test cache has its own enzyme row ordering; do not merge it into the training
cache by row number. The released loader joins by enzyme key.

The ZIP download location will be added after the asset files are uploaded.
