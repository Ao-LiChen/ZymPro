# Data and checkpoints

See [dataset version and release status](../docs/DATASET_VERSION.md) for the
current split counts and companion archive availability.

Download `zympro-dataset.zip` and every `zympro-assets-*.zip` archive, then extract
all archives **into the repository root**. These are standard ZIP64 archives. Both downstream test sets have their required
features included, with their original numerical values and dtypes.

| Included content | Used by |
| --- | --- |
| `checkpoints` | Released models and downstream training initializers |
| Records, splits, structures, energies and reaction paths | TS, ranking and product tasks |
| Task-specific UniZyme features and TS guidance | TS and downstream tasks |
| Test reactant features | Direct evaluation of both downstream checkpoints |
| Raw reactant conformers and graphs | Preparing missing Uni-Mol2 features for training |
| Ranking feature tables | Compatibility training and evaluation |
| `uspto-pretraining` | Optional product-decoder pretraining from scratch |

The download is 42.58 GB. Exact archive sizes are listed in
[the asset manifest](../docs/assets.json). Allow space for the archive, extracted
files, and any training features generated locally. Extract the archives into a fresh repository checkout.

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
    packed/               # Graphs/metadata plus fixed downstream-test Uni-Mol2 outputs
    unimol_inputs/        # Full reactant conformers, atomic numbers and SMILES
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

## Prepare training features

```bash
pip install --no-build-isolation -r requirements-encoders.txt
python code/prepare_reactant_features.py --device cuda:0
```

Use `--task ts`, `--task ranking` or `--task product` to prepare a single task;
`--split train val` selects splits and `--dry-run` reports the missing conformers.
The default prepares all task splits. Identical reactants are encoded once and
shared by work ID; existing evaluation features are preserved. Interrupted runs
reuse completed objects. Output files go into `data/features/packed/generated/`.

The optimized UniZyme enzyme checkpoint and task-specific enzyme caches are
retained. Its inputs include ESM-C residue embeddings, structure coordinates and
energy features. Uni-Mol2 encodes the reactants separately; energy values alone
cannot replace either encoder's complete inputs.

The dataset contains 5,255 ranking test groups and 9,519 product test reactions.
TS generation uses 28,974 training, 3,141 validation and 3,142 test reactions.

Ranking split sizes are 87,849/6,464/5,255 groups with 178/84/75 distinct
rules in train/validation/test. The rule exclusion lists and retained-split
counts are documented in `docs/ranking_split_update.json`.
