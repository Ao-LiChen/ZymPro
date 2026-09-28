# Data and Model Weights

Download all files from [Zenodo](https://zenodo.org/records/22892719) into
`downloads/`, then run from the repository root:

```bash
bash code/prepare_data.sh downloads
```

The 42.57 GB release contains 12 category ZIPs. Four ZIPs are divided into
numbered `.zip.part001`, `.zip.part002`, ... files; the script joins these parts
before extraction. Download the files once and keep them in the same directory.

```text
checkpoints/                 # TS, ranking, product, product pretraining and two encoders
data/
  work_units.jsonl
  splits/                    # Records, split indices and ranking candidates
  features/                  # Enzyme/reactant features, conformers and graphs
  paths/                     # Reaction paths and energies for TS training
  product_ts_guidance/        # Generated TS geometry for product generation
  ranking/                   # Ranking training and test features
  uspto_mit/                 # Product pretraining data
```

| Task | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Transition-state generation | 28,974 | 3,141 | 3,142 |
| Enzyme compatibility ranking | 87,849 | 6,464 | 5,255 |
| Product generation | 110,646 | 10,313 | 9,519 |

The released features support downstream evaluation directly. Before training,
run `code/prepare_reactant_features.py` to generate the remaining reactant
features. Enzyme features and product TS guidance are included.
