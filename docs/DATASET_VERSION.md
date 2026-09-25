# Dataset version and release status

The September 25 ranking update filters validation and test rules, including
records with excluded rules in multi-rule combinations. Training membership and
model checkpoints are retained. Ranking splits contain 178/84/75 distinct rules;
[ranking_split_update.json](ranking_split_update.json) lists the exclusions.

| Task | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Transition-state generation | 28,974 | 3,141 | 3,142 |
| Enzyme compatibility ranking | 87,849 | 6,464 | 5,255 |
| Product generation | 110,646 | 10,313 | 9,519 |

Explicit files in `data/splits/*_indices.json` define task membership. Shared record
files retain stable IDs and may contain records outside these indices.
[dataset_provenance.json](dataset_provenance.json) records package version and counts.

## Assets and availability

`zympro-complete-20260925.zip` packages records, splits, documentation, model
checkpoints, and all companion features into one 42.58 GB ZIP64 archive. Extract
it into the repository root. The Zenodo record remains an unpublished draft;
a public download link will be added after publication.

## Package checks

Split counts match Table 1. Indices and work IDs are unique within each split;
train, validation and test work IDs are disjoint within each task. The TS training
records have zero canonical-product overlap with product validation and test.
