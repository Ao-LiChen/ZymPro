# Dataset version and release status

The September 25 documentation refresh synchronizes Figure 3 with the manuscript.
Split membership and model checkpoints are unchanged from September 23.

| Task | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Transition-state generation | 28,974 | 3,141 | 3,142 |
| Enzyme compatibility ranking | 87,849 | 6,477 | 6,118 |
| Product generation | 110,646 | 10,313 | 9,519 |

Explicit files in `data/splits/*_indices.json` define task membership. Shared record
files retain stable IDs and may contain records outside these indices.
[dataset_provenance.json](dataset_provenance.json) records package version and counts.

## Assets and availability

`zympro-dataset.zip` contains records, splits, and dataset documentation. The 19
`zympro-assets-*.zip` archives contain model checkpoints and cached features.
The dataset is in an unpublished Zenodo draft. Asset part 01 has been uploaded;
parts 02–19 remain to be uploaded. A public link will be added after publication.

## Package checks

Split counts match Table 1. Indices and work IDs are unique within each split;
train, validation and test work IDs are disjoint within each task. The TS training
records have zero canonical-product overlap with product validation and test.
