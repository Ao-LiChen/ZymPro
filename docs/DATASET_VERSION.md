# Dataset version and release status

This documentation refresh retains the **2026-09-23 split membership and model
checkpoints**. The current Figure 3 is synchronized with the manuscript.

| Task | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Transition-state generation | 28,974 | 3,141 | 3,142 |
| Enzyme compatibility ranking | 87,849 | 6,477 | 6,118 |
| Product generation | 110,646 | 10,313 | 9,519 |

## Selection history

The downstream validation/test sets were formed by excluding selected reaction-rule
or EC classes from the earlier fixed splits. Training and all TS splits are
unchanged. The exact exclusions, retained counts and removed counts are recorded in
[dataset_provenance.json](dataset_provenance.json), also included in the dataset ZIP
as `DATASET_PROVENANCE.json`.

Split index files define the selected examples. Shared records preserve their
original IDs and include examples outside those indices. Archived predictions were
filtered to the retained test work IDs; the packaging update did not retrain models
or select new checkpoints.

Baseline checkpoint selection, uncertainty estimates, and class-exclusion rationale
are under review. Archived scores describe the
retained subsets. This documentation update preserves the research snapshot;
it does not resolve those evaluation questions.

## Assets and availability

`zympro-dataset.zip` adds version documentation and selection provenance. The
19 `zympro-assets-*.zip` archives are reused from the September 23 release and
include all seven existing checkpoints. Model weights and cached features are
unchanged.

The dataset remains in an unpublished Zenodo draft. At the September 25 check,
asset part 01 was uploaded; parts 02–19 still required upload. The complete local
archive manifest therefore describes the intended bundle, not a fully available
remote download. A public dataset link will be added after publication.

## Checks in this refresh

The split counts match the manuscript Table 1. Explicit indices and work IDs have
the expected lengths, are unique within each split, and have no work-ID overlap
between train, validation and test within a task. A separate audit of the 28,974
TS training records found zero canonical-product overlap with the 10,313 product
validation records and 9,519 product test records. These checks do not establish
the rationale for class exclusions.

No new training, full inference replay, baseline validation or uncertainty
estimation was performed in this documentation refresh.
