# ZymPro

**Transition-Aware Generative Modeling of Enzymatic Reaction Processes**

ZymPro combines enzyme–reactant interaction memory, transition-state residual
diffusion, and an energy-supervised path Corrector. The learned transition-state
representation supports enzyme compatibility ranking and full-product generation.

## Framework

[![ZymPro framework — manuscript Figure 3](figures/figure3.png)](figures/figure3.pdf)

## Repository

```text
code/
  train_ts.py              # Transition-state generator + process supervision
  train_ranking.py         # Enzyme compatibility scorer
  train_product.py         # Product SMILES pretraining / fine-tuning
  evaluate_ranking.py      # All compatibility-table metrics
  evaluate_product.py      # Canonical Top-1 / Top-3 / Top-5 exact match
  prepare_reactant_features.py  # Uni-Mol2 feature preparation for training
  zympro/                 # Models, data loaders, training and encoder code
configs/                  # Fixed task configurations and SMILES vocabulary
data/                     # Extract the separately distributed data here
checkpoints/              # Extract the separately distributed weights here
docs/                     # Asset and encoder documentation
figures/                  # Current manuscript Figure 3
```

Only ZymPro implementation and release documentation are tracked in Git. Data
and checkpoints are distributed separately. Optimizer states and experiment
outputs are omitted from the release.

## Environment

The tested replay environment is **Linux, Python 3.10, PyTorch 2.1.0 / CUDA 12.1,
NumPy 1.23.5 and RDKit 2022.03.5**. An NVIDIA GPU with BF16 support is recommended.

```bash
git clone https://github.com/Ao-LiChen/ZymPro.git
cd ZymPro
conda env create -f environment.yml
conda activate zympro
```

Alternatively, install PyTorch 2.1.0 for CUDA 12.1 in a Python 3.10 environment,
then run `pip install -r requirements.txt` and `pip install -e .`.
Keep the pinned RDKit version when comparing canonical-SMILES exact match.
All commands below run from the repository root.

## Data and pretrained weights

The release archives contain the optimized UniZyme enzyme encoder, Uni-Mol2 84M reactant
encoder, TS generator, compatibility scorer, product decoder and its pretraining
initializer. It also contains the fixed splits, EC-stratified negative candidates,
training reaction paths and energies, task-specific enzyme features, generated TS
guidance, and the fixed reactant features needed by both downstream test sets.

**The dataset is in an unpublished Zenodo draft; a public link will be added after publication.**
As of 2026-09-25, asset part 01 is uploaded and parts 02–19 still require upload.
See [dataset version and release status](docs/DATASET_VERSION.md) for the current
split counts, class-selection provenance and review status.
The repository itself does not contain the binary assets. Extract the required
ZIP archives into this directory. Each archive is a standard ZIP64 file.
See [data layout](data/README.md) and [encoders](docs/ENCODERS.md).

The release totals **42.58 GB across 20 ZIP archives**, including all seven checkpoints.
The exact size and contents are listed in the [asset manifest](docs/assets.json).

Repeated reactants share one compressed NPZ object. Test features retain their
numerical values, dtypes and atom ordering. Training reactant features are
prepared from the supplied conformers and graphs using the Uni-Mol2 checkpoint;
the full training output cache is generated locally instead of downloaded.

## Evaluate the released models

### Enzyme compatibility ranking

```bash
python code/evaluate_ranking.py --device cuda:0
```

This scores **6,118 reactions × four enzyme candidates** and writes
`outputs/ranking_test/metrics.json` and per-candidate predictions. Each candidate
is scored independently; the other candidates are used only for ranking metrics.

| Metric | Archived ZymPro point estimate |
| --- | ---: |
| Top-1 | 64.96 |
| MRR | 79.63 |
| Hits@2 | 84.70 |
| ROC-AUC | 81.51 |
| PR-AUC | 62.93 |
| BEDROC (α = 85) | 86.28 |
| BEDROC (α = 20) | 76.96 |
| EF (5%) | 3.28 |
| EF (10%) | 3.10 |

Metrics other than enrichment factors are shown on a 0–100 scale. These are
archived point estimates on the retained test subset, not an independent-run mean.
Baseline checkpoint selection, uncertainty estimates, and class-exclusion rationale
are under review; see the
[version notes](docs/DATASET_VERSION.md).

### Full-product generation

```bash
python code/evaluate_product.py --device cuda:0
# Multi-GPU evaluation:
torchrun --standalone --nproc_per_node=8 code/evaluate_product.py
```

Evaluation uses the fixed **9,519-example** product-disjoint test set, beam size
five, and canonical complete-product SMILES. The archived predictions on this retained subset give
**Top-1 53.17 / Top-3 67.22 / Top-5 72.44**.
Predictions and metrics are saved under `outputs/product_test/`.
For an independently computed summary of any saved prediction files:

```bash
python code/summarize_product.py --prediction-dir outputs/product_test
```

## Training

Prepare the missing reactant features once before training. This runs the frozen
Uni-Mol2 encoder and reuses features already present in the test cache:

```bash
pip install --no-build-isolation -r requirements-encoders.txt
python code/prepare_reactant_features.py --device cuda:0
# Prepare only one task, or inspect the workload without running the encoder:
python code/prepare_reactant_features.py --task ts --dry-run
```

Feature generation is resumable and shares identical reactants across tasks.
The generated cache needs additional local disk space; the download size excludes
these locally generated training features. Both downstream evaluation commands
above work directly after extracting the compact bundle.

### 1. Transition-state generator

```bash
python code/train_ts.py --config configs/ts.yaml --device cuda:0
# Distributed alternative:
torchrun --standalone --nproc_per_node=8 code/train_ts.py --config configs/ts.yaml
```

The residual denoiser, interaction memory and Corrector are optimized jointly.
The supplied reaction paths and energies provide training-only supervision.
The configuration includes validation-based checkpoint selection, EMA and early
stopping; checkpoints are written to `outputs/ts/`.

### 2. Enzyme compatibility ranking

```bash
python code/train_ranking.py --config configs/ranking.yaml --device cuda:0
```

The TS generator and encoder features stay frozen. Training updates the pair
scorer and TS readout using the supplied independent-pair initializer. Add
`--from-scratch` to initialize the pair scorer randomly instead. The fixed
validation split controls model selection and early stopping.

### 3. Full-product generation

```bash
python code/train_product.py --config configs/product.yaml --device cuda:0
# Distributed alternative:
torchrun --standalone --nproc_per_node=8 code/train_product.py --config configs/product.yaml
```

Fine-tuning starts from `checkpoints/product_pretrain.pt`, with the released TS
branch frozen and the matching cached TS guidance. The unified reaction encoder
and autoregressive decoder are trainable. To pretrain the product decoder from
the optional USPTO data instead:

```bash
python code/train_product.py --config configs/product_pretrain.yaml --device cuda:0
```

To use newly trained weights, update the checkpoint paths in the task config.
Regenerate TS guidance when replacing the TS generator:

```bash
python code/build_ts_guidance.py --checkpoint outputs/ts/best.pt --output-dir outputs/new_ts_guidance
```

Then set both `data.ts_guidance_cache_dir` and `product.ts_guide_cache_dir` in the
product config to the new directory. This generator uses 25 DDIM steps, four
candidates and geometry-only selection from enzyme/reactant inputs. Batch size
affects the stochastic sampling sequence; the supplied cache fixes that sequence
for evaluation. See [training and evaluation settings](docs/REPRODUCTION.md).

## Acknowledgements

Repository organization follows [UniZyme](https://github.com/Ao-LiChen/UniZyme).
ZymPro uses the [Uni-Mol2](https://github.com/deepmodeling/Uni-Mol) reactant
encoder and an ESM-C-based UniZyme enzyme encoder. The vendored Uni-Mol model
files retain their upstream MIT copyright and license.
