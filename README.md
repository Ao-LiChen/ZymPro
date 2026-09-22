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
  zympro/                 # Models, data loaders, training and encoder code
configs/                  # Fixed task configurations and SMILES vocabulary
data/                     # Extract the separately distributed data here
checkpoints/              # Extract the separately distributed weights here
docs/                     # Asset and encoder documentation
figures/                  # Current manuscript Figure 3
```

Only ZymPro implementation and release documentation are tracked in Git. Data,
checkpoints, optimizer state and experiment outputs are distributed separately.

## Environment

The replay environment is **Python 3.10, PyTorch 2.1.0 / CUDA 12.1,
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

The release ZIPs contain the UniZyme enzyme encoder, Uni-Mol2 84M reactant
encoder, TS generator, compatibility scorer, product decoder and its pretraining
initializer. They also contain the fixed splits, EC-stratified negative candidates,
training reaction paths, cached encoder features and generated TS guidance.

**Asset download links will be added after the separate files are uploaded.**
The repository itself does not contain the binary assets. Extract the required
ZIPs into this directory. Each file is an independent ordinary ZIP, including
those with numbered names; extract them all rather than concatenating them.
See [data layout](data/README.md) and [encoders](docs/ENCODERS.md).

The cache uses shared, losslessly compressed NPZ objects instead of repeating
the same reactant tensors for every reaction record. The numerical values, dtypes,
atom ordering and task splits are retained.

## Evaluate the released models

### Enzyme compatibility ranking

```bash
python code/evaluate_ranking.py --device cuda:0
```

This scores **7,173 reactions × four enzyme candidates** and writes
`outputs/ranking_test/metrics.json` and per-candidate predictions. Each candidate
is scored independently; the other candidates are used only for ranking metrics.

| Metric | Released-checkpoint replay |
| --- | ---: |
| Top-1 | 61.17 |
| MRR | 77.40 |
| Hits@2 | 82.94 |
| ROC-AUC | 79.39 |
| PR-AUC | 59.09 |
| BEDROC (α = 85) | 83.67 |
| BEDROC (α = 20) | 72.91 |
| EF (5%) | 3.05 |
| EF (10%) | 2.92 |

Metrics other than enrichment factors are shown on a 0–100 scale. The paper's
Top-1 mean is 61.16; this single-checkpoint BF16 replay gives 61.1669. The other
displayed values match the paper at two decimals. Variance estimation is outside
this single-checkpoint replay.

### Full-product generation

```bash
python code/evaluate_product.py --device cuda:0
# Multi-GPU evaluation:
torchrun --standalone --nproc_per_node=8 code/evaluate_product.py
```

Evaluation uses the fixed **12,857-example** product-disjoint test set, beam size
five, and canonical complete-product SMILES. The selected checkpoint's recorded
paper results are **Top-1 50.33 / Top-3 66.02 / Top-5 71.32**.
Predictions and metrics are saved under `outputs/product_test/`.
For an independently computed summary of any saved prediction files:

```bash
python code/summarize_product.py --prediction-dir outputs/product_test
```

## Training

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
validation split controls model selection and early stopping. The training
wrapper is a portable recipe; the released checkpoint is used for table replay.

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
for table replay. Training settings and verification
scope are described in [reproduction notes](docs/REPRODUCTION.md).

## Acknowledgements

Repository organization follows [UniZyme](https://github.com/Ao-LiChen/UniZyme).
ZymPro uses the [Uni-Mol2](https://github.com/deepmodeling/Uni-Mol) reactant
encoder and an ESM-C-based UniZyme enzyme encoder. The vendored Uni-Mol model
files retain their upstream MIT copyright and license.
