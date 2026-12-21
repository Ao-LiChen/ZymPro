# ZymPro

**Transition-Aware Generative Modeling of Enzymatic Reaction Processes**

Accepted at **ICLR 2027** · [BibTeX](#citation)

ZymPro generates enzyme-conditioned transition states for product generation
and uses TS-supervised representations for enzyme compatibility ranking.

[![ZymPro framework](figures/framework-20260926.png)](figures/figure3.pdf)

## Data and Model Weights

Download the datasets, pretrained encoders and model weights from
[Zenodo](https://zenodo.org/records/22892719).

Save all release files in `downloads/`, then run:

```bash
bash code/prepare_data.sh downloads
```

This joins the numbered parts and extracts the 12 archives into `data/` and
`checkpoints/`. See [data layout and split sizes](data/README.md).

## Installation

```bash
git clone https://github.com/Ao-LiChen/ZymPro.git
cd ZymPro
conda env create -f environment.yml
conda activate zympro
```

The environment uses Python 3.10, PyTorch 2.1.0 / CUDA 12.1 and RDKit 2022.03.5.
Run the following commands from the repository root.

## Evaluation

```bash
# Enzyme compatibility ranking
python code/evaluate_ranking.py --device cuda:0

# Product generation
python code/evaluate_product.py --device cuda:0
```

Predictions and metrics are saved in `outputs/ranking_test/` and
`outputs/product_test/`.

## Training

Prepare reactant features once before training:

```bash
pip install --no-build-isolation -r requirements-encoders.txt
python code/prepare_reactant_features.py --device cuda:0
```

```bash
python code/train_ts.py --config configs/ts.yaml --device cuda:0
python code/train_ranking.py --config configs/ranking.yaml --device cuda:0
python code/train_product.py --config configs/product.yaml --device cuda:0
```

Task settings and checkpoint paths are in `configs/`. Ranking and product training
use the supplied TS checkpoint; product training starts from the supplied product
pretraining weights. To use a newly trained TS model, set its checkpoint path in
the task configs and regenerate product guidance:

```bash
python code/build_ts_guidance.py --checkpoint outputs/ts/best.pt --output-dir outputs/ts_guidance
```

Set `data.ts_guidance_cache_dir` and `product.ts_guide_cache_dir` in the product
configs to that directory. Optional product pretraining uses
`python code/train_product.py --config configs/product_pretrain.yaml`.
For multi-GPU TS or product training, replace `python` with
`torchrun --standalone --nproc_per_node=8` and omit `--device`.

## Citation

If you use ZymPro in your research, please cite our paper.

```bibtex
@inproceedings{li2027zympro,
  title     = {{ZymPro}: Transition-Aware Generative Modeling of Enzymatic Reaction Processes},
  author    = {Li, Chenao and Zhang, Xubo and Guo, Yaochi and Yan, Yuliang and Yan, Shuo and Dai, Enyan},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

## Acknowledgements

This project builds on [UniZyme](https://github.com/Ao-LiChen/UniZyme),
[Uni-Mol2](https://github.com/deepmodeling/Uni-Mol) and
[ESM-C](https://github.com/evolutionaryscale/esm).
Uni-Mol2 source files retain their upstream MIT license.
