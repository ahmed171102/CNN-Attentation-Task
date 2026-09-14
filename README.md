# CIFAR-10: VGG16 vs VGG16 + Self-Attention

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

A deep learning experiment comparing a **baseline VGG16 transfer-learning classifier** against the **same backbone augmented with a custom self-attention block**, both fine-tuned on **CIFAR-10**.

## Overview

Two models share the same frozen VGG16 backbone and training regime; the only difference is a `SelfAttention` layer inserted after `block4_pool` in the attention variant. Both are trained in two phases (frozen backbone → fine-tune) so the comparison isolates the effect of the attention mechanism rather than differences in training strategy.

## Features

- Data pipeline with `tf.data` + on-the-fly augmentation (flip, rotation, zoom)
- Custom non-local **self-attention layer** implemented from scratch (`SelfAttention` in `models.py`)
- Two-phase training: frozen head training, then fine-tuning the last VGG block
- Mixed precision support when a GPU is available
- Evaluation: accuracy/loss curves, confusion matrix, classification report

## Tech stack

Python · TensorFlow / Keras · scikit-learn · matplotlib · seaborn

## Project structure

```
CNN_Attention_Experiments.ipynb   Full experiment: data, models, training, evaluation, plots
data.py                            CIFAR-10 loading + augmentation (extracted for reuse)
models.py                          SelfAttention layer + create_model() (extracted for reuse)
requirements.txt
```

## Getting started

```bash
pip install -r requirements.txt
jupyter notebook CNN_Attention_Experiments.ipynb
```

Or reuse the extracted modules directly:

```python
from data import get_datasets
from models import create_model

train_ds, test_ds = get_datasets()
baseline = create_model(with_attention=False)
attention = create_model(with_attention=True)
```

## Results

From the executed notebook run: baseline VGG16 reached roughly **73%** validation accuracy; the self-attention variant reached roughly **74%**, a modest but consistent improvement from the added attention block. Exact numbers depend on the training run — see the notebook's evaluation cells for the authoritative figures, confusion matrices, and per-class breakdown.

## Known limitations

- CIFAR-10 images are only 32×32, which limits how much a spatial self-attention block (designed for larger feature maps) can help.
- Single-seed runs — no repeated trials / confidence intervals.
- GPU strongly recommended; CPU training will be slow for two full model runs.

## Possible next steps

- Run multiple seeds and report mean ± std accuracy
- Try attention at different VGG blocks (block3, block5) for an ablation
- Export a small results table/plot into this README

## License

MIT — see `LICENSE`.
