# CIFAR-10: VGG16 vs VGG16 + Self-Attention

Jupyter experiment comparing a **baseline VGG16** classifier with a **VGG16 + custom self-attention** head on CIFAR-10 (transfer learning, two-phase training).

## Run

```bash
pip install -r requirements.txt
jupyter notebook CNN_Attention_Experiments.ipynb
```

GPU optional; mixed precision is enabled when available.

## Files

- `CNN_Attention_Experiments.ipynb` — full pipeline (data, models, train, eval, plots)
- `data.py` — CIFAR-10 loading + augmentation, extracted for reuse
- `models.py` — `SelfAttention` layer + `create_model()` (baseline / attention VGG16), extracted for reuse

```python
from data import get_datasets
from models import create_model

train_ds, test_ds = get_datasets()
model = create_model(with_attention=True)
```
