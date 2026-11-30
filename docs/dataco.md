# Project: late-delivery prediction (DataCo)

**Question:** will an order arrive late, at the time it is placed? **Data:** Kaggle
[DataCo Smart Supply Chain](https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis),
~180k order lines. Check the dataset licence before reuse.
**Code:** `src/dslab/pipelines/dataco.py`, notebook `notebooks/04_dataco_late_delivery.ipynb`, CLI `train-dataco`.

## Results (test, last 15% of orders by date)
| model | ROC-AUC | PR-AUC | F1 | Brier |
|---|---|---|---|---|
| shipping-mode late rate (baseline) | 0.731 | 0.750 | 0.710 | 0.197 |
| XGBoost | 0.759 | 0.818 | 0.719 | 0.187 |
| fastai tabular | 0.756 | 0.814 | 0.719 | 0.186 |

Details: [generated results](results/dataco/REPORT.md).

## fastai tabular learner on DataCo
Embeddings for the categorical columns (shipping mode, category, region, order weekday/month) feed a
two-layer MLP trained with the one-cycle schedule (`notebooks/04_dataco_late_delivery.ipynb` has the
full run and training curves).

| fastai configuration | validation PR-AUC | test PR-AUC | test ROC-AUC |
|---|---|---|---|
| (100, 50), 5 epochs | 0.805 | 0.814 | 0.757 |
| (200, 100), 8 epochs | 0.802 | 0.815 | 0.756 |
| (400, 200), 8 epochs | 0.803 | 0.813 | 0.755 |
| XGBoost | 0.805 | **0.818** | **0.759** |

**Verdict:** fastai is statistically indistinguishable from XGBoost here and insensitive to
capacity; both only slightly beat the per-mode baseline. Within each shipping mode the models have
no skill (ROC-AUC about 0.5) except **Same Day**, where they reach about 0.97 because Same Day
orders placed before 12:00 are never late while orders at or after noon are about 96% late. The
fastai model found that cutoff too, through `order_hour`.

## What the data shows
180,519 order lines come from 65,752 unique orders. Late rate differs by only 9 points across
regions but 57 points across shipping modes:

| shipping mode | promised days | actual days | late rate |
|---|---|---|---|
| First Class | 1 | 2.0 | 95.3% |
| Second Class | 2 | 4.0 | 76.6% |
| Same Day | 0 | 0.5 | 45.7% |
| Standard Class | 4 | 4.0 | 38.1% |

Promised days are fixed per mode, so the *promise* is the problem: First Class promises 1 day and
delivers in 2. A model barely improves on the per-mode baseline (PR-AUC 0.75 to 0.82) because
order-time features carry little extra signal. The business action is to fix or re-price the
promise, not to deploy a better classifier. `Late_delivery_risk` matches (actual > scheduled) on
97.5% of lines, so the label is mostly consistent but not exact.

## Setup
```bash
pip install -e ".[kaggle]"
# put your token in ~/.kaggle/kaggle.json (dataset licence: CC0-1.0)
train-dataco
```
Or download the CSV manually into `data/raw/DataCoSupplyChainDataset.csv`. The training workflow skips
this project automatically when no data is available.

## Leakage audit (the main lesson)
| Column | Known at order time? | Decision |
|---|---|---|
| Days for shipment (scheduled) | yes | feature |
| Shipping Mode, region, segment, product | yes | features |
| Days for shipping (real) | no | excluded |
| Delivery Status | no | excluded |
| Order Status | no (includes completion and cancellation) | excluded |

## Evaluation design
Chronological 70/15/15 split by order date, a per-shipping-mode baseline, XGBoost, fastai, F1
threshold chosen on validation.

## Open questions
- Lines collapse to 65,752 orders; a stricter design would group splits by `Order Id`.
- Observational data cannot show that upgrading shipping mode *causes* fewer late deliveries.
