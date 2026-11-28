# Project: late-delivery prediction (DataCo)

**Question:** will an order arrive late, at the time it is placed? **Data:** Kaggle
[DataCo Smart Supply Chain](https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis),
~180k order lines. Check the dataset licence before reuse.
**Code:** `src/dslab/pipelines/dataco.py`, notebook `notebooks/04_dataco_late_delivery.ipynb`, CLI `train-dataco`.

## Setup
```bash
pip install -e ".[kaggle]"
# put your token in ~/.kaggle/kaggle.json, accept the dataset terms on Kaggle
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

## Things to investigate (reported by others, verify yourself)
- The line items collapse to far fewer unique orders; consider grouping so one order never spans splits.
- Lateness appears to vary little by region but a lot by shipping mode, suggesting the promised
  delivery window rather than regional execution is the cause.
- Observational data cannot show that upgrading shipping mode *causes* fewer late deliveries.
