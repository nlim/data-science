# fastai tuning vs XGBoost

**Question:** the first runs used fastai defaults. Does tuning fastai make it beat XGBoost?
**Code:** `src/dslab/pipelines/tune.py`, notebook `notebooks/08_fastai_tuning.ipynb`, CLI `tune-fastai`.
[Generated report](results/tuning/REPORT.md).

## Protocol
1. For each dataset, fit 5 fastai configs (6 on M5) at seed 0 and score them on the **validation** set.
2. Pick the best config by validation score only.
3. Refit default fastai, tuned fastai and XGBoost on seeds 0, 1, 2 and score the **test** set once per seed.

Tuned knobs: learning rate from the learning-rate finder (capped at 1e-2), best-epoch checkpointing with
2x the epochs, weight decay 0.1, layer dropout 0.1, embedding dropout 0.1, embedding sizes x2, wider layers
(and a log1p target on M5). XGBoost used its pipeline defaults and was **not** tuned, so this favours fastai.

## Test results over seeds (mean ± std)

| dataset | metric | XGBoost | fastai default | fastai tuned | best |
|---|---|---|---|---|---|
| bikes | rmse (lower is better) | 76.7796 ± 0.5524 | 72.4795 ± 1.0690 | 65.8780 ± 2.6130 | fastai_tuned |
| income | pr_auc (higher is better) | 0.8272 ± 0.0005 | 0.7842 ± 0.0029 | 0.7873 ± 0.0007 | xgboost |
| telco | pr_auc (higher is better) | 0.6534 ± 0.0035 | 0.6657 ± 0.0033 | 0.6618 ± 0.0051 | fastai_default |
| dataco | pr_auc (higher is better) | 0.8184 ± 0.0002 | 0.8144 ± 0.0007 | 0.8144 ± 0.0014 | xgboost |
| housing | rmse (lower is better) | 44560.6846 ± 75.4421 | 62889.4688 ± 838.2246 | 59721.0143 ± 1550.1411 | xgboost |
| rossmann | rmspe (lower is better) | 0.1223 ± 0.0004 | 0.1415 ± 0.0093 | 0.1257 ± 0.0055 | xgboost |
| m5 | rmsse (lower is better) | 0.8408 ± 0.0009 | 0.8645 ± 0.0066 | 0.8593 ± 0.0084 | xgboost |

## Selected fastai hyperparameters

| dataset | selected config | hyperparameters |
|---|---|---|
| bikes | +regularise, emb x2 | layers=[200, 100], epochs=30, find_lr=True, keep_best=True, emb_mult=2.0, wd=0.1, ps=0.1, embed_p=0.1 |
| income | +regularise, emb x2 | layers=[200, 100], epochs=12, find_lr=True, keep_best=True, emb_mult=2.0, wd=0.1, ps=0.1, embed_p=0.1 |
| telco | +regularise, wide | layers=[200, 100], epochs=30, find_lr=True, keep_best=True, wd=0.1, ps=0.1, embed_p=0.1 |
| dataco | +regularise | layers=[200, 100], epochs=10, find_lr=True, keep_best=True, wd=0.1, ps=0.1, embed_p=0.1 |
| housing | lrfind+best | layers=[200, 100], epochs=24, find_lr=True, keep_best=True |
| rossmann | +regularise, emb x2 | layers=[1000, 500], epochs=16, find_lr=True, keep_best=True, emb_mult=2.0, wd=0.1, ps=0.1, embed_p=0.1 |
| m5 | +regularise, wide | layers=[1000, 500], epochs=12, find_lr=True, keep_best=True, wd=0.1, ps=0.1, embed_p=0.1 |

## Validation search

**bikes** (validation rmse, seed 0)

| config | validation |
|---|---|
| default | 75.3006 |
| lrfind+best | 66.0482 |
| +regularise | 66.1991 |
| +regularise, wide | 76.0307 |
| +regularise, emb x2 (selected) | 63.6376 |

**income** (validation pr_auc, seed 0)

| config | validation |
|---|---|
| default | 0.7792 |
| lrfind+best | 0.7834 |
| +regularise | 0.7839 |
| +regularise, wide | 0.7850 |
| +regularise, emb x2 (selected) | 0.7850 |

**telco** (validation pr_auc, seed 0)

| config | validation |
|---|---|
| default | 0.6494 |
| lrfind+best | 0.6550 |
| +regularise | 0.6686 |
| +regularise, wide (selected) | 0.6714 |
| +regularise, emb x2 | 0.6706 |

**dataco** (validation pr_auc, seed 0)

| config | validation |
|---|---|
| default | 0.8041 |
| lrfind+best | 0.8014 |
| +regularise (selected) | 0.8046 |
| +regularise, wide | 0.8019 |
| +regularise, emb x2 | 0.8027 |

**housing** (validation rmse, seed 0)

| config | validation |
|---|---|
| default | 62511.4685 |
| lrfind+best (selected) | 60244.8192 |
| +regularise | 65654.7472 |
| +regularise, wide | 65709.4613 |
| +regularise, emb x2 | 66388.2823 |

**rossmann** (validation rmspe, seed 0)

| config | validation |
|---|---|
| default | 0.1350 |
| lrfind+best | 0.1429 |
| +regularise | 0.1326 |
| +regularise, wide | 0.1329 |
| +regularise, emb x2 (selected) | 0.1241 |

**m5** (validation rmsse, seed 0)

| config | validation |
|---|---|
| default | 0.8260 |
| lrfind+best | 0.8303 |
| +regularise | 0.8305 |
| +regularise, wide (selected) | 0.8228 |
| +regularise, emb x2 | 0.8330 |
| +regularise, log1p target | 0.8354 |

## What to take from it
- **Bikes:** tuned fastai clearly beats XGBoost (about 66 vs 77 RMSE), and beats it on every seed. Smooth weather/hour signal, embeddings and regularisation help.
- **Telco:** fastai is ahead of this untuned XGBoost (0.662-0.666 vs 0.653 PR-AUC), but the main pipeline's shallower XGBoost reaches 0.663, so call it a tie. The gap is about one standard deviation.
- **Rossmann:** tuning cut fastai's RMSPE from 0.142 to 0.126 (bigger embeddings for the 1,115 store ids helped most) and one seed (0.1195) beat XGBoost (0.122), but on average XGBoost still leads and fastai varies more between seeds.
- **Income, DataCo, Housing, M5:** XGBoost still wins. Tuning narrowed Housing (62.9k to 59.7k RMSE) and changed little elsewhere.
- **Variance:** fastai's seed-to-seed spread is 5 to 10 times XGBoost's, so one run can mislead. Always report several seeds.
- Selection used validation only; picking on the test set would have flattered fastai.
- The tuning grid is small. Per-dataset layer/embedding searches or Optuna might close more of the gap, and XGBoost could be tuned too.
