# Data science walkthrough

The workflow used by every project here. Each step names the code that implements it.

## 1. Frame the decision
Before touching data, write down: *what is predicted, when, and what happens next?* A late-delivery
score only matters if someone can reroute a shipment in time. This fixes which columns you may use.

## 2. Load and inspect (pandas)
`dslab.data` downloads each dataset once into `data/raw/`. Check shape, dtypes, missing values, the
target distribution and obvious duplicates before modelling.

## 3. Audit for leakage
A feature leaks if it is not known at prediction time. Examples in this repo:
- Bikes: `casual` and `registered` sum to the target `cnt`.
- DataCo: `Days for shipping (real)` and `Delivery Status` exist only after delivery.
- Income: `fnlwgt` is a survey weight, not a property of the person.

## 4. Split honestly
- Independent rows, imbalanced target: **stratified** random split (`income.split`).
- Time-ordered data: **chronological** split (`bikes.time_split`, DataCo).
- Three sets: train fits, validation tunes (early stopping, threshold), test is read once.

## 5. Baseline first
Logistic/ridge regression, a seasonal mean, or a per-segment rate. If a complex model barely beats
it, ship the simple one.

## 6. Gradient boosting with XGBoost (`dslab.models.fit_xgb`)
Trees are added one at a time to fix earlier errors. Key knobs: `learning_rate`, `max_depth`,
`subsample`, and `early_stopping_rounds` on the validation set. Native categorical support avoids
one-hot encoding. Strong default for tabular data.

## 7. Neural tabular model with fastai (`dslab.models.fit_fastai`)
Categorical columns get learned **embeddings**, continuous columns are normalised and missing
values filled, then a small MLP trains with the one-cycle learning-rate schedule. It can win when
there are many categories or smooth relationships (it beat XGBoost on bikes) and lose otherwise
(housing).

## 8. Pick metrics that match the decision
| Task | Use | Why |
|---|---|---|
| Imbalanced classification | PR-AUC, F1 at a validated threshold, Brier | accuracy and ROC-AUC flatter rare classes |
| Regression | RMSE (punishes big misses), MAE (typical miss), R² | report in original units |
| Forecasting | the above on a future window, plus error by hour/segment | averages hide peak-time failures |

## 9. Error analysis and communication
Slice errors by segment (hour of day, shipping mode, price band). Write down limitations, e.g.
weather actuals vs forecasts, or random splits on geographic data. Translate to the operational
decision: who acts on the prediction and what does a miss cost?

## 10. Make it reproducible
Fixed seeds, one package, CLI entry points, tests on synthetic data, and CI that retrains on demand.
Generated reports live in `results/` and are published to [results/](results/income/REPORT.md).
