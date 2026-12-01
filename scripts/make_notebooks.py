"""Build and execute the teaching notebooks: python scripts/make_notebooks.py [--no-execute]."""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell as code
from nbformat.v4 import new_markdown_cell as md
from nbformat.v4 import new_notebook

OUT = Path(__file__).resolve().parents[1] / "notebooks"

INCOME = [
    md("# 01 - Income classification: your first end-to-end tabular model\n\n"
       "**Goal:** predict whether someone earns >50K (UCI Adult, ~49k rows). "
       "**Skills:** EDA with pandas, a baseline, XGBoost, fastai tabular, imbalanced-class metrics, "
       "threshold selection.\n\nRun the same thing from the CLI with `train-income`."),
    code("import pandas as pd\nfrom dslab.data import load_income\nfrom dslab.pipelines import income\n"
         "df = load_income()\ndf.head()"),
    md("## 1. Look before modelling\nCheck size, missing values and the target rate. "
       "A 24% positive rate means *accuracy is a poor metric*: always predicting `<=50K` scores 76%."),
    code("print(df.shape)\nprint('positive rate:', df['target'].mean().round(3))\n"
         "df.isna().mean().loc[lambda s: s > 0]"),
    code("df.groupby('education')['target'].agg(['mean', 'size']).sort_values('mean', ascending=False)"),
    md("## 2. Split correctly\nWe use a stratified 70/15/15 split. **Validation** is for choosing "
       "the threshold and early stopping; **test** is touched once at the end."),
    code("train, valid, test = income.split(df)\nlen(train), len(valid), len(test)"),
    md("## 3. Baseline first\nLogistic regression sets the bar. A fancy model that barely beats it "
       "is not worth its complexity."),
    code("from dslab.evaluation import best_f1_threshold, classification_metrics\n"
         "base = income.baseline(train, valid)\n"
         "thr = best_f1_threshold(valid['target'], base(valid))\n"
         "classification_metrics(test['target'], base(test), thr)"),
    md("## 4. XGBoost\nGradient-boosted trees handle mixed types and interactions with little tuning. "
       "Early stopping on the validation set picks the number of trees."),
    code("from dslab.models import fit_xgb\n"
         "predict_xgb, model = fit_xgb(train, valid, income.CAT + income.CONT, 'target', "
         "'classification', income.CAT)\n"
         "thr = best_f1_threshold(valid['target'], predict_xgb(valid))\n"
         "print('best iteration:', model.best_iteration)\n"
         "classification_metrics(test['target'], predict_xgb(test), thr)"),
    code("pd.Series(model.feature_importances_, index=model.feature_names_in_)"
         ".sort_values().tail(10).plot.barh(title='XGBoost importance');"),
    md("## 5. fastai tabular learner\nCategorical columns become *embeddings* feeding a small neural net; "
       "continuous columns are normalised. It is competitive but usually needs more care than trees."),
    code("from dslab.models import fit_fastai\n"
         "predict_fa, learn = fit_fastai(train, valid, income.CAT, income.CONT, 'target', "
         "'classification', epochs=6)\n"
         "thr = best_f1_threshold(valid['target'], predict_fa(valid))\n"
         "classification_metrics(test['target'], predict_fa(test), thr)"),
    md("## 6. Takeaways\n- Always compare against a baseline.\n- Report PR-AUC/F1 for imbalanced data.\n"
       "- Choose thresholds on validation data, never on test.\n"
       "- **Exercise:** drop `capital-gain` and see which model degrades most. "
       "Which model is best calibrated (Brier score)?"),
]

HOUSING = [
    md("# 02 - Regression: California house values\n\n**Skills:** skewed targets and log transforms, "
       "feature engineering, RMSE vs MAE vs R², why trees often beat MLPs on tabular data.\n\n"
       "CLI: `train-housing`."),
    code("import numpy as np, pandas as pd\nfrom dslab.data import load_housing\n"
         "from dslab.pipelines import housing\ndf = housing.add_features(load_housing())\n"
         "df['ocean_proximity'] = df['ocean_proximity'].astype(str)\ndf.describe().T[['mean', 'min', 'max']]"),
    md("## 1. The target is skewed and capped\nValues are clipped at ~$500k. Training on `log1p(value)` "
       "reduces the pull of expensive outliers; we convert back to dollars to report errors."),
    code("df['median_house_value'].plot.hist(bins=50, title='median_house_value');"),
    code("df[housing.CONT + ['median_house_value']].corr()['median_house_value'].sort_values()"),
    md("## 2. Baseline, XGBoost, fastai"),
    code("from dslab.evaluation import regression_metrics\nfrom dslab.models import fit_fastai, fit_xgb\n"
         "train, valid, test = housing.split(df)\nT = housing.TARGET\n"
         "ridge = housing.ridge_baseline(train)\n"
         "px, model = fit_xgb(train, valid, housing.CAT + housing.CONT, T, 'regression', housing.CAT, "
         "log_target=True)\n"
         "pf, _ = fit_fastai(train, valid, housing.CAT, housing.CONT, T, 'regression', epochs=12, "
         "log_target=True)\n"
         "pd.DataFrame({n: regression_metrics(test[T], p(test)) for n, p in "
         "[('ridge', ridge), ('xgboost', px), ('fastai', pf)]}).T"),
    md("## 3. Where does the model fail?\nAverage metrics hide segments. Check error by price band."),
    code("test = test.assign(pred=px(test))\n"
         "test['band'] = pd.qcut(test[T], 5)\n"
         "test.groupby('band', observed=True).apply(lambda g: (g[T] - g['pred']).abs().mean())"),
    md("## 4. Takeaways\n- Model the right scale of the target.\n- Engineered ratios "
       "(`rooms_per_household`) often help linear models most.\n"
       "- Random splits on geographic data are optimistic; **exercise:** split by longitude "
       "(train west, test east) and compare RMSE."),
]

BIKES = [
    md("# 03 - Forecasting hourly demand (bike sharing, a stand-in for shipment volume)\n\n"
       "**Skills:** time-based splits, seasonal-naive baselines, leakage, error by segment, "
       "limits of tree models for trends. CLI: `train-bikes`."),
    code("import pandas as pd\nfrom dslab.data import load_bikes\nfrom dslab.pipelines import bikes\n"
         "df = load_bikes()\ndf[['timestamp', 'hr', 'temp', 'cnt', 'casual', 'registered']].head()"),
    md("## 1. Leakage check\n`casual + registered == cnt`, so using either would be cheating."),
    code("(df['casual'] + df['registered'] == df['cnt']).all()"),
    code("df.set_index('timestamp')['cnt'].resample('W').mean().plot(title='weekly mean hourly demand');"),
    md("## 2. Split by time, not at random\nTest data must lie in the *future* of the training data."),
    code("train, valid, test = bikes.time_split(df)\n"
         "for n, d in [('train', train), ('valid', valid), ('test', test)]:\n"
         "    print(n, d['timestamp'].min().date(), '->', d['timestamp'].max().date(), len(d))"),
    md("## 3. Seasonal naive vs XGBoost vs fastai"),
    code("from dslab.evaluation import regression_metrics\nfrom dslab.models import fit_fastai, fit_xgb\n"
         "naive = bikes.seasonal_naive(train)\n"
         "px, _ = fit_xgb(train, valid, bikes.CAT + bikes.CONT, 'cnt', 'regression', log_target=True)\n"
         "pf, _ = fit_fastai(train, valid, bikes.CAT, bikes.CONT, 'cnt', 'regression', epochs=15, "
         "log_target=True)\n"
         "pd.DataFrame({n: regression_metrics(test['cnt'], p(test)) for n, p in "
         "[('naive', naive), ('xgboost', px), ('fastai', pf)]}).T"),
    md("## 4. Error by hour of day\nOperational planning cares where errors are *expensive*, "
       "typically at peaks."),
    code("e = test.assign(err=(test['cnt'] - px(test)).abs()).groupby('hr')['err'].mean()\n"
         "e.plot.bar(title='MAE by hour');"),
    md("## 5. Takeaways\n- A seasonal baseline is surprisingly strong; beat it before celebrating.\n"
       "- Weather here is *actual*, not forecast - production error would be higher.\n"
       "- **Exercise:** add lag features (demand 24h and 168h ago) and discuss which are available "
       "at forecast time."),
]

DATACO = [
    md("# 04 - Late-delivery prediction on DataCo (Kaggle)\n\n"
       "Needs `pip install -e \".[kaggle]\"` and a token in `~/.kaggle/kaggle.json` (dataset licence: "
       "CC0-1.0); the data downloads on first use. CLI: `train-dataco`. See `docs/dataco.md` for the leakage audit."),
    code("from dslab.data import load_dataco\nfrom dslab.pipelines import dataco\n"
         "df = dataco.prepare(load_dataco())\ndf.shape"),
    code("df.groupby('Shipping Mode')['Late_delivery_risk'].agg(['mean', 'size'])"),
    code("df.groupby('Order Region')['Late_delivery_risk'].mean().sort_values()"),
    md("Lateness varies far more by **shipping mode** than region: a hint that the *promise* "
       "(scheduled days) is the issue, not regional execution."),
    code("print('leaky, excluded:', dataco.LEAKY)\nres = dataco.run(df=load_dataco(), skip_fastai=True)\n"
         "res"),
    md("## fastai tabular learner on DataCo\n\n"
       "Same chronological split as the CLI. Categoricals (shipping mode, category, region...) become "
       "embeddings; continuous columns are normalised. We train a few configurations and compare "
       "validation and test PR-AUC against XGBoost and the per-mode baseline."),
    code("import pandas as pd\nfrom sklearn.metrics import average_precision_score, roc_auc_score\n"
         "from dslab.models import fit_fastai, fit_xgb\n"
         "T = dataco.TARGET\nn = len(df)\n"
         "train, valid, test = (df.iloc[:int(n*.7)].reset_index(drop=True), "
         "df.iloc[int(n*.7):int(n*.85)].reset_index(drop=True), df.iloc[int(n*.85):].reset_index(drop=True))\n"
         "configs = {'small (100,50) 5ep': dict(layers=(100, 50), epochs=5), "
         "'default (200,100) 8ep': dict(layers=(200, 100), epochs=8), "
         "'wide (400,200) 8ep': dict(layers=(400, 200), epochs=8)}\n"
         "learners, rows = {}, {}\n"
         "for name, cfg in configs.items():\n"
         "    predict, learn = fit_fastai(train, valid, dataco.CAT, dataco.CONT, T, 'classification', **cfg)\n"
         "    learners[name] = learn\n"
         "    rows[name] = {'valid_pr_auc': average_precision_score(valid[T], predict(valid)), "
         "'test_pr_auc': average_precision_score(test[T], predict(test)), "
         "'test_roc_auc': roc_auc_score(test[T], predict(test))}\n"
         "px, _ = fit_xgb(train, valid, dataco.CAT + dataco.CONT, T, 'classification', dataco.CAT)\n"
         "rows['xgboost'] = {'valid_pr_auc': average_precision_score(valid[T], px(valid)), "
         "'test_pr_auc': average_precision_score(test[T], px(test)), "
         "'test_roc_auc': roc_auc_score(test[T], px(test))}\n"
         "pd.DataFrame(rows).T.round(4)"),
    md("### Training curves\nTrain loss keeps falling while validation loss flattens early: the signal "
       "is simple (mostly shipping mode and order hour), so extra capacity does not help."),
    code("learners['default (200,100) 8ep'].recorder.plot_loss()"),
    md("### Where does the skill come from?\nWithin a shipping mode the baseline has no signal. "
       "Only **Same Day** has learnable structure: an order-time cutoff."),
    code("pf, _ = fit_fastai(train, valid, dataco.CAT, dataco.CONT, T, 'classification', epochs=8)\n"
         "p = pd.Series(pf(test), index=test.index)\n"
         "pd.Series({m: roc_auc_score(g[T], p[g.index]) for m, g in test.groupby('Shipping Mode')}).round(3)"),
    code("sd = df[df['Shipping Mode'] == 'Same Day']\n"
         "sd.groupby('order_hour')[T].mean().plot.bar(title='Same Day late rate by order hour');"),
    md("**Takeaway:** fastai matches XGBoost here but adds no real lift. The business finding is the "
       "noon cutoff for Same Day and the broken First/Second Class promises, not model choice."),
]

TELCO = [
    md("# 05 - Customer churn (Telco): interpretable vs accurate\n\n"
       "**Skills:** logistic regression coefficients as odds ratios, comparing against boosting and "
       "fastai, calibration. Data: IBM sample Telco churn (7,043 customers; fictional company, so "
       "practise method, not real-world conclusions). CLI: `train-telco`."),
    code("import pandas as pd\nfrom dslab.data import load_telco\nfrom dslab.pipelines import telco\n"
         "df = load_telco()\nprint(df.shape, 'churn rate', df['target'].mean().round(3))\n"
         "df.groupby('Contract')['target'].agg(['mean', 'size'])"),
    code("train, valid, test = telco.split(df)\nlogit = telco.LogitModel(train)\n"
         "logit.odds_ratios().tail(8)"),
    md("An odds ratio of 2 means the odds of churn double holding other features fixed "
       "(continuous columns are per +1 standard deviation). Month-to-month contracts and fibre "
       "internet raise churn odds; long tenure and two-year contracts lower them."),
    code("from dslab.evaluation import best_f1_threshold, classification_metrics\n"
         "from dslab.models import fit_fastai, fit_xgb\n"
         "T = telco.TARGET\n"
         "px, _ = fit_xgb(train, valid, telco.CAT + telco.CONT, T, 'classification', telco.CAT, "
         "params={'max_depth': 3, 'learning_rate': 0.03})\n"
         "pf, _ = fit_fastai(train, valid, telco.CAT, telco.CONT, T, 'classification', epochs=15, "
         "layers=(100, 50))\n"
         "rows = {}\n"
         "for n, p in [('logistic', logit), ('xgboost', px), ('fastai', pf)]:\n"
         "    rows[n] = classification_metrics(test[T], p(test), best_f1_threshold(valid[T], p(valid)))\n"
         "pd.DataFrame(rows).T.round(4)"),
    md("## Takeaways\n- On small tabular data the interpretable model is competitive: the accuracy "
       "gain from boosting is small, so you may not want to pay for lost explainability.\n"
       "- **Exercise:** pick a threshold from a retention-offer cost model (cost of an offer vs the "
       "value of a saved customer) instead of F1."),
]

ROSSMANN = [
    md("# 06 - Rossmann store sales forecasting\n\n"
       "Needs Kaggle credentials and accepted competition rules "
       "(https://www.kaggle.com/competitions/rossmann-store-sales/rules). CLI: `train-rossmann`.\n\n"
       "**Skills:** fastai's tabular time-series recipe (calendar features, time-based split, store "
       "embeddings), RMSPE, error by store type, confounding in promo effects."),
    code("import pandas as pd\nfrom dslab.data import load_rossmann\nfrom dslab.pipelines import rossmann\n"
         "raw, store = load_rossmann()\ndf = rossmann.prepare(raw, store)\n"
         "print(df.shape, df['Date'].min().date(), df['Date'].max().date())\n"
         "df.groupby('Promo')['Sales'].mean()"),
    code("train, valid, test = rossmann.time_split(df)\n"
         "for n, d in [('train', train), ('valid', valid), ('test', test)]:\n"
         "    print(n, d['Date'].min().date(), '->', d['Date'].max().date(), len(d))"),
    code("from dslab.evaluation import regression_metrics\nfrom dslab.models import fit_fastai, fit_xgb\n"
         "T = rossmann.TARGET\nnaive = rossmann.seasonal_naive(train)\n"
         "px, _ = fit_xgb(train, valid, rossmann.CAT + rossmann.CONT, T, 'regression', rossmann.CAT, "
         "params={'n_estimators': 3000}, log_target=True)\n"
         "pf, _ = fit_fastai(train, valid, rossmann.CAT, rossmann.CONT, T, 'regression', epochs=8, "
         "layers=(1000, 500), log_target=True)\n"
         "rows = {n: {'rmspe': rossmann.rmspe(test[T], p(test)), **regression_metrics(test[T], p(test))} "
         "for n, p in [('naive', naive), ('xgboost', px), ('fastai', pf)]}\n"
         "pd.DataFrame(rows).T.round(4)"),
    md("## Why RMSPE?\nEach error is divided by the actual sales, so low-volume stores and days "
       "matter as much as big ones."),
    code("test = test.assign(p=px(test))\n"
         "test.groupby('StoreType').apply(lambda g: rossmann.rmspe(g[T], g['p']), include_groups=False)"),
    md("## Promo effect\nWithin-store uplift is a *correlation*; ask whether promos were scheduled "
       "when demand was already high."),
    code("rossmann.promo_effect(train)"),
]

M5 = [
    md("# 07 - M5 Forecasting (Walmart), sampled\n\n"
       "Needs Kaggle credentials and accepted rules "
       "(https://www.kaggle.com/competitions/m5-forecasting-accuracy/rules). CLI: `train-m5`.\n\n"
       "**Skills:** 28-day-ahead features (lags >= 28 only), intermittent demand, RMSSE, hierarchy."),
    code("import pandas as pd\nfrom dslab.data import load_m5\nfrom dslab.pipelines import m5\n"
         "d = load_m5()\nsales = m5.sample_series(d['sales'], 600)\n"
         "long = m5.to_long(sales, d['calendar'], d['prices'], 1000).dropna(subset=['lag_28'])\n"
         "print(long.shape, 'zero-sales share', (long['sales'] == 0).mean().round(3))"),
    code("train, valid, test = m5.split(long)\nprint(len(train), len(valid), len(test))"),
    code("from dslab.models import fit_fastai, fit_xgb\nimport numpy as np\n"
         "px, _ = fit_xgb(train, valid, m5.CAT + m5.CONT, 'sales', 'regression', m5.CAT, "
         "params={'n_estimators': 1500, 'objective': 'reg:tweedie'})\n"
         "pf, _ = fit_fastai(train, valid, m5.CAT, m5.CONT, 'sales', 'regression', epochs=6, "
         "layers=(500, 250))\n"
         "hist = pd.concat([train, valid])\n"
         "rows = {n: m5.metrics(hist, test, np.clip(p(test), 0, None)) for n, p in "
         "[('roll28 naive', lambda d: d['roll28_28'].to_numpy()), ('xgboost', px), ('fastai', pf)]}\n"
         "pd.DataFrame(rows).T.round(4)"),
    md("RMSSE < 1 beats a one-step naive forecast. Intermittent demand makes beating a rolling mean "
       "hard, which is why the M5 winners leaned on many engineered lag/price features."),
]

TUNING = [
    md("# 08 - Does tuning make fastai beat XGBoost?\n\n"
       "CLI: `tune-fastai`. For every dataset we search a small fastai grid on the *validation* set, "
       "then compare default fastai, tuned fastai and XGBoost on the *test* set over 3 seeds.\n\n"
       "**Skills:** hyperparameter search without touching the test set, seed variance, reporting "
       "mean +/- std instead of a single run."),
    md("## The knobs\n- `find_lr`: pick the learning rate with the learning-rate finder (valley, capped at 1e-2)\n"
       "- `keep_best`: reload the epoch with the lowest validation loss (2x the epochs, early-stopping-like)\n"
       "- `wd`, `ps`, `embed_p`: weight decay, layer dropout, embedding dropout\n"
       "- `emb_mult`: scale every embedding size; `layers`: MLP width"),
    code("import json\nimport pandas as pd\nfrom pathlib import Path\n"
         "files = [f for f in sorted(Path('../results/tuning').glob('*.json')) if f.name != 'metrics.json']\n"
         "res = [json.loads(f.read_text()) for f in files]\n"
         "pd.DataFrame([{'dataset': r['dataset'], 'metric': r['metric'], **{k: f\"{v['mean']:.4f} +/- {v['std']:.4f}\" "
         "for k, v in r['test'].items()}} for r in res])"),
    md("## Selected hyperparameters"),
    code("pd.DataFrame([{'dataset': r['dataset'], 'selected': r['selected'], **r['search'][r['selected']]['cfg']} "
         "for r in res]).fillna('-')"),
    md("## The validation search, per dataset"),
    code("pd.DataFrame({r['dataset']: {k: v['valid'] for k, v in r['search'].items()} for r in res}).round(4)"),
    md("## Run one search live (bikes, about 20 seconds)"),
    code("from dslab.pipelines import tune\nlive = tune.tune('bikes', seeds=1, save=False)\n"
         "pd.DataFrame({k: v['valid'] for k, v in live['search'].items()}, index=['valid rmse']).T.round(2)"),
    md("## Takeaways\n- Tuning helps fastai (Bikes, Rossmann clearly) but the ranking changes on few datasets.\n"
       "- Always compare on several seeds: fastai's run-to-run spread is 5-10x XGBoost's.\n"
       "- Selection happens on validation only; the test set is scored once per seed."),
]

NOTEBOOKS = {
    "01_income_classification.ipynb": (INCOME, True),
    "02_housing_regression.ipynb": (HOUSING, True),
    "03_bikes_forecasting.ipynb": (BIKES, True),
    "04_dataco_late_delivery.ipynb": (DATACO, True),
    "05_telco_churn.ipynb": (TELCO, True),
    "06_rossmann_forecasting.ipynb": (ROSSMANN, True),
    "07_m5_forecasting.ipynb": (M5, True),
    "08_fastai_tuning.ipynb": (TUNING, True),
}


def data_available(name: str) -> bool:
    """Execute Kaggle-backed notebooks only if their files exist or can be downloaded."""
    import os

    from dslab.paths import raw_dir

    files = {"04": "DataCoSupplyChainDataset.csv", "05": "WA_Fn-UseC_-Telco-Customer-Churn.csv",
             "06": "rossmann/train.csv", "07": "m5/sales_train_evaluation.csv"}
    if (raw_dir() / files[name[:2]]).exists():
        return True
    competitions = name[:2] in {"06", "07"}  # rules acceptance cannot be assumed
    has_token = (Path.home() / ".kaggle" / "kaggle.json").exists() or "KAGGLE_KEY" in os.environ
    return has_token and not competitions


def main() -> None:
    execute = "--no-execute" not in sys.argv
    OUT.mkdir(exist_ok=True)
    for name, (cells, runnable) in NOTEBOOKS.items():
        nb = new_notebook(cells=cells, metadata={
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
        if name[:2] in {"04", "05", "06", "07"} and not data_available(name):
            runnable = False
        if execute and runnable:
            from nbclient import NotebookClient

            NotebookClient(nb, timeout=600, resources={"metadata": {"path": str(OUT)}}).execute()
        nbformat.write(nb, OUT / name)
        print("wrote", name)


if __name__ == "__main__":
    main()
