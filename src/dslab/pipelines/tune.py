"""Tune the fastai tabular learner per dataset and compare it with XGBoost over several seeds.

For each dataset: try a small grid of fastai settings (learning-rate finder, best-epoch
checkpointing, weight decay, dropout, embedding size, width), pick the config with the best
*validation* score, then refit the default fastai, the tuned fastai and XGBoost on several seeds
and score them on the untouched test set. Writes results/tuning/<dataset>.json and REPORT.md.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from ..evaluation import classification_metrics, regression_metrics
from ..models import fit_fastai, fit_xgb
from ..report import results_dir, write_report

DATASETS = ["bikes", "income", "telco", "dataco", "housing", "rossmann", "m5"]


def _spec(name: str, quick: bool):
    """Return the splits, columns and scoring function shared with the main pipelines."""
    if name == "bikes":
        from ..data import load_bikes
        from . import bikes as m
        return dict(m=m, task="regression", log=True, sets=m.time_split(load_bikes()), xgb={}, ep=15,
                    base=dict(epochs=15), score=lambda ref, d, p: regression_metrics(d[m.TARGET], p)["rmse"],
                    metric="rmse", lower=True)
    from .. import data as D
    if name == "income":
        from . import income as m
        df = D.load_income()
        if quick:
            df = df.sample(6000, random_state=0)
        sets = m.split(df)
        return dict(m=m, task="classification", log=False, sets=sets, xgb={}, ep=6, base=dict(epochs=6),
                    score=lambda ref, d, p: classification_metrics(d[m.TARGET], p)["pr_auc"],
                    metric="pr_auc", lower=False)
    if name == "telco":
        from . import telco as m
        sets = m.split(D.load_telco())
        return dict(m=m, task="classification", log=False, sets=sets, xgb={}, ep=15,
                    base=dict(epochs=15, layers=(100, 50)),
                    score=lambda ref, d, p: classification_metrics(d[m.TARGET], p)["pr_auc"],
                    metric="pr_auc", lower=False)
    if name == "dataco":
        from . import dataco as m
        df = m.prepare(D.load_dataco())
        if quick:
            df = df.tail(20000).reset_index(drop=True)
        n = len(df)
        sets = (df.iloc[: int(n * 0.7)].reset_index(drop=True),
                df.iloc[int(n * 0.7): int(n * 0.85)].reset_index(drop=True),
                df.iloc[int(n * 0.85):].reset_index(drop=True))
        return dict(m=m, task="classification", log=False, sets=sets, xgb={}, ep=5, base=dict(epochs=5),
                    score=lambda ref, d, p: classification_metrics(d[m.TARGET], p)["pr_auc"],
                    metric="pr_auc", lower=False)
    if name == "housing":
        from . import housing as m
        df = m.add_features(D.load_housing())
        df["ocean_proximity"] = df["ocean_proximity"].astype(str)
        if quick:
            df = df.sample(5000, random_state=0)
        return dict(m=m, task="regression", log=True, sets=m.split(df), xgb={}, ep=12, base=dict(epochs=12),
                    score=lambda ref, d, p: regression_metrics(d[m.TARGET], p)["rmse"],
                    metric="rmse", lower=True)
    if name == "rossmann":
        from . import rossmann as m
        raw, store = D.load_rossmann()
        df = m.prepare(raw, store)
        if quick:
            keep = np.sort(df["Store"].unique())[:150]
            df = df[df["Store"].isin(keep)].reset_index(drop=True)
        return dict(m=m, task="regression", log=True, sets=m.time_split(df), xgb={"n_estimators": 3000},
                    ep=8, base=dict(epochs=8, layers=(1000, 500)),
                    score=lambda ref, d, p: m.rmspe(d[m.TARGET], p), metric="rmspe", lower=True)
    if name == "m5":
        from . import m5 as m
        d = D.load_m5()
        sales = m.sample_series(d["sales"], 60 if quick else 600)
        long = m.to_long(sales, d["calendar"], d["prices"], 400 if quick else 1000)
        long = long.dropna(subset=["lag_28"]).reset_index(drop=True)
        train, valid, test = m.split(long)
        if not quick:
            train = train[train["lag_364"].notna()].reset_index(drop=True)
        return dict(m=m, task="regression", log=False, sets=(train, valid, test),
                    xgb={"n_estimators": 1500, "objective": "reg:tweedie"}, ep=6,
                    base=dict(epochs=6, layers=(500, 250)), clip=True,
                    score=lambda ref, d, p: m.metrics(ref, d, np.clip(p, 0, None))["rmsse"],
                    metric="rmsse", lower=True)
    raise ValueError(name)


def grid(spec: dict, quick: bool) -> dict[str, dict]:
    """Candidate fastai configs; each builds on the pipeline's default width and epochs."""
    base = spec["base"]
    ep = 2 if quick else base["epochs"] * 2
    layers = base.get("layers", (200, 100))
    wide = tuple(2 * u for u in layers)
    reg = dict(wd=0.1, ps=0.1, embed_p=0.1)
    g = {
        "default": dict(base),
        "lrfind+best": dict(layers=layers, epochs=ep, find_lr=True, keep_best=True),
        "+regularise": dict(layers=layers, epochs=ep, find_lr=True, keep_best=True, **reg),
        "+regularise, wide": dict(layers=wide, epochs=ep, find_lr=True, keep_best=True, **reg),
        "+regularise, emb x2": dict(layers=layers, epochs=ep, find_lr=True, keep_best=True,
                                    emb_mult=2.0, **reg),
    }
    if spec["name"] == "m5":
        g["+regularise, log1p target"] = dict(layers=layers, epochs=ep, find_lr=True, keep_best=True,
                                              log_target=True, **reg)
    return g


def _fit_fa(spec, cfg, seed):
    m, (train, valid, _) = spec["m"], spec["sets"]
    cfg = dict(cfg)
    cfg.setdefault("log_target", spec["log"])
    return fit_fastai(train, valid, m.CAT, m.CONT, m.TARGET, spec["task"], seed=seed, **cfg)


def _fit_xgb(spec, seed):
    m, (train, valid, _) = spec["m"], spec["sets"]
    params = {**spec["xgb"], "random_state": seed}
    cat = () if spec["name"] == "bikes" else m.CAT
    return fit_xgb(train, valid, m.CAT + m.CONT, m.TARGET, spec["task"], cat, params=params,
                   log_target=spec["log"])


def _pred(spec, fn, d):
    p = np.asarray(fn(d), dtype=float)
    return np.clip(p, 0, None) if spec.get("clip") else p


def tune(name: str, seeds: int = 3, quick: bool = False, save: bool = True) -> dict:
    spec = _spec(name, quick)
    spec["name"] = name
    train, valid, test = spec["sets"]
    ref_val, ref_test = train, pd.concat([train, valid], ignore_index=True)
    t0 = time.time()

    search = {}
    for label, cfg in grid(spec, quick).items():
        fn, _ = _fit_fa(spec, cfg, 0)
        search[label] = dict(cfg=cfg, valid=spec["score"](ref_val, valid, _pred(spec, fn, valid)))
        print(f"[{name}] {label}: valid {spec['metric']}={search[label]['valid']:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    pick = (min if spec["lower"] else max)(search, key=lambda k: search[k]["valid"])
    print(f"[{name}] selected: {pick}", flush=True)

    runs: dict[str, list[float]] = {"xgboost": [], "fastai_default": [], "fastai_tuned": []}
    for seed in range(seeds):
        fn, _ = _fit_xgb(spec, seed)
        runs["xgboost"].append(spec["score"](ref_test, test, _pred(spec, fn, test)))
        for key, label in (("fastai_default", "default"), ("fastai_tuned", pick)):
            fn, _ = _fit_fa(spec, search[label]["cfg"], seed)
            runs[key].append(spec["score"](ref_test, test, _pred(spec, fn, test)))
        print(f"[{name}] seed {seed}: " + ", ".join(f"{k}={v[-1]:.4f}" for k, v in runs.items()),
              flush=True)

    summary = {k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "runs": v} for k, v in runs.items()}
    out = dict(dataset=name, metric=spec["metric"], lower_is_better=spec["lower"], seeds=seeds,
               selected=pick, search=search, test=summary, seconds=round(time.time() - t0))
    if save:
        (results_dir("tuning") / f"{name}.json").write_text(json.dumps(out, indent=2, default=str))
    return out


def report() -> None:
    d = results_dir("tuning")
    files = [json.loads((d / f"{n}.json").read_text()) for n in DATASETS if (d / f"{n}.json").exists()]
    rows = []
    for r in files:
        t = r["test"]
        best = (min if r["lower_is_better"] else max)(t, key=lambda k: t[k]["mean"])
        rows.append(f"| {r['dataset']} | {r['metric']} ({'lower' if r['lower_is_better'] else 'higher'} is better) "
                    + "".join(f"| {t[k]['mean']:.4f} ± {t[k]['std']:.4f} " for k in
                              ("xgboost", "fastai_default", "fastai_tuned")) + f"| {best} |")
    summary = ("| dataset | metric | XGBoost | fastai default | fastai tuned | best |\n|---|---|---|---|---|---|\n"
               + "\n".join(rows))
    params = []
    for r in files:
        cfg = r["search"][r["selected"]]["cfg"]
        params.append(f"| {r['dataset']} | {r['selected']} | "
                      + ", ".join(f"{k}={v}" for k, v in cfg.items()) + " |")
    params_t = "| dataset | selected config | hyperparameters |\n|---|---|---|\n" + "\n".join(params)
    searches = []
    for r in files:
        searches.append(f"**{r['dataset']}** (validation {r['metric']}, seed 0)\n\n| config | validation |\n|---|---|\n"
                        + "\n".join(f"| {k}{' (selected)' if k == r['selected'] else ''} | {v['valid']:.4f} |"
                                    for k, v in r["search"].items()))
    sections = [
        ("Test results over seeds (mean ± std)", summary),
        ("Selected fastai hyperparameters", params_t),
        ("Validation search", "\n\n".join(searches)),
    ]
    write_report("tuning", "fastai tuning vs XGBoost", sections, {r["dataset"]: r["test"] for r in files})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("datasets", nargs="*", default=DATASETS)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--report-only", action="store_true")
    a = p.parse_args(argv)
    if not a.report_only:
        for n in a.datasets:
            tune(n, a.seeds, a.quick)
    report()


if __name__ == "__main__":
    main()
