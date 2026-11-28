"""Offline tests: synthetic data only, no network."""

import numpy as np
import pandas as pd
import pytest

from dslab import paths
from dslab.evaluation import best_f1_threshold, classification_metrics, regression_metrics
from dslab.pipelines import bikes, dataco, housing, income


@pytest.fixture(autouse=True)
def tmp_home(tmp_path, monkeypatch):
    monkeypatch.setenv("DSLAB_HOME", str(tmp_path))
    assert paths.root() == tmp_path


def test_threshold_and_metrics():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.6, 0.4, 0.8, 0.9])
    thr = best_f1_threshold(y, p)
    m = classification_metrics(y, p, thr)
    assert 0 < thr < 1 and m["f1"] >= 0.75
    assert regression_metrics([1, 2, 3], [1, 2, 3])["rmse"] == 0


def _income_df(n=600):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "workclass": rng.choice(["a", "b", None], n), "education": rng.choice(["x", "y"], n),
        "marital-status": rng.choice(["m", "s"], n), "occupation": rng.choice(["p", "q"], n),
        "relationship": rng.choice(["h", "w"], n), "race": rng.choice(["r1", "r2"], n),
        "sex": rng.choice(["F", "M"], n), "native-country": rng.choice(["US", "MX"], n),
        "age": rng.integers(18, 70, n), "education-num": rng.integers(5, 16, n),
        "capital-gain": rng.integers(0, 5000, n), "capital-loss": 0,
        "hours-per-week": rng.integers(20, 60, n),
    })
    df["target"] = ((df["education-num"] + rng.normal(0, 2, n)) > 11).astype(int)
    return df


def test_income_pipeline(tmp_path):
    res = income.run(quick=False, skip_fastai=True, df=_income_df())
    assert res["xgboost"]["roc_auc"] > 0.8
    assert (tmp_path / "results" / "income" / "REPORT.md").exists()


def test_housing_pipeline():
    rng = np.random.default_rng(1)
    n = 500
    df = pd.DataFrame({
        "longitude": rng.normal(-120, 1, n), "latitude": rng.normal(36, 1, n),
        "housing_median_age": rng.integers(1, 50, n), "total_rooms": rng.integers(500, 5000, n),
        "total_bedrooms": rng.integers(100, 1000, n), "population": rng.integers(300, 3000, n),
        "households": rng.integers(100, 1000, n), "median_income": rng.uniform(1, 10, n),
        "ocean_proximity": rng.choice(["INLAND", "NEAR BAY"], n),
    })
    df["median_house_value"] = (df["median_income"] * 40000 + rng.normal(0, 10000, n)).clip(15000)
    res = housing.run(skip_fastai=True, df=df)
    assert res["xgboost"]["r2"] > 0.7


def test_bikes_time_split_is_chronological():
    ts = pd.date_range("2011-01-01", "2012-12-31 23:00", freq="h")
    df = pd.DataFrame({"timestamp": ts, "hr": ts.hour, "workingday": (ts.dayofweek < 5).astype(int)})
    train, valid, test = bikes.time_split(df)
    assert train["timestamp"].max() < valid["timestamp"].min()
    assert valid["timestamp"].max() < test["timestamp"].min()
    pred = bikes.seasonal_naive(train.assign(cnt=train["hr"] * 10.0))(test)
    assert pred[5] == 50.0  # hour-5 mean for any working-day flag in this synthetic table


def test_dataco_excludes_leaky_columns():
    assert not set(dataco.LEAKY) & set(dataco.CAT + dataco.CONT)
    rng = np.random.default_rng(2)
    n = 800
    modes = rng.choice(["Standard", "First Class", "Same Day"], n)
    late = ((modes == "First Class") ^ (rng.random(n) < 0.05)).astype(int)
    df = pd.DataFrame({
        dataco.DATE_COL: pd.date_range("2016-01-01", periods=n, freq="6h").strftime("%m/%d/%Y %H:%M"),
        "Shipping Mode": modes, "Market": "EU", "Order Region": rng.choice(["W", "E"], n),
        "Customer Segment": "Consumer", "Category Name": rng.choice(["c1", "c2"], n),
        "Department Name": "Fan Shop", "Days for shipment (scheduled)": rng.integers(0, 5, n),
        "Days for shipping (real)": rng.integers(0, 6, n), "Order Id": np.arange(n) // 2,
        "Order Item Quantity": rng.integers(1, 5, n), "Order Item Discount Rate": 0.1,
        "Order Item Product Price": rng.uniform(10, 100, n), dataco.TARGET: late,
    })
    res = dataco.run(skip_fastai=True, df=df)
    assert res["xgboost"]["roc_auc"] > 0.8
