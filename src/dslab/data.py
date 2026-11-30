"""Dataset loaders. Each downloads once into data/raw/ and then reads the cached CSV.

All sources are open and need no credentials, except DataCo (Kaggle API token).
"""

from __future__ import annotations

import io
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from .paths import raw_dir

UCI_BIKES_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
DATACO_SLUG = "shashwatwork/dataco-smart-supply-chain-for-big-data-analysis"
TELCO_SLUG = "blastchar/telco-customer-churn"
ROSSMANN_SLUG = "rossmann-store-sales"
M5_SLUG = "m5-forecasting-accuracy"


def _openml_csv(name: str, version: int, filename: str) -> Path:
    path = raw_dir() / filename
    if not path.exists():
        from sklearn.datasets import fetch_openml

        frame = fetch_openml(name, version=version, as_frame=True, data_home=raw_dir() / "_openml").frame
        frame.to_csv(path, index=False)
    return path


def load_income() -> pd.DataFrame:
    """UCI Adult census data (48,842 rows). Target: income >50K."""
    df = pd.read_csv(_openml_csv("adult", 2, "adult.csv"), na_values=["?"])
    df["target"] = (df["class"].str.strip() == ">50K").astype(int)
    return df.drop(columns=["class"])


def load_housing() -> pd.DataFrame:
    """California housing (20,640 block groups). Target: median_house_value."""
    return pd.read_csv(_openml_csv("california_housing", 1, "california_housing.csv"))


def load_bikes() -> pd.DataFrame:
    """UCI Capital Bikeshare hourly rentals (17,379 rows, 2011-2012). Target: cnt."""
    path = raw_dir() / "bike_hour.csv"
    if not path.exists():
        with urllib.request.urlopen(UCI_BIKES_URL, timeout=60) as resp:
            zf = zipfile.ZipFile(io.BytesIO(resp.read()))
        path.write_bytes(zf.read("hour.csv"))
    df = pd.read_csv(path, parse_dates=["dteday"])
    df["timestamp"] = df["dteday"] + pd.to_timedelta(df["hr"], unit="h")
    return df


def _kaggle(kind: str, slug: str, dest: Path, needed: Path, hint: str) -> None:
    """Download a Kaggle dataset or competition into dest unless `needed` already exists."""
    if needed.exists():
        return
    if shutil.which("kaggle") is None:
        raise RuntimeError(
            f"{hint}: needs the Kaggle CLI (pip install -e '.[kaggle]') and ~/.kaggle/kaggle.json, "
            f"or place the files in {dest} manually."
        )
    dest.mkdir(parents=True, exist_ok=True)
    cmd = ["kaggle", kind, "download", *(["-d"] if kind == "datasets" else ["-c"]), slug,
           "-p", str(dest)]
    if kind == "datasets":
        cmd.append("--unzip")
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f"{hint}: Kaggle download failed. For competitions, accept the rules at "
            f"https://www.kaggle.com/competitions/{slug}/rules first."
        ) from e
    for z in dest.glob("*.zip"):
        zipfile.ZipFile(z).extractall(dest)
        z.unlink()


def load_dataco() -> pd.DataFrame:
    """DataCo Smart Supply Chain (~180k order lines). Requires the Kaggle CLI and a token."""
    path = raw_dir() / "DataCoSupplyChainDataset.csv"
    _kaggle("datasets", DATACO_SLUG, raw_dir(), path, "DataCo")
    return pd.read_csv(path, encoding="latin-1")


def load_telco() -> pd.DataFrame:
    """IBM sample Telco customer churn (7,043 rows). Target: Churn == Yes."""
    path = raw_dir() / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    _kaggle("datasets", TELCO_SLUG, raw_dir(), path, "Telco churn")
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")  # blanks = new customers
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df["target"] = (df["Churn"] == "Yes").astype(int)
    return df.drop(columns=["Churn"])


def load_rossmann() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rossmann Store Sales (train.csv, store.csv). Needs accepted competition rules."""
    d = raw_dir() / "rossmann"
    _kaggle("competitions", ROSSMANN_SLUG, d, d / "train.csv", "Rossmann")
    train = pd.read_csv(d / "train.csv", parse_dates=["Date"], dtype={"StateHoliday": str})
    return train, pd.read_csv(d / "store.csv")


def load_m5() -> dict[str, pd.DataFrame]:
    """M5 Forecasting - Accuracy (Walmart). Needs accepted competition rules (~450 MB)."""
    d = raw_dir() / "m5"
    _kaggle("competitions", M5_SLUG, d, d / "sales_train_evaluation.csv", "M5")
    return {
        "sales": pd.read_csv(d / "sales_train_evaluation.csv"),
        "calendar": pd.read_csv(d / "calendar.csv", parse_dates=["date"]),
        "prices": pd.read_csv(d / "sell_prices.csv"),
    }
