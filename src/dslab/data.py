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


def load_dataco() -> pd.DataFrame:
    """DataCo Smart Supply Chain (~180k order lines). Requires the Kaggle CLI and a token."""
    path = raw_dir() / "DataCoSupplyChainDataset.csv"
    if not path.exists():
        if shutil.which("kaggle") is None:
            raise RuntimeError(
                "DataCo needs the Kaggle CLI (pip install kaggle) and ~/.kaggle/kaggle.json, or "
                f"place DataCoSupplyChainDataset.csv in {raw_dir()} manually."
            )
        subprocess.run(
            ["kaggle", "datasets", "download", "-d", DATACO_SLUG, "-p", str(raw_dir()), "--unzip"],
            check=True,
        )
    return pd.read_csv(path, encoding="latin-1")
