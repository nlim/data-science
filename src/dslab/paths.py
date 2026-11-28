"""Filesystem layout. Override the root with the DSLAB_HOME environment variable."""

import os
from pathlib import Path


def root() -> Path:
    env = os.environ.get("DSLAB_HOME")
    if env:
        return Path(env)
    # src/dslab/paths.py -> repo root
    return Path(__file__).resolve().parents[2]


def raw_dir() -> Path:
    p = root() / "data" / "raw"
    p.mkdir(parents=True, exist_ok=True)
    return p


def results_dir(project: str) -> Path:
    p = root() / "results" / project
    p.mkdir(parents=True, exist_ok=True)
    return p
