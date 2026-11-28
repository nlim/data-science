"""Run every pipeline that has its data available (DataCo is skipped without Kaggle access)."""

from __future__ import annotations

import argparse

from . import bikes, dataco, housing, income


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--skip-fastai", action="store_true")
    a = p.parse_args(argv)
    for name, mod in [("income", income), ("housing", housing), ("bikes", bikes), ("dataco", dataco)]:
        print(f"\n=== {name} ===")
        try:
            mod.run(a.quick, a.skip_fastai)
        except RuntimeError as e:
            if name != "dataco":
                raise
            print(f"skipped: {e}")


if __name__ == "__main__":
    main()
