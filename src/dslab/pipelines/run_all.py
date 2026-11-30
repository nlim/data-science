"""Run every pipeline that has its data available (Kaggle-backed ones are skipped without access)."""

from __future__ import annotations

import argparse

from . import bikes, dataco, housing, income, m5, rossmann, telco


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--skip-fastai", action="store_true")
    a = p.parse_args(argv)
    for name, mod in [("income", income), ("housing", housing), ("bikes", bikes), ("telco", telco), ("dataco", dataco),
                      ("rossmann", rossmann), ("m5", m5)]:
        print(f"\n=== {name} ===")
        try:
            mod.run(a.quick, a.skip_fastai)
        except RuntimeError as e:
            if name not in {"telco", "dataco", "rossmann", "m5"}:
                raise
            print(f"skipped: {e}")


if __name__ == "__main__":
    main()
