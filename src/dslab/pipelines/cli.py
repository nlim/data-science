import argparse


def parse(description: str, argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--quick", action="store_true", help="subsample and use few epochs (CI smoke run)")
    p.add_argument("--skip-fastai", action="store_true", help="XGBoost and baseline only")
    return p.parse_args(argv)
