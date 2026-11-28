"""Copy generated reports and plots into docs/results/ for GitHub Pages."""

import shutil
from pathlib import Path

root = Path(__file__).resolve().parents[1]
dest = root / "docs" / "results"
for src in sorted((root / "results").glob("*/")):
    out = dest / src.name
    out.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        shutil.copy2(f, out / f.name)
    print("published", src.name)
