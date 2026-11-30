import os
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
print("CWD :", os.getcwd())
print("ROOT:", ROOT)

hits = [p for pat in ("*_win.csv", "*_pre.csv")
        for p in ROOT.rglob(pat) if ".venv" not in p.parts]

if not hits:
    print("\nNo *_win.csv / *_pre.csv anywhere under project root.")
for p in sorted(hits):
    try:
        df = pd.read_csv(p, nrows=3)
        print(f"\n{p.relative_to(ROOT)}")
        print("  columns:", list(df.columns))
        print(df.head(2).to_string(index=False))
    except Exception as e:
        print(f"\n{p.relative_to(ROOT)}  ERROR: {e}")

# where does the downloader actually write?
sys.path.insert(0, str(ROOT))
try:
    from src.data.downloader import DataDownloader
    d = DataDownloader(data_dir=str(ROOT / "data"))
    print("\nDownloader attrs:", {k: v for k, v in vars(d).items()
                                 if isinstance(v, (str, Path))})
except Exception as e:
    print("\nDownloader introspection failed:", e)