#!/usr/bin/env python3
import os
import sys
import time
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
print("CWD:        ", os.getcwd())
print("script root:", ROOT)

sys.path.insert(0, str(ROOT))
try:
    import src.data.downloader as dl
    print("downloader: ", dl.__file__)
except Exception as e:
    print("downloader import failed:", e)

print("\nCSV files under project root:")
hits = [p for p in ROOT.rglob("*.csv")
        if ".venv" not in p.parts and (p.name.endswith("_win.csv") or p.name.endswith("_pre.csv"))]
if not hits:
    print("  (none found)")
for p in sorted(hits):
    st = p.stat()
    try:
        cols = list(pd.read_csv(p, nrows=2).columns)
    except Exception as e:
        cols = f"ERR {e}"
    print(f"\n  {p}")
    print(f"    size={st.st_size:,}  mtime={time.strftime('%Y-%m-%d %H:%M', time.localtime(st.st_mtime))}")
    print(f"    cols={cols}")