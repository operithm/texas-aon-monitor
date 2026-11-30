# report_arm_c.py
"""Arm C reporting: prequential skill, reward, per-set power, repeat rate."""
import sys
import pickle
import argparse
from pathlib import Path
from math import comb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
BASE = ROOT / "data" / "processed" / "arm_c"
C24 = comb(24, 12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="run")
    ap.add_argument("--K", type=int, default=18)
    args = ap.parse_args()
    d = BASE / args.tag
    pred = pd.read_csv(d / "predictions.csv", low_memory=False)
    diag = pd.read_csv(d / "diagnostics.csv", low_memory=False)
    st = pickle.load(open(d / "state.pkl", "rb"))
    n = len(pred)
    cost = 40.0 * n
    prize = pred["total_prize"].sum()
    se = pred["net_gain"].std(ddof=1) / np.sqrt(n)
    print(f"\n=== Arm C [{args.tag}]  n={n} ===")
    print(f"cost ${cost:,.0f}  prize ${prize:,.0f}  net ${prize-cost:,.0f}")
    print(f"RTP {prize/cost:.4f}   conditional null 0.4674")
    print(f"net/session ${(prize-cost)/n:.2f}  95% CI "
          f"[{(prize-cost)/n-1.96*se:.2f}, {(prize-cost)/n+1.96*se:.2f}]")

    pq = st["preq"]
    if pq["n"]:
        nb = pq["n"] * 24
        print(f"\n[PREQUENTIAL]  draws={pq['n']}")
        print(f"  logloss/ball  model {pq['ll_m']/nb:.5f}   null {pq['ll_0']/nb:.5f}"
              f"   delta {(pq['ll_m']-pq['ll_0'])/nb:+.5f}")
        print(f"  Brier/ball    model {pq['br_m']/nb:.5f}   null {pq['br_0']/nb:.5f}")
        print("  (negative delta = model beats iid null)")

    print("\n[PER BALL SET]  n, logloss delta")
    rows = []
    for bs, v in st["preq_set"].items():
        if v["n"] >= 50:
            rows.append((bs, v["n"], (v["ll_m"] - v["ll_0"]) / (v["n"] * 24)))
    for bs, nn, dl in sorted(rows, key=lambda r: r[2])[:15]:
        print(f"  {bs:>8}  n={nn:>5}  delta {dl:+.5f}")

    print(f"\n[POOL]  null perfect-pool {100*comb(args.K,12)/C24:.4f}%")
    print(f"  in  c==12: {100*(diag['in_pool_c']==12).mean():.4f}%   mean c {diag['in_pool_c'].mean():.3f}")
    print(f"  miss c=={args.K-12}: {100*(diag['miss_pool_c']==args.K-12).mean():.4f}%   mean c {diag['miss_pool_c'].mean():.3f}")
    print(f"  Layer1 support coverage {100*diag['realized_m_in_support'].mean():.2f}%")

    u = st.get("sets", {})
    print(f"\n[POWER]  ball sets={len(u)}  "
          f"max n={max((v['n'] for v in u.values()), default=0)}  "
          f"sets>=250: {sum(1 for v in u.values() if v['n']>=250)}")


if __name__ == "__main__":
    main()
