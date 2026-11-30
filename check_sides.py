#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "data" / "processed" / "arm_a"

for tag in sys.argv[1:] or ["a1000", "a3k18"]:
    df = pd.read_csv(BASE / tag / "predictions.csv")
    n = len(df)
    in_prize = sum(df[f"ticket_{i}_prize"] for i in range(1, 11))
    miss_prize = sum(df[f"ticket_{i}_prize"] for i in range(11, 21))
    in_m = pd.concat([df[f"ticket_{i}_matches"] for i in range(1, 11)], axis=1)
    ms_m = pd.concat([df[f"ticket_{i}_matches"] for i in range(11, 21)], axis=1)

    # exact-complement rate between paired positions
    comp = 0
    for _, r in df.iterrows():
        for i in range(1, 11):
            a = set(map(int, str(r[f"ticket_{i}"]).split()))
            b = set(map(int, str(r[f"ticket_{i+10}"]).split()))
            if len(a | b) == 24:
                comp += 1
    comp /= (n * 10)

    # distinct match-count outcomes per session (diversification)
    allm = pd.concat([in_m, ms_m], axis=1)
    distinct = allm.nunique(axis=1).mean()

    print(f"\n=== {tag}  n={n} ===")
    print(f"  IN prize   ${in_prize.sum():>10,.0f}   ({in_prize.sum()/(n*20):.4f}/ticket)")
    print(f"  MISS prize ${miss_prize.sum():>10,.0f}   ({miss_prize.sum()/(n*20):.4f}/ticket)")
    print(f"  MISS share of total: {miss_prize.sum()/(in_prize.sum()+miss_prize.sum()):.3%}")
    print(f"  exact-complement rate: {comp:.3%}")
    print(f"  mean distinct match counts/session: {distinct:.2f}  (max 13)")
    print(f"  SD of session net: ${df['net_gain'].std():.2f}")
    print(f"  corr(IN mean matches, MISS mean matches): "
          f"{np.corrcoef(in_m.mean(axis=1), ms_m.mean(axis=1))[0,1]:+.3f}")
    for tier in (2, 10, 50, 500, 250000):
        ic = sum((df[f"ticket_{i}_prize"] == tier).sum() for i in range(1, 11))
        mc = sum((df[f"ticket_{i}_prize"] == tier).sum() for i in range(11, 21))
        print(f"    ${tier:>7,}: IN {ic:>6}  MISS {mc:>6}")