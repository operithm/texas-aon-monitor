#!/usr/bin/env python3
"""Two remaining tests on official-only arrival sequences:
   (1) spectral  — zero-mean periodicity (periodogram peak)
   (2) gap shape — inter-arrival dispersion + KS vs Geometric(0.5)
All statistics calibrated by simulating full 12-of-24 draws, preserving
the within-draw sum constraint and cross-ball dependence.
"""
import sys
import argparse
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.monitor_arm_a import load_and_merge_all, resolve_raw_dir, PERIOD_RANK

MIN_LEN = 100
STATS = ["spec_shared", "spec_ball", "gap_disp", "gap_ks"]


def sequences(min_len=MIN_LEN):
    df = load_and_merge_all(resolve_raw_dir())
    df["_r"] = df["Period"].str.lower().map(PERIOD_RANK)
    df = df.sort_values(["Draw Date", "_r"])
    out = {}
    for bs, g in df.groupby("Ball Set"):
        if bs in ("Unknown", "0"):
            continue
        arr = np.stack(g["binary"].to_numpy()).astype(float)
        if len(arr) >= min_len:
            out[bs] = arr
    return out


def pooled_sequence():
    df = load_and_merge_all(resolve_raw_dir())
    df["_r"] = df["Period"].str.lower().map(PERIOD_RANK)
    df = df.sort_values(["Draw Date", "_r"])
    return {"POOLED": np.stack(df["binary"].to_numpy()).astype(float)}


def sim(n, rng):
    order = rng.random((n, 24)).argsort(axis=1)
    a = np.zeros((n, 24))
    a[np.arange(n)[:, None], order[:, :12]] = 1.0
    return a


def spectral(arr):
    """Return (shared-peak, per-ball-peak, peak_period)."""
    n = len(arr)
    kmin, kmax = 2, min(n // 2, 2000)
    if kmax - kmin < 3:
        return None, None, None
    c = arr - arr.mean(axis=0)
    P = (np.abs(np.fft.rfft(c, axis=0)) ** 2) / n
    P = P[kmin:kmax + 1]
    mu = P.mean(axis=0, keepdims=True)
    mu[mu <= 0] = 1.0
    Pn = P / mu
    avg = Pn.mean(axis=1)
    k = int(np.argmax(avg)) + kmin
    return float(avg.max()), float(Pn.max()), n / k


def gaps(arr):
    """Return (mean dispersion Var(G)/E(G), mean KS vs Geometric(0.5))."""
    disp, ks = [], []
    for b in range(24):
        idx = np.flatnonzero(arr[:, b])
        if len(idx) < 10:
            continue
        g = np.diff(idx).astype(float)
        if len(g) < 5:
            continue
        m = g.mean()
        if m <= 0:
            continue
        disp.append(g.var(ddof=1) / m)
        vals, cnt = np.unique(g, return_counts=True)
        cum = np.cumsum(cnt) / len(g)
        prev = np.concatenate(([0.0], cum[:-1]))
        F_right = 1.0 - 0.5 ** vals          # P(G <= v)
        F_left  = 1.0 - 0.5 ** (vals - 1)    # P(G <= v-1)
        ks.append(float(max(np.max(np.abs(cum - F_right)),
                            np.max(np.abs(prev - F_left)))))
    if not disp:
        return None, None
    return float(np.mean(disp)), float(np.mean(ks))


def measure(seqs, rng=None):
    acc = {s: [] for s in STATS}
    per_set = {}
    for name, arr in seqs.items():
        a = arr if rng is None else sim(len(arr), rng)
        ss, sb, per = spectral(a)
        gd, gk = gaps(a)
        if ss is not None:
            acc["spec_shared"].append(ss)
            acc["spec_ball"].append(sb)
        if gd is not None:
            acc["gap_disp"].append(gd)
            acc["gap_ks"].append(gk)
            if rng is None:
                per_set[name] = (gd, gk, len(a))
    return {s: (float(np.mean(v)) if v else np.nan) for s, v in acc.items()}, per_set


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pooled", action="store_true")
    ap.add_argument("--reps", type=int, default=200)
    a = ap.parse_args()

    seqs = pooled_sequence() if a.pooled else sequences()
    print(f"sequences: {len(seqs)}  total draws: {sum(len(x) for x in seqs.values())}")

    obs, per_set = measure(seqs)
    null = {s: [] for s in STATS}
    for r in range(a.reps):
        m, _ = measure(seqs, np.random.default_rng(5000 + r))
        for s in STATS:
            null[s].append(m[s])

    print(f"\n{'statistic':>12} {'obs':>9} {'null':>9} {'sd':>8} {'z':>7} {'p':>8}")
    zs, nullz = {}, []
    for s in STATS:
        v = np.array(null[s], dtype=float)
        mu, sd = np.nanmean(v), np.nanstd(v)
        z = (obs[s] - mu) / sd if sd > 0 else 0.0
        zs[s] = z
        p = (1 + (np.abs(v - mu) / sd >= abs(z)).sum()) / (len(v) + 1) if sd > 0 else 1.0
        print(f"{s:>12} {obs[s]:>9.4f} {mu:>9.4f} {sd:>8.4f} {z:>+7.2f} {p:>8.4f}")
        nullz.append(np.abs(v - mu) / sd if sd > 0 else np.zeros_like(v))
    nz = np.max(np.array(nullz), axis=0)
    oz = max(abs(z) for z in zs.values())
    fam = (1 + (nz >= oz).sum()) / (len(nz) + 1)
    print(f"\nfamily-wise max|z| {oz:.2f}   p = {fam:.4f}   "
          f"{'APPROVE' if fam < 0.05 else 'DISAPPROVE'}")

    print("\nnull references:  spec peaks ~1 (flat spectrum)   gap_disp = 1.0")
    print("gap_disp > 1 -> bursty intervals;  < 1 -> regular intervals")

    if per_set:
        rows = sorted(per_set.items(), key=lambda kv: -abs(kv[1][0] - 1.0))[:8]
        print("\nsets with largest |gap_disp - 1| (localization only):")
        for name, (gd, gk, n) in rows:
            print(f"  {name:>8}  n={n:>4}  disp {gd:.4f}  ks {gk:.4f}")


if __name__ == "__main__":
    main()