# window_structure_test.py
"""H1/H2: does a window length exist with stable, non-null incidence structure?"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.monitor_arm_a import load_and_merge_all, resolve_raw_dir, PERIOD_RANK

R = 200
MIN_LEN = 120
W_GRID = [10, 20, 30, 40, 60, 90, 120, 180]


def disp_stat(arr, W):
    """Overlapping windows (stride W/4) — null calibrated identically."""
    stride = max(1, W // 4)
    starts = range(0, len(arr) - W + 1, stride)
    fs = [arr[s:s + W].mean(axis=0) for s in starts]
    if len(fs) < 4:
        return None
    f = np.array(fs)
    return float(np.mean(np.mean((f - 0.5) ** 2, axis=1) * W))


def corr_stat(arr, W):
    """Disjoint blocks only — overlap would induce spurious correlation."""
    nb = len(arr) // W
    if nb < 2:
        return None
    f = arr[:nb * W].reshape(nb, W, 24).mean(axis=1)
    fc = f - f.mean(axis=1, keepdims=True)
    cs = []
    for i in range(nb - 1):
        a, b = fc[i], fc[i + 1]
        den = np.linalg.norm(a) * np.linalg.norm(b)
        if den > 0:
            cs.append(float(a @ b / den))
    return float(np.mean(cs)) if cs else None


def scan(seqs, rng=None):
    D, C, ND, NC = {}, {}, {}, {}
    for W in W_GRID:
        ds, cs = [], []
        for arr in seqs.values():
            a = arr if rng is None else sim(len(arr), rng)
            d = disp_stat(a, W)
            c = corr_stat(a, W)
            if d is not None:
                ds.append(d)
            if c is not None:
                cs.append(c)
        D[W] = float(np.mean(ds)) if ds else np.nan
        C[W] = float(np.mean(cs)) if cs else np.nan
        ND[W], NC[W] = len(ds), len(cs)
    return D, C, ND, NC

def sequences():
    df = load_and_merge_all(resolve_raw_dir())
    df["_r"] = df["Period"].str.lower().map(PERIOD_RANK)
    df = df.sort_values(["Draw Date", "_r"])
    seqs = {}
    for bs, g in df.groupby("Ball Set"):
        if bs in ("Unknown", "0"):
            continue
        arr = np.stack(g["binary"].to_numpy()).astype(float)
        if len(arr) >= MIN_LEN:
            seqs[bs] = arr
    return seqs

def pooled_sequence():
    df = load_and_merge_all(resolve_raw_dir())
    df["_r"] = df["Period"].str.lower().map(PERIOD_RANK)
    df = df.sort_values(["Draw Date", "_r"])
    return {"POOLED": np.stack(df["binary"].to_numpy()).astype(float)}

def stats(arr, W):
    nb = len(arr) // W
    if nb < 3:
        return None, None
    f = arr[:nb * W].reshape(nb, W, 24).mean(axis=1)
    disp = float(np.mean(np.mean((f - 0.5) ** 2, axis=1) * W))
    fc = f - f.mean(axis=1, keepdims=True)
    cs = []
    for i in range(nb - 1):
        a, b = fc[i], fc[i + 1]
        den = np.linalg.norm(a) * np.linalg.norm(b)
        if den > 0:
            cs.append(float(a @ b / den))
    return disp, (float(np.mean(cs)) if cs else None)


def sim(n, rng):
    order = rng.random((n, 24)).argsort(axis=1)
    a = np.zeros((n, 24))
    a[np.arange(n)[:, None], order[:, :12]] = 1.0
    return a

def main():
    global W_GRID
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pooled", action="store_true")
    a = ap.parse_args()

    if a.pooled:
        W_GRID = [60, 120, 240, 480, 960, 1920]
        seqs = pooled_sequence()
    else:
        seqs = sequences()
    print(f"ball sets: {len(seqs)}  lengths: {sorted(len(a) for a in seqs.values())}")

    oD, oC, nD, nC = scan(seqs)
    nd, nc = [], []
    for r in range(R):
        d, c, _, _ = scan(seqs, np.random.default_rng(1000 + r))
        nd.append([d[W] for W in W_GRID])
        nc.append([c[W] for W in W_GRID])

    nd, nc = np.array(nd), np.array(nc)

    for name, obs, null in (("D*W (rising => persistent bias)", oD, nd),
                            ("between-window corr (>0 => persistence)", oC, nc)):
        mu, sd = np.nanmean(null, 0), np.nanstd(null, 0)
        print(f"\n--- {name} ---")
        print(f"{'W':>5} {'obs':>9} {'null':>9} {'sd':>8} {'z':>7}")
        zs = []
        for i, W in enumerate(W_GRID):
            if not np.isfinite(mu[i]) or sd[i] == 0:
                print(f"{W:>5}   untestable (n_sets={nD[W]})")
                continue
            z = (obs[W] - mu[i]) / sd[i] if sd[i] > 0 else 0.0
            zs.append(z)
            print(f"{W:>5} {obs[W]:>9.4f} {mu[i]:>9.4f} {sd[i]:>8.4f} {z:>+7.2f}")
        nz = np.nanmax((null - mu) / np.where(sd > 0, sd, 1), axis=1)
        p = (1 + (nz >= max(zs)).sum()) / (R + 1)
        print(f"max-z {max(zs):+.2f}   global p = {p:.4f}   "
              f"{'APPROVE' if p < 0.05 else 'DISAPPROVE'}")


if __name__ == "__main__":
    main()
