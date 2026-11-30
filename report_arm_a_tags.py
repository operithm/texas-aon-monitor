#!/usr/bin/env python3
"""Compare Arm A runs across tags (alpha sweep, K sweep, A1/A2)."""
import argparse
import ast
import re
import sys
from pathlib import Path
from math import comb, exp

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
BASE = ROOT / "data" / "processed" / "arm_a"

from src.analysis.bucket_transition_learner import enumerate_movers, log_null

C24_12 = comb(24, 12)
NULL_RTP = 3027700 / C24_12 / 2.0
NULL_TIER_P = {250000: 2 * 1 / C24_12, 500: 2 * 144 / C24_12,
               50: 2 * 4356 / C24_12, 10: 2 * 48400 / C24_12,
               2: 2 * 245025 / C24_12}

_NULL_CACHE = {}


def null_support_size(key, level=0.80):
    if key in _NULL_CACHE:
        return _NULL_CACHE[key]
    ms = enumerate_movers(key)
    p = np.array([exp(log_null(m, key)) for m in ms])
    p = p / p.sum()
    cum = n = 0
    for i in np.argsort(-p):
        cum += p[i]; n += 1
        if cum >= level:
            break
    _NULL_CACHE[key] = n
    return n


def boot_mean_ci(v, reps=2000, chunk=200, seed=7):
    v = np.asarray(v, dtype=float)
    if len(v) == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    out = np.empty(reps)
    for s in range(0, reps, chunk):
        b = min(chunk, reps - s)
        out[s:s + b] = v[rng.integers(0, len(v), (b, len(v)))].mean(axis=1)
    return tuple(np.percentile(out, [2.5, 97.5]))


def discover(tags):
    if tags:
        return [BASE / t for t in tags]
    dirs = []
    if (BASE / "predictions.csv").exists():
        dirs.append(BASE)
    dirs += sorted(d for d in BASE.iterdir()
                   if d.is_dir() and (d / "predictions.csv").exists())
    return dirs


def alpha_of(name):
    m = re.fullmatch(r"a(\d+(?:\.\d+)?)", name)
    return float(m.group(1)) if m else np.nan


def analyze(d, K, detail):
    pred = pd.read_csv(d / "predictions.csv")
    diag = pd.read_csv(d / "diagnostics.csv")
    n = len(pred)
    if n == 0:
        return None
    name = d.name if d != BASE else "(base)"
    cost, prize = 40.0 * n, pred["total_prize"].sum()
    net = pred["net_gain"].sum()
    se = pred["net_gain"].std(ddof=1) / np.sqrt(n)

    r = {"tag": name, "alpha": alpha_of(name), "n": n, "RTP": prize / cost, "net_sess": net / n,
         "ci_lo": net / n - 1.96 * se, "ci_hi": net / n + 1.96 * se, "profit%": 100 * (pred["net_gain"] > 0).mean(),
         "cov%": 100 * diag["realized_m_in_support"].mean(), "support": diag["support_size"].mean()}

    # Layer 1
    ratios, keys = [], set()
    for _, row in diag.iterrows():
        try:
            k = ast.literal_eval(row["v4_key"])
        except Exception:
            continue
        keys.add(k)
        ns = null_support_size(k)
        if ns:
            ratios.append(row["support_size"] / ns)
    r["sharp"] = float(np.mean(ratios)) if ratios else np.nan
    r["keys"] = len(keys)
    r["key_n"] = diag["key_total"].mean()

    # Layer 2 — recompute perfect-pool from counts so old runs are comparable
    null_perfect = 100 * comb(K, 12) / C24_12
    r["inPerf%"] = 100 * (diag["in_pool_c"] == 12).mean()
    r["missPerf%"] = 100 * (diag["miss_pool_c"] == K - 12).mean()
    r["nullPerf%"] = null_perfect
    r["c_in"] = diag["in_pool_c"].mean()
    r["c_miss"] = diag["miss_pool_c"].mean()

    # Exhaustive
    for side in ("in", "miss"):
        tot = diag[f"{side}_enum_total"].sum()
        c = (diag[f"{side}_enum_n"] * 2).sum()
        r[f"exh_{side}"] = tot / c if c else np.nan
    n_t = diag["in_enum_n"]
    r["n_tickets"] = n_t.mean()
    exp_cap = (2 * (diag["in_enum_n"] + diag["miss_enum_n"]) / C24_12).sum()
    obs_cap = int((diag[["in_enum_oracle", "miss_enum_oracle"]].max(axis=1) == 250000).sum())
    r["cap_obs"], r["cap_exp"] = obs_cap, exp_cap
    r["cap_z"] = (obs_cap - exp_cap) / np.sqrt(exp_cap) if exp_cap > 0 else np.nan

    g = pred.groupby(["machine", "ball_set"]).size()
    r["combos"], r["max_combo"] = len(g), int(g.max())

    if detail:
        print(f"\n--- {name} detail ---")
        print(f"  cost ${cost:,.0f}  prize ${prize:,.0f}  net ${net:,.0f}")
        lo, hi = boot_mean_ci(pred["net_gain"])
        print(f"  mean net/session ${net/n:.2f}  boot95 [{lo:.2f}, {hi:.2f}]")
        cond_null = 20 * (1.1196 - 0.1849) - 40
        print(f"  conditional null (0 jackpots) ${cond_null:.2f}")
        rng = np.random.default_rng(7)
        for tier, p in NULL_TIER_P.items():
            per = sum((pred[f"ticket_{i+1}_prize"] == tier).astype(int) for i in range(20))
            obs, e = int(per.sum()), p * 20 * n
            if e < 5:
                from scipy.stats import poisson
                pv = poisson.cdf(obs, e) if obs < e else poisson.sf(obs - 1, e)
                flag = "OUTSIDE" if pv < 0.025 else "inside"
                print(f"    ${tier:>7,}: obs {obs:>7} exp {e:>9.1f} poisson p={pv:.3f} {flag}")
            else:
                # existing bootstrap branch
                v = per.to_numpy()
                boot = v[rng.integers(0, len(v), (1000, len(v)))].sum(axis=1)
                lo, hi = np.percentile(boot, [2.5, 97.5])
                flag = "OUTSIDE" if not (lo <= e <= hi) else "inside"
                print(f"    ${tier:>7,}: obs {obs:>7} exp {e:>9.1f} "
                      f"boot95 [{lo:.0f},{hi:.0f}] null {flag}")
        print(f"  jackpot-capable: obs {obs_cap} exp {exp_cap:.1f} z {r['cap_z']:+.2f}")

    if r["cov%"] >= 78 and r["sharp"] < 0.95:
        r["verdict"] = "LEARNING"
    elif r["cov%"] >= 78:
        r["verdict"] = "null-like"
    else:
        r["verdict"] = "overconfident"
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default=None, help="comma list; default = discover all")
    ap.add_argument("--K", type=int, default=18)
    ap.add_argument("--detail", action="store_true")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    dirs = discover(args.tags.split(",") if args.tags else None)
    if not dirs:
        print(f"no runs found under {BASE}")
        return
    rows = []
    for d in dirs:
        try:
            r = analyze(d, args.K, args.detail)
        except Exception as e:
            print(f"  ! {d.name}: {e}")
            continue
        if r:
            rows.append(r)
    if not rows:
        return

    df = pd.DataFrame(rows).sort_values(["alpha", "tag"], na_position="first")
    print(f"\n=== Arm A tag comparison (K={args.K}, null RTP {NULL_RTP:.4f}, "
          f"null perfect-pool {100*comb(args.K,12)/C24_12:.4f}%) ===\n")
    main_cols = ["tag", "alpha", "n", "RTP", "net_sess", "cov%", "support",
                 "sharp", "exh_in", "exh_miss", "cap_obs", "cap_exp", "verdict"]
    print(df[main_cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n--- coverage / sharpness (the decisive pair) ---")
    print(df[["tag", "alpha", "cov%", "support", "sharp", "keys", "key_n",
              "verdict"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\n--- pool coverage ---")
    print(df[["tag", "inPerf%", "missPerf%", "nullPerf%", "c_in", "c_miss"]].to_string(
        index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n--- hardware ---")
    print(df[["tag", "combos", "max_combo"]].to_string(index=False))
    print("\nReading: coverage -> 80% WITH sharp < 1.0 = real learning;")
    print("         coverage -> 80% WITH sharp -> 1.0 = convergence to null.")
    if args.csv:
        df.to_csv(args.csv, index=False)
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()