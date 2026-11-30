#!/usr/bin/env python3
"""Arm A backtest report: three-track rewards + calibration + power."""
import ast
import sys
from pathlib import Path
from math import comb, exp

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
PROC = ROOT / "data" / "processed" / "arm_a"

from src.analysis.bucket_transition_learner import enumerate_movers, log_null

C24_12 = comb(24, 12)
NULL_TIER_P = {
    250000: 2 * 1 / C24_12,
    500:    2 * 144 / C24_12,
    50:     2 * 4356 / C24_12,
    10:     2 * 48400 / C24_12,
    2:      2 * 245025 / C24_12,
}
NULL_RTP = 3027700 / C24_12 / 2.0


def null_support_size(x, level=0.80):
    x = tuple(x)
    ms = enumerate_movers(x)
    p = np.array([exp(log_null(m, x)) for m in ms])
    p = p / p.sum()
    cum = n = 0
    for i in np.argsort(-p):
        cum += p[i]; n += 1
        if cum >= level:
            break
    return n


def boot_ci(vals, reps=2000, seed=7):
    rng = np.random.default_rng(seed)
    v = np.asarray(vals, dtype=float)
    if len(v) == 0:
        return (0.0, 0.0)
    means = v[rng.integers(0, len(v), size=(reps, len(v)))].mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def main():
    pred = pd.read_csv(PROC / "predictions.csv")
    diag = pd.read_csv(PROC / "diagnostics.csv")
    n = len(pred)
    print(f"\n=== Arm A report: {n} sessions ===")
    if n == 0:
        return

    # ---- Track 1: practical 20-ticket play ----
    cost = 40.0 * n
    prize = pred["total_prize"].sum()
    net = pred["net_gain"].sum()
    lo, hi = boot_ci(pred["net_gain"])
    print("\n[1] PRACTICAL 20-TICKET PLAY")
    print(f"  cost ${cost:,.0f}   prize ${prize:,.0f}   net ${net:,.0f}")
    print(f"  RTP {prize/cost:.4f}   (null {NULL_RTP:.4f})")
    print(f"  mean net/session ${net/n:.2f}   95% CI [{lo:.2f}, {hi:.2f}]")
    print(f"  sessions with profit: {(pred['net_gain'] > 0).mean():.3%}")

    # per-tier observed vs null
    print("\n  tier counts (observed vs null-expected, z = (o-e)/sqrt(e)):")
    total_tickets = 20 * n

    rng = np.random.default_rng(7)
    for tier, p in NULL_TIER_P.items():
        per_sess = sum((pred[f"ticket_{i + 1}_prize"] == tier).astype(int) for i in range(20))
        obs = int(per_sess.sum())
        e = p * 20 * n
        v = per_sess.to_numpy()
        boot = v[rng.integers(0, len(v), (2000, len(v)))].sum(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        flag = "OUTSIDE" if not (lo <= e <= hi) else "inside"
        print(f"    ${tier:>7,}: obs {obs:>7} exp {e:>9.1f} "
              f"boot95 [{lo:.0f},{hi:.0f}] null {flag}")

    n_t = diag["in_enum_n"]
    exp_cap = (2 * n_t / comb(24, 12)).sum()
    obs_cap = int((diag[["in_enum_oracle", "miss_enum_oracle"]].max(axis=1) == 250000).sum())
    print(f"\n[2b] jackpot-capable sessions: obs {obs_cap}  exp {exp_cap:.1f}  "
          f"naive z {(obs_cap - exp_cap)/np.sqrt(exp_cap):+.2f}")
    print(f"     mean n_tickets {n_t.mean():.0f}")

    # ---- Track 2: exhaustive enumeration (pool quality) ----
    print("\n[2] EXHAUSTIVE ENUMERATION (pool quality, selection-independent)")
    for side in ("in", "miss"):
        tot = diag[f"{side}_enum_total"].sum()
        c = (diag[f"{side}_enum_n"] * 2).sum()
        print(f"  {side.upper():4} pool: RTP {tot/c:.4f}   mean avg-prize/ticket "
              f"${diag[f'{side}_enum_avg'].mean():.4f}   (null $1.1196)")

    # ---- Track 3: oracle ceiling ----
    ceil = diag[["in_enum_oracle", "miss_enum_oracle"]].max(axis=1)
    print("\n[3] ORACLE CEILING (hindsight, not achievable)")
    print(f"  mean best-in-pool prize ${ceil.mean():,.2f}   "
          f"sessions with 250k available: {(ceil == 250000).mean():.3%}")

    # ---- Layer 1 calibration + sharpness ----
    print("\n[4] LAYER 1 CALIBRATION")
    cov = diag["realized_m_in_support"].mean()
    print(f"  realized mover in 80% support: {cov:.3%}   (target ~80%)")
    print(f"  mean support size: {diag['support_size'].mean():.1f}")
    keys = diag["v4_key"].dropna().unique()
    cache = {}
    ratios = []
    for _, r in diag.iterrows():
        try:
            k = ast.literal_eval(r["v4_key"])
        except Exception:
            continue
        if k not in cache:
            cache[k] = null_support_size(k)
        ns = cache[k]
        if ns:
            ratios.append(r["support_size"] / ns)
    if ratios:
        print(f"  distinct v4 keys seen: {len(cache)}")
        print(f"  mean sharpness vs null (model|null set size): {np.mean(ratios):.3f}"
              f"   (<1 = sharper than null)")
    print(f"  mean key sample count: {diag['key_total'].mean():.1f}")

    # ---- Layer 2 pool coverage ----
    print("\n[5] LAYER 2 POOL COVERAGE")

    for side, perfect in (("in", "in_pool_perfect"), ("miss", "miss_pool_perfect")):
        rate = diag[perfect].mean()
        print(f"  {side.upper():4} perfect-pool rate: {rate:.4%}   "
              f"mean coverage c = {diag[f'{side}_pool_c'].mean():.2f}")
    print("  null perfect-pool rate: K=18 -> 0.6865%, K=19 -> 1.8634%, K=20 -> 4.6584%")
    print("  null mean coverage c = K/2")

    # ---- power ----
    print("\n[6] HARDWARE POWER")
    g = pred.groupby(["machine", "ball_set"]).size().sort_values(ascending=False)
    print(g.head(10).to_string())
    print(f"  combos with >=250 sessions: {(g >= 250).sum()} / {len(g)}")
    if list(g.index[:1]) == [("Unknown", "0")] or ("Unknown", "0") in g.index[:1]:
        print("  WARNING: hardware unresolved -> power audit meaningless")


if __name__ == "__main__":
    main()