# src/monitor_arm_c.py
"""Arm C runner: ball-set-only official temporal learning."""
import os
import sys
import time
import argparse
import logging
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd

from src.monitor_arm_a import load_and_merge_all, resolve_raw_dir, session_key
from src.data.downloader import DataDownloader
from src.analysis.arm_c import ArmCLearner, Ledger, mask_to_idx
from src.utils.reward_calculator import calculate_detailed_reward
from src.utils.vector_parser import parse_binary_vector

DATA_DIR = os.path.join(ROOT, "data")
BASE_OUT = os.path.join(DATA_DIR, "processed", "arm_c")
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def append_csv(path, df):
    if df.empty:
        return
    if os.path.exists(path):
        df.to_csv(path, mode="a", header=False, index=False)
    else:
        df.to_csv(path, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--raw-dir", default=None)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--K", type=int, default=18)
    ap.add_argument("--n-quota", type=int, default=2)
    ap.add_argument("--topN", type=int, default=400)
    ap.add_argument("--max-overlap", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=1000.0)
    ap.add_argument("--alpha-set", type=float, default=60.0)
    ap.add_argument("--w-rate", type=float, default=0.0)
    ap.add_argument("--w-markov", type=float, default=0.5)
    ap.add_argument("--w-gap", type=float, default=0.5)
    ap.add_argument("--checkpoint", type=int, default=500)
    args = ap.parse_args()

    raw_dir = resolve_raw_dir(args.raw_dir)
    out = os.path.join(BASE_OUT, args.tag)
    os.makedirs(out, exist_ok=True)

    ledger = Ledger(os.path.join(out, "ledger.sqlite"))
    learner = ArmCLearner(
        save_path=os.path.join(out, "state.pkl"),
        universe_dir=os.path.join(out, "universe"),
        K=args.K, n_quota=args.n_quota, smoothing_alpha=args.alpha,
        topN_rescore=args.topN, max_overlap=args.max_overlap,
        alpha_set=args.alpha_set,
        w_rate=args.w_rate, w_markov=args.w_markov, w_gap=args.w_gap)
    learner.sync(ledger)

    if not args.no_download:
        DataDownloader(data_dir=DATA_DIR).update_datasets()

    merged = load_and_merge_all(raw_dir)
    if merged.empty:
        logging.info("no sessions")
        return
    merged["session_key"] = [
        session_key(r["Draw Date"], r["Period"], r["Drawing Machine"], r["Ball Set"])
        for _, r in merged.iterrows()]
    done = ledger.keys()
    new = merged[~merged["session_key"].isin(done)].copy()
    logging.info("Arm C: K=%d overlap=%d alpha=%.0f w=(%.2f,%.2f,%.2f) out=%s",
                 args.K, args.max_overlap, args.alpha,
                 args.w_rate, args.w_markov, args.w_gap, out)
    logging.info("ledger=%d  new=%d", len(done), len(new))
    if new.empty:
        return

    pred_path = os.path.join(out, "predictions.csv")
    preds, diags, lrows = [], [], []
    t0 = time.time()
    total = len(new)

    def flush():
        if lrows:
            ledger.append(lrows); ledger.commit(); lrows.clear()
        append_csv(pred_path, pd.DataFrame(preds)); preds.clear()
        append_csv(os.path.join(out, "diagnostics.csv"), pd.DataFrame(diags)); diags.clear()
        learner.state["ledger_rows"] = ledger.count()
        learner._save_state()
        learner.universe.save()

    for idx, (_, row) in enumerate(new.iterrows(), 1):
        pres = np.stack([parse_binary_vector(row.get(f"pretest_{i}")) for i in range(1, 5)])
        pre = np.clip(pres.sum(axis=0), 0, 4).astype(int)
        y = parse_binary_vector(row["binary"]).astype(int)
        bs = str(row["Ball Set"])

        combos, p_marg = learner.predict(pre, bs, n_predictions=20)
        tickets = [" ".join(str(b + 1) for b in c) for c in combos]
        reward = calculate_detailed_reward(tickets, row["Winning Numbers"], n_in=10)
        learner.score_prequential(p_marg, y, bs)

        d = learner.diagnose(pre, y)
        rec = {"draw_date": row["Draw Date"], "period": row["Period"],
               "ball_set": bs, "machine": str(row["Drawing Machine"]),
               "session_key": row["session_key"], "true_draw": row["Winning Numbers"],
               "total_prize": reward["total_prize"], "net_gain": reward["net_gain"],
               "best_match": reward["best_match"]}
        for i in range(20):
            rb = reward["reward_breakdown"][i]
            rec[f"ticket_{i+1}"] = tickets[i]
            rec[f"ticket_{i+1}_matches"] = rb["matches"]
            rec[f"ticket_{i+1}_prize"] = rb["prize"]
        preds.append(rec)
        diags.append({"draw_date": row["Draw Date"], "period": row["Period"],
                      "ball_set": bs, "set_n": learner.last_diagnostics["set_n"],
                      "v4_key": str(learner.last_diagnostics["v4_key"]),
                      "support_size": d["support_size"],
                      "realized_m_rank": d["realized_m_rank"],
                      "realized_m_in_support": d["realized_m_in_support"],
                      "in_pool_c": d["in_pool_c"], "miss_pool_c": d["miss_pool_c"]})
        lrows.append((row["session_key"], str(row["Draw Date"]), row["Period"], bs,
                      str(row["Drawing Machine"]), str(tuple(int(v) for v in
                          [len([b for b in range(24) if pre[b] == i]) for i in range(5)])),
                      y.astype(np.int8).tobytes(), pres.astype(np.int8).tobytes()))
        learner.observe(pres, y, bs)

        if idx % args.checkpoint == 0:
            flush()
            el = time.time() - t0
            logging.info("progress %d/%d  %.1f sess/s  ETA %.1f min  [checkpoint]",
                         idx, total, idx / el, (total - idx) / (idx / el) / 60)

    flush()
    pq = learner.state["preq"]
    if pq["n"]:
        logging.info("prequential logloss/ball: model %.5f  null %.5f  delta %+.5f",
                     pq["ll_m"] / (pq["n"] * 24), pq["ll_0"] / (pq["n"] * 24),
                     (pq["ll_m"] - pq["ll_0"]) / (pq["n"] * 24))
    logging.info("universe: %s", learner.universe.report())
    logging.info("diversity fallbacks: %d", learner.diversity_fallbacks)
    logging.info("done: %d sessions", total)


if __name__ == "__main__":
    main()
