# src/monitor_arm_a.py
"""Arm A runner: 20 tickets/session, causal loop, diagnostics. Writes data/processed/arm_a/."""
import argparse
import logging
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.bucket_transition_learner import BucketTransitionLearner
from src.data.downloader import DataDownloader
from src.utils.reward_calculator import calculate_detailed_reward
from src.utils.vector_parser import parse_binary_vector

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = str(PROJECT_ROOT / "data")
RAW_DIR = str(PROJECT_ROOT / "data" / "raw")
PROCESSED_DIR = str(PROJECT_ROOT / "data" / "processed" / "arm_a")
os.makedirs(PROCESSED_DIR, exist_ok=True)

PERIODS = ["morning", "day", "evening", "night"]
PERIOD_RANK = {p: i for i, p in enumerate(PERIODS)}

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

COLUMN_ALIASES = {
    "Draw Date": ["drawdate", "date"],
    "Winning Numbers": ["winningnumbers", "numbers", "winning"],
    "Drawing Machine": ["drawingmachine", "machine", "machineid"],
    "Ball Set": ["ballset", "ballsetid", "set"],
    "Pre-Test Numbers": ["pretestnumbers", "pretest"],
    "Pre-Test #": ["pretest", "pretestnum", "pretestnumber", "pretestno"],
}

def _norm(s):
    return re.sub(r"[\s_\-#.]+", "", str(s).lower())


def normalize_columns(df, label=""):
    lookup = {}
    for canon, aliases in COLUMN_ALIASES.items():
        lookup[_norm(canon)] = canon
        for a in aliases:
            lookup[_norm(a)] = canon
    rename = {}
    for c in df.columns:
        canon = lookup.get(_norm(c))
        if canon and canon not in rename.values():
            rename[c] = canon
    df = df.rename(columns=rename)
    logging.info("%s columns: %s", label, list(df.columns))
    return df


def resolve_raw_dir(explicit=None):
    candidates = [explicit] if explicit else [os.path.join(DATA_DIR, "raw"), DATA_DIR]
    for c in candidates:
        if c and any(os.path.exists(os.path.join(c, f"{p}_win.csv")) for p in PERIODS):
            if os.path.abspath(c) != os.path.abspath(os.path.join(DATA_DIR, "raw")):
                logging.warning("reading raw CSVs from '%s' (not data/raw) — "
                                "check DataDownloader output path", c)
            else:
                logging.info("reading raw CSVs from '%s'", c)
            return c
    return os.path.join(DATA_DIR, "raw")


def numbers_to_binary(nums_str):
    parts = re.split(r"[\s,]+", str(nums_str).strip())
    vec = np.zeros(24, dtype=int)
    for p in parts:
        if p:
            try:
                n = int(p)
            except ValueError:
                continue
            if 1 <= n <= 24:
                vec[n - 1] = 1
    return vec

def norm_hardware(m, b):
    m = str(m).strip().upper()
    if m in ("", "NAN", "NONE", "UNKNOWN"):
        m = "Unknown"
    try:
        bf = float(b)
        b = str(int(bf)) if bf == bf and bf > 0 else "Unknown"
    except (TypeError, ValueError):
        b = "Unknown"
    return m, b

def load_and_merge_all(raw_dir):
    frames = []
    for period in PERIODS:
        win_path = os.path.join(raw_dir, f"{period}_win.csv")
        pre_path = os.path.join(raw_dir, f"{period}_pre.csv")
        if not (os.path.exists(win_path) and os.path.exists(pre_path)):
            logging.warning("%s: missing win/pre file in %s", period, raw_dir)
            continue
        try:
            win_df = normalize_columns(pd.read_csv(win_path), f"{period}_win")
            pre_df = normalize_columns(pd.read_csv(pre_path), f"{period}_pre")
        except pd.errors.EmptyDataError:
            continue
        if win_df.empty or pre_df.empty:
            continue

        for req in ("Draw Date", "Winning Numbers"):
            if req not in win_df.columns:
                logging.error("%s_win missing '%s' (has: %s) — skipping",
                              period, req, list(win_df.columns))
                win_df = None
                break
        if win_df is None:
            continue
        if "Pre-Test Numbers" not in pre_df.columns or "Draw Date" not in pre_df.columns:
            logging.error("%s_pre missing required columns (has: %s) — skipping",
                          period, list(pre_df.columns))
            continue

        meta_cols = [c for c in ("Drawing Machine", "Ball Set") if c in pre_df.columns]
        if meta_cols:
            nun = pre_df.groupby("Draw Date")[meta_cols].nunique()
            if (nun > 1).any().any():
                logging.warning("%s: hardware varies within a date — using mode", period)
            meta = (pre_df.groupby("Draw Date")[meta_cols]
                    .agg(lambda s: s.mode().iloc[0] if len(s.mode()) else s.iloc[0])
                    .reset_index())
            win_df = win_df.drop(columns=[c for c in meta_cols if c in win_df.columns])
            win_df = win_df.merge(meta, on="Draw Date", how="left")
            logging.info("%s: hardware recovered from pre-test file", period)

        # hardware normalization
        for col in ("Drawing Machine", "Ball Set"):
            if col not in win_df.columns:
                win_df[col] = "Unknown"
        hw = [norm_hardware(a, b) for a, b in
              zip(win_df["Drawing Machine"], win_df["Ball Set"])]
        win_df["Drawing Machine"] = [h[0] for h in hw]
        win_df["Ball Set"] = [h[1] for h in hw]
        logging.info("%s: %d combos after normalization", period,
                     win_df.groupby(["Drawing Machine", "Ball Set"]).ngroups)

        # machine / ball set are optional
        for opt, default in (("Drawing Machine", "Unknown"), ("Ball Set", "0")):
            if opt not in win_df.columns:
                win_df[opt] = default
                logging.warning("%s: '%s' absent -> default '%s'", period, opt, default)

        # synthesize pre-test index if absent (4 per date, in file order)
        if "Pre-Test #" not in pre_df.columns:
            pre_df["Pre-Test #"] = pre_df.groupby("Draw Date").cumcount() + 1
            logging.warning("%s: 'Pre-Test #' absent -> synthesized 1..4", period)

        win_df["binary"] = win_df["Winning Numbers"].apply(numbers_to_binary)
        pre_df["binary"] = pre_df["Pre-Test Numbers"].apply(numbers_to_binary)

        counts = pre_df["Draw Date"].value_counts()
        valid = counts[counts == 4].index
        win_df = win_df[win_df["Draw Date"].isin(valid)]
        pre_df = pre_df[pre_df["Draw Date"].isin(valid)]
        if win_df.empty or pre_df.empty:
            continue
        try:
            pivot = pre_df.pivot(index="Draw Date", columns="Pre-Test #",
                                 values="binary").reset_index()
            pivot.columns = ["Draw Date"] + [f"pretest_{int(c)}" for c in pivot.columns[1:]]
        except Exception as e:
            logging.warning("pivot failed for %s: %s", period, e)
            continue

        merged = pd.merge(
            win_df[["Draw Date", "binary", "Winning Numbers", "Drawing Machine", "Ball Set"]],
            pivot, on="Draw Date", how="inner")
        if not merged.empty:
            merged["Period"] = period.capitalize()
            frames.append(merged)

    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["_rank"] = df["Period"].str.lower().map(PERIOD_RANK).fillna(9)
    return df.sort_values(["Draw Date", "_rank"]).drop(columns=["_rank"])


def session_key(date, period, machine, ball_set):
    return f"{date}|{period}|{machine}|{ball_set}"


def append_csv(path, df):
    if df.empty:
        return
    if os.path.exists(path):
        df.to_csv(path, mode="a", header=False, index=False)
    else:
        df.to_csv(path, index=False)


def process(learner, args, out_dir):
    # in process(learner, args, out_dir):
    merged = load_and_merge_all(args.raw_dir)
    if merged.empty:
        logging.info("no sessions available")
        return 0
    pred_path = os.path.join(out_dir, "predictions.csv")
    done = set()
    if os.path.exists(pred_path):
        try:
            old = pd.read_csv(pred_path)
            if not old.empty and "session_key" in old.columns:
                done = set(old["session_key"].astype(str))
        except Exception as e:
            logging.error("cannot read predictions.csv: %s", e)
    merged["session_key"] = [
        session_key(r["Draw Date"], r["Period"], r["Drawing Machine"], r["Ball Set"])
        for _, r in merged.iterrows()]
    new = merged[~merged["session_key"].isin(done)].copy()
    if new.empty:
        logging.info("no new sessions")
        return 0
    logging.info("processing %d new session(s)", len(new))

    preds, perfs, diags = [], [], []
    t0 = time.time()
    total = len(new)
    for idx, (_, row) in enumerate(new.iterrows(), 1):
        pre = np.sum([parse_binary_vector(row.get(f"pretest_{i}")) for i in range(1, 5)], axis=0).astype(int)
        official = parse_binary_vector(row["binary"])
        true_draw = row["Winning Numbers"]

        combos = learner.generate_predictions(pre, n_predictions=20)
        tickets = [" ".join(str(b + 1) for b in c) for c in combos]
        reward = calculate_detailed_reward(tickets, true_draw, n_in=10, ticket_price=2)

        d = learner.diagnose(pre, official)
        if learner.mode == "A1":
            enum = learner.a1_enumeration_diagnostic(pre, official)
        else:
            enum = learner.enumeration_diagnostic(pre, official)
        primary = enum["pools"][0]

        rec = {"draw_date": row["Draw Date"], "period": row["Period"],
               "machine": str(row["Drawing Machine"]), "ball_set": str(row["Ball Set"]),
               "true_draw": true_draw, "total_prize": reward["total_prize"],
               "net_gain": reward["net_gain"], "best_match": reward["best_match"],
               "session_key": row["session_key"]}
        for k, v in reward["prize_categories"].items():
            rec[f"{k}_count"] = v
        for i in range(20):
            rb = reward["reward_breakdown"][i]
            rec[f"ticket_{i+1}"] = tickets[i]
            rec[f"ticket_{i+1}_matches"] = rb["matches"]
            rec[f"ticket_{i+1}_prize"] = rb["prize"]
            rec[f"ticket_{i+1}_type"] = rb["ticket_type"]
        preds.append(rec)
        perfs.append({"draw_date": row["Draw Date"], "period": row["Period"],
                      "total_prize": reward["total_prize"], "net_gain": reward["net_gain"],
                      "best_match": reward["best_match"]})
        diags.append({"draw_date": row["Draw Date"], "period": row["Period"],
                      "machine": str(row["Drawing Machine"]), "ball_set": str(row["Ball Set"]),
                      "v4_key": str(learner.last_diagnostics.get("v4_key")),
                      "key_total": learner.last_diagnostics.get("key_total"),
                      "support_size": d["support_size"], "realized_m_rank": d["realized_m_rank"],
                      "realized_m_in_support": d["realized_m_in_support"],
                      "in_pool_c": d["in_pool_c"], "miss_pool_c": d["miss_pool_c"],
                      "in_pool_perfect": d["in_pool_perfect"], "miss_pool_perfect": d["miss_pool_perfect"],
                      "enum_mode": learner.mode,
                      "in_enum_n": primary["in"]["n_tickets"],
                      "in_enum_total": primary["in"]["total_prize"],
                      "in_enum_avg": primary["in"]["avg_prize"],
                      "in_enum_oracle": primary["in"]["oracle_prize"],
                      "miss_enum_n": primary["miss"]["n_tickets"],
                      "miss_enum_total": primary["miss"]["total_prize"],
                      "miss_enum_avg": primary["miss"]["avg_prize"],
                      "miss_enum_oracle": primary["miss"]["oracle_prize"]})

        learner.update(pd.DataFrame([row]))
        if idx % 500 == 0:
            append_csv(pred_path, pd.DataFrame(preds))
            append_csv(os.path.join(out_dir, "performance.csv"), pd.DataFrame(perfs))
            append_csv(os.path.join(out_dir, "diagnostics.csv"), pd.DataFrame(diags))
            preds, perfs, diags = [], [], []
            learner._save_state()
            el = time.time() - t0
            rate = idx / el
            logging.info("progress %d/%d  %.1f sess/s  ETA %.1f min  (checkpointed)",
                         idx, total, rate, (total - idx) / rate / 60)
    ## add as residual save
    learner._save_state()
    append_csv(pred_path, pd.DataFrame(preds))
    append_csv(os.path.join(out_dir, "performance.csv"), pd.DataFrame(perfs))
    append_csv(os.path.join(out_dir, "diagnostics.csv"), pd.DataFrame(diags))
    net = sum(r["net_gain"] for r in preds)
    logging.info("done: %d sessions, batch net $%s, skipped %d",
                 len(preds), f"{net:,.2f}", learner.skipped_sessions)
    return len(preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="single pass then exit (backtest)")
    ap.add_argument("--interval", type=int, default=3600)
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--K", type=int, default=19)
    ap.add_argument("--n-quota", type=int, default=3)
    ap.add_argument("--mode", choices=["A1", "A2", "A3"], default="A2")
    ap.add_argument("--topN", type=int, default=300)
    ap.add_argument("--max-overlap", type=int, default=10)
    # in main(), add the argument:
    ap.add_argument("--raw-dir", default=None, help="override raw CSV directory")
    ap.add_argument("--alpha", type=float, default=20.0)
    ap.add_argument("--tag", default=None, help="isolated output/state subdir")
    # after the --tag argument (line ~310)
    ap.add_argument("--fresh", action="store_true", help="delete existing state for this tag")
    args = ap.parse_args()
    args.raw_dir = resolve_raw_dir(args.raw_dir)
    out_dir = os.path.join(PROCESSED_DIR, args.tag) if args.tag else PROCESSED_DIR
    os.makedirs(out_dir, exist_ok=True)

    # after os.makedirs(out_dir, exist_ok=True)  (line ~314)
    state_path = os.path.join(out_dir, "arm_a_state.pkl")
    if args.fresh and os.path.exists(state_path):
        os.remove(state_path)
        logging.info("removed existing state: %s", state_path)

    learner = BucketTransitionLearner(
        save_path=os.path.join(out_dir, "arm_a_state.pkl"),
        K=args.K, n_quota=args.n_quota, enumeration_mode=args.mode,
        topN_rescore=args.topN, max_overlap=args.max_overlap,
        smoothing_alpha=args.alpha)

    downloader = DataDownloader(data_dir=DATA_DIR)
    logging.info("Arm A runner: K=%d n_quota=%d mode=%s", args.K, args.n_quota, args.mode)

    while True:
        try:
            if not args.no_download:
                downloader.update_datasets()
            process(learner, args, out_dir)
            if args.once:
                for r in learner.combo_power_report()[:10]:
                    logging.info("power: %s", r)
                break
            time.sleep(args.interval)
        except KeyboardInterrupt:
            logging.info("stopped by user")
            break
        except Exception as e:
            logging.error("loop error: %s", e)
            if args.once:
                raise
            time.sleep(300)


if __name__ == "__main__":
    main()
