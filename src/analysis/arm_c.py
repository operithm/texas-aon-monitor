# src/analysis/arm_c.py
"""Arm C: ball-set-only, official-draw temporal arrival learning."""
import os
import sqlite3
import logging
from math import comb, log, exp, sqrt
from pathlib import Path

import numpy as np

from src.analysis.bucket_transition_learner import (
    BucketTransitionLearner, N_BALLS, N_DRAW, N_BUCKETS, PRIZE,
    cap_redistribute, expected_prize, largest_remainder, combo_positions,
    pool_enumeration_stats,
)

logger = logging.getLogger(__name__)

GMAX = 12
WMAX = 480
EPS = 1e-6
TOTAL_DRAWS = comb(24, 12)
BINOM = [[comb(n, k) if k <= n else 0 for k in range(13)] for n in range(25)]

def mask_to_idx(mask):
    return np.flatnonzero(np.asarray(mask, dtype=int)).tolist()


def idx_to_mask(idx):
    m = np.zeros(N_BALLS, dtype=np.int8)
    m[list(idx)] = 1
    return m


def draw_rank(idx):
    cs = sorted(idx)
    return sum(BINOM[c][i + 1] for i, c in enumerate(cs))


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p) - np.log(1 - p)


def normalize_sum(scores, target=N_DRAW):
    """Find offset t with sum(sigmoid(scores + t)) = target."""
    lo, hi = -40.0, 40.0
    for _ in range(60):
        mid = (lo + hi) / 2
        s = 1.0 / (1.0 + np.exp(-(scores + mid)))
        if s.sum() > target:
            hi = mid
        else:
            lo = mid
    t = (lo + hi) / 2
    return 1.0 / (1.0 + np.exp(-(scores + t)))


# ---------------- universe ----------------
class DrawUniverse:
    """Exact membership bitmap + repeat counts over combinatorial rank."""

    def __init__(self, directory):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.counts = np.zeros(TOTAL_DRAWS, dtype=np.uint16)
        self.n_draws = 0
        self._load()

    def _load(self):
        f = self.dir / "counts.npy"
        if f.exists():
            self.counts = np.load(f)
            self.n_draws = int(self.counts.sum())

    def add(self, idx):
        r = draw_rank(idx)
        if self.counts[r] < 65535:
            self.counts[r] += 1
        self.n_draws += 1

    def contains(self, idx):
        return self.counts[draw_rank(idx)] > 0

    def save(self):
        np.save(self.dir / "counts.npy", self.counts)

    def report(self):
        c = self.counts.astype(np.int64)
        distinct = int((c > 0).sum())
        pairs = int((c * (c - 1) // 2).sum())
        n = int(c.sum())
        exp_pairs = n * (n - 1) / 2.0 / TOTAL_DRAWS
        z = (pairs - exp_pairs) / sqrt(exp_pairs) if exp_pairs > 0 else 0.0
        return {"n_draws": n, "distinct": distinct,
                "coverage": distinct / TOTAL_DRAWS,
                "repeat_pairs": pairs, "expected_pairs": exp_pairs, "z": z}


# ---------------- ledger ----------------
class Ledger:
    """Append-only source of truth. State is a derived, rebuildable cache."""

    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("""CREATE TABLE IF NOT EXISTS sessions(
            idx INTEGER PRIMARY KEY AUTOINCREMENT,
            session_key TEXT UNIQUE, draw_date TEXT, period TEXT,
            ball_set TEXT, machine TEXT, v4 TEXT,
            official BLOB, pretests BLOB)""")
        self.conn.commit()

    def keys(self):
        return {r[0] for r in self.conn.execute("SELECT session_key FROM sessions")}

    def count(self):
        return int(self.conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0])

    def rows(self):
        return self.conn.execute(
            "SELECT session_key, ball_set, v4, official, pretests FROM sessions ORDER BY idx")

    def append(self, rows):
        self.conn.executemany(
            "INSERT OR IGNORE INTO sessions(session_key,draw_date,period,ball_set,"
            "machine,v4,official,pretests) VALUES(?,?,?,?,?,?,?,?)", rows)

    def commit(self):
        self.conn.commit()


# ---------------- temporal state ----------------
def new_set_state():
    return {"n": 0,
            "k": np.zeros(N_BALLS, dtype=np.int64),
            "markov": np.zeros((N_BALLS, 2, 2), dtype=np.int64),
            "gap_trials": np.zeros((N_BALLS, GMAX + 1), dtype=np.int64),
            "gap_hits": np.zeros((N_BALLS, GMAX + 1), dtype=np.int64),
            "last_y": np.zeros(N_BALLS, dtype=np.int64),
            "absence": np.zeros(N_BALLS, dtype=np.int64),
            "ring": []}


def update_temporal(st, y, mask=None):
    y = np.asarray(y, dtype=np.int64)
    b = np.arange(N_BALLS)
    if st["n"] > 0:
        np.add.at(st["markov"], (b, st["last_y"], y), 1)
    g = np.minimum(st["absence"], GMAX)
    st["gap_trials"][b, g] += 1
    st["gap_hits"][b, g] += y
    st["absence"] = np.where(y == 1, 0, st["absence"] + 1)
    st["k"] += y
    st["last_y"] = y
    st["n"] += 1
    if mask is not None:
        st["ring"].append(int(mask))
        if len(st["ring"]) > WMAX:
            del st["ring"][0]


def temporal_scores(st, gl, alpha_set=60.0, alpha_glob=200.0, alpha_gap=25.0,
                    w_rate=0.0, w_markov=0.5, w_gap=0.5):
    """Blend rate / Markov / gap-hazard in logit space, shrunk toward pooled prior."""
    b = np.arange(N_BALLS)
    # global priors shrunk toward iid 0.5
    g_rate = (gl["k"] + alpha_glob * 0.5) / (gl["n"] + alpha_glob)
    gn1 = gl["markov"][:, 1, :].sum(axis=1)
    gn0 = gl["markov"][:, 0, :].sum(axis=1)
    g11 = (gl["markov"][:, 1, 1] + alpha_glob * 0.5) / (gn1 + alpha_glob)
    g01 = (gl["markov"][:, 0, 1] + alpha_glob * 0.5) / (gn0 + alpha_glob)
    gt = gl["gap_trials"].sum(axis=0)
    gh = gl["gap_hits"].sum(axis=0)
    g_haz = (gh + alpha_glob * 0.5) / (gt + alpha_glob)

    # set-level shrunk toward global
    n = st["n"]
    p_rate = (st["k"] + alpha_set * g_rate) / (n + alpha_set)
    n1 = st["markov"][:, 1, :].sum(axis=1)
    n0 = st["markov"][:, 0, :].sum(axis=1)
    p11 = (st["markov"][:, 1, 1] + alpha_set * g11) / (n1 + alpha_set)
    p01 = (st["markov"][:, 0, 1] + alpha_set * g01) / (n0 + alpha_set)
    p_markov = np.where(st["last_y"] == 1, p11, p01)
    g = np.minimum(st["absence"], GMAX)
    p_gap = (st["gap_hits"][b, g] + alpha_gap * g_haz[g]) / (st["gap_trials"][b, g] + alpha_gap)

    return w_rate * logit(p_rate) + w_markov * logit(p_markov) + w_gap * logit(p_gap)


# ---------------- learner ----------------
class ArmCLearner(BucketTransitionLearner):
    """Layer 1 inherited; Layer 2 temporal per ball set; Layer 3 stratified."""

    def __init__(self, save_path, universe_dir, K=18, n_quota=2, support=0.80,
                 smoothing_alpha=1000.0, topN_rescore=400, max_overlap=8,
                 alpha_set=60.0, alpha_glob=200.0, alpha_gap=25.0,
                 w_rate=0.0, w_markov=0.5, w_gap=0.5):
        self.alpha_set = alpha_set
        self.alpha_glob = alpha_glob
        self.alpha_gap = alpha_gap
        self.w = (w_rate, w_markov, w_gap)
        self.universe = DrawUniverse(universe_dir)
        self.diversity_fallbacks = 0
        super().__init__(save_path=save_path, K=K, n_quota=n_quota, support=support,
                         smoothing_alpha=smoothing_alpha, enumeration_mode="A3",
                         topN_rescore=topN_rescore, max_overlap=max_overlap)

    def _empty_state(self):
        st = super()._empty_state()
        st.update({"arm_c": 1, "sets": {}, "temporal_global": new_set_state(),
                   "ledger_rows": 0,
                   "preq": {"n": 0, "ll_m": 0.0, "ll_0": 0.0, "br_m": 0.0, "br_0": 0.0},
                   "preq_set": {}})
        return st

    def _load_state(self):
        st = super()._load_state()
        if "arm_c" not in st:
            fresh = self._empty_state()
            for kk in ("sets", "temporal_global", "ledger_rows", "preq", "preq_set"):
                st[kk] = fresh[kk]
            st["arm_c"] = 1
        return st

    # --- rebuild / replay ---
    def replay(self, ledger):
        self.state = self._empty_state()
        self.universe = DrawUniverse(self.universe.dir)
        for key, bs, v4, off, pre in ledger.rows():
            y = np.frombuffer(off, dtype=np.int8).astype(np.int64)
            pres = np.frombuffer(pre, dtype=np.int8).reshape(4, N_BALLS).astype(np.int64)
            self._ingest(pres, y, bs)
        self.state["ledger_rows"] = ledger.count()
        logger.info("replayed %d ledger rows", self.state["ledger_rows"])

    def sync(self, ledger):
        if self.state.get("ledger_rows", 0) != ledger.count():
            self.replay(ledger)

    def _ingest(self, pres, y, bs):
        pre = np.clip(pres.sum(axis=0), 0, 4)
        buckets, x = self._buckets_from(pre)
        xt = tuple(x)
        m_real = tuple(int(sum(y[b] for b in buckets[i])) for i in range(N_BUCKETS))
        tc = self.state["transition_counts"].setdefault(xt, {})
        tc[m_real] = tc.get(m_real, 0) + 1
        self.state["key_totals"][xt] = self.state["key_totals"].get(xt, 0) + 1
        st = self.state["sets"].setdefault(bs, new_set_state())
        update_temporal(st, y)
        update_temporal(self.state["temporal_global"], y)
        for p in pres:
            self.universe.add(mask_to_idx(p))
        self.universe.add(mask_to_idx(y))
        self.state["sessions_seen"] += 1

    # --- prediction ---
    def predict(self, pre_test_counts, ball_set, n_predictions=20):
        pre = np.clip(np.asarray(pre_test_counts, dtype=int), 0, 4)
        buckets, x = self._buckets_from(pre)
        st = self.state["sets"].get(ball_set, new_set_state())
        scores = temporal_scores(st, self.state["temporal_global"],
                                 self.alpha_set, self.alpha_glob, self.alpha_gap, *self.w)
        p_marg = normalize_sum(scores, N_DRAW)

        sup, key_total = self.support_set(x)
        work = sup[:self.n_quota]
        tot = sum(pr for _, pr in work) or 1.0
        work = [(m, pr / tot) for m, pr in work]
        n_in, n_miss = n_predictions // 2, n_predictions - n_predictions // 2
        a_in = largest_remainder([pr for _, pr in work], n_in)
        a_ms = largest_remainder([pr for _, pr in work], n_miss)

        in_t, ms_t = [], []
        for (m, _), ki, km in zip(work, a_in, a_ms):
            p = self.quota_probs(x, m, scores, buckets)
            in_t += self.build_tickets(p, x, m, buckets, ki, "IN")
            ms_t += self.build_tickets(p, x, m, buckets, km, "MISS")
        self.last_diagnostics = {"v4_key": tuple(x), "key_total": key_total,
                                 "support_size": len(sup), "set_n": st["n"],
                                 "primary_m": work[0][0] if work else None}
        self._last_p_marg = p_marg
        return [sorted(t) for t in in_t] + [sorted(t) for t in ms_t], p_marg

    def score_prequential(self, p_marg, y, ball_set):
        p = np.clip(p_marg, EPS, 1 - EPS)
        y = np.asarray(y, dtype=float)
        ll_m = -float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))
        ll_0 = N_BALLS * log(2.0)
        br_m = float(np.sum((p - y) ** 2))
        br_0 = N_BALLS * 0.25
        for d in (self.state["preq"],
                  self.state["preq_set"].setdefault(ball_set,
                      {"n": 0, "ll_m": 0.0, "ll_0": 0.0, "br_m": 0.0, "br_0": 0.0})):
            d["n"] += 1; d["ll_m"] += ll_m; d["ll_0"] += ll_0
            d["br_m"] += br_m; d["br_0"] += br_0

    def observe(self, pres, y, ball_set):
        self._ingest(np.asarray(pres, dtype=np.int64), np.asarray(y, dtype=np.int64), ball_set)

    # --- diversity-first lazy rescoring ---
    def _score_and_select(self, tickets, balls, rank_p, p, k):
        lg = logit(rank_p)
        if balls is not None:
            n = balls.shape[0]
            if n == 0:
                return []
            C = np.zeros((n, N_BALLS), dtype=np.int8)
            C[np.arange(n)[:, None], balls] = 1
            order = np.argsort(-(C @ lg))
            get = lambda i: tuple(sorted(balls[i].tolist()))
        else:
            if not tickets:
                return []
            arr = np.zeros((len(tickets), N_BALLS), dtype=np.int8)
            for r, t in enumerate(tickets):
                arr[r, list(t)] = 1
            order = np.argsort(-(arr @ lg))
            get = lambda i: tickets[i]

        pool, sets = [], []
        budget = max(4 * k, self.topN // 4)
        for i in order[:min(len(order), 4000)]:
            t = get(i); st = set(t)
            if all(len(st & s) <= self.max_overlap for s in sets):
                pool.append(t); sets.append(st)
                if len(pool) >= budget:
                    break
        if not pool:
            return []
        if len(pool) < k:
            self.diversity_fallbacks += 1
            for i in order[:self.topN]:
                t = get(i)
                if t not in pool:
                    pool.append(t)
                if len(pool) >= k:
                    break
        scored = sorted(((expected_prize(t, p), t) for t in pool), key=lambda z: -z[0])
        return [t for _, t in scored[:k]]
