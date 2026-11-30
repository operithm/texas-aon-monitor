# src/analysis/bucket_transition_learner.py
"""Arm A: exact-key bucket transition + Bradley-Terry ranking + full enumeration."""
import pickle
import logging
from pathlib import Path
from itertools import combinations, product
from functools import lru_cache
from math import comb, log, exp, floor

import numpy as np

from src.utils.vector_parser import parse_binary_vector

logger = logging.getLogger(__name__)

N_BALLS = 24
N_DRAW = 12
N_BUCKETS = 5
PRIZE = {12: 250000, 0: 250000, 11: 500, 1: 500, 10: 50, 2: 50,
         9: 10, 3: 10, 8: 2, 4: 2}
LOG_C24_12 = log(comb(24, 12))
DEFAULT_PATH = Path("data/processed/arm_a/arm_a_state.pkl")

@lru_cache(maxsize=8192)
def _movers_cached(key, target):
    x = list(key)
    suffix = [0] * (N_BUCKETS + 1)
    for i in range(N_BUCKETS - 1, -1, -1):
        suffix[i] = suffix[i + 1] + x[i]
    out = []

    def rec(i, rem, acc):
        if rem < 0 or rem > suffix[i]:
            return
        if i == N_BUCKETS:
            if rem == 0:
                out.append(tuple(acc))
            return
        for v in range(max(0, rem - suffix[i + 1]), min(x[i], rem) + 1):
            acc.append(v)
            rec(i + 1, rem - v, acc)
            acc.pop()

    rec(0, target, [])
    return tuple(out)


def enumerate_movers(x, target=N_DRAW):
    return _movers_cached(tuple(int(v) for v in x), target)


@lru_cache(maxsize=8192)
def null_probs(key):
    return np.array([exp(log_null(m, key)) for m in enumerate_movers(key)])


def fallback_mover(x):
    m = [0] * N_BUCKETS
    rem = N_DRAW
    for i in range(N_BUCKETS - 1, -1, -1):
        take = min(x[i], rem)
        m[i] = take
        rem -= take
        if rem == 0:
            break
    return tuple(m)


def log_null(m, x):
    return sum(log(comb(x[i], m[i])) for i in range(N_BUCKETS)) - LOG_C24_12


@lru_cache(maxsize=None)
def combo_positions(K, r=N_DRAW):
    return np.array(list(combinations(range(K), r)), dtype=np.int16)


def cap_redistribute(w, total):
    w = np.asarray(w, dtype=float).copy()
    for _ in range(N_BALLS):
        over = w > 1.0
        if not over.any():
            break
        excess = float((w[over] - 1.0).sum())
        w[over] = 1.0
        under = ~over
        if not under.any():
            break
        base = w[under].sum()
        if base <= 0:
            w[under] += excess / under.sum()
        else:
            w[under] += excess * w[under] / base
    return w


def expected_prize(ticket, p):
    inT = np.zeros(N_BALLS)
    inT[list(ticket)] = 1.0
    dp = np.zeros((N_DRAW + 1, N_DRAW + 1))
    dp[0, 0] = 1.0
    for b in range(N_BALLS):
        pb = float(p[b])
        new = dp * (1.0 - pb)
        if inT[b]:
            new[1:, 1:] += dp[:-1, :-1] * pb
        else:
            new[1:, :] += dp[:-1, :] * pb
        dp = new
    row = dp[N_DRAW]
    Z = row.sum()
    if Z <= 0:
        return 0.0
    return float(sum(PRIZE.get(m, 0) * row[m] for m in range(N_DRAW + 1)) / Z)


def largest_remainder(probs, total):
    if not probs:
        return []
    raw = [pr * total for pr in probs]
    alloc = [int(floor(a)) for a in raw]
    rem = total - sum(alloc)
    order = sorted(range(len(raw)), key=lambda i: -(raw[i] - alloc[i]))
    for i in order[:rem]:
        alloc[i] += 1
    return alloc


def pool_enumeration_stats(K, c, ticket_price=2):
    """A2: exact reward stats over all C(K,12) tickets, given coverage c."""
    n_tickets = comb(K, N_DRAW)
    m_min = max(0, N_DRAW - (K - c))
    m_max = min(c, N_DRAW)
    hist, total = {}, 0
    for m in range(m_min, m_max + 1):
        cnt = comb(c, m) * comb(K - c, N_DRAW - m)
        if cnt:
            hist[m] = cnt
            total += cnt * PRIZE.get(m, 0)
    cost = n_tickets * ticket_price
    return {"K": K, "c": c, "n_tickets": n_tickets, "total_prize": total,
            "avg_prize": total / n_tickets if n_tickets else 0.0,
            "oracle_prize": max(PRIZE.get(m_min, 0), PRIZE.get(m_max, 0)),
            "cost": cost, "net": total - cost,
            "rtp": total / cost if cost else 0.0, "match_hist": hist}


def a1_enumeration_stats(shortlists, quota, drawn_set, ticket_price=2):
    """A1: exact reward stats over all prod_i C(s_i,q_i) quota-respecting tickets."""
    poly = [0] * (N_DRAW + 1)
    poly[0] = 1
    n_tickets = 1
    M_min = 0
    M_max = 0
    coverage = []
    for i in range(N_BUCKETS):
        s = len(shortlists[i])
        q = int(quota[i])
        c = len(drawn_set & set(shortlists[i]))
        coverage.append(c)
        n_tickets *= comb(s, q)
        lo = max(0, q - (s - c))
        hi = min(c, q)
        M_min += lo
        M_max += hi
        bucket = [0] * (N_DRAW + 1)
        for k in range(lo, hi + 1):
            bucket[k] = comb(c, k) * comb(s - c, q - k)
        new = [0] * (N_DRAW + 1)
        for a in range(N_DRAW + 1):
            if poly[a]:
                for b in range(N_DRAW + 1 - a):
                    if bucket[b]:
                        new[a + b] += poly[a] * bucket[b]
        poly = new
    total = sum(poly[M] * PRIZE.get(M, 0) for M in range(N_DRAW + 1))
    cost = n_tickets * ticket_price
    return {"n_tickets": n_tickets, "total_prize": total,
            "avg_prize": total / n_tickets if n_tickets else 0.0,
            "oracle_prize": max(PRIZE.get(M_min, 0), PRIZE.get(M_max, 0)),
            "cost": cost, "net": total - cost,
            "rtp": total / cost if cost else 0.0,
            "match_hist": {M: poly[M] for M in range(N_DRAW + 1) if poly[M]},
            "coverage_per_bucket": coverage}


class BucketTransitionLearner:
    def __init__(self, save_path=None, K=19, n_quota=3, support=0.80,
                 smoothing_alpha=20.0, ridge=1.0, enumeration_mode="A2",
                 topN_rescore=300, max_overlap=10):
        self.save_path = Path(save_path) if save_path else DEFAULT_PATH
        self.K = max(N_DRAW, min(N_BALLS, int(K)))
        self.n_quota = max(1, int(n_quota))
        self.support = float(support)
        self.alpha = float(smoothing_alpha)
        self.ridge = float(ridge)
        self.mode = enumeration_mode
        self.topN = int(topN_rescore)
        self.max_overlap = int(max_overlap)
        self.state = self._load_state()
        self._bt_cache = None
        self._bt_at = -1
        self.last_diagnostics = {}
        self.skipped_sessions = 0

    def _empty_state(self):
        return {"version": 1, "transition_counts": {}, "key_totals": {},
                "pair_wins": np.zeros((N_BALLS, N_BALLS), dtype=np.int64),
                "combo_sessions": {}, "sessions_seen": 0}

    def _load_state(self):
        if self.save_path.exists():
            try:
                with open(self.save_path, "rb") as f:
                    st = pickle.load(f)
                if "pair_wins" not in st:
                    st["pair_wins"] = np.zeros((N_BALLS, N_BALLS), dtype=np.int64)
                return st
            except Exception as e:
                logger.error("Arm A load failed: %s - starting fresh", e)
        return self._empty_state()

    def _save_state(self):
        try:
            self.save_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.save_path, "wb") as f:
                pickle.dump(self.state, f)
        except Exception as e:
            logger.error("Arm A save failed: %s", e)

    def layer1_distribution(self, x):
        key = tuple(int(v) for v in x)
        movers = enumerate_movers(key)
        p0 = null_probs(key)
        counts = self.state["transition_counts"].get(key, {})
        total = self.state["key_totals"].get(key, 0)
        probs = np.array([(counts.get(m, 0) + self.alpha * p0[j]) / (total + self.alpha)
                          for j, m in enumerate(movers)])
        s = probs.sum()
        if s > 0:
            probs = probs / s
        return movers, probs, np.argsort(-probs), total

    def support_set(self, x):
        movers, probs, order, total = self.layer1_distribution(x)
        sup, cum = [], 0.0
        for idx in order:
            sup.append((movers[idx], float(probs[idx])))
            cum += probs[idx]
            if cum >= self.support:
                break
        if not sup:
            sup = [(fallback_mover(x), 1.0)]
        return sup, total

    def fit_bt(self):
        if self._bt_cache is not None and self._bt_at == self.state["sessions_seen"]:
            return self._bt_cache
        W = self.state["pair_wins"].astype(float)
        s0 = self._bt_cache if self._bt_cache is not None else np.zeros(N_BALLS)
        try:
            from scipy.optimize import minimize
            from scipy.special import expit
            tot = W + W.T

            def negll(s):
                diff = s[:, None] - s[None, :]
                P = expit(diff)
                val = np.sum(W * (-np.logaddexp(0, -diff))) - self.ridge * np.sum(s * s)
                grad = W.sum(axis=1) - (tot * P).sum(axis=1) - 2 * self.ridge * s
                return -val, -grad

            res = minimize(negll, s0, jac=True, method="L-BFGS-B",
                           options={"maxiter": 100, "ftol": 1e-8})
            s = res.x
        except Exception as e:
            logger.warning("BT fit fallback (%s)", e)
            s = np.log((W.sum(axis=1) + 1.0) / (W.sum(axis=0) + 1.0))
        s = s - s.mean()
        self._bt_cache = s
        self._bt_at = self.state["sessions_seen"]
        return s

    def quota_probs(self, x, m, scores, buckets):
        p = np.zeros(N_BALLS)
        for i in range(N_BUCKETS):
            members = buckets[i]
            if not members or m[i] <= 0:
                continue
            if m[i] >= x[i]:
                p[members] = 1.0
                continue
            sv = scores[members]
            w = np.exp(sv - sv.max())
            p[members] = cap_redistribute(m[i] * w / w.sum(), m[i])
        return p

    def _stratified_k(self, x):
        """Per-bucket candidate counts: proportional to x_i, sum = K, 1 <= k_i <= x_i."""
        total_x = sum(x)
        if total_x <= 0:
            return [0] * N_BUCKETS
        K = min(self.K, total_x)
        raw = [K * xi / total_x for xi in x]
        k = [min(x[i], int(floor(raw[i]))) for i in range(N_BUCKETS)]
        for i in range(N_BUCKETS):
            if x[i] > 0 and k[i] == 0:
                k[i] = 1
        while sum(k) > K:
            cand = [i for i in range(N_BUCKETS) if k[i] > 1] or \
                   [i for i in range(N_BUCKETS) if k[i] > 0]
            if not cand:
                break
            k[max(cand, key=lambda j: k[j] - raw[j])] -= 1
        while sum(k) < K:
            cand = [i for i in range(N_BUCKETS) if k[i] < x[i]]
            if not cand:
                break
            k[max(cand, key=lambda j: raw[j] - k[j])] += 1
        return k

    def _stratified_pools(self, p, x, buckets):
        """IN = top k_i by p per bucket; MISS = bottom k_i by p per bucket."""
        k = self._stratified_k(x)
        in_pool, miss_pool = [], []
        for i in range(N_BUCKETS):
            ki = k[i]
            if ki <= 0:
                continue
            members = sorted(buckets[i], key=lambda b: -p[b])
            in_pool.extend(members[:ki])
            miss_pool.extend(members[-ki:])
        return in_pool, miss_pool, k

    def _candidates(self, p, x, m, buckets, side):
        """Return (tickets, balls, rank_p).

        tickets : explicit list of 12-tuples (A1), else None
        balls   : (n,12) int array of candidates (A2/A3), else None
        rank_p  : per-ball direction for the cheap pre-rank
        """
        rank_p = p if side == "IN" else (1.0 - p)
        quota = list(m) if side == "IN" else [x[i] - m[i] for i in range(N_BUCKETS)]

        if self.mode == "A1":
            # quota-respecting; MISS quota = x - m makes MISS the exact
            # complement of IN (paired design, kept for sweep comparability)
            sl = self._a1_shortlists(x, quota, rank_p, buckets)
            per_bucket = [list(combinations(sl[i], quota[i])) for i in range(N_BUCKETS)]
            tickets = [tuple(sorted(sum(cb, ()))) for cb in product(*per_bucket)]
            tickets = [t for t in tickets if len(t) == N_DRAW]
            return tickets, None, rank_p

        if self.mode == "A3":
            # stratified per-bucket pools; NO per-bucket quota on the final
            # ticket, so MISS is not forced to be IN's complement
            in_pool, miss_pool, _ = self._stratified_pools(p, x, buckets)
            pool = list(dict.fromkeys(in_pool if side == "IN" else miss_pool))
            if len(pool) < N_DRAW:
                return [], None, rank_p
            pool_arr = np.asarray(pool, dtype=np.int64)
            balls = pool_arr[combo_positions(len(pool), N_DRAW)]
            return None, balls, rank_p

        # A2 (default): global top-K pool, free 12-from-K
        pool = np.argsort(-rank_p)[:self.K]
        if len(pool) < N_DRAW:
            return [], None, rank_p
        balls = pool[combo_positions(len(pool), N_DRAW)]
        return None, balls, rank_p


    def _a1_shortlists(self, x, quota, rank_p, buckets):
        need = list(quota)
        extra = max(0, self.K - sum(need))
        caps = [x[i] - quota[i] for i in range(N_BUCKETS)]
        order = np.argsort(-np.array(caps))
        j = 0
        while extra > 0 and j < 200:
            b = order[j % N_BUCKETS]
            if need[b] < x[b]:
                need[b] += 1
                extra -= 1
            j += 1
        return [sorted(buckets[b], key=lambda ball: -rank_p[ball])[:need[b]]
                for b in range(N_BUCKETS)]

    def _score_and_select(self, tickets, balls, rank_p, p, k):
        eps = 1e-6
        lo = np.clip(rank_p, eps, 1 - eps)
        logit = np.log(lo) - np.log(1 - lo)

        if balls is not None:
            n = balls.shape[0]
            if n == 0:
                return []
            C = np.zeros((n, N_BALLS), dtype=np.int8)
            C[np.arange(n)[:, None], balls] = 1
            cheap = C @ logit
            order = np.argsort(-cheap)
            get = lambda i: tuple(sorted(balls[i].tolist()))
        else:
            if not tickets:
                return []
            arr = np.zeros((len(tickets), N_BALLS), dtype=np.int8)
            for r, t in enumerate(tickets):
                arr[r, list(t)] = 1
            cheap = arr @ logit
            order = np.argsort(-cheap)
            get = lambda i: tickets[i]

        # walk cheap ranking, keep only diverse candidates
        pool, sets = [], []
        budget = max(4 * k, self.topN // 4)
        for i in order[:min(len(order), 4000)]:
            t = get(i)
            st = set(t)
            if all(len(st & s) <= self.max_overlap for s in sets):
                pool.append(t); sets.append(st)
                if len(pool) >= budget:
                    break
        if not pool:
            return []
        if len(pool) < k:
            self.diversity_fallbacks = getattr(self, "diversity_fallbacks", 0) + 1
            for i in order[:self.topN]:
                t = get(i)
                if t not in pool:
                    pool.append(t)
                if len(pool) >= k:
                    break

        scored = sorted(((expected_prize(t, p), t) for t in pool), key=lambda z: -z[0])
        return [t for _, t in scored[:k]]

    def _score_and_select_1(self, tickets, balls, rank_p, p, k):
        eps = 1e-6
        lo = np.clip(rank_p, eps, 1 - eps)
        logit = np.log(lo) - np.log(1 - lo)
        if balls is not None:
            n = balls.shape[0]
            if n == 0:
                return []
            C = np.zeros((n, N_BALLS), dtype=np.int8)
            C[np.arange(n)[:, None], balls] = 1
            top = np.argsort(-(C @ logit))[:self.topN]
            cand = [tuple(sorted(balls[i].tolist())) for i in top]
        else:
            if not tickets:
                return []
            arr = np.zeros((len(tickets), N_BALLS), dtype=np.int8)
            for r, t in enumerate(tickets):
                arr[r, list(t)] = 1
            top = np.argsort(-(arr @ logit))[:self.topN]
            cand = [tickets[i] for i in top]
        scored = sorted(((expected_prize(t, p), t) for t in cand), key=lambda z: -z[0])
        chosen = []
        for _, t in scored:
            if all(len(set(t) & set(c)) <= self.max_overlap for c in chosen):
                chosen.append(t)
                if len(chosen) >= k:
                    break
        if len(chosen) < k:
            for _, t in scored:
                if t not in chosen:
                    chosen.append(t)
                if len(chosen) >= k:
                    break
        return chosen[:k]

    def build_tickets(self, p, x, m, buckets, k, side):
        if k <= 0:
            return []
        tickets, balls, rank_p = self._candidates(p, x, m, buckets, side)
        return self._score_and_select(tickets, balls, rank_p, p, k)

    @staticmethod
    def _buckets_from(pre):
        buckets = [[] for _ in range(N_BUCKETS)]
        for b in range(N_BALLS):
            buckets[int(pre[b])].append(b)
        return buckets, [len(buckets[i]) for i in range(N_BUCKETS)]

    def generate_predictions(self, pre_test_counts, n_predictions=20):
        pre = np.clip(np.asarray(pre_test_counts, dtype=int), 0, 4)
        buckets, x = self._buckets_from(pre)
        n_in = n_predictions // 2
        n_miss = n_predictions - n_in
        scores = self.fit_bt()
        sup, key_total = self.support_set(x)
        work = sup[:self.n_quota]
        tot = sum(pr for _, pr in work) or 1.0
        work = [(m, pr / tot) for m, pr in work]
        alloc_in = largest_remainder([pr for _, pr in work], n_in)
        alloc_miss = largest_remainder([pr for _, pr in work], n_miss)
        in_t, miss_t = [], []
        for (m, _), ki, km in zip(work, alloc_in, alloc_miss):
            p = self.quota_probs(x, m, scores, buckets)
            in_t += self.build_tickets(p, x, m, buckets, ki, "IN")
            miss_t += self.build_tickets(p, x, m, buckets, km, "MISS")
        self.last_diagnostics = {"v4_key": tuple(x), "key_total": key_total,
                                 "support_size": len(sup), "n_quota_used": len(work),
                                 "primary_m": work[0][0] if work else None}
        def pad(side_list, target):
            while len(side_list) < target:
                side_list.append(sorted(np.random.choice(
                    N_BALLS, N_DRAW, replace=False).tolist()))
            return side_list[:target]

        in_t = pad(in_t, n_in)
        miss_t = pad(miss_t, n_miss)
        preds = [sorted(t) for t in in_t] + [sorted(t) for t in miss_t]
        return preds[:n_predictions]


    def update(self, merged_df):
        if merged_df is None or merged_df.empty:
            return
        W = self.state["pair_wins"]
        for _, row in merged_df.iterrows():
            pre = np.zeros(N_BALLS, dtype=int)
            for i in range(1, 5):
                col = f"pretest_{i}"
                if col in row:
                    pre += parse_binary_vector(row[col])
            pre = np.clip(pre, 0, 4)
            official = parse_binary_vector(row.get("binary"))
            if pre.sum() != 48 or official.sum() != N_DRAW:
                self.skipped_sessions += 1
                logger.warning("Arm A skipped malformed session (pre=%d, draw=%d)",
                               int(pre.sum()), int(official.sum()))
                continue
            buckets, x = self._buckets_from(pre)
            x = tuple(x)
            m_real = tuple(int(sum(official[b] for b in buckets[i])) for i in range(N_BUCKETS))
            tc = self.state["transition_counts"].setdefault(x, {})
            tc[m_real] = tc.get(m_real, 0) + 1
            self.state["key_totals"][x] = self.state["key_totals"].get(x, 0) + 1
            for i in range(N_BUCKETS):
                drawn = [b for b in buckets[i] if official[b]]
                notd = [b for b in buckets[i] if not official[b]]
                for a in drawn:
                    for b in notd:
                        W[a, b] += 1
            combo = f"{row.get('Drawing Machine', 'Unknown')}_{row.get('Ball Set', '0')}"
            self.state["combo_sessions"][combo] = self.state["combo_sessions"].get(combo, 0) + 1
            self.state["sessions_seen"] += 1

        if self.state["sessions_seen"] % 200 == 0:
            self._save_state()

    def diagnose(self, pre_test_counts, official_draw):
        pre = np.clip(np.asarray(pre_test_counts, dtype=int), 0, 4)
        buckets, x = self._buckets_from(pre)
        official = np.asarray(official_draw, dtype=int)
        drawn = set(np.where(official == 1)[0].tolist())
        m_real = tuple(int(sum(official[b] for b in buckets[i])) for i in range(N_BUCKETS))
        movers, probs, order, _ = self.layer1_distribution(x)
        rank = next((r for r, idx in enumerate(order) if movers[idx] == m_real), None)
        sup, _ = self.support_set(x)
        scores = self.fit_bt()
        p = self.quota_probs(x, sup[0][0], scores, buckets)

        if self.mode == "A3":
            ip, mp, _ = self._stratified_pools(p, x, buckets)
            pool_in, pool_miss = set(ip), set(mp)
        else:
            pool_in = set(np.argsort(-p)[:self.K].tolist())
            pool_miss = set(np.argsort(p)[:self.K].tolist())

        c_in = len(drawn & pool_in)
        c_miss = len(drawn & pool_miss)
        return {"support_size": len(sup), "realized_m_rank": rank,
                "realized_m_in_support": m_real in [m for m, _ in sup],
                "in_pool_c": c_in, "miss_pool_c": c_miss,
                "in_pool_perfect": c_in == N_DRAW,
                "miss_pool_perfect": c_miss == self.K - N_DRAW}

    def _diag_pools(self, pre_test_counts, official_draw, a1):
        pre = np.clip(np.asarray(pre_test_counts, dtype=int), 0, 4)
        buckets, x = self._buckets_from(pre)
        official = np.asarray(official_draw, dtype=int)
        drawn = set(np.where(official == 1)[0].tolist())
        scores = self.fit_bt()
        sup, _ = self.support_set(x)
        out = []
        for m, pr in sup[:self.n_quota]:
            p = self.quota_probs(x, m, scores, buckets)
            if a1:
                q_miss = [x[i] - m[i] for i in range(N_BUCKETS)]
                sl_in = self._a1_shortlists(x, m, p, buckets)
                sl_miss = self._a1_shortlists(x, q_miss, 1 - p, buckets)
                si = a1_enumeration_stats(sl_in, m, drawn)
                sm = a1_enumeration_stats(sl_miss, q_miss, drawn)
            else:
                if self.mode == "A3":
                    ip, mp, _ = self._stratified_pools(p, x, buckets)
                    pi, pm = set(ip), set(mp)
                else:
                    pi = set(np.argsort(-p)[:self.K].tolist())
                    pm = set(np.argsort(p)[:self.K].tolist())
                si = pool_enumeration_stats(self.K, len(drawn & pi))
                sm = pool_enumeration_stats(self.K, len(drawn & pm))
            out.append({"m": m, "prob": pr, "in": si, "miss": sm})
        return {"pools": out}

    def enumeration_diagnostic(self, pre_test_counts, official_draw):
        return self._diag_pools(pre_test_counts, official_draw, a1=False)

    def a1_enumeration_diagnostic(self, pre_test_counts, official_draw):
        return self._diag_pools(pre_test_counts, official_draw, a1=True)

    def combo_power_report(self, min_sessions=250):
        return [{"combo": c, "sessions": n, "powered": n >= min_sessions}
                for c, n in sorted(self.state["combo_sessions"].items(), key=lambda z: -z[1])]
