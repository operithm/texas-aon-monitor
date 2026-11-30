# Testing for Exploitable Structure in a 12-of-24 Lottery
## A Causal, Simulation-Calibrated Measurement Framework and Six Null Results

**Author:** Oliver Chen
**Dataset:** Texas Lottery "All or Nothing", 17,397 sessions (86,985 draws)
**Sessions:** four per day (morning, day, evening, night)

---

## Abstract

We built a causal prediction framework for a 12-of-24 lottery and tested six
hypotheses about exploitable structure: learnable bucket-quota transitions,
probability-concentrating candidate pools, persistent per-ball bias, zero-mean
periodicity, arrival-interval variance, and out-of-sample predictive skill.
All six returned null.

The contribution is the **effect-size bounds** and the **instrument validation**.
Persistent per-ball bias is bounded at 1.7 percentage points per ball set and
0.6 points game-wide, against a break-even requirement of about 4.0 points.
Integrated temporal autocorrelation is bounded below 0.006. Two apparent
discoveries — a profit of 122,582 USD and a prize-tier excess at z = +4.26 — were
shown to be artifacts of rare-event variance and within-session ticket
clustering, caught by proper scoring rules and clustered resampling rather than
by reward metrics.

---

## 1. Introduction

### 1.1 The game

Twenty-four labelled balls; each draw selects twelve. Four pre-test draws of
twelve precede each official draw. A ticket costs 2 USD and selects twelve balls.
Prizes depend only on the match count $m = |T \cap D|$:

| $m$ | prize (USD) |
|---|---|
| 0 or 12 | 250,000 |
| 1 or 11 | 500 |
| 2 or 10 | 50 |
| 3 or 9 | 10 |
| 4 or 8 | 2 |
| 5, 6, 7 | 0 |

The table is symmetric, $\mathrm{prize}(m) = \mathrm{prize}(12-m)$, so a ticket
and its complement have **identical** expected prize.

### 1.2 Hypotheses

- **H1** Bucket-occupancy transitions (4th to 5th draw) carry learnable structure.
- **H2** A learned ranking concentrates probability into a small candidate pool.
- **H3** Some window length exists where the 24-ball incidence distribution is
  stable *and* non-null (persistent per-ball bias).
- **H4** Arrival sequences exhibit zero-mean periodicity.
- **H5** Arrival *intervals* exhibit non-memoryless variance.
- **H6** Any of the above yields out-of-sample predictive skill.

---

## 2. The null model

### 2.1 Match distribution

$$
P(M = m) = \frac{\binom{12}{m}\binom{12}{12-m}}{\binom{24}{12}}, \qquad \binom{24}{12} = 2\,704\,156
$$

### 2.2 Expected value and break-even

$$
\mathbb{E}[\mathrm{prize}] = \frac{2(1 \cdot 250000 + 144 \cdot 500 + 4356 \cdot 50 + 48400 \cdot 10 + 245025 \cdot 2)}{2\,704\,156}
$$

$$
\mathbb{E}[\mathrm{prize}] = \frac{3\,027\,700}{2\,704\,156} = 1.11965 \ \mathrm{USD}
$$

Return to player per 2 USD ticket:

$$
\mathrm{RTP}_0 = \frac{1.11965}{2} = 0.55982
$$

The jackpot tier contributes $2 \cdot 250000 / 2704156 = 0.18490$ USD of that
1.11965 — **16.5 percent of total return from an event of probability
7.4e-7 per ticket.** This dominates variance and causes the first false positive
(Section 8.1).

Conditional on zero jackpots:

$$
\mathrm{RTP}_{0 \mid \mathrm{no\ jackpot}} = \frac{1.11965 - 0.18490}{2} = 0.46737
$$

This is the correct baseline for any run with no jackpot.

### 2.3 Break-even edge

If the twelve selected balls each have draw probability $p$ and the rest $1-p$,
solving $\mathbb{E}[\mathrm{prize}] = 2$ numerically gives

$$
p^{*} \approx 0.54
$$

**A four-percentage-point per-ball edge is required for break-even.** Every bound
below is compared against that threshold.

---

## 3. Data and pipeline

### 3.1 Structure

```
17,397 sessions x 5 draws = 86,985 draws
```

Session identity is `date | period | machine | ball_set`. Including the period is
essential: with four draws per day, omitting it silently merges distinct sessions.

### 3.2 Bucket occupancy and the conservation law

Let $x_i$ count balls appearing in exactly $i$ of the four pre-tests:

$$
\sum_{i=0}^{4} x_i = 24, \qquad \sum_{i=0}^{4} i \, x_i = 48
$$

Let $m_i$ count balls from bucket $i$ appearing in the official draw, with
$\sum_i m_i = 12$ and $0 \le m_i \le x_i$. A drawn ball moves from count $i$ to
$i+1$; an undrawn ball stays. Post-draw occupancy satisfies

$$
v_{5,i} = (x_i - m_i) + m_{i-1}, \qquad m_{-1} = 0, \qquad v_{5,5} = m_4
$$

$$
\sum_i v_{5,i} = 24, \qquad \sum_i i \, v_{5,i} = 60
$$

Since $x$ is observed before the draw and $v_5$ is a bijection of $m$ given $x$,
predicting $m$ is equivalent to predicting $v_5$.

### 3.3 Hardware

Machine and ball-set labels appear in the **pre-test** files, not the
winning-number files. After recovery and normalisation (`86.0` to `86`,
`0.0` to `Unknown`):

```
307 machine x ball-set combinations, max 240 sessions
 76 ball sets (>= 100 official draws), lengths 129-364
  1 "Unknown" bucket = 873 sessions (unresolved hardware)
```

The `Unknown` bucket is not a physical ball set and is excluded from per-set
inference.

### 3.4 Causality discipline

Prediction uses only past state; update follows prediction, one session at a time
in chronological order. Arm C makes the session ledger the sole source of truth,
with learned state as a rebuildable cache carrying a watermark (Section 5.4).
This eliminated a real desync bug that would have produced silent look-ahead
leakage (Section 8.6).

---

## 4. Arm A — pooled architecture

### 4.1 Layer 1: exact-key transition table

Feasible mover vectors given $x$ are enumerated (typically about 375). The fair
null is multivariate hypergeometric:

$$
P_0(m \mid x) = \frac{\prod_{i=0}^{4} \binom{x_i}{m_i}}{\binom{24}{12}}
$$

Counts are Dirichlet-smoothed toward that null:

$$
\hat{P}(m \mid x) = \frac{c(m,x) + \alpha \, P_0(m \mid x)}{N(x) + \alpha}
$$

The support set $S$ is the smallest prefix of the descending-probability ordering
whose cumulative mass reaches 0.80 — a highest-probability-density set.

Sharpness and coverage:

$$
\mathrm{sharp} = \frac{|S_{\mathrm{model}}|}{|S_{\mathrm{null}}|}
$$

Coverage is the realised frequency of $m_{\mathrm{real}} \in S$. A model has
learned something only if coverage is near 0.80 **while** sharpness is below 1.
Coverage alone is trivially satisfied by the null.

### 4.2 Layer 2: Bradley-Terry ranking

Within a bucket and session, a drawn ball $a$ beats an undrawn ball $b$:

$$
P(a \succ b) = \sigma(s_a - s_b), \qquad \sigma(u) = \frac{1}{1 + e^{-u}}
$$

Ridge-regularised log-likelihood with win matrix $W$:

$$
L(s) = \sum_{a,b} W_{ab} \log \sigma(s_a - s_b) - \lambda \|s\|^2
$$

$$
\frac{\partial L}{\partial s_k} = \sum_b W_{kb} - \sum_b (W_{kb} + W_{bk}) \, \sigma(s_k - s_b) - 2 \lambda s_k
$$

Probabilities respect the bucket quota via a quota-preserving softmax:

$$
p_b = m_i \cdot \frac{\exp(s_b)}{\sum_{c \in B_i} \exp(s_c)}, \qquad b \in B_i
$$

capped at 1 with excess redistributed so that $\sum_{b \in B_i} p_b = m_i$.

### 4.3 Layer 3: enumeration and expected prize

| mode | pool | final-ticket constraint |
|---|---|---|
| A1 | per-bucket, sized by quota | exactly $m_i$ (IN) or $x_i - m_i$ (MISS) |
| A2 | global top-$K$ / bottom-$K$ | free 12 from pool |
| A3 | stratified: top $k_i$ / bottom $k_i$ per bucket | free 12 from pool |

Stratification uses $k_i \propto x_i$ with $\sum_i k_i = K$ and $k_i \ge 1$.
Global ranking can starve a bucket: with $x = (1,7,9,5,2)$, $m = (0,3,5,3,1)$ and
uniform scores, global top-18 admits **zero** bucket-0 balls to the IN pool and
zero bucket-3 balls to the MISS pool. Stratification gives $k = (1,5,7,4,1)$.

#### Conditional-Bernoulli expected prize

Given per-ball probabilities $p_b$, a draw $Y$ has weight

$$
w(Y) = \prod_b p_b^{\,y_b} (1 - p_b)^{1 - y_b}
$$

conditioned on $|Y| = 12$. The match distribution for ticket $T$ comes from a
bivariate generating function:

$$
F(u,z) = \prod_{b=1}^{24} \left[ (1 - p_b) + p_b \, u \, z^{\mathbf{1}[b \in T]} \right]
$$

$$
\mathbb{E}[\mathrm{prize}(T)] = \frac{\sum_m \mathrm{prize}(m) \, [u^{12} z^{m}] F}{\sum_m [u^{12} z^{m}] F}
$$

A dynamic program over states (drawn, matched) extracts these coefficients in
about $24 \cdot 13^2 = 4056$ operations instead of enumerating 2.7M draws.
**No knowledge of the actual draw is used** — this is a forecast under the model.

#### Closed form over a full enumeration (A2)

For a $K$-pool with coverage $c = |D \cap \mathrm{pool}|$:

$$
N(m) = \binom{c}{m} \binom{K-c}{12-m}
$$

Total and average prize over all $\binom{K}{12}$ tickets follow immediately.
Jackpot-capable conditions:

$$
c_{\mathrm{IN}} = 12, \qquad c_{\mathrm{MISS}} = K - 12
$$

the latter because $12 + K - 24 \le c \le 12$ forces equality. Both have null
probability $\binom{K}{12} / \binom{24}{12}$.

#### Closed form over a quota-respecting enumeration (A1)

With shortlist sizes $s_i$, quotas $q_i$, coverages $c_i$:

$$
P(z) = \prod_{i=0}^{4} \left[ \sum_k \binom{c_i}{k} \binom{s_i - c_i}{q_i - k} z^k \right]
$$

$$
N_{\mathrm{tickets}} = \prod_i \binom{s_i}{q_i} = P(1)
$$

$$
\mathrm{total\ prize} = \sum_M [z^M] P \cdot \mathrm{prize}(M)
$$

Feasible bounds:

$$
M_{\min} = \sum_i \max(0, \, q_i - (s_i - c_i)), \qquad M_{\max} = \sum_i \min(c_i, q_i)
$$

Since the prize table is U-shaped, the oracle best is
$\max(\mathrm{prize}(M_{\min}), \mathrm{prize}(M_{\max}))$.

### 4.4 Ticket allocation

The top `n_quota` hypotheses are renormalised and tickets allocated by Hamilton's
largest-remainder method. With `n_quota = 2` under near-null:

$$
P(m_1) \approx 0.0414, \qquad P(m_2) \approx 0.0249
$$

Retained mass is 6.6 percent. Tickets are conditioned on a hypothesis set carrying
6.6 percent of posterior mass, renormalised as if certain (Section 9.2).

### 4.5 Diversity and the overlap-correlation identity

For two 12-ball tickets with overlap $j = |T_1 \cap T_2|$, under the null:

$$
\mathrm{Cov}(M_1, M_2) = \frac{6(j-6)}{23}, \qquad \mathrm{Var}(M) = \frac{36}{23}
$$

$$
\mathrm{Corr}(M_1, M_2) = \frac{j-6}{6}
$$

An overlap cap is a **direct correlation ceiling**: $j \le 10$ gives
$\rho \le 0.667$; $j \le 8$ gives $\rho \le 0.333$. Portfolio variance:

$$
\mathrm{Var}\left( \sum M \right) = k \sigma^2 \left[ 1 + (k-1) \bar{\rho} \right]
$$

**Feasibility floor.** Writing each ticket as pool minus $S$ with $|S| = K-12$:

$$
|T_1 \cap T_2| = (2K - 24) + |S_1 \cap S_2|
$$

At $K = 18$, a cap of 6 requires disjoint 6-subsets of an 18-set — at most 3
tickets. A cap of 8 permits up to $\binom{18}{3} / \binom{6}{3} = 40$. Caps below
the floor silently trigger a fallback that disables diversity (Section 8.7).

---

## 5. Arm C — ball-set-only temporal architecture

### 5.1 Motivation and pooling

Collapsing machine x ball-set to ball-set alone was intended to raise per-group
sample size. Measured reality: **76 sets, 129-364 official draws each**, not the
30 x 580 assumed. This materially limits power (Section 9.1).

### 5.2 Arrival process

For ball set $s$, ball $b$, official appearance index $t$:

$$
y_{s,b,t} \in \{0,1\}, \qquad H_0 : \ y \sim \mathrm{iid\ Bernoulli}(0.5)
$$

Only official draws are used, by design: pre-tests are a different operational
process, and interleaving them could destroy the temporal pattern under test.

### 5.3 Temporal models

**Order-1 Markov.** $p_{11} = P(y_t = 1 \mid y_{t-1} = 1)$ and
$p_{01} = P(y_t = 1 \mid y_{t-1} = 0)$. Persistence
$\Delta = p_{11} - p_{01}$ equals the lag-1 autocorrelation: positive is bursty,
negative regular.

**Gap hazard.** With $g$ consecutive absences:

$$
h(g) = P(\mathrm{appear\ next} \mid g \ \mathrm{absences})
$$

Under the memoryless null $h(g)$ is constant. A mixture of geometric arrival
processes gives a posterior-weighted hazard:

$$
h(g) = \sum_j w_j(g) \, q_j
$$

Both are shrunk toward pooled priors, then blended in logit space:

$$
\mathrm{score}_b = w_r \, \mathrm{logit}(p^{\mathrm{rate}}_b) + w_m \, \mathrm{logit}(p^{\mathrm{markov}}_b) + w_g \, \mathrm{logit}(p^{\mathrm{gap}}_b)
$$

Marginals are normalised to the draw size by solving for $t$ with

$$
\sum_b \sigma(\mathrm{score}_b + t) = 12
$$

then rescaled within each bucket to the Layer-1 quota.

### 5.4 Ledger and derived state

```
ledger.sqlite   append-only, UNIQUE(session_key), source of truth
state.pkl       derived cache + ledger_rows watermark
universe/       exact bitmap + repeat counts
```

On startup, if `state.ledger_rows != ledger.count()`, state is rebuilt by replay.
This makes the pipeline crash-safe and exactly-once.

### 5.5 Draw universe

A 12-subset is ranked by the combinatorial number system:

$$
\mathrm{rank}(c_1 < \dots < c_{12}) = \sum_{i=1}^{12} \binom{c_i}{i}
$$

indexing an exact bitmap of $\binom{24}{12}$ bits (338 KB) plus a `uint16` count
array (5.4 MB). A Bloom filter was rejected: at 1 percent FPR it needs 102 KB,
introduces false positives, and loses counts.

**The universe is a diagnostic, not a filter.** With 86,985 historical draws,
expected distinct is about 85,586, giving coverage

$$
\frac{85\,586}{2\,704\,156} = 0.03165
$$

Restricting candidates to previously-seen draws would exclude the true draw about
96.8 percent of the time under the null. Its legitimate use is the birthday
repeat test:

$$
\mathbb{E}[\mathrm{repeat\ pairs}] = \frac{\binom{86985}{2}}{\binom{24}{12}} \approx 1399, \qquad \mathrm{SD} \approx 37
$$

---

## 6. Statistical instruments

### 6.1 Dispersion scaling (H3)

For window length $W$ and per-ball frequency $f_b = c_b / W$:

$$
D(W) = \frac{1}{24} \sum_b (f_b - 0.5)^2
$$

Under the null $\mathbb{E}[D(W)] = 0.25 / W$, so $D(W) \cdot W = 0.25$, flat in
$W$. With persistent per-ball bias of RMS $\tau$:

$$
D(W) \cdot W \ \longrightarrow \ 0.25 + \tau^2 W
$$

**A rising curve is the signature of persistent structure.** Short-range
clustering raises the level but stays flat at $0.25 S$, where
$S = 1 + 2 \sum_k \rho_k$. Generally:

$$
\mathrm{Var}(C_W) = W p (1-p) \left[ 1 + 2 \sum_{k=1}^{W-1} \left( 1 - \frac{k}{W} \right) \rho_k \right]
$$

Companion statistic: correlation between frequency vectors of **disjoint**
windows (overlap would induce spurious correlation).

### 6.2 Spectral test (H4)

Centered periodogram of each ball's binary sequence; ordinates normalised by their
mean; averaged across the 24 balls for a shared-cycle statistic, and maximised
over balls for an individual-cycle statistic. This detects periodicity with
**zero mean bias** — the pattern `11001100...` has $p = 0.5$ exactly and
$\tau = 0$, so dispersion scaling cannot see it.

### 6.3 Gap statistics (H5)

Inter-arrival gaps $G$ under the null are Geometric(0.5) with
$\mathbb{E}[G] = 2$ and $\mathrm{Var}(G) = 2$. The dispersion index

$$
\mathrm{DI} = \frac{\mathrm{Var}(G)}{\mathbb{E}[G]} = 1
$$

is the direct formalisation of arrival interval variance: above 1 bursty, below 1
regular. A discrete KS distance against $F(g) = 1 - 0.5^{g}$ is computed at
**distinct** values, comparing both right and left limits (Section 8.5).

Link to autocorrelation:

$$
\frac{\mathrm{Var}(C_W)}{\mathbb{E}[C_W]} \ \longrightarrow \ \frac{\mathrm{DI}}{\mathbb{E}[G]}
$$

$$
S = 1 + 2 \sum_{k \ge 1} \rho_k = \frac{2 \, \mathrm{DI}}{\mathbb{E}[G]}
$$

For a Markov process:

$$
\sum_k \rho_k = \frac{\Delta}{1 - \Delta}
$$

### 6.4 Prequential proper scoring (H6)

Before each update, log-loss and Brier are recorded for all 24 ball outcomes
against the iid null:

$$
\Delta_{\mathrm{LL}} = \frac{1}{24 N} \sum_{t,b} \left[ \ell(p_{t,b}, y_{t,b}) - \ell(0.5, y_{t,b}) \right]
$$

Negative means the model beats iid. For small deviations with no true signal:

$$
\Delta_{\mathrm{LL}} \approx 2 \, \mathbb{E}\left[ (p - 0.5)^2 \right]
$$

so the penalty **quantifies the magnitude of noise-fitting**.

### 6.5 Calibration by simulation

Every statistic is calibrated by simulating full 12-of-24 draws with matched
sequence lengths, preserving the within-draw sum constraint and cross-ball
dependence. Analytic references were wrong for max-statistics (Section 8.8).
Look-elsewhere is handled by comparing the observed maximum z across the scanned
grid to the null distribution of that maximum.

Rare tiers use an exact Poisson test; prize-tier counts use a **session-level**
bootstrap because tickets within a session are near-clones.

---

## 7. Results

### 7.1 Layer 1 calibration sweep (H1)

A1, K=18, n_quota=2, topN=40, 17,397 sessions per run:

| alpha | coverage | mean support size | sharpness | RTP |
|---:|---:|---:|---:|---:|
| 20 | 66.39% | 40.38 | 0.775 | 0.4788 |
| 100 | 74.47% | 48.63 | 0.903 | 0.4698 |
| 300 | 78.34% | 52.95 | 0.966 | 0.4710 |
| 1000 | 80.03% | 54.66 | 0.991 | 0.4669 |
| 3000 | 80.29% | 55.05 | 0.997 | 0.4670 |

Coverage reaches 80 percent **only** as sharpness reaches 1.0. At alpha=3000 the
model needs 55.05 elements for 80.29 percent coverage; the fair null needs 55.2
for 80 percent. Removing 13.9 elements cost 13.6 percentage points of coverage —
exactly the ~1 percent marginal null probability near rank 45. 191 distinct keys,
mean 168.6 samples per key against ~375 feasible movers.

**H1 rejected.** Apparent sharpness at low alpha was overconfidence.

### 7.2 Pool concentration (H2)

| run | IN perfect-pool | MISS perfect-pool | null | mean c |
|---|---:|---:|---:|---:|
| A1 alpha=1000 | 0.7243% | 0.6840% | 0.6865% | 9.007 / 9.012 |
| A3 K=18 | 0.6955% | 0.7070% | 0.6865% | 9.002 / 8.999 |
| A3 K=20 | 4.6962% | 4.7307% | 4.6584% | 10.006 / 10.000 |

Mean coverage equals $K/2$ to three decimals. Jackpot-capable sessions after
correcting the union expectation (Section 8.4): A1 obs 32 / exp 30.4 (z = +0.29);
A3 K=18 obs 462 / exp 477.7 (z = -0.72); A3 K=20 obs 3003 / exp ~3053 (z = -0.90).

**H2 rejected.**

### 7.3 Architecture comparison: A1 vs A3

| metric | A1 (paired) | A3 (stratified) |
|---|---:|---:|
| exact-complement rate | 83.891% | 10.560% |
| SD of session net (USD) | 56.31 | 41.66 |
| distinct match counts / session | 4.64 | 4.78 |
| corr(IN, MISS) | -0.991 | -0.717 |
| RTP | 0.4669 | 0.4649 |

Stratification plus quota decoupling reduced redundancy by 92 percent and variance
by 26 percent, with RTP unchanged. **This is a risk-return trade, not an
improvement:** complement tickets have identical expected prize, so A1's
concentration is EV-optimal under a real edge. Under the null both are EV-equal.

### 7.4 Diversity cap

Tightening the cap from 10 to 8 with topN=40 *increased* variance (CI width
1.28 to 1.46). Diagnosis: the greedy diversity filter only saw the top 40
near-clone candidates, could not satisfy the cap, and fell back to no diversity.
Fixed by enforcing diversity while walking up to 4,000 cheap-ranked candidates,
then exact-scoring only the diverse survivors.

### 7.5 Arm C and the jackpot episode

| metric | value |
|---|---|
| prize (USD) | 818,462 |
| net (USD) | **+122,582** |
| RTP | 1.1762 |
| net/session | +7.05, 95% CI **[-49.52, +63.61]** |
| prequential log-loss/ball | model 0.69550, null 0.69315 |
| delta log-loss | **+0.00235** (worse than iid) |
| Brier/ball | 0.25117 vs 0.25000 |

Decomposition:

$$
818462 - 17397 \cdot 20 \cdot 0.93475 = 818462 - 325222 = 493240
$$

which is two jackpots of 250,000. Cross-check:

$$
\frac{2 \cdot 250000}{17397} = 28.74, \qquad 28.74 - 21.3 = 7.44
$$

against observed +7.05 per session. Under the null, expected jackpots per run is
0.257 and

$$
P(X \ge 2) = 1 - e^{-0.257}(1 + 0.257) = 0.028
$$

Across ~10 configurations, the probability of at least one such run is about
25 percent.

Meanwhile the prequential penalty implies

$$
\sqrt{0.00235 / 2} = 0.0343
$$

i.e. the model deviated from 0.5 by **3.4 points RMS of pure noise**, paying
exactly the predicted log-loss cost. **H6 rejected.**

### 7.6 Window structure (H3)

Per ball set, W in {10, ..., 180}, 70 sets:

| W | obs D·W | null | z |
|---:|---:|---:|---:|
| 10 | 0.2491 | 0.2500 | -0.55 |
| 20 | 0.2479 | 0.2499 | -0.90 |
| 40 | 0.2473 | 0.2498 | -0.70 |
| 60 | 0.2507 | 0.2500 | +0.15 |
| 120 | 0.2473 | 0.2506 | -0.43 |
| 180 | 0.2506 | 0.2497 | +0.05 |

Flat. Max-z +0.15, global p = 0.9950. Between-window correlation max-z +1.73,
p = 0.2985.

Pooled, 17,397 draws, W in {60, ..., 1920}: dispersion max-z +0.98, p = 0.6020;
correlation max-z +1.74, p = 0.1841.

**H3 rejected.**

### 7.7 Arrival structure (H4, H5)

Per ball set (76 sequences, 15,722 draws):

| statistic | obs | null | sd | z |
|---|---:|---:|---:|---:|
| spec-shared | 1.6066 | 1.6001 | 0.0135 | +0.48 |
| spec-ball | 8.2185 | 8.2637 | 0.1483 | -0.30 |
| gap-disp | 0.9882 | 0.9889 | 0.0047 | -0.15 |
| gap-ks | 0.0567 | 0.0565 | 0.0006 | +0.28 |

Family-wise max |z| = 0.48, p = 0.9851.

Pooled (17,397 draws):

| statistic | obs | null | sd | z |
|---|---:|---:|---:|---:|
| spec-shared | 1.7433 | 1.8828 | 0.1053 | -1.33 |
| spec-ball | 11.2821 | 11.3772 | 1.1701 | -0.08 |
| **gap-disp** | **1.0022** | **0.9996** | **0.0043** | **+0.59** |
| gap-ks | 0.0055 | 0.0058 | 0.0006 | -0.54 |

Family-wise max |z| = 1.33, p = 0.5025. **H4 and H5 rejected.**

The null for gap-disp moves from 0.9889 (per-set, n~207) to 0.9996 (pooled,
n=17397), confirming the ~1 percent deficit was finite-window truncation of long
gaps, not regularity.

### 7.8 Effect-size bounds

From dispersion scaling, taking 95 percent upper edges of $D(W) \cdot W = 0.25 + \tau^2 W$:

```
per-set, W=180:  upper 0.2800 -> tau = 0.0129  (1.3 points)
per-set, W=60 correlation:     tau = 0.0173  (1.7 points)
pooled,  W=960:  upper 0.2891 -> tau = 0.0064  (0.6 points)
```

From pooled gap dispersion:

$$
S = \frac{2 \cdot 1.0022}{2} = 1.0022
$$

$$
\sum_k \rho_k = 0.0011 \pm 0.0022 \quad \Rightarrow \quad \left| \sum_k \rho_k \right| < 0.006
$$

$$
\Delta < 0.006
$$

Against break-even: the bias bound is at most 1.7 points and the persistence bound
below 0.6 points, versus a required 4.0 points.

**Any persistent bias is bounded at roughly one-third of the exploitation
threshold; temporal persistence at roughly one-eighth.**

---

## 8. Instrument validation: eight caught errors

Every one of these would have produced a wrong conclusion.

### 8.1 Reward-only reporting
A profit of 122,582 USD and RTP 117.6 percent from two jackpots. Caught by tier
decomposition, the conditional-null baseline, and a proper scoring rule that
simultaneously showed negative skill.

### 8.2 Naive tier z-scores
`(obs - exp)/sqrt(exp)` assumes independent tickets. Twenty near-clones per session
inflate variance about 5x; a z = +4.26 excess became "inside" under a session-level
bootstrap.

### 8.3 Rare-tier bootstrap
With zero observed jackpots the bootstrap CI is [0,0] and can never cover the
expectation 0.3. Replaced by exact Poisson:

$$
P(X = 0 \mid \lambda = 0.3) = e^{-0.3} = 0.741
$$

### 8.4 Union expectation
`cap_exp` summed two marginal probabilities while the observed event was a union
of four. Corrected by including both pools and intersection terms:

$$
P(E_1 \cap E_4) = \frac{\binom{16}{8}}{\binom{24}{12}}
$$

At K=20 the spurious z = +14.44 and z = -4.19 became -0.72 and -0.90.

### 8.5 Discrete KS tie handling
Evaluating the empirical CDF at every sorted point, including within ties,
produced a constant artefact near $0.5 - 1/n$: obs 0.4889, null 0.4889,
**sd 0.0000**. A near-zero null SD is the diagnostic of a degenerate statistic.
Fixed by evaluating at distinct values with both limits; obs became 0.0567.

### 8.6 State / ledger desync
Model state was checkpointed every 200 sessions while predictions were written
only at the end. An interrupt would leave state trained on sessions absent from
the CSV; a restart would re-predict them with future information. Fixed by making
the ledger the source of truth with watermark replay.

### 8.7 Diversity fallback masking
A cap below the feasibility floor, or a candidate shortlist too small to satisfy
it, silently disabled diversity — so an experiment intended to measure tighter
diversity was measuring fallback behaviour.

### 8.8 Wrong analytic null references
Max-statistics do not have null near 1. Averaging 24 balls over ~114 frequencies
gives an expected max near 1.60; maximising over ~2,700 exponentials gives about
$\ln 2700 \approx 7.9$ (observed null 8.26). Simulation calibration was correct
where intuition was not.

**Also corrected:** an impossible MISS diagnostic (`c_miss == 0` when the
structural minimum is $K-12$); a Bradley-Terry gradient sign error; session keys
omitting the period; float ball-set labels fragmenting hardware groups; and a
CWD-relative path anchor that read stale data.

---

## 9. Power and limitations

### 9.1 Power

For a two-sided test at alpha 0.05 with 80 percent power:

$$
n = \frac{(z_{1-\alpha/2} + z_{0.8})^2 \, p(1-p)}{\delta^2} = \frac{7.84 \cdot 0.25}{0.04^2} = 1225
$$

With Bonferroni over 24 balls, about 2400; at 5 draws per session, 245-480 sessions.

- **Game-wide:** 17,397 observations per ball — fully powered. Rejected with a
  0.6-point bound.
- **Per ball set:** ~207 official draws. For a Markov difference with n~115 per
  state, SE = 0.066; across 24 x 70 = 1680 tests the critical z is about 4.03,
  requiring delta ~ 0.27. Individual-ball temporal effects are **not** detectable
  per set. The aggregate dispersion test still bounds tau.
- **Prequential:** ~3-point edges detectable, roughly 9x more sensitive than the
  per-set Markov test.

### 9.2 Limitations

1. **Quota truncation.** `n_quota=2` conditions on 6.6 percent of posterior mass.
   The principled fix is marginalisation:

$$
p_b = \mathbb{E}[m_i] \cdot \mathrm{softmax}(s_b), \qquad \mathbb{E}[m_i] = \sum_m \hat{P}(m \mid x) \, m_i
$$

   Not implemented.
2. **Hardware provenance.** Labels come from pre-test rows; whether the official
   draw used the same equipment is an assumption the data does not prove.
3. **Unknown bucket.** 873 sessions of unresolved hardware, excluded from per-set
   inference.
4. **Transience.** Non-stationary bias appearing for a few dozen draws is not
   excluded — but detecting a 4-point edge from ~20 observations is impossible in
   principle, so it is unexploitable regardless.
5. **Long windows per set.** With max 364 draws, W >= 240 is untestable per set;
   only the pooled sequence supports long-window tests.
6. **Selection objective.** Expected prize is maximised, not probability of
   session profit or a mean-variance criterion.

---

## 10. Conclusions

Six hypotheses, six nulls, with two independent quantitative bounds well below the
exploitation threshold. The game-wide hypothesis is fully powered and rejected;
the per-set hypothesis is bounded rather than merely untested.

The durable contribution is the instrument:

- causal ledger with replay, eliminating leakage;
- simulation calibration where analytic references fail;
- clustered resampling for dependent tickets;
- exact tests for rare events;
- proper scoring rules that detect noise-fitting while reward metrics show profit;
- effect-size bounds instead of bare non-rejection.

The sharpest transferable lesson: **at the moment the bankroll showed +122,582 USD,
the log-loss showed the model was worse than iid — and the log-loss was right.**

---

## 11. Reproducibility

```bash
python window_structure_test.py
python window_structure_test.py --pooled
python arrival_tests.py
python arrival_tests.py --pooled

python -m src.monitor_arm_a --once --no-download --mode A1 --K 18 --n-quota 2 --topN 40 --alpha 20   --tag a20
python -m src.monitor_arm_a --once --no-download --mode A1 --K 18 --n-quota 2 --topN 40 --alpha 100  --tag a100
python -m src.monitor_arm_a --once --no-download --mode A1 --K 18 --n-quota 2 --topN 40 --alpha 300  --tag a300
python -m src.monitor_arm_a --once --no-download --mode A1 --K 18 --n-quota 2 --topN 40 --alpha 1000 --tag a1000
python -m src.monitor_arm_a --once --no-download --mode A1 --K 18 --n-quota 2 --topN 40 --alpha 3000 --tag a3000

python report_arm_a_tags.py --K 18 --csv sweep.csv

caffeinate -i python -m src.monitor_arm_c --once --no-download --tag c1 --alpha-set 500
python report_arm_c.py --tag c1 --K 18
python check_sides.py a1000 a3k18
```

All randomness is seeded (`numpy.random.default_rng`, fixed seed per replicate).
Runs are checkpointed and resumable. On macOS use `caffeinate -i` for long runs.

## 12. Future work

The arrival-structure framework — dispersion scaling, spectral decomposition,
gap-hazard modelling, prequential proper scoring — is domain-agnostic. It
transfers to any setting where binary events arrive over time and the question is
whether the process is memoryless: request traffic, failure events, queue
arrivals, clinical episodes. Those domains have genuine non-stationarity, which is
precisely what this dataset lacked.

---

*No gambling edge was found. Expected return is 55.98 percent per ticket before
selection, and no strategy tested improved on it.*