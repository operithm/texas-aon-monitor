# texas-aon-monitor

A causal, simulation-calibrated measurement framework for testing whether
Texas Lottery "All or Nothing" draws contain exploitable structure.

**Headline result: no exploitable structure was found.** The value of this
repository is the instrument and the *quantitative bounds* it produces, not a
profitable predictor.

```
break-even per-ball edge required   ≈ 4.0 percentage points
largest persistent bias compatible
with 17,397 sessions of data        ≈ 1.7 points (per ball set)
                                      0.6 points (game-wide)
integrated temporal autocorrelation |Σ ρ_k| < 0.006
```

Six independent hypothesis tests, all null. See
[`SCIENTIFIC_REPORT.md`](SCIENTIFIC_REPORT.md) for methods, mathematics, and
effect-size bounds.

---

## What this project actually demonstrates

Two false positives were caught by the instrument that a reward-only pipeline
would have reported as discoveries:

| apparent finding | truth | caught by |
|---|---|---|
| `+$122,582` profit, RTP 117.6% | two jackpots (2.8% Poisson event), CI spans zero | tier decomposition + proper scoring rule |
| $10-tier excess, `z = +4.26` | within-session ticket clustering | session-level clustered bootstrap |

At the moment the bankroll showed +$122k, the prequential log-loss showed the
model was **worse than iid**. The log-loss was right.

---

## Architecture

```
data/raw/                      4 sessions/day: morning, day, evening, night
  ├── ledger.sqlite            append-only source of truth (Arm C)
  └── derived state            rebuildable cache, watermark-checked

Arm A  (pooled, hardware-agnostic)
  Layer 1  exact-key bucket transition table, Dirichlet-smoothed to fair null
  Layer 2  Bradley-Terry pairwise ranking, quota-preserving softmax
  Layer 3  enumeration (A1 quota-respecting / A2 global / A3 stratified)
           + exact expected-prize DP + diversity

Arm C  (ball-set-only, official-draw-only)
  Layer 1  inherited unchanged
  Layer 2  Markov order-1 + gap-hazard temporal arrival model
  Layer 3  inherited stratified pools

Diagnostics
  window_structure_test.py     dispersion scaling + between-window correlation
  arrival_tests.py             spectral periodogram + gap dispersion/KS
  report_arm_a_tags.py         multi-run comparison
  report_arm_c.py              prequential skill + per-set power
  check_sides.py               IN/MISS decorrelation
```

## Repository layout

```
src/
  analysis/
    bucket_transition_learner.py   Arm A: Layers 1-3, closed-form reward stats
    arm_c.py                       Arm C: ledger, universe, temporal models
  data/downloader.py               4-period CSV fetch -> data/raw/
  utils/
    vector_parser.py               draw string <-> 24-bit vector
    reward_calculator.py           prize table, 10 or 20 tickets
  monitor_arm_a.py                 Arm A runner
  monitor_arm_c.py                 Arm C runner
window_structure_test.py
arrival_tests.py
report_arm_a_tags.py
report_arm_c.py
check_sides.py
data/
  raw/                             downloaded CSVs
  processed/arm_a/<tag>/           predictions, diagnostics, state
  processed/arm_c/<tag>/           ledger, state, universe
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install numpy pandas scipy requests
```

Python 3.11+ (developed on 3.13, macOS / Apple Silicon).

## Quickstart

```bash
# 1. Fetch all four sessions per day into data/raw/
python -m src.monitor_arm_a --once --mode A1 --K 18 --n-quota 2 --topN 40

# 2. Arm A alpha sweep (Layer 1 calibration)
for a in 20 100 300 1000 3000; do
  python -m src.monitor_arm_a --once --no-download --mode A1 --K 18 \
      --n-quota 2 --topN 40 --alpha $a --tag a$a
done
python report_arm_a_tags.py --K 18 --csv sweep.csv

# 3. Arm C (temporal, ball-set-only)
caffeinate -i python -m src.monitor_arm_c --once --no-download --tag c1 --alpha-set 500
python report_arm_c.py --tag c1 --K 18

# 4. The decisive hypothesis tests
python window_structure_test.py
python window_structure_test.py --pooled
python arrival_tests.py
python arrival_tests.py --pooled
```

Use `caffeinate -i` on macOS for long runs — system sleep otherwise inflates
wall-clock ETA by an order of magnitude.

## Key results

| hypothesis | test | outcome |
|---|---|---|
| Layer 1 quota structure learnable | α sweep 20→3000 | coverage → 80% only as sharpness → 1.0 |
| Pools concentrate probability | perfect-pool rate, mean coverage | 0.70% vs null 0.6865%; `c = K/2` |
| Persistent per-ball bias | dispersion scaling + window correlation | τ ≤ 1.7 pts (set), ≤ 0.6 pts (pooled) |
| Zero-mean periodicity | spectral, shared + per-ball | all \|z\| < 1.4 |
| Arrival interval variance | gap dispersion + KS | 1.0022 ± 0.0043 (null = 1.0) |
| Predictive skill | prequential log-loss | +0.00235 — worse than iid |

## Design notes worth knowing

- **Session keys include the period.** With four draws/day, `date|machine|ballset`
  collides across periods and silently drops sessions.
- **Ledger is truth, state is a cache.** Arm C replays from `ledger.sqlite` when
  the watermark mismatches, eliminating state/CSV desync (which would otherwise
  cause silent look-ahead leakage).
- **Hardware lives in the pre-test files**, not the winning-number files.
- **Diversity is a risk dial, not an EV lever.** Complement tickets have identical
  expected prize; decorrelating them trades a little EV for lower variance.
- **Rare-tier bootstrap is invalid.** With zero observed jackpots the bootstrap
  CI is `[0,0]`; use an exact Poisson test instead.

## Disclaimer

Research and educational use. This project found **no** gambling edge, and its
bounds indicate none exists at exploitable magnitude in this data. The expected
return of the game is 55.98% per ticket before any selection strategy, and no
strategy tested here improved on it.

## License

MIT (or your preference).