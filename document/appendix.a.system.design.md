# **Texas All or Nothing Prediction System**  
**Design Document**  
*Version 1.0 — November 17, 2025*

---

## 🔍 Executive Summary

This document describes a **causally correct, real-time prediction system** for the Texas Lottery *All or Nothing* game. The system leverages **4 pre-test draws** per official draw to infer **hardware-specific bias** in ball selection, then generates **10 strategic predictions** (5 for "all match", 5 for "none match") per session. Performance is tracked against official prize rules, with full support for disruption/resume.

---

## 🧠 Core Hypothesis

> **Physical lottery machines and ball sets exhibit persistent, measurable bias** across short sequences of draws due to:
> - Ball wear/weight variation  
> - Airflow imbalances  
> - Mechanical quirks  
>
> This bias is **revealed in pre-test draws** and **persists into the official draw**.

---

## 📐 System Architecture

```mermaid
graph LR
A[Texas Lottery CSVs] --> B[Data Downloader]
B --> C[Raw Data<br>/data/raw/]
C --> D[Session Merger]
D --> E[Chronological Session Queue]
E --> F[Bias Learner<br>(Per Machine/Ball Set)]
F --> G[Prediction Engine<br>(MCMC Sampler)]
G --> H[Verifier<br>(Prize Calculator)]
H --> I[Processed Data<br>/data/processed/]
I --> J[Streamlit Dashboard]
```

---

## 🧮 Algorithm Design

### 1. **Bias Learning: Per-Hardware Beta-Bernoulli Model**

For each **(Machine, Ball Set)** combo \( k \):

- **State**:  
  \( \mathbf{s}_k = [s_1, s_2, ..., s_{24}] \)  
  where \( s_i \) = total pre-test appearances of ball \( i \)

- **Posterior**:  
  \( p_i^{(k)} \sim \text{Beta}(\alpha + s_i, \alpha + 4N_k - s_i) \)  
  where \( N_k \) = sessions seen for combo \( k \)

- **Update**:  
  On new session \( t \):  
  \( \mathbf{s}_k \leftarrow \mathbf{s}_k + \sum_{j=1}^4 \mathbf{x}^{(j)}_t \)

```mermaid
flowchart TD
    A[New Session t] --> B{Extract Pre-Tests}
    B --> C[Count Ball Appearances]
    C --> D[Update s_k]
    D --> E[Save bias_state.pkl]
```

---

### 2. **Prediction: Dual-Objective MCMC Sampling**

For session \( t \) with bias probs \( \mathbf{p} \):

- **All-Match Tickets (5)**:  
  Sample from \( P(\mathbf{y} \mid \mathbf{p}) \) s.t. \( \sum y_i = 12 \)

- **None-Match Tickets (5)**:  
  Sample from \( P(\mathbf{y} \mid \mathbf{1-p}) \) s.t. \( \sum y_i = 12 \)

**MCMC Proposal**: Swap-based Metropolis-Hastings

```mermaid
flowchart LR
    A[Initialize y<br>(top-12 by p)] --> B[Propose Swap<br>i∈y, j∉y]
    B --> C{Accept?<br>α = min(1, p_j(1-p_i)/p_i(1-p_j))}
    C -->|Yes| D[Update y]
    C -->|No| E[Keep y]
    D --> F[Record Sample]
    E --> F
    F --> G{5000 Samples?}
    G -->|No| B
    G -->|Yes| H[Return Top-5 by Log-Prob]
```

---

### 3. **Verification: Texas Prize Rules**

| Match Count | Prize    |
| ----------- | -------- |
| 12 or 0     | $250,000 |
| 11 or 1     | $500     |
| 10 or 2     | $50      |
| 9 or 3      | $10      |
| 8 or 4      | $2       |

**Evaluation**:  
For 10 predictions \( \{\mathbf{y}_1, ..., \mathbf{y}_{10}\} \):  
\( \text{Total Prize} = \sum_{i=1}^{10} \text{Prize}(\mathbf{y}_i, \mathbf{y}_{\text{true}}) \)  
\( \text{Net Gain} = \text{Total Prize} - 20 \)  // 10 tickets @ $2

---

## 🗃️ Data Frame Design

### Raw Data Schema (`/data/raw/`)

| File        | Columns                                                    | Rows            |
| ----------- | ---------------------------------------------------------- | --------------- |
| `*_win.csv` | Draw Date, Winning Numbers, Machine, Ball Set              | ~4,000/session  |
| `*_pre.csv` | Draw Date, Pre-Test #, Pre-Test Numbers, Machine, Ball Set | ~16,000/session |

> **Note**: No headers in source CSVs → parsed via fixed positions

---

### Processed Data Schema (`/data/processed/`)

#### `predictions.csv`
| Column                 | Type     | Description                  |
| ---------------------- | -------- | ---------------------------- |
| `Draw_Date`            | datetime | Official draw date           |
| `Period`               | str      | morning/day/evening/night    |
| `Machine`              | str      | Drawing machine ID           |
| `Ball_Set`             | str      | Ball set ID                  |
| `True_Draw`            | str      | "1 2 3 ... 12"               |
| `Bias_Score`           | float    | std(p̂) for hardware combo    |
| `Top_Predicted_Ball`   | int      | Most probable single ball    |
| `Top_Prediction_1..10` | str      | Predicted tickets            |
| `Total_Prize`          | float    | Sum of prizes for 10 tickets |
| `Net_Gain`             | float    | Total_Prize - 20             |
| `Best_Match`           | int      | Max matches in 10 tickets    |

#### `performance.csv`
| Column        | Type     |
| ------------- | -------- |
| `Draw_Date`   | datetime |
| `Total_Prize` | float    |
| `Net_Gain`    | float    |
| `Best_Match`  | int      |

#### `bias_state.pkl` (Binary)
```python
{
  "M1_101": {
    "ball_counts": [120, 98, ..., 105],  # 24-length array
    "sessions_seen": 87
  },
  ...
}
```

---

## ⚙️ Key Implementation Decisions

| Decision                                  | Rationale                                                    |
| ----------------------------------------- | ------------------------------------------------------------ |
| **Full dataset reload** (not incremental) | Texas CSVs are small (<500KB); full reload ensures consistency and self-healing |
| **Deduplication via `predictions.csv`**   | More robust than timestamp tracking; handles multiple sessions/day |
| **Predict-then-update order**             | Ensures causal integrity (no future data leakage)            |
| **MCMC over top-12 heuristic**            | Captures joint probability structure; generates diverse high-probability combos |
| **Raw/processed data separation**         | Clear lineage; raw data is immutable                         |
| **No `last_processed.txt`**               | Redundant — `predictions.csv` is the source of truth         |

---

## 🔁 Workflow: Real-Time Processing

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant D as Downloader
    participant M as Merger
    participant P as Processor
    participant B as BiasLearner
    participant V as Verifier
    
    S->>D: Every hour
    D->>D: Fetch 8 CSVs
    D->>M: Raw data
    M->>M: Merge pre-tests + wins
    M->>P: Chronological sessions
    loop Each new session
        P->>B: Get p̂ (past-only state)
        B-->>P: p̂
        P->>P: Generate 10 predictions
        P->>V: True draw + predictions
        V-->>P: Total_Prize, Net_Gain
        P->>P: Save to predictions.csv
        P->>B: Update with session
        B->>B: Save bias_state.pkl
    end
```

---

## 🔄 Disruption/Resume Workflow

```mermaid
flowchart TD
    A[System Restart] --> B[Load bias_state.pkl]
    B --> C[Load predictions.csv]
    C --> D[Fetch latest raw data]
    D --> E[Merge all sessions]
    E --> F{For each session}
    F --> G{In predictions.csv?}
    G -->|Yes| H[Skip]
    G -->|No| I[Process chronologically]
    I --> J[Predict using current bias state]
    J --> K[Update bias state]
    K --> L[Save to processed/]
    H --> M{Next session}
    L --> M
    M --> F
    F --> N[Done]
```

---

## 📊 Performance Characteristics

| Metric              | Value                             |
| ------------------- | --------------------------------- |
| **Data Volume**     | 8 files × 500 KB = 4 MB           |
| **Processing Time** | 10 sec/session (MCMC dominates)   |
| **Storage**         | 10 MB/year (processed data)       |
| **Memory**          | < 100 MB                          |
| **Accuracy**        | Depends on hardware bias strength |

---

## 🧪 Validation Protocol

1. **Backtesting**:  
   - Run on historical data (2012–2024)  
   - Compare net gain vs. random baseline

2. **Causal Integrity Check**:  
   - Ensure no future sessions used to predict past

3. **Bias Significance**:  
   - Statistical tests per (Machine, Ball Set)

4. **Prize Calculation Audit**:  
   - Manual verification of 100 random sessions

---

## 🚀 Production Readiness

| Criteria                | Status                             |
| ----------------------- | ---------------------------------- |
| **Causal Integrity**    | ✅ Enforced via predict-then-update |
| **Disruption Recovery** | ✅ Via processed data deduplication |
| **Data Validation**     | ✅ Schema checks + error logging    |
| **Resource Efficiency** | ✅ Optimized for dataset size       |
| **Monitoring**          | ✅ Streamlit dashboard + logs       |

---

## 📚 References

1. Texas Lottery *All or Nothing* Rules: [texaslottery.com](https://www.texaslottery.com)  
2. Beta-Bernoulli Conjugate Prior: Gelman et al., *Bayesian Data Analysis*  
3. Conditional Bernoulli Sampling: Kuk (2002)  
4. Metropolis-Hastings MCMC: Robert & Casella (2004)

---

**Document Prepared By**: System Architect  
**Date**: November 17, 2025  
**Status**: Ready for Implementation & Testing