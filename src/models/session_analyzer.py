# models/session_analyzer.py
import pandas as pd
import numpy as np
# binomtest returns a result object
from scipy.stats import binomtest, fisher_exact
from statsmodels.stats.multitest import multipletests

def numbers_to_binary(nums_str):
    nums = list(map(int, nums_str.split()))
    vec = np.zeros(24, dtype=int)
    vec[np.array(nums) - 1] = 1
    return vec


def load_and_merge_all():
    """Load morning + evening data and merge"""
    all_dfs = []
    for period in ["morning", "evening"]:
        win_df = pd.read_csv(f"data/{period}_win.csv")
        pre_df = pd.read_csv(f"data/{period}_pre.csv")

        win_df['Draw Date'] = pd.to_datetime(win_df['Draw Date'])
        pre_df['Draw Date'] = pd.to_datetime(pre_df['Draw Date'])

        win_df['binary'] = win_df['Winning Numbers'].apply(numbers_to_binary)
        pre_df['binary'] = pre_df['Pre-Test Numbers'].apply(numbers_to_binary)

        pre_pivot = pre_df.pivot(index='Draw Date', columns='Pre-Test #', values='binary').reset_index()
        pre_pivot.columns = ['Draw Date'] + [f'pretest_{i}' for i in range(1, 5)]

        merged = pd.merge(win_df[['Draw Date', 'binary', 'Drawing Machine', 'Ball Set']],
                          pre_pivot, on='Draw Date', how='inner')
        merged['Period'] = period.capitalize()
        all_dfs.append(merged)

    return pd.concat(all_dfs, ignore_index=True).sort_values('Draw Date')


def predict_probs(pretests, alpha=2.0):
    s = np.sum(pretests, axis=0)
    return (alpha + s) / (2 * alpha + 4)


def analyze_sessions(merged):
    """Generate predictions per session"""
    records = []
    for _, row in merged.iterrows():
        pretests = [row[f'pretest_{i}'] for i in range(1, 5)]
        p_hat = predict_probs(pretests)

        record = {
            'Draw_Date': row['Draw Date'],
            'Period': row['Period'],
            'Machine': row['Drawing Machine'],
            'Ball_Set': row['Ball Set'],
            'True_Draw': ' '.join(map(str, (np.where(row['binary'] == 1)[0] + 1).tolist())),
            'Bias_Score': np.std(p_hat)  # higher = more biased
        }
        # Top predicted ball (most probable)
        top_ball = int(np.argmax(p_hat)) + 1
        record['Top_Predicted_Ball'] = top_ball

        records.append(record)
    return pd.DataFrame(records)


def test_machine_ballset_bias(merged):
    """Statistical test: is pre-test count predictive per (Machine, Ball Set)?"""
    results = []
    merged['Machine_BallSet'] = merged['Drawing Machine'] + "_" + merged['Ball Set'].astype(str)

    for group_key, group in merged.groupby('Machine_BallSet'):
        if len(group) < 5:  # skip rare combos
            continue

        # For each ball, test if pre-test count (0-4) predicts official draw (0/1)
        pvals = []
        for ball in range(24):
            pre_counts = []
            official_outcomes = []
            for _, row in group.iterrows():
                pretests = [row[f'pretest_{i}'] for i in range(1, 5)]
                s = sum(pt[ball] for pt in pretests)
                pre_counts.append(s)
                official_outcomes.append(row['binary'][ball])

            # Binomial test: under H0 (p=0.5), is observed proportion extreme?
            # Alternative: use logistic regression, but binom_test is simpler
            n_trials = len(group)
            n_successes = sum(official_outcomes[i] for i in range(n_trials) if pre_counts[i] >= 3)
            n_extreme = sum(1 for c in pre_counts if c >= 3)
            if n_extreme == 0:
                pval = 1.0
            else:
                # Test if P(draw=1 | pre_count>=3) > 0.5

                result = binomtest(n_successes, n=n_extreme, p=0.5, alternative='greater')
                pval = result.pvalue
            pvals.append(pval)

        # Multiple testing correction (Bonferroni or FDR)
        _, pvals_adj, _, _ = multipletests(pvals, alpha=0.05, method='fdr_bh')
        sig_balls = [i + 1 for i, p in enumerate(pvals_adj) if p < 0.05]

        results.append({
            'Machine_BallSet': group_key,
            'Sessions': len(group),
            'Significant_Balls': len(sig_balls),
            'Ball_List': str(sig_balls),
            'Max_Bias_pval': min(pvals_adj)
        })

    return pd.DataFrame(results).sort_values('Max_Bias_pval')