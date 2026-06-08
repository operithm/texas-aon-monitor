# src/monitor.py
import os
import sys
import time
import logging
import numpy as np
import pandas as pd
from datetime import datetime
from src.data.downloader import DataDownloader
from src.analysis.multi_level_learner import MultiLevelCategoricalLearner
from src.utils.reward_calculator import calculate_detailed_reward
from src.utils.vector_parser import parse_binary_vector

# Add project root to path for imports
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Setup
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# ✅ CORRECT: Save to src/data/ (same as bias_state.pkl)
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)

def binary_to_numbers(binary_vec):
    """Convert binary vector to '1 2 3 ...' string"""
    try:
        binary_vec = np.array(binary_vec)
        if len(binary_vec) != 24:
            logging.error(f"Invalid binary length: {len(binary_vec)}")
            return '1 2 3 4 5 6 7 8 9 10 11 12'  # fallback
        nums = (np.where(binary_vec == 1)[0] + 1).tolist()
        if len(nums) != 12:
            logging.warning(f"Invalid ball count: {len(nums)}")
            nums = list(range(1, 13))  # fallback
        return ' '.join(map(str, nums))
    except Exception as e:
        logging.error(f"binary_to_numbers failed: {e}")
        return '1 2 3 4 5 6 7 8 9 10 11 12'


def numbers_to_binary(nums_str):
    """
    Convert a space-separated string of 12 winning numbers (1-24)
    to a 24-dimensional binary vector.

    Example:
        Input: "1 2 3 4 5 6 7 8 9 10 11 12"
        Output: [1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0]

    Args:
        nums_str (str): Space-separated numbers (e.g., "3 7 12 ... 24")

    Returns:
        np.ndarray: 24-dim binary vector (dtype=int)
    """
    try:
        # Handle edge cases
        if not nums_str or not isinstance(nums_str, str):
            raise ValueError("Input must be a non-empty string")

        # Split and convert to integers
        nums = [int(x) for x in nums_str.split()]

        # Validate numbers
        if len(nums) != 12:
            raise ValueError(f"Expected 12 numbers, got {len(nums)}")
        if not all(1 <= num <= 24 for num in nums):
            raise ValueError("All numbers must be between 1 and 24")
        if len(set(nums)) != 12:
            raise ValueError("Numbers must be unique")

        # Create binary vector
        binary_vec = np.zeros(24, dtype=int)
        binary_vec[np.array(nums) - 1] = 1  # Convert 1-24 → 0-23 indices

        return binary_vec

    except Exception as e:
        # Log error and return fallback (all zeros)
        logging.warning(f"numbers_to_binary failed for '{nums_str}': {e}")
        return np.zeros(24, dtype=int)


def mcmc_sample_top_combos(p, n_samples=3000, top_k=5, seed=42):
    """Sample top-k combos with full error handling."""
    np.random.seed(seed)
    p = np.array(p)

    # Fallback combo
    fallback = np.zeros(24, dtype=int)
    fallback[np.argsort(-np.full(24, 0.5))[:12]] = 1

    # Validate
    if len(p) != 24:
        logging.error(f"Invalid probability vector length: {len(p)}")
        return [fallback.copy() for _ in range(top_k)]

    if np.any(np.isnan(p)) or np.any(np.isinf(p)):
        logging.warning("Probabilities contain NaN/inf — using uniform")
        p = np.full(24, 0.5)

    # Handle uniform case
    if np.allclose(p, 0.5, atol=1e-3):
        return [fallback.copy() for _ in range(top_k)]

    # Clip for stability
    p = np.clip(p, 1e-3, 1 - 1e-3)

    # MCMC logic (same as before)
    y = np.zeros(24, dtype=int)
    y[np.argsort(-p)[:12]] = 1
    samples = []
    log_probs = []
    total_steps = n_samples * 10

    for t in range(total_steps):
        in_idx = np.where(y == 1)[0]
        out_idx = np.where(y == 0)[0]
        if len(in_idx) == 0 or len(out_idx) == 0:
            break
        i = np.random.choice(in_idx)
        j = np.random.choice(out_idx)

        ratio = (p[j] * (1 - p[i])) / (p[i] * (1 - p[j]))
        if np.random.rand() < min(1, ratio):
            y[i], y[j] = 0, 1

        if t % 10 == 0 and len(samples) < n_samples:
            samples.append(y.copy())
            logp = np.sum(
                y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12)
            )
            log_probs.append(logp)

    if not log_probs:
        return [fallback.copy() for _ in range(top_k)]

    top_indices = np.argsort(log_probs)[-top_k:][::-1]
    return [samples[i] for i in top_indices]


def load_and_merge_all():
    all_dfs = []
    for period in ["morning", "day", "evening", "night"]:
        win_path = os.path.join(RAW_DIR, f"{period}_win.csv")
        pre_path = os.path.join(RAW_DIR, f"{period}_pre.csv")

        if not (os.path.exists(win_path) and os.path.exists(pre_path)):
            continue

        try:
            win_df = pd.read_csv(win_path)
            pre_df = pd.read_csv(pre_path)
        except pd.errors.EmptyDataError:
            continue

        if win_df.empty or pre_df.empty:
            continue

        # Convert to binary
        win_df['binary'] = win_df['Winning Numbers'].apply(numbers_to_binary)
        pre_df['binary'] = pre_df['Pre-Test Numbers'].apply(numbers_to_binary)

        # 🔑 CRITICAL: Pre-tests have real Machine/Ball Set
        # Group pre-tests by date and ensure consistent hardware info
        pre_meta = pre_df.groupby('Draw Date').agg({
            'Drawing Machine': 'first',  # All 4 pre-tests have same machine
            'Ball Set': 'first'  # Same ball set
        }).reset_index()

        # Instead of filtering to exactly 4, allow >=4 and take first 4
        pre_counts = pre_df['Draw Date'].value_counts()
        valid_dates = pre_counts[pre_counts >= 4].index  # ← >=4 instead of ==4

        # For dates with >4 pre-tests, keep only first 4
        pre_df_filtered = []
        for date in valid_dates:
            date_rows = pre_df[pre_df['Draw Date'] == date]
            if len(date_rows) > 4:
                # Keep first 4 pre-tests (sorted by Pre-Test #)
                date_rows = date_rows.sort_values('Pre-Test #').head(4)
            pre_df_filtered.append(date_rows)

        pre_df = pd.concat(pre_df_filtered, ignore_index=True)

        if win_df.empty or pre_meta.empty:
            continue

        # Pivot pre-tests (binary only)
        pre_pivot = pre_df.pivot(
            index='Draw Date',
            columns='Pre-Test #',
            values='binary'
        ).reset_index()
        pre_pivot.columns = ['Draw Date'] + [f'pretest_{int(col)}' for col in pre_pivot.columns[1:]]

        # 🔑 MERGE: Winning numbers + Pre-test hardware metadata
        merged = pd.merge(
            win_df[['Draw Date', 'binary', 'Winning Numbers']],
            pre_meta[['Draw Date', 'Drawing Machine', 'Ball Set']],
            on='Draw Date',
            how='inner'
        )
        merged = pd.merge(
            merged,
            pre_pivot,
            on='Draw Date',
            how='inner'
        )

        if not merged.empty:
            merged['Period'] = period.capitalize()
            all_dfs.append(merged)

    return pd.concat(all_dfs, ignore_index=True).sort_values('Draw Date') if all_dfs else pd.DataFrame()


def save_predictions(merged_df, bias_learner=None):
    logging.info(f"💾 save_predictions called with {len(merged_df)} rows")

    if merged_df.empty:
        logging.warning("⚠️ merged_df is empty")
        return

    # 🔍 TEST: Can we process the first row?
    first_row = merged_df.iloc[0]
    logging.info(f"🔍 First row Machine: {first_row['Drawing Machine']}, Ball_Set: {first_row['Ball Set']}")

    records = []
    for idx, row in merged_df.iterrows():
        ## logging.info(f"  📝 Processing row {idx}")
        try:
            # ✅ Essential fields (with fallbacks)
            draw_date = str(row.get('Draw Date', ''))
            period = str(row.get('Period', 'Unknown'))  # ← FROM merged_df
            machine = str(row.get('Drawing Machine', 'Unknown'))
            ball_set = str(row.get('Ball Set', '0'))
            true_draw = str(row.get('Winning Numbers', ''))  # ← FROM merged_df

            ##logging.info(f"    Machine={machine}, Ball_Set={ball_set}")
            if bias_learner:
                try:
                    p = bias_learner.get_probs(machine, ball_set)
                    top_combos = mcmc_sample_top_combos(p, n_samples=3000, top_k=5)

                    # ✅ Generate all 5 prediction strings
                    top5_strings = [''] * 5
                    for i in range(5):
                        if i < len(top_combos):
                            top5_strings[i] = binary_to_numbers(top_combos[i])
                        else:
                            # Fallback if MCMC returned fewer than 5
                            top5_strings[i] = binary_to_numbers(np.zeros(24, dtype=int))

                    bias_score = float(np.std(p))
                    top_ball = int(np.argmax(p) + 1)

                except Exception as e:
                    logging.warning(f"MCMC failed for {machine}_{ball_set}: {e}")
                    # Fallback to placeholder predictions
                    top5_strings = ['1 2 3 4 5 6 7 8 9 10 11 12'] + [''] * 4

                record = {
                    'Draw_Date': draw_date,
                    'Period': period,
                    'Machine': machine,
                    'Ball_Set': ball_set,
                    'True_Draw': true_draw,
                    'Bias_Score': bias_score,
                    'Top_Predicted_Ball': top_ball,
                }

                # ✅ Add all 5 predictions
                for i in range(5):
                    record[f'Top_Prediction_{i + 1}'] = top5_strings[i]
                records.append(record)

                ##logging.info(f"    ✅ Row {idx} succeeded")
            else:
                logging.info(f"    ⚠️ No bias_learner")

        except Exception as e:
            logging.error(f"    ❌ Row {idx} failed: {e}", exc_info=True)
            continue

    logging.info(f"📊 Total records generated: {len(records)}")

    if records:
        pred_df = pd.DataFrame(records)
        output_path = os.path.join(DATA_DIR, "predictions.csv")
        try:
            pred_df.to_csv(output_path, index=False)
            logging.info(f"✅ SUCCESS: Saved predictions.csv ({len(pred_df)} rows)")
        except Exception as e:
            logging.error(f"❌ File write failed: {e}", exc_info=True)
    else:
        logging.error("❌ NO RECORDS GENERATED — check row processing!")


def save_predictions_aon(merged_df, bias_learner=None):
    """
    Save predictions including both 'All' (match all 12) and 'Nothing' (match none) strategies.
    """
    logging.info(f"💾 save_predictions called with {len(merged_df)} rows")

    if merged_df.empty:
        logging.warning("⚠️ merged_df is empty — skipping save")
        return

    records = []
    for idx, row in merged_df.iterrows():
        try:
            # Essential fields with fallbacks
            draw_date = str(row.get('Draw Date', ''))
            period = str(row.get('Period', 'Unknown'))
            machine = str(row.get('Drawing Machine', 'Unknown'))
            ball_set = str(row.get('Ball Set', '0'))
            true_draw = str(row.get('Winning Numbers', ''))

            # Initialize prediction fields
            bias_score = 0.0
            top_ball = 0
            all_predictions = [''] * 5
            nothing_predictions = [''] * 5

            if bias_learner:
                try:
                    # Get per-ball inclusion probabilities
                    p = bias_learner.get_probs(machine, ball_set)

                    # Validate probabilities
                    if len(p) != 24 or np.any(np.isnan(p)) or np.any(np.isinf(p)):
                        raise ValueError("Invalid probability vector")

                    bias_score = float(np.std(p))
                    top_ball = int(np.argmax(p) + 1)

                    # ✅ "ALL" PREDICTIONS: Most likely to be drawn (high p_i)
                    try:
                        top_combos_all = mcmc_sample_top_combos(p, n_samples=3000, top_k=5)
                        for i in range(min(5, len(top_combos_all))):
                            all_predictions[i] = binary_to_numbers(top_combos_all[i])
                    except Exception as e:
                        logging.warning(f"'All' MCMC fallback for {machine}_{ball_set}: {e}")
                        # Fallback: top-12 by probability
                        top_12 = (np.argsort(-p)[:12] + 1).tolist()
                        all_predictions[0] = ' '.join(map(str, top_12))

                    # ✅ "NOTHING" PREDICTIONS: Most likely to be MISSING (low p_i = high 1-p_i)
                    try:
                        p_complement = 1 - p  # P(ball NOT drawn)
                        top_combos_nothing = mcmc_sample_top_combos(p_complement, n_samples=3000, top_k=5)
                        for i in range(min(5, len(top_combos_nothing))):
                            nothing_predictions[i] = binary_to_numbers(top_combos_nothing[i])
                    except Exception as e:
                        logging.warning(f"'Nothing' MCMC fallback for {machine}_{ball_set}: {e}")
                        # Fallback: bottom-12 by probability
                        bottom_12 = (np.argsort(p)[:12] + 1).tolist()
                        nothing_predictions[0] = ' '.join(map(str, bottom_12))

                except Exception as e:
                    logging.warning(f"Prediction fallback for {machine}_{ball_set}: {e}")
                    # Ultimate fallback
                    all_predictions[0] = ' '.join(map(str, range(1, 13)))
                    nothing_predictions[0] = ' '.join(map(str, range(13, 25)))

            # Build record with both prediction types
            record = {
                'Draw_Date': draw_date,
                'Period': period,
                'Machine': machine,
                'Ball_Set': ball_set,
                'True_Draw': true_draw,
                'Bias_Score': bias_score,
                'Top_Predicted_Ball': top_ball,
            }

            # Add "All" predictions
            for i in range(5):
                record[f'Top_Prediction_All_{i + 1}'] = all_predictions[i]

            # Add "Nothing" predictions
            for i in range(5):
                record[f'Top_Prediction_Nothing_{i + 1}'] = nothing_predictions[i]

            records.append(record)

        except Exception as e:
            logging.error(f"❌ Row {idx} failed: {e}", exc_info=True)
            continue

    # Save to CSV
    if records:
        pred_df = pd.DataFrame(records)
        output_path = os.path.join(DATA_DIR, "predictions.csv")
        try:
            pred_df.to_csv(output_path, index=False)
            logging.info(f"✅ SUCCESS: Saved predictions.csv ({len(pred_df)} rows) with All/Nothing predictions")
        except Exception as e:
            logging.error(f"❌ File write failed: {e}", exc_info=True)
    else:
        logging.error("❌ NO RECORDS GENERATED — check row processing!")

def main():
    downloader = DataDownloader(data_dir=DATA_DIR)
    bias_learner = MultiLevelCategoricalLearner(
        save_path=os.path.join(PROCESSED_DIR, "multi_level_state.pkl"),
        n_regimes=2
    )

    print("🚀 Texas AON Monitor Started (Multi-Level Categorical Mode)")
    print("   Press Ctrl+C to stop.\n")

    while True:
        try:
            # Step 1: Update raw data
            downloader.update_datasets()

            # Step 2: Load all sessions
            merged = load_and_merge_all()
            if merged.empty:
                logging.info("No sessions to process")
                time.sleep(300)
                continue

            # Step 3: Identify new sessions (not in predictions.csv)
            predictions_path = os.path.join(PROCESSED_DIR, "predictions.csv")
            if os.path.exists(predictions_path):
                try:
                    existing = pd.read_csv(predictions_path)
                    if not existing.empty:
                        existing['session_key'] = (
                                existing['draw_date'].astype(str) + "_" +
                                existing['machine'].astype(str) + "_" +
                                existing['ball_set'].astype(str)
                        )
                        existing_keys = set(existing['session_key'])
                    else:
                        existing_keys = set()
                except Exception as e:
                    logging.error(f"Failed to read existing predictions: {e}")
                    existing_keys = set()
            else:
                existing_keys = set()

            # Create session key for new data
            merged['session_key'] = (
                    merged['Draw Date'].astype(str) + "_" +
                    merged['Drawing Machine'].astype(str) + "_" +
                    merged['Ball Set'].astype(str)
            )
            new_sessions = merged[~merged['session_key'].isin(existing_keys)].copy()

            if new_sessions.empty:
                logging.info("⏭️ No new sessions to process")
                time.sleep(3600)
                continue

            # Step 4: Process new sessions ONE-BY-ONE in chronological order
            new_sessions = new_sessions.sort_values('Draw Date')
            prediction_records = []
            performance_records = []

            for _, session_row in new_sessions.iterrows():
                draw_date = session_row['Draw Date']
                period = session_row['Period']
                machine = session_row['Drawing Machine']
                ball_set = session_row['Ball Set']
                true_draw = session_row['Winning Numbers']

                # --- PREDICT USING MULTI-LEVEL MODEL ---
                top10 = [''] * 10
                total_prize = 0
                best_match = 0
                jackpot_250k_count = 0
                prize_500_count = 0
                prize_50_count = 0
                prize_10_count = 0
                prize_2_count = 0
                no_prize_count = 0

                if bias_learner:
                    try:
                        # Extract pre-test counts using robust parsing
                        pre_tests = []
                        for i in range(1, 5):
                            pretest_col = f'pretest_{i}'
                            if pretest_col in session_row:
                                binary_vec = parse_binary_vector(session_row[pretest_col])
                                pre_tests.append(binary_vec)
                            else:
                                pre_tests.append(np.zeros(24, dtype=int))

                        # Sum pre-tests to get counts (0-4 for each ball)
                        pre_test_counts = np.sum(pre_tests, axis=0).astype(int)

                        # Generate predictions
                        prediction_combos = bias_learner.generate_predictions(pre_test_counts, n_predictions=10)

                        # Convert to string format for storage
                        top10 = []
                        for combo in prediction_combos:
                            ball_numbers = [str(b + 1) for b in combo]  # 0-indexed to 1-indexed
                            top10.append(' '.join(ball_numbers))

                        # Calculate detailed reward
                        reward_info = calculate_detailed_reward(top10, true_draw)
                        total_prize = reward_info['total_prize']
                        best_match = reward_info['best_match']

                        # Extract prize counts
                        prize_cats = reward_info['prize_categories']
                        jackpot_250k_count = prize_cats['jackpot_250k']
                        prize_500_count = prize_cats['prize_500']
                        prize_50_count = prize_cats['prize_50']
                        prize_10_count = prize_cats['prize_10']
                        prize_2_count = prize_cats['prize_2']
                        no_prize_count = prize_cats['no_prize']

                    except Exception as e:
                        logging.warning(f"Prediction failed for {draw_date} {period}: {e}")
                        # Keep default values (all zeros, net loss of $20)
                        total_prize = 0
                        best_match = 0

                net_gain = total_prize - 20  # 10 tickets @ $2 each

                # Save prediction record
                record = {
                    'draw_date': draw_date,
                    'period': period,
                    'machine': str(machine),
                    'ball_set': str(ball_set),
                    'true_draw': true_draw,
                    'total_prize': total_prize,
                    'net_gain': net_gain,
                    'best_match': best_match,
                    'jackpot_250k_count': jackpot_250k_count,
                    'prize_500_count': prize_500_count,
                    'prize_50_count': prize_50_count,
                    'prize_10_count': prize_10_count,
                    'prize_2_count': prize_2_count,
                    'no_prize_count': no_prize_count
                }

                # Add individual ticket predictions
                for i in range(10):
                    record[f'ticket_{i + 1}'] = top10[i] if i < len(top10) else ''
                    if bias_learner and i < len(reward_info['reward_breakdown']):
                        record[f'ticket_{i + 1}_matches'] = reward_info['reward_breakdown'][i]['matches']
                        record[f'ticket_{i + 1}_prize'] = reward_info['reward_breakdown'][i]['prize']
                        record[f'ticket_{i + 1}_type'] = reward_info['reward_breakdown'][i]['ticket_type']
                    else:
                        record[f'ticket_{i + 1}_matches'] = 0
                        record[f'ticket_{i + 1}_prize'] = 0
                        record[f'ticket_{i + 1}_type'] = 'unknown'

                prediction_records.append(record)
                performance_records.append({
                    'draw_date': draw_date,
                    'total_prize': total_prize,
                    'net_gain': net_gain,
                    'best_match': best_match
                })

                # --- UPDATE BIAS MODEL WITH THIS SESSION (FOR FUTURE SESSIONS) ---
                session_df = pd.DataFrame([session_row])
                bias_learner.update(session_df)

            # Step 5: Save results
            if prediction_records:
                # Save predictions
                pred_df = pd.DataFrame(prediction_records)
                pred_df['draw_date'] = pd.to_datetime(pred_df['draw_date'])
                pred_df = pred_df.sort_values('draw_date')

                if os.path.exists(predictions_path):
                    pred_df.to_csv(predictions_path, mode='a', header=False, index=False)
                else:
                    pred_df.to_csv(predictions_path, index=False)

                # Save performance
                perf_path = os.path.join(PROCESSED_DIR, "performance.csv")
                perf_df = pd.DataFrame(performance_records)
                perf_df['draw_date'] = pd.to_datetime(perf_df['draw_date'])
                perf_df = perf_df.sort_values('draw_date')

                if os.path.exists(perf_path):
                    perf_df.to_csv(perf_path, mode='a', header=False, index=False)
                else:
                    perf_df.to_csv(perf_path, index=False)

                # Log summary
                total_net = perf_df['net_gain'].sum()
                logging.info(f"✅ Processed {len(prediction_records)} new session(s). "
                             f"Cumulative Net Gain: ${total_net:,.2f}")

            print(
                f"😴 Sleeping for 1 hour... Next check: {(datetime.now() + pd.Timedelta(hours=1)).strftime('%Y-%m-%d %H:%M')}\n")
            time.sleep(3600)  # Check hourly

        except KeyboardInterrupt:
            print("\n🛑 Stopped by user.")
            break
        except Exception as e:
            logging.error(f"Unexpected error in main loop: {e}")
            time.sleep(300)


if __name__ == "__main__":
    main()