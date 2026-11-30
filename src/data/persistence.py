# src/data/persistence.py
import os
import pandas as pd
import logging
import json
from datetime import datetime, timedelta
from pathlib import Path
from ..utils.number_converter import numbers_to_binary, binary_to_numbers

# Directories
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Paths
SESSIONS_PATH = PROCESSED_DIR / "sessions.parquet"
LOG_PATH = PROCESSED_DIR / "processing_log.json"


def load_processing_log():
    """Load last processed date from log"""
    if LOG_PATH.exists():
        with open(LOG_PATH, 'r') as f:
            log = json.load(f)
            if log.get('last_processed_date'):
                return pd.to_datetime(log['last_processed_date']).date()
    return None


def save_processing_log(last_date):
    """Save processing log"""
    log = {
        "last_processed_date": last_date.isoformat() if last_date else None,
        "last_run": datetime.utcnow().isoformat()
    }
    with open(LOG_PATH, 'w') as f:
        json.dump(log, f)


def load_raw_data():
    """Load raw CSVs and return winning + pre-test DataFrames"""
    all_dfs = []
    for period in ["morning", "day", "evening", "night"]:
        win_path = RAW_DIR / f"{period}_win.csv"
        pre_path = RAW_DIR / f"{period}_pre.csv"

        if not (win_path.exists() and pre_path.exists()):
            continue

        try:
            win_df = pd.read_csv(win_path)
            pre_df = pd.read_csv(pre_path)
        except Exception as e:
            logging.warning(f"Failed to load {period} data: {e}")
            continue

        if win_df.empty or pre_df.empty:
            continue

        # Convert to binary
        win_df['binary'] = win_df['Winning Numbers'].apply(numbers_to_binary)
        pre_df['binary'] = pre_df['Pre-Test Numbers'].apply(numbers_to_binary)

        all_dfs.append((period, win_df, pre_df))

    return all_dfs


def parse_sessions_incremental(min_date=None):
    """
    Parse only new sessions (after min_date) and save to sessions.parquet
    Returns new sessions DataFrame
    """
    # Load existing sessions
    if SESSIONS_PATH.exists():
        existing = pd.read_parquet(SESSIONS_PATH)
        if min_date is None:
            min_date = existing['draw_date'].max()
    else:
        existing = pd.DataFrame()
        if min_date is None:
            min_date = pd.Timestamp('2010-01-01').date()

    logging.info(f"Parsing sessions after {min_date}")

    # Load raw data
    raw_data = load_raw_data()
    new_sessions_list = []

    for period, win_df, pre_df in raw_data:
        # Filter to dates after min_date
        if min_date:
            win_df = win_df[pd.to_datetime(win_df['Draw Date']).dt.date > min_date]
            pre_df = pre_df[pd.to_datetime(pre_df['Draw Date']).dt.date > min_date]

        if win_df.empty or pre_df.empty:
            continue

        # Get pre-test metadata (Machine/Ball Set from pre-tests)
        pre_meta = pre_df.groupby('Draw Date').agg({
            'Drawing Machine': 'first',
            'Ball Set': 'first'
        }).reset_index()

        # Only keep dates with exactly 4 pre-tests (or >=4 with first 4)
        pre_counts = pre_df['Draw Date'].value_counts()
        valid_dates = pre_counts[pre_counts >= 4].index

        if valid_dates.empty:
            continue

        win_df = win_df[win_df['Draw Date'].isin(valid_dates)]
        pre_meta = pre_meta[pre_meta['Draw Date'].isin(valid_dates)]
        pre_df = pre_df[pre_df['Draw Date'].isin(valid_dates)]

        if win_df.empty or pre_meta.empty:
            continue

        # For dates with >4 pre-tests, keep first 4
        pre_filtered = []
        for date in valid_dates:
            date_rows = pre_df[pre_df['Draw Date'] == date]
            if len(date_rows) > 4:
                date_rows = date_rows.sort_values('Pre-Test #').head(4)
            pre_filtered.append(date_rows)

        if pre_filtered:
            pre_df = pd.concat(pre_filtered, ignore_index=True)

        # Pivot pre-tests
        try:
            pre_pivot = pre_df.pivot(
                index='Draw Date',
                columns='Pre-Test #',
                values='binary'
            ).reset_index()
            pre_pivot.columns = ['Draw Date'] + [f'pretest_{int(col)}' for col in pre_pivot.columns[1:]]
        except Exception as e:
            logging.error(f"Pivot failed for {period}: {e}")
            continue

        # Merge
        merged = pd.merge(
            win_df[['Draw Date', 'binary', 'Winning Numbers']],
            pre_meta[['Draw Date', 'Drawing Machine', 'Ball Set']],
            on='Draw Date',
            how='inner'
        )
        merged = pd.merge(merged, pre_pivot, on='Draw Date', how='inner')
        merged['Period'] = period.capitalize()

        if not merged.empty:
            new_sessions_list.append(merged)

    if not new_sessions_list:
        logging.info("No new sessions found")
        return pd.DataFrame()

    new_sessions = pd.concat(new_sessions_list, ignore_index=True).sort_values('Draw Date')

    # Convert binary to string for storage
    for i in range(1, 5):
        col = f'pretest_{i}'
        new_sessions[col] = new_sessions[col].apply(binary_to_numbers)

    # Rename columns to match schema
    new_sessions = new_sessions.rename(columns={
        'Draw Date': 'draw_date',
        'Period': 'period',
        'Drawing Machine': 'machine',
        'Ball Set': 'ball_set',
        'Winning Numbers': 'winning_numbers',
        'binary': 'winning_binary'  # keep binary for bias learning
    })

    new_sessions['processed_at'] = pd.Timestamp.now()

    # Save combined with existing
    if not existing.empty:
        combined = pd.concat([existing, new_sessions], ignore_index=True)
    else:
        combined = new_sessions

    combined.to_parquet(SESSIONS_PATH, index=False)
    save_processing_log(new_sessions['draw_date'].max())

    logging.info(f"✅ Saved {len(new_sessions)} new sessions to {SESSIONS_PATH}")
    return new_sessions