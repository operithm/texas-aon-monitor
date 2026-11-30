# src/data/dataloader.py
import pandas as pd
import logging
from pathlib import Path
from ..utils.number_converter import numbers_to_binary


class DataLoader:
    """Load and merge winning/pre-test data into sessions."""

    def __init__(self, raw_data_dir: Path):
        self.raw_data_dir = raw_data_dir

    # Update the load_raw_data method in DataLoader class
    def load_raw_data(self):
        """Load raw CSVs for all periods (including Day)."""
        all_dfs = []
        periods_config = [
            ("morning", "Morning"),
            ("day", "Day"),
            ("evening", "Evening"),
            ("night", "Night")
        ]

        for file_period, display_period in periods_config:
            win_path = self.raw_data_dir / f"{file_period}_win.csv"
            pre_path = self.raw_data_dir / f"{file_period}_pre.csv"

            if not (win_path.exists() and pre_path.exists()):
                continue

            try:
                win_df = pd.read_csv(win_path)
                pre_df = pd.read_csv(pre_path)
            except Exception as e:
                logging.warning(f"Failed to load {display_period}: {e}")
                continue

            if win_df.empty or pre_df.empty:
                continue

            # Convert to binary
            win_df['binary'] = win_df['Winning Numbers'].apply(numbers_to_binary)
            pre_df['binary'] = pre_df['Pre-Test Numbers'].apply(numbers_to_binary)

            all_dfs.append((display_period, win_df, pre_df))

        return all_dfs


    def load_and_merge_all(self, min_date=None):
        """Load and merge sessions (with optional date filter)."""
        raw_data = self.load_raw_data()
        sessions_list = []

        for period, win_df, pre_df in raw_data:
            # Apply date filter if provided
            if min_date:
                win_df = win_df[pd.to_datetime(win_df['Draw Date']).dt.date > min_date]
                pre_df = pre_df[pd.to_datetime(pre_df['Draw Date']).dt.date > min_date]

            if win_df.empty or pre_df.empty:
                continue

            # Get hardware metadata from pre-tests
            pre_meta = pre_df.groupby('Draw Date').agg({
                'Drawing Machine': 'first',
                'Ball Set': 'first'
            }).reset_index()

            # Filter to dates with >=4 pre-tests
            pre_counts = pre_df['Draw Date'].value_counts()
            valid_dates = pre_counts[pre_counts >= 4].index

            if valid_dates.empty:
                continue

            win_df = win_df[win_df['Draw Date'].isin(valid_dates)]
            pre_meta = pre_meta[pre_meta['Draw Date'].isin(valid_dates)]
            pre_df = pre_df[pre_df['Draw Date'].isin(valid_dates)]

            if win_df.empty or pre_meta.empty:
                continue

            # Handle >4 pre-tests
            pre_filtered = []
            for date in valid_dates:
                date_rows = pre_df[pre_df['Draw Date'] == date]
                if len(date_rows) > 4:
                    date_rows = date_rows.sort_values('Pre-Test #').head(4)
                pre_filtered.append(date_rows)

            if pre_filtered:
                pre_df = pd.concat(pre_filtered, ignore_index=True)

            # Pivot and merge
            try:
                pre_pivot = pre_df.pivot(
                    index='Draw Date',
                    columns='Pre-Test #',
                    values='binary'
                ).reset_index()
                pre_pivot.columns = ['Draw Date'] + [f'pretest_{int(col)}' for col in pre_pivot.columns[1:]]
            except Exception as e:
                logging.error(f"Pivot failed: {e}")
                continue

            merged = pd.merge(
                win_df[['Draw Date', 'binary', 'Winning Numbers']],
                pre_meta[['Draw Date', 'Drawing Machine', 'Ball Set']],
                on='Draw Date',
                how='inner'
            )
            merged = pd.merge(merged, pre_pivot, on='Draw Date', how='inner')
            merged['Period'] = period.capitalize()

            if not merged.empty:
                sessions_list.append(merged)

        if not sessions_list:
            return pd.DataFrame()
        return pd.concat(sessions_list, ignore_index=True).sort_values('Draw Date')