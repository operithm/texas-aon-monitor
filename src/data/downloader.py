# src/data/downloader.py
import os
from pathlib import Path

import pandas as pd
import requests
import time
import logging
from config.settings import DATA_DIR

PROJECT_ROOT = Path(__file__).parent.parent.parent
logger = logging.getLogger(__name__)

# URLs
URLS = {
    "morning": {
        "win": "https://www.texaslottery.com/export/sites/lottery/Games/All_or_Nothing/Winning_Numbers/allornothingmorning.csv",
        "pre": "https://www.texaslottery.com/export/sites/lottery/Games/All_or_Nothing/allornothingmorningpretest.csv"
    },
    "day" : {
        "win" : "https://www.texaslottery.com/export/sites/lottery/Games/All_or_Nothing/Winning_Numbers/allornothingday.csv",
        "pre" : "https://www.texaslottery.com/export/sites/lottery/Games/All_or_Nothing/allornothingdaypretest.csv"
    },
    "evening": {
        "win": "https://www.texaslottery.com/export/sites/lottery/Games/All_or_Nothing/Winning_Numbers/allornothingevening.csv",
        "pre": "https://www.texaslottery.com/export/sites/lottery/Games/All_or_Nothing/allornothingeveningpretest.csv"
    },
    "night" : {
        "win" : "https://www.texaslottery.com/export/sites/lottery/Games/All_or_Nothing/Winning_Numbers/allornothingnight.csv",
        "pre" : "https://www.texaslottery.com/export/sites/lottery/Games/All_or_Nothing/allornothingnightpretest.csv"
    }
}

def parse_winning_csv(text: str):
    lines = text.strip().split('\n')
    records = []
    for line in lines:
        parts = line.split(',')
        if len(parts) < 16:
            continue
        try:
            month, day, year = int(parts[1]), int(parts[2]), int(parts[3])
            draw_date = f"{year}-{month:02d}-{day:02d}"
            numbers = [int(x) for x in parts[4:16]]
            records.append({
                'Draw Date': draw_date,
                'Winning Numbers': ' '.join(map(str, numbers))
                # No Machine/Ball Set — will come from pre-tests
            })
        except (ValueError, IndexError):
            continue
    return pd.DataFrame(records)


def parse_pretest_csv(text: str):
    """
    Parse Texas Lottery pre-test CSV with correct field mapping:
    - Machine = parts[5]
    - Ball Set = parts[7]
    - 12 balls = last 12 numeric values before trailing non-numeric (e.g., 'N')
    """
    lines = text.strip().split('\n')
    records = []
    for line in lines:
        parts = line.split(',')
        if len(parts) < 18:
            continue
        try:
            # Date from fixed positions
            month = int(parts[1])
            day = int(parts[2])
            year = int(parts[3])
            draw_date = f"{year}-{month:02d}-{day:02d}"
            pre_test_num = int(parts[4])

            # ✅ Machine = index 5
            machine = str(parts[5]).strip() if len(parts) > 5 else "Unknown"
            if not machine or machine in ['*', '']:
                machine = "Unknown"

            # ✅ Ball Set = index 7
            ball_set = "0"
            if len(parts) > 7:
                bs = str(parts[7]).strip()
                if bs.isdigit():
                    ball_set = bs

            # ✅ 12 BALLS: parse from END backward, skip non-numeric trailing
            numbers = []
            seen = set()

            # Traverse from end to start
            for part in reversed(parts):
                clean = part.strip()
                if clean.isdigit():
                    num = int(clean)
                    if 1 <= num <= 24 and num not in seen:
                        numbers.append(num)
                        seen.add(num)
                        if len(numbers) == 12:
                            break
                # Stop if we hit known delimiters (optional)
                elif clean in ['N', 'C', '*', '']:
                    continue
                else:
                    # Non-digit, non-delimiter — could be machine/ballset, but we already have them
                    pass

            # Must have exactly 12 unique balls
            if len(numbers) != 12:
                continue
            numbers = list(reversed(numbers))  # restore original order

            records.append({
                'Draw Date': draw_date,
                'Pre-Test #': pre_test_num,
                'Pre-Test Numbers': ' '.join(map(str, numbers)),
                'Drawing Machine': machine,
                'Ball Set': ball_set
            })
        except (ValueError, IndexError, TypeError) as e:
            continue
    return pd.DataFrame(records)


class DataDownloader:
    def __init__(self, data_dir="data"):
        self.raw_dir = os.path.join(data_dir, "raw")
        os.makedirs(self.raw_dir, exist_ok=True)
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        }

    def _fetch_text(self, url: str) -> str:
        response = requests.get(url, headers=self.headers, timeout=15)
        response.raise_for_status()
        # Ensure we got CSV, not HTML
        if response.headers.get('content-type', '').lower().startswith('text/html'):
            raise ValueError("Received HTML instead of CSV")
        return response.text

    def update_datasets(self):
        for period in ["morning", "day", "evening", "night"]:
            for key in ["win", "pre"]:
                # ... fetch logic ...
                time.sleep(2)  # Be kind to the server
                # before
                #filename = os.path.join(self.data_dir, f"{period}_{key}.csv")
                # after
                filename = os.path.join(self.raw_dir, f"{period}_{key}.csv")
                url = URLS[period][key]
                parser = parse_winning_csv if key == "win" else parse_pretest_csv

                try:
                    text = self._fetch_text(url)
                    new_df = parser(text)

                    # 🔑 NEVER SAVE EMPTY DATA
                    if new_df.empty:
                        logging.warning(f"Parser returned 0 rows for {url} — skipping save")
                        continue  # ← DO NOT SAVE EMPTY FILE

                    # Load existing (if any)
                    if os.path.exists(filename):
                        try:
                            existing_df = pd.read_csv(filename)
                            combined = pd.concat([existing_df, new_df]).drop_duplicates(
                                subset=['Draw Date'] + (['Pre-Test #'] if key == 'pre' else []),
                                keep='last'
                            ).reset_index(drop=True)
                        except pd.errors.EmptyDataError:
                            combined = new_df
                    else:
                        combined = new_df

                    # Save only if not empty
                    if not combined.empty:
                        combined.to_csv(filename, index=False)
                        logging.info(f"Updated {filename} ({len(combined)} rows)")
                    else:
                        logging.warning(f"Skipping save: {filename} would be empty")

                except Exception as e:
                    logging.error(f"Failed to update {filename}: {e}")