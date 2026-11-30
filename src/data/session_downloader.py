# src/data/session_downloader.py
import pandas as pd
import requests
import logging
from datetime import datetime
from pathlib import Path
from ..utils.number_converter import numbers_to_binary

logger = logging.getLogger(__name__)


class SessionDownloader:
    """Download pre-test data for a specific session."""

    def __init__(self, raw_data_dir: Path):
        self.raw_data_dir = raw_data_dir
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        }

    # Update the download_session_pretests method
    def download_session_pretests(self, session_date: datetime, period: str) -> bool:
        """
        Download pre-test data for a specific session.
        Handles Day session separately.
        """
        session_date_str = session_date.strftime('%Y-%m-%d')

        # Determine URL and filename based on period type
        if period.lower() == "day":
            url = "https://www.texaslottery.com/export/sites/lottery/Games/All_or_Nothing/allornothingdaypretest.csv"
            filename = "day_pre.csv"
        elif period.lower() in ["morning"]:
            url = "https://www.texaslottery.com/export/sites/lottery/Games/All_or_Nothing/allornothingmorningpretest.csv"
            filename = "morning_pre.csv"
        elif period.lower() in ["evening"]:  # evening, night
            url = "https://www.texaslottery.com/export/sites/lottery/Games/All_or_Nothing/allornothingeveningpretest.csv"
            filename = "evening_pre.csv"
        else:
            url = "https://www.texaslottery.com/export/sites/lottery/Games/All_or_Nothing/allornothingnightpretest.csv"
            filename = "night_pre.csv"

        try:
            # Download latest data
            response = requests.get(url, headers=self.headers, timeout=15)
            response.raise_for_status()

            # Parse pre-test CSV
            from ..data.downloader import parse_pretest_csv
            new_df = parse_pretest_csv(response.text)

            if new_df.empty:
                logger.warning(f"No pre-test data found for {period} session on {session_date_str}")
                return False

            # Filter to session date
            session_data = new_df[new_df['Draw Date'] == session_date_str]

            if session_data.empty:
                logger.info(f"Pre-test data not yet available for {period} session on {session_date_str}")
                return False

            # Check pre-test count
            pretest_numbers = session_data['Pre-Test #'].unique()
            if len(pretest_numbers) < 4:
                logger.info(
                    f"Insufficient pre-tests for {period} session on {session_date_str}: {len(pretest_numbers)} found")
                return False

            # Load existing data and update
            filepath = self.raw_data_dir / filename
            if filepath.exists():
                existing_df = pd.read_csv(filepath)
                # Remove existing data for this date
                existing_df = existing_df[existing_df['Draw Date'] != session_date_str]
                combined_df = pd.concat([existing_df, session_data], ignore_index=True)
            else:
                combined_df = session_data

            combined_df.to_csv(filepath, index=False)
            logger.info(
                f"✅ Downloaded pre-tests for {period} session on {session_date_str} ({len(session_data)} pre-tests)")
            return True

        except Exception as e:
            logger.error(f"Failed to download pre-tests for {period} session: {e}")
            return False

    

