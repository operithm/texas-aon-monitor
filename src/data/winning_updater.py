# src/data/winning_updater.py
"""Update winning numbers after real draw and calculate prediction accuracy."""
import pandas as pd
import requests
import logging
from datetime import datetime, timedelta
from pathlib import Path
from .session import Session

logger = logging.getLogger(__name__)


class WinningUpdater:
    """Handle post-draw winning number updates and accuracy calculation."""

    def __init__(self, raw_data_dir: Path, predictions_file: Path):
        self.raw_data_dir = raw_data_dir
        self.predictions_file = predictions_file

    def update_winning_numbers(self, session: Session) -> bool:
        """
        Download latest winning numbers and update the session.
        Returns True if winning numbers were found and updated.
        """
        try:
            # Determine URL based on session type
            url_map = {
                "morning": "https://www.texaslottery.com/export/sites/lottery/Games/All_or_Nothing/Winning_Numbers/allornothingmorning.csv",
                "day": "https://www.texaslottery.com/export/sites/lottery/Games/All_or_Nothing/Winning_Numbers/allornothingday.csv",
                "evening": "https://www.texaslottery.com/export/sites/lottery/Games/All_or_Nothing/Winning_Numbers/allornothingevening.csv",
                "night": "https://www.texaslottery.com/export/sites/lottery/Games/All_or_Nothing/Winning_Numbers/allornothingnight.csv"
            }

            if session.period_type not in url_map:
                logger.error(f"Unknown period type: {session.period_type}")
                return False

            url = url_map[session.period_type]
            filename = f"{session.period_type}_win.csv"
            filepath = self.raw_data_dir / filename

            # Download latest winning numbers
            headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
            response = requests.get(url, headers=headers, timeout=15)
            response.raise_for_status()

            # Parse CSV
            from ..data.downloader import parse_winning_csv
            win_df = parse_winning_csv(response.text)

            if win_df.empty:
                logger.warning(f"No winning numbers found for {session.period_type}")
                return False

            # Find winning numbers for this session date
            session_row = win_df[win_df['Draw Date'] == session.draw_date_str]
            if session_row.empty:
                logger.info(f"Winning numbers not yet available for {session.draw_date_str} {session.name}")
                return False

            # Update session
            session.winning_numbers = session_row.iloc[0]['Winning Numbers']
            logger.info(f"✅ Updated winning numbers for {session.draw_date_str} {session.name}")

            # Save to raw file
            if filepath.exists():
                existing_df = pd.read_csv(filepath)
                # Remove existing entry for this date
                existing_df = existing_df[existing_df['Draw Date'] != session.draw_date_str]
                combined_df = pd.concat([existing_df, session_row], ignore_index=True)
            else:
                combined_df = session_row

            combined_df.to_csv(filepath, index=False)
            logger.info(f"💾 Saved winning numbers to {filename}")

            return True

        except Exception as e:
            logger.error(f"Failed to update winning numbers: {e}")
            return False

    def calculate_and_save_accuracy(self, session: Session):
        """Calculate prediction accuracy and save to predictions file."""
        try:
            accuracy = session.calculate_prediction_accuracy()
            if not accuracy:
                logger.warning("No accuracy calculated")
                return

            # Load existing predictions
            if self.predictions_file.exists():
                pred_df = pd.read_csv(self.predictions_file)
                # Find the row for this session
                mask = (pred_df['Draw_Date'] == session.draw_date_str) & (pred_df['Period'] == session.name)
                if mask.any():
                    # Update with accuracy metrics
                    for key, value in accuracy.items():
                        pred_df.loc[mask, key] = value
                    pred_df.to_csv(self.predictions_file, index=False)
                    logger.info(f"📈 Saved accuracy metrics for {session.draw_date_str} {session.name}")
                else:
                    logger.warning("No prediction found to update with accuracy")
            else:
                logger.warning("Predictions file not found")

        except Exception as e:
            logger.error(f"Failed to save accuracy: {e}")