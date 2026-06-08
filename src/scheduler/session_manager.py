# src/scheduler/session_manager.py
import pandas as pd
import logging
from datetime import datetime
from pathlib import Path
from ..data.session_downloader import SessionDownloader
from ..analysis.bias_learner import MachineBallSetBiasLearner
from ..analysis.base_predictor import BasePredictor
# Update to use Session class and WinningUpdater
from ..data.session import Session
from ..data.winning_updater import WinningUpdater

logger = logging.getLogger(__name__)


class SessionManager:
    """Manage the lifecycle of a single lottery session."""

    def __init__(self, raw_data_dir: Path, processed_data_dir: Path):
        self.raw_data_dir = raw_data_dir
        self.processed_data_dir = processed_data_dir
        self.downloader = SessionDownloader(raw_data_dir)
        self.winning_updater = WinningUpdater(
            raw_data_dir,
            Path(__file__).parent.parent.parent / "data" / "predictions.csv"
        )

    def create_session(self, session_date: datetime, period: str) -> Session:
        """Create a session object."""
        time_map = {
            "Morning": "10:00",
            "Day": "12:27",
            "Evening": "18:00",
            "Night": "22:12"
        }

        period_type_map = {
            "Morning": "morning",
            "Day": "day",
            "Evening": "evening",
            "Night": "night"
        }

        return Session(
            draw_date=session_date,
            name=period,
            period_type=period_type_map[period],
            draw_time=time_map[period]
        )

    def process_session(self, session_date: datetime, period: str,
                        bias_learner, predictor) -> dict:
        """Process session using Session class."""
        session = self.create_session(session_date, period)

        if not session.is_lottery_day:
            return {"status": "sunday_skip"}

        # Download pre-tests
        pretests_available = self.downloader.download_session_pretests(
            session_date, session.period_type
        )

        if not pretests_available:
            return {"status": "pretests_unavailable"}

        # Parse session data into Session object
        parsed_session = self._parse_session_to_object(session)
        if not parsed_session:
            return {"status": "parse_failed"}

        # Generate predictions
        predictions = self._generate_predictions(parsed_session, bias_learner, predictor)
        if not predictions:
            return {"status": "prediction_failed"}

        # Update session with predictions
        parsed_session.predictions = predictions

        # Save predictions
        self._save_predictions(parsed_session)

        return {"status": "success", "session": parsed_session}

    def update_session_with_winning_numbers(self, session: Session):
        """Update session with winning numbers and calculate accuracy."""
        if self.winning_updater.update_winning_numbers(session):
            self.winning_updater.calculate_and_save_accuracy(session)
            return True
        return False


    def _parse_session_data(self, session_date: datetime, period: str):
        """Parse session data from raw files."""
        try:
            # Determine which files to use
            if period.lower() in ['morning', 'day']:
                win_file = self.raw_data_dir / "morning_win.csv"
                pre_file = self.raw_data_dir / "morning_pre.csv"
            else:
                win_file = self.raw_data_dir / "evening_win.csv"
                pre_file = self.raw_data_dir / "evening_pre.csv"

            # Load winning numbers (should already exist)
            if not win_file.exists():
                logger.error(f"Winning numbers file not found: {win_file}")
                return None

            win_df = pd.read_csv(win_file)
            session_date_str = session_date.strftime('%Y-%m-%d')
            win_row = win_df[win_df['Draw Date'] == session_date_str]

            if win_row.empty:
                logger.warning(f"Winning numbers not available yet for {session_date_str}")
                # For prediction, we don't need winning numbers yet
                # We'll get hardware info from pre-tests only
                pass

            # Load pre-test data
            if not pre_file.exists():
                logger.error(f"Pre-test file not found: {pre_file}")
                return None

            pre_df = pd.read_csv(pre_file)
            pre_session = pre_df[pre_df['Draw Date'] == session_date_str]

            if pre_session.empty:
                logger.error(f"No pre-test data found for {session_date_str}")
                return None

            # Get hardware info from pre-tests
            machine = pre_session['Drawing Machine'].iloc[0]
            ball_set = pre_session['Ball Set'].iloc[0]

            # Get pre-test binary vectors
            pretests = {}
            for i in range(1, 5):
                pretest_rows = pre_session[pre_session['Pre-Test #'] == i]
                if not pretest_rows.empty:
                    numbers_str = pretest_rows.iloc[0]['Pre-Test Numbers']
                    pretests[f'pretest_{i}'] = numbers_to_binary(numbers_str)
                else:
                    # Handle missing pre-tests
                    pretests[f'pretest_{i}'] = None

            return {
                'draw_date': session_date_str,
                'period': period,
                'machine': machine,
                'ball_set': ball_set,
                'pretests': pretests
            }

        except Exception as e:
            logger.error(f"Failed to parse session data: {e}")
            return None

    def _generate_predictions(self, session_data: dict, bias_learner: MachineBallSetBiasLearner,
                              predictor: BasePredictor):
        """Generate predictions for a session."""
        try:
            # Update bias learner with pre-test data
            pretests_list = []
            for i in range(1, 5):
                if session_data['pretests'][f'pretest_{i}'] is not None:
                    pretests_list.append(session_data['pretests'][f'pretest_{i}'])

            if len(pretests_list) < 4:
                logger.warning(f"Only {len(pretests_list)} pre-tests available")
                # Pad with zeros or skip
                if len(pretests_list) == 0:
                    return None

            # Update bias learner with this session's pre-tests
            session_counts = np.sum(pretests_list, axis=0)
            bias_learner.update_session(
                session_data['machine'],
                session_data['ball_set'],
                session_counts
            )

            # Get probabilities and generate predictions
            p = bias_learner.get_probs(session_data['machine'], session_data['ball_set'])
            all_preds, nothing_preds, confidence = predictor.predict_with_confidence(p.tolist(), top_k=5)

            return {
                'Draw_Date': session_data['draw_date'],
                'Period': session_data['period'],
                'Machine': session_data['machine'],
                'Ball_Set': session_data['ball_set'],
                'Bias_Score': float(np.std(p)),
                'Top_Predicted_Ball': int(np.argmax(p) + 1),
                'Prediction_Confidence': min(float(confidence), 1.0),
                'Top_Prediction_All_1': all_preds[0] if len(all_preds) > 0 else '',
                'Top_Prediction_All_2': all_preds[1] if len(all_preds) > 1 else '',
                'Top_Prediction_All_3': all_preds[2] if len(all_preds) > 2 else '',
                'Top_Prediction_All_4': all_preds[3] if len(all_preds) > 3 else '',
                'Top_Prediction_All_5': all_preds[4] if len(all_preds) > 4 else '',
                'Top_Prediction_Nothing_1': nothing_preds[0] if len(nothing_preds) > 0 else '',
                'Top_Prediction_Nothing_2': nothing_preds[1] if len(nothing_preds) > 1 else '',
                'Top_Prediction_Nothing_3': nothing_preds[2] if len(nothing_preds) > 2 else '',
                'Top_Prediction_Nothing_4': nothing_preds[3] if len(nothing_preds) > 3 else '',
                'Top_Prediction_Nothing_5': nothing_preds[4] if len(nothing_preds) > 4 else ''
            }

        except Exception as e:
            logger.error(f"Failed to generate predictions: {e}")
            return None

    def _save_predictions(self, predictions: dict, session_date: datetime, period: str):
        """Save predictions to the main predictions file."""
        try:
            predictions_path = Path(__file__).parent.parent.parent / "data" / "predictions.csv"

            # Load existing predictions
            if predictions_path.exists():
                existing_df = pd.read_csv(predictions_path)
                # Remove existing prediction for this session to avoid duplicates
                existing_df = existing_df[
                    ~((existing_df['Draw_Date'] == predictions['Draw_Date']) &
                      (existing_df['Period'] == predictions['Period']))
                ]
                new_df = pd.concat([existing_df, pd.DataFrame([predictions])], ignore_index=True)
            else:
                new_df = pd.DataFrame([predictions])

            new_df.to_csv(predictions_path, index=False)
            logger.info(f"💾 Saved prediction for {period} session on {session_date.date()}")

        except Exception as e:
            logger.error(f"Failed to save predictions: {e}")