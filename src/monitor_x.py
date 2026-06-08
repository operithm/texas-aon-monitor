# src/monitor.py
import os
import sys
import time
import logging
import argparse
import pandas as pd
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data.downloader import DataDownloader
from src.data.persistence import parse_sessions_incremental, RAW_DIR
from src.analysis.bias_learner import MachineBallSetBiasLearner
from src.analysis.fast_predictor import FastPredictor
from src.analysis.mcmc_predictor import MCMCPredictor
from src.alerts.alert_service import AlertService
from src.alerts.alert_config import AlertConfig

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(project_root / "monitor.log"),
        logging.StreamHandler()
    ]
)


def save_predictions(merged_df, bias_learner, predictor, output_path):
    """
    Save predictions with confidence scores using the specified predictor.
    """
    if merged_df.empty:
        logging.warning("No sessions to process for predictions")
        return

    records = []
    for _, row in merged_df.iterrows():
        try:
            # Get bias probabilities
            p = bias_learner.get_probs(row['machine'], row['ball_set'])
            bias_score = float(np.std(p))

            # Generate predictions with confidence
            try:
                all_preds, nothing_preds, confidence = predictor.predict_with_confidence(p.tolist(), top_k=5)
            except Exception as e:
                logging.warning(f"Confidence prediction failed for {row['draw_date']}, falling back: {e}")
                all_preds = predictor.predict_all(p.tolist(), top_k=5)
                nothing_preds = predictor.predict_nothing(p.tolist(), top_k=5)
                confidence = min(bias_score / 0.3, 1.0)  # Fallback confidence

            # Build record
            record = {
                'Draw_Date': row['draw_date'],
                'Period': row['period'],
                'Machine': row['machine'],
                'Ball_Set': row['ball_set'],
                'True_Draw': row['winning_numbers'],
                'Bias_Score': bias_score,
                'Top_Predicted_Ball': int(np.argmax(p) + 1),
                'Prediction_Confidence': min(float(confidence), 1.0),
            }

            # Add All predictions
            for i in range(5):
                record[f'Top_Prediction_All_{i + 1}'] = all_preds[i] if i < len(all_preds) else ''

            # Add Nothing predictions
            for i in range(5):
                record[f'Top_Prediction_Nothing_{i + 1}'] = nothing_preds[i] if i < len(nothing_preds) else ''

            records.append(record)

        except Exception as e:
            logging.error(f"Failed to process session {row.get('draw_date', 'unknown')}: {e}", exc_info=True)
            continue

    # Save to CSV
    if records:
        pred_df = pd.DataFrame(records)
        pred_df.to_csv(output_path, index=False)
        logging.info(f"✅ Saved {len(records)} predictions with confidence scores")
        return pred_df
    else:
        logging.warning("No valid records generated for predictions")
        return None


def main():
    parser = argparse.ArgumentParser(description='Texas AON Monitor with Confidence Scoring')
    parser.add_argument('--predictor', choices=['fast', 'mcmc'], default='fast',
                        help='Prediction method (default: fast)')
    parser.add_argument('--mcmc-samples', type=int, default=3000,
                        help='MCMC samples for MCMC predictor (default: 3000)')
    parser.add_argument('--no-alerts', action='store_true',
                        help='Disable SMS/email alerts')
    args = parser.parse_args()

    # Initialize components
    downloader = DataDownloader(data_dir=RAW_DIR)
    bias_learner = MachineBallSetBiasLearner()
    predictions_path = project_root / "data" / "predictions.csv"

    # Initialize predictor
    if args.predictor == 'fast':
        predictor = FastPredictor()
        logging.info("🚀 Using FAST predictor with confidence scoring")
    else:
        predictor = MCMCPredictor(n_samples=args.mcmc_samples)
        logging.info(f"🎯 Using MCMC predictor ({args.mcmc_samples} samples) with confidence scoring")

    # Initialize alert service
    alert_service = None
    if not args.no_alerts:
        try:
            alert_config = AlertConfig()
            if alert_config.email_enabled or alert_config.sms_enabled:
                alert_service = AlertService(alert_config)
                logging.info("🔔 Alert service initialized")
            else:
                logging.info("🔕 Alert service disabled (no credentials configured)")
        except Exception as e:
            logging.warning(f"Alert service initialization failed: {e}")

    logging.info("Starting Texas AON Monitor with confidence scoring")

    while True:
        try:
            logging.info("📥 Downloading and parsing new data...")
            downloader.update_datasets()
            new_sessions = parse_sessions_incremental()

            if not new_sessions.empty:
                logging.info(f"🧠 Processing {len(new_sessions)} new sessions")

                # Update bias model
                bias_learner.update(new_sessions)

                # Generate predictions
                pred_df = save_predictions(new_sessions, bias_learner, predictor, predictions_path)

                if pred_df is not None and alert_service is not None:
                    # Send alerts for high-bias, high-confidence sessions
                    for _, pred_row in pred_df.iterrows():
                        bias_score = pred_row['Bias_Score']
                        confidence = pred_row['Prediction_Confidence']

                        # Alert if both bias and confidence are high
                        if (bias_score >= alert_service.config.bias_threshold and
                                confidence >= 0.5):
                            # Create session data for alert
                            session_data = {
                                'draw_date': pred_row['Draw_Date'],
                                'period': pred_row['Period'],
                                'machine': pred_row['Machine'],
                                'ball_set': pred_row['Ball_Set']
                            }

                            # Add predictions to session data
                            session_data.update(pred_row.to_dict())

                            logging.info(f"🚨 Triggering alert for {pred_row['Draw_Date']}")
                            alert_service.send_alerts(session_data, bias_score)

                logging.info("✅ Processing cycle completed")
            else:
                logging.info("😴 No new sessions to process")

            # Sleep for 6 hours
            sleep_duration = 6 * 3600
            next_run = datetime.now() + pd.Timedelta(seconds=sleep_duration)
            logging.info(
                f"💤 Sleeping for {sleep_duration // 3600} hours. Next run: {next_run.strftime('%Y-%m-%d %H:%M')}")
            time.sleep(sleep_duration)

        except KeyboardInterrupt:
            logging.info("🛑 Monitor stopped by user")
            break
        except Exception as e:
            logging.error(f"💥 Critical error in main loop: {e}", exc_info=True)
            # Sleep for 5 minutes before retry
            time.sleep(300)


if __name__ == "__main__":
    # Import numpy here to avoid circular imports
    import numpy as np

    main()