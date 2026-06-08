# src/scheduler/prediction_scheduler.py
import time
import logging
from datetime import datetime, timedelta
import pytz
from .schedule_config import ScheduleConfig
from .session_manager import SessionManager

logger = logging.getLogger(__name__)


class PredictionScheduler:
    """Main scheduler with intelligent pre-test polling."""

    def __init__(self, raw_data_dir, processed_data_dir, bias_learner, predictor, alert_service=None):
        self.config = ScheduleConfig()
        self.session_manager = SessionManager(raw_data_dir, processed_data_dir)
        self.bias_learner = bias_learner
        self.predictor = predictor
        self.alert_service = alert_service
        self.timezone = self.config.timezone
        self.polling_interval = 180  # 3 minutes
        self.max_polling_attempts = 20  # 60 minutes total

    # Add post-draw winning number update
    def run_scheduler(self):
        """Main scheduler with pre-test polling AND post-draw updates."""
        logger.info("🚀 Starting Full Prediction Scheduler")

        while True:
            try:
                now = self.timezone.localize(datetime.now())
                next_session, session_dt = self.config.get_next_session(now)
                wake_time = self.config.get_wake_time(next_session, session_dt)
                draw_time = session_dt

                logger.info(f"📅 Next session: {next_session.name} at {draw_time}")

                # SCHEDULE 1: Pre-test polling (1 hour before draw)
                if now < wake_time:
                    sleep_duration = (wake_time - now).total_seconds()
                    if sleep_duration > 0:
                        logger.info(f"💤 Sleeping until wake time: {wake_time}")
                        time.sleep(sleep_duration)

                    # Poll for pre-tests
                    self._poll_for_pretests(next_session, session_dt)

                # SCHEDULE 2: Post-draw winning number update (30 mins after draw)
                post_draw_time = draw_time + timedelta(minutes=30)
                if now < post_draw_time:
                    sleep_duration = (post_draw_time - now).total_seconds()
                    if sleep_duration > 0:
                        logger.info(f"📊 Sleeping until post-draw check: {post_draw_time}")
                        time.sleep(sleep_duration)

                    # Update winning numbers and calculate accuracy
                    self._update_winning_numbers(next_session, session_dt)

                # Sleep briefly before next cycle
                time.sleep(60)

            except KeyboardInterrupt:
                logger.info("🛑 Scheduler stopped by user")
                break
            except Exception as e:
                logger.error(f"💥 Scheduler error: {e}", exc_info=True)
                time.sleep(60)

    def _poll_for_pretests(self, session_config, session_dt):
        """Poll for pre-tests and generate predictions."""
        # ... existing polling logic using SessionManager ...
        pass

    def _update_winning_numbers(self, session_config, session_dt):
        """Update winning numbers and calculate accuracy."""
        session_date = session_dt.date()
        session = self.session_manager.create_session(session_date, session_config.name)

        logger.info(f"🏆 Updating winning numbers for {session.name} on {session.draw_date_str}")
        if self.session_manager.update_session_with_winning_numbers(session):
            logger.info(f"✅ Accuracy calculated for {session.name} on {session.draw_date_str}")
        else:
            logger.warning(f"❌ Winning numbers not available for {session.name}")

