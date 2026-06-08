# src/scheduler/schedule_config.py
from dataclasses import dataclass
from datetime import time, timedelta, datetime
from typing import List, Optional
import pytz


@dataclass
class SessionConfig:
    """Configuration for a lottery session."""
    name: str
    draw_time: time
    period_type: str  # 'morning', 'day', 'evening'
    pretest_check_delay: int = 1800  # 30 minutes after wake-up
    timezone: str = "US/Central"


class ScheduleConfig:
    """Central configuration for all sessions (Monday-Saturday only)."""

    # Add Night session to __init__
    def __init__(self):
        self.sessions: List[SessionConfig] = [
            SessionConfig("Morning", time(10, 0), "morning", 1800),
            SessionConfig("Day", time(12, 27), "day", 1800),
            SessionConfig("Evening", time(18, 0), "evening", 1800),
            SessionConfig("Night", time(22, 12), "evening", 1800)  # Night uses evening URLs
        ]
        self.timezone = pytz.timezone("US/Central")

    def is_lottery_day(self, date: datetime.date) -> bool:
        """Check if the date is a lottery day (Monday-Saturday)."""
        # Monday=0, Sunday=6
        return date.weekday() < 6  # 0-5 = Mon-Sat

    def get_next_session(self, now: datetime) -> tuple:
        """Get the next session that hasn't occurred yet."""
        current = now
        max_days = 7  # Don't look more than a week ahead

        for _ in range(max_days):
            # Check if today is a lottery day
            if self.is_lottery_day(current.date()):
                # Check sessions for today
                for session in self.sessions:
                    session_dt = self.timezone.localize(
                        datetime.combine(current.date(), session.draw_time)
                    )
                    if now < session_dt:
                        return session, session_dt

            # Move to next day
            current = current + timedelta(days=1)

        # Fallback: return first session of next Monday
        next_monday = now.date()
        while next_monday.weekday() != 0:  # 0 = Monday
            next_monday += timedelta(days=1)

        first_session = self.sessions[0]
        session_dt = self.timezone.localize(
            datetime.combine(next_monday, first_session.draw_time)
        )
        return first_session, session_dt

    def get_wake_time(self, session: SessionConfig, session_dt: datetime) -> datetime:
        """Get wake-up time (1 hour before draw)."""
        return session_dt - timedelta(hours=1)

    def get_pretest_check_time(self, session: SessionConfig, session_dt: datetime) -> datetime:
        """Get pre-test check time (wake_time + pretest_check_delay)."""
        wake_time = self.get_wake_time(session, session_dt)
        return wake_time + timedelta(seconds=session.pretest_check_delay)