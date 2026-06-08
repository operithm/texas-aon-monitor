# src/alerts/alert_config.py
import os
from dataclasses import dataclass


@dataclass
class AlertConfig:
    """Configuration for alerting system."""
    # Email settings
    smtp_server: str = os.getenv("SMTP_SERVER", "smtp.gmail.com")
    smtp_port: int = int(os.getenv("SMTP_PORT", "587"))
    smtp_user: str = os.getenv("SMTP_USER", "")
    smtp_password: str = os.getenv("SMTP_PASSWORD", "")
    alert_email: str = os.getenv("ALERT_EMAIL", "")

    # SMS settings (AWS SNS)
    aws_access_key: str = os.getenv("AWS_ACCESS_KEY_ID", "")
    aws_secret_key: str = os.getenv("AWS_SECRET_ACCESS_KEY", "")
    sns_topic_arn: str = os.getenv("SNS_TOPIC_ARN", "")

    # Alert thresholds
    bias_threshold: float = float(os.getenv("BIAS_THRESHOLD", "0.12"))
    min_sessions: int = int(os.getenv("MIN_SESSIONS", "3"))

    @property
    def email_enabled(self) -> bool:
        return bool(self.alert_email and self.smtp_user and self.smtp_password)

    @property
    def sms_enabled(self) -> bool:
        return bool(self.sns_topic_arn and self.aws_access_key and self.aws_secret_key)