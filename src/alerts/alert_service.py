# src/alerts/alert_service.py
import logging
import smtplib
from email.mime.text import MIMEText
from typing import Dict, Any
import boto3
from .alert_config import AlertConfig

logger = logging.getLogger(__name__)


class AlertService:
    """Handle SMS and email alerts for high-bias sessions."""

    def __init__(self, config: AlertConfig = None):
        self.config = config or AlertConfig()

    def should_alert(self, session_data: Dict[str, Any], bias_score: float) -> bool:
        """Determine if an alert should be sent."""
        if bias_score < self.config.bias_threshold:
            return False

        # Additional checks can be added here
        return True

    def send_alerts(self, session_data: Dict[str, Any], bias_score: float):
        """Send alerts if conditions are met."""
        if not self.should_alert(session_data, bias_score):
            return

        # Create alert message
        message = self._create_alert_message(session_data, bias_score)

        # Send email
        if self.config.email_enabled:
            try:
                self._send_email_alert(message)
                logger.info("📧 Email alert sent successfully")
            except Exception as e:
                logger.error(f"📧 Email alert failed: {e}")

        # Send SMS
        if self.config.sms_enabled:
            try:
                self._send_sms_alert(message)
                logger.info("📱 SMS alert sent successfully")
            except Exception as e:
                logger.error(f"📱 SMS alert failed: {e}")

    def _create_alert_message(self, session_data: Dict[str, Any], bias_score: float) -> str:
        """Create formatted alert message."""
        date = session_data.get('draw_date', 'Unknown')
        period = session_data.get('period', 'Unknown')
        machine = session_data.get('machine', 'Unknown')
        ball_set = session_data.get('ball_set', 'Unknown')

        # Get top predictions
        top_all = session_data.get('Top_Prediction_All_1', 'N/A')
        top_nothing = session_data.get('Top_Prediction_Nothing_1', 'N/A')

        message = f"""🚨 LOTTERY BIAS ALERT 🚨

High bias detected in Texas All or Nothing draw!

📅 Date: {date}
⏰ Period: {period}
🔧 Hardware: {machine}_{ball_set}
📊 Bias Score: {bias_score:.3f}

🎯 Top "ALL" Prediction:
{top_all}

🚫 Top "NOTHING" Prediction:  
{top_nothing}

This hardware combo shows significant deviation from random behavior.
"""
        return message

    def _send_email_alert(self, message: str):
        """Send email alert."""
        msg = MIMEText(message)
        msg['Subject'] = "🚨 Texas Lottery Bias Alert"
        msg['From'] = self.config.smtp_user
        msg['To'] = self.config.alert_email

        with smtplib.SMTP(self.config.smtp_server, self.config.smtp_port) as server:
            server.starttls()
            server.login(self.config.smtp_user, self.config.smtp_password)
            server.send_message(msg)

    def _send_sms_alert(self, message: str):
        """Send SMS alert via AWS SNS."""
        sns = boto3.client(
            'sns',
            aws_access_key_id=self.config.aws_access_key,
            aws_secret_access_key=self.config.aws_secret_key,
            region_name='us-east-1'  # Adjust as needed
        )
        sns.publish(TopicArn=self.config.sns_topic_arn, Message=message)