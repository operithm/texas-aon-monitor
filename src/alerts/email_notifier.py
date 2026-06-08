# src/alerts/email_notifier.py
import smtplib
from email.mime.text import MIMEText
from config.settings import ALERT_EMAIL, SMTP_SERVER, SMTP_PORT, SMTP_USER, SMTP_PASSWORD
import logging

logger = logging.getLogger(__name__)


def send_email_alert(subject: str, body: str):
    if not ALERT_EMAIL:
        return

    msg = MIMEText(body)
    msg['Subject'] = subject
    msg['From'] = SMTP_USER
    msg['To'] = ALERT_EMAIL

    try:
        with smtplib.SMTP(SMTP_SERVER, SMTP_PORT) as server:
            server.starttls()
            server.login(SMTP_USER, SMTP_PASSWORD)
            server.send_message(msg)
        logger.info("Email alert sent")
    except Exception as e:
        logger.error(f"Email failed: {e}")