# config/settings.py
import os
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data/raw"
DATA_DIR.mkdir(exist_ok=True)
print(DATA_DIR)

# AWS
AWS_ACCESS_KEY = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
S3_BUCKET = os.getenv("S3_BUCKET", "texas-aon-data")

# Alerts
ALERT_EMAIL = os.getenv("ALERT_EMAIL")
SMTP_SERVER = os.getenv("SMTP_SERVER", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER = os.getenv("SMTP_USER")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD")

# SMS (AWS SNS)
SNS_TOPIC_ARN = os.getenv("SNS_TOPIC_ARN")  # e.g., arn:aws:sns:us-east-1:123456789:lottery-alerts

# Processing
MIN_SESSIONS_FOR_ALERT = 3  # Only alert if machine/ballset seen ≥3 times