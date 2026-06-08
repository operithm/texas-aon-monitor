# src/alerts/sms_notifier.py
import boto3
from config.settings import SNS_TOPIC_ARN
import logging

logger = logging.getLogger(__name__)


def send_sms_alert(message: str):
    if not SNS_TOPIC_ARN:
        return

    try:
        sns = boto3.client('sns')
        sns.publish(TopicArn=SNS_TOPIC_ARN, Message=message)
        logger.info("SMS alert sent")
    except Exception as e:
        logger.error(f"SMS failed: {e}")