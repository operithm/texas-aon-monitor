# src/data/storage.py
import pandas as pd
from pathlib import Path
from config.settings import DATA_DIR, S3_BUCKET, AWS_ACCESS_KEY, AWS_SECRET_KEY
import boto3
import logging

logger = logging.getLogger(__name__)


class DataStorage:
    def __init__(self):
        self.local_dir = DATA_DIR
        self.s3_client = None
        if S3_BUCKET and AWS_ACCESS_KEY:
            self.s3_client = boto3.client(
                's3',
                aws_access_key_id=AWS_ACCESS_KEY,
                aws_secret_access_key=AWS_SECRET_KEY
            )

    def save_dataframe(self, df: pd.DataFrame, filename: str):
        """Save locally and to S3"""
        local_path = self.local_dir / filename
        df.to_csv(local_path, index=False)
        logger.info(f"Saved {filename} locally")

        if self.s3_client:
            try:
                self.s3_client.upload_file(str(local_path), S3_BUCKET, filename)
                logger.info(f"Uploaded {filename} to S3")
            except Exception as e:
                logger.error(f"S3 upload failed: {e}")

    def load_dataframe(self, filename: str) -> pd.DataFrame:
        """Load from local (fallback to S3 if missing)"""
        local_path = self.local_dir / filename
        if local_path.exists():
            return pd.read_csv(local_path)

        if self.s3_client:
            try:
                self.s3_client.download_file(S3_BUCKET, filename, str(local_path))
                return pd.read_csv(local_path)
            except Exception as e:
                logger.warning(f"Could not load {filename} from S3: {e}")

        return pd.DataFrame()  # empty if not found