# src/init_data.py
"""Initialize all data files for the first time."""
import os
import requests
import pandas as pd
from pathlib import Path

# Project setup
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# Texas Lottery URLs
URLS = {
    "morning_win": "https://www.texaslottery.com/export/sites/lottery/Games/All_or_Nothing/Winning_Numbers/allornothingmorning.csv",
    "morning_pre": "https://www.texaslottery.com/export/sites/lottery/Games/All_or_Nothing/allornothingmorningpretest.csv",
    "day_win": "https://www.texaslottery.com/export/sites/lottery/Games/All_or_Nothing/Winning_Numbers/allornothingday.csv",
    "day_pre": "https://www.texaslottery.com/export/sites/lottery/Games/All_or_Nothing/allornothingdaypretest.csv",
    "evening_win": "https://www.texaslottery.com/export/sites/lottery/Games/All_or_Nothing/Winning_Numbers/allornothingevening.csv",
    "evening_pre": "https://www.texaslottery.com/export/sites/lottery/Games/All_or_Nothing/allornothingeveningpretest.csv",
    "night_win": "https://www.texaslottery.com/export/sites/lottery/Games/All_or_Nothing/Winning_Numbers/allornothingnight.csv",
    # ✅ Night
    "night_pre": "https://www.texaslottery.com/export/sites/lottery/Games/All_or_Nothing/allornothingnightpretest.csv"
    # ✅ Night
}


def fetch_csv(url: str, filename: str):
    """Fetch and save a CSV file."""
    try:
        print(f"📥 Downloading {filename}...")
        response = requests.get(url, headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        }, timeout=30)
        response.raise_for_status()

        # Save to raw directory
        filepath = RAW_DIR / filename
        with open(filepath, 'w') as f:
            f.write(response.text)
        print(f"✅ Saved {filename}")

        # Verify it's valid CSV
        df = pd.read_csv(filepath)
        print(f"   Rows: {len(df)}")

    except Exception as e:
        print(f"❌ Failed to download {filename}: {e}")


def main():
    """Download all initial data files."""
    print("🚀 Initializing Texas AON data...")

    # Download all files
    for key, url in URLS.items():
        filename = f"{key.replace('_', '_')}.csv"
        fetch_csv(url, filename)

    print("\n✅ Initial data setup complete!")
    print(f"📁 Files saved to: {RAW_DIR.absolute()}")


if __name__ == "__main__":
    main()