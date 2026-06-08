# src/main.py
import logging
from src.data.downloader import DataDownloader
from src.analysis.session_analyzer import detect_new_sessions
from src.analysis.significance_tester import test_bias_for_session
from src.alerts.email_notifier import send_email_alert
from src.alerts.sms_notifier import send_sms_alert
from src.data.storage import DataStorage

logging.basicConfig(level=logging.INFO)


def main():
    downloader = DataDownloader()
    storage = DataStorage()

    # Step 1: Update data
    downloader.update_datasets()

    # Step 2: Find new sessions
    new_sessions = detect_new_sessions()

    # Step 3: Analyze & alert
    for _, session in new_sessions.iterrows():
        if test_bias_for_session(session, storage.load_dataframe("all_sessions.csv")):
            msg = f"🚨 Bias detected! Date: {session['Draw_Date']}, Machine: {session['Machine']}"
            send_email_alert("Lottery Bias Alert", msg)
            send_sms_alert(msg)

    logging.info("Run completed.")


if __name__ == "__main__":
    main()