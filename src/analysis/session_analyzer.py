# src/analysis/session_analyzer.py
import pandas as pd
import numpy as np
from src.data.storage import DataStorage
from config.settings import MIN_SESSIONS_FOR_ALERT

def numbers_to_binary(nums_str):
    nums = list(map(int, nums_str.split()))
    vec = np.zeros(24, dtype=int)
    vec[np.array(nums) - 1] = 1
    return vec

def detect_new_sessions():
    """Find sessions not yet processed"""
    storage = DataStorage()
    win_morning = storage.load_dataframe("morning_win.csv")
    pre_morning = storage.load_dataframe("morning_pre.csv")
    # ... merge logic (similar to before)
    # Return new_sessions_df with 'processed' flag
    return pd.DataFrame()  # placeholder