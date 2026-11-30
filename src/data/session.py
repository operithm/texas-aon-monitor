# src/data/session.py
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional
import pandas as pd


@dataclass
class Session:
    """Encapsulates a lottery session with all its properties."""
    draw_date: datetime
    name: str  # Morning, Day, Evening, Night
    period_type: str  # morning, day, evening, night
    draw_time: str  # "10:00", "12:27", etc.
    machine: Optional[str] = None
    ball_set: Optional[str] = None
    pretests: List[str] = None  # List of 4 pre-test number strings
    winning_numbers: Optional[str] = None
    predictions: dict = None  # Prediction results

    def __post_init__(self):
        if self.pretests is None:
            self.pretests = []
        if self.predictions is None:
            self.predictions = {}

    @property
    def draw_date_str(self) -> str:
        return self.draw_date.strftime('%Y-%m-%d')

    @property
    def is_lottery_day(self) -> bool:
        """Monday-Saturday only (0=Monday, 6=Sunday)"""
        return self.draw_date.weekday() < 6

    def has_complete_pretests(self) -> bool:
        """Check if session has 4 pre-tests."""
        return len(self.pretests) >= 4

    def calculate_prediction_accuracy(self) -> dict:
        """Calculate accuracy of predictions vs actual draw."""
        if not self.winning_numbers or not self.predictions:
            return {}

        try:
            true_set = set(map(int, self.winning_numbers.split()))
            accuracy = {}

            # Check All predictions
            for i in range(1, 6):
                pred_key = f'Top_Prediction_All_{i}'
                if pred_key in self.predictions and self.predictions[pred_key]:
                    pred_set = set(map(int, self.predictions[pred_key].split()))
                    overlap = len(true_set & pred_set)
                    accuracy[f'all_{i}_match'] = overlap
                    accuracy[f'all_{i}_win'] = overlap == 12

            # Check Nothing predictions
            for i in range(1, 6):
                pred_key = f'Top_Prediction_Nothing_{i}'
                if pred_key in self.predictions and self.predictions[pred_key]:
                    pred_set = set(map(int, self.predictions[pred_key].split()))
                    overlap = len(true_set & pred_set)
                    accuracy[f'nothing_{i}_match'] = overlap
                    accuracy[f'nothing_{i}_win'] = overlap == 0

            return accuracy

        except Exception as e:
            print(f"Error calculating accuracy: {e}")
            return {}

    def to_dict(self) -> dict:
        """Convert session to dictionary for saving."""
        return {
            'draw_date': self.draw_date_str,
            'name': self.name,
            'period_type': self.period_type,
            'draw_time': self.draw_time,
            'machine': self.machine,
            'ball_set': self.ball_set,
            'winning_numbers': self.winning_numbers,
            **self.predictions
        }