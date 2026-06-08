# src/analysis/reward_service.py
"""
Reward service for accessing historical prediction and reward data.
"""
import pandas as pd
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional


class RewardService:
    def __init__(self, data_dir: str = "data"):
        self.processed_dir = os.path.join(data_dir, "processed")
        self.predictions_file = os.path.join(self.processed_dir, "predictions.csv")
        self.performance_file = os.path.join(self.processed_dir, "performance.csv")

    def load_predictions(self) -> pd.DataFrame:
        """Load predictions dataframe"""
        if not os.path.exists(self.predictions_file):
            return pd.DataFrame()

        try:
            df = pd.read_csv(self.predictions_file)
            df['draw_date'] = pd.to_datetime(df['draw_date'])
            return df
        except Exception as e:
            print(f"Error loading predictions: {e}")
            return pd.DataFrame()

    def load_performance(self) -> pd.DataFrame:
        """Load performance dataframe"""
        if not os.path.exists(self.performance_file):
            return pd.DataFrame()

        try:
            df = pd.read_csv(self.performance_file)
            df['draw_date'] = pd.to_datetime(df['draw_date'])
            return df
        except Exception as e:
            print(f"Error loading performance: {e}")
            return pd.DataFrame()

    def get_predictions_by_date_range(self,
                                      start_date: Optional[str] = None,
                                      end_date: Optional[str] = None,
                                      period: Optional[str] = None,
                                      machine: Optional[str] = None,
                                      ball_set: Optional[str] = None,
                                      limit: int = 1000) -> List[Dict]:
        """
        Get predictions within date range with optional filters.

        Args:
            start_date: YYYY-MM-DD format
            end_date: YYYY-MM-DD format
            period: 'Morning', 'Day', 'Evening', 'Night'
            machine: Machine ID (e.g., 'M1')
            ball_set: Ball set ID (e.g., '101')
            limit: Maximum number of records to return

        Returns:
            List of prediction records as dictionaries
        """
        df = self.load_predictions()
        if df.empty:
            return []

        # Apply date filters
        if start_date:
            df = df[df['draw_date'] >= pd.to_datetime(start_date)]
        if end_date:
            df = df[df['draw_date'] <= pd.to_datetime(end_date)]

        # Apply other filters
        if period:
            df = df[df['period'].str.lower() == period.lower()]
        if machine:
            df = df[df['machine'].str.contains(machine, na=False)]
        if ball_set:
            df = df[df['ball_set'].str.contains(ball_set, na=False)]

        # Sort by date (newest first)
        df = df.sort_values('draw_date', ascending=False)

        # Limit results
        df = df.head(limit)

        # Convert to list of dictionaries
        records = df.to_dict('records')
        return records

    def get_performance_summary(self,
                                start_date: Optional[str] = None,
                                end_date: Optional[str] = None) -> Dict:
        """Get performance summary statistics"""
        perf_df = self.load_performance()
        if perf_df.empty:
            return self._empty_summary()

        # Apply date filters
        if start_date:
            perf_df = perf_df[perf_df['draw_date'] >= pd.to_datetime(start_date)]
        if end_date:
            perf_df = perf_df[perf_df['draw_date'] <= pd.to_datetime(end_date)]

        if perf_df.empty:
            return self._empty_summary()

        total_sessions = len(perf_df)
        total_prize = perf_df['total_prize'].sum()
        total_cost = total_sessions * 20
        total_net_gain = perf_df['net_gain'].sum()
        avg_net_gain = total_net_gain / total_sessions if total_sessions > 0 else 0

        # Prize breakdown
        pred_df = self.load_predictions()
        if not pred_df.empty:
            if start_date:
                pred_df = pred_df[pred_df['draw_date'] >= pd.to_datetime(start_date)]
            if end_date:
                pred_df = pred_df[pred_df['draw_date'] <= pd.to_datetime(end_date)]

            jackpot_count = pred_df['jackpot_250k_count'].sum()
            prize_500_count = pred_df['prize_500_count'].sum()
            prize_50_count = pred_df['prize_50_count'].sum()
            prize_10_count = pred_df['prize_10_count'].sum()
            prize_2_count = pred_df['prize_2_count'].sum()
        else:
            jackpot_count = prize_500_count = prize_50_count = prize_10_count = prize_2_count = 0

        return {
            'total_sessions': total_sessions,
            'total_prize': float(total_prize),
            'total_cost': total_cost,
            'total_net_gain': float(total_net_gain),
            'avg_net_gain_per_session': float(avg_net_gain),
            'roi_percentage': (total_net_gain / total_cost * 100) if total_cost > 0 else 0,
            'jackpot_wins': int(jackpot_count),
            'prize_500_wins': int(prize_500_count),
            'prize_50_wins': int(prize_50_count),
            'prize_10_wins': int(prize_10_count),
            'prize_2_wins': int(prize_2_count),
            'date_range': {
                'start': start_date or perf_df['draw_date'].min().strftime('%Y-%m-%d'),
                'end': end_date or perf_df['draw_date'].max().strftime('%Y-%m-%d')
            }
        }

    def _empty_summary(self) -> Dict:
        """Return empty summary"""
        return {
            'total_sessions': 0,
            'total_prize': 0.0,
            'total_cost': 0,
            'total_net_gain': 0.0,
            'avg_net_gain_per_session': 0.0,
            'roi_percentage': 0.0,
            'jackpot_wins': 0,
            'prize_500_wins': 0,
            'prize_50_wins': 0,
            'prize_10_wins': 0,
            'prize_2_wins': 0,
            'date_range': {'start': 'N/A', 'end': 'N/A'}
        }

    def get_best_performing_sessions(self, limit: int = 10) -> List[Dict]:
        """Get sessions with highest net gain"""
        df = self.load_predictions()
        if df.empty:
            return []

        df = df.sort_values('net_gain', ascending=False)
        return df.head(limit).to_dict('records')

    def get_worst_performing_sessions(self, limit: int = 10) -> List[Dict]:
        """Get sessions with lowest net gain"""
        df = self.load_predictions()
        if df.empty:
            return []

        df = df.sort_values('net_gain', ascending=True)
        return df.head(limit).to_dict('records')