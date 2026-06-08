# src/analysis/bucket_analyzer.py
"""
Bucket-level discrepancy analysis for prediction vs. reality tracking.
"""
import pandas as pd
import numpy as np
import os
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional


class BucketDiscrepancyAnalyzer:
    """
    Analyzes and tracks bucket-level prediction vs. reality discrepancies.
    """

    def __init__(self, data_dir: str = "data"):
        self.processed_dir = Path(data_dir) / "processed"
        self.discrepancy_file = self.processed_dir / "bucket_discrepancies.csv"
        self.stats_file = self.processed_dir / "bucket_stats.json"
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        # Initialize cumulative statistics
        self.bucket_stats = self._load_stats()

    def _load_stats(self) -> Dict:
        """Load cumulative bucket statistics"""
        if self.stats_file.exists():
            try:
                with open(self.stats_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                print(f"Error loading bucket stats: {e}")
                return self._get_empty_stats()
        return self._get_empty_stats()

    def _get_empty_stats(self) -> Dict:
        """Get empty statistics structure"""
        return {
            'total_sessions': 0,
            'bucket_accuracy': {str(i): {'correct': 0, 'total': 0} for i in range(6)},
            'posterior_confidence': {
                'high_confidence': 0,
                'low_confidence': 0,
                'total_predictions': 0
            },
            'd_vector_accuracy': {
                'exact_match': 0,
                'close_match': 0,  # within 1 ball per bucket
                'total': 0
            }
        }

    def _save_stats(self):
        """Save cumulative statistics"""
        try:
            with open(self.stats_file, 'w') as f:
                json.dump(self.bucket_stats, f, indent=2)
        except Exception as e:
            print(f"Error saving bucket stats: {e}")

    def compute_bucket_discrepancy(self,
                                   s_prior: np.ndarray,
                                   predicted_s_posterior: Optional[np.ndarray],
                                   predicted_d_vector: Optional[np.ndarray],
                                   real_s_posterior: np.ndarray,
                                   real_d_vector: np.ndarray,
                                   confidence: float,
                                   draw_date: str,
                                   period: str,
                                   machine: str,
                                   ball_set: str) -> Dict:
        """
        Compute comprehensive bucket-level discrepancy report.
        """
        # Initialize discrepancy record
        discrepancy = {
            'draw_date': draw_date,
            'period': period,
            'machine': machine,
            'ball_set': ball_set,
            's_prior_0': int(s_prior[0]),
            's_prior_1': int(s_prior[1]),
            's_prior_2': int(s_prior[2]),
            's_prior_3': int(s_prior[3]),
            's_prior_4': int(s_prior[4]),
            'real_s_posterior_0': int(real_s_posterior[0]),
            'real_s_posterior_1': int(real_s_posterior[1]),
            'real_s_posterior_2': int(real_s_posterior[2]),
            'real_s_posterior_3': int(real_s_posterior[3]),
            'real_s_posterior_4': int(real_s_posterior[4]),
            'real_s_posterior_5': int(real_s_posterior[5]),
            'real_d_vector_0': int(real_d_vector[0]),
            'real_d_vector_1': int(real_d_vector[1]),
            'real_d_vector_2': int(real_d_vector[2]),
            'real_d_vector_3': int(real_d_vector[3]),
            'real_d_vector_4': int(real_d_vector[4]),
            'prediction_confidence': float(confidence),
            'prediction_successful': bool(predicted_s_posterior is not None),
            'bucket_accuracy_score': 0.0,
            'd_vector_accuracy_score': 0.0,
            'posterior_l1_distance': 0.0,
            'd_vector_l1_distance': 0.0,
            'high_confidence_prediction': confidence >= 0.8,
            'd_vector_exact_match': False,
            'd_vector_close_match': False
        }

        if predicted_s_posterior is not None and predicted_d_vector is not None:
            # Compute posterior L1 distance
            posterior_l1 = np.sum(np.abs(predicted_s_posterior - real_s_posterior))
            discrepancy['posterior_l1_distance'] = float(posterior_l1)

            # Compute d_vector L1 distance
            d_l1 = np.sum(np.abs(predicted_d_vector - real_d_vector))
            discrepancy['d_vector_l1_distance'] = float(d_l1)

            # Compute bucket accuracy (per bucket)
            bucket_correct = 0
            for i in range(6):
                if predicted_s_posterior[i] == real_s_posterior[i]:
                    bucket_correct += 1
            discrepancy['bucket_accuracy_score'] = bucket_correct / 6.0

            # Compute d_vector accuracy
            d_correct = 0
            for i in range(5):
                if predicted_d_vector[i] == real_d_vector[i]:
                    d_correct += 1
            discrepancy['d_vector_accuracy_score'] = d_correct / 5.0

            # Check exact and close matches
            if np.array_equal(predicted_d_vector, real_d_vector):
                discrepancy['d_vector_exact_match'] = True

            # Close match: within 1 ball per bucket
            if np.all(np.abs(predicted_d_vector - real_d_vector) <= 1):
                discrepancy['d_vector_close_match'] = True

        return discrepancy

    def update_cumulative_stats(self, discrepancy: Dict):
        """Update cumulative statistics based on discrepancy record"""
        self.bucket_stats['total_sessions'] += 1

        # Update posterior confidence stats
        self.bucket_stats['posterior_confidence']['total_predictions'] += 1
        if discrepancy['high_confidence_prediction']:
            self.bucket_stats['posterior_confidence']['high_confidence'] += 1
        else:
            self.bucket_stats['posterior_confidence']['low_confidence'] += 1

        if discrepancy['prediction_successful']:
            # Update d_vector accuracy stats
            self.bucket_stats['d_vector_accuracy']['total'] += 1
            if discrepancy['d_vector_exact_match']:
                self.bucket_stats['d_vector_accuracy']['exact_match'] += 1
            if discrepancy['d_vector_close_match']:
                self.bucket_stats['d_vector_accuracy']['close_match'] += 1

            # Update bucket accuracy (only for successful predictions)
            for i in range(6):
                bucket_key = str(i)
                self.bucket_stats['bucket_accuracy'][bucket_key]['total'] += 1
                # We don't track per-bucket correctness here since we only have overall accuracy

        self._save_stats()

    def save_discrepancy_record(self, discrepancy: Dict):
        """Save single discrepancy record incrementally"""
        df = pd.DataFrame([discrepancy])

        if self.discrepancy_file.exists():
            # Append to existing file
            df.to_csv(self.discrepancy_file, mode='a', header=False, index=False)
        else:
            # Create new file
            df.to_csv(self.discrepancy_file, index=False)

    def get_discrepancy_summary(self) -> Dict:
        """Get summary statistics for monitoring"""
        if self.bucket_stats['total_sessions'] == 0:
            return {
                'total_sessions': 0,
                'high_confidence_rate': 0.0,
                'd_vector_exact_match_rate': 0.0,
                'd_vector_close_match_rate': 0.0,
                'avg_posterior_l1_distance': 0.0,
                'avg_d_vector_l1_distance': 0.0
            }

        total_preds = self.bucket_stats['posterior_confidence']['total_predictions']
        high_conf_rate = (self.bucket_stats['posterior_confidence']['high_confidence'] /
                          total_preds) if total_preds > 0 else 0.0

        d_total = self.bucket_stats['d_vector_accuracy']['total']
        exact_rate = (self.bucket_stats['d_vector_accuracy']['exact_match'] /
                      d_total) if d_total > 0 else 0.0
        close_rate = (self.bucket_stats['d_vector_accuracy']['close_match'] /
                      d_total) if d_total > 0 else 0.0

        # Load recent discrepancies to compute average distances
        avg_posterior_l1 = 0.0
        avg_d_vector_l1 = 0.0

        if self.discrepancy_file.exists():
            try:
                df = pd.read_csv(self.discrepancy_file)
                if not df.empty:
                    avg_posterior_l1 = df['posterior_l1_distance'].mean()
                    avg_d_vector_l1 = df['d_vector_l1_distance'].mean()
            except Exception:
                pass

        return {
            'total_sessions': self.bucket_stats['total_sessions'],
            'high_confidence_rate': high_conf_rate,
            'd_vector_exact_match_rate': exact_rate,
            'd_vector_close_match_rate': close_rate,
            'avg_posterior_l1_distance': avg_posterior_l1,
            'avg_d_vector_l1_distance': avg_d_vector_l1
        }

    def load_discrepancies(self,
                           start_date: Optional[str] = None,
                           end_date: Optional[str] = None,
                           limit: int = 1000) -> List[Dict]:
        """Load discrepancy records with optional filtering"""
        if not self.discrepancy_file.exists():
            return []

        try:
            df = pd.read_csv(self.discrepancy_file)

            if start_date:
                df = df[df['draw_date'] >= start_date]
            if end_date:
                df = df[df['draw_date'] <= end_date]

            df = df.sort_values('draw_date', ascending=False)
            df = df.head(limit)

            return df.to_dict('records')
        except Exception as e:
            print(f"Error loading discrepancies: {e}")
            return []