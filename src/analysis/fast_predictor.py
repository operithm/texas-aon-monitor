# src/analysis/fast_predictor.py
import numpy as np
from typing import List
from .base_predictor import BasePredictor
from ..utils.number_converter import binary_to_numbers


def get_confidence_score(p: list) -> float:
    """
    Calculate confidence score based on probability spread.
    Higher = more confident predictions.
    """
    p = np.array(p)
    std_dev = np.std(p)
    # Normalize to 0-1 scale (higher std = higher confidence)
    return min(std_dev / 0.3, 1.0)  # 0.3 is max expected std for strong bias


class FastPredictor(BasePredictor):
    """Deterministic predictor using top/bottom-12 with perturbations."""

    def __init__(self, seed: int = 42):
        self.seed = seed

    def predict_all(self, p: list, top_k: int = 5) -> List[str]:
        return self._predict_direction(p, top_k, reverse=True)

    def predict_nothing(self, p: list, top_k: int = 5) -> List[str]:
        return self._predict_direction(p, top_k, reverse=False)

    # Add to FastPredictor class

    def predict_with_confidence(self, p: list, top_k: int = 5) -> tuple:
        """Return predictions with confidence score."""
        all_preds = self.predict_all(p, top_k)
        nothing_preds = self.predict_nothing(p, top_k)
        confidence = get_confidence_score(p)
        return all_preds, nothing_preds, confidence

    def _predict_direction(self, p: list, top_k: int, reverse: bool) -> List[str]:
        np.random.seed(self.seed)
        p = np.array(p)
        predictions = []

        # Base indices
        if reverse:
            base_indices = np.argsort(-p)[:12]  # top-12
        else:
            base_indices = np.argsort(p)[:12]  # bottom-12

        for i in range(top_k):
            if i == 0:
                combo = base_indices.copy()
            else:
                combo = base_indices.copy()
                # Perturb with 1-2 swaps
                num_swaps = np.random.choice([1, 2])
                for _ in range(num_swaps):
                    if len(combo) > 1:
                        idx1, idx2 = np.random.choice(len(combo), 2, replace=False)
                        combo[idx1], combo[idx2] = combo[idx2], combo[idx1]

            # Convert to binary string
            binary_vec = np.zeros(24, dtype=int)
            binary_vec[combo] = 1
            predictions.append(binary_to_numbers(binary_vec))

        return predictions