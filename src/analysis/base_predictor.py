# src/analysis/base_predictor.py
from abc import ABC, abstractmethod
from typing import List, Tuple


class BasePredictor(ABC):
    """Abstract base class for predictors."""

    @abstractmethod
    def predict_all(self, p: list, top_k: int = 5) -> List[str]:
        """Predict top-k 'All' combinations (match all 12)."""
        pass

    @abstractmethod
    def predict_nothing(self, p: list, top_k: int = 5) -> List[str]:
        """Predict top-k 'Nothing' combinations (match none)."""
        pass

    def predict_with_confidence(self, p: list, top_k: int = 5) -> Tuple[List[str], List[str], float]:
        """
        Optional method to return predictions with confidence score.
        Default implementation for backward compatibility.
        """
        all_preds = self.predict_all(p, top_k)
        nothing_preds = self.predict_nothing(p, top_k)
        # Fallback confidence based on bias
        import numpy as np
        confidence = min(np.std(p) / 0.3, 1.0)
        return all_preds, nothing_preds, confidence