# src/analysis/mcmc_predictor.py
import numpy as np
from typing import List, Tuple
from .base_predictor import BasePredictor
from ..utils.number_converter import binary_to_numbers


class MCMCPredictor(BasePredictor):
    """MCMC-based predictor with confidence scoring."""

    def __init__(self, n_samples: int = 3000, seed: int = 42):
        self.n_samples = n_samples
        self.seed = seed
        # Store internal state for confidence calculation
        self._last_samples = None
        self._last_log_probs = None

    def predict_all(self, p: list, top_k: int = 5) -> List[str]:
        predictions, _, _ = self._mcmc_predict_with_stats(p, top_k)
        return predictions

    def predict_nothing(self, p: list, top_k: int = 5) -> List[str]:
        p_complement = [1 - prob for prob in p]
        predictions, _, _ = self._mcmc_predict_with_stats(p_complement, top_k)
        return predictions

    def predict_with_confidence(self, p: list, top_k: int = 5) -> Tuple[List[str], List[str], float]:
        """Return predictions with MCMC-specific confidence score."""
        p = np.array(p)

        # Get "All" predictions
        all_preds, all_samples, all_log_probs = self._mcmc_predict_with_stats(p, top_k)

        # Get "Nothing" predictions
        p_complement = 1 - p
        nothing_preds, nothing_samples, nothing_log_probs = self._mcmc_predict_with_stats(p_complement, top_k)

        # Calculate confidence from "All" predictions (usually more stable)
        confidence = self._calculate_mcmc_confidence(all_samples, all_log_probs, p)

        return all_preds, nothing_preds, confidence

    def _mcmc_predict_with_stats(self, p: list, top_k: int) -> Tuple[List[str], List[np.ndarray], List[float]]:
        """Run MCMC and return predictions + samples + log_probs for confidence calculation."""
        np.random.seed(self.seed)
        p = np.array(p)
        d = len(p)
        k = 12

        # Initialize to top-k
        y = np.zeros(d, dtype=int)
        y[np.argsort(-p)[:k]] = 1

        samples = []
        log_probs = []
        total_steps = self.n_samples * 10

        for t in range(total_steps):
            in_idx = np.where(y == 1)[0]
            out_idx = np.where(y == 0)[0]
            if len(in_idx) == 0 or len(out_idx) == 0:
                break
            i = np.random.choice(in_idx)
            j = np.random.choice(out_idx)

            # Acceptance ratio
            if p[i] == 0 or p[j] == 1:
                ratio = float('inf')
            elif p[i] == 1 or p[j] == 0:
                ratio = 0.0
            else:
                ratio = (p[j] * (1 - p[i])) / (p[i] * (1 - p[j]))

            if np.random.rand() < min(1, ratio):
                y[i], y[j] = 0, 1

            if t % 10 == 0 and len(samples) < self.n_samples:
                samples.append(y.copy())
                logp = np.sum(
                    y * np.log(np.clip(p, 1e-12, 1 - 1e-12)) +
                    (1 - y) * np.log(np.clip(1 - p, 1e-12, 1 - 1e-12))
                )
                log_probs.append(logp)

        # Get top-k predictions
        if not log_probs:
            # Fallback
            top_12 = np.zeros(24, dtype=int)
            top_12[np.argsort(-p)[:12]] = 1
            top_pred = binary_to_numbers(top_12)
            return [top_pred] * top_k, [top_12] * top_k, [0.0] * top_k

        # Sort by log-prob and get top-k
        top_indices = np.argsort(log_probs)[-top_k:][::-1]
        top_combos = [samples[i] for i in top_indices]
        top_log_probs = [log_probs[i] for i in top_indices]
        top_strings = [binary_to_numbers(combo) for combo in top_combos]

        return top_strings, top_combos, top_log_probs

    def _calculate_mcmc_confidence(self, samples: List[np.ndarray], log_probs: List[float], p: np.ndarray) -> float:
        """
        Calculate MCMC confidence score based on:
        1. Top prediction probability mass
        2. Prediction diversity
        3. Sample convergence
        """
        if len(log_probs) < 10:
            return 0.1  # Very low confidence

        # 1. Top prediction probability mass (normalized log-prob)
        max_log_prob = max(log_probs)
        min_log_prob = min(log_probs)
        if max_log_prob == min_log_prob:
            prob_mass = 1.0
        else:
            # Use softmax to get probability of top prediction
            log_probs_norm = np.array(log_probs) - max_log_prob
            probs = np.exp(log_probs_norm)
            probs = probs / np.sum(probs)
            prob_mass = probs[np.argmax(log_probs)] if len(probs) > 0 else 0.5

        # 2. Prediction diversity (Jaccard similarity between top predictions)
        if len(samples) >= 2:
            top_k_for_diversity = min(3, len(samples))
            diversity_scores = []
            for i in range(top_k_for_diversity):
                for j in range(i + 1, top_k_for_diversity):
                    set_i = set(np.where(samples[i] == 1)[0])
                    set_j = set(np.where(samples[j] == 1)[0])
                    intersection = len(set_i & set_j)
                    union = len(set_i | set_j)
                    jaccard = intersection / union if union > 0 else 1.0
                    diversity_scores.append(jaccard)

            avg_jaccard = np.mean(diversity_scores) if diversity_scores else 0.5
            diversity_confidence = 1.0 - avg_jaccard  # Higher diversity = lower confidence
        else:
            diversity_confidence = 0.5

        # 3. Convergence indicator (std of log-probs in last half vs first half)
        if len(log_probs) >= 20:
            mid_point = len(log_probs) // 2
            first_half_std = np.std(log_probs[:mid_point])
            last_half_std = np.std(log_probs[mid_point:])
            # Better convergence = lower std in last half
            if first_half_std > 0:
                convergence_ratio = min(last_half_std / first_half_std, 1.0)
                convergence_confidence = 1.0 - convergence_ratio
            else:
                convergence_confidence = 0.5
        else:
            convergence_confidence = 0.3

        # Weighted combination
        confidence = (
                0.5 * prob_mass +
                0.3 * diversity_confidence +
                0.2 * convergence_confidence
        )

        # Normalize and clamp
        confidence = min(max(confidence, 0.0), 1.0)

        # Additional boost for strong bias
        bias_score = np.std(p)
        if bias_score > 0.15:
            confidence = min(confidence * 1.2, 1.0)

        return confidence