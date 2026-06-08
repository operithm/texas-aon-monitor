# src/analysis/multi_level_learner.py
import pickle
import numpy as np
import pandas as pd
import logging
from pathlib import Path
from itertools import combinations
from typing import Dict, List, Tuple, Optional
import os

# Configuration
DATA_DIR = Path(__file__).parent.parent.parent / "data"
DEFAULT_MODEL_STATE_PATH = DATA_DIR / "processed" / "multi_level_state.pkl"
logger = logging.getLogger(__name__)


class MultiLevelCategoricalLearner:
    """
    Production-ready multi-level categorical transition model for Texas All or Nothing.

    Architecture:
    Level 3: Bucket-level GMM (regimes)
    Level 2: Within-bucket pairwise interactions
    Level 1: Individual ball transition probabilities
    """

    def __init__(self, save_path=None, n_regimes=2, alpha_prior=2.0, min_transition_count=5):
        """
        Initialize multi-level learner.

        Args:
            save_path: Path to save model state (string or Path object)
            n_regimes: Number of hardware regimes to model
            alpha_prior: Beta prior strength for individual transitions
            min_transition_count: Minimum count to consider a transition reliable
        """
        # Handle save_path properly
        if save_path is None:
            self.save_path = DEFAULT_MODEL_STATE_PATH
        elif isinstance(save_path, str):
            self.save_path = Path(save_path)
        else:
            self.save_path = save_path  # Assume it's already a Path object

        self.n_regimes = n_regimes
        self.alpha_prior = alpha_prior
        self.min_transition_count = min_transition_count
        self.state = self._load_state()

        if not self.state:
            self._initialize_state()

        logger.info(f"Initialized Multi-Level Categorical Learner with {self.n_regimes} regimes")

    def _initialize_state(self):
        """Initialize empty state structure"""
        self.state = {
            'regimes': {},
            'global_transitions': {},  # For fallback when regimes are sparse
            'pairwise_interactions': np.zeros((24, 24)),
            'session_count': 0,
            'regime_history': []
        }

        # Initialize regimes
        for k in range(self.n_regimes):
            regime_name = f"regime_{k}"
            self.state['regimes'][regime_name] = {
                'bucket_transitions': {},  # s_prior -> s_posterior counts
                'ball_transitions': self._init_ball_transitions(),
                'session_count': 0
            }

    def _init_ball_transitions(self) -> Dict:
        """Initialize ball transition structure"""
        transitions = {}
        for ball in range(24):
            ball_name = f"ball_{ball}"
            transitions[ball_name] = {}
            for s in range(5):  # pre-test counts 0-4
                transitions[ball_name][f"count_{s}"] = {'drawn': 0, 'total': 0}
        return transitions

    def _load_state(self) -> dict:
        """Load state from disk"""
        # Ensure save_path is a Path object
        if not isinstance(self.save_path, Path):
            self.save_path = Path(self.save_path)

        if self.save_path.exists():
            try:
                with open(self.save_path, 'rb') as f:
                    state = pickle.load(f)
                # Ensure pairwise matrix exists
                if 'pairwise_interactions' not in state:
                    state['pairwise_interactions'] = np.zeros((24, 24))
                logger.info(f"Loaded model state from {self.save_path}")
                return state
            except Exception as e:
                logger.error(f"Failed to load model state: {e}. Starting fresh.")
        return {}

    def _save_state(self):
        """Save state to disk"""
        try:
            # Ensure save_path is a Path object
            if not isinstance(self.save_path, Path):
                self.save_path = Path(self.save_path)

            # Ensure directory exists
            self.save_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.save_path, 'wb') as f:
                pickle.dump(self.state, f)
            logger.debug(f"Saved model state to {self.save_path}")
        except Exception as e:
            logger.error(f"Failed to save model state: {e}")

    def _encode_state(self, s_vector: np.ndarray) -> str:
        """Encode state vector to string key"""
        return "_".join(map(str, s_vector.astype(int)))

    def _decode_state(self, s_string: str) -> np.ndarray:
        """Decode state string to vector"""
        return np.array(list(map(int, s_string.split("_"))))

    def compute_bucket_transition(self, pre_test_counts: np.ndarray,
                                  official_draw: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute bucket-level transition for a session.

        Returns:
            s_prior: [s0, s1, s2, s3, s4]
            s_posterior: [s'0, s'1, s'2, s'3, s'4, s'5]
            d_vector: [d0, d1, d2, d3, d4] (drawn from each bucket)
        """
        # Count prior bucket distribution
        s_prior = np.zeros(5, dtype=int)
        for count in pre_test_counts:
            s_prior[min(max(int(count), 0), 4)] += 1

        # Count drawn from each bucket
        d_vector = np.zeros(5, dtype=int)
        for pre_count, drawn in zip(pre_test_counts, official_draw):
            if drawn:
                d_vector[min(max(int(pre_count), 0), 4)] += 1

        # Compute posterior distribution
        s_posterior = np.zeros(6, dtype=int)
        s_posterior[0] = s_prior[0] - d_vector[0]
        s_posterior[1] = d_vector[0] + (s_prior[1] - d_vector[1])
        s_posterior[2] = d_vector[1] + (s_prior[2] - d_vector[2])
        s_posterior[3] = d_vector[2] + (s_prior[3] - d_vector[3])
        s_posterior[4] = d_vector[3] + (s_prior[4] - d_vector[4])
        s_posterior[5] = d_vector[4]

        return s_prior, s_posterior, d_vector

    def _get_regime_log_likelihood(self, s_prior: np.ndarray, d_vector: np.ndarray, regime: str) -> float:
        """Compute log-likelihood of transition under regime"""
        state_key = self._encode_state(s_prior)

        if state_key not in self.state['regimes'][regime]['bucket_transitions']:
            return -np.inf

        transitions = self.state['regimes'][regime]['bucket_transitions'][state_key]
        total_count = sum(transitions.values())

        if total_count == 0:
            return -np.inf

        # Compute expected d_vector distribution (simplified: use empirical)
        # For production, you could fit a parametric model
        best_match_score = -np.inf
        for stored_s_post_str, count in transitions.items():
            if count < self.min_transition_count:
                continue
            stored_s_post = self._decode_state(stored_s_post_str)
            # Convert back to d_vector for comparison
            stored_d = self._s_post_to_d_vector(s_prior, stored_s_post)
            if np.array_equal(stored_d, d_vector):
                best_match_score = np.log(count / total_count)
                break

        return best_match_score if best_match_score > -np.inf else np.log(1e-10)

    def _s_post_to_d_vector(self, s_prior: np.ndarray, s_post: np.ndarray) -> np.ndarray:
        """Convert s_posterior back to d_vector"""
        d = np.zeros(5, dtype=int)
        d[4] = s_post[5]
        d[3] = s_post[4] - (s_prior[4] - d[4])
        d[2] = s_post[3] - (s_prior[3] - d[3])
        d[1] = s_post[2] - (s_prior[2] - d[2])
        d[0] = s_post[1] - (s_prior[1] - d[1])
        return d

    def assign_regime(self, s_prior: np.ndarray, d_vector: np.ndarray) -> Tuple[str, List[float]]:
        """Assign session to most likely regime"""
        log_likelihoods = []
        regime_names = list(self.state['regimes'].keys())

        for regime in regime_names:
            logp = self._get_regime_log_likelihood(s_prior, d_vector, regime)
            log_likelihoods.append(logp)

        # Convert to probabilities with numerical stability
        log_likelihoods = np.array(log_likelihoods)
        max_logp = np.max(log_likelihoods)
        if max_logp == -np.inf:
            # All regimes have no data, assign randomly
            probs = np.ones(len(regime_names)) / len(regime_names)
        else:
            log_likelihoods -= max_logp
            probs = np.exp(log_likelihoods)
            probs /= np.sum(probs)

        assigned_regime = regime_names[np.argmax(probs)]
        return assigned_regime, probs.tolist()

    def update_pairwise_interactions(self, official_draw: np.ndarray):
        """Update pairwise interaction matrix"""
        # Simple co-occurrence counting
        for i in range(24):
            for j in range(i + 1, 24):
                if official_draw[i] == 1 and official_draw[j] == 1:
                    # Positive interaction
                    self.state['pairwise_interactions'][i, j] += 0.1
                    self.state['pairwise_interactions'][j, i] += 0.1
                elif official_draw[i] == 1 or official_draw[j] == 1:
                    # Negative interaction (anti-correlation)
                    self.state['pairwise_interactions'][i, j] -= 0.05
                    self.state['pairwise_interactions'][j, i] -= 0.05

        # Apply spatial constraint: only keep interactions for nearby balls
        for i in range(24):
            for j in range(24):
                if abs(i - j) > 3:  # Only allow interactions within distance 3
                    self.state['pairwise_interactions'][i, j] *= 0.1  # heavily penalize

    def update(self, merged_df: pd.DataFrame):
        """
        Update model with new sessions.
        This is the production update method.
        """
        if merged_df.empty:
            return

        updated_regimes = set()
        total_sessions = len(merged_df)

        for _, row in merged_df.iterrows():
            # Extract pre-test counts
            pre_tests = []
            for i in range(1, 5):
                pretest_col = f'pretest_{i}'
                if pretest_col in row:
                    if isinstance(row[pretest_col], (list, np.ndarray)):
                        pre_tests.append(np.array(row[pretest_col]))
                    else:
                        try:
                            # Handle string representation
                            binary_str = str(row[pretest_col]).replace('[', '').replace(']', '')
                            if binary_str.strip():
                                binary_vec = np.array([int(x) for x in binary_str.split()])
                                pre_tests.append(binary_vec)
                            else:
                                pre_tests.append(np.zeros(24))
                        except:
                            pre_tests.append(np.zeros(24))
                else:
                    pre_tests.append(np.zeros(24))

            pre_test_counts = np.sum(pre_tests, axis=0).astype(int)

            # Extract official draw
            if isinstance(row['binary'], (list, np.ndarray)):
                official_draw = np.array(row['binary'])
            else:
                try:
                    binary_str = str(row['binary']).replace('[', '').replace(']', '')
                    if binary_str.strip():
                        official_draw = np.array([int(x) for x in binary_str.split()])
                    else:
                        official_draw = np.zeros(24)
                except:
                    official_draw = np.zeros(24)

            # Compute bucket transition
            s_prior, s_posterior, d_vector = self.compute_bucket_transition(pre_test_counts, official_draw)

            # Assign to regime
            assigned_regime, _ = self.assign_regime(s_prior, d_vector)

            # Update bucket transitions
            state_key = self._encode_state(s_prior)
            s_post_key = self._encode_state(s_posterior)

            if state_key not in self.state['regimes'][assigned_regime]['bucket_transitions']:
                self.state['regimes'][assigned_regime]['bucket_transitions'][state_key] = {}

            if s_post_key not in self.state['regimes'][assigned_regime]['bucket_transitions'][state_key]:
                self.state['regimes'][assigned_regime]['bucket_transitions'][state_key][s_post_key] = 0
            self.state['regimes'][assigned_regime]['bucket_transitions'][state_key][s_post_key] += 1

            # Update ball transitions
            regime_state = self.state['regimes'][assigned_regime]
            for ball in range(24):
                s = int(pre_test_counts[ball])
                s = min(max(s, 0), 4)
                y = int(official_draw[ball])

                ball_name = f"ball_{ball}"
                count_key = f"count_{s}"
                regime_state['ball_transitions'][ball_name][count_key]['total'] += 1
                regime_state['ball_transitions'][ball_name][count_key]['drawn'] += y

            # Update regime stats
            regime_state['session_count'] += 1
            updated_regimes.add(assigned_regime)

            # Update pairwise interactions
            self.update_pairwise_interactions(official_draw)

            self.state['session_count'] += 1

        # Save state
        if updated_regimes:
            self._save_state()
            logger.info(
                f"✅ Updated Multi-Level model for {total_sessions} sessions, regimes: {sorted(updated_regimes)}")

    def _get_ball_transition_prob(self, regime: str, ball: int, pre_test_count: int) -> float:
        """Get individual ball transition probability"""
        ball_name = f"ball_{ball}"
        count_key = f"count_{pre_test_count}"

        if ball_name not in self.state['regimes'][regime]['ball_transitions']:
            return 0.5

        counts = self.state['regimes'][regime]['ball_transitions'][ball_name][count_key]
        drawn = counts['drawn']
        total = counts['total']

        if total == 0:
            return 0.5
        return (self.alpha_prior + drawn) / (2 * self.alpha_prior + total)

    def _sample_valid_d_vectors(self, s_prior: np.ndarray, n_samples: int = 100) -> List[np.ndarray]:
        """Sample valid d_vectors that satisfy constraints"""
        valid_samples = []
        attempts = 0
        max_attempts = n_samples * 20

        while len(valid_samples) < n_samples and attempts < max_attempts:
            # Sample d_i proportional to s_prior[i] (biased toward larger buckets)
            weights = s_prior.astype(float)
            weights[weights == 0] = 1e-6  # avoid zero weights

            # Generate candidate that sums to 12
            d_candidate = np.zeros(5, dtype=int)
            remaining = 12

            # Sample in order of bucket size (largest first)
            bucket_order = np.argsort(-s_prior)
            for i in bucket_order[:-1]:  # all but last bucket
                if remaining <= 0:
                    break
                max_from_bucket = min(s_prior[i], remaining)
                if max_from_bucket > 0:
                    # Sample between 0 and max_from_bucket
                    d_candidate[i] = np.random.randint(0, max_from_bucket + 1)
                    remaining -= d_candidate[i]

            # Assign remaining to last bucket
            last_bucket = bucket_order[-1]
            d_candidate[last_bucket] = min(s_prior[last_bucket], remaining)

            # Verify constraints
            if (np.sum(d_candidate) == 12 and
                    np.all(d_candidate <= s_prior) and
                    np.all(d_candidate >= 0)):
                valid_samples.append(d_candidate)

            attempts += 1

        # If no valid samples, use fallback
        if not valid_samples:
            # Greedy assignment
            d_fallback = np.zeros(5, dtype=int)
            remaining = 12
            for i in range(5):
                take = min(s_prior[i], remaining)
                d_fallback[i] = take
                remaining -= take
                if remaining == 0:
                    break
            valid_samples = [d_fallback]

        return valid_samples[:n_samples]

    def _compute_d_vector_score(self, d_vector: np.ndarray, s_prior: np.ndarray,
                                base_probs: np.ndarray, pre_test_counts: np.ndarray) -> float:
        """Score a d_vector based on individual ball probabilities"""
        score = 0.0

        # Group balls by bucket
        buckets = [[] for _ in range(5)]
        for ball in range(24):
            s = int(pre_test_counts[ball])
            s = min(max(s, 0), 4)
            buckets[s].append(ball)

        # Score each bucket selection
        for i in range(5):
            if d_vector[i] > 0 and len(buckets[i]) > 0:
                # Get probabilities for balls in this bucket
                bucket_probs = [base_probs[ball] for ball in buckets[i]]
                # Take top d_vector[i] probabilities
                top_probs = sorted(bucket_probs, reverse=True)[:d_vector[i]]
                score += sum(np.log(p + 1e-12) for p in top_probs)

        return score

    def _select_balls_from_bucket(self, bucket_balls: List[int], d_i: int,
                                  base_probs: np.ndarray) -> List[int]:
        """Select d_i balls from bucket using pairwise interactions"""
        if d_i == 0 or not bucket_balls:
            return []
        if d_i >= len(bucket_balls):
            return bucket_balls[:d_i]

        # For small buckets, use exact enumeration with pairwise scoring
        if len(bucket_balls) <= 12 and d_i <= 6:
            best_score = -np.inf
            best_selection = bucket_balls[:d_i]

            for combo in combinations(bucket_balls, d_i):
                score = 0.0
                # Individual probabilities
                for ball in combo:
                    p = np.clip(base_probs[ball], 1e-12, 1 - 1e-12)
                    score += np.log(p)
                # Pairwise interactions
                for i_ball in range(len(combo)):
                    for j_ball in range(i_ball + 1, len(combo)):
                        score += self.state['pairwise_interactions'][combo[i_ball], combo[j_ball]]

                if score > best_score:
                    best_score = score
                    best_selection = list(combo)

            return best_selection
        else:
            # For larger buckets, use greedy selection
            bucket_probs = [base_probs[ball] for ball in bucket_balls]
            # Sort by probability (descending)
            sorted_indices = np.argsort(bucket_probs)[::-1]
            return [bucket_balls[i] for i in sorted_indices[:d_i]]

    def generate_predictions(self, pre_test_counts: np.ndarray, n_predictions: int = 10) -> List[List[int]]:
        """
        Generate predictions using full multi-level model.
        Returns list of 12-ball tickets (0-indexed, add 1 for display).
        """
        if self.state['session_count'] == 0:
            # No data, return random tickets
            predictions = []
            for _ in range(n_predictions):
                ticket = np.random.choice(24, 12, replace=False).tolist()
                predictions.append(sorted(ticket))
            return predictions

        # Get base probabilities (average across regimes)
        base_probs = np.zeros(24)
        regime_names = list(self.state['regimes'].keys())
        n_regimes = len(regime_names)

        for ball in range(24):
            s = int(pre_test_counts[ball])
            s = min(max(s, 0), 4)
            total_prob = 0.0
            for regime in regime_names:
                p = self._get_ball_transition_prob(regime, ball, s)
                total_prob += p
            base_probs[ball] = total_prob / n_regimes

        # Compute s_prior
        s_prior = np.zeros(5, dtype=int)
        for count in pre_test_counts:
            s_prior[min(max(int(count), 0), 4)] += 1

        # Sample valid d_vectors
        d_vectors = self._sample_valid_d_vectors(s_prior, n_samples=20)

        # Score and select top d_vectors
        d_scores = []
        for d_vec in d_vectors:
            score = self._compute_d_vector_score(d_vec, s_prior, base_probs, pre_test_counts)
            d_scores.append((score, d_vec))

        # Sort by score and take top 5
        d_scores.sort(key=lambda x: x[0], reverse=True)
        top_d_vectors = [d_vec for _, d_vec in d_scores[:5]]

        predictions = []

        # Generate all-match tickets (5)
        for d_vec in top_d_vectors:
            ticket = []
            # Group balls by bucket
            buckets = [[] for _ in range(5)]
            for ball in range(24):
                s = int(pre_test_counts[ball])
                s = min(max(s, 0), 4)
                buckets[s].append(ball)

            # Select from each bucket with pairwise interactions
            for i in range(5):
                if d_vec[i] > 0:
                    selected = self._select_balls_from_bucket(buckets[i], d_vec[i], base_probs)
                    ticket.extend(selected)

            # Ensure exactly 12 balls
            if len(ticket) > 12:
                ticket = ticket[:12]
            elif len(ticket) < 12:
                # Add most likely remaining balls
                remaining = [b for b in range(24) if b not in ticket]
                if remaining:
                    remaining_probs = [base_probs[b] for b in remaining]
                    additional = [remaining[i] for i in np.argsort(remaining_probs)[-12 + len(ticket):]]
                    ticket.extend(additional)

            predictions.append(sorted(ticket[:12]))

        # Generate none-match tickets (5)
        for d_vec in top_d_vectors[:5]:
            none_ticket = []
            # For none-match: select balls most likely to NOT be drawn
            buckets = [[] for _ in range(5)]
            for ball in range(24):
                s = int(pre_test_counts[ball])
                s = min(max(s, 0), 4)
                buckets[s].append(ball)

            # Select (s_i - d_i) balls with LOWEST base_probs from each bucket
            for i in range(5):
                target_count = len(buckets[i]) - d_vec[i]
                if target_count > 0:
                    if len(buckets[i]) <= target_count:
                        selected = buckets[i]
                    else:
                        # Sort by probability (ascending = least likely to be drawn)
                        bucket_probs = [base_probs[b] for b in buckets[i]]
                        sorted_indices = np.argsort(bucket_probs)
                        selected = [buckets[i][idx] for idx in sorted_indices[:target_count]]
                    none_ticket.extend(selected)

            # Ensure exactly 12 balls (least likely to be drawn)
            if len(none_ticket) > 12:
                # Keep 12 with lowest probabilities
                probs = [base_probs[b] for b in none_ticket]
                sorted_indices = np.argsort(probs)  # ascending
                none_ticket = [none_ticket[i] for i in sorted_indices[:12]]
            elif len(none_ticket) < 12:
                # Add more least likely balls
                remaining = [b for b in range(24) if b not in none_ticket]
                if remaining:
                    remaining_probs = [base_probs[b] for b in remaining]
                    sorted_indices = np.argsort(remaining_probs)
                    additional = [remaining[i] for i in sorted_indices[:12 - len(none_ticket)]]
                    none_ticket.extend(additional)

            predictions.append(sorted(none_ticket[:12]))

        # Ensure we have exactly n_predictions
        while len(predictions) < n_predictions:
            # Add random tickets as fallback
            ticket = np.random.choice(24, 12, replace=False).tolist()
            predictions.append(sorted(ticket))

        return predictions[:n_predictions]

    def get_model_stats(self) -> Dict:
        """Get model statistics for monitoring"""
        stats = {
            'total_sessions': self.state['session_count'],
            'pairwise_interactions_nonzero': np.count_nonzero(self.state['pairwise_interactions']),
            'regimes': {}
        }

        for regime_name, regime_data in self.state['regimes'].items():
            # Count total transitions
            total_transitions = 0
            for s_prior_key, s_post_dict in regime_data['bucket_transitions'].items():
                total_transitions += sum(s_post_dict.values())

            stats['regimes'][regime_name] = {
                'sessions': regime_data['session_count'],
                'bucket_transitions': total_transitions
            }

        return stats

    # Add this method to your MultiLevelCategoricalLearner class

    def get_most_likely_posterior(self, s_prior: np.ndarray, confidence_threshold: float = 0.8) -> Tuple[
        np.ndarray, np.ndarray]:
        """
        Get the most likely posterior state with confidence >= threshold.

        Args:
            s_prior: [s0, s1, s2, s3, s4] prior bucket counts
            confidence_threshold: minimum probability threshold

        Returns:
            (s_posterior, d_vector) or (None, None) if no confident prediction
        """
        state_key = self._encode_state(s_prior)
        best_posterior = None
        best_prob = 0.0
        best_d_vector = None

        # Average across all regimes
        total_transitions = 0
        posterior_counts = {}

        for regime_name in self.state['regimes']:
            regime_transitions = self.state['regimes'][regime_name]['bucket_transitions']
            if state_key in regime_transitions:
                for s_post_key, count in regime_transitions[state_key].items():
                    if s_post_key not in posterior_counts:
                        posterior_counts[s_post_key] = 0
                    posterior_counts[s_post_key] += count
                    total_transitions += count

        if total_transitions == 0:
            return None, None

        # Find most likely posterior
        for s_post_key, count in posterior_counts.items():
            prob = count / total_transitions
            if prob > best_prob:
                best_prob = prob
                best_posterior = self._decode_state(s_post_key)
                best_d_vector = self._s_post_to_d_vector(s_prior, best_posterior)

        # Check confidence threshold
        if best_prob >= confidence_threshold and best_posterior is not None:
            return best_posterior, best_d_vector
        else:
            return None, None

    def get_fallback_d_vector(self, s_prior: np.ndarray) -> np.ndarray:
        """Get fallback d_vector when no confident posterior exists"""
        # Simple heuristic: proportional selection
        d_vector = np.zeros(5, dtype=int)
        total_to_select = 12
        remaining = total_to_select

        # Sort buckets by size (largest first)
        bucket_order = np.argsort(-s_prior)

        for i in bucket_order[:-1]:  # All but last bucket
            if remaining <= 0:
                break
            max_from_bucket = min(s_prior[i], remaining)
            # Bias toward higher pre-test counts
            weight = (i + 1) / 5.0  # buckets 0-4, higher index = more pre-tests
            expected = int(max_from_bucket * weight)
            d_vector[i] = min(max_from_bucket, max(0, expected))
            remaining -= d_vector[i]

        # Assign remaining to last bucket
        last_bucket = bucket_order[-1]
        d_vector[last_bucket] = min(s_prior[last_bucket], remaining)

        # Ensure sum is exactly 12
        current_sum = np.sum(d_vector)
        if current_sum < 12:
            # Distribute remaining
            remaining = 12 - current_sum
            for i in range(5):
                if remaining <= 0:
                    break
                if s_prior[i] > d_vector[i]:
                    add = min(s_prior[i] - d_vector[i], remaining)
                    d_vector[i] += add
                    remaining -= add
        elif current_sum > 12:
            # Remove excess
            excess = current_sum - 12
            for i in range(4, -1, -1):  # Start from highest bucket
                if excess <= 0:
                    break
                if d_vector[i] > 0:
                    remove = min(d_vector[i], excess)
                    d_vector[i] -= remove
                    excess -= remove

        return d_vector

    def select_best_combination_from_bucket(self, bucket_balls: List[int], k: int,
                                            base_probs: np.ndarray) -> List[int]:
        """
        Select the best combination of k balls from bucket using pairwise interactions.

        Args:
            bucket_balls: List of ball indices in this bucket
            k: Number of balls to select
            base_probs: Individual ball probabilities

        Returns:
            List of k selected ball indices
        """
        if k == 0 or not bucket_balls:
            return []
        if k >= len(bucket_balls):
            return bucket_balls

        n = len(bucket_balls)

        # For small buckets, enumerate all combinations
        if n <= 12 and k <= 6:
            best_score = -np.inf
            best_combination = bucket_balls[:k]

            for combo in combinations(bucket_balls, k):
                score = self._compute_combination_score(combo, base_probs)
                if score > best_score:
                    best_score = score
                    best_combination = list(combo)

            return best_combination
        else:
            # For larger buckets, use greedy with local search
            return self._greedy_with_pairwise(bucket_balls, k, base_probs)

    def _compute_combination_score(self, balls: List[int], base_probs: np.ndarray) -> float:
        """Compute joint probability score for a combination"""
        score = 0.0
        eps = 1e-12

        # Individual probabilities
        for ball in balls:
            p = np.clip(base_probs[ball], eps, 1 - eps)
            score += np.log(p)

        # Pairwise interactions
        for i in range(len(balls)):
            for j in range(i + 1, len(balls)):
                score += self.state['pairwise_interactions'][balls[i], balls[j]]

        return score

    def _greedy_with_pairwise(self, bucket_balls: List[int], k: int, base_probs: np.ndarray) -> List[int]:
        """Greedy selection with pairwise refinement"""
        # Start with top-k by individual probability
        bucket_probs = [base_probs[ball] for ball in bucket_balls]
        sorted_indices = np.argsort(bucket_probs)[::-1]  # descending
        current_selection = [bucket_balls[i] for i in sorted_indices[:k]]

        # Local search: try swapping one ball at a time
        improved = True
        while improved:
            improved = False
            current_score = self._compute_combination_score(current_selection, base_probs)

            for i in range(k):
                current_ball = current_selection[i]
                for candidate_ball in bucket_balls:
                    if candidate_ball in current_selection:
                        continue

                    # Try swap
                    new_selection = current_selection.copy()
                    new_selection[i] = candidate_ball
                    new_score = self._compute_combination_score(new_selection, base_probs)

                    if new_score > current_score:
                        current_selection = new_selection
                        current_score = new_score
                        improved = True
                        break
                if improved:
                    break

        return current_selection

    def generate_constrained_predictions(self, pre_test_counts: np.ndarray, n_predictions: int = 10) -> List[List[int]]:
        """
        Generate predictions using the refined bucket-constrained algorithm.
        """
        if self.state['session_count'] == 0:
            # Fallback to random
            predictions = []
            for _ in range(n_predictions):
                ticket = np.random.choice(24, 12, replace=False).tolist()
                predictions.append(sorted(ticket))
            return predictions

        # Get base probabilities
        base_probs = self._get_base_probabilities(pre_test_counts)

        # Compute s_prior
        s_prior = np.zeros(5, dtype=int)
        for count in pre_test_counts:
            s_prior[min(max(int(count), 0), 4)] += 1

        # Step 1: Get most likely posterior with 80% confidence
        s_posterior, d_vector = self.get_most_likely_posterior(s_prior, confidence_threshold=0.8)

        if d_vector is None:
            # Fallback if no confident prediction
            d_vector = self.get_fallback_d_vector(s_prior)

        # Validate d_vector constraints
        if np.sum(d_vector) != 12 or np.any(d_vector > s_prior) or np.any(d_vector < 0):
            # Fix invalid d_vector
            d_vector = self.get_fallback_d_vector(s_prior)

        # Step 2: Group balls by bucket
        buckets = [[] for _ in range(5)]
        for ball in range(24):
            s = int(pre_test_counts[ball])
            s = min(max(s, 0), 4)
            buckets[s].append(ball)

        # Step 3: Select best combination from each bucket
        bucket_selections = []
        for i in range(5):
            if d_vector[i] > 0 and len(buckets[i]) > 0:
                best_combo = self.select_best_combination_from_bucket(
                    buckets[i], d_vector[i], base_probs
                )
                bucket_selections.append(best_combo)
            else:
                bucket_selections.append([])

        # Step 4: Generate all possible cross-bucket combinations
        all_combinations = self._generate_cross_bucket_combinations(bucket_selections)

        if not all_combinations:
            # Fallback to individual selection
            return self._fallback_prediction(pre_test_counts, n_predictions)

        # Step 5: Use MCMC to select top predictions
        top_all_match = self._select_top_predictions_mcmc(
            all_combinations, base_probs, n_select=5
        )

        # Step 6: Generate none-match predictions
        top_none_match = self._generate_none_match_predictions(
            pre_test_counts, s_prior, d_vector, base_probs, n_select=5
        )

        return top_all_match + top_none_match

    def _get_base_probabilities(self, pre_test_counts: np.ndarray) -> np.ndarray:
        """Get base probabilities averaged across regimes"""
        base_probs = np.zeros(24)
        regime_names = list(self.state['regimes'].keys())
        n_regimes = len(regime_names)

        for ball in range(24):
            s = int(pre_test_counts[ball])
            s = min(max(s, 0), 4)
            total_prob = 0.0
            for regime in regime_names:
                p = self._get_ball_transition_prob(regime, ball, s)
                total_prob += p
            base_probs[ball] = total_prob / n_regimes if n_regimes > 0 else 0.5

        return base_probs

    def _generate_cross_bucket_combinations(self, bucket_selections: List[List[int]]) -> List[List[int]]:
        """Generate all cross-bucket combinations"""
        # Start with empty combination
        combinations = [[]]

        for bucket_combo in bucket_selections:
            if not bucket_combo:
                continue

            new_combinations = []
            for existing_combo in combinations:
                # Add each ball from this bucket selection
                for ball in bucket_combo:
                    new_combo = existing_combo + [ball]
                    new_combinations.append(new_combo)

            combinations = new_combinations

        # Filter to exactly 12 balls
        valid_combinations = [combo for combo in combinations if len(combo) == 12]
        return valid_combinations[:1000]  # Limit for performance

    def _select_top_predictions_mcmc(self, combinations: List[List[int]],
                                     base_probs: np.ndarray, n_select: int = 5) -> List[List[int]]:
        """Select top predictions using MCMC scoring"""
        if not combinations:
            return []

        # Score all combinations
        scored_combinations = []
        for combo in combinations:
            score = self._compute_combination_score(combo, base_probs)
            scored_combinations.append((score, combo))

        # Sort by score and return top
        scored_combinations.sort(key=lambda x: x[0], reverse=True)
        top_combinations = [combo for _, combo in scored_combinations[:n_select]]

        # Ensure all combinations are sorted and unique
        unique_combinations = []
        seen = set()
        for combo in top_combinations:
            sorted_combo = tuple(sorted(combo))
            if sorted_combo not in seen:
                seen.add(sorted_combo)
                unique_combinations.append(list(sorted_combo))

        return unique_combinations

    def _generate_none_match_predictions(self, pre_test_counts: np.ndarray, s_prior: np.ndarray,
                                         d_vector: np.ndarray, base_probs: np.ndarray,
                                         n_select: int = 5) -> List[List[int]]:
        """
        Generate none-match predictions using complementary selection.
        """
        # For none-match: select balls most likely to NOT be drawn
        # This means selecting (s_i - d_i) balls with LOWEST base_probs from each bucket

        buckets = [[] for _ in range(5)]
        for ball in range(24):
            s = int(pre_test_counts[ball])
            s = min(max(s, 0), 4)
            buckets[s].append(ball)

        # Complementary d_vector for none-match
        d_none_vector = [max(0, s_prior[i] - d_vector[i]) for i in range(5)]

        # Ensure we select exactly 12 balls total
        total_none = sum(d_none_vector)
        if total_none != 12:
            # Adjust to ensure exactly 12
            d_none_vector = self._adjust_none_vector(d_none_vector, s_prior, 12)

        # Select from each bucket (lowest probabilities first)
        bucket_selections = []
        for i in range(5):
            if d_none_vector[i] > 0 and len(buckets[i]) > 0:
                # Sort by probability (ascending = least likely to be drawn)
                bucket_probs = [base_probs[ball] for ball in buckets[i]]
                sorted_indices = np.argsort(bucket_probs)  # ascending
                selected_balls = []
                for idx in sorted_indices[:d_none_vector[i]]:
                    selected_balls.append(buckets[i][idx])
                bucket_selections.append(selected_balls)
            else:
                bucket_selections.append([])

        # Generate combinations
        all_combinations = self._generate_cross_bucket_combinations(bucket_selections)

        if not all_combinations:
            # Fallback: select 12 balls with lowest probabilities overall
            all_balls = list(range(24))
            all_probs = [base_probs[ball] for ball in all_balls]
            sorted_indices = np.argsort(all_probs)  # ascending
            fallback_combo = [all_balls[i] for i in sorted_indices[:12]]
            return [sorted(fallback_combo)] * n_select

        # Select top combinations
        return self._select_top_predictions_mcmc(all_combinations, 1 - base_probs, n_select)

    def _adjust_none_vector(self, d_none_vector: List[int], s_prior: np.ndarray, target: int) -> List[int]:
        """Adjust none vector to sum to target"""
        current_sum = sum(d_none_vector)
        d_adjusted = d_none_vector.copy()

        if current_sum < target:
            # Add more selections
            remaining = target - current_sum
            # Add to buckets with most available balls
            for i in range(5):
                if remaining <= 0:
                    break
                available = s_prior[i] - d_adjusted[i]
                if available > 0:
                    add = min(available, remaining)
                    d_adjusted[i] += add
                    remaining -= add
        elif current_sum > target:
            # Remove excess selections
            excess = current_sum - target
            # Remove from buckets with most selections
            for i in range(5):
                if excess <= 0:
                    break
                if d_adjusted[i] > 0:
                    remove = min(d_adjusted[i], excess)
                    d_adjusted[i] -= remove
                    excess -= remove

        return d_adjusted

    # Add to MultiLevelCategoricalLearner class
    def predict_posterior_with_confidence(self, s_prior: np.ndarray) -> Tuple[
        Optional[np.ndarray], Optional[np.ndarray], float]:
        """
        Predict posterior state and return confidence.

        Returns:
            (s_posterior, d_vector, confidence)
        """
        s_posterior, d_vector = self.get_most_likely_posterior(s_prior, confidence_threshold=0.0)

        if s_posterior is None:
            # No data available
            return None, None, 0.0

        # Calculate confidence
        state_key = self._encode_state(s_prior)
        total_transitions = 0
        max_count = 0

        for regime_name in self.state['regimes']:
            regime_transitions = self.state['regimes'][regime_name]['bucket_transitions']
            if state_key in regime_transitions:
                s_post_key = self._encode_state(s_posterior)
                if s_post_key in regime_transitions[state_key]:
                    count = regime_transitions[state_key][s_post_key]
                    max_count += count
                total_transitions += sum(regime_transitions[state_key].values())

        confidence = max_count / total_transitions if total_transitions > 0 else 0.0
        return s_posterior, d_vector, confidence