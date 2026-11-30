# src/analysis/bias_learner.py

"""
Machine/Ball Set-specific bias learner for Texas Lottery All or Nothing.
Uses 4 pre-test draws per session to update per-hardware bias estimates.
"""
import pickle
import numpy as np
import pandas as pd
import logging
from pathlib import Path
from typing import Tuple, Optional

# Assume project root has `data/` dir
DATA_DIR = Path(__file__).parent.parent / "data/raw"  # Go up 2 levels: analysis/ → src/
BIAS_STATE_PATH = DATA_DIR / "bias_state.pkl"

logger = logging.getLogger(__name__)


class MachineBallSetBiasLearner:
    """
    Learns and maintains bias estimates for each (Machine, Ball Set) combination.

    State structure:
    {
        "M1_101": {
            "ball_counts": np.array([s1, s2, ..., s24]),  # total pre-test appearances
            "sessions_seen": int
        },
        ...
    }
    """

    def __init__(self, save_path: Optional[Path] = None, alpha_prior: float = 2.0):
        """
        Initialize bias learner.

        Args:
            save_path: Path to save/load state (default: data/bias_state.pkl)
            alpha_prior: Strength of Beta(α, α) prior (higher = more shrinkage to 0.5)
        """
        self.save_path = save_path or BIAS_STATE_PATH
        self.alpha_prior = alpha_prior
        self.state = self._load_state()
        logger.info(f"Intialized BiasLearner with {len(self.state)} hardware combos")

    def _load_state(self) -> dict:
        """Load state from disk or return empty dict."""
        if self.save_path.exists():
            try:
                with open(self.save_path, 'rb') as f:
                    state = pickle.load(f)
                # Ensure ball_counts are numpy arrays
                for key in state:
                    if isinstance(state[key]["ball_counts"], list):
                        state[key]["ball_counts"] = np.array(state[key]["ball_counts"])
                logger.info(f"Loaded bias state from {self.save_path}")
                return state
            except Exception as e:
                logger.error(f"Failed to load bias state: {e}. Starting fresh.")
        return {}

    def _save_state(self):
        """Save state to disk."""
        try:
            # Convert numpy arrays to list for better pickle compatibility
            state_to_save = {}
            for key, val in self.state.items():
                state_to_save[key] = {
                    "ball_counts": val["ball_counts"].tolist(),
                    "sessions_seen": val["sessions_seen"]
                }
            with open(self.save_path, 'wb') as f:
                pickle.dump(state_to_save, f)
            logger.debug(f"Saved bias state to {self.save_path}")
        except Exception as e:
            logger.error(f"Failed to save bias state: {e}")

    def update(self, merged_df: pd.DataFrame):
        """
        Update bias state with new sessions.

        Args:
            merged_df: DataFrame with columns:
                - 'Draw Date'
                - 'Drawing Machine'
                - 'Ball Set'
                - 'pretest_1', 'pretest_2', 'pretest_3', 'pretest_4' (binary vectors)
        """
        if merged_df.empty:
            return

        updated_combos = set()
        for _, row in merged_df.iterrows():
            machine = str(row['Drawing Machine']).strip()
            ball_set = str(row['Ball Set']).strip()
            ## key = f"{machine}_{ball_set}"
            key = f"{str(machine).strip()}_{str(ball_set).strip()}"

            # Initialize if new combo
            if key not in self.state:
                self.state[key] = {
                    "ball_counts": np.zeros(24, dtype=int),
                    "sessions_seen": 0
                }

            # Aggregate pre-test counts for this session
            try:
                pretests = [row[f'pretest_{i}'] for i in range(1, 5)]
                # Each pretest is a numpy array or list of 24 ints
                session_counts = np.sum(pretests, axis=0)
                if session_counts.shape != (24,):
                    logger.warning(f"Invalid pretest shape for {key}: {session_counts.shape}")
                    continue
            except (KeyError, ValueError, TypeError) as e:
                logger.warning(f"Failed to parse pretests for {key}: {e}")
                continue

            # Update state
            self.state[key]["ball_counts"] += session_counts
            self.state[key]["sessions_seen"] += 1
            updated_combos.add(key)

        if updated_combos:
            self._save_state()
            logger.info(f"Updated bias state for {len(updated_combos)} combos: {sorted(updated_combos)[:3]}...")

    # Add to MachineBallSetBiasLearner class
    def update_session(self, machine: str, ball_set: str, session_counts: np.ndarray):
        """Update bias state with a single session's pre-test counts."""
        key = f"{str(machine).strip()}_{str(ball_set).strip()}"

        if key not in self.state:
            self.state[key] = {
                "ball_counts": np.zeros(24, dtype=int),
                "sessions_seen": 0
            }

        self.state[key]["ball_counts"] += session_counts
        self.state[key]["sessions_seen"] += 1
        self._save_state()

    def get_probs(self, machine: str, ball_set: str) -> np.ndarray:
        """Get posterior mean inclusion probabilities for each ball (1-24)."""
        machine_str = str(machine).strip()
        ball_set_str = str(ball_set).strip()
        key = f"{machine_str}_{ball_set_str}"

        if key not in self.state:
            return np.full(24, 0.5)

        state = self.state[key]
        total_pretests = 4 * state["sessions_seen"]

        # SAFETY: Avoid division by zero
        if total_pretests == 0:
            return np.full(24, 0.5)

        posterior_mean = (
                            self.alpha_prior + state["ball_counts"]
                         ) / (
                                 2 * self.alpha_prior + total_pretests
                         )

        # 🔑 CRITICAL: Validate and clip
        if np.any(np.isnan(posterior_mean)) or np.any(np.isinf(posterior_mean)):
            logging.warning(f"Invalid probs for {key}: {posterior_mean}")
            return np.full(24, 0.5)

        return np.clip(posterior_mean, 1e-3, 1 - 1e-3)

    def get_bias_score(self, machine: str, ball_set: str) -> float:
        """
        Get bias score = std of posterior probabilities.
        Higher = more biased (deviates from uniform 0.5)
        """
        probs = self.get_probs(machine, ball_set)
        return float(np.std(probs))

    def get_top_balls(self, machine: str, ball_set: str, top_k: int = 5) -> list:
        """Get top-k most probable balls (1-indexed)."""
        probs = self.get_probs(machine, ball_set)
        top_indices = np.argsort(-probs)[:top_k]
        return (top_indices + 1).tolist()  # convert to 1-24

    def get_combo_stats(self, machine: str, ball_set: str) -> dict:
        """Get full stats for a combo."""
        key = f"{machine.strip()}_{ball_set.strip()}"
        if key not in self.state:
            return {"sessions_seen": 0, "bias_score": 0.0, "top_balls": []}
        return {
            "sessions_seen": self.state[key]["sessions_seen"],
            "bias_score": self.get_bias_score(machine, ball_set),
            "top_balls": self.get_top_balls(machine, ball_set)
        }

    def get_all_combos(self) -> pd.DataFrame:
        """Get DataFrame of all combos and their stats."""
        records = []
        for key in self.state:
            parts = key.split("_", 1)
            if len(parts) < 2:
                continue
            machine, ball_set = parts[0], parts[1]
            stats = self.get_combo_stats(machine, ball_set)
            records.append({
                "Machine": machine,
                "Ball_Set": ball_set,
                "Sessions_Seen": stats["sessions_seen"],
                "Bias_Score": round(stats["bias_score"], 4),
                "Top_Balls": " ".join(map(str, stats["top_balls"]))
            })
        return pd.DataFrame(records).sort_values("Bias_Score", ascending=False)