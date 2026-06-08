# src/utils/number_converter.py
import numpy as np
import logging

def binary_to_numbers(binary_vec):
    """Convert binary vector to '1 2 3 ...' string"""
    try:
        binary_vec = np.array(binary_vec)
        if len(binary_vec) != 24:
            logging.error(f"Invalid binary length: {len(binary_vec)}")
            return '1 2 3 4 5 6 7 8 9 10 11 12'  # fallback
        nums = (np.where(binary_vec == 1)[0] + 1).tolist()
        if len(nums) != 12:
            logging.warning(f"Invalid ball count: {len(nums)}")
            nums = list(range(1, 13))  # fallback
        return ' '.join(map(str, nums))
    except Exception as e:
        logging.error(f"binary_to_numbers failed: {e}")
        return '1 2 3 4 5 6 7 8 9 10 11 12'


def numbers_to_binary(nums_str):
    """
    Convert a space-separated string of 12 winning numbers (1-24)
    to a 24-dimensional binary vector.

    Example:
        Input: "1 2 3 4 5 6 7 8 9 10 11 12"
        Output: [1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0]

    Args:
        nums_str (str): Space-separated numbers (e.g., "3 7 12 ... 24")

    Returns:
        np.ndarray: 24-dim binary vector (dtype=int)
    """
    try:
        # Handle edge cases
        if not nums_str or not isinstance(nums_str, str):
            raise ValueError("Input must be a non-empty string")

        # Split and convert to integers
        nums = [int(x) for x in nums_str.split()]

        # Validate numbers
        if len(nums) != 12:
            raise ValueError(f"Expected 12 numbers, got {len(nums)}")
        if not all(1 <= num <= 24 for num in nums):
            raise ValueError("All numbers must be between 1 and 24")
        if len(set(nums)) != 12:
            raise ValueError("Numbers must be unique")

        # Create binary vector
        binary_vec = np.zeros(24, dtype=int)
        binary_vec[np.array(nums) - 1] = 1  # Convert 1-24 → 0-23 indices

        return binary_vec

    except Exception as e:
        # Log error and return fallback (all zeros)
        logging.warning(f"numbers_to_binary failed for '{nums_str}': {e}")
        return np.zeros(24, dtype=int)
