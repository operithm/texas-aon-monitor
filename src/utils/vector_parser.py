# src/utils/vector_parser.py
"""
Utility functions for parsing binary vectors from various formats.
"""
import numpy as np


def parse_binary_vector(value):
    """
    Parse binary vector from various formats.

    Args:
        value: Can be string, list, numpy array, or other types

    Returns:
        numpy array of shape (24,) with int dtype
    """
    if isinstance(value, (list, np.ndarray)):
        # Handle list or numpy array
        try:
            arr = np.array(value, dtype=int)
            if arr.shape == (24,):
                return arr
            else:
                # Wrong shape, return zeros
                return np.zeros(24, dtype=int)
        except (ValueError, TypeError):
            return np.zeros(24, dtype=int)

    if isinstance(value, str):
        # Remove brackets and extra whitespace
        clean_str = value.replace('[', '').replace(']', '').strip()
        if not clean_str:
            return np.zeros(24, dtype=int)

        # Handle both space and comma separated
        if ',' in clean_str:
            parts = [x.strip() for x in clean_str.split(',') if x.strip()]
        else:
            parts = [x.strip() for x in clean_str.split() if x.strip()]

        if len(parts) == 24:
            try:
                arr = np.array([int(x) for x in parts], dtype=int)
                # Validate values are 0 or 1
                if np.all((arr == 0) | (arr == 1)):
                    return arr
                else:
                    # Invalid values (not 0/1), return zeros
                    return np.zeros(24, dtype=int)
            except ValueError:
                # If parsing fails, return zeros
                return np.zeros(24, dtype=int)
        else:
            # Wrong length, return zeros
            return np.zeros(24, dtype=int)

    # Fallback for any other type (None, int, float, etc.)
    return np.zeros(24, dtype=int)


def binary_vector_to_string(binary_vec):
    """
    Convert binary vector to space-separated string.

    Args:
        binary_vec: numpy array or list of 24 binary values

    Returns:
        string like "0 1 0 1 ..."
    """
    try:
        arr = np.array(binary_vec, dtype=int)
        if arr.shape == (24,):
            return ' '.join(map(str, arr))
    except (ValueError, TypeError):
        pass
    return ' '.join(['0'] * 24)


def string_to_binary_vector(string_val):
    """
    Convert string to binary vector (reverse of binary_vector_to_string).

    Args:
        string_val: string like "0 1 0 1 ..."

    Returns:
        numpy array of shape (24,)
    """
    return parse_binary_vector(string_val)


def validate_binary_vector(binary_vec):
    """
    Validate that a binary vector is properly formatted.

    Args:
        binary_vec: numpy array or list

    Returns:
        bool: True if valid, False otherwise
    """
    try:
        arr = np.array(binary_vec, dtype=int)
        if arr.shape != (24,):
            return False
        if not np.all((arr == 0) | (arr == 1)):
            return False
        return True
    except (ValueError, TypeError):
        return False