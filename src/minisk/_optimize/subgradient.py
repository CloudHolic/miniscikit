"""Subgradients of a smooth function with an absolute penalty."""

import numpy as np


def subgradient_sizes(gradient: np.ndarray, x: np.ndarray, l1: np.ndarray | float) -> np.ndarray:
	"""Size of each element of the smallest subgradient."""
	at_zero = np.maximum(np.abs(gradient) - l1, 0)

	return np.where(x == 0, at_zero, np.abs(gradient + l1 * np.sign(x)))
