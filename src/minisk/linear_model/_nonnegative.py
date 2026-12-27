"""Least squares with coefficients that are not negative."""

import numpy as np


def nonnegative_least_squares(x: np.ndarray, y: np.ndarray) -> np.ndarray:
	"""Coefficients found by the active set method of Lawson and Hanson (1974)."""
	coefficients = np.zeros(x.shape[1], x.dtype)
	passive = np.zeros(x.shape[1], bool)
	rejected = passive.copy()

	scale = np.linalg.norm(x, axis=0).max() * np.linalg.norm(y)
	tolerance = np.finfo(x.dtype).eps * max(x.shape) * scale

	while True:
		gains = np.where(passive | rejected, -np.inf, x.T @ (y - x @ coefficients))
		entering = gains.argmax()
		if gains[entering] <= tolerance:
			return coefficients

		passive[entering] = True
		coefficients, passive = _restrict(x, y, coefficients, passive)
		# Rounding can drop a feature right after it enters, and it would enter again forever.
		if passive[entering]:
			rejected[:] = False
		else:
			rejected[entering] = True


def _restrict(
	x: np.ndarray, y: np.ndarray, coefficients: np.ndarray, passive: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
	"""Best coefficients of the passive features, without those that would be negative."""
	while True:
		target = np.zeros_like(coefficients)
		target[passive] = np.linalg.lstsq(x[:, passive], y)[0]
		blocking = passive & (target <= 0)
		if not blocking.any():
			return target, passive

		# Go toward the target until the first coefficient reaches zero.
		steps = np.full(len(target), np.inf)
		steps[blocking] = coefficients[blocking] / (coefficients - target)[blocking]
		coefficients = coefficients + steps.min() * (target - coefficients)
		passive = passive & (steps > steps.min())
		coefficients[~passive] = 0
