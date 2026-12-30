"""Expected value of the logistic function of a normal variable."""

import math

import numpy as np

from minisk._core.numeric import sigmoid

N_STEPS = 150
# Beyond these many deviations the density vanishes, and beyond the place the difference does.
DEVIATIONS, PLACE = 9, 45
# Scale at which the normal distribution function is close to the logistic one.
SCALE = 1.7


def logistic_normal_mean(means: np.ndarray, variances: np.ndarray) -> np.ndarray:
	"""Means of the logistic function of normal variables."""
	# The mean of the normal distribution function is known, which leaves an integral of the
	# difference of the two functions. It is short however large the variance is.
	deviations = np.sqrt(np.maximum(variances, np.finfo(np.float64).tiny))
	low, high = (
		np.clip((place - means) / deviations, -DEVIATIONS, DEVIATIONS) for place in (-PLACE, PLACE)
	)
	totals = np.zeros_like(means)
	for i in range(N_STEPS + 1):
		z = low + (high - low) * i / N_STEPS
		x = means + deviations * z
		differences = sigmoid(x) - _normal_cdf(x / SCALE)
		totals += np.exp(-0.5 * z**2) * differences * (0.5 if i in (0, N_STEPS) else 1)

	integrals = totals * (high - low) / (N_STEPS * math.sqrt(2 * math.pi))
	known = _normal_cdf(means / np.sqrt(SCALE**2 + deviations**2))

	return np.clip(known + integrals, 0, 1)


def _normal_cdf(x: np.ndarray) -> np.ndarray:
	return 0.5 * np.array([math.erfc(value) for value in (-x / math.sqrt(2)).tolist()])
