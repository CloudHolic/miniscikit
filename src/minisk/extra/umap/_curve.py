"""Curve by which the weight of an edge falls with the distance in the embedding."""

import numpy as np

N_POINTS = 300
MAX_STEPS = 1000


def fit_curve(min_dist: float, spread: float) -> tuple[float, float]:
	"""The a and b for which 1 / (1 + a d^(2b)) is 1 up to ``min_dist`` and then decays."""
	# In units of the spread the problem has only one parameter.
	distances = np.linspace(0, 3, N_POINTS)
	wanted = np.exp(-np.maximum(distances - min_dist / spread, 0))
	logs = np.log(distances[1:])

	def residuals(parameters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		log_a, b = parameters
		falls = np.exp(log_a + 2 * b * logs)
		curve = 1 / (1 + falls)
		slopes = -falls * curve**2

		return curve - wanted[1:], np.stack([slopes, 2 * logs * slopes], axis=1)

	# Damped Gauss-Newton steps, as Levenberg and Marquardt take them.
	parameters, damping = np.array([0.0, 1.0]), 1e-3
	errors, slopes = residuals(parameters)
	for _ in range(MAX_STEPS):
		curvature, gradient = slopes.T @ slopes, slopes.T @ errors
		damped = curvature + damping * np.diag(curvature.diagonal())
		tried = parameters - np.linalg.solve(damped, gradient)
		new_errors, new_slopes = residuals(tried)

		if new_errors @ new_errors <= errors @ errors:
			settled = np.abs(tried - parameters).max() < 1e-12
			parameters, errors, slopes = tried, new_errors, new_slopes
			damping /= 10
			if settled:
				break
		else:
			damping *= 10
			if damping > 1e12:
				break

	log_a, b = parameters

	return float(np.exp(log_a - 2 * b * np.log(spread))), float(b)
