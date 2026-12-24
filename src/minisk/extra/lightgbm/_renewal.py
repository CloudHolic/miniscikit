"""Percentiles that set the leaves of the objectives fitted to a quantile of the residuals."""

import numpy as np


def percentile(values: np.ndarray, alpha: float, weights: np.ndarray | None = None) -> float:
	"""The ``alpha`` quantile of ``values``, interpolated linearly or by the ``weights``."""
	# LightGBM keeps the level in single precision.
	alpha = float(np.float32(alpha))
	if weights is None:
		return float(np.quantile(values, alpha))

	order = np.argsort(values, kind="stable")
	ordered, ordered_weights = values[order], weights[order]
	cumulative = np.cumsum(ordered_weights)
	target = alpha * cumulative[-1]
	n_values = len(values)
	position = int(np.searchsorted(cumulative, target, side="right"))
	if position >= n_values - 1:
		return float(ordered[-1])
	if position == 0:
		return float(ordered[0])

	low, high = ordered[position - 1], ordered[position]
	weight = ordered_weights[position]

	if weight < 1:
		return float(low)

	return float(low + (target - cumulative[position - 1]) / weight * (high - low))
