"""Quantiles of weighted values."""

import numpy as np


def lower_quantile(values: np.ndarray, level: float, weights: np.ndarray) -> float:
	"""Smallest of the ``values`` up to which they hold the share ``level`` of the weight."""
	order = np.argsort(values, kind="stable")
	cumulative = np.cumsum(weights[order])
	position = int(np.searchsorted(cumulative, level * cumulative[-1]))

	return float(values[order[position]])
