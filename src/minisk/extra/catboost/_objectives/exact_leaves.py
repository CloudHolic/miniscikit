"""Leaf values that minimize a loss exactly, from the residuals in each leaf."""

from itertools import pairwise

import numpy as np

BISECTIONS = 100


def leaf_quantiles(
	residuals: np.ndarray,
	weights: np.ndarray,
	leaves: np.ndarray,
	n_leaves: int,
	alpha: float,
	margin: float,
) -> np.ndarray:
	"""Lower weighted quantile in each leaf, moved by ``margin`` off the ties, or 0 if empty."""
	residuals = residuals.astype(np.float32)
	order = np.lexsort((residuals, leaves))
	residuals, weights, leaves = residuals[order], weights[order], leaves[order]
	values = np.zeros(n_leaves)
	bounds = np.searchsorted(leaves, np.arange(n_leaves + 1))

	for leaf, (start, stop) in enumerate(pairwise(bounds.tolist())):
		inside, shares = residuals[start:stop], weights[start:stop]
		if not shares.any():
			continue

		reached = np.cumsum(shares)
		target = alpha * reached[-1]
		found = inside[np.searchsorted(reached, target)]
		first, last = np.searchsorted(inside, found), np.searchsorted(inside, found, "right")
		below, at = shares[:first].sum(), shares[first:last].sum()
		shift = np.float32(-margin if below + alpha * at >= target else margin)
		values[leaf] = found + shift

	return values


def leaf_averages(
	residuals: np.ndarray, weights: np.ndarray, leaves: np.ndarray, n_leaves: int
) -> np.ndarray:
	"""Weighted average in each leaf, or 0 if it is empty."""
	sums = np.bincount(leaves, weights * residuals, minlength=n_leaves)
	totals = np.bincount(leaves, weights, minlength=n_leaves)

	return np.divide(sums, totals, out=np.zeros(n_leaves), where=totals > 0)


def leaf_log_cosh_centers(
	residuals: np.ndarray, weights: np.ndarray, leaves: np.ndarray, n_leaves: int
) -> np.ndarray:
	"""Center of least log-cosh loss in each leaf, or 0 if it is empty."""
	present = weights > 0
	residuals, weights, leaves = residuals[present], weights[present], leaves[present]
	low, high = np.zeros(n_leaves), np.zeros(n_leaves)
	low[leaves], high[leaves] = np.inf, -np.inf
	np.minimum.at(low, leaves, residuals)
	np.maximum.at(high, leaves, residuals)

	for _ in range(BISECTIONS):
		middle = (low + high) / 2
		pulls = weights * np.tanh(residuals - middle[leaves])
		rises = np.bincount(leaves, pulls, minlength=n_leaves) >= 0
		low, high = np.where(rises, middle, low), np.where(rises, high, middle)

	return low
