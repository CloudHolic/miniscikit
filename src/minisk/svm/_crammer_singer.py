"""Dual descent by Keerthi et al. (2008) for the margin of Crammer and Singer (2001)."""

import numpy as np

from minisk._optimize.minimum import Minimum

_BLOCK_SIZE = 256
_MIN_CURVATURE = 1e-12


def separate_together(
	rows: np.ndarray,
	codes: np.ndarray,
	penalties: np.ndarray,
	*,
	tol: float,
	max_iter: int,
	rng: np.random.Generator,
) -> Minimum:
	"""A row of coefficients per class, once no sample violates its conditions by over ``tol``."""
	n_samples, n_classes = len(rows), int(codes.max()) + 1
	own = codes[:, np.newaxis] == np.arange(n_classes)
	margins = 1.0 - own
	bounds = penalties[:, np.newaxis] * own
	curvatures = np.maximum(np.vecdot(rows, rows), _MIN_CURVATURE)

	x = np.zeros((n_classes, rows.shape[1]))
	multipliers = np.zeros((n_samples, n_classes))

	for n_iter in range(1, max_iter + 1):
		largest = 0.0
		order = rng.permutation(n_samples)
		for begin in range(0, n_samples, _BLOCK_SIZE):
			block = order[begin : begin + _BLOCK_SIZE]
			slopes = rows[block] @ x.T + margins[block]
			rising = np.where(multipliers[block] < bounds[block], slopes, np.inf)
			violations = slopes.max(axis=1) - rising.min(axis=1)
			largest = max(largest, float(violations.max()))

			for i in block[violations > 0].tolist():
				curvature, old = curvatures[i], multipliers[i]
				linear = x @ rows[i] + margins[i] - curvature * old
				new = _best_multipliers(linear, curvature, bounds[i])
				x += np.multiply.outer(new - old, rows[i])
				multipliers[i] = new

		if largest <= tol:
			return Minimum(x, n_iter, True)

	return Minimum(x, max_iter, False)


def _best_multipliers(linear: np.ndarray, curvature: float, bounds: np.ndarray) -> np.ndarray:
	"""Minimum of a separable quadratic over multipliers below the bounds that add up to 0."""
	caps = np.sort(linear + curvature * bounds)[::-1]
	levels = (caps.cumsum() - curvature * bounds.sum()) / np.arange(1, len(caps) + 1)

	return np.minimum(bounds, (levels.max() - linear) / curvature)
