"""Coordinate descent on the dual problem by Hsieh et al. (2008) and Ho and Lin (2012)."""

import numpy as np

from minisk._optimize.minimum import Minimum
from minisk.svm._interval_problem import IntervalProblem

_BLOCK_SIZE = 256
_MIN_CURVATURE = 1e-12


def descend_dual(
	problem: IntervalProblem,
	*,
	squared: bool,
	relative: bool,
	tol: float,
	max_iter: int,
	rng: np.random.Generator,
) -> Minimum:
	"""Coefficients once the largest violation, or the relative sum of them, is within ``tol``."""
	n_samples, n_features = problem.rows.shape
	bounds = np.full(n_samples, np.inf) if squared else problem.penalties
	ridges = 1 / (2 * problem.penalties) if squared else np.zeros(n_samples)
	curvatures = np.maximum(np.vecdot(problem.rows, problem.rows) + ridges, _MIN_CURVATURE)

	x = np.zeros(n_features)
	multipliers = np.zeros(n_samples)
	first_sum = None

	for n_iter in range(1, max_iter + 1):
		largest = total = 0.0
		order = rng.permutation(n_samples)
		for begin in range(0, n_samples, _BLOCK_SIZE):
			block = order[begin : begin + _BLOCK_SIZE]
			values = problem.rows[block] @ x + ridges[block] * multipliers[block]
			violations = _violations(
				values, multipliers[block], problem.low[block], problem.high[block], bounds[block]
			)
			largest = max(largest, float(violations.max()))
			total += float(violations.sum())

			for i in block[violations > 0].tolist():
				row, old = problem.rows[i], float(multipliers[i])
				value = float(row @ x) + float(ridges[i]) * old
				curvature, bound = float(curvatures[i]), float(bounds[i])
				# Only one of the two ends of the interval can hold a multiplier of either sign.
				new = max(old - (value - float(problem.low[i])) / curvature, 0.0)
				new += min(old - (value - float(problem.high[i])) / curvature, 0.0)
				new = min(max(new, -bound), bound)
				if new != old:
					x += (new - old) * row
					multipliers[i] = new

		first_sum = total if first_sum is None else first_sum
		if total <= tol * first_sum if relative else largest <= tol:
			return Minimum(x, n_iter, True)

	return Minimum(x, max_iter, False)


def _violations(
	values: np.ndarray,
	multipliers: np.ndarray,
	low: np.ndarray,
	high: np.ndarray,
	bounds: np.ndarray,
) -> np.ndarray:
	"""How fast the dual objective still falls along each multiplier."""
	rising = np.where(multipliers < bounds, np.where(multipliers >= 0, low, high) - values, 0)
	falling = np.where(multipliers > -bounds, values - np.where(multipliers > 0, low, high), 0)

	return np.maximum(np.maximum(rising, falling), 0)
