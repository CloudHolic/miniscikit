"""Coordinate descent for squared losses with an absolute penalty, by Fan et al. (2008)."""

import numpy as np

from minisk._optimize.minimum import Minimum
from minisk._optimize.subgradient import subgradient_sizes
from minisk.svm._interval_problem import IntervalProblem

_BLOCK_SIZE = 256
_MIN_CURVATURE = 1e-12
_MAX_HALVINGS = 20
_SUFFICIENT_DECREASE = 0.01


def descend_sparse(problem: IntervalProblem, *, tol: float, max_iter: int) -> Minimum:
	"""Coefficients once their violations add up to ``tol`` of the sum in the first pass."""
	columns = np.ascontiguousarray(problem.rows.T)
	x = np.zeros(len(columns))
	raw = np.zeros(columns.shape[1])
	excess = problem.excess(raw)
	first_sum = None

	for n_iter in range(1, max_iter + 1):
		total = 0.0
		for begin in range(0, len(columns), _BLOCK_SIZE):
			block = slice(begin, begin + _BLOCK_SIZE)
			slopes = 2 * columns[block] @ (problem.penalties * excess)
			violations = subgradient_sizes(slopes, x[block], 1.0)
			total += float(violations.sum())

			for j in (begin + np.flatnonzero(violations)).tolist():
				x[j], raw, excess = _descend(problem, columns[j], float(x[j]), raw, excess)

		first_sum = total if first_sum is None else first_sum
		if total <= tol * first_sum:
			return Minimum(x, n_iter, True)

	return Minimum(x, max_iter, False)


def _descend(
	problem: IntervalProblem, column: np.ndarray, old: float, raw: np.ndarray, excess: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
	"""New value of one coefficient, with the raw values and the excess that follow from it."""
	slope = 2 * float((problem.penalties * excess) @ column)
	outside = np.where(excess != 0, column, 0)
	curvature = max(2 * float(problem.penalties @ outside**2), _MIN_CURVATURE)
	change = _newton_change(old, slope, curvature)

	loss = float(problem.penalties @ excess**2)
	# Close to the minimum the decrease is lost in the rounding of the loss.
	rounding = 16 * np.finfo(np.float64).eps * max(loss, 1.0)
	for _ in range(_MAX_HALVINGS):
		moved = raw + change * column
		reached = problem.excess(moved)
		absolute = abs(old + change) - abs(old)
		increase = float(problem.penalties @ reached**2) - loss + absolute
		if increase <= _SUFFICIENT_DECREASE * (slope * change + absolute) + rounding:
			return old + change, moved, reached
		change /= 2

	return old, raw, excess


def _newton_change(old: float, slope: float, curvature: float) -> float:
	"""Change to the minimum of the quadratic approximation with the absolute penalty."""
	if slope + 1 <= curvature * old:
		return -(slope + 1) / curvature
	if slope - 1 >= curvature * old:
		return -(slope - 1) / curvature

	return -old
