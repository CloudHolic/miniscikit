"""Monotone features, and the isotonic regression that makes leaves follow them."""

import numpy as np

from minisk.extra.catboost._columns.column import Column, NumericColumn


def direction(column: Column, constraints: np.ndarray) -> int:
	"""Direction in which predictions must follow the ``column``, or 0 if in none."""
	return int(constraints[column.feature]) if isinstance(column, NumericColumn) else 0


class Isotonic:
	"""Order that questions on monotone features impose on the leaves they lead to."""

	def __init__(self, questions: list[tuple[int, int]]) -> None:
		"""The bit of a leaf's number and the direction of each question, as they were asked."""
		leaves = np.arange(1 << len(questions))
		groups, ranks = np.zeros_like(leaves), np.zeros_like(leaves)
		n_constrained = 0

		# Leaves alike in the free questions form a chain, where the first question counts most.
		for bit, direction in questions:
			answers = leaves >> bit & 1
			if direction:
				ranks = ranks * 2 + (answers if direction > 0 else 1 - answers)
				n_constrained += 1
			else:
				groups = groups * 2 + answers

		self.is_trivial = not n_constrained
		self.chains = np.lexsort((ranks, groups)).reshape(-1, 1 << n_constrained)

	def fit(self, values: np.ndarray, weights: np.ndarray) -> np.ndarray:
		"""Closest values that rise along each chain, where the first axis is of the leaves."""
		if self.is_trivial:
			return values

		fitted = np.empty(values.shape)
		fitted[self.chains.T] = _rising(values[self.chains.T], weights[self.chains.T])

		return fitted


def _rising(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
	"""Weighted least squares fit of ``values`` that never falls along the first axis."""
	# The fit is the highest over the starts of the lowest average over the ends of a stretch.
	fitted = np.full(values.shape, -np.inf)
	products = values * weights
	for start in range(len(values)):
		sums = np.cumsum(products[start:], axis=0)
		totals = np.cumsum(weights[start:], axis=0)
		averages = np.divide(sums, totals, out=np.zeros(sums.shape), where=totals > 0)
		lowest = np.minimum.accumulate(averages[::-1], axis=0)[::-1]
		np.maximum(fitted[start:], lowest, out=fitted[start:])

	return fitted
