"""Rules of the split search: missing values and categories."""

import numpy as np

from minisk._trees.histogram import HistogramRules
from minisk._trees.monotonic import Bounds

MIN_CATEGORY_SUPPORT = 10.0
CATEGORY_SMOOTHING = 10.0


class HistSplitRules(HistogramRules):
	"""Split rules of the bins, given which features have missing values in training."""

	def __init__(self, has_missing: np.ndarray) -> None:
		self.has_missing = has_missing

	def tries_both_sides(self, features: np.ndarray, has_missing: np.ndarray) -> np.ndarray:
		"""Whether each of ``features`` tries its missing values on both sides, given the node's."""
		return self.has_missing[features]

	def isolates_missing(self, features: np.ndarray) -> np.ndarray:
		"""Whether each of ``features`` may split off its missing values alone to the right."""
		return self.has_missing[features]


class HistCategoryRules:
	"""Runs from either end of the categories ordered by their smoothed ratio."""

	def __init__(self, has_missing: np.ndarray) -> None:
		self.has_missing = has_missing

	def candidates(
		self, feature: int, sums: np.ndarray, counts: np.ndarray, bounds: Bounds
	) -> tuple[np.ndarray, Bounds]:
		"""Whether each category and, last, the missing values go left in each candidate."""
		hessians, gradients = sums[:, 0], sums[:, 1]
		support = hessians * (counts.sum() / hessians.sum())
		used = np.flatnonzero((counts > 0) & (support >= MIN_CATEGORY_SUPPORT))
		ratios = gradients[used] / (hessians[used] + CATEGORY_SMOOTHING)
		order = used[np.argsort(ratios, kind="stable")]

		n_used = len(order)
		runs = [order[:size] for size in range(1, (n_used + 1) // 2 + 1)] if n_used > 1 else []
		runs += [order[-size:] for size in range(1, (n_used - 1) // 2 + 1)]
		members = np.zeros((len(runs), len(sums)), dtype=bool)
		for row, run in enumerate(runs):
			members[row, run] = True

		if not self.has_missing[feature]:
			members[:, -1] = members @ counts > counts.sum() / 2

		return members, bounds
