"""Rules of the split search: the score of a node, missing values, ties and categories."""

import numpy as np

from minisk._trees.monotonic import Bounds
from minisk._trees.second_order import SecondOrder

MIN_CATEGORY_SUPPORT = 10.0
CATEGORY_SMOOTHING = 10.0


class HistSecondOrder(SecondOrder):
	"""Expansion of a loss that scores a node by its gradient, even with a bounded weight."""

	def __init__(self, l2_regularization: float) -> None:
		super().__init__(1, l2_regularization, reg_alpha=0.0, max_delta_step=0.0)

	def score_with(self, sums: np.ndarray, weights: np.ndarray) -> np.ndarray:
		"""Score of each node with the given weights for its outputs."""
		gradients, _ = self._parts(sums)

		return -(gradients * weights).sum(axis=-1)


class HistSplitRules:
	"""Split rules of the bins, given which features have missing values in training."""

	min_gap = 0.0

	def __init__(self, has_missing: np.ndarray) -> None:
		self.has_missing = has_missing

	def threshold(self, low: float, high: float) -> float:
		"""Threshold of a split between the neighboring values ``low`` and ``high``, maybe inf."""
		return low / 2 + high / 2

	def missing_go_to_left(self, feature: int, n_left: int, n_right: int) -> bool:
		"""Whether missing values go left in a split on ``feature`` of a node that has none."""
		return n_left > n_right

	def prefers_last(self, features: np.ndarray) -> np.ndarray:
		"""Whether ties between the boundaries on each of ``features`` go to the largest one."""
		return np.zeros(len(features), dtype=bool)

	@property
	def reverse_first(self) -> bool:
		"""Whether the boundaries with the missing values on the left are tried first."""
		return False

	@property
	def largest_first(self) -> bool:
		"""Whether the largest boundary with the missing values on the left is tried first."""
		return False

	def bin_counts(self, counts: np.ndarray, weights: np.ndarray) -> np.ndarray:
		"""Number of samples to count in each bin from its samples and their weight."""
		return counts

	def allowed_boundaries(self, features: np.ndarray) -> np.ndarray | None:
		"""Only boundary that each of ``features`` may split at, or None for all of them."""
		return None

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
