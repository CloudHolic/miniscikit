"""Rules of the split search: where thresholds lie, where missing values go and ties."""

import numpy as np

from minisk._trees.monotonic import Bounds
from minisk.extra.xgboost._data import Categories

ALL_LEFT_GAP = np.float32(1e-6)


class XGBSplitRules:
	"""Split rules of the exact method on sorted values, or of the histogram methods."""

	min_gap = 0.0

	def __init__(self, has_missing: np.ndarray, *, exact: bool) -> None:
		self.has_missing = has_missing
		self.exact = exact

	@property
	def reverse_first(self) -> bool:
		"""Whether the boundaries with the missing values on the left are tried first."""
		return False

	@property
	def largest_first(self) -> bool:
		"""Whether the largest boundary with the missing values on the left is tried first."""
		return True

	def bin_counts(self, counts: np.ndarray, weights: np.ndarray) -> np.ndarray:
		"""Number of samples to count in each bin from its samples and their weight."""
		return counts

	def allowed_boundaries(self, features: np.ndarray) -> np.ndarray | None:
		"""Only boundary that each of ``features`` may split at, or None for all of them."""
		return None

	def tries_both_sides(self, features: np.ndarray, has_missing: np.ndarray) -> np.ndarray:
		"""Whether each of ``features`` tries its missing values on both sides, given the node's."""
		return has_missing

	def isolates_missing(self, features: np.ndarray) -> np.ndarray:
		"""Whether each of ``features`` may split off its missing values alone to the right."""
		return np.ones(len(features), dtype=bool)

	def threshold(self, low: float, high: float) -> float:
		"""Threshold of a split between the neighboring values ``low`` and ``high``, maybe inf."""
		low32 = np.float32(low)
		if high == np.inf:
			cut = low32 + (np.abs(low32) + ALL_LEFT_GAP)
		else:
			cut = (low32 + np.float32(high)) * np.float32(0.5)

		# Values below the cut go left, so the stored threshold is the float32 just below it.
		return float(max(np.nextafter(cut, np.float32(-np.inf)), low32))

	def missing_go_to_left(self, feature: int, n_left: int, n_right: int) -> bool:
		"""Whether missing values go left in a split on ``feature`` of a node that has none."""
		return self.exact and not self.has_missing[feature]

	def prefers_last(self, features: np.ndarray) -> np.ndarray:
		"""Whether ties between the boundaries on each of ``features`` go to the largest one."""
		if not self.exact:
			return np.zeros(len(features), dtype=bool)

		return ~self.has_missing[features]


class XGBCategoryRules:
	"""One category against the rest for few categories, else sets of the lowest or highest."""

	def __init__(
		self,
		categories: Categories,
		max_cat_to_onehot: int,
		max_cat_threshold: int,
		reg_lambda: float,
		n_outputs: int,
	) -> None:
		self.one_hot = categories.counts < max_cat_to_onehot
		self.max_cat_threshold = max_cat_threshold
		self.reg_lambda = reg_lambda
		self.n_outputs = n_outputs

	def candidates(
		self, feature: int, sums: np.ndarray, counts: np.ndarray, bounds: Bounds
	) -> tuple[np.ndarray, Bounds]:
		"""Whether each category and, last, the missing values go left in each candidate."""
		categories = sums[:-1]
		present = categories[:, 0] > 0

		if self.one_hot[feature]:
			# One category against the rest, with the missing values on either side.
			sets = [
				(np.array([category]), with_set)
				for category in np.flatnonzero(present)
				for with_set in (False, True)
			]
		else:
			order = np.argsort(self._weights(categories), kind="stable")
			sizes = range(1, min(self.max_cat_threshold - 1, len(order)) + 1)

			# The lowest categories, or all but the highest with the missing values; a category
			# that no sample in the node has takes its place in the order with the weight 0.
			sets = [(order[:size], False) for size in sizes]
			sets += [(order[: len(order) - size], True) for size in sizes]

		# A category in the chosen set goes right and every other one goes left.
		members = np.ones((len(sets), len(sums)), dtype=bool)
		for row, (chosen_set, with_set) in enumerate(sets):
			members[row, chosen_set] = False
			members[row, -1] = not with_set

		return members, bounds

	def _weights(self, sums: np.ndarray) -> np.ndarray:
		"""Weight of the leaf of each category alone, 0 for one that no sample has."""
		k = self.n_outputs
		gradients, hessians = sums[:, 1 : 1 + k], sums[:, 1 + k :] + self.reg_lambda

		return np.divide(
			-gradients, hessians, out=np.zeros_like(gradients), where=hessians > 0
		).sum(axis=1)
