"""Rules of the split search: counts estimated from the Hessians, scan order and categories."""

from dataclasses import replace

import numpy as np

from minisk._trees.monotonic import Bounds
from minisk._trees.structure import Tree
from minisk.extra.lightgbm._bins import NAN, NONE, Bins


class LGBMSplitRules:
	"""Split rules of the bins, with the missing values tried on the left first."""

	min_gap = 0.0

	def __init__(self, bins: Bins, rng: np.random.Generator | None, *, quantized: bool) -> None:
		self.n_total_bins = bins.n_total_bins
		self.has_nan = np.array([kind == NAN for kind in bins.kinds])
		self.reads_zero = np.array([kind == NONE for kind in bins.kinds])
		self.both_sides = bins.both_sides
		self.rng = rng
		self.quantized = quantized

	def threshold(self, low: float, high: float) -> float:
		"""Threshold of a split between the neighboring values ``low`` and ``high``, maybe inf."""
		return float(np.nextafter((low + high) / 2, np.inf))

	def missing_go_to_left(self, feature: int, n_left: int, n_right: int) -> bool:
		"""Whether missing values go left in a split on ``feature`` of a node that has none."""
		return True

	def prefers_last(self, features: np.ndarray) -> np.ndarray:
		"""Whether ties between the boundaries on each of ``features`` go to the largest one."""
		return np.zeros(len(features), dtype=bool)

	@property
	def reverse_first(self) -> bool:
		"""Whether the boundaries with the missing values on the left are tried first."""
		return True

	@property
	def largest_first(self) -> bool:
		"""Whether the largest boundary with the missing values on the left is tried first."""
		return True

	def bin_counts(self, counts: np.ndarray, weights: np.ndarray) -> np.ndarray:
		"""Samples of each bin estimated from its share of the node's Hessian."""
		n_samples = counts.sum(axis=1, keepdims=True)
		totals = weights.sum(axis=1, keepdims=True)
		factors = np.divide(n_samples, totals, out=np.zeros_like(totals), where=totals != 0)

		# With rounded gradients, LightGBM rounds the count of each side rather than of each bin.
		estimates = weights * factors

		return estimates if self.quantized else np.floor(estimates + 0.5)

	def allowed_boundaries(self, features: np.ndarray) -> np.ndarray | None:
		"""Boundary drawn at random for each of ``features`` with extra trees, else None."""
		if self.rng is None:
			return None

		highest = np.maximum(self.n_total_bins[features] - 3, 0)

		return self.rng.integers(0, highest + 1)

	def tries_both_sides(self, features: np.ndarray, has_missing: np.ndarray) -> np.ndarray:
		"""Whether each of ``features`` tries its missing values on both sides, given the node's."""
		return self.both_sides[features]

	def isolates_missing(self, features: np.ndarray) -> np.ndarray:
		"""Whether each of ``features`` may split off its missing values alone to the right."""
		# Missing zeros have a bin of their own, and extra trees only try one boundary.
		return self.has_nan[features] & (self.rng is None)

	def route_missing(self, tree: Tree) -> None:
		"""Send the missing values of features that had none in fitting where 0 goes in ``tree``."""
		splits = np.flatnonzero(tree.children_left != -1)
		splits = splits[self.reads_zero[tree.feature[splits]]]
		tree.missing_go_to_left[splits] = tree.threshold[splits] >= 0


class LGBMCategoryRules:
	"""One category against the rest for few categories, else runs of categories by their ratio."""

	def __init__(
		self,
		one_hot: np.ndarray,
		*,
		cat_smooth: float,
		cat_l2: float,
		max_cat_threshold: int,
		min_data_per_group: int,
		min_samples_leaf: int,
		min_weight_leaf: float,
	) -> None:
		self.one_hot = one_hot
		self.cat_smooth = cat_smooth
		self.cat_l2 = cat_l2
		self.max_cat_threshold = max_cat_threshold
		self.min_data_per_group = min_data_per_group
		self.min_samples_leaf = min_samples_leaf
		self.min_weight_leaf = min_weight_leaf

	def candidates(
		self, feature: int, sums: np.ndarray, counts: np.ndarray, bounds: Bounds
	) -> tuple[np.ndarray, Bounds]:
		"""Whether each category and, last, the missing values go left in each candidate."""
		present = sums[:-1, 0] > 0

		if self.one_hot[feature]:
			sets = [np.array([category]) for category in np.flatnonzero(present)]
			condition = replace(bounds, sides=None)
		else:
			sets = self._runs(sums, counts, present)
			condition = replace(bounds, sides=None, extra_l2=self.cat_l2)

		# The missing values and the categories without a bin never join the set on the left.
		members = np.zeros((len(sets), len(sums)), dtype=bool)
		for row, chosen in enumerate(sets):
			members[row, chosen] = True

		return members, condition

	def _runs(self, sums: np.ndarray, counts: np.ndarray, present: np.ndarray) -> list[np.ndarray]:
		"""Runs from either end of the categories ordered by their smoothed ratio."""
		categories = sums[:-1]
		used = np.flatnonzero(present & (counts[:-1] >= self.cat_smooth))
		ratios = categories[used, 1] / (categories[used, 0] + self.cat_smooth)
		order = used[np.argsort(ratios, kind="stable")]
		limit = min(self.max_cat_threshold, (len(order) + 1) // 2)
		n_samples, weight = counts.sum(), sums[:, 0].sum()
		smallest, lightest = self.min_samples_leaf, self.min_weight_leaf
		runs = []

		# A run too light on either side is passed over like one too small, so its group goes on.
		for sequence in (order, order[::-1]):
			n_left = group = weight_left = 0
			for size in range(1, limit + 1):
				category = sequence[size - 1]
				n_left += counts[category]
				group += counts[category]
				weight_left += categories[category, 0]
				if n_left < smallest or group < self.min_data_per_group or weight_left < lightest:
					continue

				n_right = n_samples - n_left
				too_few = n_right < smallest or n_right < self.min_data_per_group
				if too_few or weight - weight_left < lightest:
					break

				runs.append(sequence[:size])
				group = 0

		return runs
