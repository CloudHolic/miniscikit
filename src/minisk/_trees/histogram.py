"""Search for the best split among the boundaries between the bins of each feature."""

from typing import Protocol

import numpy as np

from minisk._trees.candidates import CandidateSplits, SplitRules
from minisk._trees.growth import Split
from minisk._trees.monotonic import Bounds
from minisk._trees.sums import SumMeasure


class CategoryRules(Protocol):
	"""Choices of the candidate splits on a categorical feature."""

	def candidates(self, feature: int, sums: np.ndarray, missing: np.ndarray) -> np.ndarray:
		"""Whether each category and, last, the missing values go left in each candidate."""
		...


class HistogramSplits(CandidateSplits):
	"""Split search that adds up the statistics of each bin and tries the boundaries between."""

	def __init__(
		self,
		codes: np.ndarray,
		thresholds: list[np.ndarray],
		measure: SumMeasure,
		rules: SplitRules,
		min_samples_leaf: int,
		min_weight_leaf: float,
		n_categories: np.ndarray,
		directions: np.ndarray,
		category_rules: CategoryRules,
	) -> None:
		super().__init__(
			codes, measure, rules, min_samples_leaf, min_weight_leaf, n_categories, directions
		)
		self.sums = measure
		self.category_rules = category_rules
		self.n_columns = int(n_categories.max()) + 1
		self.thresholds = thresholds
		self.n_bins = np.array([len(values) for values in thresholds])

		# Every feature keeps its missing values in the same last slot, after its own bins.
		self.n_slots = int(self.n_bins.max()) + 1
		self.slots = np.where(codes == self.n_bins, self.n_slots - 1, codes)

	def varying(self, rows: np.ndarray) -> np.ndarray:
		"""Whether each feature takes more than one value in ``rows``, NaN included."""
		slots = self.slots[rows]

		return slots.max(axis=0) > slots.min(axis=0)

	def best(self, rows: np.ndarray, features: np.ndarray, bounds: Bounds) -> Split | None:
		"""Split with the largest gain on one of ``features``, the first of them on ties."""
		if len(rows) < 2 * self.min_samples_leaf:
			return None

		bins, counts = self._histograms(rows, features)
		categorical = self.n_categories[features] > 0
		numeric = np.flatnonzero(~categorical)

		found = []
		if len(numeric):
			found.append(
				self._best_numeric(rows, features[numeric], bins[numeric], counts[numeric], bounds)
			)
		found += [
			self._best_categorical(
				rows, int(features[column]), bins[column], counts[column], bounds
			)
			for column in np.flatnonzero(categorical)
		]

		candidates = [candidate for candidate in found if candidate is not None]
		if not candidates:
			return None

		position = {int(feature): index for index, feature in enumerate(features)}
		_, split = max(candidates, key=lambda pair: (pair[0], -position[pair[1].feature]))

		return split

	def _best_numeric(
		self,
		rows: np.ndarray,
		features: np.ndarray,
		bins: np.ndarray,
		counts: np.ndarray,
		bounds: Bounds,
	) -> tuple[float, Split] | None:
		missing, missing_counts = bins[:, -1], counts[:, -1]
		present, present_counts = bins[:, :-1], counts[:, :-1]

		# Sums on each side of a boundary come from separate passes to keep them exact.
		ahead = np.cumsum(present, axis=1)
		behind = np.cumsum(present[:, ::-1], axis=1)[:, ::-1]
		n_ahead = np.cumsum(present_counts, axis=1)
		n_behind = np.cumsum(present_counts[:, ::-1], axis=1)[:, ::-1]

		left, right = ahead[:, :-1], behind[:, 1:]
		n_left, n_right = n_ahead[:, :-1], n_behind[:, 1:]
		n_missing, n_present = missing_counts, n_ahead[:, -1]
		has_missing = n_missing > 0
		inside = np.arange(self.n_slots - 2) < (self.n_bins[features] - 1)[:, np.newaxis]

		# In the order of the scans: up the bins with the missing values on the right, ending with
		# them alone there, then down the bins with them on the left.
		sides = [
			(left, right + missing[:, np.newaxis]),
			(ahead[:, -1:], missing[:, np.newaxis]),
			(left[:, ::-1] + missing[:, np.newaxis], right[:, ::-1]),
		]
		counts_by_kind = [
			(n_left, n_right + n_missing[:, np.newaxis], inside),
			(
				n_present[:, np.newaxis],
				n_missing[:, np.newaxis],
				(has_missing & (n_present > 0))[:, np.newaxis],
			),
			(
				n_left[:, ::-1] + n_missing[:, np.newaxis],
				n_right[:, ::-1],
				inside[:, ::-1] & has_missing[:, np.newaxis],
			),
		]
		directions = self.directions[features]
		gains = np.concatenate(
			[
				self._gains(
					np.swapaxes(side_left, 0, 1),
					np.swapaxes(side_right, 0, 1),
					count_left.T,
					count_right.T,
					allowed.T,
					directions,
					bounds,
				)
				for (side_left, side_right), (count_left, count_right, allowed) in zip(
					sides, counts_by_kind, strict=True
				)
			]
		)

		found = self._best_candidate(gains, features)
		if found is None:
			return None

		score, candidate, column = found
		feature = int(features[column])
		n_boundaries = self.n_slots - 2
		kind = 0 if candidate < n_boundaries else 1 if candidate == n_boundaries else 2
		boundary = candidate if kind == 0 else 2 * n_boundaries - candidate
		codes = self.X[rows, feature]

		if kind == 1:
			boundary, missing_go_to_left = int(self.n_bins[feature]) - 1, False
		elif has_missing[column]:
			missing_go_to_left = kind == 2
		else:
			left_count = int(n_left[column, boundary])
			missing_go_to_left = self.rules.missing_go_to_left(
				feature, left_count, len(rows) - left_count
			)

		left_rows = codes <= boundary
		left_rows[codes == self.n_bins[feature]] = missing_go_to_left
		threshold = float(self.thresholds[feature][boundary])
		split = self._split(feature, threshold, missing_go_to_left, rows, left_rows, bounds, score)

		return score, split

	def _best_categorical(
		self, rows: np.ndarray, feature: int, bins: np.ndarray, counts: np.ndarray, bounds: Bounds
	) -> tuple[float, Split] | None:
		n_categories = int(self.n_categories[feature])
		sums = np.vstack([bins[:n_categories], bins[-1:]])
		n_rows = np.concatenate([counts[:n_categories], counts[-1:]])
		members = self.category_rules.candidates(feature, sums[:-1], sums[-1])
		if not len(members):
			return None

		left, right = members @ sums, ~members @ sums
		n_left, n_right = members @ n_rows, ~members @ n_rows
		gains = self._gains(
			left[:, np.newaxis],
			right[:, np.newaxis],
			n_left[:, np.newaxis],
			n_right[:, np.newaxis],
			np.ones((len(members), 1), dtype=bool),
			self.directions[[feature]],
			bounds,
		)

		found = self._best_candidate(gains, np.array([feature]))
		if found is None:
			return None

		score, candidate, _ = found
		chosen = members[candidate]
		missing_go_to_left = bool(chosen[-1])

		# Columns past the categories of the feature, such as one for values never seen, go left.
		categories = np.ones(self.n_columns, dtype=bool)
		categories[:n_categories] = chosen[:-1]
		codes = self.X[rows, feature]
		left_rows = chosen[np.minimum(codes, n_categories)]
		split = self._split(
			feature, -np.inf, missing_go_to_left, rows, left_rows, bounds, score, categories
		)

		return score, split

	def _histograms(self, rows: np.ndarray, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		"""Sums of the statistics and counts of the samples in each slot of each feature."""
		n_slots = self.n_slots
		slots = self.slots[np.ix_(rows, features)] + np.arange(len(features)) * n_slots
		flat = slots.ravel()
		size = len(features) * n_slots
		statistics = self.sums.statistics[rows]

		sums = np.column_stack(
			[
				np.bincount(flat, np.repeat(column, len(features)), minlength=size)
				for column in statistics.T
			]
		)
		counts = np.bincount(flat, minlength=size)

		return sums.reshape(len(features), n_slots, -1), counts.reshape(len(features), n_slots)
