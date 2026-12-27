"""Search for the best split among the boundaries between the bins of each feature."""

from collections.abc import Callable
from functools import partial
from typing import NamedTuple, Protocol

import numpy as np

from minisk._trees.candidates import CandidateSplits, SplitRules
from minisk._trees.growth import FeatureBests, Split
from minisk._trees.monotonic import Bounds
from minisk._trees.sums import SumMeasure


class HistogramRules(SplitRules, Protocol):
	"""Choices of a split search on bins that differ between kinds of trees."""

	@property
	def reverse_first(self) -> bool:
		"""Whether the boundaries with the missing values on the left are tried first."""
		...

	@property
	def largest_first(self) -> bool:
		"""Whether the largest boundary with the missing values on the left is tried first."""
		...

	def bin_counts(self, counts: np.ndarray, weights: np.ndarray) -> np.ndarray:
		"""Number of samples to count in each bin, maybe a fraction, from its samples and weight."""
		...

	def allowed_boundaries(self, features: np.ndarray) -> np.ndarray | None:
		"""Only boundary that each of ``features`` may split at, or None for all of them."""
		...

	def tries_both_sides(self, features: np.ndarray, has_missing: np.ndarray) -> np.ndarray:
		"""Whether each of ``features`` tries its missing values on both sides, given the node's."""
		...

	def isolates_missing(self, features: np.ndarray) -> np.ndarray:
		"""Whether each of ``features`` may split off its missing values alone to the right."""
		...


class CategoryRules(Protocol):
	"""Choices of the candidate splits on a categorical feature."""

	def candidates(
		self, feature: int, sums: np.ndarray, counts: np.ndarray, bounds: Bounds
	) -> tuple[np.ndarray, Bounds]:
		"""Whether each category and, last, the missing values go left in each candidate."""
		...


class _Scan(NamedTuple):
	"""Sides of the candidates of one way to place the missing values, one row per feature."""

	left: np.ndarray
	right: np.ndarray
	n_right: np.ndarray
	allowed: np.ndarray
	boundaries: np.ndarray


class HistogramSplits(CandidateSplits):
	"""Split search that adds up the statistics of each bin and tries the boundaries between."""

	rules: HistogramRules

	def __init__(
		self,
		codes: np.ndarray,
		thresholds: list[np.ndarray],
		measure: SumMeasure,
		rules: HistogramRules,
		min_samples_leaf: int,
		min_weight_leaf: float,
		n_categories: np.ndarray,
		directions: np.ndarray,
		category_rules: CategoryRules,
	) -> None:
		super().__init__(
			codes, measure, rules, min_samples_leaf, min_weight_leaf, n_categories, directions
		)
		self.rules = rules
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

	def bests(self, rows: np.ndarray, features: np.ndarray, bounds: Bounds) -> FeatureBests:
		"""Best split on each of ``features``."""
		scores = np.full(len(features), -np.inf)
		makers: dict[int, Callable[[], Split]] = {}
		if len(rows) < 2 * self.min_samples_leaf:
			return FeatureBests(features, scores, lambda column: makers[column]())

		bins, present = self._histograms(rows, features)
		counts = self.rules.bin_counts(present, self.measure.weight(bins))
		categorical = self.n_categories[features] > 0
		numeric = np.flatnonzero(~categorical)

		if len(numeric):
			found = self._best_numeric(
				rows, features[numeric], bins[numeric], present[numeric], counts[numeric], bounds
			)
			for column, (score, make) in zip(numeric.tolist(), found, strict=True):
				scores[column], makers[column] = score, make

		for column in np.flatnonzero(categorical).tolist():
			found = self._best_categorical(
				rows, int(features[column]), bins[column], counts[column], bounds
			)
			if found is not None:
				scores[column], makers[column] = found

		return FeatureBests(features, scores, lambda column: makers[column]())

	def _best_numeric(
		self,
		rows: np.ndarray,
		features: np.ndarray,
		bins: np.ndarray,
		present: np.ndarray,
		counts: np.ndarray,
		bounds: Bounds,
	) -> list[tuple[float, Callable[[], Split]]]:
		n_rows, n_boundaries = len(rows), self.n_slots - 2
		missing, values = bins[:, -1], bins[:, :-1]

		# Sums on each side of a boundary come from separate passes to keep them exact, and each
		# pass counts the samples on the side it adds up, as the counts may only be estimates.
		ahead = np.cumsum(values, axis=1)
		behind = np.cumsum(values[:, ::-1], axis=1)[:, ::-1]
		left, right = ahead[:, :-1], behind[:, 1:]
		# Counts estimated without rounding each bin are rounded once for each side.
		n_ahead = np.floor(np.cumsum(counts[:, :-1], axis=1) + 0.5)
		n_behind = np.floor(np.cumsum(counts[:, -2:0:-1], axis=1)[:, ::-1] + 0.5)

		# Which candidates exist depends on the samples, the counts that judge them on the rules.
		has_missing = present[:, -1] > 0
		has_present = present[:, :-1].sum(axis=1) > 0
		inside = np.arange(n_boundaries) < (self.n_bins[features] - 1)[:, np.newaxis]
		allowed_boundaries = self.rules.allowed_boundaries(features)
		if allowed_boundaries is not None:
			inside &= np.arange(n_boundaries) == allowed_boundaries[:, np.newaxis]

		# The missing values go right, alone on the right, or left, maybe with the bins in reverse.
		reverse_first = self.rules.reverse_first
		both_sides = self.rules.tries_both_sides(features, has_missing)
		missing_left = inside if reverse_first else inside & both_sides[:, np.newaxis]
		missing_right = inside & both_sides[:, np.newaxis] if reverse_first else inside
		boundaries = np.arange(n_boundaries)[:, np.newaxis]
		step = -1 if self.rules.largest_first else 1
		scans = {
			0: _Scan(
				left,
				right + missing[:, np.newaxis],
				n_rows - n_ahead[:, :-1],
				missing_right,
				boundaries,
			),
			1: _Scan(
				ahead[:, -1:],
				missing[:, np.newaxis],
				n_rows - n_ahead[:, -1:],
				(has_missing & has_present & self.rules.isolates_missing(features))[:, np.newaxis],
				self.n_bins[np.newaxis, features] - 1,
			),
			2: _Scan(
				left[:, ::step] + missing[:, np.newaxis],
				right[:, ::step],
				n_behind[:, ::step],
				missing_left[:, ::step],
				boundaries[::step],
			),
		}
		order = (2, 0, 1) if reverse_first else (0, 1, 2)
		directions = self.directions[features]
		gains = np.concatenate(
			[
				self._gains(
					np.swapaxes(scans[kind].left, 0, 1),
					np.swapaxes(scans[kind].right, 0, 1),
					(n_rows - scans[kind].n_right).T,
					scans[kind].n_right.T,
					scans[kind].allowed.T,
					directions,
					bounds.at((features, scans[kind].boundaries)),
				)
				for kind in order
			]
		)
		scores, candidates = self._best_candidates(gains, features)
		starts = np.cumsum([0] + [scans[kind].allowed.shape[1] for kind in order])

		def make(column: int) -> Split:
			candidate = int(candidates[column])
			section = int(np.searchsorted(starts, candidate, side="right")) - 1
			kind, position = order[section], candidate - int(starts[section])
			feature = int(features[column])
			n_right = int(scans[kind].n_right[column, position])

			if kind == 1:
				boundary, missing_go_to_left = int(self.n_bins[feature]) - 1, False
			else:
				boundary = int(scans[kind].boundaries[position, 0])
				missing_go_to_left = (
					kind == 2
					if both_sides[column]
					else self.rules.missing_go_to_left(feature, n_rows - n_right, n_right)
				)

			codes = self.X[rows, feature]
			left_rows = codes <= boundary
			left_rows[codes == self.n_bins[feature]] = missing_go_to_left
			threshold = float(self.thresholds[feature][boundary])

			return self._split(
				feature,
				threshold,
				missing_go_to_left,
				rows,
				left_rows,
				(n_rows - n_right, n_right),
				bounds.at((feature, boundary)),
				float(scores[column]),
			)

		return [(float(scores[column]), partial(make, column)) for column in range(len(features))]

	def _best_categorical(
		self, rows: np.ndarray, feature: int, bins: np.ndarray, counts: np.ndarray, bounds: Bounds
	) -> tuple[float, Callable[[], Split]] | None:
		n_categories = int(self.n_categories[feature])
		n_rows = len(rows)
		sums = np.vstack([bins[:n_categories], bins[-1:]])

		# The missing values count as the rest of the node, which the counts may only estimate.
		in_categories = counts[:n_categories]
		n_samples = np.concatenate([in_categories, [n_rows - in_categories.sum()]])
		members, condition = self.category_rules.candidates(feature, sums, n_samples, bounds)
		if not len(members):
			return None

		n_right = ~members @ n_samples
		gains = self._gains(
			(members @ sums)[:, np.newaxis],
			(~members @ sums)[:, np.newaxis],
			(n_rows - n_right)[:, np.newaxis],
			n_right[:, np.newaxis],
			np.ones((len(members), 1), dtype=bool),
			self.directions[[feature]],
			condition,
		)
		scores, candidates = self._best_candidates(gains, np.array([feature]))
		score, candidate = float(scores[0]), int(candidates[0])

		def make() -> Split:
			chosen = members[candidate]
			missing_go_to_left = bool(chosen[-1])

			# Columns past the categories of the feature, such as one for unseen values, go left.
			categories = np.ones(self.n_columns, dtype=bool)
			categories[:n_categories] = chosen[:-1]
			codes = self.X[rows, feature]
			left_rows = chosen[np.minimum(codes, n_categories)]
			counts = (n_rows - int(n_right[candidate]), int(n_right[candidate]))

			return self._split(
				feature,
				-np.inf,
				missing_go_to_left,
				rows,
				left_rows,
				counts,
				condition,
				score,
				categories,
			)

		return score, make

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
