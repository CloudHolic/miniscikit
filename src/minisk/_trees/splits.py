"""Search for the best split by sorting the samples of a node on each feature."""

from collections.abc import Callable
from functools import partial

import numpy as np

from minisk._trees.candidates import CandidateSplits, MissingSide
from minisk._trees.growth import FeatureBests, Split
from minisk._trees.monotonic import Bounds
from minisk._trees.structure import N_CATEGORIES

BATCH_SIZE = 2**20

# Order in which the measures give the sides of the candidates.
MISSING_SIDES = (MissingSide.RIGHT, MissingSide.LEFT, MissingSide.ALONE)


class SortedSplits(CandidateSplits):
	"""Split search that tries every boundary between sorted values or ranked categories."""

	def bests(self, rows: np.ndarray, features: np.ndarray, bounds: Bounds) -> FeatureBests:
		"""Best split on each of ``features``."""
		scores = np.full(len(features), -np.inf)
		makers: dict[int, Callable[[], Split]] = {}
		if len(rows) < 2 * self.min_samples_leaf:
			return FeatureBests(features, scores, lambda column: makers[column]())

		categorical = self.n_categories[features] > 0
		numeric = np.flatnonzero(~categorical)
		batch = max(1, BATCH_SIZE // (len(rows) * self.measure.width))
		for start in range(0, len(numeric), batch):
			columns = numeric[start : start + batch]
			found = self._best_numeric(rows, features[columns], bounds)
			for column, (score, make) in zip(columns.tolist(), found, strict=True):
				scores[column], makers[column] = score, make

		for column in np.flatnonzero(categorical).tolist():
			scores[column], makers[column] = self._best_categorical(
				rows, int(features[column]), bounds
			)

		return FeatureBests(features, scores, lambda column: makers[column]())

	def _best_numeric(
		self, rows: np.ndarray, features: np.ndarray, bounds: Bounds
	) -> list[tuple[float, Callable[[], Split]]]:
		values = self.x[np.ix_(rows, features)]
		scores, boundary = self._best_boundaries(rows, values, features, bounds)

		def make(column: int) -> Split:
			low, high, missing_go_to_left = boundary(column)
			feature = int(features[column])
			threshold = self.rules.threshold(low, high)
			values = self.x[rows, feature]
			left = values <= threshold
			left[np.isnan(values)] = missing_go_to_left

			return self._split(
				feature,
				threshold,
				missing_go_to_left,
				rows,
				left,
				_counts(left),
				bounds,
				float(scores[column]),
			)

		return [(float(scores[column]), partial(make, column)) for column in range(len(features))]

	def _best_categorical(
		self, rows: np.ndarray, feature: int, bounds: Bounds
	) -> tuple[float, Callable[[], Split]]:
		n_categories = int(self.n_categories[feature])
		values = self.x[rows, feature]
		present = ~np.isnan(values)
		codes = values[present].astype(np.intp)
		members = codes[:, np.newaxis] == np.arange(n_categories)
		seen = members.any(axis=0)

		# Categories absent from the node rank as if their mean were 0, which decides their side.
		keys = np.zeros(n_categories)
		keys[seen] = self.measure.center(
			self.measure.sides(rows[present], members[:, seen]), bounds
		)
		order = np.argsort(keys, kind="stable")
		ranked = order[seen[order]]
		ranks = np.full(n_categories, np.nan)
		ranks[ranked] = np.arange(len(ranked))

		column = np.full(len(rows), np.nan)
		column[present] = ranks[codes]
		scores, boundary = self._best_boundaries(
			rows, column[:, np.newaxis], np.array([feature]), bounds
		)
		score = float(scores[0])

		def make() -> Split:
			low, _, missing_go_to_left = boundary(0)
			last = ranked[int(low)]
			position = np.empty(n_categories, dtype=np.intp)
			position[order] = np.arange(n_categories)

			categories = np.zeros(N_CATEGORIES, dtype=bool)
			categories[:n_categories] = position <= position[last]

			left = np.full(len(rows), missing_go_to_left)
			left[present] = categories[codes]

			return self._split(
				feature,
				-np.inf,
				missing_go_to_left,
				rows,
				left,
				_counts(left),
				bounds,
				score,
				categories,
			)

		return score, make

	def _best_boundaries(
		self, rows: np.ndarray, values: np.ndarray, features: np.ndarray, bounds: Bounds
	) -> tuple[np.ndarray, Callable[[int], tuple[float, float, bool]]]:
		"""Score of the best boundary of each column, and its neighboring values and side of NaN."""
		order = np.argsort(values, axis=0, kind="stable")
		values = np.take_along_axis(values, order, axis=0)

		# NaN sorts last, so the first n_present positions of each feature hold its values.
		missing = np.isnan(values)
		n_rows, n_missing = len(rows), missing.sum(axis=0)
		n_present, has_missing = n_rows - n_missing, n_missing > 0
		boundary = values[1:] > values[:-1] + self.gap
		n_ahead = np.arange(1, n_rows)[:, np.newaxis]
		directions = self.directions[features]

		counts = [
			(n_ahead, n_rows - n_ahead, boundary),
			(n_ahead + n_missing, n_present - n_ahead, boundary & has_missing),
			(
				n_present[np.newaxis],
				n_missing[np.newaxis],
				(has_missing & (n_present > 0))[np.newaxis],
			),
		]
		sides = self.measure.boundaries(rows, order, missing)
		gains = np.concatenate(
			[
				self._gains(left, right, n_left, n_right, allowed, directions, bounds)
				for (left, right), (n_left, n_right, allowed) in zip(sides, counts, strict=True)
			]
		)
		scores, candidates = self._best_candidates(gains, features)

		def found(column: int) -> tuple[float, float, bool]:
			section, position = divmod(int(candidates[column]), n_rows - 1)
			side = MISSING_SIDES[section]
			if side is MissingSide.ALONE:
				# With NaN alone on the right every value goes left, as if the next one were inf.
				return float(values[n_present[column] - 1, column]), np.inf, False

			low, high = float(values[position, column]), float(values[position + 1, column])
			n_left = position + 1
			missing_go_to_left = (
				side is MissingSide.LEFT
				if has_missing[column]
				else self.rules.missing_go_to_left(int(features[column]), n_left, n_rows - n_left)
			)

			return low, high, missing_go_to_left

		return scores, found


def _counts(left: np.ndarray) -> tuple[int, int]:
	n_left = int(left.sum())

	return n_left, len(left) - n_left
