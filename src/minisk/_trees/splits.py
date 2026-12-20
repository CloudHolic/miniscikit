"""Search for the best split by sorting the samples of a node on each feature."""

import numpy as np

from minisk._trees.candidates import CandidateSplits
from minisk._trees.growth import Split
from minisk._trees.monotonic import Bounds
from minisk._trees.structure import N_CATEGORIES

BATCH_SIZE = 2**20


class SortedSplits(CandidateSplits):
	"""Split search that tries every boundary between sorted values or ranked categories."""

	def best(self, rows: np.ndarray, features: np.ndarray, bounds: Bounds) -> Split | None:
		"""Split with the largest gain on one of ``features``, the first of them on ties."""
		if len(rows) < 2 * self.min_samples_leaf:
			return None

		categorical = self.n_categories[features] > 0
		numeric = features[~categorical]
		batch = max(1, BATCH_SIZE // (len(rows) * self.measure.width))
		found = [
			self._best_numeric(rows, numeric[start : start + batch], bounds)
			for start in range(0, len(numeric), batch)
		]
		found += [
			self._best_categorical(rows, int(feature), bounds) for feature in features[categorical]
		]

		candidates = [candidate for candidate in found if candidate is not None]
		if not candidates:
			return None

		position = {int(feature): index for index, feature in enumerate(features)}
		_, split = max(candidates, key=lambda pair: (pair[0], -position[pair[1].feature]))

		return split

	def _best_numeric(
		self, rows: np.ndarray, features: np.ndarray, bounds: Bounds
	) -> tuple[float, Split] | None:
		values = self.X[np.ix_(rows, features)]
		found = self._best_boundary(rows, values, features, bounds)
		if found is None:
			return None

		score, column, low, high, missing_go_to_left = found
		feature = int(features[column])
		threshold = np.inf if high == np.inf else self.rules.threshold(low, high)
		values = self.X[rows, feature]
		left = values <= threshold
		left[np.isnan(values)] = missing_go_to_left
		split = self._split(feature, threshold, missing_go_to_left, rows, left, bounds, score)

		return score, split

	def _best_categorical(
		self, rows: np.ndarray, feature: int, bounds: Bounds
	) -> tuple[float, Split] | None:
		n_categories = int(self.n_categories[feature])
		values = self.X[rows, feature]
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

		found = self._best_boundary(rows, column[:, np.newaxis], np.array([feature]), bounds)
		if found is None:
			return None

		score, _, low, _, missing_go_to_left = found
		last = ranked[int(low)]

		position = np.empty(n_categories, dtype=np.intp)
		position[order] = np.arange(n_categories)

		categories = np.zeros(N_CATEGORIES, dtype=bool)
		categories[:n_categories] = position <= position[last]

		left = np.full(len(rows), missing_go_to_left)
		left[present] = categories[codes]
		split = self._split(
			feature, -np.inf, missing_go_to_left, rows, left, bounds, score, categories
		)

		return score, split

	def _best_boundary(
		self, rows: np.ndarray, values: np.ndarray, features: np.ndarray, bounds: Bounds
	) -> tuple[float, int, float, float, bool] | None:
		"""Score, column, the values on each side and the side of NaN of the best boundary."""
		order = np.argsort(values, axis=0, kind="stable")
		values = np.take_along_axis(values, order, axis=0)

		# NaN sorts last, so the first n_present positions of each feature hold its values.
		missing = np.isnan(values)
		n_rows, n_missing = len(rows), missing.sum(axis=0)
		n_present, has_missing = n_rows - n_missing, n_missing > 0
		boundary = values[1:] > values[:-1] + self.gap
		n_ahead = np.arange(1, n_rows)[:, np.newaxis]
		directions = self.directions[features]

		# The missing values go right, go left, or go right alone.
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

		# Each feature keeps its first maximum or, if it prefers so, its last;
		# then the earliest feature with the largest one wins.
		last = self.rules.prefers_last(features)
		candidates = np.argmax(gains, axis=0)
		if last.any():
			candidates[last] = len(gains) - 1 - np.argmax(gains[::-1, last], axis=0)

		column = int(np.argmax(gains[candidates, np.arange(len(features))]))
		candidate = int(candidates[column])
		score = float(gains[candidate, column])
		if score == -np.inf:
			return None

		kind, position = divmod(candidate, n_rows - 1)
		if kind == 2:
			# NaN alone on the right leaves every value on the left, below inf.
			return score, column, float(values[n_present[column] - 1, column]), np.inf, False

		low, high = float(values[position, column]), float(values[position + 1, column])
		n_left = position + 1
		missing_go_to_left = (
			kind == 1
			if has_missing[column]
			else self.rules.missing_go_to_left(int(features[column]), n_left, n_rows - n_left)
		)

		return score, column, low, high, missing_go_to_left
