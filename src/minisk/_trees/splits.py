"""Search for the best split by sorting the samples of a node on each feature."""

import numpy as np

from minisk._trees.growth import NodeSummary, Split
from minisk._trees.monotonic import Bounds
from minisk._trees.objectives import Objective
from minisk._trees.structure import N_CATEGORIES

MIN_GAP = 1e-7
BATCH_SIZE = 2**20


class SortedSplits:
	"""Split search that tries every boundary between sorted values or ranked categories."""

	def __init__(
		self,
		X: np.ndarray,
		statistics: np.ndarray,
		objective: Objective,
		min_samples_leaf: int,
		min_weight_leaf: float,
		n_categories: np.ndarray,
		directions: np.ndarray,
	) -> None:
		self.X = X
		self.statistics = statistics
		self.objective = objective
		self.min_samples_leaf = min_samples_leaf
		self.min_weight_leaf = min_weight_leaf
		self.n_categories = n_categories
		self.directions = directions
		self.gap = X.dtype.type(MIN_GAP)

	def summary(self, rows: np.ndarray, bounds: Bounds) -> NodeSummary:
		"""Summary of the node holding ``rows``."""
		sums = self.statistics[rows].sum(axis=0)
		value = self.objective.clip(self.objective.value(sums), bounds.lower, bounds.upper)
		impurity = float(self.objective.impurity(sums))

		return NodeSummary(value, impurity, float(sums[0]), len(rows))

	def varying(self, rows: np.ndarray) -> np.ndarray:
		"""Whether each feature takes more than one value in ``rows``, NaN included."""
		values = self.X[rows]
		low, high = np.fmin.reduce(values, axis=0), np.fmax.reduce(values, axis=0)
		missing = np.isnan(values).any(axis=0)

		return (high > low + self.gap) | (missing & ~np.isnan(low))

	def best(self, rows: np.ndarray, features: np.ndarray, bounds: Bounds) -> Split | None:
		"""Split with the largest gain on one of ``features``, the first of them on ties."""
		if len(rows) < 2 * self.min_samples_leaf:
			return None

		categorical = self.n_categories[features] > 0
		numeric = features[~categorical]
		batch = max(1, BATCH_SIZE // (len(rows) * self.statistics.shape[1]))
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
		found = self._best_boundary(rows, values, self.directions[features], bounds)
		if found is None:
			return None

		gain, column, threshold, missing_go_to_left = found
		feature = int(features[column])
		values = self.X[rows, feature]
		left = values <= threshold
		left[np.isnan(values)] = missing_go_to_left

		return gain, self._split(feature, threshold, missing_go_to_left, rows, left, bounds)

	def _best_categorical(
		self, rows: np.ndarray, feature: int, bounds: Bounds
	) -> tuple[float, Split] | None:
		n_categories = int(self.n_categories[feature])
		values = self.X[rows, feature]
		present = ~np.isnan(values)
		codes = values[present].astype(np.intp)
		stats = self.statistics[rows][present]
		sums = np.stack([np.bincount(codes, column, n_categories) for column in stats.T], axis=1)
		seen = np.bincount(codes, minlength=n_categories) > 0

		# Categories absent from the node rank as if their mean were 0, which decides their side.
		keys = np.zeros(n_categories)
		keys[seen] = self.objective.mean(sums[seen])
		order = np.argsort(keys, kind="stable")
		ranked = order[seen[order]]
		ranks = np.full(n_categories, np.nan)
		ranks[ranked] = np.arange(len(ranked))

		column = np.full(len(rows), np.nan)
		column[present] = ranks[codes]

		found = self._best_boundary(rows, column[:, np.newaxis], self.directions[[feature]], bounds)
		if found is None:
			return None

		gain, _, threshold, missing_go_to_left = found
		last = ranked[-1] if threshold == np.inf else ranked[int(threshold)]
		position = np.empty(n_categories, dtype=np.intp)
		position[order] = np.arange(n_categories)
		categories = np.zeros(N_CATEGORIES, dtype=bool)
		categories[:n_categories] = position <= position[last]

		left = np.full(len(rows), missing_go_to_left)
		left[present] = categories[codes]
		split = self._split(feature, -np.inf, missing_go_to_left, rows, left, bounds, categories)

		return gain, split

	def _best_boundary(
		self, rows: np.ndarray, values: np.ndarray, directions: np.ndarray, bounds: Bounds
	) -> tuple[float, int, float, bool] | None:
		order = np.argsort(values, axis=0, kind="stable")
		values = np.take_along_axis(values, order, axis=0)
		stats = self.statistics[rows][order]

		# NaN sorts last, so the first n_present positions of each feature hold its values.
		missing = np.isnan(values)
		n_rows, n_missing = len(rows), missing.sum(axis=0)
		n_present, has_missing = n_rows - n_missing, n_missing > 0
		missing_sums = (stats * missing[..., np.newaxis]).sum(axis=0)
		present = np.where(missing[..., np.newaxis], 0, stats)

		# Sums on each side of a boundary come from separate passes to keep them exact.
		ahead = np.cumsum(stats, axis=0)[:-1]
		behind = np.cumsum(stats[::-1], axis=0)[::-1][1:]
		behind_present = np.cumsum(present[::-1], axis=0)[::-1][1:]
		boundary = values[1:] > values[:-1] + self.gap
		n_ahead = np.arange(1, n_rows)[:, np.newaxis]

		# The missing values go right, go left, or go right alone.
		gains = np.concatenate(
			[
				self._gains(ahead, behind, n_ahead, n_rows - n_ahead, boundary, directions, bounds),
				self._gains(
					ahead + missing_sums,
					behind_present,
					n_ahead + n_missing,
					n_present - n_ahead,
					boundary & has_missing,
					directions,
					bounds,
				),
				self._gains(
					present.sum(axis=0)[np.newaxis],
					missing_sums[np.newaxis],
					n_present[np.newaxis],
					n_missing[np.newaxis],
					(has_missing & (n_present > 0))[np.newaxis],
					directions,
					bounds,
				),
			]
		)

		# Transposed, the first maximum belongs to the earliest feature.
		column, candidate = divmod(int(np.argmax(gains.T)), len(gains))
		gain = float(gains[candidate, column])
		if gain == -np.inf:
			return None

		kind, position = divmod(candidate, n_rows - 1)
		if kind == 2:
			threshold, missing_go_to_left = np.inf, False
		else:
			low, high = float(values[position, column]), float(values[position + 1, column])
			threshold = low / 2 + high / 2
			if threshold >= high:
				threshold = low

			n_left = position + 1
			missing_go_to_left = kind == 1 if has_missing[column] else n_left > n_rows - n_left

		return gain, column, threshold, missing_go_to_left

	def _gains(
		self,
		left: np.ndarray,
		right: np.ndarray,
		n_left: np.ndarray,
		n_right: np.ndarray,
		allowed: np.ndarray,
		directions: np.ndarray,
		bounds: Bounds,
	) -> np.ndarray:
		allowed = (
			allowed
			& (n_left >= self.min_samples_leaf)
			& (n_right >= self.min_samples_leaf)
			& (left[..., 0] >= self.min_weight_leaf)
			& (right[..., 0] >= self.min_weight_leaf)
		)
		constrained = allowed & (directions != 0)
		allowed[constrained] = bounds.allows(
			np.broadcast_to(directions, allowed.shape)[constrained],
			self.objective.mean(left[constrained]),
			self.objective.mean(right[constrained]),
		)

		gains = np.full(allowed.shape, -np.inf)
		gains[allowed] = self.objective.score(left[allowed]) + self.objective.score(right[allowed])

		return gains

	def _split(
		self,
		feature: int,
		threshold: float,
		missing_go_to_left: bool,
		rows: np.ndarray,
		left: np.ndarray,
		bounds: Bounds,
		categories: np.ndarray | None = None,
	) -> Split:
		left_rows, right_rows = rows[left], rows[~left]
		direction = int(self.directions[feature])
		children = (bounds, bounds)
		if direction != 0:
			means = [self._mean(child) for child in (left_rows, right_rows)]
			children = bounds.children(direction, *means)

		return Split(
			feature, threshold, missing_go_to_left, left_rows, right_rows, children, categories
		)

	def _mean(self, rows: np.ndarray) -> float:
		return float(self.objective.mean(self.statistics[rows].sum(axis=0)))
