"""Search for the best split by sorting the samples of a node on each feature."""

import numpy as np

from minisk._trees.growth import NodeSummary, Split
from minisk._trees.objectives import Objective

MIN_GAP = 1e-7
BATCH_SIZE = 2**20


class SortedSplits:
	"""Split search that tries the midpoint between every two neighboring values."""

	def __init__(
		self,
		X: np.ndarray,
		statistics: np.ndarray,
		objective: Objective,
		min_samples_leaf: int,
		min_weight_leaf: float,
	) -> None:
		self.X = X
		self.statistics = statistics
		self.objective = objective
		self.min_samples_leaf = min_samples_leaf
		self.min_weight_leaf = min_weight_leaf
		self.gap = X.dtype.type(MIN_GAP)

	def summary(self, rows: np.ndarray) -> NodeSummary:
		"""Summary of the node holding ``rows``."""
		sums = self.statistics[rows].sum(axis=0)
		impurity = float(self.objective.impurity(sums))

		return NodeSummary(self.objective.value(sums), impurity, float(sums[0]), len(rows))

	def varying(self, rows: np.ndarray) -> np.ndarray:
		"""Whether each feature takes more than one value in ``rows``, NaN included."""
		values = self.X[rows]
		low, high = np.fmin.reduce(values, axis=0), np.fmax.reduce(values, axis=0)
		missing = np.isnan(values).any(axis=0)

		return (high > low + self.gap) | (missing & ~np.isnan(low))

	def best(self, rows: np.ndarray, features: np.ndarray) -> Split | None:
		"""Split with the largest gain on one of ``features``, the first of them on ties."""
		if len(rows) < 2 * self.min_samples_leaf:
			return None

		batch = max(1, BATCH_SIZE // (len(rows) * self.statistics.shape[1]))
		found = [
			self._best_of(rows, features[start : start + batch])
			for start in range(0, len(features), batch)
		]
		gain, split = max(found, key=lambda pair: pair[0])

		return split if gain > -np.inf else None

	def _best_of(self, rows: np.ndarray, features: np.ndarray) -> tuple[float, Split | None]:
		values = self.X[np.ix_(rows, features)]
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
				self._gains(ahead, behind, n_ahead, n_rows - n_ahead, boundary),
				self._gains(
					ahead + missing_sums,
					behind_present,
					n_ahead + n_missing,
					n_present - n_ahead,
					boundary & has_missing,
				),
				self._gains(
					present.sum(axis=0)[np.newaxis],
					missing_sums[np.newaxis],
					n_present[np.newaxis],
					n_missing[np.newaxis],
					(has_missing & (n_present > 0))[np.newaxis],
				),
			]
		)

		# Transposed, the first maximum belongs to the earliest feature.
		column, candidate = divmod(int(np.argmax(gains.T)), len(gains))
		gain = float(gains[candidate, column])
		if gain == -np.inf:
			return gain, None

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

		return gain, self._split(rows, int(features[column]), threshold, missing_go_to_left)

	def _gains(
		self,
		left: np.ndarray,
		right: np.ndarray,
		n_left: np.ndarray,
		n_right: np.ndarray,
		allowed: np.ndarray,
	) -> np.ndarray:
		allowed = (
			allowed
			& (n_left >= self.min_samples_leaf)
			& (n_right >= self.min_samples_leaf)
			& (left[..., 0] >= self.min_weight_leaf)
			& (right[..., 0] >= self.min_weight_leaf)
		)
		gains = np.full(allowed.shape, -np.inf)
		gains[allowed] = self.objective.score(left[allowed]) + self.objective.score(right[allowed])

		return gains

	def _split(
		self, rows: np.ndarray, feature: int, threshold: float, missing_go_to_left: bool
	) -> Split:
		values = self.X[rows, feature]
		left = values <= threshold
		left[np.isnan(values)] = missing_go_to_left

		return Split(feature, threshold, missing_go_to_left, rows[left], rows[~left])
