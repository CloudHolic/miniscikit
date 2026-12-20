"""Search for a split among one random candidate on each feature."""

import numpy as np

from minisk._trees.candidates import CandidateSplits
from minisk._trees.growth import Split
from minisk._trees.measures import Measure
from minisk._trees.monotonic import Bounds
from minisk._trees.structure import N_CATEGORIES

type _Candidate = tuple[float, bool, np.ndarray, np.ndarray | None]


class RandomSplits(CandidateSplits):
	"""Split search that draws a threshold or a set of categories for each feature."""

	def __init__(
		self,
		X: np.ndarray,
		measure: Measure,
		min_samples_leaf: int,
		min_weight_leaf: float,
		n_categories: np.ndarray,
		directions: np.ndarray,
		rng: np.random.Generator,
	) -> None:
		super().__init__(X, measure, min_samples_leaf, min_weight_leaf, n_categories, directions)
		self.rng = rng

	def best(self, rows: np.ndarray, features: np.ndarray, bounds: Bounds) -> Split | None:
		"""Split with the largest gain on one of ``features``, the first of them on ties."""
		drawn = [
			self._draw_categorical(rows, feature)
			if self.n_categories[feature] > 0
			else self._draw_numeric(rows, feature)
			for feature in features.tolist()
		]
		members = np.column_stack([left for _, _, left, _ in drawn])
		n_left = members.sum(axis=0)
		n_right = len(rows) - n_left

		gains = self._gains(
			self.measure.sides(rows, members),
			self.measure.sides(rows, ~members),
			n_left,
			n_right,
			(n_left > 0) & (n_right > 0),
			self.directions[features],
			bounds,
		)
		chosen = int(np.argmax(gains))
		if gains[chosen] == -np.inf:
			return None

		threshold, missing_go_to_left, left, categories = drawn[chosen]

		return self._split(
			int(features[chosen]), threshold, missing_go_to_left, rows, left, bounds, categories
		)

	def _draw_numeric(self, rows: np.ndarray, feature: int) -> _Candidate:
		values = self.X[rows, feature]
		missing = np.isnan(values)
		low, high = float(values[~missing].min()), float(values[~missing].max())

		threshold = float(self.rng.uniform(low, high))
		if threshold == high:
			threshold = low

		left = values <= threshold
		if missing.any():
			missing_go_to_left = bool(self.rng.integers(2))
			left[missing] = missing_go_to_left
		else:
			missing_go_to_left = 2 * int(left.sum()) > len(rows)

		return threshold, missing_go_to_left, left, None

	def _draw_categorical(self, rows: np.ndarray, feature: int) -> _Candidate:
		values = self.X[rows, feature]
		missing = np.isnan(values)
		codes = values[~missing].astype(np.intp)
		n_categories = int(self.n_categories[feature])

		# Every category of the feature gets a side, with the missing values last, until both
		# children of the node have samples.
		left = np.empty(len(rows), dtype=bool)
		while True:
			sides = self.rng.integers(2, size=n_categories + 1).astype(bool)
			left[~missing], left[missing] = sides[codes], sides[-1]
			if left.any() and not left.all():
				break

		categories = np.zeros(N_CATEGORIES, dtype=bool)
		categories[:n_categories] = sides[:-1]
		missing_go_to_left = bool(sides[-1]) if missing.any() else 2 * int(left.sum()) > len(rows)

		return -np.inf, missing_go_to_left, left, categories
