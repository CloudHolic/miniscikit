"""Candidate splits kept within the leaf limits and the monotonic constraints."""

from typing import Protocol

import numpy as np

from minisk._trees.growth import NodeSummary, Split
from minisk._trees.measures import Measure
from minisk._trees.monotonic import Bounds

MIN_GAP = 1e-7


class SplitRules(Protocol):
	"""Choices of a split search that differ between kinds of trees."""

	def threshold(self, low: float, high: float) -> float:
		"""Threshold of a split between the neighboring values ``low`` and ``high``, maybe inf."""
		...

	def missing_go_to_left(self, feature: int, n_left: int, n_right: int) -> bool:
		"""Whether missing values go left in a split on ``feature`` of a node that has none."""
		...

	def prefers_last(self, features: np.ndarray) -> np.ndarray:
		"""Whether ties between the boundaries on each of ``features`` go to the largest one."""
		...


class TreeSplitRules:
	"""Rules of the decision trees, with missing values sent to the child with more samples."""

	def threshold(self, low: float, high: float) -> float:
		"""Threshold of a split between the neighboring values ``low`` and ``high``, maybe inf."""
		if high == np.inf:
			return np.inf

		threshold = low / 2 + high / 2

		return low if threshold >= high else threshold

	def missing_go_to_left(self, feature: int, n_left: int, n_right: int) -> bool:
		"""Whether missing values go left in a split on ``feature`` of a node that has none."""
		return n_left > n_right

	def prefers_last(self, features: np.ndarray) -> np.ndarray:
		"""Whether ties between the boundaries on each of ``features`` go to the largest one."""
		return np.zeros(len(features), dtype=bool)


class CandidateSplits:
	"""Base of the split searches, which judge each candidate by the sides of its children."""

	def __init__(
		self,
		X: np.ndarray,
		measure: Measure,
		rules: SplitRules,
		min_samples_leaf: int,
		min_weight_leaf: float,
		n_categories: np.ndarray,
		directions: np.ndarray,
	) -> None:
		self.X = X
		self.measure = measure
		self.rules = rules
		self.min_samples_leaf = min_samples_leaf
		self.min_weight_leaf = min_weight_leaf
		self.n_categories = n_categories
		self.directions = directions
		self.gap = X.dtype.type(MIN_GAP)

	def summary(self, rows: np.ndarray, bounds: Bounds) -> NodeSummary:
		"""Summary of the node holding ``rows``."""
		return self.measure.summary(rows, bounds)

	def varying(self, rows: np.ndarray) -> np.ndarray:
		"""Whether each feature takes more than one value in ``rows``, NaN included."""
		values = self.X[rows]
		low, high = np.fmin.reduce(values, axis=0), np.fmax.reduce(values, axis=0)
		missing = np.isnan(values).any(axis=0)

		return (high > low + self.gap) | (missing & ~np.isnan(low))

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
		measure = self.measure
		allowed = (
			allowed
			& (n_left >= self.min_samples_leaf)
			& (n_right >= self.min_samples_leaf)
			& (measure.weight(left) >= self.min_weight_leaf)
			& (measure.weight(right) >= self.min_weight_leaf)
		)
		pairs = np.broadcast_to(directions, allowed.shape)[allowed]
		gains = np.full(allowed.shape, -np.inf)
		gains[allowed] = measure.pair_scores(left[allowed], right[allowed], pairs, bounds)

		return gains

	def _best_candidate(
		self, gains: np.ndarray, features: np.ndarray
	) -> tuple[float, int, int] | None:
		"""Score, row and column of the best of the ``gains``, one column per feature."""
		# Each feature keeps its first maximum or, if it prefers so, its last;
		# then the earliest feature with the largest one wins.
		last = self.rules.prefers_last(features)
		candidates = np.argmax(gains, axis=0)
		if last.any():
			candidates[last] = len(gains) - 1 - np.argmax(gains[::-1, last], axis=0)

		column = int(np.argmax(gains[candidates, np.arange(len(features))]))
		candidate = int(candidates[column])
		score = float(gains[candidate, column])

		return None if score == -np.inf else (score, candidate, column)

	def _split(
		self,
		feature: int,
		threshold: float,
		missing_go_to_left: bool,
		rows: np.ndarray,
		left: np.ndarray,
		bounds: Bounds,
		score: float,
		categories: np.ndarray | None = None,
	) -> Split:
		direction = int(self.directions[feature])
		children = (bounds, bounds)
		if direction != 0:
			sides = self.measure.sides(rows, np.column_stack([left, ~left]))
			children = self.measure.children(sides[0], sides[1], direction, bounds)

		return Split(
			feature,
			threshold,
			missing_go_to_left,
			rows[left],
			rows[~left],
			children,
			score,
			categories,
		)
