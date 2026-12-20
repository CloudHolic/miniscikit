"""Candidate splits kept within the leaf limits and the monotonic constraints."""

import numpy as np

from minisk._trees.growth import NodeSummary, Split
from minisk._trees.measures import Measure
from minisk._trees.monotonic import Bounds

MIN_GAP = 1e-7


class CandidateSplits:
	"""Base of the split searches, which judge each candidate by the sides of its children."""

	def __init__(
		self,
		X: np.ndarray,
		measure: Measure,
		min_samples_leaf: int,
		min_weight_leaf: float,
		n_categories: np.ndarray,
		directions: np.ndarray,
	) -> None:
		self.X = X
		self.measure = measure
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
		constrained = allowed & (directions != 0)
		allowed[constrained] = bounds.allows(
			np.broadcast_to(directions, allowed.shape)[constrained],
			measure.center(left[constrained]),
			measure.center(right[constrained]),
		)

		gains = np.full(allowed.shape, -np.inf)
		gains[allowed] = measure.score(left[allowed]) + measure.score(right[allowed])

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
		direction = int(self.directions[feature])
		children = (bounds, bounds)
		if direction != 0:
			sides = self.measure.sides(rows, np.column_stack([left, ~left]))
			children = bounds.children(direction, *self.measure.center(sides))

		return Split(
			feature, threshold, missing_go_to_left, rows[left], rows[~left], children, categories
		)
