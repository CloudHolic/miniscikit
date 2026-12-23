"""Measure of samples by the sums of their statistics."""

import numpy as np

from minisk._trees.growth import NodeSummary
from minisk._trees.measures import children_by_centers, scores_by_centers
from minisk._trees.monotonic import Bounds
from minisk._trees.objectives import Objective


class SumMeasure:
	"""Measure whose side of a set of samples is the sum of their statistics."""

	def __init__(self, statistics: np.ndarray, objective: Objective) -> None:
		self.statistics = statistics
		self.objective = objective
		self.width = statistics.shape[1]

	def root(self) -> Bounds:
		"""Condition of the root."""
		return Bounds()

	def summary(self, rows: np.ndarray, bounds: Bounds) -> NodeSummary:
		"""Summary of the node holding ``rows``."""
		sums = self.statistics[rows].sum(axis=0)
		value = self.objective.clip(self.objective.value(sums), bounds.lower, bounds.upper)
		impurity = float(self.objective.impurity(sums))
		score = float(self.objective.score(sums, bounds))

		return NodeSummary(value, impurity, score, float(sums[0]), len(rows))

	def sides(self, rows: np.ndarray, members: np.ndarray) -> np.ndarray:
		"""Side of the ``rows`` in each column of the boolean ``members``, one row per column."""
		statistics = self.statistics[rows]

		return np.stack([statistics[column].sum(axis=0) for column in members.T])

	def boundaries(
		self, rows: np.ndarray, order: np.ndarray, missing: np.ndarray
	) -> list[tuple[np.ndarray, np.ndarray]]:
		"""Sides of each boundary, with NaN sent right, sent left, and right alone."""
		stats = self.statistics[rows][order]
		missing_sums = (stats * missing[..., np.newaxis]).sum(axis=0)
		present = np.where(missing[..., np.newaxis], 0, stats)

		# Sums on each side of a boundary come from separate passes to keep them exact.
		ahead = np.cumsum(stats, axis=0)[:-1]
		behind = np.cumsum(stats[::-1], axis=0)[::-1][1:]
		behind_present = np.cumsum(present[::-1], axis=0)[::-1][1:]

		return [
			(ahead, behind),
			(ahead + missing_sums, behind_present),
			(present.sum(axis=0)[np.newaxis], missing_sums[np.newaxis]),
		]

	def weight(self, sides: np.ndarray) -> np.ndarray:
		"""Total weight of each side."""
		return sides[..., 0]

	def score(self, sides: np.ndarray, bounds: Bounds) -> np.ndarray:
		"""Score of each side, so that a split gains the children's scores less the parent's."""
		return self.objective.score(sides, bounds)

	def center(self, sides: np.ndarray, bounds: Bounds) -> np.ndarray:
		"""Prediction of the first target for each side."""
		return self.objective.mean(sides, bounds)

	def pair_scores(
		self,
		left: np.ndarray,
		right: np.ndarray,
		n_left: np.ndarray,
		n_right: np.ndarray,
		directions: np.ndarray,
		bounds: Bounds,
	) -> np.ndarray:
		"""Scores of both sides of each pair, -inf where the pair breaks its feature's direction."""
		return scores_by_centers(self, left, right, directions, bounds)

	def children(
		self,
		rows: np.ndarray,
		left: np.ndarray,
		n_left: int,
		n_right: int,
		direction: int,
		bounds: Bounds,
	) -> tuple[Bounds, Bounds]:
		"""Conditions of the rows on each side of a split on a feature with a ``direction``."""
		return children_by_centers(self, rows, left, direction, bounds)
