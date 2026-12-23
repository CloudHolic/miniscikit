"""Evaluation of the samples on each side of candidate splits."""

from typing import Protocol

import numpy as np

from minisk._trees.growth import NodeSummary
from minisk._trees.monotonic import Bounds


class Measure(Protocol):
	"""Criterion that describes a set of samples by a vector of ``width`` values, its side."""

	width: int

	def summary(self, rows: np.ndarray, bounds: Bounds) -> NodeSummary:
		"""Summary of the node holding ``rows``."""
		...

	def sides(self, rows: np.ndarray, members: np.ndarray) -> np.ndarray:
		"""Side of the ``rows`` in each column of the boolean ``members``, one row per column."""
		...

	def boundaries(
		self, rows: np.ndarray, order: np.ndarray, missing: np.ndarray
	) -> list[tuple[np.ndarray, np.ndarray]]:
		"""Sides of each boundary, with NaN sent right, sent left, and right alone."""
		...

	def weight(self, sides: np.ndarray) -> np.ndarray:
		"""Total weight of each side."""
		...

	def score(self, sides: np.ndarray, bounds: Bounds) -> np.ndarray:
		"""Score of each side, so that a split gains the children's scores less the parent's."""
		...

	def center(self, sides: np.ndarray, bounds: Bounds) -> np.ndarray:
		"""Prediction of the first target for each side."""
		...

	def pair_scores(
		self, left: np.ndarray, right: np.ndarray, directions: np.ndarray, bounds: Bounds
	) -> np.ndarray:
		"""Scores of both sides of each pair, -inf where the pair breaks its feature's direction."""
		...

	def children(
		self, left: np.ndarray, right: np.ndarray, direction: int, bounds: Bounds
	) -> tuple[Bounds, Bounds]:
		"""Bounds of the two sides of a split on a feature with a ``direction``."""
		...


def scores_by_centers(
	measure: Measure, left: np.ndarray, right: np.ndarray, directions: np.ndarray, bounds: Bounds
) -> np.ndarray:
	"""Scores of both sides of each pair, -inf where their centers leave the bounds or order."""
	scores = measure.score(left, bounds) + measure.score(right, bounds)
	constrained = directions != 0

	allowed = ~constrained
	allowed[constrained] = bounds.allows(
		directions[constrained],
		measure.center(left[constrained], bounds),
		measure.center(right[constrained], bounds),
	)

	return np.where(allowed, scores, -np.inf)


def children_by_centers(
	measure: Measure, left: np.ndarray, right: np.ndarray, direction: int, bounds: Bounds
) -> tuple[Bounds, Bounds]:
	"""Bounds of the two sides of a split, which meet halfway between their centers."""
	return bounds.children(direction, *measure.center(np.stack([left, right]), bounds))
