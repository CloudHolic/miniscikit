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
