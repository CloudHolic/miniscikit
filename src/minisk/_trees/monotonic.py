"""Range of node predictions that keeps a tree monotonic in some features."""

from dataclasses import dataclass
from typing import Self

import numpy as np

type Limit = float | np.ndarray

# Mask of the candidate splits, or their features and boundaries.
type Candidates = np.ndarray | tuple[int | np.ndarray, int | np.ndarray]


@dataclass(frozen=True)
class Bounds:
	"""Lowest and highest mean that a node may predict."""

	lower: Limit = -np.inf
	upper: Limit = np.inf

	def at(self, candidates: Candidates) -> Self:
		"""Bounds of these candidate splits, the same for every one of them."""
		return self

	def allows(self, directions: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
		"""Whether children with these means stay in range and follow their feature's direction."""
		inside = (
			(left >= self.lower)
			& (left <= self.upper)
			& (right >= self.lower)
			& (right <= self.upper)
		)

		return inside & ((left - right) * directions <= 0)

	def children(self, direction: int, left: Limit, right: Limit) -> tuple[Bounds, Bounds]:
		"""Bounds of the children with these means of a split on a constrained feature."""
		middle = (left + right) / 2
		low, high = Bounds(self.lower, middle), Bounds(middle, self.upper)

		return (low, high) if direction > 0 else (high, low)
