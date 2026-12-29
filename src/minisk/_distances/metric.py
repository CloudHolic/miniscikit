"""Distances between samples, the same whether taken pair by pair or all at once."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from minisk._core.blocks import row_blocks


class Metric(ABC):
	"""Distance between samples in the form that ``prepare`` gives them."""

	obeys_triangle = True

	def prepare(self, x: np.ndarray) -> np.ndarray:
		"""Samples in the form that the other methods take."""
		return x

	@abstractmethod
	def between(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
		"""Distances along the last axis of arrays that broadcast."""

	def table(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
		"""Distance from each sample of ``a`` to each of ``b``."""
		distances = np.empty((len(a), len(b)))
		for rows in row_blocks(len(a), b.size):
			distances[rows] = self.between(a[rows, np.newaxis], b)

		return distances

	def ranks(self, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray | float]:
		"""Numbers in the order of the distances in ``table``, and the most each may be off."""
		return self.table(a, b), 0.0

	def within(self, a: np.ndarray, b: np.ndarray, radius: float) -> np.ndarray:
		"""Whether each sample of ``a`` is at most ``radius`` away from each of ``b``."""
		return self.between(a[:, np.newaxis], b) <= radius

	def _settled(
		self, a: np.ndarray, b: np.ndarray, radius: float, excess: np.ndarray, error: np.ndarray
	) -> np.ndarray:
		"""Signs of an ``excess`` over the radius, found again wherever the ``error`` hides them."""
		found = excess < 0
		rows, columns = np.nonzero(~(np.abs(excess) > error))
		found[rows, columns] = self.between(a[rows], b[columns]) <= radius

		return found


class DifferenceMetric(Metric):
	"""Distance that is the length of the difference between the samples."""

	@abstractmethod
	def length(self, differences: np.ndarray) -> np.ndarray:
		"""Lengths along the last axis, which grow with the size of each value."""

	def between(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
		"""Distances along the last axis of arrays that broadcast."""
		return self.length(a - b)


class CustomMetric(Metric):
	"""Distance given by a function of 2 samples."""

	def __init__(self, function: Callable[..., Any], arguments: Mapping[str, Any]) -> None:
		self.function = function
		self.arguments = arguments

	def between(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
		"""Distances along the last axis of arrays that broadcast."""
		a, b = np.broadcast_arrays(a, b)
		n_features = a.shape[-1]
		pairs = zip(a.reshape(-1, n_features), b.reshape(-1, n_features), strict=True)
		distances = [float(self.function(x, y, **self.arguments)) for x, y in pairs]

		return np.array(distances, dtype=np.float64).reshape(a.shape[:-1])

	def table(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
		"""Distance from each sample of ``a`` to each of ``b``, once per pair if they are one."""
		if b is not a:
			return self.between(a[:, np.newaxis], b)

		distances = np.empty((len(a), len(a)))
		rows, columns = np.triu_indices(len(a))
		distances[rows, columns] = distances[columns, rows] = self.between(a[rows], a[columns])

		return distances
