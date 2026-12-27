"""Distances between samples of booleans, from the features that are true in one or both."""

from abc import abstractmethod

import numpy as np

from minisk._core.caller import warn_caller
from minisk._distances.metric import Metric
from minisk._distances.ratios import ratio
from minisk.exceptions import DataConversionWarning


class BooleanMetric(Metric):
	"""Distance from the total weight of the features by where they are true."""

	def __init__(self, weights: np.ndarray) -> None:
		self.weights = weights
		self.total = weights.sum()

	def prepare(self, x: np.ndarray) -> np.ndarray:
		"""Whether each value is not 0, warning if some are neither 0 nor 1."""
		if not ((x == 0) | (x == 1)).all():
			warn_caller(
				"The metric compares booleans, so every value other than 0 becomes true",
				DataConversionWarning,
			)

		return x != 0

	def between(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
		"""Distances along the last axis of arrays that broadcast."""
		return self.from_weights(self._weight(a & b), self._weight(a & ~b), self._weight(b & ~a))

	@abstractmethod
	def from_weights(self, both: np.ndarray, first: np.ndarray, second: np.ndarray) -> np.ndarray:
		"""Distances from the weights true in both samples, only the first and only the second."""

	def _weight(self, chosen: np.ndarray) -> np.ndarray:
		return np.vecdot(chosen.astype(np.float64), self.weights)


class Dice(BooleanMetric):
	"""Dice dissimilarity."""

	obeys_triangle = False

	def from_weights(self, both: np.ndarray, first: np.ndarray, second: np.ndarray) -> np.ndarray:
		"""Distances from the weights true in both samples, only the first and only the second."""
		return ratio(first + second, 2 * both + first + second)


class Jaccard(BooleanMetric):
	"""Jaccard dissimilarity."""

	def from_weights(self, both: np.ndarray, first: np.ndarray, second: np.ndarray) -> np.ndarray:
		"""Distances from the weights true in both samples, only the first and only the second."""
		return ratio(first + second, both + first + second)


class RogersTanimoto(BooleanMetric):
	"""Rogers-Tanimoto dissimilarity."""

	def from_weights(self, both: np.ndarray, first: np.ndarray, second: np.ndarray) -> np.ndarray:
		"""Distances from the weights true in both samples, only the first and only the second."""
		return 2 * (first + second) / (self.total + first + second)


class RussellRao(BooleanMetric):
	"""Russell-Rao dissimilarity."""

	def from_weights(self, both: np.ndarray, first: np.ndarray, second: np.ndarray) -> np.ndarray:
		"""Distances from the weights true in both samples, only the first and only the second."""
		return (self.total - both) / self.total


class SokalSneath(BooleanMetric):
	"""Sokal-Sneath dissimilarity."""

	def from_weights(self, both: np.ndarray, first: np.ndarray, second: np.ndarray) -> np.ndarray:
		"""Distances from the weights true in both samples, only the first and only the second."""
		return ratio(2 * (first + second), both + 2 * (first + second))


class Yule(BooleanMetric):
	"""Yule dissimilarity."""

	obeys_triangle = False

	def from_weights(self, both: np.ndarray, first: np.ndarray, second: np.ndarray) -> np.ndarray:
		"""Distances from the weights true in both samples, only the first and only the second."""
		neither = self.total - both - first - second

		return ratio(2 * first * second, both * neither + first * second)
