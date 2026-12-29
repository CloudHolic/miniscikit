"""Shares in which samples differ."""

import numpy as np

from minisk._distances.metric import Metric


class FeatureShares(Metric):
	"""Distance that adds up the features, each times its weight."""

	def __init__(self, weights: np.ndarray) -> None:
		self.weights = weights


class Canberra(FeatureShares):
	"""Sum of the absolute differences, each relative to the size of the values."""

	def between(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
		"""Distances along the last axis of arrays that broadcast."""
		return np.vecdot(ratio(np.abs(a - b), np.abs(a) + np.abs(b)), self.weights)


class BrayCurtis(FeatureShares):
	"""Sum of the absolute differences relative to that of the absolute sums."""

	obeys_triangle = False

	def between(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
		"""Distances along the last axis of arrays that broadcast."""
		return ratio(np.vecdot(np.abs(a - b), self.weights), np.vecdot(np.abs(a + b), self.weights))


class ChiSquared(Metric):
	"""Sum of the squared differences, each relative to the sum of the non-negative values."""

	obeys_triangle = False

	def between(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
		"""Distances along the last axis of arrays that broadcast."""
		return ratio((a - b) ** 2, a + b).sum(axis=-1)


class Hamming(FeatureShares):
	"""Share of the features that differ."""

	def between(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
		"""Distances along the last axis of arrays that broadcast."""
		return np.vecdot((a != b).astype(np.float64), self.weights) / self.weights.sum()


def ratio(numerators: np.ndarray, denominators: np.ndarray) -> np.ndarray:
	"""Ratios of non-negative values, 0 where both are 0."""
	with np.errstate(divide="ignore", invalid="ignore"):
		return np.where(numerators == 0, 0.0, numerators / denominators)
