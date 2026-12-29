"""Lengths of the difference between samples."""

import numpy as np

from minisk._distances.metric import DifferenceMetric


class ScaledMetric(DifferenceMetric):
	"""Length of the difference after each feature is multiplied by its scale, if any."""

	def __init__(self, scales: np.ndarray | None = None) -> None:
		self.scales = scales

	def prepare(self, x: np.ndarray) -> np.ndarray:
		"""Samples with their features multiplied by the scales."""
		return x if self.scales is None else x * self.scales


class SquaredEuclidean(ScaledMetric):
	"""Sum of the squared differences."""

	obeys_triangle = False

	def length(self, differences: np.ndarray) -> np.ndarray:
		"""Sums of squares along the last axis."""
		return np.vecdot(differences, differences)

	def ranks(self, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray | float]:
		"""Squared distances from a matrix product, and the most each may be off."""
		norms = np.vecdot(a, a)[:, np.newaxis] + np.vecdot(b, b)

		return norms - 2 * (a @ b.T), self._rounding(a, norms)

	def within(self, a: np.ndarray, b: np.ndarray, radius: float) -> np.ndarray:
		"""Whether each sample of ``a`` is at most ``radius`` away from each of ``b``."""
		return self._within(a, b, radius, radius)

	def _within(self, a: np.ndarray, b: np.ndarray, radius: float, square: float) -> np.ndarray:
		norms = np.vecdot(a, a)[:, np.newaxis] + np.vecdot(b, b)
		excess = norms - 2 * (a @ b.T) - square

		return self._settled(a, b, radius, excess, self._rounding(a, norms + square))

	def _rounding(self, a: np.ndarray, size: np.ndarray) -> np.ndarray:
		return 4 * (a.shape[1] + 4) * np.finfo(np.float64).eps * size


class Euclidean(SquaredEuclidean):
	"""Square root of the sum of the squared differences."""

	obeys_triangle = True

	def length(self, differences: np.ndarray) -> np.ndarray:
		"""Square roots of the sums of squares along the last axis."""
		return np.sqrt(super().length(differences))

	def within(self, a: np.ndarray, b: np.ndarray, radius: float) -> np.ndarray:
		"""Whether each sample of ``a`` is at most ``radius`` away from each of ``b``."""
		return self._within(a, b, radius, radius * radius)


class Mahalanobis(Euclidean):
	"""Euclidean distance after the samples are multiplied by the matrix ``factor``."""

	def __init__(self, factor: np.ndarray) -> None:
		super().__init__()
		self.factor = factor

	def prepare(self, x: np.ndarray) -> np.ndarray:
		"""Samples multiplied by the matrix."""
		return x @ self.factor


class Manhattan(ScaledMetric):
	"""Sum of the absolute differences."""

	def length(self, differences: np.ndarray) -> np.ndarray:
		"""Sums of the absolute values along the last axis."""
		return np.abs(differences).sum(axis=-1)


class Chebyshev(ScaledMetric):
	"""Largest absolute difference."""

	def length(self, differences: np.ndarray) -> np.ndarray:
		"""Largest absolute values along the last axis."""
		return np.abs(differences).max(axis=-1)


class Minkowski(ScaledMetric):
	"""Root of the sum of the absolute differences to the power ``p``."""

	def __init__(self, p: float, scales: np.ndarray | None = None) -> None:
		super().__init__(scales)
		self.p = p
		self.obeys_triangle = p >= 1

	def length(self, differences: np.ndarray) -> np.ndarray:
		"""Roots of the sums of powers along the last axis."""
		return (np.abs(differences) ** self.p).sum(axis=-1) ** (1 / self.p)
