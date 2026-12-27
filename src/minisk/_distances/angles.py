"""Angles between samples and between points on a sphere."""

import numpy as np

from minisk._distances.metric import Metric


class Cosine(Metric):
	"""1 minus the cosine of the angle between the samples."""

	obeys_triangle = False

	def prepare(self, x: np.ndarray) -> np.ndarray:
		"""Samples divided by their norms, except those of norm 0."""
		# The squares of the largest and smallest values would overflow or vanish.
		sizes = np.abs(x).max(axis=1, keepdims=True)
		scaled = x / np.where(sizes == 0, 1, sizes)
		norms = np.linalg.norm(scaled, axis=1, keepdims=True)

		return scaled / np.where(norms == 0, 1, norms)

	def between(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
		"""Distances along the last axis of arrays that broadcast."""
		return np.clip(1 - np.vecdot(a, b), 0, 2)

	def table(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
		"""Distance from each sample of ``a`` to each of ``b``."""
		return np.clip(1 - a @ b.T, 0, 2)

	def within(self, a: np.ndarray, b: np.ndarray, radius: float) -> np.ndarray:
		"""Whether each sample of ``a`` is at most ``radius`` away from each of ``b``."""
		excess = self.table(a, b) - radius
		error = np.full_like(excess, 4 * (a.shape[1] + 4) * np.finfo(np.float64).eps)

		return self._settled(a, b, radius, excess, error)


class Correlation(Cosine):
	"""1 minus the correlation of the samples, NaN if one is constant."""

	def __init__(self, weights: np.ndarray) -> None:
		self.weights = weights

	def prepare(self, x: np.ndarray) -> np.ndarray:
		"""Samples less their mean, divided by the norm of that."""
		constant = np.ptp(x[:, self.weights > 0], axis=1) == 0
		centered = x - np.average(x, axis=1, weights=self.weights)[:, np.newaxis]
		prepared = super().prepare(centered * np.sqrt(self.weights))
		prepared[constant] = np.nan

		return prepared


class Haversine(Metric):
	"""Angle between points on a sphere, given as latitude and longitude in radians."""

	def prepare(self, x: np.ndarray) -> np.ndarray:
		"""Samples as given, which must have 2 features."""
		if x.shape[1] != 2:
			raise ValueError(
				f'metric="haversine" needs latitude and longitude, got {x.shape[1]} features'
			)

		return x

	def between(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
		"""Distances along the last axis of arrays that broadcast."""
		sines = np.sin((a - b) / 2) ** 2
		squares = sines[..., 0] + np.cos(a[..., 0]) * np.cos(b[..., 0]) * sines[..., 1]

		return 2 * np.arcsin(np.sqrt(np.clip(squares, 0, 1)))
