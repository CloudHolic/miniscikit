"""Fair loss."""

import numpy as np

from minisk._losses.links import IdentityLink
from minisk._losses.loss import sample_sums


class Fair(IdentityLink):
	"""Loss that is quadratic near the target and grows like ``c`` times the distance far away."""

	def __init__(self, c: float) -> None:
		if not (np.isfinite(c) and c > 0):
			raise ValueError(f"c must be positive and finite, got {c}")

		self.c = float(c)

	def loss(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Loss of each sample, summed over its outputs."""
		scaled = np.abs(raw - y_true) / self.c

		return sample_sums(self.c**2 * (scaled - np.log1p(scaled)))

	def gradient(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Derivative of the loss by each raw prediction."""
		residuals = raw - y_true

		return self.c * residuals / (np.abs(residuals) + self.c)

	def hessian(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Second derivative of the loss by each raw prediction."""
		return self.c**2 / (np.abs(raw - y_true) + self.c) ** 2
