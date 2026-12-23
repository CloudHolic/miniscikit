"""Pseudo-Huber loss."""

import numpy as np

from minisk._losses.links import IdentityLink
from minisk._losses.loss import sample_sums


class PseudoHuber(IdentityLink):
	"""Smooth loss that is quadratic near the target and grows linearly beyond ``delta``."""

	def __init__(self, delta: float = 1.0) -> None:
		if not (np.isfinite(delta) and delta > 0):
			raise ValueError(f"delta must be positive and finite, got {delta}")

		self.delta = float(delta)

	def loss(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Loss of each sample, summed over its outputs."""
		return sample_sums(self.delta**2 * (self._scale(y_true, raw) - 1))

	def gradient(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Derivative of the loss by each raw prediction."""
		return (raw - y_true) / self._scale(y_true, raw)

	def hessian(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Second derivative of the loss by each raw prediction."""
		return self._scale(y_true, raw) ** -3

	def _scale(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		return np.sqrt(1 + ((raw - y_true) / self.delta) ** 2)
