"""Expectile loss."""

import numpy as np

from minisk._losses.links import IdentityLink
from minisk._losses.loss import sample_sums


class Expectile(IdentityLink):
	"""Squared difference, times ``alpha`` below the target and ``1 - alpha`` above it."""

	def __init__(self, alpha: float) -> None:
		if not 0 <= alpha <= 1:
			raise ValueError(f"alpha must be between 0 and 1, got {alpha}")

		self.alpha = float(alpha)

	def loss(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Loss of each sample, summed over its outputs."""
		return sample_sums(self._factors(y_true, raw) * (raw - y_true) ** 2)

	def gradient(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Derivative of the loss by each raw prediction."""
		return 2 * self._factors(y_true, raw) * (raw - y_true)

	def hessian(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Second derivative of the loss by each raw prediction."""
		return 2 * self._factors(y_true, raw)

	def _factors(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		return np.where(raw < y_true, self.alpha, 1 - self.alpha)
