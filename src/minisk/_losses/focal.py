"""Focal loss."""

import numpy as np

from minisk._core.numeric import sigmoid
from minisk._losses.links import LogitLink
from minisk._losses.loss import sample_sums


class Focal(LogitLink):
	"""Logistic loss of targets 0 and 1 that fades as the chance of the target grows."""

	def __init__(self, alpha: float, gamma: float) -> None:
		if not 0 < alpha < 1:
			raise ValueError(f"alpha must be strictly between 0 and 1, got {alpha}")
		if not (np.isfinite(gamma) and gamma > 0):
			raise ValueError(f"gamma must be positive and finite, got {gamma}")

		self.alpha = float(alpha)
		self.gamma = float(gamma)

	def loss(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Loss of each sample, summed over its outputs."""
		factors, _, misses, logs = self._parts(y_true, raw)

		return sample_sums(-factors * misses**self.gamma * logs)

	def gradient(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Derivative of the loss by each raw prediction."""
		factors, hits, misses, logs = self._parts(y_true, raw)
		slopes = misses ** (self.gamma + 1) - self.gamma * hits * misses**self.gamma * logs

		return np.where(y_true == 1, -1.0, 1.0) * factors * slopes

	def hessian(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Second derivative of the loss by each raw prediction."""
		factors, hits, misses, logs = self._parts(y_true, raw)
		gamma = self.gamma
		bends = misses ** (gamma + 1) * (gamma * logs + 2 * gamma + 1)

		return factors * hits * (bends - gamma**2 * hits * misses**gamma * logs)

	def _parts(
		self, y_true: np.ndarray, raw: np.ndarray
	) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
		"""Factor of each target, the chances of it and of the other, and the log of the first."""
		margins = np.where(y_true == 1, raw, -raw)
		factors = np.where(y_true == 1, self.alpha, 1 - self.alpha)

		return factors, sigmoid(margins), sigmoid(-margins), -np.logaddexp(0, -margins)
