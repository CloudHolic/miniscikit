"""Huber loss."""

import numpy as np

from minisk._losses.links import IdentityLink
from minisk._losses.loss import sample_sums


class Huber(IdentityLink):
	"""Loss that is quadratic within ``delta`` of the target and grows linearly beyond."""

	def __init__(self, delta: float) -> None:
		if not (np.isfinite(delta) and delta > 0):
			raise ValueError(f"delta must be positive and finite, got {delta}")

		self.delta = float(delta)

	def loss(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Loss of each sample, summed over its outputs."""
		distances = np.abs(raw - y_true)
		linear = self.delta * (distances - self.delta / 2)

		return sample_sums(np.where(distances <= self.delta, distances**2 / 2, linear))

	def gradient(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Derivative of the loss by each raw prediction."""
		return np.clip(raw - y_true, -self.delta, self.delta)

	def hessian(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Second derivative of the loss by eacch raw prediction."""
		return (np.abs(raw - y_true) <= self.delta).astype(np.float64)
