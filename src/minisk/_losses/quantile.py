"""Pinball loss of a quantile."""

import numpy as np

from minisk._losses.links import IdentityLink
from minisk._losses.loss import sample_sums


class Quantile(IdentityLink):
	"""Pinball loss, which weighs targets above the raw prediction by ``alpha``."""

	def __init__(self, alpha: float) -> None:
		if not 0 <= alpha <= 1:
			raise ValueError(f"alpha must be in [0, 1], got {alpha}")

		self.alpha = float(alpha)

	def loss(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Loss of each sample, summed over its outputs."""
		residuals = y_true - raw

		return sample_sums(np.maximum(self.alpha * residuals, (self.alpha - 1) * residuals))

	def gradient(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Derivative of the loss by each raw prediction."""
		return np.where(y_true > raw, -self.alpha, 1 - self.alpha)

	def hessian(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Second derivative of the loss by each raw prediction."""
		return np.zeros(np.shape(raw))
