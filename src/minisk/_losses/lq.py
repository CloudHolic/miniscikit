"""Power of the absolute difference."""

import numpy as np

from minisk._core.inputs import as_real
from minisk._losses.links import IdentityLink
from minisk._losses.loss import sample_sums


class Lq(IdentityLink):
	"""Absolute difference raised to the power ``q``."""

	def __init__(self, q: float) -> None:
		self.q = as_real("q", q, low=1)

	def loss(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Loss of each sample, summed over its outputs."""
		return sample_sums(np.abs(raw - y_true) ** self.q)

	def gradient(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Derivative of the loss by each raw prediction."""
		residuals = raw - y_true

		return self.q * np.abs(residuals) ** (self.q - 1) * np.sign(residuals)

	def hessian(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Second derivative of the loss by each raw prediction."""
		if self.q == 1:
			return np.zeros(np.shape(raw))

		# Below 2 the slope changes infinitely fast at the target.
		with np.errstate(divide="ignore"):
			return self.q * (self.q - 1) * np.abs(raw - y_true) ** (self.q - 2)
