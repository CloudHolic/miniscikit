"""Absolute error."""

import numpy as np

from minisk._losses.links import IdentityLink
from minisk._losses.loss import sample_sums


class AbsoluteError(IdentityLink):
	"""Absolute difference between the raw prediction and the target."""

	def loss(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Loss of each sample, summed over its outputs."""
		return sample_sums(np.abs(raw - y_true))

	def gradient(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Derivative of the loss by each raw prediction."""
		return np.sign(raw - y_true)

	def hessian(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Second derivative of the loss by each raw prediction."""
		return np.zeros(np.shape(raw))
