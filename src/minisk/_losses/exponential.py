"""Exponential loss."""

import numpy as np

from minisk._losses.links import HalfLogitLink
from minisk._losses.loss import sample_sums


class Exponential(HalfLogitLink):
	"""Exponential of the negative raw prediction, whose sign is flipped for targets of 0."""

	def loss(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Loss of each sample, summed over its outputs."""
		return sample_sums(self.hessian(y_true, raw))

	def gradient(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Derivative of the loss by each raw prediction."""
		return (1 - 2 * y_true) * self.hessian(y_true, raw)

	def hessian(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Second derivative of the loss by each raw prediction."""
		return np.exp((1 - 2 * y_true) * raw)
