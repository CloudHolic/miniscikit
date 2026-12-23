"""Poisson deviance."""

import numpy as np

from minisk._losses.links import LogLink
from minisk._losses.loss import sample_sums


class Poisson(LogLink):
	"""Negative log-likelihood of counts whose mean is the exponential of the raw prediction."""

	def loss(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Loss of each sample, summed over its outputs."""
		return sample_sums(np.exp(raw) - y_true * raw)

	def gradient(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Derivative of the loss by each raw prediction."""
		return np.exp(raw) - y_true

	def hessian(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Second derivative of the loss by each raw prediction."""
		return np.exp(raw)
