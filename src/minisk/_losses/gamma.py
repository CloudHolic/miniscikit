"""Gamma deviance."""

import numpy as np

from minisk._losses.links import LogLink
from minisk._losses.loss import sample_sums


class Gamma(LogLink):
	"""Negative log-likelihood of positive targets whose mean is the exponential of the raw one."""

	def loss(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Loss of each sample, summed over its outputs."""
		return sample_sums(y_true * np.exp(-raw) + raw)

	def gradient(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Derivative of the loss by each raw prediction."""
		return 1 - y_true * np.exp(-raw)

	def hessian(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Second derivative of the loss by each raw prediction."""
		return y_true * np.exp(-raw)
