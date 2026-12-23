"""Squared error of the logarithms of one plus the target and the prediction."""

import numpy as np

from minisk._losses.links import IdentityLink
from minisk._losses.loss import sample_sums


class SquaredLogError(IdentityLink):
	"""Half the squared difference between ``log(1 + raw)`` and ``log(1 + y)``."""

	def loss(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Loss of each sample, summed over its outputs."""
		return sample_sums((np.log1p(raw) - np.log1p(y_true)) ** 2 / 2)

	def gradient(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Derivative of the loss by each raw prediction."""
		return (np.log1p(raw) - np.log1p(y_true)) / (1 + raw)

	def hessian(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Second derivative of the loss by each raw prediction."""
		return (1 - np.log1p(raw) + np.log1p(y_true)) / (1 + raw) ** 2
