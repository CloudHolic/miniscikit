"""Hinge loss."""

import numpy as np

from minisk._losses.links import IdentityLink
from minisk._losses.loss import sample_sums


class Hinge(IdentityLink):
	"""Hinge loss of targets 0 and 1, which count as -1 and 1."""

	def loss(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Loss of each sample, summed over its outputs."""
		return sample_sums(np.maximum(0, 1 - (2 * y_true - 1) * raw))

	def gradient(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Derivative of the loss by each raw prediction."""
		signs = 2 * y_true - 1

		return np.where(signs * raw < 1, -signs, 0.0)

	def hessian(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Second derivative of the loss by each raw prediction."""
		return np.zeros(np.shape(raw))
