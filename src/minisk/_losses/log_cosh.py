"""Logarithm of the hyperbolic cosine of the difference."""

import numpy as np

from minisk._losses.links import IdentityLink
from minisk._losses.loss import sample_sums


class LogCosh(IdentityLink):
	"""Loss that is quadratic near the target and grows like the distance far away."""

	def loss(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Loss of each sample, summed over its outputs."""
		distances = np.abs(raw - y_true)

		return sample_sums(distances + np.log1p(np.exp(-2 * distances)) - np.log(2))

	def gradient(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Derivative of the loss by each raw prediction."""
		return np.tanh(raw - y_true)

	def hessian(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Second derivative of the loss by each raw prediction."""
		# The square of the hyperbolic cosine itself overflows far from the target.
		decay = np.exp(-2 * np.abs(raw - y_true))

		return 4 * decay / (1 + decay) ** 2
