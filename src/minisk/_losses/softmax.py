"""Multinomial logistic loss."""

import numpy as np

from minisk._core.numeric import logsumexp, softmax


class Softmax:
	"""Negative log-likelihood of class numbers under the softmax of one raw score per class."""

	def loss(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Loss of each sample, summed over its outputs."""
		return logsumexp(raw, axis=1) - (raw * self._indicators(y_true, raw)).sum(axis=1)

	def gradient(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Derivative of the loss by each raw prediction."""
		return softmax(raw, axis=1) - self._indicators(y_true, raw)

	def hessian(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Second derivative of the loss by each raw prediction."""
		probabilities = softmax(raw, axis=1)

		return probabilities * (1 - probabilities)

	def link(self, prediction: np.ndarray) -> np.ndarray:
		"""Raw prediction that gives each prediction."""
		return np.log(prediction)

	def inverse_link(self, raw: np.ndarray) -> np.ndarray:
		"""Prediction given by each raw prediction."""
		return softmax(raw, axis=1)

	def _indicators(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		return np.asarray(y_true)[:, np.newaxis] == np.arange(raw.shape[1])
