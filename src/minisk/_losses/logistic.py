"""Logistic loss."""

import numpy as np

from minisk._core.numeric import sigmoid
from minisk._losses.loss import sample_sums


class Logistic:
	"""Negative log-likelihood of targets in [0, 1] under the sigmoid of the raw prediction."""

	def loss(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Loss of each sample, summed over its outputs."""
		return sample_sums(np.logaddexp(0, raw) - y_true * raw)

	def gradient(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Derivative of the loss by each raw prediction."""
		return sigmoid(raw) - y_true

	def hessian(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Second derivative of the loss by each raw prediction."""
		probabilities = sigmoid(raw)

		return probabilities * (1 - probabilities)

	def link(self, prediction: np.ndarray) -> np.ndarray:
		"""Raw prediction that gives each prediction."""
		return np.log(prediction) - np.log1p(-prediction)

	def inverse_link(self, raw: np.ndarray) -> np.ndarray:
		"""Prediction given by each raw prediction."""
		return sigmoid(raw)
