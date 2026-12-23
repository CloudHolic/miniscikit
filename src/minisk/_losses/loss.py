"""Interface of the losses, and the sum of their values over the outputs of each sample."""

from typing import Protocol

import numpy as np


class Loss(Protocol):
	"""Loss of each sample from raw predictions shaped like its targets, with one per output."""

	def loss(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Loss of each sample, summed over its outputs."""
		...

	def gradient(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Derivative of the loss by each raw prediction."""
		...

	def hessian(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Second derivative of the loss by each raw prediction."""
		...

	def link(self, prediction: np.ndarray) -> np.ndarray:
		"""Raw prediction that gives each prediction."""
		...

	def inverse_link(self, raw: np.ndarray) -> np.ndarray:
		"""Prediction given by each raw prediction."""
		...


def sample_sums(values: np.ndarray) -> np.ndarray:
	"""Sum of ``values`` over the outputs of each sample."""
	return values if values.ndim == 1 else values.sum(axis=1)
