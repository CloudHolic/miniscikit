"""Losses trained in a form of their own, for columns of targets and raw scores."""

import numpy as np

from minisk._losses.cox import Cox
from minisk._losses.huber import Huber
from minisk._losses.log_cosh import LogCosh
from minisk._losses.logistic import Logistic
from minisk._losses.softmax import Softmax
from minisk._losses.squared_error import SquaredError
from minisk.extra.catboost._objectives.exact_leaves import (
	leaf_averages,
	leaf_log_cosh_centers,
	leaf_quantiles,
)


class Pinball:
	"""Pinball loss of the quantile of each output, flat within ``margin`` of the target."""

	def __init__(self, alphas: list[float], margin: float) -> None:
		self.alphas = np.array(alphas)
		self.margin = margin

	def loss(self, y: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Loss of each sample."""
		residuals = y - raw
		above = self.alphas * (residuals - self.margin)
		below = (self.alphas - 1) * (residuals + self.margin)

		return np.maximum(0, np.maximum(above, below)).sum(axis=1)

	def gradient(self, y: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Derivative of the loss by each raw score."""
		residuals = y - raw
		slopes = np.where(residuals > 0, -self.alphas, 1 - self.alphas)

		return np.where(np.abs(residuals) < self.margin, 0.0, slopes)

	def hessian(self, y: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Second derivative of the loss by each raw score."""
		return np.zeros(raw.shape)

	def leaf_values(
		self,
		y: np.ndarray,
		raw: np.ndarray,
		weights: np.ndarray,
		leaves: np.ndarray,
		n_leaves: int,
	) -> np.ndarray:
		"""Values of the leaves that minimize the loss when added to ``raw``."""
		return np.column_stack(
			[
				leaf_quantiles(y[:, 0] - scores, weights, leaves, n_leaves, alpha, self.margin)
				for scores, alpha in zip(raw.T, self.alphas.tolist(), strict=True)
			]
		)


class AbsolutePercentage:
	"""Absolute error divided by the size of the target, if that is above 1."""

	def loss(self, y: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Loss of each sample."""
		return (np.abs(y - raw) * self._shares(y))[:, 0]

	def gradient(self, y: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Derivative of the loss by each raw score."""
		return np.where(y > raw, -1.0, 1.0) * self._shares(y)

	def hessian(self, y: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Second derivative of the loss by each raw score."""
		return np.zeros(raw.shape)

	def leaf_values(
		self,
		y: np.ndarray,
		raw: np.ndarray,
		weights: np.ndarray,
		leaves: np.ndarray,
		n_leaves: int,
	) -> np.ndarray:
		"""Values of the leaves that minimize the loss when added to ``raw``."""
		shares = weights * self._shares(y)[:, 0]
		values = leaf_quantiles((y - raw)[:, 0], shares, leaves, n_leaves, 0.5, 0.0)

		return values[:, np.newaxis]

	def _shares(self, y: np.ndarray) -> np.ndarray:
		return 1 / np.maximum(1, np.abs(y))


class SquaredPercentage:
	"""Half the squared error divided by the square of the target."""

	def loss(self, y: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Loss of each sample."""
		return (((y - raw) / y) ** 2 / 2)[:, 0]

	def gradient(self, y: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Derivative of the loss by each raw score."""
		return (raw - y) / y**2

	def hessian(self, y: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Second derivative of the loss by each raw score."""
		return 1 / y**2

	def leaf_values(
		self,
		y: np.ndarray,
		raw: np.ndarray,
		weights: np.ndarray,
		leaves: np.ndarray,
		n_leaves: int,
	) -> np.ndarray:
		"""Averages of the leaves, where targets below 1 weigh no more than one of 1."""
		shares = weights / np.maximum(1, y[:, 0] ** 2)

		return leaf_averages((y - raw)[:, 0], shares, leaves, n_leaves)[:, np.newaxis]


class LogCoshCenters(LogCosh):
	"""Log-cosh loss with the leaf values that minimize it."""

	def leaf_values(
		self,
		y: np.ndarray,
		raw: np.ndarray,
		weights: np.ndarray,
		leaves: np.ndarray,
		n_leaves: int,
	) -> np.ndarray:
		"""Values of the leaves that minimize the loss when added to ``raw``."""
		return leaf_log_cosh_centers((y - raw)[:, 0], weights, leaves, n_leaves)[:, np.newaxis]


class OpenHuber(Huber):
	"""Huber loss that curves only strictly within ``delta`` of the target."""

	def hessian(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Second derivative of the loss by each raw score."""
		return (np.abs(raw - y_true) < self.delta).astype(np.float64)


class LogLinearPinball:
	"""Pinball loss of a quantile predicted as the exponential of the raw score."""

	def __init__(self, alpha: float) -> None:
		self.alpha = alpha

	def loss(self, y: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Loss of each sample."""
		residuals = y - np.exp(raw)

		return np.maximum(self.alpha * residuals, (self.alpha - 1) * residuals)[:, 0]

	def gradient(self, y: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Derivative of the loss by each raw score."""
		predicted = np.exp(raw)

		return predicted * np.where(y > predicted, -self.alpha, 1 - self.alpha)

	def hessian(self, y: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Second derivative of the loss by each raw score, as if the loss were linear."""
		return np.zeros(raw.shape)


class GaussianLikelihood:
	"""Negative log-likelihood of a normal mean and the logarithm of its deviation."""

	def loss(self, y: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Loss of each sample."""
		mean, log_deviation = raw.T

		return log_deviation + (y[:, 0] - mean) ** 2 * np.exp(-2 * log_deviation) / 2

	def gradient(self, y: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Derivative of the loss by each raw score, without the precision for the mean."""
		residuals = y[:, 0] - raw[:, 0]

		return np.column_stack([-residuals, 1 - residuals**2 * np.exp(-2 * raw[:, 1])])

	def hessian(self, y: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Second derivative of the loss by each raw score, without the precision for the mean."""
		squares = (y[:, 0] - raw[:, 0]) ** 2

		return np.column_stack([np.ones(len(raw)), 2 * squares * np.exp(-2 * raw[:, 1])])


class PresentSquaredError(SquaredError):
	"""Squared error of the targets that are not missing."""

	def loss(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Loss of each sample, summed over its outputs."""
		return super().loss(_filled(y_true, raw), raw)

	def gradient(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Derivative of the loss by each raw score."""
		return super().gradient(_filled(y_true, raw), raw)

	def hessian(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Second derivative of the loss by each raw score."""
		return (~np.isnan(y_true)).astype(np.float64)


class CoxHazard(Cox):
	"""Cox partial likelihood for a column of times."""

	def loss(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Loss of each sample."""
		return super().loss(y_true[:, 0], raw[:, 0])

	def gradient(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Derivative of the loss by each raw score."""
		return super().gradient(y_true[:, 0], raw[:, 0])[:, np.newaxis]

	def hessian(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Second derivative of the loss by each raw score."""
		return super().hessian(y_true[:, 0], raw[:, 0])[:, np.newaxis]


class MultiClass(Softmax):
	"""Multinomial logistic loss for a column of class numbers, with every second derivative."""

	def loss(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Loss of each sample."""
		return super().loss(y_true[:, 0], raw)

	def gradient(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Derivative of the loss by each raw score."""
		return super().gradient(y_true[:, 0], raw)

	def hessian(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Second derivatives of the loss by each pair of raw scores."""
		chances = self.inverse_link(raw)
		diagonal = chances[:, :, np.newaxis] * np.eye(raw.shape[1])

		return diagonal - chances[:, :, np.newaxis] * chances[:, np.newaxis]


class OneVersusAll(Logistic):
	"""Logistic loss of each class against all others, for a column of class numbers."""

	def loss(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Loss of each sample, summed over its outputs."""
		return super().loss(_indicators(y_true, raw), raw)

	def gradient(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Derivative of the loss by each raw score."""
		return super().gradient(_indicators(y_true, raw), raw)

	def hessian(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Second derivative of the loss by each raw score."""
		return super().hessian(_indicators(y_true, raw), raw)


def _filled(y: np.ndarray, raw: np.ndarray) -> np.ndarray:
	"""Targets with the raw scores in place of the missing ones, whose errors are then 0."""
	return np.where(np.isnan(y), raw, y)


def _indicators(y: np.ndarray, raw: np.ndarray) -> np.ndarray:
	return (y == np.arange(raw.shape[1])).astype(np.float64)
