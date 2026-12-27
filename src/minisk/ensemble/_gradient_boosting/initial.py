"""Estimators that give the predictions which the first tree starts from."""

import inspect
from collections.abc import Callable
from typing import Any, Protocol, Self, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike

from minisk._boosting.quantiles import lower_quantile
from minisk._core.estimator import ProbabilityClassifier, Regressor


@runtime_checkable
class InitialEstimator(Protocol):
	"""An estimator of any library that can give the starting predictions."""

	@property
	def fit(self) -> Callable[..., Any]:
		"""Method that fits the estimator to the samples and targets."""
		...

	@property
	def predict(self) -> Callable[..., Any]:
		"""Method that predicts the targets of samples."""
		...


@runtime_checkable
class InitialClassifier(InitialEstimator, Protocol):
	"""An initial estimator that predicts probabilities."""

	@property
	def predict_proba(self) -> Callable[..., Any]:
		"""Method that predicts the probability of each class."""
		...


class ConstantRegressor(Regressor):
	"""Predicts the mean of the targets, or one of their quantiles, for every sample."""

	constant_: float

	def __init__(self, quantile: float | None = None) -> None:
		self.quantile = quantile

	def fit(self, x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> Self:
		"""Find the constant that fits the targets."""
		if self.quantile is None:
			self.constant_ = float(np.average(y, weights=sample_weight))
		elif sample_weight is None:
			self.constant_ = float(np.quantile(y, self.quantile))
		else:
			self.constant_ = lower_quantile(y, self.quantile, sample_weight)
		self.n_features_in_ = x.shape[1]

		return self

	def predict(self, x: ArrayLike) -> np.ndarray:
		"""The constant for each sample."""
		return np.full(len(self._as_new_samples(x)), self.constant_)


class PriorClassifier(ProbabilityClassifier):
	"""Predicts the proportions of the classes for every sample."""

	class_prior_: np.ndarray

	def fit(self, x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> Self:
		"""Find the proportions of the classes."""
		self.classes_, codes = np.unique(y, return_inverse=True)
		counts = np.bincount(codes, sample_weight)
		self.class_prior_ = counts / counts.sum()
		self.n_features_in_ = x.shape[1]

		return self

	def predict_proba(self, x: ArrayLike) -> np.ndarray:
		"""Proportions of the classes for each sample."""
		return np.tile(self.class_prior_, (len(self._as_new_samples(x)), 1))


def fit_initial(
	init: InitialEstimator, x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None
) -> None:
	"""Fit the estimator, passing on the weights only if there are any."""
	if sample_weight is None:
		init.fit(x, y)
	elif "sample_weight" in inspect.signature(init.fit).parameters:
		init.fit(x, y, sample_weight=sample_weight)
	else:
		raise ValueError(f"The initial estimator {init!r} does not support sample weights")
