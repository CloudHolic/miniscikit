"""Feature scaling."""

from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.estimator import Estimator
from minisk._core.inputs import as_matrix, as_weights
from minisk.preprocessing._moments import Moments


class StandardScaler(Estimator):
	"""Shift and scale each feature to have zero mean and unit variance."""

	n_samples_seen_: float | np.ndarray
	mean_: np.ndarray | None
	var_: np.ndarray | None
	scale_: np.ndarray | None
	_moments: Moments

	def __init__(self, *, copy: bool = True, with_mean: bool = True, with_std: bool = True) -> None:
		self.copy = copy
		self.with_mean = with_mean
		self.with_std = with_std

	def fit(
		self, X: ArrayLike, y: ArrayLike | None = None, sample_weight: ArrayLike | None = None
	) -> Self:
		"""Learn the mean and variance of each feature, forgetting any earlier samples."""
		X = as_matrix(X, allow_nan=True)
		self._learn(Moments.of(X, as_weights(sample_weight, len(X))))

		return self

	def partial_fit(
		self, X: ArrayLike, y: ArrayLike | None = None, sample_weight: ArrayLike | None = None
	) -> Self:
		"""Learn from another batch of samples, as if all batches had been fitted at once."""
		if not hasattr(self, "_moments"):
			return self.fit(X, y, sample_weight)

		X = self._as_new_samples(X, allow_nan=True)
		self._learn(self._moments.merge(Moments.of(X, as_weights(sample_weight, len(X)))))

		return self

	def fit_transform(
		self, X: ArrayLike, y: ArrayLike | None = None, **fit_params: Any
	) -> np.ndarray:
		"""Fit to the samples and return them standardized."""
		return self.fit(X, y, **fit_params).transform(X)

	def transform(self, X: ArrayLike, copy: bool | None = None) -> np.ndarray:
		"""Standardize the samples, in place if ``copy`` is False and the dtype allows it."""
		X = self._as_new_samples(X, allow_nan=True, copy=self.copy if copy is None else copy)
		if self.with_mean:
			X -= self.mean_
		if self.with_std:
			X /= self.scale_

		return X

	def inverse_transform(self, X: ArrayLike, copy: bool | None = None) -> np.ndarray:
		"""Map standardized samples back to the original scale."""
		X = self._as_new_samples(X, allow_nan=True, copy=self.copy if copy is None else copy)
		if self.with_std:
			X *= self.scale_
		if self.with_mean:
			X += self.mean_

		return X

	def get_feature_names_out(self, input_features: ArrayLike | None = None) -> np.ndarray:
		"""Return the feature names, which are ``x0``, ``x1``, ... unless they are given."""
		self._check_fitted()
		if input_features is None:
			return np.array([f"x{i}" for i in range(self.n_features_in_)], dtype=object)

		names = np.asarray(input_features, dtype=object)
		if names.shape != (self.n_features_in_,):
			raise ValueError(f"Expected {self.n_features_in_} feature names, got {names.shape}")

		return names

	def _learn(self, moments: Moments) -> None:
		weight = moments.weight
		mean = np.where(weight > 0, moments.mean, np.nan)
		var = np.where(weight > 0, moments.var, np.nan)

		self._moments = moments
		self.n_features_in_ = len(weight)
		self.n_samples_seen_ = weight[0] if np.all(weight == weight[0]) else weight
		self.mean_ = mean if self.with_mean or self.with_std else None
		self.var_ = var if self.with_std else None
		self.scale_ = _scale(weight, mean, var) if self.with_std else None


def _scale(weight: np.ndarray, mean: np.ndarray, var: np.ndarray) -> np.ndarray:
	"""Return the standard deviation, or 1 for constant features."""
	# Summing n equal values can be off by n * eps relative to the mean, which is not real spread.
	rounding_error = weight * np.finfo(np.float64).eps * np.abs(mean)
	deviation = np.sqrt(var)

	return np.where(deviation <= rounding_error, 1.0, deviation)
