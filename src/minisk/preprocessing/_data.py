"""Feature scaling."""

from typing import Self

import numpy as np
from numpy.typing import ArrayLike

from minisk.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from minisk.utils.validation import check_array, check_consistent_length, check_is_fitted


class StandardScaler(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
	"""Standardize features by removing the mean and scaling to unit variance.

	NaNs are ignored when fitting and kept when transforming.
	"""

	n_samples_seen_: float | np.ndarray
	mean_: np.ndarray | None
	var_: np.ndarray | None
	scale_: np.ndarray | None

	def __init__(self, *, copy: bool = True, with_mean: bool = True, with_std: bool = True) -> None:
		self.copy = copy
		self.with_mean = with_mean
		self.with_std = with_std

	def fit(
		self, X: ArrayLike, y: ArrayLike | None = None, sample_weight: ArrayLike | None = None
	) -> Self:
		"""Compute the mean and variance of each feature, discarding any previous fit."""
		if hasattr(self, "n_samples_seen_"):
			del self.n_samples_seen_

		return self.partial_fit(X, y, sample_weight)

	def partial_fit(
		self, X: ArrayLike, y: ArrayLike | None = None, sample_weight: ArrayLike | None = None
	) -> Self:
		"""Update the mean and variance of each feature with a new batch of samples."""
		X = check_array(X, dtype=[np.float64, np.float32], ensure_all_finite="allow-nan")
		if sample_weight is None:
			weights = np.ones(len(X))
		else:
			weights = check_array(sample_weight, dtype=np.float64, ensure_2d=False)
			check_consistent_length(X, weights)

		old_count: float | np.ndarray = 0.0
		old_mean: float | np.ndarray = 0.0
		old_var: float | np.ndarray = 0.0

		if hasattr(self, "n_samples_seen_"):
			self._check_n_features(X)
			old_count = self.n_samples_seen_

			# Features without any valid sample so far have NaN statistics.
			if self.mean_ is not None:
				old_mean = np.nan_to_num(self.mean_)
			if self.var_ is not None:
				old_var = np.nan_to_num(self.var_)

		valid = ~np.isnan(X)
		values = np.where(valid, X, 0.0).astype(np.float64)
		count = weights @ valid
		mean = np.divide(weights @ values, count, out=np.zeros_like(count), where=count > 0)
		squares = weights @ np.where(valid, values - mean, 0.0) ** 2

		total = old_count + count
		delta = mean - old_mean

		with np.errstate(invalid="ignore"):
			new_mean = old_mean + delta * count / total
			new_var = (old_var * old_count + squares + delta**2 * old_count * count / total) / total

		self.n_features_in_ = X.shape[1]
		self.n_samples_seen_ = total[0] if np.all(total == total[0]) else total
		self.mean_ = new_mean if self.with_mean or self.with_std else None
		self.var_ = new_var if self.with_std else None
		self.scale_ = _scale_from_variance(new_mean, new_var, total) if self.with_std else None

		return self

	def transform(self, X: ArrayLike, copy: bool | None = None) -> np.ndarray:
		"""Center and scale the data, in place if ``copy`` is False and the dtype allows it."""
		X = self._check_input(X, copy)
		if self.with_mean:
			X -= self.mean_
		if self.with_std:
			X /= self.scale_

		return X

	def inverse_transform(self, X: ArrayLike, copy: bool | None = None) -> np.ndarray:
		"""Map standardized data back to the original scale."""
		X = self._check_input(X, copy)
		if self.with_std:
			X *= self.scale_
		if self.with_mean:
			X += self.mean_

		return X

	def _check_input(self, X: ArrayLike, copy: bool | None) -> np.ndarray:
		check_is_fitted(self)
		X = check_array(
			X,
			dtype=[np.float64, np.float32],
			copy=self.copy if copy is None else copy,
			ensure_all_finite="allow-nan",
		)
		self._check_n_features(X)
		return X

	def _check_n_features(self, X: np.ndarray) -> None:
		if X.shape[1] != self.n_features_in_:
			raise ValueError(f"Expected {self.n_features_in_} features, got {X.shape[1]}")


def _scale_from_variance(mean: np.ndarray, var: np.ndarray, count: np.ndarray) -> np.ndarray:
	"""Return the standard deviation, or 1 for features that are constant up to rounding error."""
	eps = np.finfo(np.float64).eps
	rounding_error = count * eps * var + (count * mean * eps) ** 2

	return np.where(var <= rounding_error, 1.0, np.sqrt(var))
