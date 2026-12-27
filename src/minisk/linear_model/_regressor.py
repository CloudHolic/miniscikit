"""Base class of the linear regressors."""

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.estimator import Regressor
from minisk._core.inputs import as_columns, as_flag, as_matrix, as_nonnegative_weights
from minisk.linear_model._centering import Centered, centered


class LinearRegressor(Regressor):
	"""A regressor that predicts a weighted sum of the features plus an intercept."""

	fit_intercept: bool
	copy_X: bool
	coef_: np.ndarray
	intercept_: float | np.ndarray

	def predict(self, X: ArrayLike) -> np.ndarray:
		"""Predicted targets, with one column per output if there are several."""
		return self._as_new_samples(X) @ self.coef_.T + self.intercept_

	def _as_centered(
		self,
		X: ArrayLike,
		y: ArrayLike,
		sample_weight: ArrayLike | None,
		*,
		rescale_weights: bool = False,
	) -> Centered:
		X = as_matrix(X, copy=as_flag("copy_X", self.copy_X))
		targets = as_columns(y).astype(X.dtype)
		if len(targets) != len(X):
			raise ValueError(f"y has {len(targets)} samples, but X has {len(X)}")

		weights = None
		if sample_weight is not None:
			weights = as_nonnegative_weights(sample_weight, len(X), allow_scalar=True)
			if rescale_weights:
				weights = weights * (len(X) / weights.sum())

		return centered(
			X, targets, weights, fit_intercept=as_flag("fit_intercept", self.fit_intercept)
		)

	def _set_coefficients(
		self, data: Centered, coefficients: np.ndarray, *, single_output: bool
	) -> None:
		self.coef_ = coefficients[0] if len(coefficients) == 1 else coefficients
		self.intercept_ = 0.0
		if self.fit_intercept:
			intercepts = data.intercepts(coefficients)
			self.intercept_ = intercepts[0] if single_output else intercepts
		self.n_features_in_ = coefficients.shape[1]
