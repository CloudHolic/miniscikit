"""Ordinary least squares."""

from typing import Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_flag, as_real
from minisk.linear_model._nonnegative import nonnegative_least_squares
from minisk.linear_model._regressor import LinearRegressor


class LinearRegression(LinearRegressor):
	"""Linear model with the smallest sum of squared errors."""

	rank_: int
	singular_: np.ndarray

	def __init__(
		self,
		*,
		fit_intercept: bool = True,
		copy_x: bool = True,
		tol: float = 1e-6,
		positive: bool = False,
	) -> None:
		self.fit_intercept = fit_intercept
		self.copy_x = copy_x
		self.tol = tol
		self.positive = positive

	def fit(self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> Self:
		"""Find the coefficients, of the smallest norm if several fit equally well."""
		tol = as_real("tol", self.tol, low=0)
		positive = as_flag("positive", self.positive)
		data = self._as_centered(x, y, sample_weight)

		if positive:
			coefficients = np.stack(
				[nonnegative_least_squares(data.x, target) for target in data.y.T]
			)
		else:
			solution, _, rank, singular = np.linalg.lstsq(data.x, data.y, rcond=tol)
			coefficients = solution.T
			self.rank_ = int(rank)
			self.singular_ = singular

		self._set_coefficients(data, coefficients, single_output=np.ndim(y) == 1)
		if np.ndim(y) == 2:
			self.coef_ = coefficients

		return self
