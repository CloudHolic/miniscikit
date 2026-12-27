"""Linear regression with absolute and squared penalties."""

from typing import Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.caller import warn_caller
from minisk._core.inputs import as_flag, as_integer, as_real
from minisk._core.random import Seed
from minisk.linear_model._centering import Centered
from minisk.linear_model._coordinate_descent import (
	Penalty,
	descend,
	single_problem,
	warn_unless_converged,
)
from minisk.linear_model._descent_options import Selection, gram_matrix, order_generator
from minisk.linear_model._paths import enet_path
from minisk.linear_model._regressor import LinearRegressor


class ElasticNet(LinearRegressor):
	"""Least squares with penalties on the absolute values and squares of the coefficients."""

	n_iter_: int | list[int]
	dual_gap_: float | np.ndarray

	path = staticmethod(enet_path)

	def __init__(
		self,
		alpha: float = 1.0,
		*,
		l1_ratio: float = 0.5,
		fit_intercept: bool = True,
		precompute: bool | ArrayLike = False,
		max_iter: int = 1000,
		copy_x: bool = True,
		tol: float = 1e-4,
		warm_start: bool = False,
		positive: bool = False,
		random_state: Seed = None,
		selection: Selection = "cyclic",
	) -> None:
		self.alpha = alpha
		self.l1_ratio = l1_ratio
		self.fit_intercept = fit_intercept
		self.precompute = precompute
		self.max_iter = max_iter
		self.copy_x = copy_x
		self.tol = tol
		self.warm_start = warm_start
		self.positive = positive
		self.random_state = random_state
		self.selection = selection

	def fit(self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> Self:
		"""Find the coefficients of each target by coordinate descent."""
		alpha = as_real("alpha", self.alpha, low=0)
		l1_ratio = as_real("l1_ratio", self.l1_ratio, low=0, high=1)
		max_iter = as_integer("max_iter", self.max_iter, low=1)
		tol = as_real("tol", self.tol, low=0)
		positive = as_flag("positive", self.positive)
		rng = order_generator(self.selection, self.random_state)
		if isinstance(self.precompute, str):
			raise ValueError(f"precompute must be a boolean or an array, got {self.precompute!r}")
		if alpha == 0:
			warn_caller(
				"alpha=0 converges slowly by coordinate descent, use LinearRegression instead",
				UserWarning,
			)

		data = self._as_centered(x, y, sample_weight, rescale_weights=True)
		n_samples = len(data.x)
		gram = self._gram(data)
		penalty = Penalty(alpha * l1_ratio * n_samples, alpha * (1 - l1_ratio) * n_samples)

		descents = [
			descend(
				single_problem(
					data.x, target, start, penalty, gram, data.x.T @ target, positive=positive
				),
				tol=tol,
				max_iter=max_iter,
				rng=rng,
			)
			for target, start in zip(data.y.T, self._starts(data), strict=True)
		]
		warn_unless_converged(descents)

		coefficients = np.stack([descent.coefficients for descent in descents])
		self._set_coefficients(data, coefficients, single_output=np.ndim(y) == 1)
		n_iters = [descent.n_iter for descent in descents]
		gaps = np.array([descent.gap / n_samples for descent in descents])
		self.n_iter_ = n_iters if len(descents) > 1 else n_iters[0]
		self.dual_gap_ = gaps if len(descents) > 1 else float(gaps[0])

		return self

	def _gram(self, data: Centered) -> np.ndarray | None:
		precompute = self.precompute
		if not isinstance(precompute, bool | np.bool) and not np.allclose(data.x_mean, 0):
			warn_caller(
				"The Gram matrix given by precompute is of features that are not centered, "
				"so it is computed again",
				UserWarning,
			)
			precompute = True

		return gram_matrix(precompute, data.x)

	def _starts(self, data: Centered) -> np.ndarray:
		shape = (data.y.shape[1], data.x.shape[1])
		if not as_flag("warm_start", self.warm_start) or not hasattr(self, "coef_"):
			return np.zeros(shape, data.x.dtype)

		previous = np.atleast_2d(self.coef_)
		if previous.shape != shape:
			raise ValueError(
				f"warm_start needs {shape[0]} targets and {shape[1]} features as before, "
				f"but coef_ has the shape {self.coef_.shape}"
			)

		return previous.astype(data.x.dtype)


class Lasso(ElasticNet):
	"""Least squares with a penalty on the absolute values of the coefficients."""

	def __init__(
		self,
		alpha: float = 1.0,
		*,
		fit_intercept: bool = True,
		precompute: bool | ArrayLike = False,
		copy_x: bool = True,
		max_iter: int = 1000,
		tol: float = 1e-4,
		warm_start: bool = False,
		positive: bool = False,
		random_state: Seed = None,
		selection: Selection = "cyclic",
	) -> None:
		super().__init__(
			alpha,
			l1_ratio=1.0,
			fit_intercept=fit_intercept,
			precompute=precompute,
			max_iter=max_iter,
			copy_x=copy_x,
			tol=tol,
			warm_start=warm_start,
			positive=positive,
			random_state=random_state,
			selection=selection,
		)
