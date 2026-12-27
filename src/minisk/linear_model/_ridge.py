"""Ridge regression."""

from typing import Literal, Self, get_args

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.caller import warn_caller
from minisk._core.inputs import as_flag, as_integer, as_real
from minisk._core.parameters import check_choice
from minisk._core.random import Seed, as_generator
from minisk._optimize.minimum import Minimum
from minisk.exceptions import ConvergenceWarning
from minisk.linear_model._regressor import LinearRegressor
from minisk.linear_model._ridge_solvers import (
	solve_averaged_gradient,
	solve_cholesky,
	solve_conjugate_gradient,
	solve_lsqr,
	solve_nonnegative,
	solve_svd,
)

type _Solver = Literal["svd", "cholesky", "lsqr", "sparse_cg", "sag", "saga", "lbfgs"]


class Ridge(LinearRegressor):
	"""Least squares with a penalty on the squared norm of the coefficients."""

	n_iter_: np.ndarray | None
	solver_: str

	def __init__(
		self,
		alpha: ArrayLike = 1.0,
		*,
		fit_intercept: bool = True,
		copy_X: bool = True,
		max_iter: int | None = None,
		tol: float = 1e-4,
		solver: _Solver | Literal["auto"] = "auto",
		positive: bool = False,
		random_state: Seed = None,
	) -> None:
		self.alpha = alpha
		self.fit_intercept = fit_intercept
		self.copy_X = copy_X
		self.max_iter = max_iter
		self.tol = tol
		self.solver = solver
		self.positive = positive
		self.random_state = random_state

	def fit(self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> Self:
		"""Find the coefficients of each target with the chosen solver."""
		solver = self._choose_solver()
		tol = as_real("tol", self.tol, low=0)
		max_iter = None if self.max_iter is None else as_integer("max_iter", self.max_iter, low=1)
		rng = as_generator(self.random_state)

		data = self._as_centered(X, y, sample_weight)
		X, targets = data.X, data.y
		alphas = _penalties(self.alpha, targets.shape[1]).astype(X.dtype)

		n_iter = None
		match solver:
			case "cholesky":
				coefficients = solve_cholesky(X, targets, alphas)
				if coefficients is None:
					solver = "svd"
					coefficients = solve_svd(X, targets, alphas)
			case "svd":
				coefficients = solve_svd(X, targets, alphas)
			case "sparse_cg":
				coefficients = solve_conjugate_gradient(
					X, targets, alphas, tol=tol, max_iter=max_iter
				)
			case "lsqr":
				coefficients, n_iter = solve_lsqr(X, targets, alphas, tol=tol, max_iter=max_iter)
			case "lbfgs":
				minima = solve_nonnegative(X, targets, alphas, tol=tol, max_iter=max_iter)
				coefficients = _stacked(minima, solver)
			case "sag" | "saga":
				minima = solve_averaged_gradient(
					X,
					targets,
					alphas,
					unbiased=solver == "saga",
					tol=tol,
					max_iter=max_iter,
					rng=rng,
				)
				coefficients = _stacked(minima, solver)
				n_iter = np.array([minimum.n_iter for minimum in minima])

		self._set_coefficients(data, coefficients.astype(X.dtype), single_output=np.ndim(y) == 1)
		self.n_iter_ = n_iter
		self.solver_ = solver

		return self

	def _choose_solver(self) -> _Solver:
		positive = as_flag("positive", self.positive)
		if self.solver == "auto":
			return "lbfgs" if positive else "cholesky"

		check_choice("solver", self.solver, ("auto", *get_args(_Solver.__value__)))
		if positive != (self.solver == "lbfgs"):
			raise ValueError(
				'positive=True needs solver="lbfgs" or "auto", and "lbfgs" needs positive=True, '
				f"got solver={self.solver!r} with positive={self.positive}"
			)

		return self.solver


def _penalties(alpha: ArrayLike, n_targets: int) -> np.ndarray:
	alphas = np.asarray(alpha, dtype=np.float64)
	if alphas.ndim > 1 or alphas.size not in (1, n_targets):
		raise ValueError(f"alpha must be a number or have {n_targets} values, got {alphas.shape}")
	if not (np.isfinite(alphas) & (alphas >= 0)).all():
		raise ValueError(f"alpha must be finite and non-negative, got {alpha!r}")

	return np.broadcast_to(alphas, n_targets)


def _stacked(minima: list[Minimum], solver: str) -> np.ndarray:
	if not all(minimum.converged for minimum in minima):
		warn_caller(
			f"The {solver} solver did not converge, try a larger max_iter or tol",
			ConvergenceWarning,
		)

	return np.stack([minimum.x for minimum in minima])
