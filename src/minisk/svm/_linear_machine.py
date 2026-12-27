"""Base class of the linear support vector machines."""

from typing import Literal

import numpy as np

from minisk._core.caller import warn_caller
from minisk._core.estimator import Estimator
from minisk._core.inputs import as_flag, as_real
from minisk._core.parameters import check_choice
from minisk._core.random import Seed
from minisk._optimize.minimum import Minimum
from minisk.exceptions import ConvergenceWarning


class LinearMachine(Estimator):
	"""A linear model whose intercept is penalized like the coefficients."""

	coef_: np.ndarray
	intercept_: np.ndarray | float
	n_iter_: int

	def __init__(
		self,
		*,
		dual: bool | Literal["auto"],
		tol: float,
		c: float,
		fit_intercept: bool,
		intercept_scaling: float,
		random_state: Seed,
		max_iter: int,
	) -> None:
		self.dual = dual
		self.tol = tol
		self.c = c
		self.fit_intercept = fit_intercept
		self.intercept_scaling = intercept_scaling
		self.random_state = random_state
		self.max_iter = max_iter

	def _with_constant(self, x: np.ndarray) -> np.ndarray:
		"""The samples, with one more feature for the intercept if there is one."""
		scaling = as_real("intercept_scaling", self.intercept_scaling, low=0, open_low=True)
		if not as_flag("fit_intercept", self.fit_intercept):
			return x

		return np.column_stack([x, np.full(len(x), scaling)])

	def _solves_dual(self, x: np.ndarray, *, has_primal: bool, has_dual: bool) -> bool:
		if isinstance(self.dual, str):
			check_choice("dual", self.dual, ("auto",))
			dual = not has_primal or (has_dual and x.shape[0] < x.shape[1])
		else:
			dual = as_flag("dual", self.dual)

		if not (has_dual if dual else has_primal):
			raise ValueError(f"dual={self.dual!r} is not supported with this loss and penalty")

		return dual

	def _store(self, minimum: Minimum) -> None:
		self.coef_, self.intercept_ = minimum.x, 0.0
		if self.fit_intercept:
			self.coef_ = minimum.x[..., :-1]
			self.intercept_ = self.intercept_scaling * np.atleast_1d(minimum.x[..., -1])
		self.n_iter_ = minimum.n_iter
		self.n_features_in_ = self.coef_.shape[-1]

		if not minimum.converged:
			warn_caller(
				"The solver did not converge, try a larger max_iter or tol, or scale the features",
				ConvergenceWarning,
			)
