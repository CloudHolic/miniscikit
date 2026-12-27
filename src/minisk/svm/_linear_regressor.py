"""Linear support vector regression."""

from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.estimator import Regressor
from minisk._core.inputs import (
	as_flat,
	as_integer,
	as_matrix,
	as_nonnegative_weights,
	as_real,
	as_vector,
)
from minisk._core.parameters import check_choice
from minisk._core.random import Seed, as_generator
from minisk.svm._dual_descent import descend_dual
from minisk.svm._interval_problem import IntervalProblem
from minisk.svm._linear_machine import LinearMachine
from minisk.svm._squared_loss import minimize_squared_loss


class LinearSVR(LinearMachine, Regressor):
	"""Linear support vector regressor that ignores errors up to ``epsilon``."""

	def __init__(
		self,
		*,
		epsilon: float = 0.0,
		tol: float = 1e-4,
		c: float = 1.0,
		loss: Literal["epsilon_insensitive", "squared_epsilon_insensitive"] = "epsilon_insensitive",
		fit_intercept: bool = True,
		intercept_scaling: float = 1.0,
		dual: bool | Literal["auto"] = "auto",
		random_state: Seed = None,
		max_iter: int = 1000,
	) -> None:
		super().__init__(
			dual=dual,
			tol=tol,
			c=c,
			fit_intercept=fit_intercept,
			intercept_scaling=intercept_scaling,
			random_state=random_state,
			max_iter=max_iter,
		)
		self.epsilon = epsilon
		self.loss = loss

	def fit(self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> Self:
		"""Find the coefficients of the features."""
		check_choice("loss", self.loss, ("epsilon_insensitive", "squared_epsilon_insensitive"))
		squared = self.loss == "squared_epsilon_insensitive"
		epsilon = as_real("epsilon", self.epsilon, low=0)
		c = as_real("c", self.c, low=0, open_low=True)
		tol = as_real("tol", self.tol, low=0, open_low=True)
		max_iter = as_integer("max_iter", self.max_iter, low=0)
		rng = as_generator(self.random_state)

		x = as_matrix(x).astype(np.float64, copy=False)
		dual = self._solves_dual(x, has_primal=squared, has_dual=True)
		rows = self._with_constant(x)
		targets = as_vector(as_flat(y), len(x))
		weights = as_nonnegative_weights(sample_weight, len(x), allow_scalar=True)

		kept = weights > 0
		targets = targets[kept]
		problem = IntervalProblem(
			rows[kept], targets - epsilon, targets + epsilon, c * weights[kept]
		)
		if dual:
			minimum = descend_dual(
				problem, squared=squared, relative=True, tol=tol, max_iter=max_iter, rng=rng
			)
		else:
			minimum = minimize_squared_loss(problem, tol=tol, max_iter=max_iter)
		self._store(minimum)

		return self

	def predict(self, x: ArrayLike) -> np.ndarray:
		"""Predicted target of each sample."""
		return self._as_new_samples(x) @ self.coef_ + self.intercept_
