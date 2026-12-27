"""Newton's method for squared losses with a squared penalty on the coefficients."""

import numpy as np

from minisk._optimize.minimum import Minimum
from minisk._optimize.newton import minimize_newton_cg
from minisk.svm._interval_problem import IntervalProblem


def minimize_squared_loss(problem: IntervalProblem, *, tol: float, max_iter: int) -> Minimum:
	"""Coefficients where the gradient has shrunk to ``tol`` of what it is at zero."""
	objective = _SquaredLoss(problem)
	start = np.zeros(problem.rows.shape[1])
	limit = tol * np.linalg.norm(objective.value_and_gradient(start)[1])

	return minimize_newton_cg(
		objective,
		start,
		is_flat=lambda gradient: bool(np.linalg.norm(gradient) <= limit),
		max_iter=max_iter,
	)


class _Curvature:
	def __init__(self, rows: np.ndarray, shares: np.ndarray, l2: float) -> None:
		self._rows = rows
		self._shares = shares
		self._l2 = l2

	def product(self, vector: np.ndarray) -> np.ndarray:
		return 2 * (self._shares * (self._rows @ vector)) @ self._rows + self._l2 * vector


class _SquaredLoss:
	"""The objective divided by the sum of the penalties, which makes the loss a mean."""

	def __init__(self, problem: IntervalProblem) -> None:
		total = problem.penalties.sum()
		self._problem = problem
		self._shares = problem.penalties / total
		self._l2 = float(1 / total)

	def value_and_gradient(self, x: np.ndarray) -> tuple[float, np.ndarray]:
		excess = self._problem.excess(self._problem.rows @ x)
		value = self._shares @ excess**2 + self._l2 * (x @ x) / 2

		return float(value), 2 * (self._shares * excess) @ self._problem.rows + self._l2 * x

	def curvature(self, x: np.ndarray) -> _Curvature:
		outside = self._problem.excess(self._problem.rows @ x) != 0

		return _Curvature(self._problem.rows[outside], self._shares[outside], self._l2)
