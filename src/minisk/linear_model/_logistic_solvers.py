"""Solvers of the penalized logistic loss, from a start to the vector of all coefficients."""

from functools import partial

import numpy as np

from minisk._core.caller import warn_caller
from minisk._optimize.lbfgsb import minimize_lbfgsb
from minisk._optimize.line_search import Point
from minisk._optimize.minimum import Minimum
from minisk._optimize.newton import SingularHessianError, minimize_newton, minimize_newton_cg
from minisk.linear_model._averaged_gradient import averaged_gradient
from minisk.linear_model._logistic_objective import Curvature, LogisticObjective
from minisk.linear_model._newton_descent import gram_descent_step, row_descent_step


def solve_lbfgs(
	objective: LogisticObjective, start: np.ndarray, *, tol: float, max_iter: int
) -> Minimum:
	"""Minimum by the limited-memory quasi-Newton method."""
	return minimize_lbfgsb(
		objective.value_and_gradient,
		start,
		max_iter=max_iter,
		gradient_tol=tol,
		value_tol=64 * float(np.finfo(np.float64).eps),
		max_evaluations=50,
	)


def solve_newton_cg(
	objective: LogisticObjective, start: np.ndarray, *, tol: float, max_iter: int
) -> Minimum:
	"""Minimum by Newton steps from conjugate gradients."""
	return minimize_newton_cg(
		objective,
		start,
		is_flat=lambda gradient: bool(np.abs(gradient).max() <= tol),
		max_iter=max_iter,
	)


def solve_newton_cholesky(
	objective: LogisticObjective, start: np.ndarray, *, tol: float, max_iter: int
) -> Minimum:
	"""Minimum by exact Newton steps, or without them from where the Hessian is singular."""
	try:
		return minimize_newton(
			objective, start, _exact_step, l1=objective.l1, tol=tol, max_iter=max_iter
		)
	except SingularHessianError as error:
		reached = error.reached

	warn_caller(
		"The Hessian is singular, so the lbfgs solver goes on. Collinear features cause this, "
		"and a larger alpha avoids it",
		UserWarning,
	)
	rest = solve_lbfgs(objective, reached.x, tol=tol, max_iter=max_iter - reached.n_iter)

	return Minimum(rest.x, reached.n_iter + rest.n_iter, rest.converged)


def solve_newton_descent(
	objective: LogisticObjective, start: np.ndarray, *, gram: bool, tol: float, max_iter: int
) -> Minimum:
	"""Minimum by Newton steps from coordinate descent, on the Hessian if ``gram`` is True."""
	step = partial(gram_descent_step if gram else row_descent_step, l1=objective.l1, tol=tol)

	return minimize_newton(objective, start, step, l1=objective.l1, tol=tol, max_iter=max_iter)


def solve_averaged_gradient(
	objective: LogisticObjective,
	start: np.ndarray,
	*,
	unbiased: bool,
	tol: float,
	max_iter: int,
	rng: np.random.Generator,
) -> Minimum:
	"""Minimum by stochastic average gradients."""
	shaped = start if objective.n_outputs == 1 else start.reshape(objective.n_outputs, -1).T
	reached = averaged_gradient(
		objective.rows,
		objective.row_derivative,
		shaped,
		curvatures=objective.row_curvatures(),
		l1=float(objective.l1[0]),
		l2=float(objective.l2[0]),
		with_intercept=objective.fit_intercept,
		unbiased=unbiased,
		tol=tol,
		max_iter=max_iter,
		rng=rng,
	)

	return Minimum(reached.x.T.ravel(), reached.n_iter, reached.converged)


def _exact_step(point: Point, curvature: Curvature) -> np.ndarray:
	"""Step that solves the linear system of the Hessian, which has no absolute penalty."""
	hessian = curvature.matrix()
	n_outputs = curvature.n_outputs
	if n_outputs > 1:
		# Adding the same to every class changes nothing unless it is penalized.
		free = np.diag((curvature.l2 == 0).astype(np.float64)[: len(hessian) // n_outputs])
		hessian += np.kron(np.ones((n_outputs, n_outputs)), free * np.diag(hessian).max())

	scale = np.sqrt(np.diag(hessian))
	if (scale == 0).any():
		raise np.linalg.LinAlgError("The Hessian has an empty row")
	scaled = hessian / np.outer(scale, scale)
	pivots = np.diag(np.linalg.cholesky(scaled)) ** 2
	if pivots.min() <= np.finfo(np.float64).eps * len(scaled):
		raise np.linalg.LinAlgError("The Hessian is singular up to rounding")

	return np.linalg.solve(scaled, -point.gradient / scale) / scale
