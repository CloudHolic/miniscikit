"""Newton's method for the penalized logistic loss."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from minisk._linalg.krylov import conjugate_gradient
from minisk._optimize.minimum import Minimum
from minisk.linear_model._logistic_objective import Curvature, LogisticObjective

_MAX_HALVINGS = 30


@dataclass(frozen=True)
class Point:
	"""Coefficients with the whole objective and the gradient of its smooth part."""

	x: np.ndarray
	value: float
	gradient: np.ndarray


type Step = Callable[[Point, Curvature], np.ndarray]


class SingularHessianError(Exception):
	"""The Hessian has no inverse at the point where the method stopped."""

	def __init__(self, reached: Minimum) -> None:
		super().__init__("The Hessian is singular")
		self.reached = reached


def minimize_newton(
	objective: LogisticObjective, start: np.ndarray, step: Step, *, tol: float, max_iter: int
) -> Minimum:
	"""Minimum by steps to the minimum of the quadratic approximation at each point."""
	point = _evaluate(objective, start)

	for n_iter in range(1, max_iter + 1):
		curvature = objective.curvature(point.x)
		try:
			direction = step(point, curvature)
		except np.linalg.LinAlgError as error:
			raise SingularHessianError(Minimum(point.x, n_iter - 1, False)) from error

		found = _backtrack(objective, point, direction)
		if found is None:
			return Minimum(point.x, n_iter, False)

		point = found
		decrement = float(direction @ curvature.product(direction))
		if steepest(point.gradient, point.x, objective.l1) <= tol and decrement / 2 <= tol:
			return Minimum(point.x, n_iter, True)

	return Minimum(point.x, max_iter, False)


def minimize_newton_cg(
	objective: LogisticObjective, start: np.ndarray, *, tol: float, max_iter: int
) -> Minimum:
	"""Minimum by steps found with products of the Hessian, only as exact as they need to be."""
	point = _evaluate(objective, start)

	for n_iter in range(max_iter + 1):
		if np.abs(point.gradient).max() <= tol:
			return Minimum(point.x, n_iter, True)
		if n_iter == max_iter:
			break

		accuracy = min(0.5, np.sqrt(np.abs(point.gradient).sum()))
		direction = conjugate_gradient(
			objective.curvature(point.x).product,
			-point.gradient,
			limit=accuracy * float(np.linalg.norm(point.gradient)),
			max_iter=20 * len(start),
		)
		found = _backtrack(objective, point, direction)
		if found is None:
			return Minimum(point.x, n_iter, False)
		point = found

	return Minimum(point.x, max_iter, False)


def exact_step(point: Point, curvature: Curvature) -> np.ndarray:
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


def steepest(gradient: np.ndarray, x: np.ndarray, l1: np.ndarray) -> float:
	"""Largest element of the smallest subgradient."""
	at_zero = np.maximum(np.abs(gradient) - l1, 0)

	return float(np.where(x == 0, at_zero, np.abs(gradient + l1 * np.sign(x))).max())


def _evaluate(objective: LogisticObjective, x: np.ndarray) -> Point:
	value, gradient = objective.value_and_gradient(x)

	return Point(x, value + float(objective.l1 @ np.abs(x)), gradient)


def _backtrack(objective: LogisticObjective, point: Point, direction: np.ndarray) -> Point | None:
	"""First point that decreases the objective enough, halving the step from the whole one."""
	absolute = objective.l1 @ (np.abs(point.x + direction) - np.abs(point.x))
	expected = float(point.gradient @ direction + absolute)
	# Close to the minimum the decrease is lost in the rounding of the value.
	rounding = 16 * np.finfo(np.float64).eps * max(abs(point.value), 1.0)

	step = 1.0
	for _ in range(_MAX_HALVINGS):
		found = _evaluate(objective, point.x + step * direction)
		if found.value <= point.value + 1e-4 * step * expected + rounding:
			return found
		step /= 2

	return None
