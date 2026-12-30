"""Newton's method for smooth functions, to which an absolute penalty may be added."""

from collections.abc import Callable
from typing import Protocol

import numpy as np

from minisk._linalg.krylov import conjugate_gradient
from minisk._optimize.line_search import Point
from minisk._optimize.minimum import Minimum
from minisk._optimize.subgradient import subgradient_sizes

MAX_HALVINGS = 30


class Curvature(Protocol):
	"""Second derivatives at one point."""

	def product(self, vector: np.ndarray) -> np.ndarray:
		"""Product of the Hessian with a vector."""
		...


class CurvedObjective[C: Curvature](Protocol):
	"""A function with two derivatives, all without the absolute penalty."""

	def value_and_gradient(self, x: np.ndarray) -> tuple[float, np.ndarray]:
		"""Value and gradient at a point."""
		...

	def curvature(self, x: np.ndarray) -> C:
		"""Second derivatives at a point."""
		...


type Step[C: Curvature] = Callable[[Point, C], np.ndarray]


class SingularHessianError(Exception):
	"""The Hessian has no inverse at the point where the method stopped."""

	def __init__(self, reached: Minimum) -> None:
		super().__init__("The Hessian is singular")
		self.reached = reached


def minimize_newton[C: Curvature](
	objective: CurvedObjective[C],
	start: np.ndarray,
	step: Step[C],
	*,
	l1: np.ndarray,
	tol: float,
	max_iter: int,
) -> Minimum:
	"""Minimum by steps to the minimum of the quadratic approximation at each point."""
	point = _evaluate(objective, start, l1)

	for n_iter in range(1, max_iter + 1):
		curvature = objective.curvature(point.x)
		try:
			direction = step(point, curvature)
		except np.linalg.LinAlgError as error:
			raise SingularHessianError(Minimum(point.x, n_iter - 1, False)) from error

		found = _backtrack(objective, point, direction, l1)
		if found is None:
			return Minimum(point.x, n_iter, False)

		point = found
		decrement = float(direction @ curvature.product(direction))
		if subgradient_sizes(point.gradient, point.x, l1).max() <= tol and decrement / 2 <= tol:
			return Minimum(point.x, n_iter, True)

	return Minimum(point.x, max_iter, False)


def minimize_newton_cg(
	objective: CurvedObjective[Curvature],
	start: np.ndarray,
	*,
	is_flat: Callable[[np.ndarray], bool],
	max_iter: int,
) -> Minimum:
	"""Minimum by steps found with products of the Hessian, only as exact as they need to be."""
	l1 = np.zeros(len(start))
	point = _evaluate(objective, start, l1)

	for n_iter in range(max_iter + 1):
		if is_flat(point.gradient):
			return Minimum(point.x, n_iter, True)
		if n_iter == max_iter:
			break

		accuracy = min(0.5, np.sqrt(np.abs(point.gradient).sum()))
		direction, _, _ = conjugate_gradient(
			objective.curvature(point.x).product,
			-point.gradient,
			limit=accuracy * float(np.linalg.norm(point.gradient)),
			max_iter=20 * len(start),
		)
		found = _backtrack(objective, point, direction, l1)
		if found is None:
			return Minimum(point.x, n_iter, False)
		point = found

	return Minimum(point.x, max_iter, False)


def _evaluate(objective: CurvedObjective[Curvature], x: np.ndarray, l1: np.ndarray) -> Point:
	"""Point with the whole value, but the gradient of only the smooth part."""
	value, gradient = objective.value_and_gradient(x)

	return Point(x, value + float(l1 @ np.abs(x)), gradient)


def _backtrack(
	objective: CurvedObjective[Curvature], point: Point, direction: np.ndarray, l1: np.ndarray
) -> Point | None:
	"""First point that decreases the objective enough, halving the step from the whole one."""
	absolute = l1 @ (np.abs(point.x + direction) - np.abs(point.x))
	expected = float(point.gradient @ direction + absolute)
	# Close to the minimum the decrease is lost in the rounding of the value.
	rounding = 16 * np.finfo(np.float64).eps * max(abs(point.value), 1.0)

	step = 1.0
	for _ in range(MAX_HALVINGS):
		found = _evaluate(objective, point.x + step * direction, l1)
		if found.value <= point.value + 1e-4 * step * expected + rounding:
			return found
		step /= 2

	return None
