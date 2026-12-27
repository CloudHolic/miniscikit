"""Limited-memory BFGS with bounds, by Byrd, Lu, Nocedal and Zhu (1995)."""

from collections import deque

import numpy as np

from minisk._optimize.line_search import Objective, Point, line_search
from minisk._optimize.minimum import Minimum

_N_PAIRS = 10


def minimize_lbfgsb(
	objective: Objective,
	start: np.ndarray,
	*,
	lower: np.ndarray | None = None,
	upper: np.ndarray | None = None,
	max_iter: int,
	gradient_tol: float,
	value_tol: float,
	max_evaluations: int = 20,
) -> Minimum:
	"""Minimum of a smooth function of a vector inside the bounds."""
	lower = np.full(len(start), -np.inf) if lower is None else lower
	upper = np.full(len(start), np.inf) if upper is None else upper
	has_lower, has_upper = np.isfinite(lower), np.isfinite(upper)
	bounded, boxed = bool((has_lower | has_upper).any()), bool((has_lower & has_upper).all())

	x = np.clip(start, lower, upper)
	point = Point(x, *objective(x))
	curvature = _Curvature(len(x))

	n_iter = 0
	while not _is_stationary(point, lower, upper, gradient_tol):
		if n_iter == max_iter:
			return Minimum(point.x, n_iter, False)

		direction = _direction(point, curvature, lower, upper, bounded=bounded)
		found = None
		if point.gradient @ direction < 0:
			step, max_step = 1.0, _max_step(point.x, direction, lower, upper)
			if n_iter == 0:
				# Nothing is known of the scale yet, except from a box that holds all variables.
				step = 1.0 if boxed else 1 / float(np.linalg.norm(direction))
				max_step = min(max_step, 1.0) if bounded else max_step
			found = line_search(
				objective,
				point,
				direction,
				step=min(step, max_step),
				max_step=max_step,
				max_evaluations=max_evaluations,
			)

		if found is None:
			if curvature.is_empty:
				return Minimum(point.x, n_iter, False)
			# The approximation misled the search, so start over from the steepest descent.
			curvature = _Curvature(len(x))
			continue

		found = Point(np.clip(found.x, lower, upper), found.value, found.gradient)
		curvature.add(found.x - point.x, found.gradient - point.gradient, point.gradient)
		scale = max(abs(point.value), abs(found.value), 1.0)
		small = point.value - found.value <= value_tol * scale
		point = found
		n_iter += 1
		if small:
			break

	return Minimum(point.x, n_iter, True)


class _Curvature:
	"""Approximate Hessian ``scale * I - basis @ middle @ basis.T`` from the latest steps."""

	def __init__(self, size: int) -> None:
		self.scale = 1.0
		self.basis = np.zeros((size, 0))
		self.middle = np.zeros((0, 0))
		self._steps: deque[np.ndarray] = deque(maxlen=_N_PAIRS)
		self._changes: deque[np.ndarray] = deque(maxlen=_N_PAIRS)

	@property
	def is_empty(self) -> bool:
		"""Whether the approximation is still the identity."""
		return not self._steps

	def add(self, step: np.ndarray, change: np.ndarray, gradient: np.ndarray) -> None:
		"""Take in a step and the change of the gradient, unless they show no curvature."""
		product = step @ change
		if product <= np.finfo(np.float64).eps * abs(gradient @ step):
			return

		self._steps.append(step)
		self._changes.append(change)
		steps, changes = np.stack(self._steps, axis=1), np.stack(self._changes, axis=1)

		self.scale = float(change @ change / product)
		products = steps.T @ changes
		below = np.tril(products, -1)
		self.basis = np.hstack([changes, self.scale * steps])
		self.middle = np.linalg.inv(
			np.block(
				[[-np.diag(np.diag(products)), below.T], [below, self.scale * steps.T @ steps]]
			)
		)


def _is_stationary(point: Point, lower: np.ndarray, upper: np.ndarray, tol: float) -> bool:
	projected = np.clip(point.x - point.gradient, lower, upper) - point.x

	return bool(np.abs(projected).max() <= tol)


def _direction(
	point: Point, curvature: _Curvature, lower: np.ndarray, upper: np.ndarray, *, bounded: bool
) -> np.ndarray:
	x, gradient = point.x, point.gradient
	if not bounded:
		return _newton_step(-gradient, curvature, curvature.basis)

	cauchy, moved = _cauchy_point(point, curvature, lower, upper)
	free = (cauchy > lower) & (cauchy < upper)
	if not free.any():
		return cauchy - x

	basis = curvature.basis[free]
	residual = -(
		gradient[free] + curvature.scale * (cauchy - x)[free] - basis @ (curvature.middle @ moved)
	)
	step = _newton_step(residual, curvature, basis)

	target = cauchy.copy()
	target[free] = np.clip(cauchy[free] + step, lower[free], upper[free])
	if (target - x) @ gradient < 0:
		return target - x

	# Projecting lost the descent, so shorten the step until it stays inside instead.
	shrink = min(1.0, _max_step(cauchy[free], step, lower[free], upper[free]))
	target[free] = cauchy[free] + shrink * step

	return target - x


def _newton_step(residual: np.ndarray, curvature: _Curvature, basis: np.ndarray) -> np.ndarray:
	"""Solution of the approximate Hessian, limited to the rows of ``basis``, for a residual."""
	scale, middle = curvature.scale, curvature.middle
	inner = np.eye(len(middle)) - middle @ (basis.T @ basis) / scale
	correction = np.linalg.solve(inner, middle @ (basis.T @ residual))

	return residual / scale + basis @ correction / scale**2


def _cauchy_point(
	point: Point, curvature: _Curvature, lower: np.ndarray, upper: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
	"""First minimizer along the projected steepest descent, and its step in the basis."""
	x, gradient = point.x, point.gradient
	scale, basis, middle = curvature.scale, curvature.basis, curvature.middle

	limits = np.where(gradient < 0, upper, lower)
	breaks = np.full(len(x), np.inf)
	np.divide(x - limits, gradient, out=breaks, where=gradient != 0)

	direction = np.where(breaks > 0, -gradient, 0.0)
	cauchy, moved = x.copy(), np.zeros(len(middle))
	along = basis.T @ direction
	slope = -(direction @ direction)
	bend = -scale * slope - along @ middle @ along
	smallest = np.finfo(np.float64).eps * bend

	reached = 0.0
	for i in np.argsort(breaks, kind="stable"):
		if breaks[i] <= 0:
			continue
		length = breaks[i] - reached
		if slope >= 0 or -slope < bend * length:
			break

		# The variable stops at its bound, and the others go on.
		cauchy[i], direction[i] = limits[i], 0.0
		moved += length * along
		row, g = basis[i], gradient[i]
		slope += length * bend + g**2 + scale * g * (limits[i] - x[i]) - g * row @ middle @ moved
		bend -= scale * g**2 + 2 * g * row @ middle @ along + g**2 * row @ middle @ row
		bend = max(bend, smallest)
		along = along + g * row
		reached = breaks[i]

	rest = max(-slope / bend, 0.0) if direction.any() else 0.0
	moving = direction != 0
	cauchy[moving] = x[moving] + (reached + rest) * direction[moving]

	return np.clip(cauchy, lower, upper), moved + rest * along


def _max_step(x: np.ndarray, direction: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
	"""Longest step along the direction that stays inside the bounds."""
	limits = np.where(direction < 0, lower, upper)
	steps = np.full(len(x), np.inf)
	np.divide(limits - x, direction, out=steps, where=direction != 0)

	return min(float(steps.min()), 1e10)
