"""Newton steps found by coordinate descent, which allows absolute penalties."""

from abc import ABC, abstractmethod

import numpy as np

from minisk._optimize.line_search import Point
from minisk._optimize.subgradient import subgradient_sizes
from minisk.linear_model._coordinate_descent import soft_threshold
from minisk.linear_model._logistic_objective import Curvature

_MAX_PASSES = 1000


def gram_descent_step(
	point: Point, curvature: Curvature, *, l1: np.ndarray, tol: float
) -> np.ndarray:
	"""Step by coordinate descent on the Hessian."""
	return _descent_step(_GramQuadratic, point, curvature, l1, tol)


def row_descent_step(
	point: Point, curvature: Curvature, *, l1: np.ndarray, tol: float
) -> np.ndarray:
	"""Step by coordinate descent on the samples, without building the Hessian."""
	return _descent_step(_RowQuadratic, point, curvature, l1, tol)


class _Quadratic(ABC):
	"""Quadratic approximation around a point, together with a step that changes in place."""

	diagonal: np.ndarray

	@abstractmethod
	def __init__(self, gradient: np.ndarray, curvature: Curvature) -> None: ...

	@abstractmethod
	def shift(self, change: np.ndarray) -> None:
		"""Change the step by the same values for every class, which only the penalty sees."""

	@abstractmethod
	def slopes(self) -> np.ndarray:
		"""Gradient at the current step."""

	@abstractmethod
	def slope(self, i: int) -> float:
		"""One element of the gradient."""

	@abstractmethod
	def move(self, i: int, change: float) -> None:
		"""Change one element of the step."""


class _GramQuadratic(_Quadratic):
	def __init__(self, gradient: np.ndarray, curvature: Curvature) -> None:
		self._hessian = curvature.matrix()
		self._slopes = gradient.copy()
		self._l2 = curvature.l2
		self.diagonal = np.diag(self._hessian)

	def shift(self, change: np.ndarray) -> None:
		self._slopes += self._l2 * change

	def slopes(self) -> np.ndarray:
		return self._slopes

	def slope(self, i: int) -> float:
		return float(self._slopes[i])

	def move(self, i: int, change: float) -> None:
		self._slopes += change * self._hessian[i]


class _RowQuadratic(_Quadratic):
	def __init__(self, gradient: np.ndarray, curvature: Curvature) -> None:
		self._gradient = gradient
		self._l2 = curvature.l2
		self._blocks = curvature.blocks.transpose(1, 2, 0)
		self._columns = np.ascontiguousarray(curvature.rows.T)
		self._step = np.zeros_like(gradient)
		self._curved = np.zeros(self._blocks.shape[1:])
		self.diagonal = curvature.diagonal()

	def shift(self, change: np.ndarray) -> None:
		self._step += change

	def slopes(self) -> np.ndarray:
		bent = (self._curved @ self._columns.T).ravel()

		return self._gradient + bent + self._l2 * self._step

	def slope(self, i: int) -> float:
		output, column = divmod(i, len(self._columns))
		bent = self._columns[column] @ self._curved[output]

		return float(self._gradient[i] + bent + self._l2[i] * self._step[i])

	def move(self, i: int, change: float) -> None:
		output, column = divmod(i, len(self._columns))
		self._step[i] += change
		self._curved += self._blocks[output] * (change * self._columns[column])


def _descent_step(
	kind: type[_Quadratic], point: Point, curvature: Curvature, l1: np.ndarray, tol: float
) -> np.ndarray:
	if not curvature.fit_intercept:
		return _descend(kind(point.gradient, curvature), point, curvature, l1, tol)

	# Features far from zero act like the intercept, which stalls coordinate descent.
	means = curvature.rows.mean(axis=0)
	means[-1] = 0
	centered = Curvature(curvature.rows - means, curvature.blocks, curvature.l2, fit_intercept=True)
	gradient = point.gradient.reshape(curvature.n_outputs, -1)
	gradient = (gradient - np.outer(gradient[:, -1], means)).ravel()

	inner = Point(point.x, point.value, gradient)
	step = _descend(kind(gradient, centered), inner, centered, l1, tol)
	step = step.reshape(curvature.n_outputs, -1)
	step[:, -1] -= step @ means

	return step.ravel()


def _descend(
	quadratic: _Quadratic, point: Point, curvature: Curvature, l1: np.ndarray, tol: float
) -> np.ndarray:
	"""Step to the minimum of the quadratic with the absolute penalty."""
	l2, n_outputs = curvature.l2, curvature.n_outputs
	outer = float(subgradient_sizes(point.gradient, point.x, l1).max())
	limit = max(min(0.01, outer) * outer, 0.1 * tol)
	x = point.x.copy()

	for _ in range(_MAX_PASSES):
		for i, (bend, penalty) in enumerate(
			zip(quadratic.diagonal.tolist(), l1.tolist(), strict=True)
		):
			if bend == 0 and penalty == 0:
				continue
			old = float(x[i])
			new = soft_threshold(old * bend - quadratic.slope(i), penalty) / bend if bend else 0.0
			if new != old:
				x[i] = new
				quadratic.move(i, new - old)

		if n_outputs > 1:
			# Single coordinates hardly move along this direction if the penalty is small.
			change = np.tile(_best_shift(x.reshape(n_outputs, -1), l1, l2), n_outputs)
			x += change
			quadratic.shift(change)

		if subgradient_sizes(quadratic.slopes(), x, l1).max() <= limit:
			break

	return x - point.x


def _best_shift(x: np.ndarray, l1: np.ndarray, l2: np.ndarray) -> np.ndarray:
	"""Value to add to the coefficients of each feature in every class for the least penalty."""
	n_outputs, size = x.shape
	l1, l2 = l1[:size], l2[:size]

	# The minimum is where a coefficient vanishes, or between two such places.
	offsets = np.divide(l1, n_outputs * l2, out=np.zeros(size), where=l2 > 0)
	between = x.mean(axis=0) + np.arange(-n_outputs, n_outputs + 1)[:, np.newaxis] * offsets
	removed = np.concatenate([x, between])

	moved = x - removed[:, np.newaxis]
	slopes = np.abs((l2 * moved + l1 * np.sign(moved)).sum(axis=1))
	slack = l1 * (moved == 0).sum(axis=1)
	best = np.maximum(slopes - slack, 0).argmin(axis=0)

	return -removed[best, np.arange(size)]
