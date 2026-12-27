"""Coordinate descent for least squares with absolute and squared penalties."""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from minisk._core.caller import warn_caller
from minisk.exceptions import ConvergenceWarning


@dataclass(frozen=True)
class Penalty:
	"""Weights of the absolute values and of half of the squares of the coefficients."""

	l1: float
	l2: float


@dataclass(frozen=True)
class Descent:
	"""Coefficients where a descent ended, and how far they can be from the best ones."""

	coefficients: np.ndarray
	gap: float
	n_iter: int
	converged: bool


class Problem(ABC):
	"""Least squares seen one feature at a time, together with its current coefficients."""

	def __init__(
		self,
		squares: np.ndarray,
		y: np.ndarray,
		start: np.ndarray,
		penalty: Penalty,
		*,
		positive: bool = False,
	) -> None:
		self.features = np.flatnonzero(squares)
		self.squared_target = float((y**2).sum())
		self.coefficients = np.zeros_like(start)
		self.coefficients[self.features] = start[self.features]
		self._squares = squares
		self._penalty = penalty
		self._positive = positive

	@abstractmethod
	def update(self, j: int) -> tuple[float, float]:
		"""Minimize over the coefficients of a feature, and return their change and their size."""

	@abstractmethod
	def _products(self) -> tuple[np.ndarray, float, float]:
		"""Products of the residual with the features, with itself and with the target."""

	@abstractmethod
	def _clear(self, j: int) -> None:
		"""Set the coefficients of a feature to zero."""

	def tighten(self) -> float:
		"""Bound of the decrease still possible, which also drops features proven useless."""
		l1, l2 = self._penalty.l1, self._penalty.l2
		correlations, squared_residual, explained = self._products()
		squares = float((self.coefficients**2).sum())
		if l1 == 0:
			squared_gradient = float((correlations**2).sum())
			if l2 == 0:
				return squared_gradient
			return squared_residual - explained + l2 / 2 * squares + squared_gradient / (2 * l2)

		slopes = correlations - l2 * self.coefficients
		largest = float((slopes if self._positive else _sizes(slopes)).max())
		scale = min(1.0, l1 / largest) if largest > 0 else 1.0
		smooth = (squared_residual + l2 * squares) / 2
		absolute = l1 * float(_sizes(self.coefficients).sum())
		gap = smooth * (1 + scale**2) + absolute - scale * explained
		self._screen(scale * _sizes(slopes), gap)

		return gap

	def _screen(self, slopes: np.ndarray, gap: float) -> None:
		"""Drop the features whose slope stays below the penalty for any solution within the gap."""
		# The gap itself is only known up to rounding.
		uncertain = max(gap, float(np.finfo(slopes.dtype).eps) * self.squared_target)
		reach = np.sqrt(2 * uncertain * (self._squares + self._penalty.l2))
		useful = (slopes + reach >= self._penalty.l1)[self.features]
		for j in self.features[~useful].tolist():
			self._clear(j)
		self.features = self.features[useful]


class _SingleTarget(Problem):
	def update(self, j: int) -> tuple[float, float]:
		"""Minimize over the coefficient of a feature, and return its change and its size."""
		old, square = float(self.coefficients[j]), float(self._squares[j])
		correlation = self._correlation(j) + square * old
		if self._positive:
			correlation = max(correlation, 0.0)

		new = soft_threshold(correlation, self._penalty.l1) / (square + self._penalty.l2)
		if new != old:
			self.coefficients[j] = new
			self._move(j, new - old)

		return abs(new - old), abs(new)

	def _clear(self, j: int) -> None:
		if self.coefficients[j] != 0:
			self._move(j, -float(self.coefficients[j]))
			self.coefficients[j] = 0

	@abstractmethod
	def _correlation(self, j: int) -> float: ...

	@abstractmethod
	def _move(self, j: int, change: float) -> None: ...


class SampleProblem(_SingleTarget):
	"""Least squares for one target that keeps the residual of each sample."""

	def __init__(
		self,
		X: np.ndarray,
		y: np.ndarray,
		start: np.ndarray,
		penalty: Penalty,
		*,
		positive: bool,
	) -> None:
		super().__init__((X**2).sum(axis=0), y, start, penalty, positive=positive)
		self._y = y
		self._rows = np.ascontiguousarray(X.T)
		self._residual = y - X @ self.coefficients

	def _correlation(self, j: int) -> float:
		return float(self._rows[j] @ self._residual)

	def _move(self, j: int, change: float) -> None:
		self._residual -= change * self._rows[j]

	def _products(self) -> tuple[np.ndarray, float, float]:
		residual = self._residual

		return self._rows @ residual, float(residual @ residual), float(residual @ self._y)


class GramProblem(_SingleTarget):
	"""Least squares for one target that keeps the products of the residual with the features."""

	def __init__(
		self,
		gram: np.ndarray,
		products: np.ndarray,
		y: np.ndarray,
		start: np.ndarray,
		penalty: Penalty,
		*,
		positive: bool,
	) -> None:
		super().__init__(np.diag(gram), y, start, penalty, positive=positive)
		self._gram = gram
		self._target_products = products
		self._correlations = products - gram @ self.coefficients

	def _correlation(self, j: int) -> float:
		return float(self._correlations[j])

	def _move(self, j: int, change: float) -> None:
		self._correlations -= change * self._gram[j]

	def _products(self) -> tuple[np.ndarray, float, float]:
		explained = self.squared_target - float(self.coefficients @ self._target_products)
		squared_residual = explained - float(self.coefficients @ self._correlations)

		return self._correlations, squared_residual, explained


class JointProblem(Problem):
	"""Least squares for several targets, whose coefficients of a feature vanish together."""

	def __init__(self, X: np.ndarray, y: np.ndarray, start: np.ndarray, penalty: Penalty) -> None:
		super().__init__((X**2).sum(axis=0), y, start, penalty)
		self._y = y
		self._rows = np.ascontiguousarray(X.T)
		self._residual = y - X @ self.coefficients

	def update(self, j: int) -> tuple[float, float]:
		"""Minimize over the coefficients of a feature, and return their change and their size."""
		old, square = self.coefficients[j].copy(), float(self._squares[j])
		correlation = self._rows[j] @ self._residual + square * old
		length = float(np.linalg.norm(correlation))

		ratio = soft_threshold(length, self._penalty.l1) / length if length > 0 else 0.0
		new = ratio / (square + self._penalty.l2) * correlation
		self.coefficients[j] = new
		self._residual -= np.outer(self._rows[j], new - old)

		return float(np.abs(new - old).max()), float(np.abs(new).max())

	def _clear(self, j: int) -> None:
		if self.coefficients[j].any():
			self._residual += np.outer(self._rows[j], self.coefficients[j])
			self.coefficients[j] = 0

	def _products(self) -> tuple[np.ndarray, float, float]:
		residual = self._residual

		return (
			self._rows @ residual,
			float((residual**2).sum()),
			float((residual * self._y).sum()),
		)


def single_problem(
	X: np.ndarray,
	y: np.ndarray,
	start: np.ndarray,
	penalty: Penalty,
	gram: np.ndarray | None,
	products: np.ndarray,
	*,
	positive: bool,
) -> Problem:
	"""Problem of one target, on the products of the features if there is a Gram matrix."""
	if gram is None:
		return SampleProblem(X, y, start, penalty, positive=positive)

	return GramProblem(gram, products, y, start, penalty, positive=positive)


def descend(
	problem: Problem, *, tol: float, max_iter: int, rng: np.random.Generator | None
) -> Descent:
	"""Coefficients found by passes over the features, in random order if there is ``rng``."""
	limit = tol * problem.squared_target

	gap = problem.tighten()
	if gap <= limit:
		return Descent(problem.coefficients, gap, 0, True)

	for n_iter in range(1, max_iter + 1):
		features = problem.features
		order = features if rng is None else rng.choice(features, len(features))
		change = size = 0.0
		for j in order.tolist():
			moved, length = problem.update(j)
			change, size = max(change, moved), max(size, length)

		# A single feature is solved exactly by one update.
		exact = size == 0 or len(features) == 1
		if exact or change <= tol * size or n_iter == max_iter:
			gap = problem.tighten()
			if gap <= limit:
				return Descent(problem.coefficients, gap, n_iter, True)

	return Descent(problem.coefficients, gap, max_iter, False)


def warn_unless_converged(descents: list[Descent]) -> None:
	"""Warn if a descent ended before its dual gap was small enough."""
	if not all(descent.converged for descent in descents):
		warn_caller(
			"Coordinate descent did not converge, try a larger max_iter, tol or alpha",
			ConvergenceWarning,
		)


def soft_threshold(value: float, limit: float) -> float:
	"""``value`` moved toward zero by ``limit``, or zero if it is closer than that."""
	return math.copysign(max(abs(value) - limit, 0.0), value)


def _sizes(coefficients: np.ndarray) -> np.ndarray:
	"""Size of the coefficients of each feature, taken together if there are several targets."""
	if coefficients.ndim == 1:
		return np.abs(coefficients)

	return np.linalg.norm(coefficients, axis=1)
