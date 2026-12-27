"""Sequential minimal optimization of the dual problems by Fan, Chen and Lin (2005)."""

from dataclasses import dataclass
from typing import Self

import numpy as np

from minisk._core.blocks import row_blocks
from minisk.svm._kernel_columns import KernelColumns
from minisk.svm._kernel_tables import KernelTable

_LEAST_CURVATURE = 1e-12


@dataclass(frozen=True)
class Problem:
	"""Minimize ``c @ K @ c / 2 + linear @ c`` within bounds, keeping the sum of each group."""

	linear: np.ndarray
	lower: np.ndarray
	upper: np.ndarray
	start: np.ndarray
	samples: np.ndarray
	groups: np.ndarray

	@property
	def n_groups(self) -> int:
		"""Number of groups, each of which has a variable."""
		return int(self.groups.max()) + 1


@dataclass(frozen=True)
class Options:
	"""When to stop, and how to save time on the way."""

	tol: float
	max_iter: int
	shrinking: bool
	cache_size: float


@dataclass(frozen=True)
class Solution:
	"""Coefficients of the samples and the multiplier of each group's sum."""

	coefficients: np.ndarray
	levels: np.ndarray
	n_iter: int
	converged: bool


class _Variables:
	"""Variables that take part in the next steps, which change their part of ``values``."""

	def __init__(
		self,
		problem: Problem,
		columns: KernelColumns,
		samples: np.ndarray,
		indices: np.ndarray,
		values: np.ndarray,
		descent: np.ndarray,
	) -> None:
		self._indices = indices
		self._values = values
		self._problem = problem
		self._columns = columns
		self._samples = samples
		self._descent = descent
		self._lower, self._upper = problem.lower[indices], problem.upper[indices]
		self._groups = problem.groups[indices]
		self._diagonal = columns.diagonal[samples]

		# Adding these leaves out of a comparison what cannot move in its direction.
		members = self._groups == np.arange(problem.n_groups)[:, np.newaxis]
		self._rising = np.where(members & (values[indices] < self._upper), 0, -np.inf)
		self._falling = np.where(members & (values[indices] > self._lower), 0, np.inf)

	def __len__(self) -> int:
		return len(self._indices)

	def violation(self) -> float:
		"""Largest difference in slope between two variables that should have the same."""
		highest, lowest = self._extremes()

		return float((highest - lowest).max())

	def best_pair(self, tol: float) -> tuple[int, int] | None:
		"""Variables to raise and to lower for the most progress, if any violate the optimum."""
		best, most = None, 0.0
		for rising, falling in zip(self._rising, self._falling, strict=True):
			i = int((self._descent + rising).argmax())
			excess = self._descent[i] + rising[i] - (self._descent + falling)
			if not excess.max() > tol:
				continue

			curvatures = self._diagonal[i] + self._diagonal - 2 * self._column(i)
			gains = np.maximum(excess, 0) ** 2 / np.maximum(curvatures, _LEAST_CURVATURE)
			j = int(gains.argmax())
			if gains[j] > most:
				best, most = (i, j), gains[j]

		return best

	def move(self, i: int, j: int) -> None:
		"""Raise one variable and lower the other to the minimum along that line."""
		raised, lowered = self._column(i), self._column(j)
		curvature = self._diagonal[i] + self._diagonal[j] - 2 * raised[j]
		step = (self._descent[i] - self._descent[j]) / max(curvature, _LEAST_CURVATURE)
		at_i, at_j = self._indices[i], self._indices[j]
		above = self._upper[i] - self._values[at_i]
		below = self._values[at_j] - self._lower[j]
		step = min(step, above, below)

		# The sum with the whole room to a bound may miss the bound by rounding.
		self._values[at_i] = self._upper[i] if step == above else self._values[at_i] + step
		self._values[at_j] = self._lower[j] if step == below else self._values[at_j] - step
		self._descent -= step * (raised - lowered)

		group = self._groups[i]
		self._falling[group, i] = self._rising[group, j] = 0
		if step == above:
			self._rising[group, i] = -np.inf
		if step == below:
			self._falling[group, j] = np.inf

	def unsettled(self) -> Self:
		"""The variables without those at a bound that the slopes push them against."""
		highest, lowest = self._extremes()
		values = self._values[self._indices]
		settled = ((values == self._upper) & (self._descent > highest[self._groups])) | (
			(values == self._lower) & (self._descent < lowest[self._groups])
		)
		if not settled.any():
			return self

		samples, positions = np.unique(self._samples[~settled], return_inverse=True)

		return type(self)(
			self._problem,
			self._columns.take(samples),
			positions,
			self._indices[~settled],
			self._values,
			self._descent[~settled],
		)

	def levels(self) -> np.ndarray:
		"""Slope that the variables of each group between their bounds share."""
		highest, lowest = self._extremes()
		levels = np.empty(len(highest))
		for group, ends in enumerate(zip(highest, lowest, strict=True)):
			free = (self._rising[group] == 0) & (self._falling[group] == 0)
			# An end is infinite if all variables are at the same bound.
			levels[group] = np.mean(
				self._descent[free] if free.any() else [end for end in ends if np.isfinite(end)]
			)

		return levels

	def _extremes(self) -> tuple[np.ndarray, np.ndarray]:
		return (
			(self._descent + self._rising).max(axis=1),
			(self._descent + self._falling).min(axis=1),
		)

	def _column(self, i: int) -> np.ndarray:
		return self._columns.column(int(self._samples[i]))[self._samples]


def optimize(problem: Problem, table: KernelTable, options: Options) -> Solution:
	"""Solution up to a violation of ``tol``, or what ``max_iter`` steps reach."""
	columns = KernelColumns(table, options.cache_size)
	values = problem.start.copy()
	variables = _all_variables(problem, columns, values)
	period = min(len(values), 1000)
	countdown = period
	n_iter, converged, near = 0, False, False

	while n_iter != options.max_iter:
		countdown -= 1
		if options.shrinking and countdown == 0:
			countdown = period
			if not near and variables.violation() <= 10 * options.tol:
				# Close to the optimum, what was settled far from it deserves another look.
				near = True
				variables = _all_variables(problem, columns, values)
			variables = variables.unsettled()

		pair = variables.best_pair(options.tol)
		if pair is None:
			if len(variables) == len(values):
				converged = True
				break
			variables = _all_variables(problem, columns, values)
			countdown = 2
			continue

		variables.move(*pair)
		n_iter += 1

	if len(variables) < len(values):
		variables = _all_variables(problem, columns, values)
	coefficients = np.bincount(problem.samples, values, minlength=len(table))

	return Solution(coefficients, variables.levels(), n_iter, converged)


def _all_variables(problem: Problem, columns: KernelColumns, values: np.ndarray) -> _Variables:
	table = columns.table
	coefficients = np.bincount(problem.samples, values, minlength=len(table))
	support = np.flatnonzero(coefficients)
	sums = np.zeros(len(table))
	if len(support):
		for rows in row_blocks(len(table), len(support)):
			sums[rows] = table.block(rows, support) @ coefficients[support]

	return _Variables(
		problem,
		columns,
		problem.samples,
		np.arange(len(values)),
		values,
		-problem.linear - sums[problem.samples],
	)
