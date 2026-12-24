"""Columns of numbers that the trees see in place of the features."""

from collections.abc import Callable, Hashable
from dataclasses import dataclass

import numpy as np

from minisk.extra.catboost._data import Samples


@dataclass(frozen=True)
class NumericColumn:
	"""Values of a numerical feature."""

	feature: int
	missing_go_to_left: bool

	@property
	def features(self) -> tuple[int, ...]:
		"""Features that the column depends on."""
		return (self.feature,)

	@property
	def owners(self) -> tuple[int, ...]:
		"""Features that Shapley values are given to."""
		return (self.feature,)

	@property
	def elements(self) -> tuple[int, ...]:
		"""Feature of each thing that the column is made of."""
		return (self.feature,)

	@property
	def source(self) -> Hashable:
		"""What the column shares with those that are drawn along with it."""
		return self.feature

	def values(self, samples: Samples) -> np.ndarray:
		"""Value of the column for each sample."""
		return samples.numbers[:, self.feature]


@dataclass(frozen=True)
class OneHotColumn:
	"""Whether a categorical feature takes one of its values."""

	feature: int
	value: str
	missing_go_to_left: bool = True

	@property
	def features(self) -> tuple[int, ...]:
		"""Features that the column depends on."""
		return (self.feature,)

	@property
	def owners(self) -> tuple[int, ...]:
		"""Features that Shapley values are given to."""
		return (self.feature,)

	@property
	def elements(self) -> tuple[int, ...]:
		"""Feature of each thing that the column is made of."""
		return (self.feature,)

	@property
	def source(self) -> Hashable:
		"""What the column shares with those that are drawn along with it."""
		return self.feature

	def values(self, samples: Samples) -> np.ndarray:
		"""Value of the column for each sample."""
		return samples.categories[self.feature] == self.value


@dataclass(frozen=True)
class Condition:
	"""Whether a column is above a threshold."""

	column: NumericColumn | OneHotColumn
	threshold: float

	def holds(self, samples: Samples) -> np.ndarray:
		"""Whether each sample meets the condition."""
		values = self.column.values(samples)
		if self.column.missing_go_to_left:
			return values > self.threshold

		return ~(values <= self.threshold)


@dataclass(frozen=True)
class Projection:
	"""Categorical features and conditions that make a category together."""

	categories: tuple[int, ...]
	# Without repetition and in one order, so that equal projections compare equal.
	conditions: tuple[Condition, ...] = ()

	@property
	def features(self) -> tuple[int, ...]:
		"""Features that the category depends on."""
		asked = (condition.column.feature for condition in self.conditions)

		return tuple(sorted({*self.categories, *asked}))


@dataclass(frozen=True)
class Statistic:
	"""What is averaged over the rows of a category, or counted if it is a ``Counter``."""

	kind: str
	target: int = 0
	target_borders: int | None = None
	target_border_type: str = ""
	target_class: int = 0


@dataclass(frozen=True)
class CtrColumn:
	"""Bin of a statistic of the category that a sample belongs to."""

	projection: Projection
	statistic: Statistic
	prior: float
	n_bins: int
	missing_go_to_left: bool = True

	@property
	def features(self) -> tuple[int, ...]:
		"""Features that the column depends on."""
		return self.projection.features

	@property
	def owners(self) -> tuple[int, ...]:
		"""Features that Shapley values are given to, which are only the categorical ones."""
		return self.projection.categories

	@property
	def elements(self) -> tuple[int, ...]:
		"""Feature of each thing that the column is made of."""
		conditions = self.projection.conditions

		return (*self.projection.categories, *(asked.column.feature for asked in conditions))

	@property
	def source(self) -> Hashable:
		"""What the column shares with those that are drawn along with it."""
		return self.projection


type Column = NumericColumn | OneHotColumn | CtrColumn


class ModelColumns:
	"""Columns that the trees of a model use, numbered in the order in which they came."""

	def __init__(self) -> None:
		self.columns: list[Column] = []
		self._numbers: dict[Column, int] = {}

	def number(self, column: Column) -> int:
		"""Number of the ``column``, which is added if it is new."""
		if column not in self._numbers:
			self._numbers[column] = len(self.columns)
			self.columns.append(column)

		return self._numbers[column]

	def matrix(self, samples: Samples, ctr_bins: Callable[[CtrColumn], np.ndarray]) -> np.ndarray:
		"""Values of all the columns for each sample, given the bins of the statistics."""
		if not self.columns:
			# Trees that ask nothing still take a matrix, which must have a column.
			return np.zeros((len(samples), 1))

		matrix = np.empty((len(samples), len(self.columns)), order="F")
		for number, column in enumerate(self.columns):
			matrix[:, number] = (
				ctr_bins(column) if isinstance(column, CtrColumn) else column.values(samples)
			)

		return matrix
