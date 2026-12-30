"""Statistics of the targets by category, which stand for the categories in the trees."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import numpy as np

from minisk.extra.catboost._columns.column import Column, CtrColumn, Projection, Statistic
from minisk.extra.catboost._columns.projections import Categories
from minisk.extra.catboost._columns.target_classes import TargetClasses
from minisk.extra.catboost._data import Samples, joined
from minisk.extra.catboost._parameters import CatBoostParams
from minisk.extra.catboost._settings.ctr_descriptions import CtrRule


@dataclass(frozen=True)
class Table:
	"""Sum and number of the rows of each category, those of a new one at the end."""

	sums: np.ndarray
	counts: np.ndarray


@dataclass
class CtrTables:
	"""Statistics of all the rows of the training, by which other samples are described."""

	categories: dict[Projection, Categories] = field(default_factory=dict)
	tables: dict[tuple[Projection, Statistic], Table] = field(default_factory=dict)

	def bins_of(self, samples: Samples) -> Callable[[CtrColumn], np.ndarray]:
		"""Function that gives the bin of each of the ``samples`` in a column."""
		numbers: dict[Projection, np.ndarray] = {}

		def bins(column: CtrColumn) -> np.ndarray:
			projection = column.projection
			if projection not in numbers:
				numbers[projection] = self.categories[projection].of(samples)
			table = self.tables[projection, column.statistic]
			chosen = numbers[projection]

			return _bins(table.sums[chosen], table.counts[chosen], column)

		return bins


@dataclass(frozen=True)
class RowCategories:
	"""Categories of a projection with the number of that of each row of the training."""

	categories: Categories
	numbers: np.ndarray
	# Numbers of different categories among these rows, and among those that counters count.
	size: int
	counted_size: int


class TrainingCtrs:
	"""Categories of the rows of the training, and the statistics of them all."""

	def __init__(
		self,
		samples: Samples,
		classes: TargetClasses,
		params: CatBoostParams,
		others: list[Samples],
	) -> None:
		self.classes = classes
		self.n_rows = len(samples)
		self._limit = params.ctr_leaf_count_limit
		self._limits_simple = not params.store_all_simple_ctr
		# Counters may count the rows of the evaluation sets too.
		counts_others = params.counter_calc_method == "Full" and others
		self._counted = joined([samples, *others]) if counts_others else samples
		self._simple: dict[Projection, RowCategories] = {}
		self._combined: dict[Projection, RowCategories] = {}

	def forget_combinations(self) -> None:
		"""Drop the categories that are kept for more than single features."""
		self._combined.clear()

	def of(self, projection: Projection) -> RowCategories:
		"""Categories that the ``projection`` makes of the rows."""
		simple = len(projection.categories) == 1 and not projection.conditions
		kept = self._simple if simple else self._combined
		if projection not in kept:
			limit = self._limit if self._limits_simple or not simple else None
			categories = Categories(projection, self._counted, limit)
			numbers = categories.numbers[: self.n_rows]
			sizes = [len(np.unique(part)) for part in (numbers, categories.numbers)]
			kept[projection] = RowCategories(categories, numbers, *sizes)

		return kept[projection]

	def n_categories(self, column: CtrColumn) -> int:
		"""Number of categories that the statistic of the ``column`` tells apart."""
		known = self.of(column.projection)

		return known.counted_size if column.statistic.kind == "Counter" else known.size

	def columns(self, projection: Projection, rules: tuple[CtrRule, ...]) -> list[CtrColumn]:
		"""Columns that the ``rules`` make of the categories of the ``projection``."""
		found = [
			CtrColumn(projection, statistic, prior, rule.n_bins)
			for rule in rules
			for statistic in self._statistics(rule)
			for prior in rule.priors
		]

		return list(dict.fromkeys(found))

	def _statistics(self, rule: CtrRule) -> list[Statistic]:
		if rule.kind == "Counter":
			return [Statistic(rule.kind)]

		found = []
		for target in range(self.classes.n_targets):
			split = (target, rule.target_borders, rule.target_border_type)
			n_borders = self.classes.split(*split)[1]
			counts = {"Borders": n_borders, "Buckets": n_borders + 1}
			# Targets that are all alike say nothing of the categories.
			for number in range(counts.get(rule.kind, 1) if n_borders else 0):
				found.append(Statistic(rule.kind, *split, number))

		return found

	def addends(self, statistic: Statistic) -> tuple[np.ndarray, int]:
		"""What each row adds to a sum, and the number that the sum is divided by."""
		classes, n_borders = self.classes.split(
			statistic.target, statistic.target_borders, statistic.target_border_type
		)
		match statistic.kind:
			case "Borders":
				return (classes > statistic.target_class).astype(np.int64), 1
			case "Buckets":
				return (classes == statistic.target_class).astype(np.int64), 1

		return classes, n_borders

	def table(self, column: CtrColumn) -> Table:
		"""Statistic of the ``column`` for each category."""
		known = self.of(column.projection)
		size = int(known.categories.numbers.max()) + 2
		if column.statistic.kind == "Counter":
			counts = np.bincount(known.categories.numbers, minlength=size)
			return Table(counts, np.full(size, counts.max()))

		addends, divisor = self.addends(column.statistic)
		sums = np.bincount(known.numbers, addends, minlength=size) / divisor

		return Table(sums, np.bincount(known.numbers, minlength=size))

	def add_tables(self, columns: Iterable[Column], tables: CtrTables) -> None:
		"""Put into ``tables`` what the ``columns`` need and is not there yet."""
		for column in columns:
			if isinstance(column, CtrColumn):
				key = (column.projection, column.statistic)
				if key not in tables.tables:
					tables.categories[column.projection] = self.of(column.projection).categories
					tables.tables[key] = self.table(column)


class OrderedCtrs:
	"""Statistics for each row of the training from the rows before it in an order."""

	def __init__(self, training_ctrs: TrainingCtrs, order: np.ndarray) -> None:
		self.training_ctrs = training_ctrs
		self.order = order

	def bins(self, column: CtrColumn) -> np.ndarray:
		"""Bin of each row in the ``column``."""
		return self.matrix([column])[:, 0]

	def matrix(self, columns: list[CtrColumn]) -> np.ndarray:
		"""Bins of the rows in ``columns`` of one projection, one column for each."""
		numbers = self.training_ctrs.of(columns[0].projection).numbers
		# Rows of one category stay in the order.
		rows = self.order[np.argsort(numbers[self.order], kind="stable")]
		opens = np.diff(numbers[rows], prepend=-1) != 0
		starts = np.flatnonzero(opens)[np.cumsum(opens) - 1]
		counts = np.empty(len(rows), dtype=np.int64)
		counts[rows] = np.arange(len(rows)) - starts

		found = np.empty((len(rows), len(columns)), dtype=np.int32)
		sums: dict[Statistic, np.ndarray] = {}
		for place, column in enumerate(columns):
			statistic = column.statistic
			if statistic.kind == "Counter":
				table = self.training_ctrs.table(column)
				found[:, place] = _bins(table.sums[numbers], table.counts[numbers], column)
				continue

			if statistic not in sums:
				addends, divisor = self.training_ctrs.addends(statistic)
				before = np.cumsum(addends[rows]) - addends[rows]
				sums[statistic] = np.empty(len(rows))
				sums[statistic][rows] = (before - before[starts]) / divisor
			found[:, place] = _bins(sums[statistic], counts, column)

		return found


def _bins(sums: np.ndarray, counts: np.ndarray, column: CtrColumn) -> np.ndarray:
	"""Bin of the averages, in single precision as it settles which side of a border they are on."""
	prior = np.float32(column.prior)
	low, high = min(np.float32(0), prior), max(np.float32(1), prior)
	averages = (sums.astype(np.float32) + prior) / (counts.astype(np.float32) + np.float32(1))

	return np.floor((averages - low) / (high - low) * np.float32(column.n_bins)).astype(np.int32)
