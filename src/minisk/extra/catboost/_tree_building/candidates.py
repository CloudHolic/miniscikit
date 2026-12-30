"""Questions that a tree may ask, and the sums on both sides of each."""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from minisk.extra.catboost._bins import Bins
from minisk.extra.catboost._columns.column import Column, NumericColumn, OneHotColumn, Projection
from minisk.extra.catboost._columns.ctrs import OrderedCtrs
from minisk.extra.catboost._columns.projections import combinations
from minisk.extra.catboost._data import Samples
from minisk.extra.catboost._parameters import CatBoostParams
from minisk.extra.catboost._settings.ctr_descriptions import CtrRule
from minisk.extra.catboost._tree_building.evidence import RowStatistics
from minisk.extra.catboost._tree_building.scores import Sums


@dataclass(frozen=True)
class Block:
	"""Groups of questions whose sums are found together."""

	# Column and threshold of each question of each group.
	questions: list[list[tuple[Column, float]]]
	# Code of each row in each group, which tells how it answers the questions.
	codes: np.ndarray
	# Question number k asks whether the code is k, rather than above k.
	asks_equality: bool

	def __len__(self) -> int:
		return len(self.questions)

	@property
	def columns(self) -> list[Column]:
		"""Column that the questions of each group are about, or the first of them."""
		return [group[0][0] for group in self.questions]

	def take(self, groups: np.ndarray) -> Block:
		"""Block of these ``groups`` alone."""
		if len(groups) == len(self):
			return self

		return Block(
			[self.questions[group] for group in groups.tolist()],
			self.codes[:, groups],
			self.asks_equality,
		)

	def exists(self) -> np.ndarray:
		"""Whether each group has a question at each place."""
		counts = np.array([len(group) for group in self.questions])

		return np.arange(counts.max()) < counts[:, np.newaxis]

	def goes_right(self, group: int, question: int) -> np.ndarray:
		"""Whether each row answers yes to a question."""
		codes = self.codes[:, group]

		return codes == question if self.asks_equality else codes > question

	def sums(self, statistics: RowStatistics, leaves: np.ndarray, n_leaves: int) -> Sums:
		"""Sums of the rows that answer no and yes to each question in each leaf in turn."""
		codes = self.codes[statistics.rows]
		n_groups, n_questions = len(self), max(len(group) for group in self.questions)
		n_codes = n_questions + 1
		starts = leaves[statistics.rows, np.newaxis] * n_groups + np.arange(n_groups)
		places = (starts * n_codes + codes).ravel()

		shape = (n_leaves, n_groups, n_codes)
		n_columns = statistics.values.shape[1]
		bins = np.empty((n_leaves, n_columns, n_groups, n_codes))
		for index, column in enumerate(statistics.values.T):
			counted = np.bincount(places, np.repeat(column, n_groups), minlength=np.prod(shape))
			bins[:, index] = counted.reshape(shape)

		sides = np.empty((n_leaves, 2, n_columns, n_groups, n_questions))
		no, yes = sides[:, 0], sides[:, 1]
		if self.asks_equality:
			yes[:] = bins[..., :-1]
			np.subtract(bins.sum(axis=-1, keepdims=True), yes, out=no)
		else:
			np.cumsum(bins[..., :-1], axis=-1, out=no)
			np.cumsum(bins[..., :0:-1], axis=-1, out=yes[..., ::-1])
		sides = sides.reshape(2 * n_leaves, n_columns, n_groups, n_questions)

		return Sums(sides[:, :-1], sides[:, -1:])


def categorical_uses(samples: Samples, params: CatBoostParams) -> tuple[list[int], list[int]]:
	"""Categorical features to ask for the values of, and those to make statistics of."""
	one_hot, counted = [], []
	for feature, texts in sorted(samples.categories.items()):
		n_values = len(np.unique(texts))
		if n_values > 1 and not params.ignored_features[feature]:
			(one_hot if n_values <= params.one_hot_max_size else counted).append(feature)

	return one_hot, counted


def plain_blocks(samples: Samples, bins: Bins, one_hot: list[int]) -> list[Block]:
	"""Questions on the numerical features, and on each value of the ``one_hot`` ones."""
	blocks = []
	numeric = [feature for feature, borders in enumerate(bins.borders) if len(borders)]
	if numeric:
		questions: list[list[tuple[Column, float]]] = [
			[
				(NumericColumn(feature, not bins.nan_is_largest[feature]), border)
				for border in bins.borders[feature].tolist()
			]
			for feature in numeric
		]
		blocks.append(Block(questions, bins.codes(samples)[:, numeric], asks_equality=False))
	if one_hot:
		values, codes = zip(*[_numbered(samples.categories[f]) for f in one_hot], strict=True)
		questions = [
			[(OneHotColumn(feature, value), 0.5) for value in asked]
			for feature, asked in zip(one_hot, values, strict=True)
		]
		blocks.append(Block(questions, np.column_stack(codes), asks_equality=True))

	return blocks


def _numbered(texts: np.ndarray) -> tuple[list[str], np.ndarray]:
	"""Values to ask for, and the number of that of each row."""
	values, first, places, counts = np.unique(
		texts, return_index=True, return_inverse=True, return_counts=True
	)
	order = np.argsort(first)
	common = int(np.argmax(counts[order]))
	order[[0, common]] = order[[common, 0]]
	if len(order) == 2:
		# Either question tells the two apart, and new values go along with the common one.
		return [str(values[order[1]])], (places != order[1]).astype(np.int64)

	return values[order].tolist(), np.argsort(order)[places]


@dataclass(frozen=True)
class CtrRules:
	"""Statistics to make of single features and of their combinations."""

	simple: dict[int, tuple[CtrRule, ...]]
	combined: tuple[CtrRule, ...]
	max_complexity: int

	@property
	def need_order(self) -> bool:
		"""Whether any statistic depends on the order of the rows."""
		used = [*self.simple.values(), self.combined if self.max_complexity > 1 else ()]

		return bool(self.simple) and any(rule.kind != "Counter" for rules in used for rule in rules)


class CtrQuestions:
	"""Questions on the statistics of the categories for one order of the rows."""

	def __init__(self, rules: CtrRules, ordered_ctrs: OrderedCtrs) -> None:
		self.rules = rules
		self.ordered_ctrs = ordered_ctrs
		self._parts: dict[Projection, Block | None] = {}
		self.simple = _united(
			[self._part(Projection((feature,)), kinds) for feature, kinds in rules.simple.items()]
		)

	def forget_combinations(self) -> None:
		"""Drop what is kept for the combinations of features."""
		self._parts.clear()

	def combined(self, path: list[tuple[Column, float]]) -> list[Block]:
		"""Questions on the combinations that go on from the ``path``."""
		projections = combinations(path, list(self.rules.simple), self.rules.max_complexity)
		for projection in projections:
			if projection not in self._parts:
				self._parts[projection] = self._part(projection, self.rules.combined)

		return _united([self._parts[projection] for projection in projections])

	def _part(self, projection: Projection, rules: tuple[CtrRule, ...]) -> Block | None:
		columns = self.ordered_ctrs.training_ctrs.columns(projection, rules)
		if not columns:
			return None

		return Block(
			[[(column, k + 0.5) for k in range(column.n_bins)] for column in columns],
			self.ordered_ctrs.matrix(columns),
			asks_equality=False,
		)


def _united(parts: list[Block | None]) -> list[Block]:
	"""One block with the groups of all the ``parts``, or none if there are none."""
	found = [part for part in parts if part is not None]
	if not found:
		return []

	return [
		Block(
			[group for part in found for group in part.questions],
			np.concatenate([part.codes for part in found], axis=1),
			asks_equality=False,
		)
	]


class QuestionPool:
	"""Questions that the trees of a model may ask, of which each draws a part."""

	def __init__(
		self, plain: list[Block], ctr_questions: CtrQuestions, rsm: float, rng: np.random.Generator
	) -> None:
		self.blocks = plain + ctr_questions.simple
		self.ctr_questions = ctr_questions
		self.rsm = rsm
		self.rng = rng

	def kept(self, blocks: list[Block]) -> np.ndarray:
		"""Whether each group of the ``blocks`` is drawn, those of the same source together."""
		sources = [column.source for block in blocks for column in block.columns]
		if self.rsm == 1:
			return np.ones(len(sources), dtype=bool)

		drawn = {source: self.rng.random() < self.rsm for source in dict.fromkeys(sources)}

		return np.array([drawn[source] for source in sources], dtype=bool)

	def drawn(self, path: list[tuple[Column, float]]) -> list[Block]:
		"""Drawn questions for the leaves that the questions of the ``path`` led to."""
		blocks = self.blocks + self.ctr_questions.combined(path)
		kept = self.kept(blocks)
		starts = np.cumsum([0, *(len(block) for block in blocks)])
		parts = [
			block.take(np.flatnonzero(kept[start:stop]))
			for block, (start, stop) in zip(blocks, pairwise(starts.tolist()), strict=True)
		]

		return [part for part in parts if len(part)]
