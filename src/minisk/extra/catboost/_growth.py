"""Growth of the trees whose nodes ask different questions."""

import numpy as np

from minisk._trees.growth import Choice, FeatureBests, NodeContext, NodeSummary, Split
from minisk._trees.monotonic import Bounds
from minisk.extra.catboost._candidates import QuestionPool
from minisk.extra.catboost._columns import Column, ModelColumns
from minisk.extra.catboost._parameters import CatBoostParams
from minisk.extra.catboost._penalties import Selection

SMALLEST_GAIN = 1e-9


class CatBoostGrowthRules:
	"""Rules that split every node of a level, or the leaf with the largest gain."""

	depth_first = False

	def __init__(
		self,
		params: CatBoostParams,
		pool: QuestionPool,
		selection: Selection,
		columns: ModelColumns,
		n_outputs: int,
	) -> None:
		self.searches_siblings_alike = n_outputs == 1
		self.by_level = params.grow_policy == "Depthwise"
		self.max_leaves = None if self.by_level else params.max_leaves
		self.max_depth = params.depth
		self.min_rows = params.min_data_in_leaf
		self.pool = pool
		self.selection = selection
		self.columns = columns
		self.groups = [column for block in pool.blocks for column in block.columns]
		self._kept: dict[int, np.ndarray] = {}
		self._chosen: list[tuple[Column, np.ndarray]] = []

	def may_split(self, node: NodeContext) -> bool:
		"""Whether a split of ``node`` is searched for."""
		return node.depth < self.max_depth and node.summary.count >= self.min_rows

	def features(
		self, node: NodeContext, varying: np.ndarray, rng: np.random.Generator
	) -> np.ndarray:
		"""Groups of questions to search, drawn for each level or each pair of siblings."""
		draw = node.depth if self.by_level else (node.index - 1) // 2
		if draw not in self._kept:
			self._kept[draw] = np.flatnonzero(self.pool.kept(self.pool.blocks))

		return self._kept[draw]

	def choose(self, node: NodeContext, rows: np.ndarray, bests: FeatureBests) -> Choice:
		"""Group with the largest gain after weights and penalties, if it gains anything."""
		asked = [self.groups[group] for group in bests.features.tolist()]
		scores = self.selection.penalized(bests.scores, asked, rows)
		gains = scores - node.summary.score
		best = self.selection.best(gains, asked)
		if gains[best] <= SMALLEST_GAIN:
			return Choice(None, 0.0)

		self._chosen.append((asked[best], rows))
		if self.by_level and not self.searches_siblings_alike:
			self._use_chosen()

		return Choice(best, float(gains[best]))

	def accepts(
		self, node: NodeContext, left: NodeSummary, right: NodeSummary, gain: float
	) -> bool:
		"""Whether ``node`` is split into children with these summaries, whatever they are."""
		return True

	def priority(
		self, node: NodeContext, left: NodeSummary, right: NodeSummary, gain: float
	) -> tuple[float, int]:
		"""Key of the split of ``node``, the lowest first and the earliest node on ties."""
		return (node.depth, 0) if self.by_level else (-gain, 0)

	def after_split(
		self, parent: NodeContext, split: Split, children: tuple[NodeContext, NodeContext]
	) -> dict[int, Bounds]:
		"""New conditions of no leaf, after a note of the features in use."""
		if self.by_level:
			self._use_chosen()
		else:
			rows = np.append(split.left, split.right)
			self.selection.use(self.columns.columns[split.feature], rows)

		return {}

	def _use_chosen(self) -> None:
		for column, rows in self._chosen:
			self.selection.use(column, rows)
		self._chosen.clear()
