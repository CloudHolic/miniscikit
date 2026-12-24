"""Growth of a tree, leaf by leaf or with one question for every leaf of a level."""

import heapq
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Protocol

import numpy as np

from minisk._trees.monotonic import Bounds
from minisk._trees.structure import Tree, preorder

EPSILON = np.finfo(np.float64).eps


@dataclass(frozen=True)
class NodeSummary:
	"""Prediction, impurity and score of a node with the total weight and number of its samples."""

	value: np.ndarray
	impurity: float
	score: float
	weight: float
	count: int


@dataclass(frozen=True)
class Split:
	"""Question ``x[feature] <= threshold`` or ``categories[x[feature]]``, and its children."""

	feature: int
	threshold: float
	missing_go_to_left: bool
	left: np.ndarray
	right: np.ndarray
	bounds: tuple[Bounds, Bounds]
	score: float
	categories: np.ndarray | None = None


@dataclass(frozen=True)
class NodeContext:
	"""Node to be split: its number, the features split on above it and left out below it."""

	summary: NodeSummary
	depth: int
	path: frozenset[int]
	root: NodeSummary
	index: int
	excluded: frozenset[int]


@dataclass(frozen=True)
class FeatureBests:
	"""Score of the best split on each of ``features``, -inf without one, and that split."""

	features: np.ndarray
	scores: np.ndarray
	split: Callable[[int], Split]


@dataclass(frozen=True)
class Choice:
	"""Position in ``features`` to split on, if any, its gain and the features without a split."""

	column: int | None
	gain: float
	invalid: frozenset[int] = frozenset()


class SplitSearch(Protocol):
	"""Finder of the best split of the samples given by row numbers."""

	def summary(self, rows: np.ndarray, bounds: Bounds) -> NodeSummary:
		"""Summary of the node holding ``rows``."""
		...

	def varying(self, rows: np.ndarray) -> np.ndarray:
		"""Whether each feature takes more than one value in ``rows``, NaN included."""
		...

	def root(self) -> Bounds:
		"""Condition of the root."""
		...

	def bests(self, rows: np.ndarray, features: np.ndarray, bounds: Bounds) -> FeatureBests:
		"""Best split on each of ``features``."""
		...


@dataclass(frozen=True)
class Question:
	"""Question ``x[feature] > threshold`` asked of every leaf, and the rows that answer yes."""

	feature: int
	threshold: float
	missing_go_to_left: bool
	goes_right: np.ndarray


class LevelSearch(Protocol):
	"""Finder of the best question for all the leaves of a level at once."""

	def best(self, leaves: np.ndarray, questions: list[Question]) -> Question | None:
		"""Best question for the leaves that ``questions`` led to, given for each row, if any."""
		...


class GrowthRules(Protocol):
	"""Choices of which nodes are split, on which features and in what order."""

	@property
	def max_leaves(self) -> int | None:
		"""Number of leaves at which the growth stops."""
		...

	@property
	def depth_first(self) -> bool:
		"""Whether the nodes are numbered depth first rather than in the order they were made."""
		...

	def may_split(self, node: NodeContext) -> bool:
		"""Whether a split of ``node`` is searched for."""
		...

	def features(
		self, node: NodeContext, varying: np.ndarray, rng: np.random.Generator
	) -> np.ndarray:
		"""Features to search for a split of ``node``, in the order that settles ties."""
		...

	def choose(self, node: NodeContext, rows: np.ndarray, bests: FeatureBests) -> Choice:
		"""Feature to split ``node`` on among its best splits."""
		...

	def accepts(
		self, node: NodeContext, left: NodeSummary, right: NodeSummary, gain: float
	) -> bool:
		"""Whether ``node`` is split into children with these summaries."""
		...

	def priority(
		self, node: NodeContext, left: NodeSummary, right: NodeSummary, gain: float
	) -> tuple[float, int]:
		"""Key of the split of ``node``, the lowest first and the earliest node on ties."""
		...

	def after_split(
		self, parent: NodeContext, split: Split, children: tuple[NodeContext, NodeContext]
	) -> dict[int, Bounds]:
		"""New conditions of the open leaves, by number, to search again after a split."""
		...


def first_best(node: NodeContext, bests: FeatureBests) -> Choice:
	"""Choice of the feature with the largest score, the first of them on ties."""
	column = int(np.argmax(bests.scores))
	score = float(bests.scores[column])
	if score == -np.inf:
		return Choice(None, 0.0)

	return Choice(column, score - node.summary.score)


@dataclass(frozen=True)
class TreeGrowthRules:
	"""Rules of the decision trees, splitting first the leaf whose impurity falls the most."""

	max_depth: int | None
	min_samples_split: int
	max_features: int
	max_leaves: int | None
	min_impurity_decrease: float

	@property
	def depth_first(self) -> bool:
		"""Whether the nodes are numbered depth first rather than in the order they were made."""
		return self.max_leaves is None

	def may_split(self, node: NodeContext) -> bool:
		"""Whether a split of ``node`` is searched for."""
		return not (
			(self.max_depth is not None and node.depth >= self.max_depth)
			or node.summary.count < self.min_samples_split
			or node.summary.impurity <= EPSILON
		)

	def features(
		self, node: NodeContext, varying: np.ndarray, rng: np.random.Generator
	) -> np.ndarray:
		"""Features to search for a split of ``node``, in the order that settles ties."""
		order = rng.permutation(len(varying))
		found = varying[order]

		# Fixed features count only while a visited one varies, so a varying one is always reached.
		max_features = self.max_features
		n_visited = max_features if found[:max_features].any() else int(np.argmax(found)) + 1

		return order[:n_visited][found[:n_visited]]

	def choose(self, node: NodeContext, rows: np.ndarray, bests: FeatureBests) -> Choice:
		"""Feature to split ``node`` on among its best splits."""
		return first_best(node, bests)

	def accepts(
		self, node: NodeContext, left: NodeSummary, right: NodeSummary, gain: float
	) -> bool:
		"""Whether ``node`` is split into children with these summaries."""
		return _improvement(node, left, right) + EPSILON >= self.min_impurity_decrease

	def priority(
		self, node: NodeContext, left: NodeSummary, right: NodeSummary, gain: float
	) -> tuple[float, int]:
		"""Key of the split of ``node``, the lowest first and the earliest node on ties."""
		return -_improvement(node, left, right), 0

	def after_split(
		self, parent: NodeContext, split: Split, children: tuple[NodeContext, NodeContext]
	) -> dict[int, Bounds]:
		"""New conditions of the open leaves, by number, to search again after a split."""
		return {}


@dataclass
class _Node:
	context: NodeContext
	bounds: Bounds
	split: Split | None = None
	gain: float = 0.0
	left: int = -1
	right: int = -1
	missing_go_to_left: bool = False
	split_kind: int = -1


@dataclass(frozen=True)
class _Plan:
	split: Split
	gain: float
	invalid: frozenset[int]
	left: NodeSummary
	right: NodeSummary
	priority: tuple[float, int]


@dataclass
class _Queue:
	"""Plans of the open leaves, of which only the latest of each leaf is kept."""

	entries: list[tuple[tuple[float, int], int, int, _Plan]] = field(default_factory=list)
	versions: dict[int, int] = field(default_factory=dict)

	def push(self, index: int, plan: _Plan | None) -> None:
		version = self.versions.get(index, 0) + 1
		self.versions[index] = version
		if plan is not None:
			heapq.heappush(self.entries, (plan.priority, index, version, plan))

	def pop(self) -> tuple[int, _Plan] | None:
		while self.entries:
			_, index, version, plan = heapq.heappop(self.entries)
			if self.versions[index] == version:
				return index, plan

		return None


def grow_greedy(
	search: SplitSearch, rows: np.ndarray, rules: GrowthRules, rng: np.random.Generator
) -> tuple[Tree, np.ndarray]:
	"""Tree of ``rows`` grown by splitting leaves in the order of ``rules``, and its gains."""
	condition = search.root()
	root = search.summary(rows, condition)
	nodes = [_Node(NodeContext(root, 0, frozenset(), root, 0, frozenset()), condition)]
	leaf_rows = {0: rows}
	queue = _Queue()

	def consider(index: int) -> None:
		node = nodes[index]
		plan = _plan(node, leaf_rows[index], search, rules, rng)

		# A leaf left unsplit once max_leaves is reached keeps this direction and kind.
		node.missing_go_to_left = plan is not None and plan.split.missing_go_to_left
		node.split_kind = -1 if plan is None else int(plan.split.categories is not None)
		queue.push(index, plan)

	consider(0)
	n_leaves = 1

	while rules.max_leaves is None or n_leaves < rules.max_leaves:
		popped = queue.pop()
		if popped is None:
			break

		index, plan = popped
		parent = nodes[index]
		parent.split, parent.gain = plan.split, plan.gain
		parent.left, parent.right = len(nodes), len(nodes) + 1
		del leaf_rows[index]

		context = parent.context
		path = context.path | {plan.split.feature}
		excluded = context.excluded | plan.invalid
		children = zip(
			(plan.split.left, plan.split.right),
			(plan.left, plan.right),
			plan.split.bounds,
			strict=True,
		)
		for child_rows, summary, bounds in children:
			child = NodeContext(
				summary, context.depth + 1, path, context.root, len(nodes), excluded
			)
			leaf_rows[child.index] = child_rows
			nodes.append(_Node(child, bounds))

		changed = rules.after_split(
			context, plan.split, (nodes[parent.left].context, nodes[parent.right].context)
		)

		for leaf, bounds in changed.items():
			node = nodes[leaf]
			# The gains of a leaf searched again count from its score under its new bounds.
			score = search.summary(leaf_rows[leaf], bounds).score
			node.context = replace(node.context, summary=replace(node.context.summary, score=score))
			node.bounds = bounds

		for leaf in dict.fromkeys([parent.left, parent.right, *changed]):
			consider(leaf)

		n_leaves += 1

	return _as_tree(nodes, depth_first=rules.depth_first)


def grow_oblivious(search: LevelSearch, n_rows: int, max_depth: int) -> Tree:
	"""Tree with one question for each level, whose leaves have a bit for each answer."""
	questions: list[Question] = []
	leaves = np.zeros(n_rows, dtype=np.int64)

	while len(questions) < max_depth:
		question = search.best(leaves, questions)
		if question is None:
			break

		questions.append(question)
		leaves = leaves | question.goes_right.astype(np.int64) << (len(questions) - 1)

		# A question that no longer tells rows apart leaves the tree and ends its growth.
		redundant = _redundant(leaves, len(questions))
		if redundant is not None:
			del questions[redundant]
			break

	return _as_oblivious_tree(questions)


def _redundant(leaves: np.ndarray, depth: int) -> int | None:
	"""First question whose two answers never both occur among rows alike in all the others."""
	occupied = np.bincount(leaves, minlength=1 << depth) > 0
	numbers = np.arange(1 << depth)
	for index in range(depth):
		if not (occupied & occupied[numbers ^ (1 << index)]).any():
			return index

	return None


def _plan(
	node: _Node,
	rows: np.ndarray,
	search: SplitSearch,
	rules: GrowthRules,
	rng: np.random.Generator,
) -> _Plan | None:
	context = node.context
	if not rules.may_split(context):
		return None

	features = rules.features(context, search.varying(rows), rng)
	if context.excluded:
		features = features[~np.isin(features, list(context.excluded))]
	if not len(features):
		return None

	bests = search.bests(rows, features, node.bounds)
	choice = rules.choose(context, rows, bests)
	if choice.column is None:
		return None

	split = bests.split(choice.column)
	left = search.summary(split.left, split.bounds[0])
	right = search.summary(split.right, split.bounds[1])
	if not rules.accepts(context, left, right, choice.gain):
		return None

	priority = rules.priority(context, left, right, choice.gain)

	return _Plan(split, choice.gain, choice.invalid, left, right, priority)


def _improvement(node: NodeContext, left: NodeSummary, right: NodeSummary) -> float:
	"""Decrease in the impurity weighted by the samples, as a share of the root's weight."""
	summary = node.summary
	decrease = (
		summary.weight * summary.impurity
		- left.weight * left.impurity
		- right.weight * right.impurity
	)

	return decrease / node.root.weight


def _as_tree(nodes: list[_Node], *, depth_first: bool) -> tuple[Tree, np.ndarray]:
	left = np.array([node.left for node in nodes])
	right = np.array([node.right for node in nodes])

	order = preorder(left, right) if depth_first else np.arange(len(nodes))
	ids = np.empty(len(nodes), dtype=np.int64)
	ids[order] = np.arange(len(nodes))

	ordered = [nodes[index] for index in order]
	splits = [node.split for node in ordered]
	summaries = [node.context.summary for node in ordered]

	# Without a categorical split the tree keeps its default columns of categories.
	masks = [None if split is None else split.categories for split in splits]
	found = [mask for mask in masks if mask is not None]
	categories = None
	if found:
		numeric = np.zeros_like(found[0])
		categories = np.stack([numeric if mask is None else mask for mask in masks])

	tree = Tree(
		[-1 if node.split is None else ids[node.left] for node in ordered],
		[-1 if node.split is None else ids[node.right] for node in ordered],
		[-2 if split is None else split.feature for split in splits],
		[-2.0 if split is None else split.threshold for split in splits],
		np.stack([summary.value for summary in summaries]),
		missing_go_to_left=[node.missing_go_to_left for node in ordered],
		split_kind=[node.split_kind for node in ordered],
		categories_go_to_left=categories,
		impurity=[summary.impurity for summary in summaries],
		n_node_samples=[summary.count for summary in summaries],
		weighted_n_node_samples=[summary.weight for summary in summaries],
	)
	gains = np.array([node.gain for node in ordered])

	return tree, gains


def _as_oblivious_tree(questions: list[Question]) -> Tree:
	"""Tree that asks the last question first, so that its leaves stand in their order."""
	n_leaves = 1 << len(questions)
	nodes = np.arange(n_leaves - 1)
	asked = [
		question for level, question in enumerate(reversed(questions)) for _ in range(1 << level)
	]

	return Tree(
		[*(2 * nodes + 1), *([-1] * n_leaves)],
		[*(2 * nodes + 2), *([-1] * n_leaves)],
		[*(question.feature for question in asked), *([-2] * n_leaves)],
		[*(question.threshold for question in asked), *([-2.0] * n_leaves)],
		np.zeros((2 * n_leaves - 1, 1, 1)),
		missing_go_to_left=[
			*(question.missing_go_to_left for question in asked),
			*([False] * n_leaves),
		],
	)
