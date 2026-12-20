"""Growth of a tree by splitting first the leaf that its rules rank first."""

import heapq
from dataclasses import dataclass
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
	"""Node to be split, with the features split on above it and the summary of the root."""

	summary: NodeSummary
	depth: int
	path: frozenset[int]
	root: NodeSummary


class SplitSearch(Protocol):
	"""Finder of the best split of the samples given by row numbers."""

	def summary(self, rows: np.ndarray, bounds: Bounds) -> NodeSummary:
		"""Summary of the node holding ``rows``."""
		...

	def varying(self, rows: np.ndarray) -> np.ndarray:
		"""Whether each feature takes more than one value in ``rows``, NaN included."""
		...

	def best(self, rows: np.ndarray, features: np.ndarray, bounds: Bounds) -> Split | None:
		"""Split with the largest gain on one of ``features``, the first of them on ties."""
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

	def accepts(
		self, node: NodeContext, left: NodeSummary, right: NodeSummary, gain: float
	) -> bool:
		"""Whether ``node`` is split into children with these summaries."""
		...

	def priority(
		self, node: NodeContext, left: NodeSummary, right: NodeSummary, gain: float
	) -> float:
		"""Key of the split of ``node``, the lowest first and the earliest node on ties."""
		...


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

	def accepts(
		self, node: NodeContext, left: NodeSummary, right: NodeSummary, gain: float
	) -> bool:
		"""Whether ``node`` is split into children with these summaries."""
		return _improvement(node, left, right) + EPSILON >= self.min_impurity_decrease

	def priority(
		self, node: NodeContext, left: NodeSummary, right: NodeSummary, gain: float
	) -> float:
		"""Key of the split of ``node``, the lowest first and the earliest node on ties."""
		return -_improvement(node, left, right)


@dataclass
class _Node:
	context: NodeContext
	bounds: Bounds
	split: Split | None = None
	left: int = -1
	right: int = -1
	missing_go_to_left: bool = False
	split_kind: int = -1


@dataclass(frozen=True)
class _Plan:
	split: Split
	left: NodeSummary
	right: NodeSummary
	priority: float


def grow_greedy(
	search: SplitSearch, rows: np.ndarray, rules: GrowthRules, rng: np.random.Generator
) -> tuple[Tree, np.ndarray]:
	"""Tree of ``rows`` grown by splitting leaves in the order of ``rules``, and its gains."""
	unbounded = Bounds()
	root = search.summary(rows, unbounded)
	nodes = [_Node(NodeContext(root, 0, frozenset(), root), unbounded)]
	queue: list[tuple[float, int, _Plan]] = []

	def consider(index: int, node_rows: np.ndarray) -> None:
		plan = _plan(nodes[index], node_rows, search, rules, rng)
		if plan is not None:
			# A leaf left unsplit once max_leaves is reached keeps this direction and kind.
			nodes[index].missing_go_to_left = plan.split.missing_go_to_left
			nodes[index].split_kind = int(plan.split.categories is not None)
			heapq.heappush(queue, (plan.priority, index, plan))

	consider(0, rows)
	n_leaves = 1

	while queue and (rules.max_leaves is None or n_leaves < rules.max_leaves):
		_, index, plan = heapq.heappop(queue)
		parent = nodes[index]
		parent.split, parent.left, parent.right = plan.split, len(nodes), len(nodes) + 1

		context = parent.context
		path = context.path | {plan.split.feature}
		children = zip(
			(plan.split.left, plan.split.right),
			(plan.left, plan.right),
			plan.split.bounds,
			strict=True,
		)
		for child_rows, summary, bounds in children:
			child = NodeContext(summary, context.depth + 1, path, context.root)
			nodes.append(_Node(child, bounds))
			consider(len(nodes) - 1, child_rows)

		n_leaves += 1

	return _as_tree(nodes, depth_first=rules.depth_first)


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
	split = search.best(rows, features, node.bounds) if len(features) else None
	if split is None:
		return None

	left = search.summary(split.left, split.bounds[0])
	right = search.summary(split.right, split.bounds[1])
	gain = split.score - context.summary.score
	if not rules.accepts(context, left, right, gain):
		return None

	return _Plan(split, left, right, rules.priority(context, left, right, gain))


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
	gains = np.array(
		[
			0.0 if node.split is None else node.split.score - node.context.summary.score
			for node in ordered
		]
	)

	return tree, gains
