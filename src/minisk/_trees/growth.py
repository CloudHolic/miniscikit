"""Growth of a tree by splitting the leaf with the largest gain first."""

import heapq
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from minisk._trees.monotonic import Bounds
from minisk._trees.structure import N_CATEGORIES, Tree

EPSILON = np.finfo(np.float64).eps


@dataclass(frozen=True)
class NodeSummary:
	"""Prediction and impurity of a node with the total weight and number of its samples."""

	value: np.ndarray
	impurity: float
	weight: float
	count: int


@dataclass(frozen=True)
class Split:
	"""Question ``x[feature] <= threshold`` or ``categories[x[feature]]`` with each child's rows."""

	feature: int
	threshold: float
	missing_go_to_left: bool
	left: np.ndarray
	right: np.ndarray
	bounds: tuple[Bounds, Bounds]
	categories: np.ndarray | None = None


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


@dataclass(frozen=True)
class Rules:
	"""Limits on which nodes are split."""

	max_depth: int | None
	min_samples_split: int
	max_features: int
	max_leaf_nodes: int | None
	min_impurity_decrease: float


@dataclass
class _Node:
	summary: NodeSummary
	depth: int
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
	improvement: float


def grow_greedy(
	search: SplitSearch, rows: np.ndarray, rules: Rules, rng: np.random.Generator
) -> Tree:
	"""Tree of ``rows`` grown by splitting the leaf with the largest gain until none can be."""
	unbounded = Bounds()
	nodes = [_Node(search.summary(rows, unbounded), 0, unbounded)]
	total_weight = nodes[0].summary.weight
	queue: list[tuple[float, int, _Plan]] = []

	def consider(index: int, node_rows: np.ndarray) -> None:
		plan = _plan(nodes[index], node_rows, search, rules, rng, total_weight)
		if plan is not None:
			# A leaf left unsplit once max_leaf_nodes is reached keeps this direction and kind.
			nodes[index].missing_go_to_left = plan.split.missing_go_to_left
			nodes[index].split_kind = int(plan.split.categories is not None)
			heapq.heappush(queue, (-plan.improvement, index, plan))

	consider(0, rows)
	n_leaves = 1

	while queue and (rules.max_leaf_nodes is None or n_leaves < rules.max_leaf_nodes):
		_, index, plan = heapq.heappop(queue)
		parent = nodes[index]
		parent.split, parent.left, parent.right = plan.split, len(nodes), len(nodes) + 1

		children = zip(
			(plan.split.left, plan.split.right),
			(plan.left, plan.right),
			plan.split.bounds,
			strict=True,
		)
		for child_rows, summary, bounds in children:
			nodes.append(_Node(summary, parent.depth + 1, bounds))
			consider(len(nodes) - 1, child_rows)

		n_leaves += 1

	return _as_tree(nodes, preorder=rules.max_leaf_nodes is None)


def _plan(
	node: _Node,
	rows: np.ndarray,
	search: SplitSearch,
	rules: Rules,
	rng: np.random.Generator,
	total_weight: float,
) -> _Plan | None:
	summary = node.summary
	if (
		(rules.max_depth is not None and node.depth >= rules.max_depth)
		or summary.count < rules.min_samples_split
		or summary.impurity <= EPSILON
	):
		return None

	features = _visit(search.varying(rows), rules.max_features, rng)
	split = search.best(rows, features, node.bounds) if len(features) else None
	if split is None:
		return None

	left = search.summary(split.left, split.bounds[0])
	right = search.summary(split.right, split.bounds[1])

	decrease = (
		summary.weight * summary.impurity
		- left.weight * left.impurity
		- right.weight * right.impurity
	)
	improvement = decrease / total_weight
	if improvement + EPSILON < rules.min_impurity_decrease:
		return None

	return _Plan(split, left, right, improvement)


def _visit(varying: np.ndarray, max_features: int, rng: np.random.Generator) -> np.ndarray:
	"""Features to search in random order, up to ``max_features`` of them counting fixed ones."""
	order = rng.permutation(len(varying))
	found = varying[order]

	# Fixed features count only while some visited one varies, so a varying one is always reached.
	n_visited = max_features if found[:max_features].any() else int(np.argmax(found)) + 1

	return order[:n_visited][found[:n_visited]]


def _as_tree(nodes: list[_Node], *, preorder: bool) -> Tree:
	order = _preorder(nodes) if preorder else list(range(len(nodes)))
	ids = np.empty(len(nodes), dtype=np.int64)
	ids[order] = np.arange(len(nodes))

	ordered = [nodes[index] for index in order]
	splits = [node.split for node in ordered]
	numeric = np.zeros(N_CATEGORIES, dtype=bool)
	categories = [
		numeric if split is None or split.categories is None else split.categories
		for split in splits
	]

	return Tree(
		[-1 if node.split is None else ids[node.left] for node in ordered],
		[-1 if node.split is None else ids[node.right] for node in ordered],
		[-2 if split is None else split.feature for split in splits],
		[-2.0 if split is None else split.threshold for split in splits],
		np.stack([node.summary.value for node in ordered]),
		missing_go_to_left=[node.missing_go_to_left for node in ordered],
		split_kind=[node.split_kind for node in ordered],
		categories_go_to_left=np.stack(categories),
		impurity=[node.summary.impurity for node in ordered],
		n_node_samples=[node.summary.count for node in ordered],
		weighted_n_node_samples=[node.summary.weight for node in ordered],
	)


def _preorder(nodes: list[_Node]) -> list[int]:
	order, stack = [], [0]

	while stack:
		index = stack.pop()
		order.append(index)

		if nodes[index].split is not None:
			stack += [nodes[index].right, nodes[index].left]

	return order
