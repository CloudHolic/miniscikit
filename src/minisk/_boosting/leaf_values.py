"""Node values of a grown tree set again, from the samples in each leaf or all at once."""

from collections.abc import Callable

import numpy as np

from minisk._trees.monotonic import Bounds
from minisk._trees.structure import Tree, preorder


def renew_leaves(
	tree: Tree,
	X: np.ndarray,
	rows: np.ndarray,
	value: Callable[[np.ndarray], float],
	directions: np.ndarray | None = None,
) -> Tree:
	"""Copy of ``tree`` whose leaves take the ``value`` of the ``rows`` that reach them."""
	leaves = tree.apply(X[rows])
	values = tree.value.copy()
	for leaf in np.unique(leaves).tolist():
		values[leaf] = value(rows[leaves == leaf])

	if directions is not None and not _in_order(tree, values, directions):
		_put_in_order(tree, values, directions, rows, leaves, value)

	return with_values(tree, values)


def with_values(tree: Tree, values: np.ndarray) -> Tree:
	"""Copy of ``tree`` with the node values ``values``."""
	return Tree(
		tree.children_left,
		tree.children_right,
		tree.feature,
		tree.threshold,
		values,
		missing_go_to_left=tree.missing_go_to_left,
		split_kind=tree.split_kind,
		categories_go_to_left=tree.categories_go_to_left,
		impurity=tree.impurity,
		n_node_samples=tree.n_node_samples,
		weighted_n_node_samples=tree.weighted_n_node_samples,
	)


def _in_order(tree: Tree, values: np.ndarray, directions: np.ndarray) -> bool:
	"""Whether the leaves on the two sides of each constrained split follow its direction."""
	lowest, highest = values.min(axis=(1, 2)), values.max(axis=(1, 2))
	order = preorder(tree.children_left, tree.children_right)
	for node in order[::-1].tolist():
		left, right = tree.children_left[node], tree.children_right[node]
		if left == -1:
			continue

		direction = directions[tree.feature[node]]
		low, high = (left, right) if direction >= 0 else (right, left)
		if direction != 0 and highest[low] > lowest[high]:
			return False
		lowest[node] = min(lowest[left], lowest[right])
		highest[node] = max(highest[left], highest[right])

	return True


def _put_in_order(
	tree: Tree,
	values: np.ndarray,
	directions: np.ndarray,
	rows: np.ndarray,
	leaves: np.ndarray,
	value: Callable[[np.ndarray], float],
) -> None:
	"""Clip the leaves in ``values`` to bounds that meet halfway between the sides of a split."""

	def center(node: int, bounds: Bounds) -> float:
		below = preorder(tree.children_left, tree.children_right, node)
		members = rows[np.isin(leaves, below)]

		return float(np.clip(value(members), bounds.lower, bounds.upper))

	stack = [(0, Bounds())]
	while stack:
		node, bounds = stack.pop()
		left, right = int(tree.children_left[node]), int(tree.children_right[node])
		if left == -1:
			values[node] = np.clip(values[node], bounds.lower, bounds.upper)
			continue

		direction = int(directions[tree.feature[node]])
		sides = bounds, bounds
		if direction != 0:
			sides = bounds.children(direction, center(left, bounds), center(right, bounds))
		stack += [(left, sides[0]), (right, sides[1])]
