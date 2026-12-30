"""Trees with the values of their leaves, in the form in which a model keeps them."""

import numpy as np

from minisk._trees.structure import Tree


def leaf_nodes(tree: Tree) -> np.ndarray:
	"""Node of each leaf in the order in which the leaves of a model are numbered."""
	left, right = tree.children_left.tolist(), tree.children_right.tolist()
	if left[0] == -1:
		return np.zeros(1, dtype=np.int64)

	# The leaves under a node come before those further below it.
	found, stack = [], [0]
	while stack:
		node = stack.pop()
		children = (left[node], right[node])
		found += [child for child in children if left[child] == -1]
		stack += [child for child in reversed(children) if left[child] != -1]

	return np.array(found)


def leaf_numbers(tree: Tree, leaves: np.ndarray) -> np.ndarray:
	"""Number of each node among the ``leaves``, which only those have."""
	numbers = np.empty(tree.node_count, dtype=np.int64)
	numbers[leaves] = np.arange(len(leaves))

	return numbers


def finished(
	tree: Tree,
	numbers: np.ndarray,
	leaves: np.ndarray,
	values: np.ndarray,
	weights: np.ndarray,
) -> Tree:
	"""Copy of ``tree`` with the ``numbers`` of its columns, and the values of its ``leaves``."""
	node_values = np.zeros((tree.node_count, values.shape[1], 1))
	node_values[leaves, :, 0] = values

	feature = tree.feature.copy()
	feature[feature >= 0] = numbers[feature[feature >= 0]]

	return Tree(
		tree.children_left,
		tree.children_right,
		feature,
		tree.threshold,
		node_values,
		missing_go_to_left=tree.missing_go_to_left,
		weighted_n_node_samples=node_covers(tree, leaves, weights),
	)


def node_covers(tree: Tree, leaves: np.ndarray, weights: np.ndarray) -> np.ndarray:
	"""Weight that reaches each node, given the ``weights`` that reach the ``leaves``."""
	covers = np.zeros(tree.node_count)
	covers[leaves] = weights
	# The children of a node always come after it.
	for node in np.flatnonzero(tree.children_left != -1)[::-1].tolist():
		covers[node] = covers[tree.children_left[node]] + covers[tree.children_right[node]]

	return covers


def asked_columns(tree: Tree) -> list[int]:
	"""Column of the question of each level of an oblivious tree, in the order they were asked."""
	return [int(tree.feature[(1 << level) - 1]) for level in reversed(range(tree.max_depth))]
