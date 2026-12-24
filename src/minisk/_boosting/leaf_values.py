"""Node values of a grown tree set again, from the samples in each leaf or all at once."""

from collections.abc import Callable

import numpy as np

from minisk._trees.structure import Tree


def renew_leaves(
	tree: Tree, X: np.ndarray, rows: np.ndarray, value: Callable[[np.ndarray], float]
) -> Tree:
	"""Copy of ``tree`` whose leaves take the ``value`` of the ``rows`` that reach them."""
	leaves = tree.apply(X[rows])
	values = tree.value.copy()
	for leaf in np.unique(leaves).tolist():
		values[leaf] = value(rows[leaves == leaf])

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
