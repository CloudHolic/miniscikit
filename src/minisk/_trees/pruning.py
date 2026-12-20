"""Cost-complexity pruning of a grown tree."""

import numpy as np

from minisk._trees.structure import Tree, preorder


def pruning_path(tree: Tree) -> tuple[np.ndarray, np.ndarray]:
	"""Effective alphas of the subtrees pruned one by one, and the leaf impurity after each."""
	alphas, impurities, _ = _weakest_links(tree, np.inf)

	return alphas, impurities


def prune(tree: Tree, alpha: float) -> Tree:
	"""Subtree left once every subtree whose effective alpha is at most ``alpha`` is pruned."""
	_, _, pruned = _weakest_links(tree, alpha)
	collapsed, _ = collapse(tree, pruned, depth_first=True)

	return collapsed


def collapse(tree: Tree, nodes: np.ndarray, *, depth_first: bool) -> tuple[Tree, np.ndarray]:
	"""Copy of ``tree`` with the masked ``nodes`` as leaves, and the old numbers of its nodes."""
	leaf = (tree.children_left == -1) | nodes
	left = np.where(leaf, -1, tree.children_left)
	right = np.where(leaf, -1, tree.children_right)
	kept = preorder(left, right) if depth_first else np.sort(preorder(left, right))

	ids = np.empty(tree.node_count, dtype=np.int64)
	ids[kept] = np.arange(len(kept))
	leaf = leaf[kept]

	def taken(values: np.ndarray | None) -> np.ndarray | None:
		return None if values is None else values[kept]

	collapsed = Tree(
		np.where(leaf, -1, ids[left[kept]]),
		np.where(leaf, -1, ids[right[kept]]),
		np.where(leaf, -2, tree.feature[kept]),
		np.where(leaf, -2.0, tree.threshold[kept]),
		tree.value[kept],
		missing_go_to_left=np.where(leaf, 0, tree.missing_go_to_left[kept]),
		split_kind=np.where(leaf, -1, tree.split_kind[kept]),
		categories_go_to_left=tree.categories_go_to_left[kept] & ~leaf[:, np.newaxis],
		impurity=taken(tree.impurity),
		n_node_samples=taken(tree.n_node_samples),
		weighted_n_node_samples=taken(tree.weighted_n_node_samples),
	)

	return collapsed, kept


def _weakest_links(tree: Tree, limit: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""Path of the pruning up to ``limit`` and the nodes it turns into leaves."""
	if tree.impurity is None or tree.weighted_n_node_samples is None:
		raise ValueError("Pruning needs the impurity and weighted_n_node_samples of the tree")

	left, right = tree.children_left, tree.children_right
	weights = tree.weighted_n_node_samples
	risks = tree.impurity * weights / weights[0]
	split = left != -1
	parents = np.full(tree.node_count, -1)
	parents[left[split]] = parents[right[split]] = np.flatnonzero(split)

	subtree_risks, n_leaves = risks.copy(), np.ones(tree.node_count, dtype=np.int64)
	for node in preorder(left, right)[::-1]:
		if split[node]:
			subtree_risks[node] = subtree_risks[left[node]] + subtree_risks[right[node]]
			n_leaves[node] = n_leaves[left[node]] + n_leaves[right[node]]

	alphas, impurities = [0.0], [float(subtree_risks[0])]
	pruned = np.zeros(tree.node_count, dtype=bool)
	alive = split.copy()

	while alive.any():
		effective = np.full(tree.node_count, np.inf)
		effective[alive] = (risks[alive] - subtree_risks[alive]) / (n_leaves[alive] - 1)
		node = int(np.argmin(effective))
		if effective[node] > limit:
			break

		risk_change, leaf_change = risks[node] - subtree_risks[node], n_leaves[node] - 1
		ancestor = node
		while ancestor != -1:
			subtree_risks[ancestor] += risk_change
			n_leaves[ancestor] -= leaf_change
			ancestor = parents[ancestor]

		pruned[node] = True
		alive[preorder(left, right, node)] = False
		alphas.append(float(effective[node]))
		impurities.append(impurities[-1] + float(risk_change))

	return np.array(alphas), np.array(impurities), pruned
