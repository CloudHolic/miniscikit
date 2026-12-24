"""Linear models fitted in the leaves of a grown tree on the features split on above them."""

import numpy as np

from minisk._boosting.linear_leaves import LinearLeaves
from minisk._linalg.lu import solve_fully_pivoted
from minisk._trees.structure import Tree


def constant_leaves(constants: np.ndarray) -> LinearLeaves:
	"""Leaves without any coefficient, at the constant of each node."""
	features = [np.zeros(0, dtype=np.intp) for _ in constants]
	coefficients = [np.zeros(0) for _ in constants]

	return LinearLeaves(features, coefficients, constants.copy())


def fitted_leaves(
	tree: Tree,
	X: np.ndarray,
	linear_inputs: np.ndarray,
	rows: np.ndarray,
	gradients: np.ndarray,
	hessians: np.ndarray,
	numeric: np.ndarray,
	constants: np.ndarray,
	*,
	linear_lambda: float,
	learning_rate: float,
	offset: float,
) -> LinearLeaves:
	"""Linear model in each leaf of ``tree`` fitted to the expansion of the loss on ``rows``."""
	fitted = constant_leaves(constants)
	leaves = tree.apply(X[rows])

	for leaf, used in _path_features(tree, numeric).items():
		members = rows[leaves == leaf]
		if len(members) < len(used) + 1:
			continue

		samples = linear_inputs[np.ix_(members, used)]
		complete = ~np.isnan(samples).any(axis=1)

		design = np.column_stack([samples[complete], np.ones(int(complete.sum()))])
		weights = hessians[members[complete]]
		penalty = np.diag(np.append(np.full(len(used), linear_lambda), 0.0))
		curvature = design.T @ (weights[:, np.newaxis] * design) + penalty
		solution = solve_fully_pivoted(curvature, -design.T @ gradients[members[complete]])

		# LightGBM leaves out the features whose coefficient comes out exactly 0.
		kept = solution[:-1] != 0
		fitted.features[leaf] = used[kept]
		fitted.coefficients[leaf] = learning_rate * solution[:-1][kept]
		fitted.constants[leaf] = learning_rate * solution[-1] + offset

	return fitted


def _path_features(tree: Tree, numeric: np.ndarray) -> dict[int, np.ndarray]:
	"""Numeric features split on above each leaf, in increasing order."""
	found: dict[int, np.ndarray] = {}
	stack: list[tuple[int, frozenset[int]]] = [(0, frozenset())]
	while stack:
		node, above = stack.pop()
		left, right = int(tree.children_left[node]), int(tree.children_right[node])
		if left == -1:
			found[node] = np.array(sorted(above), dtype=np.intp)
			continue

		feature = int(tree.feature[node])
		below = above | {feature} if numeric[feature] else above
		stack += [(left, below), (right, below)]

	return found
