"""Binary trees stored as arrays of nodes."""

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_matrix

N_CATEGORIES = 256


class Tree:
	"""Binary tree stored as arrays indexed by node, with node 0 as the root."""

	children_left: np.ndarray
	children_right: np.ndarray
	feature: np.ndarray
	threshold: np.ndarray
	value: np.ndarray
	missing_go_to_left: np.ndarray
	split_kind: np.ndarray
	categories_go_to_left: np.ndarray
	impurity: np.ndarray | None
	n_node_samples: np.ndarray | None
	weighted_n_node_samples: np.ndarray | None
	node_count: int
	max_depth: int
	n_leaves: int

	def __init__(
		self,
		children_left: ArrayLike,
		children_right: ArrayLike,
		feature: ArrayLike,
		threshold: ArrayLike,
		value: ArrayLike,
		*,
		missing_go_to_left: ArrayLike | None = None,
		split_kind: ArrayLike | None = None,
		categories_go_to_left: ArrayLike | None = None,
		impurity: ArrayLike | None = None,
		n_node_samples: ArrayLike | None = None,
		weighted_n_node_samples: ArrayLike | None = None,
	) -> None:
		self.children_left = _as_integers(children_left, "children_left")
		n_nodes = len(self.children_left)
		self.children_right = _as_integers(children_right, "children_right", n_nodes)
		self.feature = _as_integers(feature, "feature", n_nodes)
		self.threshold = _as_reals(threshold, "threshold", n_nodes)

		self.value = np.asarray(value, dtype=np.float64)
		if self.value.ndim == 0 or len(self.value) != n_nodes:
			raise ValueError(f"value must have {n_nodes} rows, got shape {self.value.shape}")

		leaf = self.children_left == -1
		self.max_depth = self._check_structure(leaf)
		self.node_count = n_nodes
		self.n_leaves = int(leaf.sum())

		if (self.feature[~leaf] < 0).any():
			raise ValueError("feature must be non-negative at every split")

		self.missing_go_to_left = _as_flags(missing_go_to_left, n_nodes)
		self.split_kind = _as_split_kind(split_kind, leaf)
		self.categories_go_to_left = _as_categories(categories_go_to_left, n_nodes)

		self.impurity = None if impurity is None else _as_reals(impurity, "impurity", n_nodes)
		self.n_node_samples = (
			None
			if n_node_samples is None
			else _as_integers(n_node_samples, "n_node_samples", n_nodes)
		)
		self.weighted_n_node_samples = (
			None
			if weighted_n_node_samples is None
			else _as_reals(weighted_n_node_samples, "weighted_n_node_samples", n_nodes)
		)

	def apply(self, X: ArrayLike) -> np.ndarray:
		"""Leaf that each sample reaches."""
		X = as_matrix(X, allow_nan=True)
		splits = self.children_left != -1
		if splits.any() and X.shape[1] <= self.feature[splits].max():
			raise ValueError(
				f"Expected at least {self.feature[splits].max() + 1} features, got {X.shape[1]}"
			)

		nodes = np.zeros(len(X), dtype=np.int64)
		rows = np.arange(len(X))

		while True:
			rows = rows[splits[nodes[rows]]]
			if not len(rows):
				return nodes

			at = nodes[rows]
			left = goes_left(self, X[rows, self.feature[at]], at)
			nodes[rows] = np.where(left, self.children_left[at], self.children_right[at])

	def predict(self, X: ArrayLike) -> np.ndarray:
		"""Value of the leaf that each sample reaches."""
		return self.value[self.apply(X)]

	def _check_structure(self, leaf: np.ndarray) -> int:
		left, right = self.children_left, self.children_right
		if not np.array_equal(leaf, right == -1):
			raise ValueError("A node must have either 2 children or none")

		children = np.concatenate([left[~leaf], right[~leaf]])
		n_nodes = len(left)
		once = len(children) == len(np.unique(children)) == n_nodes - 1

		if not once or ((children < 1) | (children >= n_nodes)).any():
			raise ValueError("Every node but the root must be the child of exactly one node")

		# Each node has 1 parent, so a node missed here sits on a cycle apart from the root.
		depth, level, reached = 0, np.zeros(1, dtype=np.int64), 1
		while (splits := level[~leaf[level]]).size:
			level = np.concatenate([left[splits], right[splits]])
			depth, reached = depth + 1, reached + len(level)

		if reached != n_nodes:
			raise ValueError("Every node must be reachable from the root")

		return depth


def goes_left(tree: Tree, values: np.ndarray, at: np.ndarray) -> np.ndarray:
	"""Whether samples with these ``values`` of the feature split on at nodes ``at`` go left."""
	missing = np.isnan(values)
	left = values <= tree.threshold[at]

	categorical = tree.split_kind[at] == 1
	if categorical.any():
		categories = values[categorical]
		known = (categories == np.trunc(categories)) & (categories >= 0)
		known &= categories < tree.categories_go_to_left.shape[1]
		nodes = at[categorical][known]

		chosen = np.zeros(len(categories), dtype=bool)
		chosen[known] = tree.categories_go_to_left[nodes, categories[known].astype(np.intp)]
		left[categorical] = chosen
		missing[categorical] = ~known

	return np.where(missing, tree.missing_go_to_left[at] == 1, left)


def preorder(children_left: np.ndarray, children_right: np.ndarray, root: int = 0) -> np.ndarray:
	"""Nodes under ``root`` in depth-first order, each before its children and left first."""
	order, stack = [], [root]

	while stack:
		node = stack.pop()
		order.append(node)

		if children_left[node] != -1:
			stack += [int(children_right[node]), int(children_left[node])]

	return np.array(order, dtype=np.int64)


def _as_integers(values: ArrayLike, name: str, n_nodes: int | None = None) -> np.ndarray:
	array = np.asarray(values)
	if array.dtype.kind not in "iu":
		raise ValueError(f"{name} must hold integers, got {array.dtype}")

	_check_length(array, name, n_nodes)

	return array.astype(np.int64)


def _as_reals(values: ArrayLike, name: str, n_nodes: int) -> np.ndarray:
	array = np.asarray(values)
	if array.dtype.kind not in "iuf":
		raise ValueError(f"{name} must hold real numbers, got {array.dtype}")

	_check_length(array, name, n_nodes)

	return array.astype(np.float64)


def _check_length(array: np.ndarray, name: str, n_nodes: int | None) -> None:
	if array.ndim != 1 or len(array) == 0 or (n_nodes is not None and len(array) != n_nodes):
		expected = "at least one node" if n_nodes is None else f"{n_nodes} nodes"
		raise ValueError(f"{name} must be a 1D array with {expected}, got shape {array.shape}")


def _as_flags(values: ArrayLike | None, n_nodes: int) -> np.ndarray:
	if values is None:
		return np.zeros(n_nodes, dtype=np.uint8)

	array = np.asarray(values)
	_check_length(array, "missing_go_to_left", n_nodes)

	if array.dtype.kind not in "biu" or not np.isin(array, (0, 1)).all():
		raise ValueError("missing_go_to_left must hold 0 and 1 or booleans")

	return array.astype(np.uint8)


def _as_split_kind(values: ArrayLike | None, leaf: np.ndarray) -> np.ndarray:
	if values is None:
		return np.where(leaf, -1, 0).astype(np.int8)

	array = _as_integers(values, "split_kind", len(leaf))
	if not np.isin(array, (-1, 0, 1)).all() or (array[~leaf] == -1).any():
		raise ValueError("split_kind must be 0 or 1 at splits, and -1, 0 or 1 at leaves")

	return array.astype(np.int8)


def _as_categories(values: ArrayLike | None, n_nodes: int) -> np.ndarray:
	if values is None:
		return np.zeros((n_nodes, N_CATEGORIES), dtype=bool)

	array = np.asarray(values)
	if array.dtype != np.bool_ or array.ndim != 2 or len(array) != n_nodes:
		raise ValueError(
			f"categories_go_to_left must be a 2D boolean array with {n_nodes} rows, "
			f"got {array.dtype} of shape {array.shape}"
		)

	return array
