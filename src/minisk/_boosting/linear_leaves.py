"""Linear models in the leaves of a tree."""

import numpy as np

from minisk._trees.structure import Tree


class LinearLeaves:
	"""Constant and coefficients on some features for each leaf of a tree, indexed by node."""

	def __init__(
		self, features: list[np.ndarray], coefficients: list[np.ndarray], constants: np.ndarray
	) -> None:
		self.features = features
		self.coefficients = coefficients
		self.constants = constants

	def predict(
		self, tree: Tree, X: np.ndarray, linear_inputs: np.ndarray | None = None
	) -> np.ndarray:
		"""Value of each sample, the tree's own where a feature of its leaf is missing."""
		leaves = tree.apply(X)
		inputs = X if linear_inputs is None else linear_inputs
		values = tree.value[leaves, 0, 0]

		for leaf in np.unique(leaves).tolist():
			rows = np.flatnonzero(leaves == leaf)
			samples = inputs[np.ix_(rows, self.features[leaf])]
			linear = self.constants[leaf] + samples @ self.coefficients[leaf]
			values[rows] = np.where(np.isnan(samples).any(axis=1), values[rows], linear)

		return values
