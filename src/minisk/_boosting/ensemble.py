"""Raw predictions of trees added up round by round."""

import numpy as np

from minisk._boosting.linear_leaves import LinearLeaves
from minisk._trees.structure import Tree


class TreeEnsemble:
	"""Starting raw scores and weighted trees, each adding to one output or to every output."""

	def __init__(self, base: np.ndarray) -> None:
		self.base = np.asarray(base, dtype=np.float64)
		self.trees: list[Tree] = []
		self.outputs: list[int | None] = []
		self.leaf_models: list[LinearLeaves | None] = []
		self.weights = np.zeros(0)
		self.round_starts = [0]

	@property
	def n_rounds(self) -> int:
		"""Number of rounds of trees."""
		return len(self.round_starts) - 1

	def copy(self) -> TreeEnsemble:
		"""Ensemble that can be continued without changing this one."""
		copied = TreeEnsemble(self.base)
		copied.trees, copied.outputs = list(self.trees), list(self.outputs)
		copied.leaf_models, copied.weights = list(self.leaf_models), self.weights
		copied.round_starts = list(self.round_starts)

		return copied

	def append(
		self,
		trees: list[tuple[Tree, int | None, float]],
		leaf_models: list[LinearLeaves | None] | None = None,
	) -> None:
		"""Add a round of trees, each with the output it adds to or None for all of them."""
		for tree, output, _ in trees:
			self.trees.append(tree)
			self.outputs.append(output)

		self.leaf_models += [None] * len(trees) if leaf_models is None else leaf_models
		self.weights = np.concatenate([self.weights, [weight for _, _, weight in trees]])
		self.round_starts.append(len(self.trees))

	def truncate(self, n_rounds: int) -> None:
		"""Keep only the first ``n_rounds`` rounds of trees."""
		self.round_starts = self.round_starts[: n_rounds + 1]
		n_trees = self.round_starts[-1]
		self.trees, self.outputs = self.trees[:n_trees], self.outputs[:n_trees]
		self.leaf_models, self.weights = self.leaf_models[:n_trees], self.weights[:n_trees]

	def raw(self, x: np.ndarray, start: int = 0, stop: int | None = None) -> np.ndarray:
		"""Raw scores of the samples from the base and the trees of rounds ``[start, stop)``."""
		scores = np.tile(self.base, (len(x), 1))
		for index in self._indices(start, stop):
			scores += self.weights[index] * self.added(index, x)

		return scores

	def added(
		self, index: int, x: np.ndarray, linear_inputs: np.ndarray | None = None
	) -> np.ndarray:
		"""Unweighted raw scores that tree ``index`` adds to the samples, one column per output."""
		tree, leaf_model = self.trees[index], self.leaf_models[index]
		if leaf_model is None:
			values = tree.predict(x)[:, :, 0]
		else:
			values = leaf_model.predict(tree, x, linear_inputs)[:, np.newaxis]

		output = self.outputs[index]
		if output is None:
			return values

		added = np.zeros((len(x), len(self.base)))
		added[:, output] = values[:, 0]

		return added

	def apply(self, x: np.ndarray, stop: int | None = None) -> np.ndarray:
		"""Node that each sample reaches in each tree of the first ``stop`` rounds."""
		indices = self._indices(0, stop)
		leaves = [self.trees[index].apply(x) for index in indices]

		return np.column_stack(leaves) if leaves else np.zeros((len(x), 0), dtype=np.int64)

	def _indices(self, start: int, stop: int | None) -> range:
		stop = self.n_rounds if stop is None else stop

		return range(self.round_starts[start], self.round_starts[stop])
