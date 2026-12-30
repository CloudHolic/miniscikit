"""Model that a training leaves: trees with the columns that they see."""

from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np

from minisk._boosting.ensemble import TreeEnsemble
from minisk.extra.catboost._bins import Bins
from minisk.extra.catboost._columns.column import (
	Column,
	Condition,
	CtrColumn,
	ModelColumns,
	NumericColumn,
)
from minisk.extra.catboost._columns.ctrs import CtrTables
from minisk.extra.catboost._data import Samples
from minisk.extra.catboost._model_trees import asked_columns, leaf_numbers


@dataclass
class TrainedModel:
	"""Trees on the columns that they use, and the borders of the features."""

	ensemble: TreeEnsemble
	columns: ModelColumns
	ctr_tables: CtrTables
	bins: Bins
	# Nodes that are the leaves of each tree, in the order of their numbers.
	leaf_nodes: list[np.ndarray]
	# Whether all the nodes of a level ask the same question.
	symmetric: bool
	# Factor by which what was learned before shrank ahead of each tree.
	factors: np.ndarray = field(default_factory=lambda: np.zeros(0))
	# Factor of the values of all the leaves.
	scale: float = 1.0

	def keep(self, start: int, stop: int) -> None:
		"""Drop the trees outside ``[start, stop)``, and the base if the first one is dropped."""
		whole = self.ensemble
		self.ensemble = TreeEnsemble(np.zeros(len(whole.base)) if start else whole.base)
		for tree in whole.trees[start:stop]:
			self.ensemble.append([(tree, None, 1.0)])
		self.leaf_nodes = self.leaf_nodes[start:stop]
		self.factors = self.factors[start:stop]

	def raw(self, samples: Samples, start: int, stop: int) -> np.ndarray:
		"""Raw scores of the ``samples`` from the trees in ``[start, stop)``."""
		*_, scores = self.staged(samples, start, stop)

		return scores

	def staged(self, samples: Samples, start: int, stop: int) -> Iterator[np.ndarray]:
		"""Raw scores after each of the trees in ``[start, stop)``, all in the same array."""
		matrix = self.matrix(samples)
		scores = np.zeros((len(matrix), len(self.ensemble.base)))
		if not start:
			scores += self.ensemble.base
		for index in range(start, stop):
			values = self.ensemble.trees[index].value[self.leaf_nodes[index], :, 0]
			scores += self.scale * values[self.leaves(index, matrix)]
			yield scores

	def matrix(self, samples: Samples) -> np.ndarray:
		"""Values of the ``samples`` in the columns that the trees see."""
		return self.columns.matrix(samples, self.ctr_tables.bins_of(samples))

	def leaves(self, index: int, matrix: np.ndarray) -> np.ndarray:
		"""Number of the leaf of tree ``index`` that each row of the ``matrix`` reaches."""
		tree, nodes = self.ensemble.trees[index], self.leaf_nodes[index]
		if not self.symmetric:
			return leaf_numbers(tree, nodes)[tree.apply(matrix)]

		found = np.zeros(len(matrix), dtype=np.int64)
		for level, column in enumerate(asked_columns(tree)):
			# The nodes of a level are alike, and the first question is at the bottom.
			node = (1 << (tree.max_depth - 1 - level)) - 1
			values, border = matrix[:, column], tree.threshold[node]
			above = values > border if tree.missing_go_to_left[node] else ~(values <= border)
			found += above.astype(np.int64) << level

		return found

	def leaf_values(self) -> list[np.ndarray]:
		"""Values of the leaves of each tree in the order of their numbers, one row for each."""
		return [
			tree.value[nodes, :, 0]
			for tree, nodes in zip(self.ensemble.trees, self.leaf_nodes, strict=True)
		]

	def set_leaf_values(self, values: np.ndarray) -> None:
		"""Replace the values of the leaves of all the trees, given one after another."""
		start = 0
		for tree, nodes in zip(self.ensemble.trees, self.leaf_nodes, strict=True):
			stop = start + len(nodes) * tree.value.shape[1]
			tree.value[nodes, :, 0] = values[start:stop].reshape(len(nodes), -1)
			start = stop

	def leaf_weights(self) -> list[np.ndarray]:
		"""Weight of the training samples in the leaves of each tree."""
		found = []
		for tree, nodes in zip(self.ensemble.trees, self.leaf_nodes, strict=True):
			assert tree.weighted_n_node_samples is not None
			found.append(tree.weighted_n_node_samples[nodes])

		return found

	def leaf_covers(self, samples: Samples, weights: np.ndarray) -> list[np.ndarray]:
		"""Weight of the ``samples`` in the leaves of each tree."""
		matrix = self.matrix(samples)

		return [
			np.bincount(self.leaves(index, matrix), weights, len(nodes))
			for index, nodes in enumerate(self.leaf_nodes)
		]

	def used_features(self) -> set[int]:
		"""Features that the trees depend on."""
		return {feature for column, _ in self._questions() for feature in column.features}

	def used_borders(self) -> dict[int, list[float]]:
		"""Borders of the numerical features that the trees depend on, in ascending order."""
		found: dict[int, set[float]] = {}
		for column, threshold in self._questions():
			asked = [Condition(column, threshold)] if isinstance(column, NumericColumn) else []
			if isinstance(column, CtrColumn):
				asked = list(column.projection.conditions)
			for condition in asked:
				if isinstance(condition.column, NumericColumn):
					found.setdefault(condition.column.feature, set()).add(condition.threshold)

		return {feature: sorted(borders) for feature, borders in found.items()}

	def _questions(self) -> list[tuple[Column, float]]:
		return [
			(self.columns.columns[feature], threshold)
			for tree in self.ensemble.trees
			for feature, threshold in zip(
				tree.feature.tolist(), tree.threshold.tolist(), strict=True
			)
			if feature >= 0
		]
