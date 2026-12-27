"""Samples with the raw predictions of the trees grown so far."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from minisk.tree import DecisionTreeRegressor


@dataclass
class Samples:
	"""Samples with 1 target, 1 weight and 1 raw prediction per output each."""

	x: np.ndarray
	y: np.ndarray
	weights: np.ndarray
	raw: np.ndarray

	def add(self, trees: Sequence[DecisionTreeRegressor], learning_rate: float) -> None:
		"""Add the values of the trees, one per output, to the raw predictions."""
		self.raw = self.raw + learning_rate * tree_values(trees, self.x)


def tree_values(trees: Sequence[DecisionTreeRegressor], x: np.ndarray) -> np.ndarray:
	"""Value of the leaf each sample reaches in each tree, one column per tree."""
	return np.stack([tree.tree_.predict(x)[:, 0, 0] for tree in trees], axis=1)
