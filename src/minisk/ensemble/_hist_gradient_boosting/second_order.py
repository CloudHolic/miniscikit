"""Second-order expansion of the losses."""

import numpy as np

from minisk._trees.second_order import SecondOrder


class HistSecondOrder(SecondOrder):
	"""Expansion of a loss that scores a node by its gradient, even with a bounded weight."""

	def __init__(self, l2_regularization: float) -> None:
		super().__init__(1, l2_regularization, reg_alpha=0.0, max_delta_step=0.0)

	def score_with(self, sums: np.ndarray, weights: np.ndarray) -> np.ndarray:
		"""Score of each node with the given weights for its outputs."""
		gradients, _ = self._parts(sums)

		return -(gradients * weights).sum(axis=-1)
