"""Dropout of trees in each round, and the weights of the trees that it rescales."""

import numpy as np


class Dropout:
	"""Trees left out of a round's gradients, and the rescaling of the trees after it."""

	def __init__(
		self,
		rate: float,
		one_drop: bool,
		skip: float,
		*,
		weighted: bool,
		forest: bool,
		learning_rate: float,
	) -> None:
		self.rate = rate
		self.one_drop = one_drop
		self.skip = skip
		self.weighted = weighted
		self.forest = forest
		self.learning_rate = learning_rate

	def choose(self, weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
		"""Trees dropped this round, given the weights of the trees so far."""
		n_trees = len(weights)
		if not n_trees or rng.random() < self.skip:
			return np.zeros(0, dtype=np.intp)

		shares = weights / weights.sum() if self.weighted else np.full(n_trees, 1 / n_trees)
		chances = np.minimum(1.0, self.rate * n_trees * shares)
		dropped = np.flatnonzero(rng.random(n_trees) < chances)
		if not len(dropped) and self.one_drop:
			dropped = np.array([rng.choice(n_trees, p=shares)])

		return dropped

	def rescale(self, weights: np.ndarray, dropped: np.ndarray) -> float:
		"""Factor of the new trees, rescaling the ``dropped`` trees in ``weights`` in place."""
		n_dropped, rate = len(dropped), self.learning_rate
		if not n_dropped:
			return 1.0

		if self.forest:
			weights[dropped] /= 1 + rate
			return 1 / (1 + rate)

		weights[dropped] *= n_dropped / (n_dropped + rate)

		return 1 / (n_dropped + rate)
