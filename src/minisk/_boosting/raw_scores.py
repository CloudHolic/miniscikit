"""Raw scores of a set of samples, kept up to date as the trees of each round are added."""

import numpy as np

from minisk._boosting.ensemble import TreeEnsemble


class RawScores:
	"""Raw scores of a set of samples, with what each tree adds if the weights may change."""

	def __init__(
		self,
		samples: np.ndarray,
		start: np.ndarray,
		*,
		keep_trees: bool,
		linear_inputs: np.ndarray | None = None,
	) -> None:
		self.samples = samples
		self.linear_inputs = linear_inputs
		self.start = start
		self.current = start.copy()
		self.keep_trees = keep_trees
		self.added: list[np.ndarray] = []
		self.n_trees = 0

	def update(self, ensemble: TreeEnsemble, *, reweighted: bool) -> None:
		"""Add the new trees of ``ensemble``, and weigh every tree again if ``reweighted``."""
		for index in range(self.n_trees, len(ensemble.trees)):
			values = ensemble.added(index, self.samples, self.linear_inputs)
			self.current += ensemble.weights[index] * values

			if self.keep_trees:
				self.added.append(values)

		self.n_trees = len(ensemble.trees)

		if reweighted:
			self.current = self.without(ensemble.weights, np.zeros(0, dtype=np.intp))

	def without(self, weights: np.ndarray, dropped: np.ndarray) -> np.ndarray:
		"""Raw scores with the trees weighted by ``weights`` and the ``dropped`` left out."""
		kept = np.ones(len(self.added), dtype=bool)
		kept[dropped] = False
		scores = self.start.copy()

		for values, weight in zip(self.added, weights * kept, strict=True):
			scores += weight * values

		return scores
