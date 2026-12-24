"""Costs of the splits in cost-efficient gradient boosting, and what the training has split on."""

import numpy as np


class SplitCosts:
	"""Costs of splitting the rows of a node on each feature, given the splits made so far."""

	def __init__(
		self,
		tradeoff: float,
		per_row: float,
		lazy: np.ndarray,
		coupled: np.ndarray,
		n_samples: int,
	) -> None:
		self.tradeoff = tradeoff
		self.per_row = per_row
		self.lazy = lazy
		self.coupled = coupled
		# Rows that have passed through a split on each feature, in any tree.
		self.seen = np.zeros((len(lazy), n_samples), dtype=bool) if lazy.any() else None
		self.used = np.zeros(len(lazy), dtype=bool)

	def of(self, rows: np.ndarray, features: np.ndarray) -> np.ndarray:
		"""Cost of a split of ``rows`` on each of ``features``."""
		costs = self.per_row * len(rows) + np.where(
			self.used[features], 0.0, self.coupled[features]
		)
		if self.seen is not None:
			unseen = len(rows) - self.seen[np.ix_(features, rows)].sum(axis=1)
			costs = costs + self.lazy[features] * unseen

		return self.tradeoff * costs

	def bonus(self, feature: int) -> float:
		"""Amount that a split on ``feature`` gains in the other leaves once it is first used."""
		return self.tradeoff * float(self.coupled[feature])

	def record(self, feature: int, rows: np.ndarray) -> bool:
		"""Note a split of ``rows`` on ``feature``, and whether it is the first with a cost."""
		if self.seen is not None:
			self.seen[feature, rows] = True
		first = not self.used[feature]
		self.used[feature] = True

		return first and self.coupled[feature] > 0
