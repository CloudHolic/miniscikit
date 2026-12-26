"""Rows drawn to choose the questions of a tree."""

import numpy as np

from minisk._boosting.gradient_sampling import capped_chances
from minisk._ranking.groups import Groups
from minisk._ranking.pairs import Pairs
from minisk.extra.catboost._parameters import CatBoostParams


class RowSampler:
	"""Draws of the multipliers of the weights, 0 for the rows that are left out."""

	def __init__(
		self, params: CatBoostParams, groups: Groups | None, rng: np.random.Generator
	) -> None:
		# Groups whose rows are drawn together, if any.
		self.groups = groups if params.sampling_unit == "Group" else None
		self.kind = params.bootstrap_type
		self.fraction = params.subsample
		self.temperature = params.bagging_temperature
		self.regularization = params.mvs_reg
		self.rng = rng
		self._last_size: float | None = None

	def draw(self, gradients: np.ndarray) -> np.ndarray:
		"""Multiplier of each row, given its weighted ``gradients``."""
		n_rows = len(gradients)
		if self.kind == "MVS" and self.fraction < 1:
			chances = self._chances(np.sqrt((gradients**2).sum(axis=1)))
			drawn = self.rng.random(n_rows) < chances
			return np.divide(1, chances, out=np.zeros(n_rows), where=drawn)
		if self.groups is None:
			return self._multipliers(n_rows)

		return self._multipliers(len(self.groups))[self.groups.codes]

	def draw_pairs(self, pairs: Pairs) -> np.ndarray:
		"""Multiplier of each of the ``pairs``, drawn one by one or along with their groups."""
		if self.groups is None:
			return self._multipliers(len(pairs))

		return self._multipliers(len(self.groups))[self.groups.codes[pairs.winners]]

	def remember(self, values: np.ndarray) -> None:
		"""Take note of the leaf ``values`` of the last tree, which stand for the gradients."""
		self._last_size = float(np.sqrt((values**2).sum(axis=1)).mean())

	def _chances(self, sizes: np.ndarray) -> np.ndarray:
		"""Chance of each row to be drawn, in proportion to the regularized ``sizes``."""
		if self.regularization is not None:
			regularization = self.regularization
		else:
			regularization = (sizes.mean() if self._last_size is None else self._last_size) ** 2

		scores = np.sqrt(sizes**2 + regularization)
		if not scores.any():
			scores = np.ones(len(scores))

		return capped_chances(scores, self.fraction * len(scores))

	def _multipliers(self, n_units: int) -> np.ndarray:
		"""Multipliers that do not depend on the gradients."""
		if self.kind == "Bayesian" and self.temperature:
			return self.rng.exponential(size=n_units) ** self.temperature
		if self.kind == "Bernoulli" and self.fraction < 1:
			return (self.rng.random(n_units) < self.fraction).astype(np.float64)

		return np.ones(n_units)
