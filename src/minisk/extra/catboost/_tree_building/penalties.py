"""Choice among the features by their scores, weights and penalties for the first use."""

import numpy as np

from minisk.extra.catboost._columns.column import Column, CtrColumn, Projection
from minisk.extra.catboost._columns.ctrs import TrainingCtrs
from minisk.extra.catboost._parameters import CatBoostParams


class Selection:
	"""Weights and penalties of the features, with what the model has used so far."""

	def __init__(self, params: CatBoostParams, training_ctrs: TrainingCtrs) -> None:
		self.training_ctrs = training_ctrs
		self.model_size_reg = params.model_size_reg
		self.used_ctrs: set[tuple[Projection, str]] = set()
		self.weights = params.feature_weights
		self.first_use = params.penalties_coefficient * params.first_feature_use_penalties
		self.per_row = params.penalties_coefficient * params.per_object_feature_penalties
		self.unused = np.ones(len(self.weights), dtype=bool)
		self.unseen = np.ones(
			(training_ctrs.n_rows, len(self.weights) if self.per_row.any() else 0), dtype=bool
		)

	def penalized(self, scores: np.ndarray, columns: list[Column], rows: np.ndarray) -> np.ndarray:
		"""Scores less the penalties of what each of the ``columns`` needs for these ``rows``."""
		penalties = self.first_use * self.unused
		if self.unseen.size:
			penalties = penalties + self.per_row * self.unseen[rows].sum(axis=0)
		if penalties.any():
			scores = scores - np.array(
				[penalties[list(column.features)].sum() for column in columns]
			)

		return scores * self._size_factors(columns)

	def best(self, gains: np.ndarray, columns: list[Column]) -> int:
		"""Position of the largest of the ``gains`` times the weights of their features."""
		weights = np.array([self.weights[list(column.features)].prod() for column in columns])

		return int(np.argmax(weights * gains))

	def use(self, column: Column, rows: np.ndarray) -> None:
		"""Take note of a question on the ``column`` that was asked of these ``rows``."""
		features = list(column.features)
		self.unused[features] = False
		if self.unseen.size:
			self.unseen[np.ix_(rows, features)] = False
		if isinstance(column, CtrColumn):
			self.used_ctrs.add((column.projection, column.statistic.kind))

	def _size_factors(self, columns: list[Column]) -> np.ndarray:
		"""Factors that make statistics of many categories cost more until the model has them."""
		sizes = np.zeros(len(columns))
		new = np.zeros(len(columns), dtype=bool)
		for place, column in enumerate(columns):
			if isinstance(column, CtrColumn):
				sizes[place] = self.training_ctrs.n_categories(column)
				new[place] = (column.projection, column.statistic.kind) not in self.used_ctrs
		if not new.any():
			return np.ones(len(columns))

		return np.where(new, (1 + sizes / sizes.max()) ** -self.model_size_reg, 1.0)
