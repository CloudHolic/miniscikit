"""Gradient Boosting Regressor."""

from collections.abc import Iterator
from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.estimator import Regressor
from minisk._core.inputs import as_flat, as_matrix, as_real, as_vector
from minisk._core.parameters import check_choice
from minisk._core.random import Seed
from minisk.ensemble._gradient_boosting.initial import InitialEstimator
from minisk.ensemble._gradient_boosting.model import GradientBoosting, MaxFeatures, Monitor
from minisk.ensemble._gradient_boosting.objectives import (
	AbsoluteErrorObjective,
	HuberObjective,
	Objective,
	QuantileObjective,
	SquaredErrorObjective,
)


class GradientBoostingRegressor(Regressor, GradientBoosting):
	"""Gradient Boosting Regressor."""

	def __init__(
		self,
		*,
		loss: Literal["squared_error", "absolute_error", "huber", "quantile"] = "squared_error",
		learning_rate: float = 0.1,
		n_estimators: int = 100,
		subsample: float = 1.0,
		min_samples_split: float = 2,
		min_samples_leaf: float = 1,
		min_weight_fraction_leaf: float = 0.0,
		max_depth: int | None = 3,
		min_impurity_decrease: float = 0.0,
		init: InitialEstimator | Literal["zero"] | None = None,
		random_state: Seed = None,
		max_features: MaxFeatures = None,
		alpha: float = 0.9,
		max_leaf_nodes: int | None = None,
		warm_start: bool = False,
		validation_fraction: float = 0.1,
		n_iter_no_change: int | None = None,
		tol: float = 1e-4,
		ccp_alpha: float = 0.0,
	) -> None:
		self.loss = loss
		self.learning_rate = learning_rate
		self.n_estimators = n_estimators
		self.subsample = subsample
		self.min_samples_split = min_samples_split
		self.min_samples_leaf = min_samples_leaf
		self.min_weight_fraction_leaf = min_weight_fraction_leaf
		self.max_depth = max_depth
		self.min_impurity_decrease = min_impurity_decrease
		self.init = init
		self.random_state = random_state
		self.max_features = max_features
		self.alpha = alpha
		self.max_leaf_nodes = max_leaf_nodes
		self.warm_start = warm_start
		self.validation_fraction = validation_fraction
		self.n_iter_no_change = n_iter_no_change
		self.tol = tol
		self.ccp_alpha = ccp_alpha

	def fit(
		self,
		x: ArrayLike,
		y: ArrayLike,
		sample_weight: ArrayLike | None = None,
		monitor: Monitor | None = None,
	) -> Self:
		"""Add trees one by one, each fitted to the negative gradients of the loss so far."""
		x = as_matrix(x)
		targets = as_vector(as_flat(y), len(x))
		objective = self._as_objective()
		with self._restored_on_error():
			self._fit(x, targets, sample_weight, monitor, objective, stratified=False)

		return self

	def predict(self, x: ArrayLike) -> np.ndarray:
		"""Predicted target of each sample."""
		return self._raw(x)[:, 0]

	def staged_predict(self, x: ArrayLike) -> Iterator[np.ndarray]:
		"""Predicted targets after each round."""
		for raw in self._staged_raw(x):
			yield raw[:, 0]

	def apply(self, x: ArrayLike) -> np.ndarray:
		"""Leaf that each sample reaches in each tree."""
		return super().apply(x)[:, :, 0]

	def _as_objective(self) -> Objective:
		alpha = as_real("alpha", self.alpha, low=0, high=1, open_low=True, open_high=True)
		objectives = {
			"squared_error": SquaredErrorObjective(),
			"absolute_error": AbsoluteErrorObjective(),
			"huber": HuberObjective(alpha),
			"quantile": QuantileObjective(alpha),
		}
		check_choice("loss", self.loss, objectives)

		return objectives[self.loss]
