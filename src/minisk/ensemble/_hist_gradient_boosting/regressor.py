"""Gradient Boosting Regressor that splits on bins."""

from collections.abc import Iterator
from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.estimator import Regressor
from minisk._core.inputs import as_flat, as_nonnegative_weights, as_real, as_vector
from minisk._core.parameters import check_choice
from minisk._core.random import Seed
from minisk.ensemble._hist_gradient_boosting.constraints import Interactions
from minisk.ensemble._hist_gradient_boosting.data import (
	Samples,
	as_training_matrix,
	as_validation_samples,
)
from minisk.ensemble._hist_gradient_boosting.model import HistGradientBoosting, Scoring
from minisk.ensemble._hist_gradient_boosting.objectives import (
	AbsoluteErrorObjective,
	GammaObjective,
	Objective,
	PinballObjective,
	PoissonObjective,
	SquaredErrorObjective,
)


class HistGradientBoostingRegressor(Regressor, HistGradientBoosting):
	"""Gradient Boosting Regressor that splits on bins."""

	_default_scoring = "r2"

	def __init__(
		self,
		loss: Literal[
			"squared_error", "absolute_error", "gamma", "poisson", "quantile"
		] = "squared_error",
		*,
		quantile: float | None = None,
		learning_rate: float = 0.1,
		max_iter: int = 100,
		max_leaf_nodes: int | None = 31,
		max_depth: int | None = None,
		min_samples_leaf: int = 20,
		l2_regularization: float = 0.0,
		max_features: float = 1.0,
		max_bins: int = 255,
		categorical_features: ArrayLike | Literal["from_dtype"] | None = "from_dtype",
		monotonic_cst: ArrayLike | None = None,
		interaction_cst: Interactions = None,
		warm_start: bool = False,
		early_stopping: Literal["auto"] | bool = "auto",
		scoring: Scoring = "loss",
		validation_fraction: float | None = 0.1,
		n_iter_no_change: int = 10,
		tol: float = 1e-7,
		random_state: Seed = None,
	) -> None:
		self.loss = loss
		self.quantile = quantile
		self.learning_rate = learning_rate
		self.max_iter = max_iter
		self.max_leaf_nodes = max_leaf_nodes
		self.max_depth = max_depth
		self.min_samples_leaf = min_samples_leaf
		self.l2_regularization = l2_regularization
		self.max_features = max_features
		self.max_bins = max_bins
		self.categorical_features = categorical_features
		self.monotonic_cst = monotonic_cst
		self.interaction_cst = interaction_cst
		self.warm_start = warm_start
		self.early_stopping = early_stopping
		self.scoring = scoring
		self.validation_fraction = validation_fraction
		self.n_iter_no_change = n_iter_no_change
		self.tol = tol
		self.random_state = random_state

	def fit(
		self,
		x: ArrayLike,
		y: ArrayLike,
		sample_weight: ArrayLike | None = None,
		*,
		x_val: ArrayLike | None = None,
		y_val: ArrayLike | None = None,
		sample_weight_val: ArrayLike | None = None,
	) -> Self:
		"""Add trees one by one, each fitted to the gradients of the loss so far."""
		objective = self._as_objective()
		x = as_training_matrix(x)
		weights = None if sample_weight is None else as_nonnegative_weights(sample_weight, len(x))

		def as_targets(values: ArrayLike, n_samples: int) -> np.ndarray:
			targets = as_vector(as_flat(values), n_samples)
			objective.check(targets)

			return targets

		data = Samples(x, as_targets(y, len(x)), weights)
		given = as_validation_samples(x_val, y_val, sample_weight_val, x.shape[1], as_targets)
		with self._restored_on_error():
			self._fit(data, given, objective, stratified=False)

		return self

	def predict(self, x: ArrayLike) -> np.ndarray:
		"""Predicted target of each sample."""
		return self._predicted(self._raw(x))

	def staged_predict(self, x: ArrayLike) -> Iterator[np.ndarray]:
		"""Predicted targets after each round."""
		for raw in self._staged_raw(x):
			yield self._predicted(raw)

	def _truth(self, y: np.ndarray) -> np.ndarray:
		return y

	def _predicted(self, raw: np.ndarray) -> np.ndarray:
		return self._loss.inverse_link(raw[:, 0])

	def _as_objective(self) -> Objective:
		level = self.quantile
		if level is not None:
			level = as_real("quantile", level, low=0, high=1, open_low=True, open_high=True)
		if self.loss == "quantile":
			if level is None:
				raise ValueError('loss="quantile" needs a quantile')
			return PinballObjective(level)

		objectives = {
			"squared_error": SquaredErrorObjective,
			"absolute_error": AbsoluteErrorObjective,
			"gamma": GammaObjective,
			"poisson": PoissonObjective,
		}
		check_choice("loss", self.loss, (*objectives, "quantile"))

		return objectives[self.loss]()
