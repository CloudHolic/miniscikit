"""Gradient Boosting Classifier."""

from collections.abc import Iterator
from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.estimator import LogProbabilityClassifier
from minisk._core.inputs import as_matrix, as_nonnegative_weights
from minisk._core.labels import as_single_labels
from minisk._core.parameters import check_choice
from minisk._core.random import Seed
from minisk.ensemble._gradient_boosting.initial import InitialEstimator
from minisk.ensemble._gradient_boosting.model import GradientBoosting, MaxFeatures, Monitor
from minisk.ensemble._gradient_boosting.objectives import (
	BinaryObjective,
	ExponentialObjective,
	MulticlassObjective,
	Objective,
)


class GradientBoostingClassifier(LogProbabilityClassifier, GradientBoosting):
	"""Gradient Boosting Classifier."""

	n_classes_: int

	def __init__(
		self,
		*,
		loss: Literal["log_loss", "exponential"] = "log_loss",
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
		self.max_leaf_nodes = max_leaf_nodes
		self.warm_start = warm_start
		self.validation_fraction = validation_fraction
		self.n_iter_no_change = n_iter_no_change
		self.tol = tol
		self.ccp_alpha = ccp_alpha

	def fit(
		self,
		X: ArrayLike,
		y: ArrayLike,
		sample_weight: ArrayLike | None = None,
		monitor: Monitor | None = None,
	) -> Self:
		"""Add trees round by round, fitted to the negative gradients of the loss so far."""
		X = as_matrix(X)
		classes, codes = as_single_labels(y, len(X))
		weights = as_nonnegative_weights(sample_weight, len(X))
		if len(np.unique(codes[weights > 0])) < 2:
			raise ValueError("At least 2 classes must have samples with a positive weight")
		if self._continues() and not np.array_equal(classes, self.classes_):
			raise ValueError(f"warm_start needs the classes of the last fit, {self.classes_}")

		objective = self._as_objective(len(classes))
		self.classes_, self.n_classes_ = classes, len(classes)
		self._fit(X, codes.astype(np.float64), sample_weight, monitor, objective, stratified=True)

		return self

	def decision_function(self, X: ArrayLike) -> np.ndarray:
		"""Raw score of each class, or of the second class alone if there are 2."""
		raw = self._raw(X)

		return raw[:, 0] if raw.shape[1] == 1 else raw

	def staged_decision_function(self, X: ArrayLike) -> Iterator[np.ndarray]:
		"""Raw scores after each round, with one column if there are 2 classes."""
		yield from self._staged_raw(X)

	def predict(self, X: ArrayLike) -> np.ndarray:
		"""Most probable class of each sample."""
		return self._labels(self._raw(X))

	def staged_predict(self, X: ArrayLike) -> Iterator[np.ndarray]:
		"""Most probable classes after each round."""
		for raw in self._staged_raw(X):
			yield self._labels(raw)

	def predict_proba(self, X: ArrayLike) -> np.ndarray:
		"""Probability of each class."""
		return self._probabilities(self._raw(X))

	def staged_predict_proba(self, X: ArrayLike) -> Iterator[np.ndarray]:
		"""Probabilities of the classes after each round."""
		for raw in self._staged_raw(X):
			yield self._probabilities(raw)

	def _labels(self, raw: np.ndarray) -> np.ndarray:
		return self.classes_[
			raw.argmax(axis=1) if raw.shape[1] > 1 else (raw[:, 0] >= 0).astype(int)
		]

	def _probabilities(self, raw: np.ndarray) -> np.ndarray:
		predicted = self._objective.loss.inverse_link(raw)

		return predicted if raw.shape[1] > 1 else np.hstack([1 - predicted, predicted])

	def _as_objective(self, n_classes: int) -> Objective:
		check_choice("loss", self.loss, ("log_loss", "exponential"))
		if self.loss == "log_loss":
			return BinaryObjective() if n_classes == 2 else MulticlassObjective(n_classes)
		if n_classes > 2:
			raise ValueError(f'loss="exponential" needs 2 classes, got {n_classes}')

		return ExponentialObjective()
