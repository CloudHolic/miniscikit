"""Gradient Boosting Classifier that splits on bins."""

from collections.abc import Iterator, Mapping
from typing import Any, Literal, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.class_weights import class_sample_weights
from minisk._core.estimator import ProbabilityClassifier
from minisk._core.inputs import as_nonnegative_weights
from minisk._core.labels import as_known_codes, as_single_labels
from minisk._core.parameters import check_choice
from minisk._core.random import Seed
from minisk.ensemble._hist_gradient_boosting.constraints import Interactions
from minisk.ensemble._hist_gradient_boosting.data import (
	Samples,
	as_training_matrix,
	as_validation_samples,
)
from minisk.ensemble._hist_gradient_boosting.model import HistGradientBoosting, Scoring
from minisk.ensemble._hist_gradient_boosting.objectives import BinaryObjective, MulticlassObjective


class HistGradientBoostingClassifier(ProbabilityClassifier, HistGradientBoosting):
	"""Gradient Boosting Classifier that splits on bins."""

	_default_scoring = "accuracy"

	def __init__(
		self,
		loss: Literal["log_loss"] = "log_loss",
		*,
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
		class_weight: Mapping[Any, float] | Literal["balanced"] | None = None,
	) -> None:
		self.loss = loss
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
		self.class_weight = class_weight

	def fit(
		self,
		X: ArrayLike,
		y: ArrayLike,
		sample_weight: ArrayLike | None = None,
		*,
		X_val: ArrayLike | None = None,
		y_val: ArrayLike | None = None,
		sample_weight_val: ArrayLike | None = None,
	) -> Self:
		"""Add trees round by round, fitted to the gradients of the loss so far."""
		check_choice("loss", self.loss, ("log_loss",))
		X = as_training_matrix(X)
		classes, codes = as_single_labels(y, len(X))
		weights = None if sample_weight is None else as_nonnegative_weights(sample_weight, len(X))
		if self.class_weight is not None:
			class_weights = class_sample_weights(self.class_weight, [classes], codes[:, np.newaxis])
			weights = class_weights if weights is None else weights * class_weights
		if weights is not None and len(np.unique(codes[weights > 0])) < 2:
			raise ValueError("At least 2 classes must have samples with a positive weight")
		if self._continues() and not np.array_equal(classes, self.classes_):
			raise ValueError(f"warm_start needs the classes of the last fit, {self.classes_}")

		def as_codes(values: ArrayLike, n_samples: int) -> np.ndarray:
			return as_known_codes(values, classes, n_samples).astype(np.float64)

		given = as_validation_samples(X_val, y_val, sample_weight_val, X.shape[1], as_codes)
		n_classes = len(classes)
		objective = BinaryObjective() if n_classes == 2 else MulticlassObjective(n_classes)
		self.classes_ = classes
		self._fit(Samples(X, codes.astype(np.float64), weights), given, objective, stratified=True)

		return self

	def decision_function(self, X: ArrayLike) -> np.ndarray:
		"""Raw score of each class, or of the second class alone if there are 2."""
		return _decisions(self._raw(X))

	def staged_decision_function(self, X: ArrayLike) -> Iterator[np.ndarray]:
		"""Raw scores after each round."""
		for raw in self._staged_raw(X):
			yield _decisions(raw)

	def predict(self, X: ArrayLike) -> np.ndarray:
		"""Most probable class of each sample."""
		return self._predicted(self._raw(X))

	def staged_predict(self, X: ArrayLike) -> Iterator[np.ndarray]:
		"""Most probable classes after each round."""
		for raw in self._staged_raw(X):
			yield self._predicted(raw)

	def predict_proba(self, X: ArrayLike) -> np.ndarray:
		"""Probability of each class."""
		return self._probabilities(self._raw(X))

	def staged_predict_proba(self, X: ArrayLike) -> Iterator[np.ndarray]:
		"""Probabilities of the classes after each round."""
		for raw in self._staged_raw(X):
			yield self._probabilities(raw)

	def _truth(self, y: np.ndarray) -> np.ndarray:
		return self.classes_[y.astype(np.intp)]

	def _predicted(self, raw: np.ndarray) -> np.ndarray:
		return self.classes_[
			raw.argmax(axis=1) if raw.shape[1] > 1 else (raw[:, 0] > 0).astype(np.intp)
		]

	def _probabilities(self, raw: np.ndarray) -> np.ndarray:
		predicted = self._objective.loss.inverse_link(raw)

		return predicted if raw.shape[1] > 1 else np.hstack([1 - predicted, predicted])


def _decisions(raw: np.ndarray) -> np.ndarray:
	return raw[:, 0] if raw.shape[1] == 1 else raw
