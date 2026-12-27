"""LightGBM classifier."""

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.class_weights import OutputClassWeight, class_sample_weights
from minisk._core.estimator import ProbabilityClassifier
from minisk.exceptions import NotFittedError
from minisk.extra.lightgbm._data import (
	CategoricalFeature,
	FeatureName,
	as_classes,
	as_known_classes,
	as_samples,
	as_weights,
	squeezed,
)
from minisk.extra.lightgbm._evaluation import (
	EvalArrays,
	EvalMetric,
	PerSet,
	evaluation_sets,
	per_set,
)
from minisk.extra.lightgbm._model import LGBMBase
from minisk.extra.lightgbm._objectives import CustomObjective

RAW_SCORES_WARNING = (
	"Cannot compute class probabilities or labels due to the usage of customized objective "
	"function.\nReturning raw scores instead."
)


class LGBMClassifier(LGBMBase, ProbabilityClassifier):
	"""LightGBM classifier."""

	_classes: np.ndarray

	@property
	def classes_(self) -> np.ndarray:
		"""Sorted classes seen in fitting."""
		if not hasattr(self, "_classes"):
			raise NotFittedError("No classes found. Need to call fit beforehand.")

		return self._classes

	@classes_.setter
	def classes_(self, classes: np.ndarray | list[np.ndarray]) -> None:
		self._classes = np.asarray(classes)

	@property
	def n_classes_(self) -> int:
		"""Number of classes seen in fitting."""
		if not hasattr(self, "_classes"):
			raise NotFittedError("No classes found. Need to call fit beforehand.")

		return len(self._classes)

	def fit(
		self,
		x: ArrayLike,
		y: ArrayLike,
		sample_weight: ArrayLike | None = None,
		init_score: ArrayLike | None = None,
		*,
		eval_names: Sequence[str] | None = None,
		eval_sample_weight: PerSet[ArrayLike | None] = None,
		eval_class_weight: PerSet[OutputClassWeight] = None,
		eval_init_score: PerSet[ArrayLike | None] = None,
		eval_metric: EvalMetric = None,
		feature_name: FeatureName = "auto",
		categorical_feature: CategoricalFeature = "auto",
		eval_x: EvalArrays = None,
		eval_y: EvalArrays = None,
	) -> Self:
		"""Fit the trees to the labels, round after round."""
		n_samples = len(as_samples(x, type(self).__name__, fitting=True))
		classes, codes = as_classes(y, n_samples)
		weights = as_weights(sample_weight, n_samples)
		if self.class_weight is not None:
			weights = _class_weighted(weights, self.class_weight, classes, codes)

		eval_sets = evaluation_sets(
			eval_x,
			eval_y,
			(x, y, weights, init_score),
			type(self).__name__,
			lambda labels, n_labels: as_known_classes(labels, n_labels, classes),
			names=eval_names,
			weights=eval_sample_weight,
			init_scores=eval_init_score,
		)
		class_weights = per_set("eval_class_weight", eval_class_weight, len(eval_sets))
		eval_sets = [
			data
			if data.training or class_weight is None
			else replace(
				data, weights=_class_weighted(data.weights, class_weight, classes, data.labels)
			)
			for data, class_weight in zip(eval_sets, class_weights, strict=True)
		]

		self._fit(
			x,
			codes.astype(np.float64),
			weights,
			classifier=True,
			n_classes=len(classes),
			init_score=init_score,
			feature_name=feature_name,
			categorical_feature=categorical_feature,
			eval_metric=eval_metric,
			eval_sets=eval_sets,
		)
		self.classes_ = classes

		return self

	def predict(
		self,
		x: ArrayLike,
		raw_score: bool = False,
		start_iteration: int = 0,
		num_iteration: int | None = None,
		pred_leaf: bool = False,
		pred_contrib: bool = False,
		validate_features: bool = False,
		**kwargs: Any,
	) -> np.ndarray:
		"""Predicted class of each sample, or raw scores, leaves or contributions."""
		found, kind = self._predicted(
			x,
			start_iteration,
			num_iteration,
			pred_leaf=pred_leaf,
			pred_contrib=pred_contrib,
			kwargs=kwargs,
		)
		if kind != "raw":
			return found
		if raw_score or self._raw_only():
			return squeezed(found)

		return self.classes_[self._probabilities(found).argmax(axis=1)]

	def predict_proba(
		self,
		x: ArrayLike,
		raw_score: bool = False,
		start_iteration: int = 0,
		num_iteration: int | None = None,
		pred_leaf: bool = False,
		pred_contrib: bool = False,
		validate_features: bool = False,
		**kwargs: Any,
	) -> np.ndarray:
		"""Probability of each class, or raw scores, leaves or contributions."""
		found, kind = self._predicted(
			x,
			start_iteration,
			num_iteration,
			pred_leaf=pred_leaf,
			pred_contrib=pred_contrib,
			kwargs=kwargs,
		)
		if kind != "raw":
			return found
		if raw_score or self._raw_only():
			return squeezed(found)

		return self._probabilities(found)

	def decision_function(
		self,
		x: ArrayLike,
		*,
		start_iteration: int = 0,
		num_iteration: int | None = None,
		validate_features: bool = False,
		**kwargs: Any,
	) -> np.ndarray:
		"""Raw score of each sample, one column per class if there are more than two."""
		found, _ = self._predicted(
			x, start_iteration, num_iteration, pred_leaf=False, pred_contrib=False, kwargs=kwargs
		)

		return squeezed(found)

	def _probabilities(self, raw: np.ndarray) -> np.ndarray:
		predictions = self._objective.transform(raw)
		if predictions.shape[1] > 1:
			return predictions

		return np.column_stack([1 - predictions[:, 0], predictions[:, 0]])

	def _raw_only(self) -> bool:
		if not isinstance(self._objective, CustomObjective):
			return False

		warnings.warn(RAW_SCORES_WARNING, UserWarning, stacklevel=3)

		return True


def _class_weighted(
	weights: np.ndarray | None,
	class_weight: OutputClassWeight,
	classes: np.ndarray,
	codes: np.ndarray,
) -> np.ndarray:
	"""Sample ``weights`` multiplied by the weights of the classes."""
	if isinstance(class_weight, Mapping):
		unknown = [label for label in class_weight if label not in classes.tolist()]
		if unknown:
			raise ValueError(f"class_weight has labels that are not classes: {unknown!r}")

	class_weights = class_sample_weights(class_weight, [classes], codes[:, np.newaxis])

	return class_weights if weights is None else class_weights * weights
