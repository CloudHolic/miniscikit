"""XGBoost Classifier."""

from collections.abc import Sequence
from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.columns import squeezed
from minisk._core.estimator import ProbabilityClassifier
from minisk.extra.xgboost._data import as_target_columns
from minisk.extra.xgboost._evaluation import EvalSet, paired_eval_sets
from minisk.extra.xgboost._model import XGBBase
from minisk.extra.xgboost._objectives import Objective

SOFTMAX = ("multi:softmax", "multi:softprob")


class XGBClassifier(XGBBase, ProbabilityClassifier):
	"""XGBoost Classifier."""

	n_classes_: int

	def __init__(self, *, objective: Objective = "binary:logistic", **kwargs: Any) -> None:
		super().__init__(objective=objective, **kwargs)

	def fit(
		self,
		x: ArrayLike,
		y: ArrayLike,
		*,
		sample_weight: ArrayLike | None = None,
		base_margin: ArrayLike | None = None,
		eval_set: EvalSet | None = None,
		sample_weight_eval_set: Sequence[ArrayLike | None] | None = None,
		base_margin_eval_set: Sequence[ArrayLike | None] | None = None,
	) -> Self:
		"""Fit the trees to the labels, round after round."""
		samples = np.asarray(x)
		labels = as_target_columns(y, len(samples))
		classes = _classes_of(labels, y)
		eval_sets = paired_eval_sets(eval_set, sample_weight_eval_set, base_margin_eval_set)
		if any(not np.isin(found, classes).all() for _, found, *_ in eval_sets):
			raise ValueError(f"The labels in eval_set must be among the classes in y, {classes}")

		multiclass = len(classes) > 2
		with self._restored_on_error():
			self.classes_, self.n_classes_ = classes, len(classes)
			if multiclass and not callable(self.objective) and self.objective not in SOFTMAX:
				self.objective = "multi:softprob"

			self._fit(
				samples,
				labels,
				kind="multiclass" if multiclass else "binary",
				n_classes=len(classes),
				sample_weight=sample_weight,
				base_margin=base_margin,
				eval_sets=eval_sets,
			)

		return self

	def predict(
		self,
		x: ArrayLike,
		*,
		output_margin: bool = False,
		validate_features: bool = True,
		base_margin: ArrayLike | None = None,
		iteration_range: tuple[int, int] | None = None,
	) -> np.ndarray:
		"""Predicted class of each sample, its labels if several, or raw scores."""
		margins = self._margins(x, base_margin, iteration_range)
		if output_margin:
			return squeezed(margins).astype(np.float32)

		predictions = self._objective.transform(margins)
		if self._multiclass:
			dtype = np.int32 if self.objective == "multi:softmax" else np.int64
			return predictions.argmax(axis=1).astype(dtype)
		if margins.shape[1] > 1:
			return (predictions > 0.5).astype(np.float64)

		return (predictions[:, 0] > 0.5).astype(np.int64)

	def predict_proba(
		self,
		x: ArrayLike,
		validate_features: bool = True,
		base_margin: ArrayLike | None = None,
		iteration_range: tuple[int, int] | None = None,
	) -> np.ndarray:
		"""Probability of each class, or of each label being 1 if there are several, as float32."""
		predictions = self._objective.transform(self._margins(x, base_margin, iteration_range))
		if self._multiclass or predictions.shape[1] > 1:
			return predictions.astype(np.float32)

		return np.column_stack([1 - predictions[:, 0], predictions[:, 0]]).astype(np.float32)

	@property
	def _multiclass(self) -> bool:
		return self.n_classes_ > 2


def _classes_of(labels: np.ndarray, y: ArrayLike) -> np.ndarray:
	"""Classes from 0 up in a column of labels, or 0 and 1 for a column per label in ``y``."""
	if labels.shape[1] > 1:
		if not np.isin(labels, (0, 1)).all():
			raise ValueError("Labels in a 2D array must be 0 or 1, one column per label")

		return np.arange(2)

	classes = np.unique(labels)
	if len(classes) < 2:
		raise ValueError(f"y must have at least 2 classes, got {classes}")

	expected = np.arange(len(classes))
	if not np.array_equal(classes, expected):
		raise ValueError(
			"Invalid classes inferred from unique values of `y`.  "
			f"Expected: {expected}, got {np.unique(np.asarray(y))}"
		)

	return expected
