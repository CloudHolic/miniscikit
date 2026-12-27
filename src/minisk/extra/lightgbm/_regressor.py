"""LightGBM regressor."""

from collections.abc import Sequence
from typing import Self

from numpy.typing import ArrayLike

from minisk._core.estimator import Regressor
from minisk.extra.lightgbm._data import (
	CategoricalFeature,
	FeatureName,
	as_samples,
	as_targets,
	as_weights,
)
from minisk.extra.lightgbm._evaluation import (
	EvalArrays,
	EvalMetric,
	PerSet,
	evaluation_sets,
)
from minisk.extra.lightgbm._model import LGBMBase


class LGBMRegressor(LGBMBase, Regressor):
	"""LightGBM regressor."""

	def fit(
		self,
		x: ArrayLike,
		y: ArrayLike,
		sample_weight: ArrayLike | None = None,
		init_score: ArrayLike | None = None,
		*,
		eval_names: Sequence[str] | None = None,
		eval_sample_weight: PerSet[ArrayLike | None] = None,
		eval_init_score: PerSet[ArrayLike | None] = None,
		eval_metric: EvalMetric = None,
		feature_name: FeatureName = "auto",
		categorical_feature: CategoricalFeature = "auto",
		eval_x: EvalArrays = None,
		eval_y: EvalArrays = None,
	) -> Self:
		"""Fit the trees to the targets, round after round."""
		if self.class_weight is not None:
			raise ValueError(f"class_weight must be None for regression, got {self.class_weight!r}")

		n_samples = len(as_samples(x, type(self).__name__, fitting=True))
		weights = as_weights(sample_weight, n_samples)
		eval_sets = evaluation_sets(
			eval_x,
			eval_y,
			(x, y, weights, init_score),
			type(self).__name__,
			as_targets,
			names=eval_names,
			weights=eval_sample_weight,
			init_scores=eval_init_score,
		)
		self._fit(
			x,
			as_targets(y, n_samples),
			weights,
			classifier=False,
			n_classes=0,
			init_score=init_score,
			feature_name=feature_name,
			categorical_feature=categorical_feature,
			eval_metric=eval_metric,
			eval_sets=eval_sets,
		)

		return self
