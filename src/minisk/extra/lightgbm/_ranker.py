"""LightGBM ranker."""

from collections.abc import Sequence
from dataclasses import replace
from typing import Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.caller import warn_caller
from minisk._core.class_weights import class_sample_weights
from minisk._ranking.groups import Groups
from minisk.extra.lightgbm._data import (
	CategoricalFeature,
	FeatureName,
	as_groups,
	as_samples,
	as_targets,
	as_weights,
)
from minisk.extra.lightgbm._evaluation import (
	EvalArrays,
	EvalMetric,
	EvaluationSet,
	PerSet,
	evaluation_sets,
	per_set,
)
from minisk.extra.lightgbm._model import LGBMBase
from minisk.extra.lightgbm._parameters import ALIASES


class LGBMRanker(LGBMBase):
	"""LightGBM ranker."""

	def fit(
		self,
		x: ArrayLike,
		y: ArrayLike,
		sample_weight: ArrayLike | None = None,
		init_score: ArrayLike | None = None,
		group: ArrayLike | None = None,
		*,
		eval_names: Sequence[str] | None = None,
		eval_sample_weight: PerSet[ArrayLike | None] = None,
		eval_init_score: PerSet[ArrayLike | None] = None,
		eval_group: PerSet[ArrayLike | None] = None,
		eval_metric: EvalMetric = None,
		eval_at: ArrayLike | None = (1, 2, 3, 4, 5),
		feature_name: FeatureName = "auto",
		categorical_feature: CategoricalFeature = "auto",
		eval_x: EvalArrays = None,
		eval_y: EvalArrays = None,
	) -> Self:
		"""Fit the trees to the order of the samples in each group, given by the group sizes."""
		n_samples = len(as_samples(x, type(self).__name__, fitting=True))
		groups = as_groups(group, n_samples)
		labels = as_targets(y, n_samples)
		weights = as_weights(sample_weight, n_samples)
		if self.class_weight is not None:
			classes, codes = np.unique(labels, return_inverse=True)
			factors = class_sample_weights(self.class_weight, [classes], codes[:, np.newaxis])
			weights = factors if weights is None else weights * factors

		overriding = [name for name in ALIASES["eval_at"] if self.kwargs.get(name) is not None]
		for name in overriding:
			warn_caller(
				f"Found '{name}' in params. Will use it instead of 'eval_at' argument",
				UserWarning,
			)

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
			labels,
			weights,
			classifier=False,
			n_classes=0,
			init_score=init_score,
			feature_name=feature_name,
			categorical_feature=categorical_feature,
			eval_metric=eval_metric,
			eval_sets=_with_groups(eval_sets, eval_group, groups),
			groups=groups,
			eval_at=None if overriding else eval_at,
		)

		return self


def _with_groups(
	sets: list[EvaluationSet], eval_group: PerSet[ArrayLike | None], groups: Groups
) -> list[EvaluationSet]:
	"""Evaluation sets with their groups, which for the training data are its own ``groups``."""
	if not sets:
		return []
	if eval_group is None:
		raise ValueError("eval_group cannot be None if eval_x and eval_y are provided")

	given = per_set("eval_group", eval_group, len(sets))
	if len(eval_group) != len(sets):
		raise ValueError(
			f"Length of eval_group ({len(eval_group)}) not equal to the number of evaluation "
			f"sets ({len(sets)})"
		)

	return [
		replace(data, groups=groups)
		if data.training
		else replace(data, groups=None if sizes is None else as_groups(sizes, len(data.samples)))
		for data, sizes in zip(sets, given, strict=True)
	]
