"""CatBoost ranker."""

from collections.abc import Iterator, Mapping
from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_integer
from minisk.extra.catboost._data import as_targets, training_data
from minisk.extra.catboost._evaluation import EvalMetric, EvalSets
from minisk.extra.catboost._explanations.explanation import (
	Data,
	ImportanceArguments,
	feature_importance,
)
from minisk.extra.catboost._explanations.importance import EFstrType
from minisk.extra.catboost._explanations.shap import EShapCalcType
from minisk.extra.catboost._group_data import GroupArguments, group_data
from minisk.extra.catboost._labels import Labels, check_single_target
from minisk.extra.catboost._metrics.by_group import ranking_metric_for
from minisk.extra.catboost._model import CatBoostBase
from minisk.extra.catboost._parameters import given_parameters
from minisk.extra.catboost._settings.descriptions import Description, loss_of
from minisk.extra.catboost._settings.feature_settings import PerFeature
from minisk.extra.catboost._settings.loss_traits import LOSSES

USABLE = [
	name for name, traits in LOSSES.items() if not traits.classifies and not traits.multiple_targets
]


class CatBoostRanker(CatBoostBase):
	"""CatBoost ranker."""

	def __init__(
		self,
		iterations: int | None = None,
		learning_rate: float | None = None,
		depth: int | None = None,
		l2_leaf_reg: float | None = None,
		model_size_reg: float | None = None,
		rsm: float | None = None,
		loss_function: str | None = "YetiRank",
		border_count: int | None = None,
		feature_border_type: str | None = None,
		per_float_feature_quantization: str | list[str] | None = None,
		*,
		fold_permutation_block: int | None = None,
		od_pval: float | None = None,
		od_wait: int | None = None,
		od_type: str | None = None,
		nan_mode: str | None = None,
		counter_calc_method: str | None = None,
		leaf_estimation_iterations: int | None = None,
		leaf_estimation_method: str | None = None,
		random_seed: int | None = None,
		use_best_model: bool | None = None,
		best_model_min_trees: int | None = None,
		metric_period: int | None = None,
		ctr_leaf_count_limit: int | None = None,
		store_all_simple_ctr: bool | None = None,
		max_ctr_complexity: int | None = None,
		has_time: bool | None = None,
		allow_const_label: bool | None = None,
		target_border: float | None = None,
		one_hot_max_size: int | None = None,
		random_strength: float | None = None,
		random_score_type: str | None = None,
		ignored_features: list[int] | None = None,
		custom_metric: str | list[str] | None = None,
		eval_metric: EvalMetric | None = None,
		bagging_temperature: float | None = None,
		fold_len_multiplier: float | None = None,
		approx_on_full_history: bool | None = None,
		boosting_type: str | None = None,
		simple_ctr: str | list[str] | None = None,
		combinations_ctr: str | list[str] | None = None,
		per_feature_ctr: list[str] | None = None,
		ctr_target_border_count: int | None = None,
		bootstrap_type: str | None = None,
		subsample: float | None = None,
		mvs_reg: float | None = None,
		sampling_frequency: str | None = None,
		sampling_unit: str | None = None,
		max_depth: int | None = None,
		n_estimators: int | None = None,
		num_boost_round: int | None = None,
		num_trees: int | None = None,
		colsample_bylevel: float | None = None,
		random_state: int | None = None,
		reg_lambda: float | None = None,
		objective: str | None = None,
		eta: float | None = None,
		max_bin: int | None = None,
		early_stopping_rounds: int | None = None,
		cat_features: list[int] | np.ndarray | None = None,
		grow_policy: str | None = None,
		min_data_in_leaf: int | None = None,
		min_child_samples: int | None = None,
		max_leaves: int | None = None,
		num_leaves: int | None = None,
		score_function: str | None = None,
		leaf_estimation_backtracking: str | None = None,
		monotone_constraints: PerFeature | None = None,
		feature_weights: PerFeature | None = None,
		penalties_coefficient: float | None = None,
		first_feature_use_penalties: PerFeature | None = None,
		per_object_feature_penalties: PerFeature | None = None,
		model_shrink_rate: float | None = None,
		model_shrink_mode: str | None = None,
		langevin: bool | None = None,
		diffusion_temperature: float | None = None,
		posterior_sampling: bool | None = None,
		boost_from_average: bool | None = None,
		eval_fraction: float | None = None,
	) -> None:
		self._given = given_parameters(locals())
		self._fitted = None

	def fit(
		self,
		x: ArrayLike,
		y: ArrayLike | None = None,
		group_id: ArrayLike | None = None,
		cat_features: list[int] | np.ndarray | None = None,
		*,
		pairs: ArrayLike | None = None,
		sample_weight: ArrayLike | None = None,
		group_weight: ArrayLike | None = None,
		subgroup_id: ArrayLike | None = None,
		pairs_weight: ArrayLike | None = None,
		baseline: ArrayLike | None = None,
		use_best_model: bool | None = None,
		eval_set: EvalSets | None = None,
		eval_group_id: ArrayLike | None = None,
		metric_period: int | None = None,
		early_stopping_rounds: int | None = None,
	) -> Self:
		"""Fit the trees to the order of the samples in each group."""
		settings = {
			"use_best_model": use_best_model,
			"metric_period": metric_period,
			"early_stopping_rounds": early_stopping_rounds,
		}
		grouping = GroupArguments(
			group_id, group_weight, eval_group_id, pairs, pairs_weight, subgroup_id
		)

		return self._fit(x, y, cat_features, sample_weight, baseline, eval_set, settings, grouping)

	def predict(self, x: ArrayLike, ntree_start: int = 0, ntree_end: int = 0) -> np.ndarray:
		"""Raw scores of the trees in ``[ntree_start, ntree_end)``, by which samples are ranked."""
		return self._predict(x, "RawFormulaVal", ntree_start, ntree_end)

	def staged_predict(
		self, x: ArrayLike, ntree_start: int = 0, ntree_end: int = 0, eval_period: int = 1
	) -> Iterator[np.ndarray]:
		"""Raw scores of the trees from ``ntree_start`` on, after every ``eval_period`` more."""
		return self._staged(x, "RawFormulaVal", ntree_start, ntree_end, eval_period)

	def score(
		self,
		x: ArrayLike,
		y: ArrayLike | None = None,
		group_id: ArrayLike | None = None,
		top: int | None = None,
		gain_type: str | None = None,
		denominator: str | None = None,
		group_weight: ArrayLike | None = None,
	) -> float:
		"""NDCG of the order in which the samples are ranked."""
		if y is None:
			raise ValueError("y must be initialized.")
		if group_id is None:
			raise ValueError(
				"group_id must be initialized. If groups are not expected, pass an array of zeros"
			)

		given = {
			"top": None if top is None else str(as_integer("top", top)),
			"type": gain_type,
			"denominator": denominator,
		}
		metric = ranking_metric_for(Description("NDCG", {}).with_options(**given))
		fitted = self._checked()
		samples, _ = fitted.new_samples(x)
		targets = as_targets(y, len(samples))
		check_single_target(targets)
		grouped = group_data(GroupArguments(group_id, group_weight), len(samples))
		rows = training_data(samples, targets, None, None, None, grouped).targets

		return metric(rows, fitted.model.raw(samples, 0, fitted.n_trees))

	def get_feature_importance(
		self,
		data: Data | None = None,
		importance_type: EFstrType | str = EFstrType.FeatureImportance,
		*,
		group_id: ArrayLike | None = None,
		group_weight: ArrayLike | None = None,
		sample_weight: ArrayLike | None = None,
		baseline: ArrayLike | None = None,
		shap_mode: str = "Auto",
		model_output: str = "Raw",
		interaction_indices: list[int | str] | None = None,
		shap_calc_type: EShapCalcType | str = "Regular",
		reference_data: Data | None = None,
		sage_n_samples: int = 128,
		sage_batch_size: int = 512,
		sage_detect_convergence: bool = True,
	) -> np.ndarray:
		"""Importance of the features, for the whole model or for each of the samples."""
		arguments = ImportanceArguments(
			data=data,
			sample_weight=sample_weight,
			baseline=baseline,
			shap_mode=shap_mode,
			model_output=model_output,
			interaction_indices=interaction_indices,
			shap_calc_type=shap_calc_type,
			reference_data=reference_data,
			sage_n_samples=sage_n_samples,
			sage_batch_size=sage_batch_size,
			sage_detect_convergence=sage_detect_convergence,
			grouping=GroupArguments(group_id, group_weight),
		)

		return feature_importance(self._checked(), importance_type, arguments)

	def _labels(
		self,
		y: ArrayLike,
		n_samples: int,
		weights: np.ndarray | None,
		given: Mapping[str, Any],
	) -> Labels:
		"""Numerical targets with the loss to train."""
		name = given.get("loss_function", "YetiRank")
		loss = loss_of(name)
		if not isinstance(loss, Description) or loss.name not in USABLE:
			raise ValueError(f"Invalid loss_function={name!r}: for ranker use {', '.join(USABLE)}")
		targets = as_targets(y, n_samples)
		check_single_target(targets)

		return Labels(loss, targets, 1, as_targets)
