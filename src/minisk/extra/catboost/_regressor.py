"""CatBoost regressor."""

from collections.abc import Iterator, Mapping
from functools import partial
from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.parameters import check_same_shape
from minisk.extra.catboost._custom import MultiTargetCustomObjective
from minisk.extra.catboost._data import as_targets
from minisk.extra.catboost._evaluation import EvalMetric, EvalSets
from minisk.extra.catboost._labels import Labels, check_single_target
from minisk.extra.catboost._model import CatBoostBase
from minisk.extra.catboost._parameters import given_parameters
from minisk.extra.catboost._settings.descriptions import Description, Loss, loss_of
from minisk.extra.catboost._settings.feature_settings import PerFeature
from minisk.extra.catboost._settings.loss_traits import LOSSES

# Types of the predictions that are the targets themselves, where the raw scores are not.
AUTOMATIC = {
	"Poisson": "Exponent",
	"Tweedie": "Exponent",
	"RMSEWithUncertainty": "RMSEWithUncertainty",
}

USABLE = [name for name, traits in LOSSES.items() if not traits.classifies and not traits.ranks]


class CatBoostRegressor(CatBoostBase):
	"""CatBoost regressor."""

	def __init__(
		self,
		iterations: int | None = None,
		learning_rate: float | None = None,
		depth: int | None = None,
		l2_leaf_reg: float | None = None,
		model_size_reg: float | None = None,
		rsm: float | None = None,
		loss_function: Loss | None = "RMSE",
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
		max_depth: int | None = None,
		n_estimators: int | None = None,
		num_boost_round: int | None = None,
		num_trees: int | None = None,
		colsample_bylevel: float | None = None,
		random_state: int | None = None,
		reg_lambda: float | None = None,
		objective: Loss | None = None,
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
		cat_features: list[int] | np.ndarray | None = None,
		*,
		sample_weight: ArrayLike | None = None,
		baseline: ArrayLike | None = None,
		use_best_model: bool | None = None,
		eval_set: EvalSets | None = None,
		metric_period: int | None = None,
		early_stopping_rounds: int | None = None,
	) -> Self:
		"""Fit the trees to the targets of the samples."""
		settings = {
			"use_best_model": use_best_model,
			"metric_period": metric_period,
			"early_stopping_rounds": early_stopping_rounds,
		}

		return self._fit(x, y, cat_features, sample_weight, baseline, eval_set, settings)

	def predict(
		self,
		data: ArrayLike,
		prediction_type: str | None = None,
		ntree_start: int = 0,
		ntree_end: int = 0,
	) -> np.ndarray:
		"""Predictions of the trees in ``[ntree_start, ntree_end)``, by default of the targets."""
		if prediction_type is None:
			prediction_type = AUTOMATIC.get(self._checked().loss_name or "", "RawFormulaVal")

		return self._predict(data, prediction_type, ntree_start, ntree_end)

	def staged_predict(
		self,
		data: ArrayLike,
		prediction_type: str = "RawFormulaVal",
		ntree_start: int = 0,
		ntree_end: int = 0,
		eval_period: int = 1,
	) -> Iterator[np.ndarray]:
		"""Predictions of the trees from ``ntree_start`` on, after every ``eval_period`` more."""
		return self._staged(data, prediction_type, ntree_start, ntree_end, eval_period)

	def score(self, x: ArrayLike, y: ArrayLike) -> float:
		"""Coefficient of determination of all the targets taken together."""
		predicted = self.predict(x)
		truth = as_targets(y, len(predicted))
		if self._checked().loss_name == "RMSEWithUncertainty":
			predicted = predicted[:, 0]
		predicted = predicted.reshape(len(truth), -1)
		check_same_shape(truth, predicted)

		total = ((truth - truth.mean(axis=0)) ** 2).sum()

		return float(1 - ((truth - predicted) ** 2).sum() / total)

	def _labels(
		self,
		y: ArrayLike,
		n_samples: int,
		weights: np.ndarray | None,
		given: Mapping[str, Any],
	) -> Labels:
		"""Numerical targets with the loss to train."""
		name = given.get("loss_function", "RMSE")
		loss = loss_of(name)

		if not isinstance(loss, Description):
			convert = as_targets
			several = isinstance(loss, MultiTargetCustomObjective)
		else:
			if loss.name not in USABLE:
				raise ValueError(
					f"Invalid loss_function={name!r}: for regressor use "
					f"{', '.join(USABLE)} or a custom objective object"
				)

			missing = loss.name == "MultiRMSEWithMissingValues"
			convert = partial(as_targets, allow_nan=missing)
			several = LOSSES[loss.name].multiple_targets

		targets = convert(y, n_samples)
		if not several:
			check_single_target(targets)

		return Labels(loss, targets, targets.shape[1], convert)
