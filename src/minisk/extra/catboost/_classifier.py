"""CatBoost classifier."""

from collections.abc import Iterator, Mapping
from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_real
from minisk._core.scores import matches
from minisk.extra.catboost._data import as_target_array
from minisk.extra.catboost._descriptions import Description, Loss, loss_of, parse
from minisk.extra.catboost._evaluation import EvalMetric, EvalSets
from minisk.extra.catboost._feature_settings import PerFeature
from minisk.extra.catboost._labels import Labels, class_multipliers, find_classes
from minisk.extra.catboost._loss_traits import LOSSES, MULTICLASS
from minisk.extra.catboost._model import CatBoostBase
from minisk.extra.catboost._parameters import given_parameters


class CatBoostClassifier(CatBoostBase):
	"""CatBoost classifier."""

	def __init__(
		self,
		iterations: int | None = None,
		learning_rate: float | None = None,
		depth: int | None = None,
		l2_leaf_reg: float | None = None,
		model_size_reg: float | None = None,
		rsm: float | None = None,
		loss_function: Loss | None = None,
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
		classes_count: int | None = None,
		class_weights: list[float] | dict[Any, float] | None = None,
		auto_class_weights: str | None = None,
		class_names: list[Any] | np.ndarray | None = None,
		one_hot_max_size: int | None = None,
		random_strength: float | None = None,
		random_score_type: str | None = None,
		ignored_features: list[int] | None = None,
		custom_loss: str | list[str] | None = None,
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
		scale_pos_weight: float | None = None,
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
		"""Fit the trees to the classes of the samples."""
		settings = {
			"use_best_model": use_best_model,
			"metric_period": metric_period,
			"early_stopping_rounds": early_stopping_rounds,
		}

		return self._fit(x, y, cat_features, sample_weight, baseline, eval_set, settings)

	def predict(
		self,
		data: ArrayLike,
		prediction_type: str = "Class",
		ntree_start: int = 0,
		ntree_end: int = 0,
	) -> np.ndarray:
		"""Predictions of the trees in ``[ntree_start, ntree_end)``, by default the classes."""
		return self._predict(data, prediction_type, ntree_start, ntree_end)

	def predict_proba(self, x: ArrayLike, ntree_start: int = 0, ntree_end: int = 0) -> np.ndarray:
		"""Probability of each class."""
		return self._predict(x, "Probability", ntree_start, ntree_end)

	def predict_log_proba(
		self, data: ArrayLike, ntree_start: int = 0, ntree_end: int = 0
	) -> np.ndarray:
		"""Logarithm of the probability of each class."""
		return self._predict(data, "LogProbability", ntree_start, ntree_end)

	def staged_predict(
		self,
		data: ArrayLike,
		prediction_type: str = "Class",
		ntree_start: int = 0,
		ntree_end: int = 0,
		eval_period: int = 1,
	) -> Iterator[np.ndarray]:
		"""Predictions of the trees from ``ntree_start`` on, after every ``eval_period`` more."""
		return self._staged(data, prediction_type, ntree_start, ntree_end, eval_period)

	def staged_predict_proba(
		self, data: ArrayLike, ntree_start: int = 0, ntree_end: int = 0, eval_period: int = 1
	) -> Iterator[np.ndarray]:
		"""Probability of each class after every ``eval_period`` more trees."""
		return self._staged(data, "Probability", ntree_start, ntree_end, eval_period)

	def staged_predict_log_proba(
		self, data: ArrayLike, ntree_start: int = 0, ntree_end: int = 0, eval_period: int = 1
	) -> Iterator[np.ndarray]:
		"""Logarithm of the probability of each class after every ``eval_period`` more trees."""
		return self._staged(data, "LogProbability", ntree_start, ntree_end, eval_period)

	def get_probability_threshold(self) -> float:
		"""Probability above which the second class or a label is predicted."""
		self._checked()

		return self._threshold

	def set_probability_threshold(
		self, binclass_probability_threshold: float | None = None
	) -> None:
		"""Set the probability above which the second class or a label is predicted."""
		self._checked()
		given = binclass_probability_threshold
		threshold = 0.5 if given is None else as_real("binclass_probability_threshold", given)
		if not 0 <= threshold <= 1:
			raise ValueError(
				f"binclass_probability_threshold must be in the range [0, 1], got {threshold}"
			)

		self._threshold = threshold

	def score(self, x: ArrayLike, y: ArrayLike) -> float:
		"""Fraction of the samples whose labels are all predicted correctly."""
		predicted = self.predict(x)
		truth = as_target_array(y, len(predicted))

		return float(matches(truth, predicted.reshape(len(truth), -1)).mean())

	def _labels(
		self,
		y: ArrayLike,
		n_samples: int,
		weights: np.ndarray | None,
		given: Mapping[str, Any],
	) -> Labels:
		"""Classes as codes with the loss to train."""
		loss = None if given.get("loss_function") is None else loss_of(given["loss_function"])
		name = loss.name if isinstance(loss, Description) else None
		if name is not None and not (name in LOSSES and LOSSES[name].classifies):
			raise ValueError(
				f"Invalid loss_function={given['loss_function']!r}: for classifier use Logloss, "
				"CrossEntropy, Focal, MultiClass, MultiClassOneVsAll, MultiLogloss, "
				"MultiCrossEntropy or a custom objective object"
			)

		found = find_classes(y, n_samples, name, given)
		codes, classes = found.codes(y, n_samples), found.values
		if loss is None:
			loss = Description("Logloss" if len(classes) == 2 else "MultiClass", {})
			name = loss.name

		return Labels(
			loss,
			codes,
			_n_outputs(name, codes, len(classes), given.get("eval_metric")),
			found.codes,
			classes,
			class_multipliers(given, name, classes, codes, weights),
		)


def _n_outputs(name: str | None, codes: np.ndarray, n_classes: int, metric: object) -> int:
	"""Number of raw scores, which only the metric tells for a loss defined by the user."""
	by_class = name in MULTICLASS
	if name is None:
		by_class = n_classes > 2 or (isinstance(metric, str) and parse(metric).name in MULTICLASS)

	return n_classes if by_class else codes.shape[1]
