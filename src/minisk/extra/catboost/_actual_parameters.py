"""Values of all the parameters that a training used, in the form in which they are given."""

from collections.abc import Mapping
from dataclasses import fields
from typing import Any

import numpy as np

from minisk.extra.catboost._ctr_descriptions import CtrRule
from minisk.extra.catboost._descriptions import Description
from minisk.extra.catboost._loss_traits import MULTICLASS
from minisk.extra.catboost._parameters import CatBoostParams

# Parameters with a value for each feature, and the value of those that are left out.
PER_FEATURE = {
	"monotone_constraints": 0.0,
	"feature_weights": 1.0,
	"first_feature_use_penalties": 0.0,
	"per_object_feature_penalties": 0.0,
}
FOR_CATEGORIES = (
	*("one_hot_max_size", "max_ctr_complexity", "simple_ctr", "combinations_ctr"),
	*("per_feature_ctr", "counter_calc_method", "ctr_leaf_count_limit", "store_all_simple_ctr"),
	"ctr_target_border_count",
)
FOR_ORDERS = ("fold_permutation_block", "has_time")
# Parameters that say how to train but nothing of the model, which are never listed.
UNLISTED = ("allow_const_label", "metric_period", "sampling_unit")
# Losses whose hints are not passed on to the metric that stands for them.
WITHOUT_HINTS = ("YetiRank", "YetiRankPairwise", "StochasticFilter")
# Number that stands for no limit.
NO_LIMIT = 2**64 - 1


def actual_parameters(
	params: CatBoostParams,
	measure: Description | None,
	given: Mapping[str, Any],
	categorical: tuple[int, ...],
	classes: np.ndarray | None,
	multipliers: np.ndarray | None,
) -> dict[str, Any]:
	"""Values of the parameters that had an effect, whether they were ``given`` or not."""
	values = {field.name: getattr(params, field.name) for field in fields(params)}
	common, borders = values.pop("common_borders"), values.pop("borders")
	for name, default in PER_FEATURE.items():
		numbers = values.pop(name)
		values[name] = {
			str(feature): numbers[feature].item() for feature in np.flatnonzero(numbers != default)
		}

	values["ignored_features"] = np.flatnonzero(params.ignored_features).tolist()
	loss = params.loss_function
	name = loss.name if isinstance(loss, Description) else None
	if measure is not None and name in WITHOUT_HINTS:
		measure = measure.with_options(hints=None)
	n_borders = len(classes) - 1 if name in MULTICLASS and classes is not None else 1
	for key in ("simple_ctr", "combinations_ctr"):
		values[key] = [_ctr_text(rule, n_borders) for rule in values[key]]
	values["per_feature_ctr"] = [
		f"{feature}:{_ctr_text(rule, n_borders)}"
		for feature, rules in params.per_feature_ctr.items()
		for rule in rules
	]
	values["per_float_feature_quantization"] = [
		f"{feature}:border_count={rule.count},nan_mode={rule.nan_mode},border_type={rule.kind}"
		for feature, rule in enumerate(borders)
		if rule != common and feature not in categorical
	]

	# The classes are listed only if they come from the labels or were named.
	listed = classes is not None and name != "CrossEntropy"
	listed = listed and not {"classes_count", "target_border"} & given.keys()
	custom = given.get("custom_metric")
	values |= {
		"border_count": common.count,
		"feature_border_type": common.kind,
		"nan_mode": common.nan_mode,
		"loss_function": _text(loss),
		"eval_metric": given.get("eval_metric", _text(measure or loss)),
		"custom_metric": [custom] if isinstance(custom, str) else custom,
		"ctr_leaf_count_limit": params.ctr_leaf_count_limit or NO_LIMIT,
		"ctr_target_border_count": given.get("ctr_target_border_count", 1),
		"class_names": classes.tolist() if listed and classes is not None else None,
		"classes_count": given.get("classes_count", 0),
		"class_weights": None if multipliers is None else multipliers.tolist(),
		"auto_class_weights": given.get("auto_class_weights", "None"),
		"target_border": given.get("target_border"),
	}

	unused = _unused(params, has_categories=bool(categorical))

	return {
		name: value
		for name, value in values.items()
		if name not in unused and value is not None and not _is_empty(value)
	}


def _unused(params: CatBoostParams, *, has_categories: bool) -> set[str]:
	"""Parameters that the others leave without an effect."""
	unused = {*UNLISTED} if has_categories else {*UNLISTED, *FOR_CATEGORIES}
	if params.bootstrap_type in ("Bayesian", "No"):
		unused.add("subsample")
	if params.bootstrap_type != "Bayesian":
		unused.add("bagging_temperature")
	if params.bootstrap_type != "MVS":
		unused.add("mvs_reg")
	if params.boosting_type != "Ordered":
		unused |= {"fold_len_multiplier", "approx_on_full_history"}
		unused |= set() if has_categories else {*FOR_ORDERS}
	if params.od_type is None:
		unused |= {"od_wait", "od_pval"}
	if not params.langevin:
		unused |= {"langevin", "diffusion_temperature"}

	return unused


def _is_empty(value: object) -> bool:
	return isinstance(value, list | dict) and not value


def _text(description: Description | object) -> object:
	"""Loss as it is written, or the object that defines it."""
	return str(description) if isinstance(description, Description) else description


def _ctr_text(rule: CtrRule, n_borders: int) -> str:
	"""The ``rule`` as it is written, with ``n_borders`` of the targets where it sets none."""
	parts = [rule.kind, f"CtrBorderCount={rule.n_bins}", "CtrBorderType=Uniform"]
	if rule.kind != "Counter":
		parts.append(f"TargetBorderCount={rule.target_borders or n_borders}")
		parts.append(f"TargetBorderType={rule.target_border_type}")

	return ":".join([*parts, *(f"Prior={prior:g}/1" for prior in rule.priors)])
