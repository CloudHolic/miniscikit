"""Values of the parameters, with their defaults, aliases and checks."""

import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from minisk._core.parameters import check_choice

# Every name of each parameter, the earlier winning when several are given.
ALIASES = {
	"boosting": ("boosting", "boost", "boosting_type"),
	"data_sample_strategy": ("data_sample_strategy",),
	"learning_rate": ("learning_rate", "eta", "shrinkage_rate"),
	"num_leaves": ("num_leaves", "max_leaf", "num_leaf", "max_leaves", "max_leaf_nodes"),
	"seed": ("seed", "random_seed", "random_state"),
	"max_depth": ("max_depth",),
	"min_data_in_leaf": (
		"min_data_in_leaf",
		"min_data",
		"min_samples_leaf",
		"min_child_samples",
		"min_data_per_leaf",
	),
	"min_sum_hessian_in_leaf": (
		"min_sum_hessian_in_leaf",
		"min_hessian",
		"min_sum_hessian",
		"min_child_weight",
		"min_sum_hessian_per_leaf",
	),
	"bagging_fraction": ("bagging_fraction", "bagging", "sub_row", "subsample"),
	"pos_bagging_fraction": (
		"pos_bagging_fraction",
		"pos_bagging",
		"pos_sub_row",
		"pos_subsample",
	),
	"neg_bagging_fraction": (
		"neg_bagging_fraction",
		"neg_bagging",
		"neg_sub_row",
		"neg_subsample",
	),
	"bagging_freq": ("bagging_freq", "subsample_freq"),
	"bagging_seed": ("bagging_seed", "bagging_fraction_seed"),
	"feature_fraction": ("feature_fraction", "sub_feature", "colsample_bytree"),
	"feature_fraction_bynode": (
		"feature_fraction_bynode",
		"colsample_bynode",
		"sub_feature_bynode",
	),
	"feature_fraction_seed": ("feature_fraction_seed",),
	"extra_trees": ("extra_trees", "extra_tree"),
	"extra_seed": ("extra_seed",),
	"early_stopping_round": (
		"early_stopping_round",
		"early_stopping",
		"n_iter_no_change",
		"early_stopping_rounds",
	),
	"early_stopping_min_delta": ("early_stopping_min_delta",),
	"first_metric_only": ("first_metric_only",),
	"max_delta_step": ("max_delta_step", "max_leaf_output", "max_tree_output"),
	"lambda_l1": ("lambda_l1", "reg_alpha", "l1_regularization"),
	"lambda_l2": ("lambda_l2", "lambda", "reg_lambda", "l2_regularization"),
	"linear_lambda": ("linear_lambda",),
	"min_gain_to_split": ("min_gain_to_split", "min_split_gain"),
	"drop_rate": ("drop_rate", "rate_drop"),
	"max_drop": ("max_drop",),
	"skip_drop": ("skip_drop",),
	"xgboost_dart_mode": ("xgboost_dart_mode",),
	"uniform_drop": ("uniform_drop",),
	"drop_seed": ("drop_seed",),
	"top_rate": ("top_rate",),
	"other_rate": ("other_rate",),
	"min_data_per_group": ("min_data_per_group",),
	"max_cat_threshold": ("max_cat_threshold",),
	"cat_l2": ("cat_l2",),
	"cat_smooth": ("cat_smooth",),
	"max_cat_to_onehot": ("max_cat_to_onehot",),
	"monotone_constraints": (
		"monotone_constraints",
		"mc",
		"monotonic_cst",
		"monotone_constraint",
	),
	"monotone_constraints_method": (
		"monotone_constraints_method",
		"mc_method",
		"monotone_constraining_method",
	),
	"monotone_penalty": (
		"monotone_penalty",
		"mc_penalty",
		"ms_penalty",
		"monotone_splits_penalty",
	),
	"feature_contri": ("feature_contri", "fc", "fp", "feature_contrib", "feature_penalty"),
	"cegb_tradeoff": ("cegb_tradeoff",),
	"cegb_penalty_split": ("cegb_penalty_split",),
	"cegb_penalty_feature_lazy": ("cegb_penalty_feature_lazy",),
	"cegb_penalty_feature_coupled": ("cegb_penalty_feature_coupled",),
	"path_smooth": ("path_smooth",),
	"interaction_constraints": ("interaction_constraints",),
	"use_quantized_grad": ("use_quantized_grad",),
	"num_grad_quant_bins": ("num_grad_quant_bins",),
	"quant_train_renew_leaf": ("quant_train_renew_leaf",),
	"stochastic_rounding": ("stochastic_rounding",),
	"linear_tree": ("linear_tree", "linear_trees"),
	"max_bin": ("max_bin", "max_bins"),
	"max_bin_by_feature": ("max_bin_by_feature",),
	"min_data_in_bin": ("min_data_in_bin",),
	"bin_construct_sample_cnt": ("bin_construct_sample_cnt", "subsample_for_bin"),
	"data_random_seed": ("data_random_seed", "data_seed"),
	"is_enable_sparse": ("is_enable_sparse", "is_sparse", "enable_sparse", "sparse"),
	"enable_bundle": ("enable_bundle", "is_enable_bundle", "bundle"),
	"use_missing": ("use_missing",),
	"zero_as_missing": ("zero_as_missing",),
	"feature_pre_filter": ("feature_pre_filter",),
	"categorical_feature": (
		"categorical_feature",
		"cat_column",
		"cat_feature",
		"categorical_column",
		"categorical_features",
	),
	"pred_early_stop": ("pred_early_stop",),
	"pred_early_stop_freq": ("pred_early_stop_freq",),
	"pred_early_stop_margin": ("pred_early_stop_margin",),
	"predict_disable_shape_check": ("predict_disable_shape_check",),
	"num_class": ("num_class", "num_classes"),
	"is_unbalance": ("is_unbalance", "unbalance", "unbalanced_sets"),
	"scale_pos_weight": ("scale_pos_weight",),
	"sigmoid": ("sigmoid",),
	"boost_from_average": ("boost_from_average",),
	"reg_sqrt": ("reg_sqrt",),
	"alpha": ("alpha",),
	"fair_c": ("fair_c",),
	"poisson_max_delta_step": ("poisson_max_delta_step",),
	"tweedie_variance_power": ("tweedie_variance_power",),
	"metric": ("metric", "metrics", "metric_types"),
	"multi_error_top_k": ("multi_error_top_k",),
	"auc_mu_weights": ("auc_mu_weights",),
}
ITERATIONS = (
	"num_iterations",
	"n_iter",
	"nrounds",
	"max_iter",
	"num_tree",
	"num_round",
	"num_trees",
	"num_rounds",
	"num_iteration",
	"num_boost_round",
)
OBJECTIVES = ("application", "objective_type", "loss", "app")
KNOWN = {*(name for names in ALIASES.values() for name in names), *ITERATIONS, *OBJECTIVES}
BOOSTING = {"gbdt": "gbdt", "gbrt": "gbdt", "dart": "dart", "rf": "rf", "random_forest": "rf"}
DEFAULT_SEEDS = {"bagging": 3, "feature_fraction": 2, "data_random": 1, "drop": 4, "extra": 6}
QUANTIZATION_SEED = 7
MAX_SEED = 2**31
MAX_LEAVES = 131072


@dataclass(frozen=True)
class Seeds:
	"""Seeds of the separate streams of random numbers."""

	bagging: int
	feature_fraction: int
	data_random: int
	drop: int
	extra: int
	quantization: int


@dataclass(frozen=True)
class LGBMParams:
	"""Values that the training uses, with every default and alias resolved."""

	boosting: str
	goss: bool
	num_iterations: int
	learning_rate: float
	num_leaves: int
	max_depth: int
	min_data_in_leaf: int
	min_sum_hessian_in_leaf: float
	bagging_fraction: float
	pos_bagging_fraction: float
	neg_bagging_fraction: float
	bagging_freq: int
	feature_fraction: float
	feature_fraction_bynode: float
	extra_trees: bool
	early_stopping_round: int
	early_stopping_min_delta: float
	first_metric_only: bool
	max_delta_step: float
	lambda_l1: float
	lambda_l2: float
	linear_lambda: float
	min_gain_to_split: float
	drop_rate: float
	max_drop: int
	skip_drop: float
	xgboost_dart_mode: bool
	uniform_drop: bool
	top_rate: float
	other_rate: float
	min_data_per_group: int
	max_cat_threshold: int
	cat_l2: float
	cat_smooth: float
	max_cat_to_onehot: int
	monotone_constraints: object
	monotone_constraints_method: str
	monotone_penalty: float
	feature_contri: object
	cegb_tradeoff: float
	cegb_penalty_split: float
	cegb_penalty_feature_lazy: object
	cegb_penalty_feature_coupled: object
	path_smooth: float
	interaction_constraints: object
	use_quantized_grad: bool
	num_grad_quant_bins: int
	quant_train_renew_leaf: bool
	stochastic_rounding: bool
	linear_tree: bool
	max_bin: int
	max_bin_by_feature: object
	min_data_in_bin: int
	bin_construct_sample_cnt: int
	use_missing: bool
	zero_as_missing: bool
	feature_pre_filter: bool
	categorical_feature: object
	num_class: int
	is_unbalance: bool
	scale_pos_weight: float | None
	sigmoid: float
	boost_from_average: bool
	reg_sqrt: bool
	alpha: float
	fair_c: float
	poisson_max_delta_step: float
	tweedie_variance_power: float
	metric: object
	multi_error_top_k: int
	auc_mu_weights: object
	seeds: Seeds

	@property
	def bagging(self) -> bool:
		"""Whether the rows of each round are drawn at random."""
		balanced = self.pos_bagging_fraction < 1 or self.neg_bagging_fraction < 1

		return self.bagging_freq > 0 and (self.bagging_fraction < 1 or balanced)

	@property
	def leaf_samples(self) -> int:
		"""Fewest samples in a leaf, at least 2 when the paths are smoothed."""
		return max(self.min_data_in_leaf, 2) if self.path_smooth > 0 else self.min_data_in_leaf


@dataclass(frozen=True)
class PredictionOptions:
	"""Early stop of the predictions of each sample once its margin is large enough."""

	early_stop: bool
	frequency: int
	margin: float


def resolve(values: Mapping[str, Any], kwargs: Mapping[str, Any]) -> LGBMParams:
	"""Checked values of the constructor parameters ``values`` and the extra ``kwargs``."""
	warn_unknown(kwargs)
	given = {name: value for name, value in values.items() if value is not None}
	given |= {name: value for name, value in kwargs.items() if value is not None}

	def get(name: str, default: Any) -> Any:
		return next((given[alias] for alias in ALIASES[name] if alias in given), default)

	boosting = get("boosting", "gbdt")
	if boosting == "goss" or boosting not in BOOSTING:
		raise ValueError(f"Unknown boosting type {boosting}")

	strategy = get("data_sample_strategy", "bagging")
	if strategy not in ("bagging", "goss"):
		raise ValueError(f"Unknown sample strategy {strategy}")

	method = get("monotone_constraints_method", "basic")
	check_choice("monotone_constraints_method", method, ("basic", "intermediate", "advanced"))
	scale_pos_weight = get("scale_pos_weight", None)

	params = LGBMParams(
		boosting=BOOSTING[boosting],
		goss=strategy == "goss",
		num_iterations=_iterations(values["n_estimators"], given),
		learning_rate=_real("learning_rate", get("learning_rate", 0.1), low=0, open_low=True),
		num_leaves=_integer("num_leaves", get("num_leaves", 31), low=2, high=MAX_LEAVES),
		max_depth=_integer("max_depth", get("max_depth", -1)),
		min_data_in_leaf=_integer("min_data_in_leaf", get("min_data_in_leaf", 20), low=0),
		min_sum_hessian_in_leaf=_real(
			"min_sum_hessian_in_leaf", get("min_sum_hessian_in_leaf", 1e-3), low=0
		),
		bagging_fraction=_fraction("bagging_fraction", get("bagging_fraction", 1.0)),
		pos_bagging_fraction=_fraction("pos_bagging_fraction", get("pos_bagging_fraction", 1.0)),
		neg_bagging_fraction=_fraction("neg_bagging_fraction", get("neg_bagging_fraction", 1.0)),
		bagging_freq=_integer("bagging_freq", get("bagging_freq", 0)),
		feature_fraction=_fraction("feature_fraction", get("feature_fraction", 1.0)),
		feature_fraction_bynode=_fraction(
			"feature_fraction_bynode", get("feature_fraction_bynode", 1.0)
		),
		extra_trees=_flag("extra_trees", get("extra_trees", False)),
		early_stopping_round=_integer("early_stopping_round", get("early_stopping_round", 0)),
		early_stopping_min_delta=_real(
			"early_stopping_min_delta", get("early_stopping_min_delta", 0.0), low=0
		),
		first_metric_only=_flag("first_metric_only", get("first_metric_only", False)),
		max_delta_step=_real("max_delta_step", get("max_delta_step", 0.0)),
		lambda_l1=_real("lambda_l1", get("lambda_l1", 0.0), low=0),
		lambda_l2=_real("lambda_l2", get("lambda_l2", 0.0), low=0),
		linear_lambda=_real("linear_lambda", get("linear_lambda", 0.0), low=0),
		min_gain_to_split=_real("min_gain_to_split", get("min_gain_to_split", 0.0), low=0),
		drop_rate=_real("drop_rate", get("drop_rate", 0.1), low=0, high=1),
		max_drop=_integer("max_drop", get("max_drop", 50)),
		skip_drop=_real("skip_drop", get("skip_drop", 0.5), low=0, high=1),
		xgboost_dart_mode=_flag("xgboost_dart_mode", get("xgboost_dart_mode", False)),
		uniform_drop=_flag("uniform_drop", get("uniform_drop", False)),
		top_rate=_real("top_rate", get("top_rate", 0.2), low=0, high=1),
		other_rate=_real("other_rate", get("other_rate", 0.1), low=0, high=1),
		min_data_per_group=_integer("min_data_per_group", get("min_data_per_group", 100), low=1),
		max_cat_threshold=_integer("max_cat_threshold", get("max_cat_threshold", 32), low=1),
		cat_l2=_real("cat_l2", get("cat_l2", 10.0), low=0),
		cat_smooth=_real("cat_smooth", get("cat_smooth", 10.0), low=0),
		max_cat_to_onehot=_integer("max_cat_to_onehot", get("max_cat_to_onehot", 4), low=1),
		monotone_constraints=get("monotone_constraints", None),
		monotone_constraints_method=str(method),
		monotone_penalty=_real("monotone_penalty", get("monotone_penalty", 0.0), low=0),
		feature_contri=get("feature_contri", None),
		cegb_tradeoff=_real("cegb_tradeoff", get("cegb_tradeoff", 1.0), low=0),
		cegb_penalty_split=_real("cegb_penalty_split", get("cegb_penalty_split", 0.0), low=0),
		cegb_penalty_feature_lazy=get("cegb_penalty_feature_lazy", None),
		cegb_penalty_feature_coupled=get("cegb_penalty_feature_coupled", None),
		path_smooth=_real("path_smooth", get("path_smooth", 0.0), low=0),
		interaction_constraints=get("interaction_constraints", None),
		use_quantized_grad=_flag("use_quantized_grad", get("use_quantized_grad", False)),
		num_grad_quant_bins=_integer("num_grad_quant_bins", get("num_grad_quant_bins", 4), low=1),
		quant_train_renew_leaf=_flag(
			"quant_train_renew_leaf", get("quant_train_renew_leaf", False)
		),
		stochastic_rounding=_flag("stochastic_rounding", get("stochastic_rounding", True)),
		linear_tree=_flag("linear_tree", get("linear_tree", False)),
		max_bin=_integer("max_bin", get("max_bin", 255), low=2),
		max_bin_by_feature=get("max_bin_by_feature", None),
		min_data_in_bin=_integer("min_data_in_bin", get("min_data_in_bin", 3), low=1),
		bin_construct_sample_cnt=_integer(
			"bin_construct_sample_cnt", get("bin_construct_sample_cnt", 200000), low=1
		),
		use_missing=_flag("use_missing", get("use_missing", True)),
		zero_as_missing=_flag("zero_as_missing", get("zero_as_missing", False)),
		feature_pre_filter=_flag("feature_pre_filter", get("feature_pre_filter", True)),
		categorical_feature=get("categorical_feature", None),
		num_class=_integer("num_class", get("num_class", 1), low=1),
		is_unbalance=_flag("is_unbalance", get("is_unbalance", False)),
		scale_pos_weight=None
		if scale_pos_weight is None
		else _real("scale_pos_weight", scale_pos_weight, low=0, open_low=True),
		sigmoid=_real("sigmoid", get("sigmoid", 1.0), low=0, open_low=True),
		boost_from_average=_flag("boost_from_average", get("boost_from_average", True)),
		reg_sqrt=_flag("reg_sqrt", get("reg_sqrt", False)),
		alpha=_real("alpha", get("alpha", 0.9), low=0, open_low=True),
		fair_c=_real("fair_c", get("fair_c", 1.0), low=0, open_low=True),
		poisson_max_delta_step=_real(
			"poisson_max_delta_step", get("poisson_max_delta_step", 0.7), low=0, open_low=True
		),
		tweedie_variance_power=_real(
			"tweedie_variance_power",
			get("tweedie_variance_power", 1.5),
			low=1,
			high=2,
			open_high=True,
		),
		metric=get("metric", None),
		multi_error_top_k=_integer("multi_error_top_k", get("multi_error_top_k", 1), low=1),
		auc_mu_weights=get("auc_mu_weights", None),
		seeds=_seeds(get("seed", None), given),
	)
	for name in ("is_enable_sparse", "enable_bundle"):
		_flag(name, get(name, True))

	_check_combinations(params)

	return params


def prediction_options(kwargs: Mapping[str, Any]) -> PredictionOptions:
	"""Checked options of the early stop in prediction."""
	given = {name: value for name, value in kwargs.items() if value is not None}

	def get(name: str, default: Any) -> Any:
		return next((given[alias] for alias in ALIASES[name] if alias in given), default)

	return PredictionOptions(
		_flag("pred_early_stop", get("pred_early_stop", False)),
		_integer("pred_early_stop_freq", get("pred_early_stop_freq", 10), low=1),
		_real("pred_early_stop_margin", get("pred_early_stop_margin", 10.0)),
	)


def warn_unknown(kwargs: Mapping[str, Any]) -> None:
	"""Warn about each parameter that has no effect because its name is not known."""
	for name, value in kwargs.items():
		if name not in KNOWN and value is not None:
			warnings.warn(f"Unknown parameter: {name}", UserWarning, stacklevel=4)


def objective_aliases(kwargs: Mapping[str, Any]) -> list[str]:
	"""Aliases of ``objective`` among ``kwargs``, the winning one first."""
	return [name for name in OBJECTIVES if kwargs.get(name) is not None]


def _iterations(n_estimators: object, given: Mapping[str, Any]) -> int:
	found = {name: given[name] for name in ITERATIONS if name in given}
	value = next(iter(found.values()), n_estimators)
	number = _integer("num_iterations", value)
	if any(other != value for other in found.values()):
		listed = ", ".join(f"{name}={found[name]}" for name in sorted(found))
		warnings.warn(
			f"Found conflicting values for num_iterations provided via 'params': {listed}. "
			f"LightGBM will perform up to {number} boosting rounds. To be confident in the maximum "
			"number of boosting rounds LightGBM will perform and to suppress this warning, modify "
			"'params' so that only one of those is present.",
			UserWarning,
			stacklevel=5,
		)
	if number <= 0:
		raise ValueError(f"Number of boosting rounds must be greater than 0. Got {number}.")

	return number


def _check_combinations(params: LGBMParams) -> None:
	if params.goss and params.bagging_freq > 0 and params.bagging_fraction < 1:
		raise ValueError("Cannot use bagging in GOSS")
	if params.top_rate + params.other_rate > 1:
		raise ValueError(
			f"top_rate + other_rate must be at most 1, got {params.top_rate} + {params.other_rate}"
		)

	if params.linear_tree and params.zero_as_missing:
		raise ValueError("zero_as_missing must be false when fitting linear trees.")

	feature_sampled = params.feature_fraction < 1
	row_sampled = params.bagging_freq > 0 and params.bagging_fraction < 1
	if params.boosting == "rf" and not (params.goss or row_sampled or feature_sampled):
		raise ValueError(
			'boosting="rf" needs bagging_freq > 0 with bagging_fraction < 1, '
			"or feature_fraction < 1"
		)


def _seeds(seed: object, given: Mapping[str, Any]) -> Seeds:
	if seed is None:
		derived = [*DEFAULT_SEEDS.values(), QUANTIZATION_SEED]
	else:
		if isinstance(seed, np.random.RandomState):
			seed = int(seed.randint(MAX_SEED))
		elif isinstance(seed, np.random.Generator):
			seed = int(seed.integers(MAX_SEED))
		number = _integer("seed", seed)
		derived = np.random.default_rng(number % 2**64).integers(MAX_SEED, size=6).tolist()

	names = (
		"bagging_seed",
		"feature_fraction_seed",
		"data_random_seed",
		"drop_seed",
		"extra_seed",
	)
	found = [
		_integer(name, next((given[a] for a in ALIASES[name] if a in given), default))
		for name, default in zip(names, derived[:-1], strict=True)
	]

	return Seeds(*found, quantization=derived[-1])


def _integer(name: str, value: object, *, low: int | None = None, high: int | None = None) -> int:
	if isinstance(value, bool) or not isinstance(value, int | np.integer):
		raise ValueError(f"{name} must be an integer, got {value!r}")
	if (low is not None and value < low) or (high is not None and value > high):
		raise ValueError(f"{name} must be {_range(low, high)}, got {value!r}")

	return int(value)


def _real(
	name: str,
	value: object,
	*,
	low: float | None = None,
	high: float | None = None,
	open_low: bool = False,
	open_high: bool = False,
) -> float:
	if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
		raise ValueError(f"{name} must be a real number, got {value!r}")

	number = float(value)
	below = low is not None and (number <= low if open_low else number < low)
	above = high is not None and (number >= high if open_high else number > high)
	if not np.isfinite(number) or below or above:
		condition = _range(low, high, open_low=open_low, open_high=open_high)
		expected = f"a finite number {condition}" if condition else "a finite number"
		raise ValueError(f"{name} must be {expected}, got {value!r}")

	return number


def _fraction(name: str, value: object) -> float:
	return _real(name, value, low=0, high=1, open_low=True)


def _range(
	low: float | None,
	high: float | None,
	*,
	open_low: bool = False,
	open_high: bool = False,
) -> str:
	if low is None and high is None:
		return ""
	if high is None:
		return f"{'greater than' if open_low else 'at least'} {low}"
	if low is None:
		return f"{'less than' if open_high else 'at most'} {high}"

	return f"in {'(' if open_low else '['}{low}, {high}{')' if open_high else ']'}"


def _flag(name: str, value: object) -> bool:
	if not isinstance(value, bool | int | np.integer) or value not in (0, 1):
		raise ValueError(f"{name} must be a boolean, got {value!r}")

	return bool(value)
