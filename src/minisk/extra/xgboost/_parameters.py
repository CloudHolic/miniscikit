"""Values of the parameters, with their defaults, aliases and checks."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.caller import warn_caller
from minisk._core.inputs import as_flag, as_integer, as_real
from minisk._core.parameters import check_choice
from minisk.extra.xgboost._constraints import InteractionConstraints, MonotoneConstraints
from minisk.extra.xgboost._evaluation import EvalMetric

ALIASES = {
	"learning_rate": "eta",
	"reg_lambda": "lambda",
	"reg_alpha": "alpha",
	"gamma": "min_split_loss",
	"random_state": "seed",
}
DROPOUT = ("rate_drop", "one_drop", "skip_drop", "sample_type", "normalize_type")
OBJECTIVE_PARAMETERS = ("huber_slope", "quantile_alpha", "tweedie_variance_power")
RANKING_PARAMETERS = (
	"lambdarank_pair_method",
	"lambdarank_num_pair_per_sample",
	"lambdarank_normalization",
	"lambdarank_score_normalization",
	"lambdarank_unbiased",
	"lambdarank_bias_norm",
	"ndcg_exp_gain",
)
KNOWN = {
	*ALIASES.values(),
	*DROPOUT,
	*OBJECTIVE_PARAMETERS,
	*RANKING_PARAMETERS,
	"disable_default_eval_metric",
}
MAX_SEED = 2**32
DEFAULT_MAX_DELTA_STEP = {"count:poisson": 0.7}


@dataclass(frozen=True)
class XGBParams:
	"""Values that the training uses, with every default and alias resolved."""

	n_estimators: int
	max_depth: int
	max_leaves: int
	max_bin: int
	lossguide: bool
	learning_rate: float
	gamma: float
	min_child_weight: float
	max_delta_step: float
	subsample: float
	gradient_based: bool
	colsample_bytree: float
	colsample_bylevel: float
	colsample_bynode: float
	reg_alpha: float
	reg_lambda: float
	scale_pos_weight: float | None
	base_score: np.ndarray | None
	seed: int
	missing: float
	num_parallel_tree: int
	monotone_constraints: MonotoneConstraints
	interaction_constraints: InteractionConstraints
	importance_type: str
	feature_types: Sequence[str] | None
	feature_weights: ArrayLike | None
	max_cat_to_onehot: int
	max_cat_threshold: int
	multi_output_tree: bool
	tree_method: str
	eval_metric: EvalMetric
	early_stopping_rounds: int | None
	rate_drop: float
	one_drop: bool
	skip_drop: float
	weighted_drop: bool
	forest_normalized: bool
	huber_slope: float | None
	quantile_alpha: np.ndarray | None
	tweedie_variance_power: float | None
	disable_default_eval_metric: bool
	lambdarank_pair_method: str
	lambdarank_num_pair_per_sample: int
	lambdarank_normalization: bool
	lambdarank_score_normalization: bool
	lambdarank_unbiased: bool
	lambdarank_bias_norm: float
	ndcg_exp_gain: bool

	@property
	def dropout(self) -> bool:
		"""Whether trees are dropped in some rounds."""
		return self.rate_drop > 0 or self.one_drop


def resolve(values: Mapping[str, Any], kwargs: Mapping[str, Any]) -> XGBParams:
	"""Checked values of the constructor parameters ``values`` and the extra ``kwargs``."""
	unknown = [name for name in kwargs if name not in KNOWN]
	if unknown:
		warn_unused(unknown)

	def get(name: str, default: Any) -> Any:
		value = values[name]
		if value is None and name in ALIASES:
			value = kwargs.get(ALIASES[name])

		return default if value is None else value

	def extra(name: str, default: Any) -> Any:
		value = kwargs.get(name)

		return default if value is None else value

	if get("booster", "gbtree") != "gbtree":
		raise ValueError(f'booster must be "gbtree", got {values["booster"]!r}')

	tree_method = _choice(
		"tree_method", get("tree_method", "auto"), ("auto", "exact", "approx", "hist")
	)
	pair_method = _choice(
		"lambdarank_pair_method", extra("lambdarank_pair_method", "topk"), ("mean", "topk")
	)

	params = XGBParams(
		n_estimators=max(as_integer("n_estimators", get("n_estimators", 100)), 0),
		max_depth=as_integer("max_depth", get("max_depth", 6), low=0),
		max_leaves=as_integer("max_leaves", get("max_leaves", 0), low=0),
		max_bin=as_integer("max_bin", get("max_bin", 256), low=2),
		lossguide=_choice(
			"grow_policy", get("grow_policy", "depthwise"), ("depthwise", "lossguide")
		)
		== "lossguide",
		learning_rate=_real("learning_rate", get("learning_rate", 0.3)),
		gamma=_real("gamma", get("gamma", 0.0)),
		min_child_weight=_real("min_child_weight", get("min_child_weight", 1.0)),
		max_delta_step=_real(
			"max_delta_step", get("max_delta_step", _default_max_delta_step(values["objective"]))
		),
		subsample=_fraction("subsample", get("subsample", 1.0)),
		gradient_based=_choice(
			"sampling_method", get("sampling_method", "uniform"), ("uniform", "gradient_based")
		)
		== "gradient_based",
		colsample_bytree=_fraction("colsample_bytree", get("colsample_bytree", 1.0)),
		colsample_bylevel=_fraction("colsample_bylevel", get("colsample_bylevel", 1.0)),
		colsample_bynode=_fraction("colsample_bynode", get("colsample_bynode", 1.0)),
		reg_alpha=_real("reg_alpha", get("reg_alpha", 0.0)),
		reg_lambda=_real("reg_lambda", get("reg_lambda", 1.0)),
		scale_pos_weight=None
		if values["scale_pos_weight"] is None
		else _real("scale_pos_weight", values["scale_pos_weight"]),
		base_score=_base_score(values["base_score"]),
		seed=_seed(get("random_state", 0)),
		missing=_missing(values["missing"]),
		num_parallel_tree=as_integer("num_parallel_tree", get("num_parallel_tree", 1), low=1),
		monotone_constraints=values["monotone_constraints"],
		interaction_constraints=values["interaction_constraints"],
		importance_type=importance_type_of(get("importance_type", "gain")),
		feature_types=values["feature_types"],
		feature_weights=values["feature_weights"],
		max_cat_to_onehot=as_integer("max_cat_to_onehot", get("max_cat_to_onehot", 4), low=1),
		max_cat_threshold=as_integer("max_cat_threshold", get("max_cat_threshold", 64), low=1),
		multi_output_tree=_choice(
			"multi_strategy",
			get("multi_strategy", "one_output_per_tree"),
			("one_output_per_tree", "multi_output_tree"),
		)
		== "multi_output_tree",
		tree_method="hist" if tree_method == "auto" else tree_method,
		eval_metric=values["eval_metric"],
		early_stopping_rounds=None
		if values["early_stopping_rounds"] is None
		else as_integer("early_stopping_rounds", values["early_stopping_rounds"], low=1),
		rate_drop=_fraction("rate_drop", extra("rate_drop", 0.0)),
		one_drop=as_flag("one_drop", extra("one_drop", False)),
		skip_drop=_fraction("skip_drop", extra("skip_drop", 0.0)),
		weighted_drop=_choice(
			"sample_type", extra("sample_type", "uniform"), ("uniform", "weighted")
		)
		== "weighted",
		forest_normalized=_choice(
			"normalize_type", extra("normalize_type", "tree"), ("tree", "forest")
		)
		== "forest",
		huber_slope=None
		if kwargs.get("huber_slope") is None
		else _positive("huber_slope", kwargs["huber_slope"]),
		quantile_alpha=_quantile_alpha(kwargs.get("quantile_alpha")),
		tweedie_variance_power=None
		if kwargs.get("tweedie_variance_power") is None
		else _real("tweedie_variance_power", kwargs["tweedie_variance_power"]),
		disable_default_eval_metric=as_flag(
			"disable_default_eval_metric", extra("disable_default_eval_metric", False)
		),
		lambdarank_pair_method=pair_method,
		lambdarank_num_pair_per_sample=as_integer(
			"lambdarank_num_pair_per_sample",
			extra("lambdarank_num_pair_per_sample", 1 if pair_method == "mean" else 32),
			low=1,
		),
		lambdarank_normalization=as_flag(
			"lambdarank_normalization", extra("lambdarank_normalization", True)
		),
		lambdarank_score_normalization=as_flag(
			"lambdarank_score_normalization", extra("lambdarank_score_normalization", True)
		),
		lambdarank_unbiased=as_flag("lambdarank_unbiased", extra("lambdarank_unbiased", False)),
		lambdarank_bias_norm=_real("lambdarank_bias_norm", extra("lambdarank_bias_norm", 1.0)),
		ndcg_exp_gain=as_flag("ndcg_exp_gain", extra("ndcg_exp_gain", True)),
	)
	_check_combinations(params)

	return params


def warn_unused(names: Sequence[str]) -> None:
	"""Warn that parameters with these names have no effect."""
	listed = ", ".join(f'"{name}"' for name in names)
	warn_caller(f"Parameters: {{ {listed} }} are not used.", UserWarning)


def importance_type_of(value: object) -> str:
	"""Checked kind of feature importance."""
	return _choice(
		"importance_type", value, ("weight", "gain", "cover", "total_gain", "total_cover")
	)


def _default_max_delta_step(objective: object) -> float:
	return DEFAULT_MAX_DELTA_STEP.get(objective, 0.0) if isinstance(objective, str) else 0.0


def _check_combinations(params: XGBParams) -> None:
	if params.tree_method == "exact":
		if params.max_depth == 0:
			raise ValueError("exact tree method doesn't support unlimited depth")
		if params.gradient_based:
			raise ValueError(
				'sampling_method="gradient_based" needs tree_method "hist" or "approx"'
			)
	if params.multi_output_tree and params.tree_method != "hist":
		raise ValueError('multi_strategy="multi_output_tree" needs tree_method="hist"')


def _real(name: str, value: object) -> float:
	"""A real ``value`` that must not be negative."""
	return as_real(name, value, low=0)


def _positive(name: str, value: object) -> float:
	return as_real(name, value, low=0, open_low=True)


def _fraction(name: str, value: object) -> float:
	return as_real(name, value, low=0, high=1)


def _choice(name: str, value: object, choices: tuple[str, ...]) -> str:
	check_choice(name, value, choices)

	return str(value)


def _base_score(value: object) -> np.ndarray | None:
	if value is None:
		return None

	scores = np.atleast_1d(np.asarray(value, dtype=np.float64))
	if scores.ndim != 1 or not np.isfinite(scores).all():
		raise ValueError(f"base_score must be a finite number or a list of them, got {value!r}")

	return scores.astype(np.float32).astype(np.float64)


def _seed(value: object) -> int:
	if isinstance(value, np.random.RandomState):
		return int(value.randint(MAX_SEED, dtype=np.int64))
	if isinstance(value, np.random.Generator):
		return int(value.integers(MAX_SEED))
	if isinstance(value, bool) or not isinstance(value, int | np.integer):
		raise ValueError(
			f"random_state must be an integer, RandomState, Generator or None, got {value!r}"
		)

	return int(value) % MAX_SEED


def _missing(value: object) -> float:
	if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
		raise ValueError(f"missing must be a number, got {value!r}")

	return float(np.float32(value))


def _quantile_alpha(value: object) -> np.ndarray | None:
	if value is None:
		return None

	alphas = np.atleast_1d(np.asarray(value, dtype=np.float64))
	if alphas.ndim != 1 or not len(alphas) or not ((alphas >= 0) & (alphas <= 1)).all():
		raise ValueError(f"quantile_alpha must be in [0, 1], got {value!r}")

	return alphas
