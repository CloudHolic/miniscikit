"""Values of the parameters, with their defaults, aliases and checks."""

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from minisk._core.inputs import as_integer, as_real
from minisk._core.parameters import check_choice
from minisk.extra.catboost._borders import BORDER_TYPES
from minisk.extra.catboost._settings.ctr_descriptions import (
	MAX_TARGET_BORDERS,
	CtrRule,
	ctr_rules,
	ctr_rules_by_feature,
)
from minisk.extra.catboost._settings.descriptions import Description, name_of
from minisk.extra.catboost._settings.feature_settings import (
	MAX_BORDERS,
	NAN_MODES,
	BorderRule,
	border_rules,
	ignored_features,
	per_feature,
)
from minisk.extra.catboost._settings.learning_rate import DEFAULT_RATE, automatic_rate
from minisk.extra.catboost._settings.loss_traits import LOSSES, MULTICLASS, LossTraits, traits_of

# Every name of each parameter that has several, only one of which may be given.
ALIASES = {
	"iterations": ("iterations", "n_estimators", "num_boost_round", "num_trees"),
	"learning_rate": ("learning_rate", "eta"),
	"depth": ("depth", "max_depth"),
	"l2_leaf_reg": ("l2_leaf_reg", "reg_lambda"),
	"rsm": ("rsm", "colsample_bylevel"),
	"border_count": ("border_count", "max_bin"),
	"random_seed": ("random_seed", "random_state"),
	"min_data_in_leaf": ("min_data_in_leaf", "min_child_samples"),
	"max_leaves": ("max_leaves", "num_leaves"),
	"od_wait": ("od_wait", "early_stopping_rounds"),
	"custom_metric": ("custom_metric", "custom_loss"),
}
# Trainings with fewer iterations take a single step for the leaves and combine no categories.
LONG_TRAINING = 200
FEW_ROWS = 100
MAX_DEPTH = 16
MAX_LEAVES = 65536
DEFAULT_LEAVES = 31
MAX_SEED = 2**64 - 1


@dataclass(frozen=True)
class DataKind:
	"""What the defaults depend on besides the parameters."""

	n_rows: int
	categorical: np.ndarray
	has_baseline: bool
	has_eval: bool
	has_groups: bool
	# Whether the labels of the first evaluation set differ from each other.
	eval_varies: bool


@dataclass(frozen=True)
class CatBoostParams:
	"""Checked values of the parameters."""

	loss_function: Description | object
	iterations: int
	learning_rate: float
	depth: int
	l2_leaf_reg: float
	model_size_reg: float
	rsm: float
	common_borders: BorderRule
	borders: list[BorderRule]
	ignored_features: np.ndarray
	fold_permutation_block: int
	fold_len_multiplier: float
	approx_on_full_history: bool
	boosting_type: str
	has_time: bool
	random_seed: int
	random_strength: float
	random_score_type: str
	bootstrap_type: str
	subsample: float
	bagging_temperature: float
	mvs_reg: float | None
	sampling_unit: str
	sampling_frequency: str
	leaf_estimation_method: str
	leaf_estimation_iterations: int
	leaf_estimation_backtracking: str
	boost_from_average: bool
	grow_policy: str
	min_data_in_leaf: int
	max_leaves: int
	score_function: str
	monotone_constraints: np.ndarray
	feature_weights: np.ndarray
	penalties_coefficient: float
	first_feature_use_penalties: np.ndarray
	per_object_feature_penalties: np.ndarray
	model_shrink_rate: float
	model_shrink_mode: str
	langevin: bool
	diffusion_temperature: float
	posterior_sampling: bool
	one_hot_max_size: int
	max_ctr_complexity: int
	simple_ctr: tuple[CtrRule, ...]
	combinations_ctr: tuple[CtrRule, ...]
	per_feature_ctr: dict[int, tuple[CtrRule, ...]]
	counter_calc_method: str
	ctr_leaf_count_limit: int | None
	store_all_simple_ctr: bool
	allow_const_label: bool
	use_best_model: bool
	best_model_min_trees: int
	od_type: str | None
	od_wait: int
	od_pval: float
	metric_period: int
	eval_fraction: float


def given_parameters(arguments: Mapping[str, Any]) -> dict[str, Any]:
	"""Arguments of a constructor that are not None."""
	return {
		name: value
		for name, value in arguments.items()
		if value is not None and name not in ("self", "__class__")
	}


def canonical(given: Mapping[str, Any], known: Collection[str]) -> dict[str, Any]:
	"""Parameters that are not None by their first names, after a check of the names."""
	values = {name: value for name, value in given.items() if value is not None}
	for name, value in values.items():
		if name not in known:
			raise ValueError(f'Unknown option {name} with value "{value}"')

	# The loss of a regressor is always given, so its other name takes precedence.
	if "objective" in values:
		values["loss_function"] = values.pop("objective")

	for name, names in ALIASES.items():
		found = [alias for alias in names if alias in values]
		if len(found) > 1:
			raise ValueError(
				f"only one of the parameters {', '.join(names)} should be initialized."
			)
		if found:
			values[name] = values.pop(found[0])

	return values


def with_fit_settings(given: Mapping[str, Any], settings: Mapping[str, Any]) -> dict[str, Any]:
	"""Parameters that ``canonical`` gave, some replaced by the arguments of ``fit``."""
	values = dict(given) | {name: value for name, value in settings.items() if value is not None}
	patience = values.pop("early_stopping_rounds", None)
	if patience is not None:
		values.pop("od_pval", None)
		values |= {"od_type": "Iter", "od_wait": patience}

	return values


def resolve(given: Mapping[str, Any], loss: Description | object, kind: DataKind) -> CatBoostParams:
	"""Checked values of the parameters that ``canonical`` gave, for training on ``kind``."""
	return _Resolver(given, loss, kind).params()


@dataclass(frozen=True)
class HoldOut:
	"""Part of the samples that is taken for evaluation, and how."""

	fraction: float
	has_time: bool
	random_seed: int


def hold_out(given: Mapping[str, Any]) -> HoldOut:
	"""Part of the samples to take for evaluation, on which the other parameters may depend."""
	values = _Values(given)

	return HoldOut(values.eval_fraction(), values.flag("has_time", False), values.random_seed())


class _Values:
	"""Checked values of the parameters by themselves."""

	def __init__(self, given: Mapping[str, Any]) -> None:
		self.given = given

	def integer(self, name: str, default: int, *, low: int, high: int | None = None) -> int:
		value = self.given.get(name, default)
		if isinstance(value, float | np.floating) and float(value).is_integer():
			value = int(value)

		return as_integer(name, value, low=low, high=high)

	def real(
		self,
		name: str,
		default: float,
		*,
		low: float,
		high: float | None = None,
		open_low: bool = False,
		open_high: bool = False,
	) -> float:
		value = self.given.get(name, default)

		return as_real(name, value, low=low, high=high, open_low=open_low, open_high=open_high)

	def flag(self, name: str, default: bool) -> bool:
		value = self.given.get(name, default)
		if not isinstance(value, bool | np.bool_):
			raise ValueError(f"{name} must be a boolean, got {value!r}")

		return bool(value)

	def choice(self, name: str, default: str, choices: tuple[str, ...]) -> str:
		value = self.given.get(name, default)
		check_choice(name, value, choices)

		return str(value)

	def eval_fraction(self) -> float:
		return self.real("eval_fraction", 0.0, low=0, high=1, open_high=True)

	def random_seed(self) -> int:
		return self.integer("random_seed", 0, low=0, high=MAX_SEED)


class _Resolver(_Values):
	def __init__(
		self, given: Mapping[str, Any], loss: Description | object, kind: DataKind
	) -> None:
		super().__init__(given)
		self.loss = loss
		self.kind = kind
		self.traits = traits_of(loss) if isinstance(loss, Description) else LossTraits()
		self.loss_name = name_of(loss)

	def params(self) -> CatBoostParams:
		if self.loss_name is None and "eval_metric" not in self.given:
			raise ValueError(
				"If loss function is a user defined object, then the eval metric must be specified."
			)

		iterations = self.integer("iterations", 1000, low=1)
		grow_policy = self.choice(
			"grow_policy", "SymmetricTree", ("SymmetricTree", "Depthwise", "Lossguide")
		)
		depth = self.integer("depth", 6, low=0, high=_max_depth(grow_policy))
		boosting_type = self.choice("boosting_type", "Plain", ("Ordered", "Plain"))
		on_full_history = self.flag("approx_on_full_history", False)
		monotone = self.monotone_constraints(grow_policy)
		bootstrap_type, subsample = self.bootstrap()
		langevin, temperature, posterior = self.langevin()
		shrink_mode, shrink_rate = self.shrinkage(
			langevin=langevin, posterior=posterior, constrained=bool(monotone.any())
		)
		method = self.leaf_method(
			constrained=bool(monotone.any()),
			on_full_history=boosting_type == "Ordered" and on_full_history,
		)
		from_average = self.boost_from_average()
		target_borders = (
			self.integer("ctr_target_border_count", 1, low=1, high=MAX_TARGET_BORDERS)
			if "ctr_target_border_count" in self.given
			else None
		)
		keeps_best = self.use_best_model()
		od_type, od_wait, od_pval = self.overfitting_detector()

		common = self.common_borders()

		params = CatBoostParams(
			loss_function=self.loss,
			iterations=iterations,
			learning_rate=_single(
				self.learning_rate(iterations, keeps_best=keeps_best, from_average=from_average)
			),
			depth=depth,
			l2_leaf_reg=_single(self.real("l2_leaf_reg", self.traits.l2_leaf_reg, low=0)),
			model_size_reg=self.real("model_size_reg", 0.5, low=0),
			rsm=self.real("rsm", 1.0, low=0, high=1, open_low=True),
			common_borders=common,
			borders=border_rules(
				self.given.get("per_float_feature_quantization", ()), common, self.kind.categorical
			),
			ignored_features=ignored_features(
				self.given.get("ignored_features", ()), len(self.kind.categorical)
			),
			fold_permutation_block=self.integer("fold_permutation_block", 0, low=0),
			fold_len_multiplier=self.real("fold_len_multiplier", 2.0, low=1, open_low=True),
			approx_on_full_history=on_full_history,
			boosting_type=boosting_type,
			has_time=self.flag("has_time", False),
			random_seed=self.random_seed(),
			random_strength=self.real(
				"random_strength", 0.0 if self.traits.joins_leaves else 1.0, low=0
			),
			random_score_type=self.choice(
				"random_score_type",
				"NormalWithModelSizeDecrease",
				("NormalWithModelSizeDecrease", "Gumbel"),
			),
			bootstrap_type=bootstrap_type,
			subsample=subsample,
			bagging_temperature=self.real("bagging_temperature", 1.0, low=0),
			mvs_reg=self.real("mvs_reg", 0.0, low=0) if "mvs_reg" in self.given else None,
			sampling_unit=self.sampling_unit(),
			sampling_frequency=self.choice(
				"sampling_frequency", "PerTree", ("PerTree", "PerTreeLevel")
			),
			leaf_estimation_method=method,
			leaf_estimation_iterations=self.integer(
				"leaf_estimation_iterations", self.leaf_steps(method, iterations), low=1
			),
			leaf_estimation_backtracking=self.backtracking(langevin=langevin),
			boost_from_average=from_average,
			grow_policy=grow_policy,
			min_data_in_leaf=self.integer("min_data_in_leaf", 1, low=1),
			max_leaves=self.max_leaves(grow_policy, depth),
			score_function=self.choice("score_function", "Cosine", ("Cosine", "L2")),
			monotone_constraints=monotone,
			feature_weights=self.per_feature("feature_weights", 1.0),
			penalties_coefficient=self.real("penalties_coefficient", 1.0, low=0),
			first_feature_use_penalties=self.per_feature("first_feature_use_penalties", 0.0),
			per_object_feature_penalties=self.per_feature("per_object_feature_penalties", 0.0),
			model_shrink_rate=_single(shrink_rate),
			model_shrink_mode=shrink_mode,
			langevin=langevin,
			diffusion_temperature=temperature,
			posterior_sampling=posterior,
			one_hot_max_size=self.integer("one_hot_max_size", self.traits.one_hot_max_size, low=0),
			max_ctr_complexity=self.integer(
				"max_ctr_complexity", 4 if iterations >= LONG_TRAINING else 1, low=0, high=15
			),
			simple_ctr=ctr_rules(
				"simple_ctr", self.given.get("simple_ctr", self.traits.ctrs), target_borders
			),
			combinations_ctr=ctr_rules(
				"combinations_ctr",
				self.given.get("combinations_ctr", self.traits.ctrs),
				target_borders,
			),
			per_feature_ctr=self.per_feature_ctr(target_borders),
			counter_calc_method=self.choice(
				"counter_calc_method", "SkipTest", ("Full", "SkipTest")
			),
			ctr_leaf_count_limit=self.integer("ctr_leaf_count_limit", 1, low=1)
			if "ctr_leaf_count_limit" in self.given
			else None,
			store_all_simple_ctr=self.flag("store_all_simple_ctr", False),
			allow_const_label=self.flag("allow_const_label", False),
			use_best_model=keeps_best,
			best_model_min_trees=self.integer("best_model_min_trees", 1, low=0),
			od_type=od_type,
			od_wait=od_wait,
			od_pval=od_pval,
			metric_period=self.integer("metric_period", 1, low=1),
			eval_fraction=self.eval_fraction(),
		)
		_check_combinations(params, self.loss_name, target_borders or 1)
		if self.traits.joins_leaves:
			_check_joined(params, self.loss_name)

		return params

	def per_feature(self, name: str, default: float) -> np.ndarray:
		settings = per_feature(name, self.given.get(name, []), len(self.kind.categorical), default)
		if (settings < 0).any():
			raise ValueError(f"Values in {name} should be nonnegative, got {self.given[name]!r}")

		return settings

	def monotone_constraints(self, grow_policy: str) -> np.ndarray:
		name = "monotone_constraints"
		directions = per_feature(name, self.given.get(name, []), len(self.kind.categorical), 0)
		if not np.isin(directions, (-1, 0, 1)).all():
			raise ValueError(f"Values in {name} should be -1, 0 or 1, got {self.given[name]!r}")
		if not directions.any():
			return directions

		if directions[self.kind.categorical].any():
			raise ValueError("Monotone constraints may be imposed only on float features.")
		if grow_policy != "SymmetricTree":
			raise ValueError("Monotone constraints are unsupported for non-symmetric trees yet")
		if self.loss_name in MULTICLASS:
			raise ValueError("Monotone constraints is unsupported for multiclass.")

		return directions

	def common_borders(self) -> BorderRule:
		return BorderRule(
			self.integer(
				"border_count", 32 if self.traits.joins_leaves else 254, low=1, high=MAX_BORDERS
			),
			self.choice("feature_border_type", "GreedyLogSum", BORDER_TYPES),
			self.choice("nan_mode", "Min", NAN_MODES),
		)

	def per_feature_ctr(self, target_borders: int | None) -> dict[int, tuple[CtrRule, ...]]:
		name = "per_feature_ctr"
		categorical = self.kind.categorical
		rules = ctr_rules_by_feature(
			name, self.given.get(name, []), len(categorical), target_borders
		)
		for feature in rules:
			if not categorical[feature]:
				raise ValueError(f"Feature {feature} in {name} is not categorical")

		return rules

	def sampling_unit(self) -> str:
		return self.choice("sampling_unit", "Object", ("Object", "Group"))

	def bootstrap(self) -> tuple[str, float]:
		"""Bootstrap type and the fraction of the rows it draws."""
		by_group = self.sampling_unit() == "Group"
		joined = self.traits.joins_leaves
		default = "Bayesian" if by_group or self.traits.samples_by_bayesian else "MVS"
		if joined:
			default = "Bernoulli"
		kind = self.choice("bootstrap_type", default, ("Bayesian", "Bernoulli", "MVS", "No"))

		if by_group and kind == "MVS":
			raise ValueError("MVS bootstrap supports per object sampling only.")
		if joined and kind == "MVS":
			raise ValueError(f"MVS bootstrap can't draw the pairs of {self.loss_name}.")
		if by_group and kind != "No" and not self.kind.has_groups:
			raise ValueError("sampling_unit='Group' needs group_id")
		if kind == "No" and ("subsample" in self.given or "bagging_temperature" in self.given):
			raise ValueError("you shouldn't provide bootstrap options if bootstrap is disabled")
		if kind == "Bayesian" and "subsample" in self.given:
			raise ValueError("bayesian bootstrap doesn't support 'subsample' option")
		if kind == "Bernoulli" and "bagging_temperature" in self.given:
			raise ValueError("bagging temperature available for bayesian bootstrap only")

		fraction = {"Bernoulli": 0.5 if joined else 0.66, "MVS": 0.8}.get(kind, 1.0)
		if self.kind.n_rows < FEW_ROWS:
			fraction = 1.0

		return kind, self.real("subsample", fraction, low=0, high=1, open_low=True)

	def langevin(self) -> tuple[bool, float, bool]:
		"""Whether noise is added to the gradients, its temperature, and posterior sampling."""
		posterior = self.flag("posterior_sampling", False)
		if posterior:
			if not self.flag("langevin", True):
				raise ValueError("Posterior Sampling requires Langevin boosting.")
			for name in ("diffusion_temperature", "model_shrink_rate"):
				if name in self.given:
					raise ValueError(f"{name} can't be given with posterior_sampling")
			return True, float(self.kind.n_rows), True

		temperature = self.real("diffusion_temperature", 10000.0, low=0)
		implied = "diffusion_temperature" in self.given and temperature > 0

		return self.flag("langevin", implied), temperature, False

	def shrinkage(self, *, langevin: bool, posterior: bool, constrained: bool) -> tuple[str, float]:
		"""Mode and rate by which the model shrinks at each iteration."""
		mode = self.choice("model_shrink_mode", "Constant", ("Constant", "Decreasing"))
		if posterior:
			if mode != "Constant":
				raise ValueError("Posterior Sampling requires Constant Model Shrink Mode")
			return mode, 1 / (2 * self.kind.n_rows)

		default = 0.001 if langevin else 0.01 if constrained else 0.0
		rate = self.real("model_shrink_rate", default, low=0)
		if mode == "Decreasing" and rate >= 1:
			raise ValueError(
				f"For Decreasing shrink mode: model shrink rate should be in [0, 1), got {rate}"
			)

		# Predictions do not hold the baseline, so it could not shrink along with the trees.
		return mode, 0.0 if self.kind.has_baseline else rate

	def learning_rate(self, iterations: int, *, keeps_best: bool, from_average: bool) -> float:
		if "learning_rate" in self.given:
			return self.real("learning_rate", DEFAULT_RATE, low=0, open_low=True)

		leaves_set = {"leaf_estimation_iterations", "leaf_estimation_method", "l2_leaf_reg"}
		if self.loss_name is None or leaves_set & set(self.given):
			return DEFAULT_RATE

		return automatic_rate(
			self.loss_name,
			self.kind.n_rows,
			iterations,
			keeps_best=keeps_best,
			from_average=from_average,
		)

	def leaf_method(self, *, constrained: bool, on_full_history: bool) -> str:
		"""Leaf estimation method, which must work with the loss and the other parameters."""
		exact_works = not constrained and not on_full_history
		default = self.traits.method
		if default == "Exact" and not exact_works:
			default = "Gradient"

		name = "leaf_estimation_method"
		method = self.choice(name, default, ("Newton", "Gradient", "Exact"))
		if method == "Newton" and self.traits.newton_steps is None:
			raise ValueError(
				f"Newton leaves estimation method is not supported for {self.loss_name} loss "
				"function" + (" with q < 2" if self.loss_name == "Lq" else "")
			)
		if method == "Gradient" and self.traits.gradient_steps is None:
			raise ValueError(
				f"At the moment, in the {self.loss_name} mode, changing the {name} parameter is "
				"prohibited."
			)
		if method == "Exact":
			if not self.traits.has_exact_leaves:
				raise ValueError(
					"Exact method is only available for Quantile, GroupQuantile, MultiQuantile, "
					"MAE, MAPE, RMSPE and LogCosh loss functions."
				)
			if constrained:
				raise ValueError(
					"Monotone constraints are unsupported for Exact leaves estimation method."
				)
			if on_full_history:
				raise ValueError(
					"approx_on_full_history is unsupported for Exact leaves estimation method."
				)

		return method

	def leaf_steps(self, method: str, iterations: int) -> int:
		"""Default number of steps for the leaves."""
		if iterations < LONG_TRAINING or method == "Exact":
			return 1

		steps = self.traits.newton_steps if method == "Newton" else self.traits.gradient_steps

		return steps or 1

	def backtracking(self, *, langevin: bool) -> str:
		custom = self.loss_name is None
		works = self.traits.backtracks
		default = "No" if langevin or custom or not works else "AnyImprovement"
		kind = self.choice("leaf_estimation_backtracking", default, ("No", "AnyImprovement"))
		if custom and kind != "No":
			raise ValueError("A user defined loss needs leaf_estimation_backtracking='No'")

		if kind != "No" and not works:
			raise ValueError(
				f"Backtracking is not supported for the {self.loss_name} loss function"
			)

		return kind

	def boost_from_average(self) -> bool:
		allowed = self.traits.starts_from_average
		value = self.flag("boost_from_average", bool(allowed) and not self.kind.has_baseline)
		if value and allowed is None:
			raise ValueError(
				"You can use boost_from_average only for these loss functions now: RMSE, "
				"Logloss, CrossEntropy, Quantile, MultiQuantile, MAE, MAPE, MultiRMSE, "
				"MultiRMSEWithMissingValues or RMSPE."
			)
		if value and self.kind.has_baseline:
			raise ValueError("You can't use boost_from_average with baseline now.")

		return value

	def max_leaves(self, grow_policy: str, depth: int) -> int:
		if grow_policy == "Lossguide":
			return self.integer("max_leaves", DEFAULT_LEAVES, low=1, high=MAX_LEAVES)

		leaves = 2**depth
		if self.integer("max_leaves", leaves, low=1) not in (leaves, DEFAULT_LEAVES):
			raise ValueError("max_leaves option works only with lossguide tree growing")

		return leaves

	def use_best_model(self) -> bool:
		value = self.flag("use_best_model", self.kind.has_eval and self.kind.eval_varies)
		if value and not self.kind.has_eval:
			raise ValueError(
				"To employ param {'use_best_model': True} provide non-empty 'eval_set'."
			)

		return value

	def overfitting_detector(self) -> tuple[str | None, int, float]:
		"""Kind of the detector if there is one, its patience and its threshold."""
		default = None
		if "od_pval" in self.given:
			default = "IncToDec"
		elif "od_wait" in self.given:
			default = "Iter"

		wait = self.integer("od_wait", 20, low=1)
		threshold = self.real("od_pval", 0.0, low=0, high=1)
		if "od_type" not in self.given and default is None:
			return None, wait, threshold

		kind = self.choice("od_type", default or "", ("IncToDec", "Iter"))
		if kind == "Iter" and threshold:
			raise ValueError(
				"Auto-stop PValue is not a valid parameter for Iter overfitting detector."
			)

		return kind, wait, threshold


def _single(value: float) -> float:
	"""The ``value`` rounded to single precision."""
	return float(np.float32(value))


def _max_depth(grow_policy: str) -> int | None:
	return None if grow_policy == "Lossguide" else MAX_DEPTH


def _check_joined(params: CatBoostParams, loss_name: str | None) -> None:
	"""Check what losses that find the values of the leaves together can't be trained with."""
	if params.grow_policy != "SymmetricTree":
		raise ValueError("Pairwise mode is not supported for nonsymmetric trees on CPU.")
	if params.boosting_type == "Ordered":
		raise ValueError(f"Boosting type should be plain for {loss_name}")
	if params.monotone_constraints.any():
		raise ValueError("Monotone constraints is unsupported for pairwise loss functions.")
	if params.one_hot_max_size > 1:
		raise ValueError(
			"Pairwise scoring loss functions do not support one hot features, so "
			"one_hot_max_size must be < 2 (all categorical features will be used in CTRs)."
		)


def _check_combinations(params: CatBoostParams, loss_name: str | None, target_borders: int) -> None:
	rules = [params.simple_ctr, params.combinations_ctr, *params.per_feature_ctr.values()]
	most_borders = max(
		target_borders, *(rule.target_borders or 1 for kinds in rules for rule in kinds)
	)
	if (
		loss_name in LOSSES
		and loss_name not in MULTICLASS
		and (LOSSES[loss_name].classifies or LOSSES[loss_name].ranks)
		and most_borders > 1
	):
		raise ValueError(
			f"Setting TargetBorderCount is not supported for loss function {loss_name}"
		)

	if params.boosting_type == "Ordered":
		if params.grow_policy != "SymmetricTree":
			raise ValueError("Ordered boosting is not supported for nonsymmetric trees.")
		if loss_name == "Cox":
			raise ValueError("Boosting type should be plain for Cox")
	elif params.approx_on_full_history:
		raise ValueError("Can't use approx-on-full-history with Plain boosting-type")

	if params.approx_on_full_history and params.monotone_constraints.any():
		raise ValueError("Can't combine approx_on_full_history with monotone constraints.")
	if params.grow_policy == "Lossguide" and params.sampling_frequency == "PerTreeLevel":
		raise ValueError("PerTreeLevel sampling is not supported for Lossguide grow policy.")
	if params.model_shrink_mode == "Constant":
		product = params.model_shrink_rate * params.learning_rate
		if product >= 1:
			raise ValueError(
				"For Constant shrink mode: (model_shrink_rate * learning_rate) should be in "
				f"[0, 1), got {product}"
			)
