"""Common base of the gradient-boosted tree models."""

import inspect
import warnings
from collections.abc import Sequence
from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._boosting.ensemble import TreeEnsemble
from minisk._core.estimator import Estimator
from minisk.exceptions import NotFittedError
from minisk.extra.xgboost._constraints import InteractionConstraints, MonotoneConstraints
from minisk.extra.xgboost._data import (
	Categories,
	QueryGroups,
	TrainingData,
	as_margins,
	as_sample_weights,
	as_samples,
	categorical_features,
	check_categories,
	squeezed,
)
from minisk.extra.xgboost._evaluation import (
	EvalMetric,
	Evaluation,
	GivenSet,
	evaluation_metrics,
	evaluation_sets,
)
from minisk.extra.xgboost._importance import importances
from minisk.extra.xgboost._objectives import (
	USES,
	CustomObjective,
	Objective,
	XGBObjective,
	objective_for,
)
from minisk.extra.xgboost._parameters import (
	XGBParams,
	importance_type_of,
	resolve,
	warn_unused,
)
from minisk.extra.xgboost._ranking_objectives import ranking_objective_for
from minisk.extra.xgboost._training import train

EMPTY_OBJECTIVES = {
	"reg:absoluteerror",
	"reg:quantileerror",
	"reg:gamma",
	"survival:cox",
	"multi:softprob",
	"multi:softmax",
}


class XGBBase(Estimator):
	"""Base of the models that add up trees fitted to the gradients of an objective."""

	_ensemble: TreeEnsemble
	_gains: list[np.ndarray]
	_objective: XGBObjective
	_params: XGBParams
	_categories: Categories
	_evaluation: Evaluation
	intercept_: np.ndarray

	def __init__(
		self,
		*,
		max_depth: int | None = None,
		max_leaves: int | None = None,
		max_bin: int | None = None,
		grow_policy: str | None = None,
		learning_rate: float | None = None,
		n_estimators: int | None = None,
		objective: Objective = None,
		booster: str | None = None,
		tree_method: str | None = None,
		gamma: float | None = None,
		min_child_weight: float | None = None,
		max_delta_step: float | None = None,
		subsample: float | None = None,
		sampling_method: str | None = None,
		colsample_bytree: float | None = None,
		colsample_bylevel: float | None = None,
		colsample_bynode: float | None = None,
		reg_alpha: float | None = None,
		reg_lambda: float | None = None,
		scale_pos_weight: float | None = None,
		base_score: float | list[float] | None = None,
		random_state: int | np.random.RandomState | np.random.Generator | None = None,
		missing: float = np.nan,
		num_parallel_tree: int | None = None,
		monotone_constraints: MonotoneConstraints = None,
		interaction_constraints: InteractionConstraints = None,
		importance_type: str | None = None,
		enable_categorical: bool = True,
		feature_types: Sequence[str] | None = None,
		feature_weights: ArrayLike | None = None,
		max_cat_to_onehot: int | None = None,
		max_cat_threshold: int | None = None,
		multi_strategy: str | None = None,
		eval_metric: EvalMetric = None,
		early_stopping_rounds: int | None = None,
		**kwargs: Any,
	) -> None:
		self.max_depth = max_depth
		self.max_leaves = max_leaves
		self.max_bin = max_bin
		self.grow_policy = grow_policy
		self.learning_rate = learning_rate
		self.n_estimators = n_estimators
		self.objective = objective
		self.booster = booster
		self.tree_method = tree_method
		self.gamma = gamma
		self.min_child_weight = min_child_weight
		self.max_delta_step = max_delta_step
		self.subsample = subsample
		self.sampling_method = sampling_method
		self.colsample_bytree = colsample_bytree
		self.colsample_bylevel = colsample_bylevel
		self.colsample_bynode = colsample_bynode
		self.reg_alpha = reg_alpha
		self.reg_lambda = reg_lambda
		self.scale_pos_weight = scale_pos_weight
		self.base_score = base_score
		self.random_state = random_state
		self.missing = missing
		self.num_parallel_tree = num_parallel_tree
		self.monotone_constraints = monotone_constraints
		self.interaction_constraints = interaction_constraints
		self.importance_type = importance_type
		self.enable_categorical = enable_categorical
		self.feature_types = feature_types
		self.feature_weights = feature_weights
		self.max_cat_to_onehot = max_cat_to_onehot
		self.max_cat_threshold = max_cat_threshold
		self.multi_strategy = multi_strategy
		self.eval_metric = eval_metric
		self.early_stopping_rounds = early_stopping_rounds
		self.kwargs = kwargs

	def __repr__(self) -> str:
		defaults = {
			name: parameter.default
			for cls in (XGBBase, type(self))
			for name, parameter in inspect.signature(cls).parameters.items()
			if parameter.kind is inspect.Parameter.KEYWORD_ONLY
		}
		changed = [
			f"{name}={value!r}"
			for name, value in self.get_params().items()
			if name not in defaults or repr(value) != repr(defaults[name])
		]

		return f"{type(self).__name__}({', '.join(changed)})"

	def get_params(self, deep: bool = True) -> dict[str, Any]:
		"""Parameters, with the extra keyword arguments among them."""
		return {name: getattr(self, name) for name in _parameter_names()} | self.kwargs

	def set_params(self, **params: Any) -> Self:
		"""Set parameters, keeping unknown names as extra keyword arguments."""
		names = _parameter_names()
		for name, value in params.items():
			if name in names:
				setattr(self, name, value)
			else:
				self.kwargs[name] = value

		return self

	def apply(self, X: ArrayLike, iteration_range: tuple[int, int] | None = None) -> np.ndarray:
		"""Leaf that each sample reaches in each tree, as float32."""
		samples = self._as_new_samples32(X)
		start, stop = self._iteration_range(iteration_range)
		if start != 0:
			raise ValueError("Predict leaf supports only iteration end: [0, n_iteration)")

		leaves = self._ensemble.apply(samples, stop).astype(np.float32)

		return squeezed(leaves)

	def evals_result(self) -> dict[str, dict[str, list[float]]]:
		"""Values of each metric on each evaluation set after each round."""
		self._check_fitted()
		evaluation = self._evaluation
		if not evaluation.sets or not evaluation.metrics:
			raise ValueError("No evaluation result, eval_set is not used during training")

		return {
			name: {metric: list(values) for metric, values in found.items()}
			for name, found in evaluation.results.items()
		}

	@property
	def best_iteration(self) -> int:
		"""Round with the best score on the last metric of the last evaluation set."""
		return self._early_stopping().best_iteration

	@property
	def best_score(self) -> float:
		"""Best score of the last metric on the last evaluation set."""
		return self._early_stopping().best_score

	@property
	def feature_importances_(self) -> np.ndarray:
		"""Importance of each feature of the kind given by ``importance_type``."""
		self._check_fitted()

		kind = importance_type_of("gain" if self.importance_type is None else self.importance_type)

		return importances(self._ensemble.trees, self._gains, self.n_features_in_, kind)

	def _fit(
		self,
		X: ArrayLike,
		targets: np.ndarray,
		*,
		kind: str,
		n_classes: int,
		sample_weight: ArrayLike | None = None,
		base_margin: ArrayLike | None = None,
		eval_sets: list[GivenSet],
		query: QueryGroups | None = None,
	) -> None:
		params = resolve({name: getattr(self, name) for name in _parameter_names()}, self.kwargs)
		samples = as_samples(X, params.missing, fitting=True)
		n_samples, n_features = samples.shape
		if len(targets) != n_samples:
			raise ValueError(f"y has {len(targets)} rows, but X has {n_samples}")

		categorical = categorical_features(params.feature_types, n_features)
		if categorical.any():
			if params.tree_method == "exact":
				raise ValueError("exact tree method doesn't support categorical features")

			check_categories(samples, categorical)

		categories = Categories(samples, categorical)
		samples = categories.encode(samples)

		weights = as_sample_weights(sample_weight, n_samples)
		rng = np.random.default_rng(params.seed)

		objective = self._objective_of(params, kind, n_classes, query, rng)
		objective.check(targets)
		n_outputs = objective.n_outputs(targets)

		if isinstance(objective, CustomObjective):
			objective.use_weights(None if sample_weight is None else weights)

		base = self._base_score(
			params, objective, targets, weights, n_outputs, weighted=sample_weight is not None
		)
		intercept = base.astype(np.float32)
		start = objective.link(intercept.astype(np.float64))
		margins = as_margins(base_margin, n_samples, n_outputs)
		margins = np.tile(start, (n_samples, 1)) if margins is None else margins

		metrics = evaluation_metrics(
			params.eval_metric,
			objective.metric,
			disable_default=params.disable_default_eval_metric,
			huber_slope=params.huber_slope or 1.0,
			alphas=params.quantile_alpha,
			exponential_gain=params.ndcg_exp_gain,
			ranks=query is not None,
		)
		sets = evaluation_sets(eval_sets, categories, params.missing, start)
		evaluation = Evaluation(metrics, sets, params.early_stopping_rounds)

		if not n_samples:
			warnings.warn("Empty dataset at worker: 0", UserWarning, stacklevel=3)
		data = TrainingData(samples, targets, weights, margins)
		ensemble, gains = train(data, start, categories, params, objective, evaluation, rng)

		self._params, self._objective, self._categories = params, objective, categories
		self._ensemble, self._gains, self._evaluation = ensemble, gains, evaluation
		self.intercept_ = intercept
		self.n_features_in_ = n_features

	def _objective_of(
		self,
		params: XGBParams,
		kind: str,
		n_classes: int,
		query: QueryGroups | None,
		rng: np.random.Generator,
	) -> XGBObjective:
		name = self.objective
		if name is None and query is None:
			name = "reg:squarederror"
		if isinstance(name, str):
			unused = [
				parameter
				for parameter, users in USES.items()
				if name not in users
				and (
					self.scale_pos_weight
					if parameter == "scale_pos_weight"
					else self.kwargs.get(parameter)
				)
				is not None
			]
			if unused:
				warn_unused(unused)

		if query is not None:
			return ranking_objective_for(name, params, query, rng)

		return objective_for(
			name,
			kind=kind,
			n_classes=n_classes,
			scale_pos_weight=1.0 if params.scale_pos_weight is None else params.scale_pos_weight,
			max_delta_step=params.max_delta_step,
			huber_slope=params.huber_slope or 1.0,
			quantile_alpha=params.quantile_alpha,
			tweedie_variance_power=1.5
			if params.tweedie_variance_power is None
			else params.tweedie_variance_power,
		)

	def _base_score(
		self,
		params: XGBParams,
		objective: XGBObjective,
		targets: np.ndarray,
		weights: np.ndarray,
		n_outputs: int,
		*,
		weighted: bool,
	) -> np.ndarray:
		given = params.base_score
		if given is not None:
			if len(given) not in (1, n_outputs):
				raise ValueError(
					f"base_score has {len(given)} values, but the model has {n_outputs} outputs"
				)
			objective.check_base_score(given)
			return np.broadcast_to(given, n_outputs).copy()

		# Without rounds there is nothing to start from, so the score stays at its default.
		if params.n_estimators == 0:
			return np.full(n_outputs, 0.5)

		if not len(targets):
			if isinstance(self.objective, str) and self.objective in EMPTY_OBJECTIVES:
				raise ValueError(f"objective {self.objective!r} needs at least one sample")

			return np.zeros(n_outputs)

		return np.asarray(
			objective.base_score(targets, weights, weighted=weighted), dtype=np.float64
		)

	def _early_stopping(self) -> Evaluation:
		self._check_fitted()
		if self._params.early_stopping_rounds is None:
			raise AttributeError("best_iteration is only defined when early stopping is used.")

		return self._evaluation

	def _check_fitted(self) -> None:
		if not hasattr(self, "_ensemble"):
			raise NotFittedError("need to call fit or load_model beforehand")

	def _as_new_samples32(self, X: ArrayLike) -> np.ndarray:
		self._check_fitted()
		samples = as_samples(X, self._params.missing, fitting=False)
		if samples.shape[1] != self.n_features_in_:
			raise ValueError(
				f"Feature shape mismatch, expected: {self.n_features_in_}, got: {samples.shape[1]}"
			)

		return self._categories.encode(samples)

	def _iteration_range(self, iteration_range: tuple[int, int] | None) -> tuple[int, int]:
		n_rounds = self._ensemble.n_rounds
		if iteration_range is None:
			if self._params.early_stopping_rounds is not None:
				return 0, self._evaluation.best_iteration + 1

			return 0, n_rounds

		start, stop = (int(value) for value in iteration_range)
		if (start, stop) == (0, 0):
			return 0, n_rounds

		if start < 0 or stop > n_rounds or start > stop:
			raise ValueError(
				f"iteration_range must satisfy 0 <= start <= stop <= {n_rounds}, "
				f"got {iteration_range}"
			)

		return start, stop

	def _margins(
		self,
		X: ArrayLike,
		base_margin: ArrayLike | None,
		iteration_range: tuple[int, int] | None,
	) -> np.ndarray:
		"""Raw scores of the samples, one column per output."""
		samples = self._as_new_samples32(X)
		start, stop = self._iteration_range(iteration_range)
		scores = self._ensemble.raw(samples, start, stop)
		margins = as_margins(base_margin, len(samples), scores.shape[1])

		return scores if margins is None else scores - self._ensemble.base + margins


def _parameter_names() -> list[str]:
	return [
		name
		for name, parameter in inspect.signature(XGBBase).parameters.items()
		if parameter.kind is inspect.Parameter.KEYWORD_ONLY
	]
