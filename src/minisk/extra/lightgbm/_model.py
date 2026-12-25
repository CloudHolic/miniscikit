"""Common base of the gradient-boosted tree models."""

import inspect
import warnings
from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._boosting.ensemble import TreeEnsemble
from minisk._boosting.importance import split_totals
from minisk._core.class_weights import OutputClassWeight
from minisk._core.estimator import Estimator
from minisk._core.parameters import check_choice
from minisk._ranking.groups import Groups
from minisk.exceptions import NotFittedError
from minisk.extra.lightgbm._bins import Bins
from minisk.extra.lightgbm._categories import check_categories
from minisk.extra.lightgbm._constraints import split_constraints
from minisk.extra.lightgbm._data import (
	CategoricalFeature,
	FeatureName,
	TrainingData,
	as_init_scores,
	as_samples,
	as_single,
	categorical_mask,
	feature_names,
	squeezed,
	warn_overridden,
)
from minisk.extra.lightgbm._evaluation import (
	EvalMetric,
	Evaluation,
	EvaluationSet,
	evaluation_metrics,
)
from minisk.extra.lightgbm._objectives import (
	RANKING,
	CustomObjective,
	LGBMObjective,
	Objective,
	objective_for,
)
from minisk.extra.lightgbm._parameters import (
	ALIASES,
	LGBMParams,
	objective_aliases,
	prediction_options,
	resolve,
	warn_unknown,
)
from minisk.extra.lightgbm._predictions import contributions, leaf_numbers, raw_predictions
from minisk.extra.lightgbm._ranking_objectives import ranking_objective_for
from minisk.extra.lightgbm._training import train

IMPORTANCE_TYPES = ("split", "gain")
EARLY_STOPPED = {"binary", "multiclass", "multiclassova", "lambdarank", "rank_xendcg"}


class LGBMBase(Estimator):
	"""Base of the models that add up trees grown leaf by leaf on the gradients of an objective."""

	_ensemble: TreeEnsemble
	_gains: list[np.ndarray]
	_leaf_tables: list[np.ndarray]
	_objective: LGBMObjective
	_evaluation: Evaluation
	_params: LGBMParams
	_bins: Bins
	_names: list[str]
	_named: bool
	_objective_given: Objective
	_n_features: int

	def __init__(
		self,
		*,
		boosting_type: str = "gbdt",
		num_leaves: int = 31,
		max_depth: int = -1,
		learning_rate: float = 0.1,
		n_estimators: int = 100,
		subsample_for_bin: int = 200000,
		objective: Objective = None,
		class_weight: OutputClassWeight = None,
		min_split_gain: float = 0.0,
		min_child_weight: float = 0.001,
		min_child_samples: int = 20,
		subsample: float = 1.0,
		subsample_freq: int = 0,
		colsample_bytree: float = 1.0,
		reg_alpha: float = 0.0,
		reg_lambda: float = 0.0,
		random_state: int | np.random.RandomState | np.random.Generator | None = None,
		importance_type: str = "split",
		**kwargs: Any,
	) -> None:
		self.boosting_type = boosting_type
		self.num_leaves = num_leaves
		self.max_depth = max_depth
		self.learning_rate = learning_rate
		self.n_estimators = n_estimators
		self.subsample_for_bin = subsample_for_bin
		self.objective = objective
		self.class_weight = class_weight
		self.min_split_gain = min_split_gain
		self.min_child_weight = min_child_weight
		self.min_child_samples = min_child_samples
		self.subsample = subsample
		self.subsample_freq = subsample_freq
		self.colsample_bytree = colsample_bytree
		self.reg_alpha = reg_alpha
		self.reg_lambda = reg_lambda
		self.random_state = random_state
		self.importance_type = importance_type
		self.kwargs = kwargs

	def __repr__(self) -> str:
		defaults = {
			name: parameter.default
			for name, parameter in inspect.signature(LGBMBase).parameters.items()
			if parameter.kind is inspect.Parameter.KEYWORD_ONLY
		}
		changed = [
			f"{name}={value!r}"
			for name, value in sorted(self.get_params().items())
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

	@property
	def n_features_(self) -> int:
		"""Number of features seen in fitting."""
		return self._fitted("n_features")._n_features

	@property
	def n_features_in_(self) -> int:
		"""Number of features seen in fitting."""
		return self._fitted("n_features_in")._n_features

	@n_features_in_.setter
	def n_features_in_(self, n_features: int) -> None:
		self._n_features = n_features

	@property
	def feature_name_(self) -> list[str]:
		"""Name of each feature."""
		return list(self._fitted("feature_name")._names)

	@property
	def feature_names_in_(self) -> np.ndarray:
		"""Names of the features given to ``fit``."""
		self._fitted("feature_names_in_")
		if not self._named:
			raise AttributeError(
				f"'{type(self).__name__}' object has no attribute 'feature_names_in_'. The "
				"training data did not have feature names (e.g. was a numpy array rather than a "
				"pandas DataFrame)."
			)

		return np.array(self._names)

	@property
	def objective_(self) -> Objective:
		"""Objective that the model was fitted with, as it was given."""
		return self._fitted("objective")._objective_given

	@property
	def n_estimators_(self) -> int:
		"""Number of rounds of trees kept."""
		return self._fitted("n_estimators")._ensemble.n_rounds

	@property
	def n_iter_(self) -> int:
		"""Number of rounds of trees kept."""
		return self._fitted("n_iter")._ensemble.n_rounds

	@property
	def best_iteration_(self) -> int:
		"""Round with the best score under early stopping, counting from 1, else 0."""
		if not hasattr(self, "_ensemble"):
			raise NotFittedError(
				"No best_iteration found. Need to call fit with early_stopping callback beforehand."
			)

		return self._evaluation.best_iteration

	@property
	def best_score_(self) -> dict[str, dict[str, float]]:
		"""Score of each metric on each evaluation set at the best round."""
		return self._fitted("best_score")._evaluation.best_score

	@property
	def evals_result_(self) -> dict[str, dict[str, list[float]]]:
		"""Values of each metric on each evaluation set after each round."""
		if not hasattr(self, "_ensemble"):
			raise NotFittedError("No results found. Need to call fit with eval_set beforehand.")

		return self._evaluation.results

	@property
	def feature_importances_(self) -> np.ndarray:
		"""Number of splits or total gain of each feature, as ``importance_type`` says."""
		self._fitted("feature_importances")
		check_choice("importance_type", self.importance_type, IMPORTANCE_TYPES)
		counts, gains, _ = split_totals(self._ensemble.trees, self._gains, self._n_features)

		return counts.astype(np.int32) if self.importance_type == "split" else gains

	def predict(
		self,
		X: ArrayLike,
		raw_score: bool = False,
		start_iteration: int = 0,
		num_iteration: int | None = None,
		pred_leaf: bool = False,
		pred_contrib: bool = False,
		validate_features: bool = False,
		**kwargs: Any,
	) -> np.ndarray:
		"""Predictions, or raw scores, leaves or contributions as the flags ask."""
		found, kind = self._predicted(
			X,
			start_iteration,
			num_iteration,
			pred_leaf=pred_leaf,
			pred_contrib=pred_contrib,
			kwargs=kwargs,
		)
		if kind != "raw":
			return found

		return squeezed(found if raw_score else self._objective.transform(found))

	def _fit(
		self,
		X: ArrayLike,
		labels: np.ndarray,
		weights: np.ndarray | None,
		*,
		classifier: bool,
		n_classes: int,
		init_score: ArrayLike | None,
		feature_name: FeatureName,
		categorical_feature: CategoricalFeature,
		eval_metric: EvalMetric,
		eval_sets: list[EvaluationSet],
		groups: Groups | None = None,
		eval_at: ArrayLike | None = None,
	) -> None:
		values = {name: getattr(self, name) for name in _parameter_names()}
		params = resolve(values | {"eval_at": eval_at}, self.kwargs)
		prediction_options(self.kwargs)
		check_choice("importance_type", self.importance_type, IMPORTANCE_TYPES)
		samples = as_samples(X, type(self).__name__, fitting=True)
		n_samples, n_features = samples.shape
		names, named = feature_names(feature_name, n_features)

		objective, given = self._objective_of(params, classifier, n_classes, groups)
		labels = as_single(labels)
		targets = objective.prepare(labels)
		if weights is not None:
			weights = as_single(weights)
		used_weights = None if weights is None or (weights == 1).all() else weights
		objective.check(targets, used_weights)
		if isinstance(objective, CustomObjective):
			objective.given_weights = weights
			objective.group_sizes = None if groups is None else groups.sizes.astype(np.int32)

		metrics, user_metrics = evaluation_metrics(
			eval_metric, objective, given, params, classifier=classifier, ranks=groups is not None
		)
		for metric in metrics:
			metric.check(labels, weights, groups)
		for data in eval_sets:
			self._check_width(data.samples, n_features)
		evaluation = Evaluation(metrics, user_metrics, eval_sets, objective, params)

		init_scores = as_init_scores(init_score, n_samples, objective.n_outputs)
		categorical = categorical_mask(
			categorical_feature, params.categorical_feature, names, named=named
		)
		warn_overridden(
			categorical_feature,
			[alias for alias in ALIASES["categorical_feature"] if alias in self.kwargs],
		)
		check_categories(samples, categorical)
		bins = Bins(
			samples,
			categorical,
			params,
			self._max_bins(params, n_features),
			np.random.default_rng(params.seeds.data_random),
		)

		constraints = split_constraints(params, categorical, bins.thresholds, n_samples)
		trained = train(
			TrainingData(samples, targets, used_weights, init_scores, groups),
			bins,
			params,
			objective,
			constraints,
			evaluation,
		)

		self._params, self._objective, self._bins = params, objective, bins
		self._names, self._named, self._objective_given = names, named, given
		self._evaluation = evaluation
		self.n_features_in_ = n_features
		self._ensemble = trained.ensemble
		self._gains, self._leaf_tables = trained.gains, trained.leaf_tables

	def _objective_of(
		self, params: LGBMParams, classifier: bool, n_classes: int, groups: Groups | None
	) -> tuple[LGBMObjective, Objective]:
		"""Objective of the model, and the name or function that it was given by."""
		given = self.objective
		aliases = objective_aliases(self.kwargs)
		for alias in aliases:
			warnings.warn(
				f"Found '{alias}' in params. Will use it instead of 'objective' argument",
				UserWarning,
				stacklevel=4,
			)
		if aliases:
			given = self.kwargs[aliases[0]]

		if given is None and classifier:
			given = "multiclass" if n_classes > 2 else "binary"
		elif given is None:
			given = "regression" if groups is None else "lambdarank"

		if params.bagging_by_query and params.bagging and groups is None:
			raise ValueError("bagging_by_query needs groups, which only a ranker takes")

		name = given.lower() if isinstance(given, str) else given
		if groups is not None and isinstance(name, str) and name in RANKING:
			objective = ranking_objective_for(name, params, groups)
		else:
			objective = objective_for(name, params, classifier=classifier, n_classes=n_classes)

		if params.boosting == "rf" and isinstance(objective, CustomObjective):
			raise ValueError(
				"RF mode do not support custom objective function, please use built-in objectives."
			)
		if params.linear_tree and objective.name == "regression_l1":
			raise ValueError("Cannot use regression_l1 objective when fitting linear trees.")

		return objective, given

	def _max_bins(self, params: LGBMParams, n_features: int) -> np.ndarray:
		given = params.max_bin_by_feature
		if given is None:
			return np.full(n_features, params.max_bin)

		values = np.asarray(given)
		if values.shape != (n_features,) or values.dtype.kind not in "iu" or (values <= 1).any():
			raise ValueError(
				f"max_bin_by_feature must be {n_features} integers greater than 1, got {given!r}"
			)

		return values.astype(np.int64)

	def _fitted(self, name: str) -> Self:
		if not hasattr(self, "_ensemble"):
			raise NotFittedError(f"No {name} found. Need to call fit beforehand.")

		return self

	def _prepared(self, X: ArrayLike) -> np.ndarray:
		if not hasattr(self, "_ensemble"):
			raise NotFittedError("Estimator not fitted, call fit before exploiting the model.")

		samples = as_samples(X, type(self).__name__, fitting=False)
		self._check_width(samples, self._n_features)
		if self._named:
			warnings.warn(
				f"X does not have valid feature names, but {type(self).__name__} was fitted with "
				"feature names",
				UserWarning,
				stacklevel=4,
			)

		return self._bins.prepare(samples)

	def _check_width(self, samples: np.ndarray, n_features: int) -> None:
		if samples.shape[1] != n_features:
			raise ValueError(
				f"X has {samples.shape[1]} features, but {type(self).__name__} is expecting "
				f"{n_features} features as input."
			)

	def _rounds(self, start_iteration: int, num_iteration: int | None) -> tuple[int, int]:
		n_rounds = self._ensemble.n_rounds
		start = min(max(int(start_iteration), 0), n_rounds)
		if num_iteration is None or num_iteration <= 0:
			return start, n_rounds

		return start, min(start + int(num_iteration), n_rounds)

	def _predicted(
		self,
		X: ArrayLike,
		start_iteration: int,
		num_iteration: int | None,
		*,
		pred_leaf: bool,
		pred_contrib: bool,
		kwargs: dict[str, Any],
	) -> tuple[np.ndarray, str]:
		"""Raw scores, leaves or contributions of the samples, and which of them it is."""
		warn_unknown(kwargs)
		options = prediction_options(self.kwargs | kwargs)
		if pred_leaf and pred_contrib:
			raise ValueError("pred_leaf and pred_contrib cannot be used together")

		samples = self._prepared(X)
		rounds = self._rounds(start_iteration, num_iteration)
		# A random forest averages its trees.
		averaged = self._params.boosting == "rf"
		if pred_leaf:
			return leaf_numbers(self._ensemble, self._leaf_tables, samples, rounds), "leaf"

		if pred_contrib:
			if self._params.linear_tree:
				raise ValueError(
					"Predicting SHAP feature contributions is not implemented for linear trees."
				)

			found = contributions(self._ensemble, samples, rounds, averaged=averaged)
			return found, "contributions"

		stops_early = options.early_stop and self._objective.name in EARLY_STOPPED
		raw = raw_predictions(
			self._ensemble,
			samples,
			rounds,
			averaged=averaged,
			early_stop=options if stops_early else None,
		)

		return raw, "raw"


def _parameter_names() -> list[str]:
	return [
		name
		for name, parameter in inspect.signature(LGBMBase).parameters.items()
		if parameter.kind is inspect.Parameter.KEYWORD_ONLY
	]
