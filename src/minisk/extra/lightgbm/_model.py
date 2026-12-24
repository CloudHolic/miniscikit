"""Common base of the gradient-boosted tree models."""

import inspect
import warnings
from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._boosting.ensemble import TreeEnsemble
from minisk._boosting.importance import split_totals
from minisk._boosting.leaf_values import renew_leaves, with_values
from minisk._boosting.linear_leaves import LinearLeaves
from minisk._boosting.raw_scores import RawScores
from minisk._core.class_weights import OutputClassWeight
from minisk._core.estimator import Estimator
from minisk._core.parameters import check_choice
from minisk._trees.growth import grow_greedy
from minisk._trees.histogram import HistogramSplits
from minisk._trees.shap import tree_contributions
from minisk._trees.structure import Tree
from minisk.exceptions import NotFittedError
from minisk.extra.lightgbm._bins import Bins
from minisk.extra.lightgbm._categories import check_categories
from minisk.extra.lightgbm._constraints import SplitConstraints, split_constraints
from minisk.extra.lightgbm._dart import Dropout
from minisk.extra.lightgbm._data import (
	CategoricalFeature,
	FeatureName,
	as_init_scores,
	as_samples,
	categorical_mask,
	feature_names,
	warn_overridden,
)
from minisk.extra.lightgbm._evaluation import (
	EvalMetric,
	Evaluation,
	EvaluationSet,
	evaluation_metrics,
)
from minisk.extra.lightgbm._features import drawn
from minisk.extra.lightgbm._growth import LGBMGrowthRules
from minisk.extra.lightgbm._linear_trees import constant_leaves, fitted_leaves
from minisk.extra.lightgbm._metrics import check_metric_data
from minisk.extra.lightgbm._objectives import (
	CustomObjective,
	LGBMObjective,
	Objective,
	objective_for,
)
from minisk.extra.lightgbm._parameters import (
	ALIASES,
	LGBMParams,
	PredictionOptions,
	objective_aliases,
	prediction_options,
	resolve,
	warn_unknown,
)
from minisk.extra.lightgbm._quantization import quantized
from minisk.extra.lightgbm._renewal import percentile
from minisk.extra.lightgbm._sampling import RowSampler
from minisk.extra.lightgbm._second_order import LGBMMeasure, LGBMSecondOrder
from minisk.extra.lightgbm._splits import LGBMCategoryRules, LGBMSplitRules

IMPORTANCE_TYPES = ("split", "gain")
EARLY_STOPPED = {"binary", "multiclass", "multiclassova"}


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
	) -> None:
		params = resolve({name: getattr(self, name) for name in _parameter_names()}, self.kwargs)
		prediction_options(self.kwargs)
		check_choice("importance_type", self.importance_type, IMPORTANCE_TYPES)
		samples = as_samples(X, type(self).__name__, fitting=True)
		n_samples, n_features = samples.shape
		names, named = feature_names(feature_name, n_features)

		given = self.objective
		aliases = objective_aliases(self.kwargs)
		for alias in aliases:
			warnings.warn(
				f"Found '{alias}' in params. Will use it instead of 'objective' argument",
				UserWarning,
				stacklevel=3,
			)
		if aliases:
			given = self.kwargs[aliases[0]]
		if given is None:
			given = ("multiclass" if n_classes > 2 else "binary") if classifier else "regression"

		objective = objective_for(given, params, classifier=classifier, n_classes=n_classes)
		if params.boosting == "rf" and isinstance(objective, CustomObjective):
			raise ValueError(
				"RF mode do not support custom objective function, please use built-in objectives."
			)
		if params.linear_tree and objective.name == "regression_l1":
			raise ValueError("Cannot use regression_l1 objective when fitting linear trees.")
		labels = labels.astype(np.float32).astype(np.float64)
		targets = objective.prepare(labels)
		if weights is not None:
			weights = weights.astype(np.float32).astype(np.float64)
		used_weights = None if weights is None or (weights == 1).all() else weights
		objective.check(targets, used_weights)
		if isinstance(objective, CustomObjective):
			objective.given_weights = weights

		metrics, user_metrics = evaluation_metrics(
			eval_metric, objective, given, params, classifier=classifier
		)
		for metric in metrics:
			check_metric_data(metric, labels, weights)
		for data in eval_sets:
			self._check_width(data.samples, n_features)
		evaluation = Evaluation(metrics, user_metrics, eval_sets, objective, params)

		n_outputs = objective.n_outputs
		margins = as_init_scores(init_score, n_samples, n_outputs)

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

		self._params, self._objective, self._bins = params, objective, bins
		self._names, self._named, self._objective_given = names, named, given
		self._evaluation = evaluation
		self.n_features_in_ = n_features
		self._ensemble = TreeEnsemble(np.zeros(n_outputs))
		self._gains, self._leaf_tables = [], []

		prepared = bins.prepare(samples)
		base = np.zeros(n_outputs)

		# A tree that cannot split in the first round holds the starting score all the same.
		first_leaf = base
		if margins is None:
			first_leaf = objective.start(targets, used_weights)
			base = first_leaf if params.boost_from_average else base
			margins = np.zeros((n_samples, n_outputs))

		constraints = split_constraints(params, categorical, bins.thresholds, n_samples)
		self._boost(prepared, targets, used_weights, margins, base, first_leaf, constraints)

	def _boost(
		self,
		prepared: np.ndarray,
		targets: np.ndarray,
		weights: np.ndarray | None,
		margins: np.ndarray,
		base: np.ndarray,
		first_leaf: np.ndarray,
		constraints: SplitConstraints,
	) -> None:
		params, objective, ensemble, bins = (
			self._params,
			self._objective,
			self._ensemble,
			self._bins,
		)
		evaluation = self._evaluation
		seeds = params.seeds
		forest, dart = params.boosting == "rf", params.boosting == "dart"
		codes = bins.codes(prepared)
		scores = self._raw_scores(prepared, margins)
		linear_inputs = scores.linear_inputs
		evaluation_scores = [
			self._raw_scores(
				bins.prepare(data.samples),
				as_init_scores(data.init_score, len(data.samples), objective.n_outputs),
			)
			for data in evaluation.sets
		]
		extra_rng = np.random.default_rng(seeds.extra) if params.extra_trees else None
		split_rules = LGBMSplitRules(bins, extra_rng, quantized=params.use_quantized_grad)
		category_rules = LGBMCategoryRules(
			bins.n_categories < params.max_cat_to_onehot,
			cat_smooth=params.cat_smooth,
			cat_l2=params.cat_l2,
			max_cat_threshold=params.max_cat_threshold,
			min_data_per_group=params.min_data_per_group,
			min_samples_leaf=params.leaf_samples,
			min_weight_leaf=params.min_sum_hessian_in_leaf,
		)
		second_order = LGBMSecondOrder(
			params.lambda_l2, params.lambda_l1, params.max_delta_step, params.path_smooth
		)
		features = np.flatnonzero(bins.usable)
		positive = targets > 0 if objective.name == "binary" else None
		sampler = RowSampler(params, positive, np.random.default_rng(seeds.bagging))
		feature_rng = np.random.default_rng(seeds.feature_fraction)
		dropout = Dropout(params, np.random.default_rng(seeds.drop))
		rounding_rng = (
			np.random.default_rng(seeds.quantization) if params.stochastic_rounding else None
		)
		scale = 1.0 if forest else params.learning_rate

		for _ in range(params.num_iterations):
			iteration = ensemble.n_rounds
			starts = ensemble.round_starts
			round_weights = ensemble.weights[starts[:-1]]
			rounds = dropped = np.zeros(0, dtype=np.intp)
			if forest or iteration == 0:
				current = margins + base
			elif dart:
				rounds = dropout.choose(round_weights)
				trees = [range(starts[r], starts[r + 1]) for r in rounds.tolist()]
				dropped = np.array([tree for found in trees for tree in found], dtype=np.intp)
				current = scores.without(ensemble.weights, dropped)
			else:
				current = scores.current

			gradients, hessians = objective.gradients(targets, current, weights)
			gradients = gradients.astype(np.float32).astype(np.float64)
			hessians = hessians.astype(np.float32).astype(np.float64)
			rows, factors = sampler.rows(iteration, gradients, hessians)
			if factors is not None:
				gradients = (
					(gradients * factors[:, np.newaxis]).astype(np.float32).astype(np.float64)
				)
				hessians = (hessians * factors[:, np.newaxis]).astype(np.float32).astype(np.float64)

			searched = gradients, hessians
			if params.use_quantized_grad:
				n_levels = params.num_grad_quant_bins
				searched = (
					quantized(gradients, n_levels / 2, rounding_rng),
					quantized(hessians, n_levels, rounding_rng),
				)

			grown = []
			for output in range(objective.n_outputs):
				measure = LGBMMeasure(searched[0][:, output], searched[1][:, output], second_order)
				search = HistogramSplits(
					codes,
					bins.thresholds,
					measure,
					split_rules,
					params.leaf_samples,
					params.min_sum_hessian_in_leaf,
					bins.n_categories,
					constraints.directions,
					category_rules,
				)
				rules = LGBMGrowthRules(
					drawn(features, params.feature_fraction, feature_rng),
					constraints,
					num_leaves=params.num_leaves,
					max_depth=params.max_depth,
					min_gain=params.min_gain_to_split,
					node_fraction=params.feature_fraction_bynode,
				)
				tree, gains = grow_greedy(search, rows, rules, feature_rng)
				split_rules.route_missing(tree)
				grown.append((tree, gains, rules.leaf_table(tree)))

			# A round without a split is left out, but the next one may draw other rows or features.
			if iteration and not forest and all(tree.node_count == 1 for tree, _, _ in grown):
				if evaluation.record(self._evaluated(evaluation_scores), iteration):
					break
				continue

			weight = 1.0
			if dart:
				weight, factor = dropout.rescale(round_weights, rounds)
				ensemble.weights[dropped] *= factor

			finished: list[tuple[Tree, int | None, float]] = []
			leaf_models: list[LinearLeaves | None] = []
			for output, (tree, gains, table) in enumerate(grown):
				offset = base[output] if forest or iteration == 0 else 0.0
				if tree.node_count == 1:
					value = first_leaf[output] if forest or iteration == 0 else 0.0
					tree = with_values(tree, np.full_like(tree.value, value))
					grown_values = tree.value
				else:
					grown_values = scale * tree.value + offset
					if objective.renewal is not None:
						tree = self._renewed(
							tree, prepared, rows, targets, current[:, output], weights
						)
					elif params.use_quantized_grad and params.quant_train_renew_leaf:
						tree = _recomputed(
							tree,
							prepared,
							rows,
							gradients[:, output],
							hessians[:, output],
							second_order,
						)
					tree = with_values(tree, scale * tree.value + offset)

				leaf_model = None
				constants = grown_values[:, 0, 0]
				# Outside random forests the first round keeps constant leaves, at their values
				# before any renewal like the leaves left without a fit later on.
				constant = tree.node_count == 1 or (iteration == 0 and not forest)
				if linear_inputs is not None and constant:
					leaf_model = constant_leaves(constants)
				elif linear_inputs is not None:
					leaf_model = fitted_leaves(
						tree,
						prepared,
						linear_inputs,
						rows,
						gradients[:, output],
						hessians[:, output],
						bins.n_categories == 0,
						constants,
						linear_lambda=params.linear_lambda,
						learning_rate=scale,
						offset=offset,
					)

				finished.append((tree, output, weight))
				leaf_models.append(leaf_model)
				self._gains.append(_kept_gains(gains))
				self._leaf_tables.append(table)

			ensemble.append(finished, leaf_models)
			for found in [scores, *evaluation_scores]:
				found.update(ensemble, reweighted=len(dropped) > 0)
			if evaluation.record(self._evaluated(evaluation_scores), ensemble.n_rounds):
				break

		if evaluation.best_iteration:
			ensemble.truncate(evaluation.n_rounds[evaluation.best_iteration - 1])
			n_trees = len(ensemble.trees)
			self._gains, self._leaf_tables = self._gains[:n_trees], self._leaf_tables[:n_trees]

	def _raw_scores(self, prepared: np.ndarray, margins: np.ndarray | None) -> RawScores:
		"""Raw scores of samples used in training, starting from ``margins`` or else 0."""
		if margins is None:
			margins = np.zeros((len(prepared), self._objective.n_outputs))
		# LightGBM keeps the values that the linear models of these samples read in single
		# precision.
		linear = self._params.linear_tree
		linear_inputs = prepared.astype(np.float32).astype(np.float64) if linear else None

		return RawScores(
			prepared,
			margins,
			keep_trees=self._params.boosting == "dart",
			linear_inputs=linear_inputs,
		)

	def _evaluated(self, scores: list[RawScores]) -> list[np.ndarray]:
		if self._params.boosting != "rf":
			return [found.current for found in scores]

		# A random forest averages its trees.
		n_rounds = self._ensemble.n_rounds

		return [found.start + (found.current - found.start) / n_rounds for found in scores]

	def _renewed(
		self,
		tree: Tree,
		prepared: np.ndarray,
		rows: np.ndarray,
		targets: np.ndarray,
		scores: np.ndarray,
		weights: np.ndarray | None,
	) -> Tree:
		objective = self._objective
		alpha = float(objective.renewal or 0.0)
		residuals = targets - scores
		leaf_weights = objective.leaf_weights(targets, weights)

		def value(members: np.ndarray) -> float:
			found = None if leaf_weights is None else leaf_weights[members]
			return percentile(residuals[members], alpha, found)

		return renew_leaves(tree, prepared, rows, value)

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

		prepared = self._prepared(X)
		start, stop = self._rounds(start_iteration, num_iteration)
		ensemble = self._ensemble
		if pred_leaf:
			first, last = ensemble.round_starts[start], ensemble.round_starts[stop]
			nodes = ensemble.apply(prepared, stop)[:, first:]
			tables = self._leaf_tables[first:last]
			leaves = [table[column] for table, column in zip(tables, nodes.T, strict=True)]
			found = np.column_stack(leaves) if leaves else np.zeros((len(prepared), 0))
			return found.astype(np.int32), "leaf"

		if pred_contrib:
			return self._contributions(prepared, start, stop), "contributions"

		return self._raw(prepared, start, stop, options), "raw"

	def _raw(
		self, prepared: np.ndarray, start: int, stop: int, options: PredictionOptions
	) -> np.ndarray:
		"""Raw scores, each sample taking no more trees once its margin is large enough."""
		early_stop = options.early_stop and self._objective.name in EARLY_STOPPED
		step = options.frequency if early_stop else max(stop - start, 1)
		forest = self._params.boosting == "rf"
		raw = np.zeros((len(prepared), self._objective.n_outputs))
		totals, active = raw.copy(), np.arange(len(prepared))

		for first in range(start, stop, step):
			last = min(first + step, stop)
			totals[active] += self._ensemble.raw(prepared[active], first, last)
			# A random forest averages its trees.
			raw[active] = totals[active] / (last - start) if forest else totals[active]
			if early_stop:
				active = active[_margins(raw[active]) <= options.margin]
				if not len(active):
					break

		return raw

	def _contributions(self, prepared: np.ndarray, start: int, stop: int) -> np.ndarray:
		"""Contributions of the features and their base, one block of columns per output."""
		if self._params.linear_tree:
			raise ValueError(
				"Predicting SHAP feature contributions is not implemented for linear trees."
			)

		ensemble, width = self._ensemble, self._n_features + 1
		found = np.zeros((len(prepared), self._objective.n_outputs, width))
		players = np.arange(self._n_features)
		for index in range(ensemble.round_starts[start], ensemble.round_starts[stop]):
			tree, output = ensemble.trees[index], ensemble.outputs[index]
			added = tree_contributions(
				tree, prepared, np.asarray(tree.n_node_samples), players, self._n_features
			)
			found[:, output] += ensemble.weights[index] * added[:, 0]
		if self._params.boosting == "rf" and stop > start:
			found /= stop - start

		return found.reshape(len(prepared), -1)


def _recomputed(
	tree: Tree,
	prepared: np.ndarray,
	rows: np.ndarray,
	gradients: np.ndarray,
	hessians: np.ndarray,
	second_order: LGBMSecondOrder,
) -> Tree:
	"""``tree`` with the values of its leaves from the gradients before they were rounded."""

	def value(members: np.ndarray) -> float:
		sums = np.array([hessians[members].sum(), gradients[members].sum()])
		return float(second_order.raw_value(sums))

	return renew_leaves(tree, prepared, rows, value)


def _margins(raw: np.ndarray) -> np.ndarray:
	"""Distance of each sample from the other classes, in raw scores."""
	if raw.shape[1] == 1:
		return 2 * np.abs(raw[:, 0])

	top = np.sort(raw, axis=1)[:, -2:]

	return top[:, 1] - top[:, 0]


def _kept_gains(gains: np.ndarray) -> np.ndarray:
	# LightGBM keeps the gain of each split to 6 significant digits in single precision.
	rounded = np.array([float(f"{gain:g}") for gain in gains.tolist()])

	return rounded.astype(np.float32).astype(np.float64)


def _parameter_names() -> list[str]:
	return [
		name
		for name, parameter in inspect.signature(LGBMBase).parameters.items()
		if parameter.kind is inspect.Parameter.KEYWORD_ONLY
	]
