"""Common base of the models."""

import copy
import inspect
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.estimator import Estimator
from minisk._core.inputs import as_flag, as_integer, as_member, as_real
from minisk._core.parameters import check_choice
from minisk.exceptions import NotFittedError
from minisk.extra.catboost._actual_parameters import actual_parameters
from minisk.extra.catboost._custom import CustomObjective
from minisk.extra.catboost._data import (
	Samples,
	TrainingData,
	as_baseline,
	as_samples,
	as_table,
	as_weights,
	categorical_indices,
	training_data,
)
from minisk.extra.catboost._descriptions import Description
from minisk.extra.catboost._evaluation import EvalSets, History, evaluation_pairs, evaluation_sets
from minisk.extra.catboost._feature_groups import FeatureGroups, feature_groups
from minisk.extra.catboost._group_data import (
	GroupArguments,
	as_group_weights,
	as_groups,
	eval_group_ids,
)
from minisk.extra.catboost._holdout import held_rows
from minisk.extra.catboost._importance import (
	EFstrType,
	loss_changes,
	prediction_changes,
	prediction_difference,
	split_interactions,
)
from minisk.extra.catboost._labels import Labels
from minisk.extra.catboost._loss_traits import PROBABILITY
from minisk.extra.catboost._metrics import Task, metric_of_loss, metrics_for
from minisk.extra.catboost._objectives import Objective, check_targets, objective_for
from minisk.extra.catboost._parameters import (
	CatBoostParams,
	DataKind,
	canonical,
	hold_out,
	resolve,
	with_fit_settings,
)
from minisk.extra.catboost._predictions import chances, predictions
from minisk.extra.catboost._sage import sage_values
from minisk.extra.catboost._shap import (
	EShapCalcType,
	by_feature,
	contributions_against,
	feature_interactions,
	group_contributions,
	rescaled_contributions,
)
from minisk.extra.catboost._trained_model import TrainedModel
from minisk.extra.catboost._training import train
from minisk.extra.catboost._uncertainty import ensemble_predictions

type Data = ArrayLike | tuple[ArrayLike, ArrayLike]


@dataclass
class Fitted:
	"""All that training leaves in a model."""

	model: TrainedModel
	params: CatBoostParams
	loss_name: str | None
	task: Task
	# Conversion of targets to those that training takes.
	convert: Callable[[ArrayLike, int], np.ndarray]
	classes: np.ndarray | None
	multipliers: np.ndarray | None
	categorical: tuple[int, ...]
	n_features: int
	given: Mapping[str, Any]
	history: History
	eval_scores: list[np.ndarray]
	# Names of the features, and those that are still listed.
	names: list[str]
	listed: list[int]


class CatBoostBase(Estimator):
	"""Base of the models that add up trees with one question for each level by default."""

	_given: dict[str, Any]
	_fitted: Fitted | None
	# Probability above which a sample is of the second class or has a label.
	_threshold = 0.5

	def get_params(self, deep: bool = True) -> dict[str, Any]:
		"""Parameters that were given."""
		return dict(self._given)

	def set_params(self, **params: Any) -> Self:
		"""Set parameters of a model that is not fitted."""
		if self._fitted is not None:
			raise ValueError("You can't change params of fitted model.")

		self._given |= params

		return self

	def get_param(self, key: str) -> Any:
		"""Value that was given for a parameter, if any."""
		return self._given.get(key)

	def __repr__(self) -> str:
		given = ", ".join(f"{name}={value!r}" for name, value in sorted(self._given.items()))

		return f"{type(self).__name__}({given})"

	def copy(self) -> Self:
		"""Copy of the model with all that it has learned."""
		return copy.deepcopy(self)

	def is_fitted(self) -> bool:
		"""Whether the model is trained."""
		return self._fitted is not None

	@property
	def tree_count_(self) -> int | None:
		"""Number of trees."""
		return None if self._fitted is None else self._fitted.model.ensemble.n_rounds

	@property
	def learning_rate_(self) -> float | None:
		"""Learning rate that training used."""
		return None if self._fitted is None else self._fitted.params.learning_rate

	@property
	def random_seed_(self) -> int | None:
		"""Seed that training used."""
		return None if self._fitted is None else self._fitted.params.random_seed

	@property
	def classes_(self) -> np.ndarray | None:
		"""Classes in the order of the outputs, none for a regressor."""
		if self._fitted is None:
			return None

		classes = self._fitted.classes

		return np.array([], dtype=object) if classes is None else classes

	def get_n_features_in(self) -> int:
		"""Number of features seen in fitting."""
		return 0 if self._fitted is None else self._fitted.n_features

	@property
	def feature_names_(self) -> list[str] | None:
		"""Names of the features, which are their numbers unless they are set."""
		if self._fitted is None:
			return None

		return [self._fitted.names[feature] for feature in self._fitted.listed]

	@property
	def best_iteration_(self) -> int | None:
		"""Iteration with the best value of the decisive metric on the last evaluation set."""
		return None if self._fitted is None else self._fitted.history.best_iteration

	def get_best_iteration(self) -> int | None:
		"""Iteration with the best value of the decisive metric on the last evaluation set."""
		return self.best_iteration_

	@property
	def best_score_(self) -> dict[str, dict[str, float]]:
		"""Best value of each metric on each set."""
		return {} if self._fitted is None else copy.deepcopy(self._fitted.history.best_scores)

	def get_best_score(self) -> dict[str, dict[str, float]]:
		"""Best value of each metric on each set."""
		return self.best_score_

	@property
	def evals_result_(self) -> dict[str, dict[str, list[float]]]:
		"""Values of each metric on each set during the training."""
		return {} if self._fitted is None else copy.deepcopy(self._fitted.history.values)

	def get_evals_result(self) -> dict[str, dict[str, list[float]]]:
		"""Values of each metric on each set during the training."""
		return self.evals_result_

	def get_test_evals(self) -> list[list[list[float]]]:
		"""Raw scores of each evaluation set at the end of the training, one list per output."""
		scores = self._checked().eval_scores
		if not scores:
			raise ValueError("The model has been trained without an eval set.")

		return [raw.T.tolist() for raw in scores]

	def get_test_eval(self) -> list[float] | list[list[float]]:
		"""Raw scores of the only evaluation set at the end of the training."""
		found = self.get_test_evals()
		if len(found) > 1:
			raise ValueError("With multiple eval sets use 'get_test_evals()'")

		return found[0][0] if len(found[0]) == 1 else found[0]

	def get_all_params(self) -> dict[str, Any]:
		"""Values that training used for all the parameters."""
		fitted = self._checked()

		return actual_parameters(
			fitted.params, fitted.given, fitted.categorical, fitted.classes, fitted.multipliers
		)

	def get_cat_feature_indices(self) -> list[int]:
		"""Indices of the categorical features."""
		return list(self._checked().categorical)

	def get_borders(self) -> dict[int, list[float]]:
		"""Borders of each numerical feature that the trees use."""
		fitted = self._checked()
		found = fitted.model.used_borders()

		return {
			feature: found.get(feature, [])
			for feature in fitted.listed
			if feature not in fitted.categorical
		}

	def get_tree_leaf_counts(self) -> np.ndarray:
		"""Number of leaves of each tree."""
		nodes = [] if self._fitted is None else self._fitted.model.leaf_nodes

		return np.array([len(leaves) for leaves in nodes], dtype=np.uint32)

	def get_leaf_values(self) -> np.ndarray:
		"""Values of all the leaves by tree, leaf and output."""
		parts = [] if self._fitted is None else self._fitted.model.leaf_values()

		return np.concatenate([np.zeros(0), *(values.ravel() for values in parts)])

	def get_leaf_weights(self) -> np.ndarray:
		"""Weight of the training samples in each leaf by tree and leaf."""
		parts = [] if self._fitted is None else self._fitted.model.leaf_weights()

		return np.concatenate([np.zeros(0), *parts])

	def set_leaf_values(self, new_leaf_values: np.ndarray) -> None:
		"""Replace the values of all the leaves, given by tree, leaf and output."""
		model = self._checked().model
		values = np.asarray(new_leaf_values)
		size = sum(part.size for part in model.leaf_values())
		if values.dtype.kind not in "biuf" or values.shape != (size,):
			raise ValueError(
				f"leaf values must be {size} numbers in one dimension, got {values.dtype} in an "
				f"array of shape {values.shape}"
			)

		model.set_leaf_values(values.astype(np.float64))

	def get_scale_and_bias(self) -> tuple[float, float | list[float]]:
		"""Factor of the leaf values, and what is added to their sum."""
		if self._fitted is None:
			return 1.0, 0.0

		model = self._fitted.model
		bias = model.ensemble.base.tolist()

		return model.scale, bias[0] if len(bias) == 1 else bias

	def set_scale_and_bias(self, scale: float, bias: list[float]) -> None:
		"""Set the factor of the leaf values, and what is added to their sum for each output."""
		model = self._checked().model
		n_outputs = len(model.ensemble.base)
		if not isinstance(bias, list) or len(bias) != n_outputs:
			raise ValueError(f"bias must be a list of {n_outputs} numbers, got {bias!r}")

		model.scale = as_real("scale", scale)
		model.ensemble.base = np.array([as_real("bias", number) for number in bias])

	def set_feature_names(self, feature_names: list[str]) -> None:
		"""Name the features."""
		fitted = self._checked()
		names = [str(name) for name in feature_names]
		if len(names) != fitted.n_features:
			raise ValueError(f"Expected {fitted.n_features} feature names, got {len(names)}")

		fitted.names = names

	def drop_unused_features(self) -> None:
		"""Leave the features that no tree uses out of the lists of features and borders."""
		fitted = self._checked()
		used = fitted.model.used_features()
		fitted.listed = [feature for feature in fitted.listed if feature in used]

	def shrink(self, ntree_end: int, ntree_start: int = 0) -> None:
		"""Keep only the trees in ``[ntree_start, ntree_end)``."""
		model = self._checked().model
		start, stop = as_integer("ntree_start", ntree_start), as_integer("ntree_end", ntree_end)
		if not 0 <= start < stop <= model.ensemble.n_rounds:
			raise ValueError(
				f"Empty or invalid tree range [{start}, {stop}) of {model.ensemble.n_rounds} trees"
			)

		model.keep(start, stop)

	def calc_leaf_indexes(
		self, data: ArrayLike, ntree_start: int = 0, ntree_end: int = 0
	) -> np.ndarray:
		"""Number of the leaf that each sample reaches in each tree."""
		model = self._checked().model
		samples, _ = self._new_samples(data)
		start, stop = self._tree_range(ntree_start, ntree_end)
		matrix = model.matrix(samples)
		found = np.empty((len(samples), stop - start), dtype=np.uint32)
		for place, index in enumerate(range(start, stop)):
			found[:, place] = model.leaves(index, matrix)

		return found

	def iterate_leaf_indexes(
		self, data: ArrayLike, ntree_start: int = 0, ntree_end: int = 0
	) -> Iterator[np.ndarray]:
		"""Numbers of the leaves that each sample reaches, one sample at a time."""
		return iter(self.calc_leaf_indexes(data, ntree_start, ntree_end))

	def virtual_ensembles_predict(
		self,
		data: ArrayLike,
		prediction_type: str = "VirtEnsembles",
		ntree_end: int = 0,
		virtual_ensembles_count: int = 10,
	) -> np.ndarray:
		"""Raw scores of models cut from this one, or the uncertainty that they show."""
		fitted = self._checked()
		samples, one_row = self._new_samples(data)
		found = ensemble_predictions(
			fitted.model,
			samples,
			self._tree_range(0, ntree_end)[1],
			as_integer("virtual_ensembles_count", virtual_ensembles_count, low=1),
			prediction_type,
			fitted.loss_name,
			classifies=fitted.classes is not None,
		)

		return found[0] if one_row else found

	@property
	def feature_importances_(self) -> np.ndarray | None:
		"""Percent of each feature in how much the predictions change with it."""
		return None if self._fitted is None else self.get_feature_importance()

	def get_feature_importance(
		self,
		data: Data | None = None,
		type: EFstrType | str = EFstrType.FeatureImportance,
		*,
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
		fitted = self._checked()
		model, kind = fitted.model, as_member("type", type, EFstrType)
		groups = feature_groups(model.columns.columns, fitted.n_features)
		if kind is EFstrType.Interaction:
			return split_interactions(model, fitted.n_features)
		if data is None:
			if kind in (EFstrType.PredictionValuesChange, EFstrType.FeatureImportance):
				return prediction_changes(model, model.leaf_weights(), fitted.n_features)
			raise ValueError(f"{kind.name} needs data")

		explained, has_labels = self._explained(data, sample_weight, baseline)
		if kind in (EFstrType.LossFunctionChange, EFstrType.SageValues) and not has_labels:
			raise ValueError(f"{kind.name} needs data=(X, y) with the targets")

		match kind:
			case EFstrType.LossFunctionChange:
				return loss_changes(model, explained, groups, metric_of_loss(fitted.task))
			case EFstrType.PredictionDiff:
				if len(explained.samples) != 2 or fitted.categorical or fitted.task.n_outputs > 1:
					raise ValueError(
						"PredictionDiff needs two samples, and a model with one output and "
						"without categorical features"
					)
				return prediction_difference(model, explained.samples)
			case EFstrType.SageValues:
				return sage_values(
					model,
					explained,
					metric_of_loss(fitted.task),
					n_rounds=as_integer("sage_n_samples", sage_n_samples, low=1),
					batch_size=as_integer("sage_batch_size", sage_batch_size, low=1),
					stops_early=as_flag("sage_detect_convergence", sage_detect_convergence),
					rng=np.random.default_rng(fitted.params.random_seed),
				)
			case EFstrType.ShapValues | EFstrType.ShapInteractionValues:
				check_choice("shap_mode", shap_mode, ("Auto", "UsePreCalc", "NoPreCalc"))
				way = as_member("shap_calc_type", shap_calc_type, EShapCalcType)
				if kind is EFstrType.ShapValues:
					found = self._shap_values(
						explained, groups, way, model_output, reference_data, has_labels
					)
				elif way is not EShapCalcType.Regular or reference_data is not None:
					raise ValueError(
						"Only 'Regular' SHAP without reference_data is supported for "
						"ShapInteractionValues"
					)
				else:
					found = feature_interactions(model, explained.samples, groups)
					found = self._chosen(found, interaction_indices)
				return found[:, 0] if fitted.task.n_outputs == 1 else found

		return prediction_changes(
			model,
			model.leaf_covers(explained.samples, explained.targets.weights),
			fitted.n_features,
		)

	def _explained(
		self, data: Data, sample_weight: ArrayLike | None, baseline: ArrayLike | None
	) -> tuple[TrainingData, bool]:
		"""Samples to explain with all that is given of them, and whether that has the targets."""
		fitted = self._checked()
		X, y = data if isinstance(data, tuple) else (data, None)
		samples, _ = self._new_samples(X)
		n_samples, multipliers = len(samples), fitted.multipliers
		if y is None:
			targets, multipliers = np.zeros((n_samples, fitted.task.n_targets)), None
		else:
			targets = fitted.convert(y, n_samples)
		if targets.shape[1] != fitted.task.n_targets:
			raise ValueError(f"Expected {fitted.task.n_targets} targets, got {targets.shape[1]}")

		found = training_data(
			samples,
			targets,
			as_weights(sample_weight, n_samples),
			multipliers,
			as_baseline(baseline, n_samples, fitted.task.n_outputs),
		)

		return found, y is not None

	def _shap_values(
		self,
		explained: TrainingData,
		groups: FeatureGroups,
		way: EShapCalcType,
		model_output: str,
		reference_data: Data | None,
		has_labels: bool,
	) -> np.ndarray:
		"""Contributions of the features to each output of each sample, and last their base."""
		fitted = self._checked()
		model, samples = fitted.model, explained.samples
		check_choice("model_output", model_output, ("Raw", "Probability", "LossFunction"))
		if model_output != "Raw" and reference_data is None:
			raise ValueError(f"model_output={model_output!r} needs reference_data")

		if reference_data is None:
			found = group_contributions(model, samples, groups, way)
		else:
			reference = self._explained(reference_data, None, None)[0].samples
			match model_output:
				case "Raw":
					found = contributions_against(model, samples, reference, groups)
				case "Probability":
					if fitted.classes is None:
						raise ValueError("Probabilities need a model that classifies")
					found = rescaled_contributions(
						model, samples, reference, groups, partial(chances, loss=fitted.loss_name)
					)
				case _:
					if not has_labels or fitted.task.n_outputs > 1:
						raise ValueError(
							"model_output='LossFunction' needs data=(X, y) with the targets, and "
							"a model with one output"
						)
					loss = partial(metric_of_loss(fitted.task).of_each, explained.targets.y)
					found = rescaled_contributions(model, samples, reference, groups, loss)

		found = by_feature(found, groups)

		# The other output is not a prediction but the logarithm of its deviation.
		return found[:, :1] if fitted.loss_name == "RMSEWithUncertainty" else found

	def _chosen(self, found: np.ndarray, indices: list[int | str] | None) -> np.ndarray:
		"""Interactions of all the features, or of only the two that are given."""
		if indices is None:
			return found
		if not isinstance(indices, list) or len(indices) != 2:
			raise ValueError(f"interaction_indices must be a list of two features, got {indices!r}")

		names, last = self._checked().names, found.shape[-1] - 1
		pair = []
		for given in indices:
			if isinstance(given, str) and given not in names:
				raise ValueError(f"No feature is named {given!r}")
			number = names.index(given) if isinstance(given, str) else given
			pair.append(as_integer("interaction_indices", number, low=0, high=last - 1))

		kept = [*dict.fromkeys(pair), last]
		chosen = found[:, :, kept][:, :, :, kept]
		if len(kept) == 3:
			chosen[:, :, [0, 1], [0, 1]] = 0

		return chosen

	def _fit(
		self,
		X: ArrayLike,
		y: ArrayLike | None,
		cat_features: list[int] | np.ndarray | None,
		sample_weight: ArrayLike | None,
		baseline: ArrayLike | None,
		eval_set: EvalSets | None,
		settings: Mapping[str, Any],
		grouping: GroupArguments | None = None,
	) -> Self:
		"""Train on the samples, where the ``settings`` of this call take precedence."""
		if y is None:
			raise ValueError("y must be given")

		known = list(inspect.signature(type(self)).parameters)
		given = with_fit_settings(canonical(self._given, known), settings)
		table = as_table(X, one_row=False)
		categorical = self._categorical(
			given.get("cat_features"), cat_features, np.shape(table)[-1]
		)
		samples = as_samples(table, categorical)
		weights = as_weights(sample_weight, len(samples))

		grouping = grouping or GroupArguments()
		groups = as_groups("group_id", grouping.group_id, len(samples))
		group_weights = as_group_weights(grouping.group_weight, groups)
		if weights is not None and group_weights is not None:
			raise ValueError("Only one of sample_weight and group_weight may be given")

		labels = self._labels(y, len(samples), weights, given)
		weighted = weights is not None or labels.multipliers is not None
		objective = _objective(labels, weighted=weighted)
		data = training_data(
			samples,
			labels.targets,
			weights if group_weights is None else group_weights,
			labels.multipliers,
			as_baseline(baseline, len(samples), objective.n_outputs),
			groups,
		)

		held, eval_sets = hold_out(given), evaluation_pairs(eval_set)
		if held.fraction and eval_sets:
			raise ValueError("Both eval_fraction and eval_set specified")
		if baseline is not None and eval_sets:
			raise ValueError("Baseline should be provided for all the sets or for none of them")

		eval_ids = eval_group_ids(
			grouping.eval_group_id, several=isinstance(eval_set, list), n_sets=len(eval_sets)
		)
		others = evaluation_sets(eval_sets, eval_ids, labels, categorical, samples.n_features)
		loss_name = labels.loss.name if isinstance(labels.loss, Description) else None

		if held.fraction:
			by_class = labels.classes is not None and loss_name not in PROBABILITY
			strata = labels.targets[:, 0] if by_class and labels.targets.shape[1] == 1 else None
			chosen = held_rows(held, data.targets, strata)
			data, others = data.rows(~chosen), {"validation": data.rows(chosen)}

		first = next(iter(others.values()), None)
		kind = DataKind(
			n_rows=len(data.samples),
			categorical=samples.categorical,
			has_baseline=baseline is not None,
			has_eval=first is not None,
			eval_varies=first is not None and not _is_constant(first.targets.y).all(),
			has_groups=groups is not None,
		)
		params = resolve(given, labels.loss, kind)

		if loss_name is not None:
			check_targets(loss_name, data.targets.y)

		if _is_constant(data.targets.y).any() and not params.allow_const_label:
			raise ValueError("All train targets are equal")

		task = Task(
			labels.loss,
			objective.n_outputs,
			data.targets.y.shape[1],
			labels.classes is not None,
			weighted,
		)
		metrics = metrics_for(task, given.get("eval_metric"), given.get("custom_metric"))
		self.n_features_in_ = samples.n_features
		result = train(data, others, params, objective, metrics)
		self._fitted = Fitted(
			result.model,
			params,
			loss_name,
			task,
			labels.convert,
			labels.classes,
			labels.multipliers,
			categorical,
			samples.n_features,
			given,
			result.history,
			result.eval_scores,
			[str(feature) for feature in range(samples.n_features)],
			list(range(samples.n_features)),
		)

		return self

	def _labels(
		self,
		y: ArrayLike,
		n_samples: int,
		weights: np.ndarray | None,
		given: Mapping[str, Any],
	) -> Labels:
		"""Targets of the samples with the loss to train."""
		raise NotImplementedError

	def _categorical(self, given: object, passed: object, n_features: int) -> tuple[int, ...]:
		"""Categorical features from the constructor or from ``fit``, which must agree."""
		found = [categorical_indices(value, n_features) for value in (given, passed)]
		if given is not None and passed is not None and found[0] != found[1]:
			raise ValueError(
				f"categorical features in the model are set to {list(found[0])}. categorical "
				f"features passed to fit function are set to {list(found[1])}"
			)

		return found[0] or found[1]

	def _checked(self) -> Fitted:
		if self._fitted is None:
			raise NotFittedError(
				"There is no trained model to use. Use fit() to train model. Then use this method."
			)

		return self._fitted

	def _new_samples(self, data: ArrayLike) -> tuple[Samples, bool]:
		"""Samples to predict, and whether they are a single one that was given as a row."""
		fitted = self._checked()
		table = as_table(data, one_row=True)
		samples = as_samples(table, fitted.categorical)
		if samples.n_features != fitted.n_features:
			raise ValueError(f"Expected {fitted.n_features} features, got {samples.n_features}")
		fitted.model.bins.check(samples)

		return samples, np.ndim(data) == 1

	def _tree_range(self, start: int, stop: int) -> tuple[int, int]:
		n_trees = self._checked().model.ensemble.n_rounds
		stop = stop or n_trees
		if not 0 <= start < stop <= n_trees:
			raise ValueError(f"Empty or invalid tree range [{start}, {stop}) of {n_trees} trees")

		return start, stop

	def _predict(
		self, data: ArrayLike, prediction_type: str, ntree_start: int, ntree_end: int
	) -> np.ndarray:
		samples, one_row = self._new_samples(data)
		start, stop = self._tree_range(ntree_start, ntree_end)
		found = self._converted(self._checked().model.raw(samples, start, stop), prediction_type)

		return found[0] if one_row else found

	def _staged(
		self,
		data: ArrayLike,
		prediction_type: str,
		ntree_start: int,
		ntree_end: int,
		eval_period: int,
	) -> Iterator[np.ndarray]:
		model = self._checked().model
		samples, one_row = self._new_samples(data)
		start, stop = self._tree_range(ntree_start, ntree_end)
		if eval_period < 1:
			raise ValueError(f"eval_period must be at least 1, got {eval_period}")

		matrix = model.matrix(samples)
		raw = np.zeros((len(samples), len(model.ensemble.base)))
		if not start:
			raw += model.ensemble.base
		for index in range(start, stop):
			raw += model.added(index, matrix)
			if (index + 1 - start) % eval_period == 0 or index + 1 == stop:
				found = self._converted(raw.copy(), prediction_type)
				yield found[0] if one_row else found

	def _converted(self, raw: np.ndarray, prediction_type: str) -> np.ndarray:
		fitted = self._checked()

		return predictions(raw, prediction_type, fitted.loss_name, fitted.classes, self._threshold)


def _objective(labels: Labels, *, weighted: bool) -> Objective:
	loss, n_targets = labels.loss, labels.targets.shape[1]
	if isinstance(loss, Description):
		return objective_for(loss, n_targets, labels.n_outputs)

	return CustomObjective(loss, labels.n_outputs, weighted=weighted)


def _is_constant(targets: np.ndarray) -> np.ndarray:
	"""Whether each column of the ``targets`` holds a single value."""
	return (targets == targets[0]).all(axis=0)
