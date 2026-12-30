"""Common base of the models."""

import copy
import inspect
from collections.abc import Callable, Iterator, Mapping
from dataclasses import replace
from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.estimator import Estimator
from minisk._core.inputs import as_integer, as_real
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
from minisk.extra.catboost._evaluation import EvalSets, evaluation_pairs, evaluation_sets
from minisk.extra.catboost._explanations.explanation import (
	Data,
	ImportanceArguments,
	feature_importance,
)
from minisk.extra.catboost._explanations.importance import EFstrType
from minisk.extra.catboost._explanations.shap import EShapCalcType
from minisk.extra.catboost._fitted import Fitted
from minisk.extra.catboost._group_data import GroupArguments, eval_group_ids, group_data
from minisk.extra.catboost._holdout import held_rows
from minisk.extra.catboost._labels import Labels
from minisk.extra.catboost._metrics.metric import metrics_for
from minisk.extra.catboost._metrics.traits import Task, loss_metric
from minisk.extra.catboost._objectives.label_pairs import with_pairs
from minisk.extra.catboost._objectives.objective import Objective, check_targets, objective_for
from minisk.extra.catboost._objectives.ranking import ranking_objective_for
from minisk.extra.catboost._parameters import (
	DataKind,
	HoldOut,
	canonical,
	hold_out,
	resolve,
	with_fit_settings,
)
from minisk.extra.catboost._predictions import predictions
from minisk.extra.catboost._settings.descriptions import Description
from minisk.extra.catboost._settings.loss_traits import PROBABILITY, is_ranking
from minisk.extra.catboost._target_rows import TargetRows
from minisk.extra.catboost._training import train
from minisk.extra.catboost._uncertainty import ensemble_predictions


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
			fitted.params,
			fitted.task.measure,
			fitted.given,
			fitted.categorical,
			fitted.classes,
			fitted.multipliers,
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
		fitted = self._checked()
		fitted.model.keep(*fitted.checked_range(ntree_start, ntree_end))

	def calc_leaf_indexes(
		self, data: ArrayLike, ntree_start: int = 0, ntree_end: int = 0
	) -> np.ndarray:
		"""Number of the leaf that each sample reaches in each tree."""
		model = self._checked().model
		samples, _ = self._checked().new_samples(data)
		start, stop = self._checked().tree_range(ntree_start, ntree_end)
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
		samples, one_row = self._checked().new_samples(data)
		found = ensemble_predictions(
			fitted.model,
			samples,
			self._checked().tree_range(0, ntree_end)[1],
			as_integer("virtual_ensembles_count", virtual_ensembles_count, low=1),
			prediction_type,
			fitted.loss_name,
			classifies=fitted.classes is not None,
		)

		return found[0] if one_row else found

	@property
	def feature_importances_(self) -> np.ndarray | None:
		"""Percent of each feature in how much the predictions change with it."""
		if self._fitted is not None and is_ranking(self._fitted.loss_name):
			raise AttributeError(
				"The importance for a ranking loss needs samples: use get_feature_importance"
				"(data=(x, y), group_id=...)"
			)

		return None if self._fitted is None else self.get_feature_importance()

	def get_feature_importance(
		self,
		data: Data | None = None,
		importance_type: EFstrType | str = EFstrType.FeatureImportance,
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
		arguments = ImportanceArguments(
			data=data,
			sample_weight=sample_weight,
			baseline=baseline,
			shap_mode=shap_mode,
			model_output=model_output,
			interaction_indices=interaction_indices,
			shap_calc_type=shap_calc_type,
			reference_data=reference_data,
			sage_n_samples=sage_n_samples,
			sage_batch_size=sage_batch_size,
			sage_detect_convergence=sage_detect_convergence,
		)

		return feature_importance(self._checked(), importance_type, arguments)

	def _fit(
		self,
		x: ArrayLike,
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
		table = as_table(x, one_row=False)
		categorical = self._categorical(
			given.get("cat_features"), cat_features, np.shape(table)[-1]
		)
		samples = as_samples(table, categorical)
		weights = as_weights(sample_weight, len(samples))

		grouping = grouping or GroupArguments()
		grouped = group_data(grouping, len(samples))
		labels = self._labels(y, len(samples), weights, given)
		weighted = weights is not None or labels.multipliers is not None
		objective = _objective(labels, weighted=weighted)
		data = training_data(
			samples,
			labels.targets,
			weights,
			labels.multipliers,
			as_baseline(baseline, len(samples), objective.n_outputs),
			grouped,
		)

		held = hold_out(given)
		others = _evaluated(held, eval_set, grouping.eval_group_id, labels, samples, data)
		if held.fraction:
			chosen = held_rows(held, data.targets, _strata(labels))
			data, others = data.rows(~chosen), {"validation": data.rows(chosen)}

		rng = np.random.default_rng(held.random_seed)
		self._train(given, labels, objective, data, others, rng, weighted=weighted)

		return self

	def _train(
		self,
		given: Mapping[str, Any],
		labels: Labels,
		objective: Objective,
		data: TrainingData,
		others: dict[str, TrainingData],
		rng: np.random.Generator,
		*,
		weighted: bool,
	) -> None:
		"""Keep the model of the ``data``, with the ``others`` to evaluate it."""
		has_pairs = data.targets.pairs is not None
		data, others = _with_targets(lambda rows: objective.prepared(rows, rng), data, others)
		task = Task(
			labels.loss,
			_measure(labels.loss, [part.targets for part in (data, *others.values())]),
			objective.n_outputs,
			labels.targets.shape[1],
			labels.classes is not None,
			weighted,
			data.targets.groups is not None,
		)
		metrics = metrics_for(task, given.get("eval_metric"), given.get("custom_metric"))
		limit = metrics.max_pairs
		if limit is not None:
			data, others = _with_targets(lambda rows: with_pairs(rows, limit, rng), data, others)

		samples, first = data.samples, next(iter(others.values()), None)
		kind = DataKind(
			n_rows=len(samples),
			categorical=samples.categorical,
			has_baseline=data.baseline is not None,
			has_eval=first is not None,
			eval_varies=first is not None and not _is_constant(first.targets.y).all(),
			has_groups=task.has_groups,
		)
		params = resolve(given, labels.loss, kind)
		# Given pairs tell what to learn even if the labels do not.
		taught_by_pairs = objective.reads_pairs and has_pairs
		_check_labels(labels, data, varied=not taught_by_pairs and not params.allow_const_label)

		result = train(data, others, params, objective, metrics)
		self.n_features_in_ = samples.n_features
		self._fitted = Fitted(
			result.model,
			params,
			labels.loss_name,
			task,
			labels.convert,
			labels.classes,
			labels.multipliers,
			tuple(samples.categories),
			samples.n_features,
			given,
			result.history,
			result.eval_scores,
			[str(feature) for feature in range(samples.n_features)],
			list(range(samples.n_features)),
		)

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

	def _predict(
		self, data: ArrayLike, prediction_type: str, ntree_start: int, ntree_end: int
	) -> np.ndarray:
		samples, one_row = self._checked().new_samples(data)
		start, stop = self._checked().tree_range(ntree_start, ntree_end)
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
		samples, one_row = self._checked().new_samples(data)
		start, stop = self._checked().tree_range(ntree_start, ntree_end)
		period = as_integer("eval_period", eval_period, low=1)
		for index, raw in enumerate(model.staged(samples, start, stop), start=1):
			if index % period == 0 or index == stop - start:
				found = self._converted(raw.copy(), prediction_type)
				yield found[0] if one_row else found

	def _converted(self, raw: np.ndarray, prediction_type: str) -> np.ndarray:
		fitted = self._checked()

		return predictions(raw, prediction_type, fitted.loss_name, fitted.classes, self._threshold)


def _objective(labels: Labels, *, weighted: bool) -> Objective:
	loss, n_targets = labels.loss, labels.targets.shape[1]
	if isinstance(loss, Description):
		if is_ranking(loss.name):
			return ranking_objective_for(loss)
		return objective_for(loss, n_targets, labels.n_outputs)

	return CustomObjective(loss, labels.n_outputs, weighted=weighted)


def _evaluated(
	held: HoldOut,
	eval_set: EvalSets | None,
	eval_group_id: ArrayLike | None,
	labels: Labels,
	samples: Samples,
	data: TrainingData,
) -> dict[str, TrainingData]:
	"""Sets that were given to evaluate the model, by their names."""
	pairs = evaluation_pairs(eval_set)
	if held.fraction and pairs:
		raise ValueError("Both eval_fraction and eval_set specified")
	if data.baseline is not None and pairs:
		raise ValueError("Baseline should be provided for all the sets or for none of them")

	group_ids = eval_group_ids(eval_group_id, several=isinstance(eval_set, list), n_sets=len(pairs))

	return evaluation_sets(pairs, group_ids, labels, tuple(samples.categories), samples.n_features)


def _strata(labels: Labels) -> np.ndarray | None:
	"""Class of each sample if every class must be held out alike."""
	by_class = labels.classes is not None and labels.loss_name not in PROBABILITY

	return labels.targets[:, 0] if by_class and labels.targets.shape[1] == 1 else None


def _check_labels(labels: Labels, data: TrainingData, *, varied: bool) -> None:
	"""Raise an error if the loss can't take the targets, or if they had to be ``varied``."""
	if labels.loss_name is not None:
		check_targets(labels.loss_name, data.targets.y)
	if varied and _is_constant(data.targets.y).any():
		raise ValueError("All train targets are equal")


def _with_targets(
	change: Callable[[TargetRows], TargetRows], data: TrainingData, others: dict[str, TrainingData]
) -> tuple[TrainingData, dict[str, TrainingData]]:
	"""The ``data`` and the ``others`` after a ``change`` of the targets of each."""
	data = replace(data, targets=change(data.targets))

	return data, {
		name: replace(other, targets=change(other.targets)) for name, other in others.items()
	}


def _measure(loss: Description | object, targets: list[TargetRows]) -> Description | None:
	"""Metric that stands for the ``loss``, which may depend on the targets of all the sets."""
	if not isinstance(loss, Description):
		return None

	by_chance = all(((rows.y >= 0) & (rows.y <= 1)).all() for rows in targets)

	return loss_metric(loss, by_chance=by_chance)


def _is_constant(targets: np.ndarray) -> np.ndarray:
	"""Whether each column of the ``targets`` holds a single value."""
	return (targets == targets[0]).all(axis=0)
