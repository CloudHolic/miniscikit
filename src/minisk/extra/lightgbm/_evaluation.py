"""Metrics recorded on the evaluation sets after each round, and early stopping."""

import inspect
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.caller import warn_caller
from minisk._core.columns import squeezed
from minisk._core.inputs import as_single
from minisk._ranking.groups import Groups
from minisk.extra.lightgbm._data import as_samples, as_weights
from minisk.extra.lightgbm._metrics import Metric, metric_for
from minisk.extra.lightgbm._objectives import UNSET, CustomObjective, LGBMObjective
from minisk.extra.lightgbm._parameters import LGBMParams
from minisk.extra.lightgbm._ranking_metrics import RankingMetric, ranking_metrics_for

type MetricFunction = Callable[..., Any]
type EvalMetric = str | MetricFunction | Sequence[str | MetricFunction] | None
type EvalArrays = ArrayLike | tuple[ArrayLike, ...] | None
type PerSet[T] = list[T] | Mapping[int, T] | None

LOG_LOSSES = {"logloss", "binary_logloss", "multi_logloss"}
ERRORS = {"error", "binary_error", "multi_error"}


@dataclass(frozen=True)
class EvaluationSet:
	"""Samples, labels, weights, starting raw scores and any groups of one evaluation set."""

	name: str
	samples: np.ndarray
	labels: np.ndarray
	weights: np.ndarray | None
	init_score: ArrayLike | None
	training: bool
	groups: Groups | None = None


class UserMetric:
	"""Metric given as a function of the labels, predictions, weights and groups."""

	def __init__(self, function: MetricFunction) -> None:
		self.function = function
		self.n_arguments = len(inspect.signature(function).parameters)
		if self.n_arguments not in (2, 3, 4):
			raise TypeError(
				"Self-defined eval function should have 2, 3 or 4 arguments, "
				f"got {self.n_arguments}"
			)

	def values(
		self,
		labels: np.ndarray,
		predictions: np.ndarray,
		weights: np.ndarray | None,
		groups: Groups | None,
	) -> list[tuple[str, float, bool]]:
		"""Name and value of each metric, and whether a larger value is better."""
		single = None if weights is None else weights.astype(np.float32)
		sizes = None if groups is None else groups.sizes.astype(np.int32)
		arguments = [labels.astype(np.float32), predictions, single, sizes]

		found = self.function(*arguments[: self.n_arguments])
		found = found if isinstance(found, list) else [found]

		if not found or any(not isinstance(one, tuple) or len(one) != 3 for one in found):
			raise TypeError(
				"Self-defined eval function should return (name, value, is_higher_better) "
				f"or a list of them, got {found!r}"
			)

		return found


class Evaluation:
	"""Values of each metric on each evaluation set, round after round."""

	def __init__(
		self,
		metrics: list[Metric | RankingMetric],
		user_metrics: list[UserMetric],
		sets: list[EvaluationSet],
		objective: LGBMObjective,
		params: LGBMParams,
	) -> None:
		self.metrics = metrics
		self.user_metrics = user_metrics
		self.objective = objective
		# The training data comes first wherever it was given.
		self.sets = [
			replace(data, labels=as_single(data.labels), weights=_single_weights(data.weights))
			for data in sorted(sets, key=lambda data: not data.training)
		]
		for metric in metrics:
			for data in self.sets:
				metric.check(data.labels, data.weights, data.groups)

		self.patience = _patience(params, sets, has_metrics=bool(metrics or user_metrics))
		self.min_delta = params.early_stopping_min_delta
		self.first_metric_only = params.first_metric_only
		self.results: dict[str, dict[str, list[float]]] = {}
		self.n_rounds: list[int] = []
		self.best: dict[tuple[str, str], tuple[float, int]] = {}
		self.best_iteration = 0

	@property
	def best_score(self) -> dict[str, dict[str, float]]:
		"""Value of each metric on each set at the best round, else at the last."""
		return {
			name: {metric: values[self.best_iteration - 1] for metric, values in found.items()}
			for name, found in self.results.items()
		}

	def record(self, raw_scores: list[np.ndarray], n_rounds: int) -> bool:
		"""Record the metrics of ``n_rounds`` rounds, and whether the training should stop."""
		self.n_rounds.append(n_rounds)
		watched = []
		for data, raw in zip(self.sets, raw_scores, strict=True):
			values = self._values(data, raw)
			for name, value, _ in values:
				self.results.setdefault(data.name, {}).setdefault(name, []).append(value)
			if not data.training:
				values = values[:1] if self.first_metric_only else values
				watched += [((data.name, name), value, larger) for name, value, larger in values]

		return self.patience > 0 and self._stalled(watched)

	def _values(self, data: EvaluationSet, raw: np.ndarray) -> list[tuple[str, float, bool]]:
		predictions = squeezed(self.objective.transform(raw))
		weights = np.ones(len(raw)) if data.weights is None else data.weights
		values = [
			(
				metric.name,
				metric.value(
					data.labels,
					raw if metric.uses_raw_scores else predictions,
					weights,
					data.groups,
				),
				metric.maximize,
			)
			for metric in self.metrics
		]

		for metric in self.user_metrics:
			values += metric.values(data.labels, predictions, data.weights, data.groups)

		names = [name for name, _, _ in values]
		if len(set(names)) < len(names):
			raise ValueError(f"Each metric needs a name of its own, got {names}")

		return values

	def _stalled(self, watched: list[tuple[tuple[str, str], float, bool]]) -> bool:
		iteration = len(self.n_rounds)
		for key, value, maximize in watched:
			best, found = self.best.get(key, (value, 0))
			gain = value - best if maximize else best - value
			if not found or gain > self.min_delta:
				self.best[key] = value, iteration
			elif iteration - found >= self.patience:
				self.best_iteration = found
				return True

		# Without a stop, the first metric on the first set decides.
		self.best_iteration = next(iter(self.best.values()))[1]

		return False


def evaluation_sets(
	samples: EvalArrays,
	labels: EvalArrays,
	training: tuple[ArrayLike, ArrayLike, np.ndarray | None, ArrayLike | None],
	owner: str,
	as_labels: Callable[[ArrayLike, int], np.ndarray],
	*,
	names: Sequence[str] | None,
	weights: PerSet[ArrayLike | None],
	init_scores: PerSet[ArrayLike | None],
) -> list[EvaluationSet]:
	"""Evaluation sets in the order given, the training data among them with its own weights."""
	if (samples is None) != (labels is None):
		raise ValueError("You must specify eval_x and eval_y, not just one of them.")

	pairs = _pairs(samples, labels)
	names = [names] if isinstance(names, str) else list(names or [])
	set_names = per_set("eval_names", names, len(pairs))
	set_weights = per_set("eval_sample_weight", weights, len(pairs))
	set_scores = per_set("eval_init_score", init_scores, len(pairs))

	x, y, training_weights, training_scores = training
	found = []
	for index, (set_samples, set_labels) in enumerate(pairs):
		is_training = set_samples is x and set_labels is y
		data = as_samples(set_samples, owner, fitting=False)
		sample_weights = (
			training_weights if is_training else as_weights(set_weights[index], len(data))
		)
		if sample_weights is not None and not sample_weights.any():
			raise ValueError("The weights of an evaluation set must not all be zero")

		found.append(
			EvaluationSet(
				set_names[index] or ("training" if is_training else f"valid_{index}"),
				data,
				as_labels(set_labels, len(data)),
				sample_weights,
				training_scores if is_training else set_scores[index],
				is_training,
			)
		)

	used = [data.name for data in found]
	if len(set(used)) < len(used):
		raise ValueError(f"Each evaluation set needs a name of its own, got {used}")

	return found


def per_set[T](name: str, values: PerSet[T], n_sets: int) -> list[T | None]:
	"""Value given for each evaluation set, None for the sets without one."""
	if values is None:
		return [None] * n_sets
	if not isinstance(values, list | Mapping):
		raise TypeError(f"{name} should be dict or list")

	given = values if isinstance(values, Mapping) else dict(enumerate(values))
	unknown = [index for index in given if index not in range(n_sets)]
	if unknown:
		raise ValueError(f"{name} has values for the sets {unknown}, but there are {n_sets} sets")

	return [given.get(index) for index in range(n_sets)]


def evaluation_metrics(
	eval_metric: EvalMetric,
	objective: LGBMObjective,
	objective_given: object,
	params: LGBMParams,
	*,
	classifier: bool,
	ranks: bool,
) -> tuple[list[Metric | RankingMetric], list[UserMetric]]:
	"""Metrics given to ``fit``, then those of the model or else of its objective."""
	listed = list(eval_metric) if isinstance(eval_metric, list | tuple) else [eval_metric]
	listed = [metric for metric in listed if metric is not None]
	for metric in listed:
		if not (isinstance(metric, str) or callable(metric)):
			raise ValueError(f"eval_metric must hold names or functions, got {metric!r}")

	multiclass = objective.n_outputs > 1
	given = [metric for metric in listed if isinstance(metric, str)]
	if classifier:
		given = [_for_classes(names, multiclass=multiclass) for names in given]

	of_model = _model_metrics(params.metric)
	if not of_model:
		if isinstance(objective, CustomObjective):
			default = "binary_logloss" if classifier else "ndcg" if ranks else "l2"
			of_model = ["multi_logloss" if multiclass else default]
		else:
			of_model = [str(objective_given)]

	# A name given in both places keeps the later one.
	used = [names for names in given if names not in of_model] + of_model
	found: dict[str, Metric | RankingMetric] = {}

	for name in ",".join(used).lower().split(","):
		if name and name not in UNSET:
			ranking = ranking_metrics_for(name, params, objective)

			for metric in ranking or [metric_for(name, params, objective)]:
				found.setdefault(metric.name, metric)

	return list(found.values()), [UserMetric(metric) for metric in listed if callable(metric)]


def _model_metrics(metric: object) -> list[str]:
	listed = [] if metric is None else metric
	listed = [listed] if isinstance(listed, str) else listed
	if not isinstance(listed, Sequence) or not all(isinstance(name, str) for name in listed):
		raise ValueError(f"metric must be a name or a list of names, got {metric!r}")

	return [names for names in listed if names]


def _for_classes(names: str, *, multiclass: bool) -> str:
	"""Comma-separated ``names`` with those of the losses and errors fit for the classes."""
	kind = "multi" if multiclass else "binary"
	found = [
		f"{kind}_logloss" if name in LOG_LOSSES else f"{kind}_error" if name in ERRORS else name
		for name in names.split(",")
	]

	return ",".join(found)


def _pairs(samples: EvalArrays, labels: EvalArrays) -> list[tuple[ArrayLike, ArrayLike]]:
	if samples is None or labels is None:
		return []
	if not isinstance(samples, tuple) and not isinstance(labels, tuple):
		return [(samples, labels)]
	if not (
		isinstance(samples, tuple) and isinstance(labels, tuple) and len(samples) == len(labels)
	):
		raise ValueError(
			"If eval_x is a tuple, eval_y must be a tuple of same length, and vice versa."
		)

	return list(zip(samples, labels, strict=True))


def _patience(params: LGBMParams, sets: list[EvaluationSet], *, has_metrics: bool) -> int:
	"""Rounds without a gain that stop the training, 0 to never stop it."""
	if params.early_stopping_round <= 0:
		return 0
	if not (sets and has_metrics):
		raise ValueError(
			"For early stopping, at least one dataset and eval metric is required for evaluation"
		)

	disabled = None
	if params.boosting == "dart":
		disabled = "Early stopping is not available in dart mode"
	elif all(data.training for data in sets):
		disabled = "Only training set found, disabling early stopping."
	if disabled is None:
		return params.early_stopping_round

	warn_caller(disabled, UserWarning)

	return 0


def _single_weights(weights: np.ndarray | None) -> np.ndarray | None:
	return None if weights is None else as_single(weights)
