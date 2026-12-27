"""Metrics recorded on the evaluation sets after each round, and early stopping."""

import inspect
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from minisk.extra.xgboost._data import (
	Categories,
	QueryGroups,
	as_margins,
	as_ranking_scores,
	as_sample_weights,
	as_samples,
	as_target_columns,
	squeezed,
)
from minisk.extra.xgboost._metrics import MAXIMIZED, Metric, metric_for
from minisk.extra.xgboost._ranking_metrics import RankingMetric, ranking_metric_for

type UserMetric = Callable[..., float]
type EvalSet = Sequence[tuple[ArrayLike, ArrayLike]]
type EvalMetric = str | UserMetric | Sequence[str | UserMetric] | None
type GivenSet = tuple[
	np.ndarray, np.ndarray, ArrayLike | None, ArrayLike | None, QueryGroups | None
]


@dataclass(frozen=True)
class EvaluationSet:
	"""Samples, targets, weights, starting raw scores and any groups of one evaluation set."""

	samples: np.ndarray
	targets: np.ndarray
	weights: np.ndarray
	margins: np.ndarray
	query: QueryGroups | None


@dataclass(frozen=True)
class NamedMetric:
	"""Metric recorded under ``name``, and whether a larger value is better."""

	name: str
	function: Metric
	maximize: bool

	def value(
		self,
		targets: np.ndarray,
		predictions: np.ndarray,
		weights: np.ndarray,
		query: QueryGroups | None,
	) -> float:
		"""Value of the metric for these ``predictions``."""
		if query is not None and query.weighted:
			raise ValueError("Row-wise metric does not support query group weights.")

		return self.function(targets, predictions, weights)


@dataclass(frozen=True)
class NamedRankingMetric:
	"""Metric of the ranking in each group with the same uses as a ``NamedMetric``."""

	name: str
	function: RankingMetric
	maximize: bool

	def value(
		self,
		targets: np.ndarray,
		predictions: np.ndarray,
		weights: np.ndarray,
		query: QueryGroups | None,
	) -> float:
		"""Value of the metric for these ``predictions``."""
		if query is None:
			raise ValueError(f"Metric {self.name!r} needs groups")

		return self.function(targets[:, 0], as_ranking_scores(predictions), query)


class Evaluation:
	"""Values of each metric on each evaluation set, round after round."""

	def __init__(
		self,
		metrics: list[NamedMetric | NamedRankingMetric],
		sets: list[EvaluationSet],
		early_stopping_rounds: int | None,
	) -> None:
		if early_stopping_rounds is not None and not sets:
			raise ValueError("Must have at least 1 validation dataset for early stopping.")

		self.metrics = metrics
		self.sets = sets
		self.early_stopping_rounds = early_stopping_rounds
		self.results: dict[str, dict[str, list[float]]] = {
			f"validation_{index}": {metric.name: [] for metric in metrics}
			for index in range(len(sets))
		}
		self.best_iteration = 0
		self.best_score = math.nan

	def record(self, iteration: int, predictions: list[np.ndarray]) -> bool:
		"""Record the metrics of this round, and whether the training should stop."""
		for index, (data, predicted) in enumerate(zip(self.sets, predictions, strict=True)):
			found = self.results[f"validation_{index}"]
			for metric in self.metrics:
				value = metric.value(data.targets, predicted, data.weights, data.query)
				found[metric.name].append(value)

		if self.early_stopping_rounds is None or not self.metrics:
			return False

		# Early stopping follows the last metric on the last set, and only a strict gain counts.
		metric = self.metrics[-1]
		value = self.results[f"validation_{len(self.sets) - 1}"][metric.name][-1]
		better = value > self.best_score if metric.maximize else value < self.best_score
		if iteration == 0 or better:
			self.best_iteration, self.best_score = iteration, value

		return iteration - self.best_iteration >= self.early_stopping_rounds


def evaluation_metrics(
	eval_metric: EvalMetric,
	default: str,
	*,
	disable_default: bool,
	huber_slope: float,
	alphas: np.ndarray | None,
	exponential_gain: bool,
	ranks: bool,
) -> list[NamedMetric | NamedRankingMetric]:
	"""Metrics in ``eval_metric``, with the objective's ``default`` if no name is given."""
	listed = list(eval_metric) if isinstance(eval_metric, list | tuple) else [eval_metric]
	listed = [metric for metric in listed if metric is not None]
	for metric in listed:
		if not (isinstance(metric, str) or callable(metric)):
			raise ValueError(f"eval_metric must hold names or functions, got {metric!r}")

	names = [metric for metric in listed if isinstance(metric, str)]
	if not names and not disable_default:
		names = [default]

	found: list[NamedMetric | NamedRankingMetric] = []
	for name in names:
		ranking = ranking_metric_for(name, exponential_gain=exponential_gain) if ranks else None
		if ranking is not None:
			recorded = name.replace("@-", "-").removesuffix("@")
			found.append(NamedRankingMetric(recorded, ranking, True))
		else:
			function = metric_for(name, huber_slope=huber_slope, alphas=alphas)
			found.append(NamedMetric(name, function, name in MAXIMIZED))

	for metric in listed:
		if not isinstance(metric, str):
			name = getattr(metric, "__name__", type(metric).__name__)
			found.append(
				NamedRankingMetric(name, _user_ranking_metric(metric), False)
				if ranks
				else NamedMetric(name, _user_metric(metric), False)
			)

	return found


def paired_eval_sets(
	eval_set: EvalSet | None,
	weights: Sequence[ArrayLike | None] | None,
	margins: Sequence[ArrayLike | None] | None,
	queries: Sequence[QueryGroups] | None = None,
) -> list[GivenSet]:
	"""Samples and target columns of each evaluation set, and what else is given for it."""
	sets = list(eval_set or [])
	weights = [None] * len(sets) if weights is None else list(weights)
	margins = [None] * len(sets) if margins is None else list(margins)

	if len(weights) != len(sets) or len(margins) != len(sets):
		raise ValueError(
			"sample_weight_eval_set and base_margin_eval_set need one entry per eval_set"
		)

	paired: list[GivenSet] = []
	groups = [None] * len(sets) if queries is None else queries

	for (x, y), weight, margin, query in zip(sets, weights, margins, groups, strict=True):
		samples = np.asarray(x)
		paired.append((samples, as_target_columns(y, len(samples)), weight, margin, query))

	return paired


def evaluation_sets(
	given: list[GivenSet], categories: Categories, missing: float, base: np.ndarray
) -> list[EvaluationSet]:
	"""Evaluation sets as the training reads them, whose raw scores start from ``base``."""
	sets = []
	for x, targets, sample_weight, base_margin, query in given:
		samples = categories.encode(as_samples(x, missing, fitting=False))
		if samples.shape[1] != len(categories.counts):
			raise ValueError(
				f"Feature shape mismatch, expected: {len(categories.counts)}, "
				f"got {samples.shape[1]}"
			)

		weights = as_sample_weights(sample_weight, len(samples))
		margins = as_margins(base_margin, len(samples), len(base))
		margins = np.tile(base, (len(samples), 1)) if margins is None else margins
		sets.append(EvaluationSet(samples, targets, weights, margins, query))

	return sets


def _user_metric(function: UserMetric) -> Metric:
	"""Metric that calls the user's ``function`` with labels and predictions of one output as 1D."""
	weighted = "sample_weight" in inspect.signature(function).parameters

	def metric(targets: np.ndarray, predictions: np.ndarray, weights: np.ndarray) -> float:
		labels, predicted = squeezed(targets), squeezed(predictions)
		if weighted:
			return float(function(labels, predicted, sample_weight=weights))

		return float(function(labels, predicted))

	return metric


def _user_ranking_metric(function: UserMetric) -> RankingMetric:
	"""Mean of the user's ``function`` over the groups by their sizes, 1 for a single sample."""

	def metric(labels: np.ndarray, scores: np.ndarray, query: QueryGroups) -> float:
		sizes, starts = query.groups.sizes, query.groups.starts[1:]
		parts = zip(np.split(labels, starts), np.split(scores, starts), strict=True)
		values = [1.0 if len(y) == 1 else float(function(y, p)) for y, p in parts]

		return float(sizes @ values / sizes.sum())

	return metric
