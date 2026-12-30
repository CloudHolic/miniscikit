"""Metrics recorded on the evaluation sets after each round, and early stopping."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from minisk.extra.xgboost._categories import Categories
from minisk.extra.xgboost._data import as_margins, as_sample_weights, as_samples, as_target_columns
from minisk.extra.xgboost._group_data import QueryGroups
from minisk.extra.xgboost._metrics import (
	MAXIMIZED,
	NamedMetric,
	UserMetric,
	metric_for,
	user_metric,
)
from minisk.extra.xgboost._ranking_metrics import (
	NamedRankingMetric,
	ranking_metric_for,
	user_ranking_metric,
)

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
				NamedRankingMetric(name, user_ranking_metric(metric), False)
				if ranks
				else NamedMetric(name, user_metric(metric), False)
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
	given: list[GivenSet],
	categories: Categories,
	missing: float,
	base: np.ndarray,
	n_targets: int,
) -> list[EvaluationSet]:
	"""Evaluation sets as the training reads them, whose raw scores start from ``base``."""
	sets = []
	for x, targets, sample_weight, base_margin, query in given:
		samples = as_samples(x, missing, fitting=False)
		if samples.shape[1] != len(categories.counts):
			raise ValueError(
				f"Feature shape mismatch, expected: {len(categories.counts)}, "
				f"got {samples.shape[1]}"
			)
		if targets.shape[1] != n_targets:
			raise ValueError(
				f"The targets in eval_set have {targets.shape[1]} columns, but y has {n_targets}"
			)

		samples = categories.encode(samples)
		weights = as_sample_weights(sample_weight, len(samples))
		margins = as_margins(base_margin, len(samples), len(base))
		margins = np.tile(base, (len(samples), 1)) if margins is None else margins
		sets.append(EvaluationSet(samples, targets, weights, margins, query))

	return sets
