"""Metrics recorded on the evaluation sets after each round, and early stopping."""

import inspect
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from minisk.extra.xgboost._data import as_target_columns, squeezed
from minisk.extra.xgboost._metrics import MAXIMIZED, Metric, metric_for

type UserMetric = Callable[..., float]
type EvalSet = Sequence[tuple[ArrayLike, ArrayLike]]
type EvalMetric = str | UserMetric | Sequence[str | UserMetric] | None


@dataclass(frozen=True)
class EvaluationSet:
	"""Samples, targets, weights and starting raw scores of one evaluation set."""

	samples: np.ndarray
	targets: np.ndarray
	weights: np.ndarray
	margins: np.ndarray


@dataclass(frozen=True)
class NamedMetric:
	"""Metric recorded under ``name``, and whether a larger value is better."""

	name: str
	function: Metric
	maximize: bool


class Evaluation:
	"""Values of each metric on each evaluation set, round after round."""

	def __init__(
		self,
		metrics: list[NamedMetric],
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
				found[metric.name].append(metric.function(data.targets, predicted, data.weights))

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
) -> list[NamedMetric]:
	"""Metrics in ``eval_metric``, with the objective's ``default`` if no name is given."""
	listed = list(eval_metric) if isinstance(eval_metric, list | tuple) else [eval_metric]
	listed = [metric for metric in listed if metric is not None]
	for metric in listed:
		if not (isinstance(metric, str) or callable(metric)):
			raise ValueError(f"eval_metric must hold names or functions, got {metric!r}")

	names = [metric for metric in listed if isinstance(metric, str)]
	if not names and not disable_default:
		names = [default]

	found = [
		NamedMetric(
			name, metric_for(name, huber_slope=huber_slope, alphas=alphas), name in MAXIMIZED
		)
		for name in names
	]
	found += [
		NamedMetric(getattr(metric, "__name__", type(metric).__name__), _user_metric(metric), False)
		for metric in listed
		if not isinstance(metric, str)
	]

	return found


def paired_eval_sets(
	eval_set: EvalSet | None,
	weights: Sequence[ArrayLike | None] | None,
	margins: Sequence[ArrayLike | None] | None,
) -> list[tuple[np.ndarray, np.ndarray, ArrayLike | None, ArrayLike | None]]:
	"""Samples and target columns of each evaluation set, with its weights and raw scores."""
	sets = list(eval_set or [])
	weights = [None] * len(sets) if weights is None else list(weights)
	margins = [None] * len(sets) if margins is None else list(margins)
	if len(weights) != len(sets) or len(margins) != len(sets):
		raise ValueError(
			"sample_weight_eval_set and base_margin_eval_set need one entry per eval_set"
		)

	paired = []
	for (X, y), weight, margin in zip(sets, weights, margins, strict=True):
		samples = np.asarray(X)
		paired.append((samples, as_target_columns(y, len(samples)), weight, margin))

	return paired


def _user_metric(function: UserMetric) -> Metric:
	"""Metric that calls the user's ``function`` with labels and predictions of one output as 1D."""
	weighted = "sample_weight" in inspect.signature(function).parameters

	def metric(targets: np.ndarray, predictions: np.ndarray, weights: np.ndarray) -> float:
		labels, predicted = squeezed(targets), squeezed(predictions)
		if weighted:
			return float(function(labels, predicted, sample_weight=weights))

		return float(function(labels, predicted))

	return metric
