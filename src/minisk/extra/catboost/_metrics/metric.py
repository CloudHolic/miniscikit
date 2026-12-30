"""Metrics by their names, with their options and the names under which they are recorded."""

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from minisk.extra.catboost._custom import CustomMetric
from minisk.extra.catboost._metrics.by_group import ranking_metric_for
from minisk.extra.catboost._metrics.by_sample import MetricFunction, column_metric_for
from minisk.extra.catboost._metrics.names import recorded_name
from minisk.extra.catboost._metrics.traits import (
	ALWAYS_WEIGHTED,
	MAXIMIZED,
	NEVER_WEIGHTED,
	SKIPPED,
	Task,
	compares_groups,
	is_by_class,
	options_of,
)
from minisk.extra.catboost._objectives.label_pairs import max_pairs_of
from minisk.extra.catboost._settings.descriptions import Description, parse
from minisk.extra.catboost._target_rows import TargetRows

type TargetsFunction = Callable[[TargetRows, np.ndarray], float]


@dataclass(frozen=True)
class Metric:
	"""Metric recorded under ``name``."""

	name: str
	function: TargetsFunction
	maximize: bool = False
	weighted: bool = True
	on_training: bool = True
	# Value that is the best if it is neither the greatest nor the least.
	aim: float | None = None
	# Largest number of pairs of each group that it reads, or None if it reads no pairs.
	max_pairs: float | None = None

	def value(self, targets: TargetRows, raw: np.ndarray) -> float:
		"""Metric of the raw scores."""
		return self.function(targets if self.weighted else targets.unweighted(), raw)

	def of_each(self, y: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Metric of each sample alone, in one column."""
		one = np.ones(1)
		values = [
			self.function(TargetRows(y[i : i + 1], one), raw[i : i + 1]) for i in range(len(y))
		]

		return np.array(values)[:, np.newaxis]

	def merit(self, value: float) -> float:
		"""Number that is greater for a better ``value``."""
		if math.isnan(value):
			return -math.inf
		if self.aim is not None:
			return -abs(value - self.aim)

		return value if self.maximize else -value


@dataclass(frozen=True)
class Metrics:
	"""All the metrics to record, and the one that finds the best iteration."""

	recorded: list[Metric]
	decisive: Metric

	@property
	def max_pairs(self) -> float | None:
		"""Largest number of pairs of each group to make, or None if no metric reads any."""
		limits = {metric.max_pairs for metric in self.recorded if metric.max_pairs is not None}
		if len(limits) > 1:
			raise ValueError("Metrics of pairs must all have the same max_pairs")

		return limits.pop() if limits else None


def metrics_for(task: Task, decisive: object, others: object) -> Metrics:
	"""Metrics of the ``task`` given as ``eval_metric`` and ``custom_metric``."""
	recorded: dict[str, Metric] = {}
	if task.measure is not None:
		recorded |= {metric.name: metric for metric in _metrics(task.measure, task)}
		if decisive is None:
			decisive = task.measure.with_options(hints=None)

	if isinstance(decisive, str | Description):
		description = parse(decisive) if isinstance(decisive, str) else decisive
		if description.name == "CtrFactor":
			raise ValueError(
				"CtrFactor cannot be used for overfitting detection or selecting the best iteration"
			)
		chosen = _metrics(description, task)
		if len(chosen) > 1:
			raise ValueError(
				f"Eval metric should have a single value. Metric {description.name} provides a "
				"value for each class"
			)
	else:
		user = CustomMetric(decisive, several_targets=task.n_targets > 1)
		chosen = [Metric(user.name, _of_targets(user), user.maximize)]
	recorded |= {metric.name: metric for metric in chosen}

	for text in _listed(others):
		description = parse(text)
		doubled = (
			task.has_weights
			and "use_weights" in options_of(description.name)
			and "use_weights" not in description.options
			and description.name not in ("AUC", *ALWAYS_WEIGHTED)
		)
		variants = (
			[description.with_options(use_weights=text) for text in ("false", "true")]
			if doubled
			else [description]
		)
		for metric in (metric for variant in variants for metric in _metrics(variant, task)):
			known = recorded.get(metric.name, metric)
			on_training = known.on_training or metric.on_training
			recorded[metric.name] = replace(known, on_training=on_training)

	return Metrics(list(recorded.values()), recorded[chosen[0].name])


def metric_of_loss(task: Task) -> Metric:
	"""Metric that averages the loss that was trained."""
	if task.measure is None or task.measure.name == "Cox":
		raise ValueError("The loss of the model is not an average over the samples")

	return _metrics(task.measure, task)[0]


def _listed(value: object) -> list[object]:
	if value is None:
		return []

	return list(value) if isinstance(value, list | tuple) else [value]


def _metrics(description: Description, task: Task) -> list[Metric]:
	"""The metric of the ``description``, or one for each class if it tells them apart."""
	if description.name == "QueryAverage":
		description = replace(description, name="AverageGain")
	name, options = description.name, description.options
	kind = task.kind_for(name)
	description.check_options(options_of(name))
	reads_pairs = name in ("PairLogit", "PairAccuracy")
	if compares_groups(name) and not reads_pairs and not task.has_groups:
		raise ValueError("Groupwise loss/metrics require nontrivial groups")
	if "use_weights" in options and not task.has_weights:
		raise ValueError(
			"If non-default weights for objects are not set, the 'use_weights' parameter must not "
			"be specified."
		)

	weighted = name not in ("AUC", *NEVER_WEIGHTED)
	if "use_weights" in options and name not in ALWAYS_WEIGHTED:
		weighted = description.flag("use_weights", default=True)
	skipped = _hints(options.get("hints")).get("skip_train", name in SKIPPED)
	numbers = range(task.n_outputs) if is_by_class(description, kind) else [None]

	return [
		Metric(
			recorded_name(description, kind, number),
			ranking_metric_for(description)
			if compares_groups(name)
			else _of_targets(column_metric_for(description, kind, task, number)),
			name in MAXIMIZED,
			weighted,
			not skipped,
			1.0 if name == "CtrFactor" else None,
			max_pairs_of(description) if reads_pairs else None,
		)
		for number in numbers
	]


def _hints(text: str | None) -> dict[str, bool]:
	found = {}
	for part in text.split("|") if text else []:
		name, _, value = part.partition("~")
		if name != "skip_train" or value not in ("true", "false"):
			raise ValueError(
				"Hints must be given as hints=skip_train~true or hints=skip_train~false, "
				f"got {text!r}"
			)
		found[name] = value == "true"

	return found


def _of_targets(function: MetricFunction) -> TargetsFunction:
	"""The ``function`` of columns as one of the targets with all that belongs to them."""
	return lambda targets, raw: function(targets.y, raw, targets.weights)
