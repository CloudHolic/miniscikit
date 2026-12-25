"""Metrics by their names, with their options and the names under which they are recorded."""

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

import numpy as np

from minisk._core.numeric import sigmoid, softmax
from minisk._core.parameters import check_choice
from minisk._core.scores import r2
from minisk._losses.fair import Fair
from minisk._losses.logistic import Logistic
from minisk.extra.catboost._custom import CustomMetric
from minisk.extra.catboost._data import TargetRows
from minisk.extra.catboost._descriptions import Description, as_number, parse
from minisk.extra.catboost._loss_traits import LOSSES, MULTICLASS, MULTILABEL
from minisk.extra.catboost._metric_functions import (
	auc,
	average,
	balanced_accuracy,
	confusion,
	correlation,
	f_score,
	hinge,
	interval_distance,
	kappa,
	likelihood_gain,
	mu_auc,
	precision,
	precision_recall_area,
	ranking_auc,
	recall,
	root_mean_square,
	squared_log_error,
	symmetric_percentage,
	total_f1,
)
from minisk.extra.catboost._objectives import objective_for
from minisk.extra.catboost._predictions import raw_border

type MetricFunction = Callable[[np.ndarray, np.ndarray, np.ndarray], float]

REGRESSION = (
	*("RMSE", "MAE", "Quantile", "LogLinQuantile", "Expectile", "MAPE", "RMSPE", "SMAPE", "MSLE"),
	*("Poisson", "Tweedie", "Huber", "Lq", "FairLoss", "LogCosh", "NumErrors", "R2"),
	*("MedianAbsoluteError", "Cox", "AUC", "NormalizedGini"),
)
BY_LABEL = ("Accuracy", "HammingLoss", "Precision", "Recall", "F1", "F")
BY_CLASS = ("ZeroOneLoss", *BY_LABEL, "MCC", "Kappa", "WKappa", "TotalF1", "AUC", "PRAUC")
# Metrics for each kind of targets, besides the loss that is trained.
METRICS = {
	"regression": REGRESSION,
	"binary": (
		*("Logloss", "CrossEntropy", "Focal", *BY_CLASS, "BalancedAccuracy", "BalancedErrorRate"),
		*("NormalizedGini", "BrierScore", "HingeLoss", "LogLikelihoodOfPrediction", "CtrFactor"),
	),
	"multiclass": (*BY_CLASS, "NormalizedGini", "HingeLoss"),
	"multilabel": (*MULTILABEL, *BY_LABEL),
	"multitarget": ("MultiRMSE", "MultiRMSEWithMissingValues"),
}
KINDS = {
	**dict.fromkeys(("Logloss", "CrossEntropy", "Focal"), "binary"),
	**dict.fromkeys(MULTICLASS, "multiclass"),
	**dict.fromkeys(MULTILABEL, "multilabel"),
	"MultiRMSE": "multitarget",
	# Other metrics take no missing targets, and none knows of times within an interval.
	**dict.fromkeys(("MultiRMSEWithMissingValues", "SurvivalAft"), ""),
}
WITH_BORDER = (
	*(*BY_LABEL, "ZeroOneLoss", "MCC", "Kappa", "WKappa", "TotalF1"),
	*("BalancedAccuracy", "BalancedErrorRate"),
)
OPTIONS = {
	**{name: traits.options for name, traits in LOSSES.items()},
	**dict.fromkeys(("Logloss", "CrossEntropy"), ()),
	**dict.fromkeys(WITH_BORDER, ("proba_border",)),
	"Accuracy": ("proba_border", "type"),
	"F": ("beta", "proba_border"),
	"TotalF1": ("average", "proba_border"),
	"AUC": ("type", "misclass_cost_matrix"),
	"PRAUC": ("type",),
	"NumErrors": ("greater_than",),
	"FairLoss": ("smoothness",),
}
MAXIMIZED = {
	*("R2", "Cox", "AUC", "NormalizedGini", "PRAUC", "Accuracy", "Precision", "Recall", "F1", "F"),
	*("BalancedAccuracy", "MCC", "Kappa", "WKappa", "TotalF1", "LogLikelihoodOfPrediction"),
}
# Metrics that are not computed on the training set unless they are asked to be.
SKIPPED = ("AUC", "NormalizedGini", "MedianAbsoluteError")
# Metrics whose names are recorded with the options in one order and their numbers shortened.
REWRITTEN = (
	"Quantile",
	"MultiQuantile",
	"AUC",
	"Precision",
	"Recall",
	"F1",
	"F",
	"Kappa",
	"WKappa",
)
ALWAYS_WEIGHTED = ("Kappa", "WKappa")
NEVER_WEIGHTED = ("MedianAbsoluteError",)
TRUTHS = {
	**dict.fromkeys(("true", "yes", "1"), True),
	**dict.fromkeys(("false", "no", "0"), False),
}


@dataclass(frozen=True)
class Metric:
	"""Metric recorded under ``name``."""

	name: str
	function: MetricFunction
	maximize: bool = False
	weighted: bool = True
	on_training: bool = True
	# Value that is the best if it is neither the greatest nor the least.
	aim: float | None = None

	def value(self, targets: TargetRows, raw: np.ndarray) -> float:
		"""Metric of the raw scores."""
		weights = targets.weights if self.weighted else np.ones(len(targets))

		return self.function(targets.y, raw, weights)

	def of_each(self, y: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Metric of each sample alone, in one column."""
		one = np.ones(1)
		values = [self.function(y[i : i + 1], raw[i : i + 1], one) for i in range(len(y))]

		return np.array(values)[:, np.newaxis]

	def merit(self, value: float) -> float:
		"""Number that is greater for a better ``value``."""
		if math.isnan(value):
			return -math.inf
		if self.aim is not None:
			return -abs(value - self.aim)

		return value if self.maximize else -value


@dataclass(frozen=True)
class Task:
	"""What metrics must fit."""

	loss: Description | object
	n_outputs: int
	n_targets: int
	has_classes: bool
	has_weights: bool

	@property
	def kinds(self) -> tuple[str, ...]:
		"""Kinds of targets that the raw scores may be taken to predict."""
		if isinstance(self.loss, Description):
			return (KINDS.get(self.loss.name, "regression"),)
		if self.n_targets > 1:
			return ("multitarget", "multilabel")
		if self.n_outputs > 1:
			return ("multiclass",) if self.has_classes else ()

		return ("regression", "binary", "multitarget")

	def kind_for(self, name: str) -> str:
		"""Kind of targets for which the metric of this ``name`` is computed."""
		for kind in self.kinds:
			if name in METRICS.get(kind, ()):
				return kind
		if isinstance(self.loss, Description):
			if name == self.loss.name:
				return self.kinds[0]
			raise ValueError(f"loss [{self.loss.name}] is incompatible with metric [{name}]")
		if name in KINDS and KINDS[name] in self.kinds:
			return KINDS[name]

		raise ValueError(f"The loss defined by the user is incompatible with metric [{name}]")


@dataclass(frozen=True)
class Metrics:
	"""All the metrics to record, and the one that finds the best iteration."""

	recorded: list[Metric]
	decisive: Metric


def metrics_for(task: Task, decisive: object, others: object) -> Metrics:
	"""Metrics of the ``task`` given as ``eval_metric`` and ``custom_metric``."""
	recorded: dict[str, Metric] = {}
	if isinstance(task.loss, Description):
		recorded |= {metric.name: metric for metric in _metrics(task.loss, task)}
		if decisive is None:
			decisive = task.loss.with_options(hints=None)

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
		chosen = [Metric(user.name, user, user.maximize)]
	recorded |= {metric.name: metric for metric in chosen}

	for text in _listed(others):
		description = parse(text)
		doubled = (
			task.has_weights
			and "use_weights" in _options(description.name)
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
	if not isinstance(task.loss, Description) or task.loss.name == "Cox":
		raise ValueError("The loss of the model is not an average over the samples")

	return _metrics(task.loss, task)[0]


def _listed(value: object) -> list[object]:
	if value is None:
		return []

	return list(value) if isinstance(value, list | tuple) else [value]


def _options(name: str) -> tuple[str, ...]:
	"""Options that the metric of this ``name`` takes."""
	options = (*OPTIONS.get(name, ()), "hints")

	return options if name in NEVER_WEIGHTED else (*options, "use_weights")


def _metrics(description: Description, task: Task) -> list[Metric]:
	"""The metric of the ``description``, or one for each class if it tells them apart."""
	name, options = description.name, description.options
	kind = task.kind_for(name)
	description.check_options(_options(name))
	if "use_weights" in options and not task.has_weights:
		raise ValueError(
			"If non-default weights for objects are not set, the 'use_weights' parameter must not "
			"be specified."
		)

	weighted = name not in ("AUC", *NEVER_WEIGHTED)
	if "use_weights" in options and name not in ALWAYS_WEIGHTED:
		weighted = _flag(options["use_weights"])
	skipped = _hints(options.get("hints")).get("skip_train", name in SKIPPED)
	numbers = range(task.n_outputs) if _is_by_class(description, kind) else [None]

	return [
		Metric(
			_recorded_name(description, kind, number),
			_function(description, kind, task, number),
			name in MAXIMIZED,
			weighted,
			not skipped,
			1.0 if name == "CtrFactor" else None,
		)
		for number in numbers
	]


def _flag(text: str) -> bool:
	if text.lower() not in TRUTHS:
		raise ValueError(f"use_weights must be true or false, got {text!r}")

	return TRUTHS[text.lower()]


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


def _is_by_class(description: Description, kind: str) -> bool:
	name, form = description.name, description.options.get("type")
	match kind, name:
		case "multiclass", "AUC":
			return form == "OneVsAll"
		case "multiclass", "NormalizedGini" | "PRAUC":
			return True
		case "multiclass" | "multilabel", "Precision" | "Recall" | "F1" | "F":
			return True
		case "multilabel", "Accuracy":
			return form == "PerClass"

	return False


def _recorded_name(description: Description, kind: str, number: int | None) -> str:
	name = description.name
	if name in REWRITTEN or number is not None:
		return str(Description(name, _rewritten(name, description.options, kind, number)))

	return str(description.with_options(hints=None))


def _rewritten(
	name: str, options: Mapping[str, str], kind: str, number: int | None
) -> dict[str, str]:
	found = {}
	if "use_weights" in options and name not in ALWAYS_WEIGHTED:
		found["use_weights"] = str(_flag(options["use_weights"])).lower()
	if name == "AUC" and number is None:
		form = options.get("type", "Mu" if kind == "multiclass" else "Classic")
		found |= {} if form == "Classic" else {"type": form}
	if "misclass_cost_matrix" in options:
		found["misclass_cost_matrix"] = options["misclass_cost_matrix"]
	if name == "Quantile":
		options = {"alpha": "0.5", **options}
	for option in ("alpha", "delta", "beta", "proba_border"):
		# The class with the highest score is predicted whatever the border.
		if option in options and (option != "proba_border" or kind != "multiclass"):
			texts = options[option].split(",")
			found[option] = ",".join(f"{as_number(text):g}" for text in texts)
	if found.get("proba_border") == "0.5":
		del found["proba_border"]
	if number is not None:
		found["class"] = str(number)

	return found


def _function(
	description: Description, kind: str, task: Task, number: int | None
) -> MetricFunction:
	name = description.name
	if name in ("RMSE", "MultiRMSE", "MultiRMSEWithMissingValues"):
		return lambda y, raw, w: root_mean_square(y, raw[:, : y.shape[1]], w)
	if name == "SurvivalAft":
		return lambda y, raw, w: average(interval_distance(y, raw), w)
	if name in LOSSES and name != "RMSPE":
		return _loss_function(description, kind, task)
	if name in ("AUC", "NormalizedGini", "PRAUC"):
		return _curve_function(description, kind, task, number)
	if name in WITH_BORDER or name == "F":
		return _decision_function(description, kind, number)
	if kind == "regression":
		return _regression_function(description)

	return _chance_function(name, kind)


def _loss_function(description: Description, kind: str, task: Task) -> MetricFunction:
	"""Average of a loss that can be trained, up to the factors that the metric has."""
	name = description.name
	if name == "Expectile":
		description = Description(name, {"alpha": "0.5", **description.options})
	objective = objective_for(description, task.n_targets, task.n_outputs)
	if objective.n_outputs not in (1, task.n_outputs):
		raise ValueError(
			f"Metric {name} has {objective.n_outputs} values for {task.n_outputs} raw scores"
		)

	loss, n_used = objective.loss.loss, objective.n_outputs
	match name:
		case "Cox":
			return lambda y, raw, w: -float(loss(y, raw[:, :1]) @ w)
		case "Logloss":
			return lambda y, raw, w: average(loss(_positive(y), raw), w)
		case "RMSEWithUncertainty":
			return lambda y, raw, w: average(loss(y, raw) + math.log(2 * math.pi) / 2, w)

	factor = 2.0 if name == "MAE" else 1.0
	if name != "MultiClass":
		factor /= n_used

	return lambda y, raw, w: factor * average(loss(y, raw[:, :n_used]), w)


def _regression_function(description: Description) -> MetricFunction:
	match description.name:
		case "RMSPE":
			return lambda y, raw, w: math.sqrt(
				average(((raw - y) / np.maximum(1, np.abs(y)))[:, 0] ** 2, w)
			)
		case "SMAPE":
			return lambda y, raw, w: average(symmetric_percentage(y[:, 0], raw[:, 0]), w)
		case "MSLE":
			return lambda y, raw, w: average(squared_log_error(y[:, 0], raw[:, 0]), w)
		case "NumErrors":
			limit = description.real("greater_than", low=0, open_low=True)
			return lambda y, raw, w: average(np.abs(raw - y)[:, 0] > limit, w)
		case "R2":
			return lambda y, raw, w: r2(y, raw[:, :1], w)
		case "MedianAbsoluteError":
			return lambda y, raw, w: float(np.median(np.abs(raw - y)[:, 0]))
		case _:
			fair = Fair(description.real("smoothness", 1.0, low=0, open_low=True))
			return lambda y, raw, w: average(fair.loss(y, raw[:, :1]), w)


def _curve_function(
	description: Description, kind: str, task: Task, number: int | None
) -> MetricFunction:
	name = description.name
	by_class = kind == "multiclass"
	form = description.options.get("type", "OneVsAll" if number is not None else "")
	if name == "PRAUC":
		check_choice("type of PRAUC", form, ("OneVsAll",) if by_class else ("", "Classic"))
	else:
		forms = ("Mu", "OneVsAll") if by_class else ("Classic", "Ranking")
		check_choice("type of AUC", form, ("", *forms))

	if number is None and by_class:
		costs = _costs(description.options.get("misclass_cost_matrix"), task.n_outputs)
		return lambda y, raw, w: mu_auc(y[:, 0], raw, w, costs)
	if "misclass_cost_matrix" in description.options:
		raise ValueError("misclass_cost_matrix is only for AUC with type=Mu")
	if form == "Ranking":
		return lambda y, raw, w: ranking_auc(y[:, 0], raw[:, 0], w)

	def value(y: np.ndarray, raw: np.ndarray, w: np.ndarray) -> float:
		if number is None:
			labels, scores = _chances(y)[:, 0], raw[:, 0]
		else:
			labels = (y[:, 0] == number).astype(np.float64)
			scores = (softmax(raw, axis=1) if name == "AUC" else raw)[:, number]
		if name == "AUC":
			return auc(labels, scores, w)
		if name == "PRAUC":
			return precision_recall_area(labels > 0.5, scores, w)

		return 2 * auc((labels > 0.5).astype(np.float64), scores, w) - 1

	return value


def _costs(text: str | None, n_classes: int) -> np.ndarray:
	if text is None:
		return 1 - np.eye(n_classes)

	numbers = [as_number(part) for part in text.split("/")]
	costs = np.array([number for number in numbers if isinstance(number, float)])
	if len(costs) != n_classes**2 or len(costs) != len(numbers):
		raise ValueError(
			f"misclass_cost_matrix must have {n_classes**2} numbers separated by /, got {text!r}"
		)
	costs = costs.reshape(n_classes, n_classes)
	if np.diag(costs).any() or not (np.isfinite(costs) & (costs >= 0)).all():
		raise ValueError(
			"misclass_cost_matrix must be finite and non-negative, and 0 on the diagonal"
		)

	return costs


def _decision_function(description: Description, kind: str, number: int | None) -> MetricFunction:
	"""Metric of the predicted classes."""
	name = description.name
	border = raw_border(description.real("proba_border", 0.5, low=0, high=1))
	summary = _summary(description)
	if name == "Accuracy" and "type" in description.options:
		forms = ("Classic",) if kind == "multiclass" else ("Classic", "PerClass")
		check_choice("type of Accuracy", description.options["type"], forms)

	def value(y: np.ndarray, raw: np.ndarray, w: np.ndarray) -> float:
		if kind == "multiclass":
			truth, predicted = y[:, 0].astype(np.intp), raw.argmax(axis=1)
		else:
			truth, predicted = _positive(y).astype(np.intp), (raw > border).astype(np.intp)
			if kind == "binary":
				truth, predicted = truth[:, 0], predicted[:, 0]

		if number is not None and kind == "multiclass":
			truth, predicted = (
				(truth == number).astype(np.intp),
				(predicted == number).astype(np.intp),
			)
		elif number is not None:
			truth, predicted = truth[:, number], predicted[:, number]
		if name in ("Accuracy", "ZeroOneLoss", "HammingLoss"):
			hits = truth == predicted
			if hits.ndim > 1:
				hits = hits.all(axis=1) if name == "Accuracy" else hits.mean(axis=1)
			share = average(hits, w)
			return share if name == "Accuracy" else 1 - share

		n_classes = raw.shape[1] if number is None and kind == "multiclass" else 2

		return summary(confusion(truth, predicted, w, n_classes))

	return value


def _summary(description: Description) -> Callable[[np.ndarray], float]:
	"""Value of a metric from the table of the true and predicted classes."""
	match description.name:
		case "Precision":
			return precision
		case "Recall":
			return recall
		case "F":
			beta = description.real("beta", low=0)
			return lambda table: f_score(table, beta)
		case "BalancedAccuracy":
			return balanced_accuracy
		case "BalancedErrorRate":
			return lambda table: 1 - balanced_accuracy(table)
		case "MCC":
			return correlation
		case "Kappa":
			return lambda table: kappa(table, by_distance=False)
		case "WKappa":
			return lambda table: kappa(table, by_distance=True)
		case "TotalF1":
			averaging = description.options.get("average", "Weighted")
			check_choice("average of TotalF1", averaging, ("Weighted", "Macro", "Micro"))
			return lambda table: total_f1(table, averaging)

	return f_score


def _chance_function(name: str, kind: str) -> MetricFunction:
	"""Metric of the raw scores as they are, or of the probabilities that they stand for."""
	if kind == "multiclass":
		return lambda y, raw, w: average(hinge(y[:, 0], raw), w)

	match name:
		case "HingeLoss":
			return lambda y, raw, w: average(
				np.maximum(0, 1 - (2 * _positive(y) - 1) * raw)[:, 0], w
			)
		case "BrierScore":
			return lambda y, raw, w: average((_chances(y) - sigmoid(raw))[:, 0] ** 2, w)
		case "CtrFactor":
			return lambda y, raw, w: float(w @ _positive(y)[:, 0] / (w @ sigmoid(raw)[:, 0]))

	loss = Logistic().loss

	return lambda y, raw, w: likelihood_gain(_chances(y)[:, 0], loss(y, raw), w)


def _positive(y: np.ndarray) -> np.ndarray:
	return (_chances(y) > 0.5).astype(np.float64)


def _chances(y: np.ndarray) -> np.ndarray:
	if ((y < 0) | (y > 1)).any():
		raise ValueError("The metric needs targets in the segment [0, 1]")

	return y
