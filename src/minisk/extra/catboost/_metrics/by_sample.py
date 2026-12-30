"""Metrics of samples that do not belong together, by their names."""

import math
from collections.abc import Callable

import numpy as np

from minisk._core.numeric import sigmoid, softmax
from minisk._core.parameters import check_choice
from minisk._core.scores import r2
from minisk._losses.fair import Fair
from minisk._losses.logistic import Logistic
from minisk.extra.catboost._metrics.functions import (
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
from minisk.extra.catboost._metrics.traits import WITH_BORDER, Task
from minisk.extra.catboost._objectives.objective import objective_for
from minisk.extra.catboost._predictions import raw_border
from minisk.extra.catboost._settings.descriptions import Description, as_number
from minisk.extra.catboost._settings.loss_traits import LOSSES

type MetricFunction = Callable[[np.ndarray, np.ndarray, np.ndarray], float]


def column_metric_for(
	description: Description, kind: str, task: Task, number: int | None
) -> MetricFunction:
	"""Function that computes a metric from the raw scores of a task."""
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
