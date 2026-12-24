"""Evaluation metrics, each comparing the labels with the predictions."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from minisk._core.roc import ranked_totals, roc_area
from minisk._core.scores import r2
from minisk._losses.fair import Fair
from minisk._losses.huber import Huber
from minisk.extra.lightgbm._objectives import CustomObjective, LGBMObjective
from minisk.extra.lightgbm._parameters import LGBMParams

NAMES = {
	**dict.fromkeys(("l1", "mean_absolute_error", "mae", "regression_l1"), "l1"),
	**dict.fromkeys(("l2", "mean_squared_error", "mse", "regression_l2", "regression"), "l2"),
	**dict.fromkeys(("rmse", "root_mean_squared_error", "l2_root"), "rmse"),
	**dict.fromkeys(("mape", "mean_absolute_percentage_error"), "mape"),
	**dict.fromkeys(("binary_logloss", "binary"), "binary_logloss"),
	**dict.fromkeys(
		("multi_logloss", "multiclass", "softmax", "multiclassova", "multiclass_ova", "ova", "ovr"),
		"multi_logloss",
	),
	**dict.fromkeys(("cross_entropy", "xentropy"), "cross_entropy"),
	**dict.fromkeys(("cross_entropy_lambda", "xentlambda"), "cross_entropy_lambda"),
	**dict.fromkeys(("kullback_leibler", "kldiv"), "kullback_leibler"),
	**{name: name for name in ("quantile", "huber", "fair", "poisson", "tweedie", "r2")},
	**{name: name for name in ("gamma", "gamma_deviance", "auc", "average_precision")},
	**{name: name for name in ("binary_error", "multi_error", "auc_mu")},
}
RANKING = {
	"ndcg",
	"lambdarank",
	"rank_xendcg",
	"xendcg",
	"xe_ndcg",
	"xe_ndcg_mart",
	"xendcg_mart",
	"map",
	"mean_average_precision",
}
MULTICLASS = {"multi_logloss", "multi_error", "auc_mu"}
MAXIMIZED = {"auc", "average_precision", "auc_mu", "r2"}
SMALLEST_PROBABILITY = 1e-15
SMALLEST_MEAN = 1e-10
SMALLEST_SHARE = 1e-12
# LightGBM keeps the loss of a probability below the smallest in single precision.
LARGEST_LOG_LOSS = float(np.float32(-np.log(np.float32(SMALLEST_PROBABILITY))))


@dataclass(frozen=True)
class Metric:
	"""Metric recorded under ``name``, from labels, predictions and sample weights."""

	name: str
	function: Callable[[np.ndarray, np.ndarray, np.ndarray], float]
	maximize: bool
	uses_raw_scores: bool


def metric_for(name: str, params: LGBMParams, objective: LGBMObjective) -> Metric:
	"""Metric with any of its names, for the predictions of ``objective``."""
	if name in RANKING:
		raise ValueError(f"Metric {name} requires query information")
	if name not in NAMES:
		raise ValueError(f"Unknown metric: {name!r}")

	name = NAMES[name]
	if (name in MULTICLASS) != (objective.n_outputs > 1):
		raise ValueError("Multiclass objective and metrics don't match")

	top_k = params.multi_error_top_k
	recorded = f"{name}@{top_k}" if name == "multi_error" and top_k != 1 else name

	return Metric(recorded, _function(name, params, objective), name in MAXIMIZED, name == "auc_mu")


def check_metric_data(metric: Metric, labels: np.ndarray, weights: np.ndarray | None) -> None:
	"""Raise an error if ``metric`` is not defined for these labels or weights."""
	name = metric.name
	if name in ("gamma", "gamma_deviance") and (labels <= 0).any():
		raise ValueError(f"[{name}]: labels must be positive, got {labels.min():g}")
	if name in ("cross_entropy", "cross_entropy_lambda", "kullback_leibler"):
		outside = np.flatnonzero((labels < 0) | (labels > 1))
		if len(outside):
			index = int(outside[0])
			raise ValueError(
				f"[{name}]: does not tolerate element [#{index} = {labels[index]:g}] outside [0, 1]"
			)
	if name == "cross_entropy_lambda" and weights is not None and (weights <= 0).any():
		raise ValueError(f"[{name}]: all weights must be positive")


def _function(
	name: str, params: LGBMParams, objective: LGBMObjective
) -> Callable[[np.ndarray, np.ndarray, np.ndarray], float]:
	match name:
		case "l1":
			return lambda y, p, w: _mean(np.abs(p - y), w)
		case "l2":
			return lambda y, p, w: _mean((p - y) ** 2, w)
		case "rmse":
			return lambda y, p, w: math.sqrt(_mean((p - y) ** 2, w))
		case "r2":
			return r2
		case "quantile":
			alpha = params.alpha
			return lambda y, p, w: _mean(np.maximum(alpha * (y - p), (alpha - 1) * (y - p)), w)
		case "mape":
			return lambda y, p, w: _mean(np.abs(p - y) / np.maximum(1, np.abs(y)), w)
		case "huber":
			huber = Huber(params.alpha)
			return lambda y, p, w: _mean(huber.loss(y, p), w)
		case "fair":
			fair = Fair(params.fair_c)
			return lambda y, p, w: _mean(fair.loss(y, p), w)
		case "poisson":
			return lambda y, p, w: _mean(_poisson(y, np.maximum(p, SMALLEST_MEAN)), w)
		case "tweedie":
			power = params.tweedie_variance_power
			return lambda y, p, w: _mean(_tweedie(y, np.maximum(p, SMALLEST_MEAN), power), w)
		case "gamma":
			return lambda y, p, w: _mean(_gamma(y, p), w)
		case "gamma_deviance":
			# LightGBM adds this one up instead of averaging it.
			return lambda y, p, w: float(w @ _gamma_deviance(y, p))
		case "auc":
			return _auc
		case "average_precision":
			return _average_precision
		case "binary_logloss":
			return lambda y, p, w: _mean(_log_losses(np.where(y > 0, p, 1 - p)), w)
		case "binary_error":
			return lambda y, p, w: _mean((p > 0.5) != (y > 0), w)
		case "multi_logloss":
			return lambda y, p, w: _mean(_log_losses(_of_labels(p, y)[:, 0]), w)
		case "multi_error":
			top_k = params.multi_error_top_k
			# A class tied with the right one counts as ranked above it.
			return lambda y, p, w: _mean((p >= _of_labels(p, y)).sum(axis=1) > top_k, w)
		case "auc_mu":
			costs = _auc_mu_costs(params.auc_mu_weights, objective.n_outputs)
			return lambda y, p, w: _auc_mu(y, p, w, costs)
		case "cross_entropy":
			return lambda y, p, w: _mean(_cross_entropy(y, p), w)
		case "cross_entropy_lambda":
			raw = isinstance(objective, CustomObjective)
			# The weights scale the intensities, so the mean is not weighted.
			return lambda y, p, w: float(
				_cross_entropy(y, -np.expm1(-w * (np.logaddexp(0, p) if raw else p))).mean()
			)
		case _:
			return lambda y, p, w: _mean(_cross_entropy(y, p) - _entropy(y), w)


def _mean(values: np.ndarray, weights: np.ndarray) -> float:
	return float(weights @ values / weights.sum())


def _poisson(y: np.ndarray, p: np.ndarray) -> np.ndarray:
	return p - y * np.log(p)


def _tweedie(y: np.ndarray, p: np.ndarray, power: float) -> np.ndarray:
	growth = p ** (2 - power) / (2 - power)

	return growth - (y * np.log(p) if power == 1 else y * p ** (1 - power) / (1 - power))


def _gamma(y: np.ndarray, p: np.ndarray) -> np.ndarray:
	"""Loss of each sample, not finite for the predictions that a custom objective may give."""
	with np.errstate(divide="ignore", invalid="ignore"):
		return np.where(p < 0, np.inf, y / p + np.log(p))


def _gamma_deviance(y: np.ndarray, p: np.ndarray) -> np.ndarray:
	ratios = y / (p + 1e-9)
	with np.errstate(divide="ignore", invalid="ignore"):
		return np.where(ratios > 0, 2 * (ratios - np.log(ratios) - 1), np.inf)


def _log_losses(p: np.ndarray) -> np.ndarray:
	kept = p > SMALLEST_PROBABILITY

	return np.where(kept, -np.log(np.where(kept, p, 1.0)), LARGEST_LOG_LOSS)


def _cross_entropy(y: np.ndarray, p: np.ndarray) -> np.ndarray:
	# LightGBM takes the complement of the label in single precision.
	complements = (1 - y).astype(np.float32).astype(np.float64)

	hits, misses = np.maximum(p, SMALLEST_SHARE), np.maximum(1 - p, SMALLEST_SHARE)

	return -(y * np.log(hits) + complements * np.log(misses))


def _entropy(y: np.ndarray) -> np.ndarray:
	shares = np.column_stack([y, 1 - y])

	return -(shares * np.log(np.where(shares > 0, shares, 1.0))).sum(axis=1)


def _of_labels(p: np.ndarray, y: np.ndarray) -> np.ndarray:
	"""Prediction of each sample for its own class, as a column."""
	return np.take_along_axis(p, y[:, np.newaxis].astype(np.intp), axis=1)


def _auc(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
	area = roc_area(*ranked_totals(y > 0, p, w))

	return 1.0 if math.isnan(area) else area


def _average_precision(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
	true, false = ranked_totals(y > 0, p, w)
	if true[-1] == 0:
		return 1.0

	steps, totals = np.diff(true), (true + false)[1:]
	precisions = np.divide(true[1:], totals, out=np.zeros(len(totals)), where=totals > 0)

	return float(steps @ precisions / true[-1])


def _auc_mu(y: np.ndarray, raw: np.ndarray, w: np.ndarray, costs: np.ndarray) -> float:
	"""Mean area over the pairs of classes, each told apart by the difference of their costs."""
	n_classes = len(costs)
	areas = []
	for a in range(n_classes):
		for b in range(a + 1, n_classes):
			pair = (y == a) | (y == b)
			scores = raw[pair] @ (costs[b] - costs[a])
			areas.append(roc_area(*ranked_totals(y[pair] == a, scores, w[pair])))

	return float(np.mean(areas))


def _auc_mu_costs(given: object, n_classes: int) -> np.ndarray:
	"""Cost of predicting each class (columns) for a sample of each class (rows)."""
	if given is None:
		return 1 - np.eye(n_classes)

	costs = np.array(given, dtype=np.float64).ravel()
	if len(costs) != n_classes**2:
		raise ValueError(
			f"auc_mu_weights must have {n_classes**2} elements, but found {len(costs)}"
		)

	costs = costs.reshape(n_classes, n_classes)
	np.fill_diagonal(costs, 0.0)
	if not np.isfinite(costs).all() or (costs == 0).sum() > n_classes:
		raise ValueError(
			"auc_mu_weights must be finite, and non-zero outside the diagonal, "
			f"got {costs.tolist()}"
		)

	return costs
