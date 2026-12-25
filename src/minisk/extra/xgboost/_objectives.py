"""Objectives: the gradients that each trains on, its starting score and its predictions."""

import inspect
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.numeric import sigmoid, softmax
from minisk._losses.gamma import Gamma
from minisk._losses.logistic import Logistic
from minisk._losses.loss import Loss
from minisk._losses.poisson import Poisson
from minisk._losses.pseudo_huber import PseudoHuber
from minisk._losses.softmax import Softmax
from minisk._losses.squared_error import SquaredError
from minisk._losses.squared_log_error import SquaredLogError
from minisk._losses.tweedie import Tweedie
from minisk.extra.xgboost._data import squeezed
from minisk.extra.xgboost._parameters import RANKING_PARAMETERS

type Objective = str | Callable[..., tuple[ArrayLike, ArrayLike]] | None

MIN_HESSIAN = 1e-16
MIN_SQUARED_LOG_HESSIAN = 1e-6
SMALLEST_HESSIAN = float(np.finfo(np.float32).tiny)
SMALLEST_PROBABILITY = 1e-6
QUANTILE_SMOOTHING = 0.04
DEFAULT_MAX_DELTA_STEP = {"count:poisson": 0.7}
RANKING = ("rank:ndcg", "rank:map", "rank:pairwise")


class XGBObjective:
	"""Objective of one name, with its gradients, starting score, link and default metric."""

	metric = "rmse"

	def __init__(self, scale_pos_weight: float = 1.0) -> None:
		self.scale_pos_weight = scale_pos_weight

	def n_outputs(self, targets: np.ndarray) -> int:
		"""Number of raw scores of each sample."""
		return targets.shape[1]

	def check(self, targets: np.ndarray) -> None:
		"""Raise an error if a target is outside the range of the objective."""

	def gradients(
		self, targets: np.ndarray, margins: np.ndarray, weights: np.ndarray
	) -> tuple[np.ndarray, np.ndarray]:
		"""Weighted gradients and Hessians of the raw scores, one column per output."""
		raise NotImplementedError

	def base_score(self, targets: np.ndarray, weights: np.ndarray, *, weighted: bool) -> np.ndarray:
		"""Estimated starting prediction of each output, in the space of predictions."""
		return _weighted_means(targets, self._scaled(targets, weights))

	def link(self, scores: np.ndarray) -> np.ndarray:
		"""Raw scores that give the predictions ``scores``."""
		return scores

	def check_base_score(self, scores: np.ndarray) -> None:
		"""Raise an error if given starting predictions are outside the range of the link."""

	def transform(self, margins: np.ndarray) -> np.ndarray:
		"""Predictions given by the raw scores."""
		return margins

	def _scaled(self, targets: np.ndarray, weights: np.ndarray) -> np.ndarray:
		"""Weights with the positive samples scaled by ``scale_pos_weight``, one per sample."""
		if self.scale_pos_weight == 1:
			return weights

		return np.where(targets[:, 0] == 1, weights * self.scale_pos_weight, weights)

	def _weighted(
		self, gradients: np.ndarray, hessians: np.ndarray, targets: np.ndarray, weights: np.ndarray
	) -> tuple[np.ndarray, np.ndarray]:
		scales = self._scale_columns(targets, weights)

		return gradients * scales, hessians * scales

	def _scale_columns(self, targets: np.ndarray, weights: np.ndarray) -> np.ndarray:
		if self.scale_pos_weight == 1:
			return weights[:, np.newaxis]

		return np.where(targets == 1, self.scale_pos_weight, 1.0) * weights[:, np.newaxis]


class _FromLoss(XGBObjective):
	"""Objective with the gradients of a loss, and its Hessians scaled and kept above a floor."""

	def __init__(
		self,
		loss: Loss,
		scale_pos_weight: float = 1.0,
		*,
		floor: float = 0.0,
		hessian_scale: float = 1.0,
	) -> None:
		super().__init__(scale_pos_weight)
		self.loss = loss
		self.floor = floor
		self.hessian_scale = hessian_scale

	def gradients(
		self, targets: np.ndarray, margins: np.ndarray, weights: np.ndarray
	) -> tuple[np.ndarray, np.ndarray]:
		"""Weighted gradients and Hessians of the raw scores, one column per output."""
		labels = self._labels(targets)
		gradients = self.loss.gradient(labels, margins)
		hessians = np.maximum(self.hessian_scale * self.loss.hessian(labels, margins), self.floor)

		return self._weighted(gradients, hessians, targets, weights)

	def _labels(self, targets: np.ndarray) -> np.ndarray:
		"""Targets in the form that the loss takes."""
		return targets

	def _newton_base(self, targets: np.ndarray, weights: np.ndarray) -> np.ndarray:
		"""Raw scores one Newton step away from 0."""
		gradients, hessians = self.gradients(targets, np.zeros(targets.shape), weights)

		return -gradients.sum(axis=0) / hessians.sum(axis=0)


class SquaredErrorObjective(_FromLoss):
	"""``reg:squarederror``."""

	def __init__(self, scale_pos_weight: float) -> None:
		super().__init__(SquaredError(), scale_pos_weight)


class SquaredLogErrorObjective(_FromLoss):
	"""``reg:squaredlogerror``."""

	metric = "rmsle"

	def __init__(self) -> None:
		super().__init__(SquaredLogError(), floor=MIN_SQUARED_LOG_HESSIAN)

	def check(self, targets: np.ndarray) -> None:
		"""Raise an error if a target is outside the range of the objective."""
		if (targets <= -1).any():
			raise ValueError(
				"label must be greater than -1 for rmsle so that log(label + 1) exists"
			)

	def base_score(self, targets: np.ndarray, weights: np.ndarray, *, weighted: bool) -> np.ndarray:
		"""Estimated starting prediction of each output, in the space of predictions."""
		return self._newton_base(targets, weights)


class PseudoHuberObjective(_FromLoss):
	"""``reg:pseudohubererror``."""

	metric = "mphe"

	def __init__(self, delta: float) -> None:
		super().__init__(PseudoHuber(delta))

	def base_score(self, targets: np.ndarray, weights: np.ndarray, *, weighted: bool) -> np.ndarray:
		"""Estimated starting prediction of each output, in the space of predictions."""
		return self._newton_base(targets, weights)


class LogisticObjective(_FromLoss):
	"""``reg:logistic``, ``binary:logistic`` and ``binary:logitraw``."""

	def __init__(self, scale_pos_weight: float, *, metric: str, raw: bool) -> None:
		super().__init__(Logistic(), scale_pos_weight, floor=MIN_HESSIAN)
		self.metric = metric
		self.raw = raw

	def check(self, targets: np.ndarray) -> None:
		"""Raise an error if a target is outside the range of the objective."""
		if ((targets < 0) | (targets > 1)).any():
			raise ValueError("label must be in [0, 1] for logistic regression")

	def base_score(self, targets: np.ndarray, weights: np.ndarray, *, weighted: bool) -> np.ndarray:
		"""Estimated starting prediction of each output, in the space of predictions."""
		if self.scale_pos_weight == 1:
			return _weighted_means(targets, weights)

		# One Newton step from a probability of one half.
		step = 4 * (_weighted_means(targets, self._scaled(targets, weights)) - 0.5)

		return step if self.raw else sigmoid(step)

	def link(self, scores: np.ndarray) -> np.ndarray:
		"""Raw scores that give the predictions ``scores``."""
		if self.raw:
			return scores

		clipped = np.clip(scores, SMALLEST_PROBABILITY, 1 - SMALLEST_PROBABILITY)

		return np.log(clipped) - np.log1p(-clipped)

	def check_base_score(self, scores: np.ndarray) -> None:
		"""Raise an error if given starting predictions are outside the range of the link."""
		if not self.raw and not ((scores > 0) & (scores < 1)).all():
			raise ValueError("base_score must be in (0, 1) for the logistic loss")

	def transform(self, margins: np.ndarray) -> np.ndarray:
		"""Predictions given by the raw scores."""
		return margins if self.raw else sigmoid(margins)


class HingeObjective(XGBObjective):
	"""``binary:hinge``."""

	metric = "error"

	def gradients(
		self, targets: np.ndarray, margins: np.ndarray, weights: np.ndarray
	) -> tuple[np.ndarray, np.ndarray]:
		"""Weighted gradients and Hessians of the raw scores, one column per output."""
		signs = 2 * targets - 1
		active = signs * margins < 1
		gradients = np.where(active, -signs, 0.0)
		hessians = np.where(active, 1.0, SMALLEST_HESSIAN)

		return self._weighted(gradients, hessians, targets, weights)

	def base_score(self, targets: np.ndarray, weights: np.ndarray, *, weighted: bool) -> np.ndarray:
		"""Estimated starting prediction of each output, in the space of predictions."""
		return (_weighted_means(targets, weights) > 0.5).astype(np.float64)

	def transform(self, margins: np.ndarray) -> np.ndarray:
		"""Predictions given by the raw scores."""
		return (margins > 0).astype(np.float64)


class _LogLinked(XGBObjective):
	"""Objective that predicts the exponential of the raw scores."""

	def link(self, scores: np.ndarray) -> np.ndarray:
		"""Raw scores that give the predictions ``scores``."""
		return np.log(scores)

	def check_base_score(self, scores: np.ndarray) -> None:
		"""Raise an error if given starting predictions are outside the range of the link."""
		if not (scores > 0).all():
			raise ValueError("base_score must be positive for an objective with a log link")

	def transform(self, margins: np.ndarray) -> np.ndarray:
		"""Predictions given by the raw scores."""
		return np.exp(margins)


class PoissonObjective(_FromLoss, _LogLinked):
	"""``count:poisson``, whose Hessians grow by ``exp(max_delta_step)`` to slow its steps."""

	metric = "poisson-nloglik"

	def __init__(self, max_delta_step: float) -> None:
		super().__init__(Poisson(), hessian_scale=float(np.exp(max_delta_step)))

	def check(self, targets: np.ndarray) -> None:
		"""Raise an error if a target is outside the range of the objective."""
		_check_non_negative(targets, "Poisson")


class GammaObjective(_FromLoss, _LogLinked):
	"""``reg:gamma``."""

	metric = "gamma-deviance"

	def __init__(self, scale_pos_weight: float) -> None:
		super().__init__(Gamma(), scale_pos_weight)

	def check(self, targets: np.ndarray) -> None:
		"""Raise an error if a target is outside the range of the objective."""
		if (targets <= 0).any():
			raise ValueError("label must be positive for gamma regression")

	def base_score(self, targets: np.ndarray, weights: np.ndarray, *, weighted: bool) -> np.ndarray:
		"""Estimated starting prediction of each output, in the space of predictions."""
		if self.scale_pos_weight == 1:
			return _weighted_means(targets, weights)

		# One Newton step from a raw score of 0.
		scaled = self._scaled(targets, weights)[:, np.newaxis]

		return np.exp((scaled * (targets - 1)).sum(axis=0) / (scaled * targets).sum(axis=0))


class TweedieObjective(_FromLoss, _LogLinked):
	"""``reg:tweedie``."""

	def __init__(self, power: float) -> None:
		super().__init__(Tweedie(power))
		self.metric = f"tweedie-nloglik@{power:g}"

	def check(self, targets: np.ndarray) -> None:
		"""Raise an error if a target is outside the range of the objective."""
		_check_non_negative(targets, "Tweedie")


class CoxObjective(_LogLinked):
	"""``survival:cox``, whose targets are survival times, negative where censored."""

	metric = "cox-nloglik"

	def check(self, targets: np.ndarray) -> None:
		"""Raise an error if a target is outside the range of the objective."""
		if targets.shape[1] != 1:
			raise ValueError("multioutput is not supported by the survival:cox objective")
		if not len(targets):
			raise ValueError("label set cannot be empty")

	def gradients(
		self, targets: np.ndarray, margins: np.ndarray, weights: np.ndarray
	) -> tuple[np.ndarray, np.ndarray]:
		"""Weighted gradients and Hessians of the raw scores, one column per output."""
		times, scores = np.abs(targets[:, 0]), margins[:, 0]
		order = np.argsort(times, kind="stable")
		events = (targets[order, 0] > 0).astype(np.float64)
		hazards = np.exp(scores - scores.max())

		# The risk set of an event holds every sample that lasts at least as long, ties included,
		# yet an event only adds to the samples placed after it in the stable order of the times.
		distinct, codes = np.unique(times[order], return_inverse=True)
		risks = np.cumsum(np.bincount(codes, hazards[order], minlength=len(distinct))[::-1])[::-1]
		sorted_risks = risks[codes]
		inverse = np.cumsum(events / sorted_risks)
		squared = np.cumsum(events / sorted_risks**2)

		sorted_hazards = hazards[order]
		gradients, hessians = np.empty(len(times)), np.empty(len(times))
		gradients[order] = sorted_hazards * inverse - events
		hessians[order] = sorted_hazards * inverse - sorted_hazards**2 * squared

		return self._weighted(gradients[:, np.newaxis], hessians[:, np.newaxis], targets, weights)

	def base_score(self, targets: np.ndarray, weights: np.ndarray, *, weighted: bool) -> np.ndarray:
		"""Estimated starting prediction of each output, in the space of predictions."""
		gradients, hessians = self.gradients(targets, np.zeros(targets.shape), weights)

		return np.exp(-gradients.sum(axis=0) / hessians.sum(axis=0))


class _AdaptiveObjective(XGBObjective):
	"""Objective smoothed at a scale that each round sets from the residuals of every sample."""

	def gradients(
		self, targets: np.ndarray, margins: np.ndarray, weights: np.ndarray
	) -> tuple[np.ndarray, np.ndarray]:
		"""Weighted gradients and Hessians of the raw scores, one column per output."""
		residuals = targets - margins
		column_weights = weights[:, np.newaxis]
		total = weights.sum()
		scales = (
			((column_weights * np.sqrt(np.abs(residuals))).sum(axis=0) / total) ** 2
			if total > 0
			else np.zeros(residuals.shape[1])
		)
		gradients, hessians = self._smoothed(residuals, scales)

		return gradients * column_weights, hessians * column_weights

	def _smoothed(self, residuals: np.ndarray, scales: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		raise NotImplementedError


class AbsoluteErrorObjective(_AdaptiveObjective):
	"""``reg:absoluteerror``."""

	metric = "mae"

	def base_score(self, targets: np.ndarray, weights: np.ndarray, *, weighted: bool) -> np.ndarray:
		"""Estimated starting prediction of each output, in the space of predictions."""
		means = _weighted_means(targets, weights)
		gradients, hessians = self.gradients(
			targets, np.broadcast_to(means, targets.shape), weights
		)

		return means - gradients.sum(axis=0) / hessians.sum(axis=0)

	def _smoothed(self, residuals: np.ndarray, scales: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		smooth = scales > 0
		safe = np.where(smooth, scales, 1.0)
		hessians = np.where(smooth, safe / np.sqrt(residuals**2 + safe**2), 1.0)

		return np.where(smooth, -residuals * hessians, 0.0), hessians


class QuantileObjective(_AdaptiveObjective):
	"""``reg:quantileerror``, with one output per quantile."""

	metric = "quantile"

	def __init__(self, alphas: np.ndarray) -> None:
		super().__init__()
		self.alphas = alphas

	def n_outputs(self, targets: np.ndarray) -> int:
		"""Number of raw scores of each sample."""
		if len(self.alphas) > 1 and targets.shape[1] > 1:
			raise ValueError("Several quantiles need a target with a single column")

		return max(len(self.alphas), targets.shape[1])

	def gradients(
		self, targets: np.ndarray, margins: np.ndarray, weights: np.ndarray
	) -> tuple[np.ndarray, np.ndarray]:
		"""Weighted gradients and Hessians of the raw scores, one column per output."""
		return super().gradients(np.broadcast_to(targets, margins.shape), margins, weights)

	def base_score(self, targets: np.ndarray, weights: np.ndarray, *, weighted: bool) -> np.ndarray:
		"""Estimated starting prediction of each output, in the space of predictions."""
		columns = np.broadcast_to(targets, (len(targets), self.n_outputs(targets)))
		alphas = np.broadcast_to(self.alphas, columns.shape[1])

		if not weighted:
			return np.array(
				[
					np.quantile(column, alpha, method="weibull")
					for column, alpha in zip(columns.T, alphas, strict=True)
				]
			)

		scores = []
		for column, alpha in zip(columns.T, alphas, strict=True):
			order = np.argsort(column, kind="stable")
			cumulative = np.cumsum(weights[order])
			scores.append(column[order][np.argmax(cumulative >= alpha * cumulative[-1])])

		return np.array(scores)

	def _smoothed(self, residuals: np.ndarray, scales: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		alphas = np.broadcast_to(self.alphas, scales.shape)
		smooth = scales > 0
		units = np.abs(residuals) / np.where(smooth, scales, 1.0)

		# Near a residual of 0 the Hessian tends to 1 / (2 * QUANTILE_SMOOTHING).
		with np.errstate(divide="ignore", invalid="ignore"):
			hessians = np.where(
				units > 0,
				np.tanh(units / QUANTILE_SMOOTHING) / (2 * units),
				1 / (2 * QUANTILE_SMOOTHING),
			)
		hessians = np.where(smooth, hessians, 0.0)
		gradients = np.where(smooth, scales * (0.5 - alphas) - hessians * residuals, 0.0)

		return gradients, hessians


class SoftmaxObjective(_FromLoss):
	"""``multi:softprob`` and ``multi:softmax``, with one raw score per class."""

	metric = "mlogloss"

	def __init__(self, n_classes: int) -> None:
		super().__init__(Softmax(), floor=MIN_HESSIAN, hessian_scale=2.0)
		self.n_classes = n_classes

	def n_outputs(self, targets: np.ndarray) -> int:
		"""Number of raw scores of each sample."""
		return self.n_classes

	def base_score(self, targets: np.ndarray, weights: np.ndarray, *, weighted: bool) -> np.ndarray:
		"""Estimated starting raw score of each class, centered."""
		totals = np.bincount(targets[:, 0].astype(np.intp), weights, minlength=self.n_classes)
		with np.errstate(divide="ignore"):
			logs = np.log(totals / totals.sum())

		return logs - logs.mean()

	def transform(self, margins: np.ndarray) -> np.ndarray:
		"""Predictions given by the raw scores."""
		return softmax(margins, axis=1)

	def _labels(self, targets: np.ndarray) -> np.ndarray:
		"""Targets in the form that the loss takes."""
		return targets[:, 0]


class CustomObjective(XGBObjective):
	"""Objective given as a function of the targets and the raw scores."""

	def __init__(self, function: Callable[..., Any], kind: str, n_classes: int) -> None:
		super().__init__()
		self.function = function
		self.kind = kind
		self.n_classes = n_classes
		self.metric = {"binary": "logloss", "multiclass": "mlogloss"}.get(kind, "rmse")
		self.weighted = "sample_weight" in inspect.signature(function).parameters

	def n_outputs(self, targets: np.ndarray) -> int:
		"""Number of raw scores of each sample."""
		return self.n_classes if self.kind == "multiclass" else targets.shape[1]

	def gradients(
		self, targets: np.ndarray, margins: np.ndarray, weights: np.ndarray
	) -> tuple[np.ndarray, np.ndarray]:
		"""Gradients and Hessians that the function gives, with negative Hessians set to 0."""
		labels, scores = squeezed(targets), squeezed(margins)
		if self.weighted:
			found = self.function(labels, scores, sample_weight=self._sample_weight)
		else:
			found = self.function(labels, scores)

		gradients, hessians = (self._as_columns(values, margins.shape) for values in found)

		return gradients, np.maximum(hessians, 0)

	def base_score(self, targets: np.ndarray, weights: np.ndarray, *, weighted: bool) -> np.ndarray:
		"""Fixed starting prediction of one half for each output."""
		return np.full(self.n_outputs(targets), 0.5)

	def link(self, scores: np.ndarray) -> np.ndarray:
		"""Raw scores that give the predictions ``scores``."""
		return np.log(scores) - np.log1p(-scores) if self.kind == "binary" else scores

	def transform(self, margins: np.ndarray) -> np.ndarray:
		"""Predictions given by the raw scores."""
		if self.kind == "binary":
			return sigmoid(margins)

		return softmax(margins, axis=1) if self.kind == "multiclass" else margins

	def use_weights(self, sample_weight: np.ndarray | None) -> None:
		"""Keep the sample weights to pass to the function, if it takes them."""
		if sample_weight is not None and not self.weighted:
			raise ValueError(
				"Custom objective doesn't have the `sample_weight` parameter while "
				"sample_weight is used."
			)

		self._sample_weight = sample_weight

	def _as_columns(self, values: Any, shape: tuple[int, int]) -> np.ndarray:
		array = np.asarray(values, dtype=np.float64)
		if array.shape == (shape[0] * shape[1],) and shape[1] > 1:
			warnings.warn(
				"Since 2.1.0, the shape of the gradient and hessian is required to be "
				"(n_samples, n_targets) or (n_samples, n_classes).",
				FutureWarning,
				stacklevel=6,
			)
			array = array.reshape(shape)
		if array.size != shape[0] * shape[1]:
			raise ValueError(
				f"The objective must give {shape[0] * shape[1]} gradients and Hessians, "
				f"got shape {array.shape}"
			)

		return array.reshape(shape)


def objective_for(
	objective: Objective,
	*,
	kind: str,
	n_classes: int,
	scale_pos_weight: float,
	max_delta_step: float,
	huber_slope: float,
	quantile_alpha: np.ndarray | None,
	tweedie_variance_power: float,
) -> XGBObjective:
	"""Objective named ``objective``, or given as a function, for a model of ``kind``."""
	if callable(objective):
		return CustomObjective(objective, kind, n_classes)

	match objective:
		case "reg:squarederror":
			return SquaredErrorObjective(scale_pos_weight)
		case "reg:squaredlogerror":
			return SquaredLogErrorObjective()
		case "reg:pseudohubererror":
			return PseudoHuberObjective(huber_slope)
		case "reg:logistic":
			return LogisticObjective(scale_pos_weight, metric="rmse", raw=False)
		case "binary:logistic":
			return LogisticObjective(scale_pos_weight, metric="logloss", raw=False)
		case "binary:logitraw":
			return LogisticObjective(scale_pos_weight, metric="logloss", raw=True)
		case "binary:hinge":
			return HingeObjective()
		case "count:poisson":
			return PoissonObjective(max_delta_step)
		case "reg:gamma":
			return GammaObjective(scale_pos_weight)
		case "reg:tweedie":
			return TweedieObjective(tweedie_variance_power)
		case "survival:cox":
			return CoxObjective()
		case "reg:absoluteerror":
			return AbsoluteErrorObjective()
		case "reg:quantileerror":
			if quantile_alpha is None:
				raise ValueError('objective "reg:quantileerror" needs quantile_alpha')
			return QuantileObjective(quantile_alpha)
		case "multi:softprob" | "multi:softmax":
			if kind != "multiclass":
				raise ValueError(f"objective {objective!r} needs classes of XGBClassifier")
			return SoftmaxObjective(n_classes)

	raise ValueError(f"Unknown objective function: {objective!r}")


USES = {
	"scale_pos_weight": {
		"reg:squarederror",
		"reg:logistic",
		"binary:logistic",
		"binary:logitraw",
		"reg:gamma",
	},
	"huber_slope": {"reg:pseudohubererror"},
	"quantile_alpha": {"reg:quantileerror"},
	"tweedie_variance_power": {"reg:tweedie"},
	**{name: set(RANKING) for name in RANKING_PARAMETERS},
}


def _weighted_means(targets: np.ndarray, weights: np.ndarray) -> np.ndarray:
	return (weights @ targets) / weights.sum()


def _check_non_negative(targets: np.ndarray, name: str) -> None:
	if (targets < 0).any():
		raise ValueError(f"label must be non-negative for {name} regression")
