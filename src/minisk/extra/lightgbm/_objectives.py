"""Objectives: the gradients that each trains on, its starting score and its predictions."""

import inspect
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.numeric import sigmoid, softmax
from minisk._losses.fair import Fair
from minisk._losses.gamma import Gamma
from minisk._losses.huber import Huber
from minisk._losses.tweedie import Tweedie
from minisk.extra.lightgbm._data import as_single
from minisk.extra.lightgbm._parameters import LGBMParams
from minisk.extra.lightgbm._renewal import percentile

type Objective = str | Callable[..., tuple[ArrayLike, ArrayLike]] | None

NAMES = {
	**dict.fromkeys(
		(
			"regression",
			"regression_l2",
			"l2",
			"mean_squared_error",
			"mse",
			"l2_root",
			"root_mean_squared_error",
			"rmse",
		),
		"regression",
	),
	**dict.fromkeys(("regression_l1", "l1", "mean_absolute_error", "mae"), "regression_l1"),
	**dict.fromkeys(("mape", "mean_absolute_percentage_error"), "mape"),
	**dict.fromkeys(("multiclass", "softmax"), "multiclass"),
	**dict.fromkeys(("multiclassova", "multiclass_ova", "ova", "ovr"), "multiclassova"),
	**dict.fromkeys(("cross_entropy", "xentropy"), "cross_entropy"),
	**dict.fromkeys(("cross_entropy_lambda", "xentlambda"), "cross_entropy_lambda"),
	**{name: name for name in ("huber", "fair", "poisson", "quantile", "gamma", "tweedie")},
	"binary": "binary",
}
RANKING = {"lambdarank", "rank_xendcg", "xendcg", "xe_ndcg", "xe_ndcg_mart", "xendcg_mart"}
UNSET = {"custom", "none", "null", "na"}
ROOT_ALIASES = {"l2_root", "root_mean_squared_error", "rmse"}
MULTICLASS = {"multiclass", "multiclassova"}
SQUARE_ROOTED = {"regression", "regression_l1", "fair", "quantile", "mape"}
SMALLEST_PROBABILITY = 1e-15


class LGBMObjective:
	"""Objective of one name, with its gradients, starting score, predictions and default metric."""

	metric = "l2"
	renewal: float | None = None

	def __init__(self, name: str, n_outputs: int = 1, *, square_root: bool = False) -> None:
		self.name = name
		self.n_outputs = n_outputs
		self.square_root = square_root

	def prepare(self, labels: np.ndarray) -> np.ndarray:
		"""Labels that the trees are fitted to."""
		if not self.square_root:
			return labels

		# LightGBM stores the rooted labels in single precision, like the labels themselves.
		return as_single(np.sign(labels) * np.sqrt(np.abs(labels)))

	def check(self, labels: np.ndarray, weights: np.ndarray | None) -> None:
		"""Raise an error if a label is outside the range of the objective."""

	def gradients(
		self, labels: np.ndarray, raw: np.ndarray, weights: np.ndarray | None
	) -> tuple[np.ndarray, np.ndarray]:
		"""Weighted gradients and Hessians of the raw scores, one column per output."""
		gradients, hessians = self._derivatives(labels, raw[:, 0])
		if weights is not None:
			gradients, hessians = gradients * weights, hessians * weights

		return gradients[:, np.newaxis], hessians[:, np.newaxis]

	def start(self, labels: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
		"""Raw score of each output that fits the labels before any tree."""
		mean = _mean(labels, weights)

		return np.array([0.0 if mean is None else mean])

	def transform(self, raw: np.ndarray) -> np.ndarray:
		"""Predictions given by the raw scores."""
		return raw * np.abs(raw) if self.square_root else raw

	def leaf_weights(self, labels: np.ndarray, weights: np.ndarray | None) -> np.ndarray | None:
		"""Weights of the samples in the percentile of a renewed leaf."""
		return weights

	def _derivatives(self, labels: np.ndarray, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		raise NotImplementedError


class _SquaredError(LGBMObjective):
	def _derivatives(self, labels: np.ndarray, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		# LightGBM rounds the residuals to single precision before it weights them.
		return as_single(raw - labels), np.ones(len(raw))


class _AbsoluteError(LGBMObjective):
	metric = "l1"
	renewal = 0.5

	def start(self, labels: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
		return _percentile_start(labels, 0.5, weights)

	def _derivatives(self, labels: np.ndarray, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		return np.sign(raw - labels), np.ones(len(raw))


class _Quantile(LGBMObjective):
	metric = "quantile"

	def __init__(self, name: str, alpha: float, *, square_root: bool) -> None:
		super().__init__(name, square_root=square_root)
		if not alpha < 1:
			raise ValueError(f"alpha must be in (0, 1) for the quantile objective, got {alpha!r}")

		self.alpha = alpha
		self.renewal = alpha

	def start(self, labels: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
		return _percentile_start(labels, self.alpha, weights)

	def _derivatives(self, labels: np.ndarray, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		# LightGBM keeps alpha in single precision, which shows in 1 - alpha.
		alpha = float(np.float32(self.alpha))

		return np.where(raw < labels, -alpha, 1 - alpha), np.ones(len(raw))


class _Huber(LGBMObjective):
	metric = "huber"

	def __init__(self, name: str, alpha: float) -> None:
		super().__init__(name)
		self.loss = Huber(alpha)

	def _derivatives(self, labels: np.ndarray, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		return self.loss.gradient(labels, raw), np.ones(len(raw))


class _Fair(LGBMObjective):
	metric = "fair"

	def __init__(self, name: str, c: float, *, square_root: bool) -> None:
		super().__init__(name, square_root=square_root)
		self.loss = Fair(c)

	def _derivatives(self, labels: np.ndarray, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		return self.loss.gradient(labels, raw), self.loss.hessian(labels, raw)


class _AbsolutePercentageError(LGBMObjective):
	metric = "mape"
	renewal = 0.5

	def gradients(
		self, labels: np.ndarray, raw: np.ndarray, weights: np.ndarray | None
	) -> tuple[np.ndarray, np.ndarray]:
		scales = self.leaf_weights(labels, weights)
		gradients = np.sign(raw[:, 0] - labels) * scales
		hessians = np.ones(len(raw)) if weights is None else weights

		return gradients[:, np.newaxis], hessians[:, np.newaxis].astype(np.float64)

	def start(self, labels: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
		return _percentile_start(labels, 0.5, self.leaf_weights(labels, weights))

	def leaf_weights(self, labels: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
		# LightGBM keeps these weights, and the share of each label in them, in single precision.
		scales = as_single(1 / np.maximum(1, np.abs(labels)))

		return scales if weights is None else as_single(scales * weights)


class _LogLink(LGBMObjective):
	"""Objective whose predictions are the exponential of the raw scores."""

	def check(self, labels: np.ndarray, weights: np.ndarray | None) -> None:
		if (labels < 0).any():
			raise ValueError(f"[{self.name}]: at least one target label is negative")
		if not labels.sum():
			raise ValueError(f"[{self.name}]: sum of labels is zero")
		if weights is not None and not weights.sum():
			raise ValueError(f"[{self.name}]: sum of weights is zero")

	def start(self, labels: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
		return np.log(super().start(labels, weights))

	def transform(self, raw: np.ndarray) -> np.ndarray:
		return np.exp(raw)


class _Poisson(_LogLink):
	metric = "poisson"

	def __init__(self, name: str, max_delta_step: float) -> None:
		super().__init__(name)
		self.max_delta_step = max_delta_step

	def _derivatives(self, labels: np.ndarray, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		return np.exp(raw) - labels, np.exp(raw + self.max_delta_step)


class _Gamma(_LogLink):
	metric = "gamma"

	def _derivatives(self, labels: np.ndarray, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		loss = Gamma()

		return loss.gradient(labels, raw), loss.hessian(labels, raw)


class _Tweedie(_LogLink):
	metric = "tweedie"

	def __init__(self, name: str, power: float) -> None:
		super().__init__(name)
		self.loss = Tweedie(power)

	def _derivatives(self, labels: np.ndarray, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		return self.loss.gradient(labels, raw), self.loss.hessian(labels, raw)


class _Binary(LGBMObjective):
	metric = "binary_logloss"

	def __init__(
		self, name: str, scale: float, positive_weight: float | None, *, unbalanced: bool
	) -> None:
		super().__init__(name)
		self.scale = scale
		self.positive_weight = positive_weight
		self.unbalanced = unbalanced

	def gradients(
		self, labels: np.ndarray, raw: np.ndarray, weights: np.ndarray | None
	) -> tuple[np.ndarray, np.ndarray]:
		gradients, hessians = _logistic(labels > 0, raw[:, 0], self.scale)
		scales = self._label_weights(labels > 0)
		if weights is not None:
			scales = scales * weights

		return (gradients * scales)[:, np.newaxis], (hessians * scales)[:, np.newaxis]

	def start(self, labels: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
		mean = _mean((labels > 0).astype(np.float64), weights)

		return np.array([0.0 if mean is None else _logit(mean) / self.scale])

	def transform(self, raw: np.ndarray) -> np.ndarray:
		return sigmoid(self.scale * raw)

	def _label_weights(self, positive: np.ndarray) -> np.ndarray:
		"""Weight of each label from ``scale_pos_weight`` or the balance of the counts."""
		if self.unbalanced:
			n_positive = int(positive.sum())
			n_negative = len(positive) - n_positive
			if n_positive and n_negative:
				minority = positive if n_positive < n_negative else ~positive
				ratio = max(n_positive, n_negative) / min(n_positive, n_negative)
				return np.where(minority, ratio, 1.0)

			return np.ones(len(positive))

		factor = 1.0 if self.positive_weight is None else self.positive_weight

		return np.where(positive, factor, 1.0)


class _CrossEntropy(LGBMObjective):
	metric = "cross_entropy"

	def check(self, labels: np.ndarray, weights: np.ndarray | None) -> None:
		_check_probabilities(self.name, labels)
		if weights is not None and not weights.sum():
			raise ValueError(f"[{self.name}]: sum of weights is zero")

	def start(self, labels: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
		return np.array([_logit(_mean(labels, weights) or 0.0)])

	def transform(self, raw: np.ndarray) -> np.ndarray:
		return sigmoid(raw)

	def _derivatives(self, labels: np.ndarray, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		probabilities = sigmoid(raw)
		# LightGBM forms the gradient from both classes, with the label's complement in single
		# precision.
		gradients = probabilities * as_single(1 - labels) - (1 - probabilities) * labels

		return gradients, probabilities * (1 - probabilities)


class _CrossEntropyLambda(_CrossEntropy):
	metric = "cross_entropy_lambda"

	def gradients(
		self, labels: np.ndarray, raw: np.ndarray, weights: np.ndarray | None
	) -> tuple[np.ndarray, np.ndarray]:
		# The weight scales the intensity inside the loss rather than the loss itself.
		scores = raw[:, 0]
		scales = np.ones(len(scores)) if weights is None else weights
		intensities = scales * np.logaddexp(0, scores)
		probabilities = sigmoid(scores)
		hits = -np.expm1(-intensities)
		ratios = 1 - labels / hits
		gradients = scales * probabilities * ratios
		hessians = scales * probabilities * (1 - probabilities) * ratios + (
			scales**2 * probabilities**2 * labels * np.exp(-intensities) / hits**2
		)

		return gradients[:, np.newaxis], hessians[:, np.newaxis]

	def start(self, labels: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
		return np.array([np.log(np.expm1(_mean(labels, weights) or 0.0))])

	def transform(self, raw: np.ndarray) -> np.ndarray:
		return np.logaddexp(0, raw)


class _Softmax(LGBMObjective):
	metric = "multi_logloss"

	def check(self, labels: np.ndarray, weights: np.ndarray | None) -> None:
		_check_classes(labels, self.n_outputs)

	def gradients(
		self, labels: np.ndarray, raw: np.ndarray, weights: np.ndarray | None
	) -> tuple[np.ndarray, np.ndarray]:
		n_classes = self.n_outputs
		probabilities = softmax(raw, axis=1)
		gradients = probabilities - (labels[:, np.newaxis] == np.arange(n_classes))
		hessians = n_classes / (n_classes - 1) * probabilities * (1 - probabilities)
		if weights is not None:
			gradients, hessians = (
				gradients * weights[:, np.newaxis],
				hessians * weights[:, np.newaxis],
			)

		return gradients, hessians

	def start(self, labels: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
		return np.log(_class_shares(labels, weights, self.n_outputs))

	def transform(self, raw: np.ndarray) -> np.ndarray:
		return softmax(raw, axis=1)


class _OneVersusAll(LGBMObjective):
	metric = "multi_logloss"

	def __init__(self, name: str, n_classes: int, binary: _Binary) -> None:
		super().__init__(name, n_classes)
		self.binary = binary

	def check(self, labels: np.ndarray, weights: np.ndarray | None) -> None:
		_check_classes(labels, self.n_outputs)

	def gradients(
		self, labels: np.ndarray, raw: np.ndarray, weights: np.ndarray | None
	) -> tuple[np.ndarray, np.ndarray]:
		found = [
			self.binary.gradients((labels == k).astype(np.float64), raw[:, [k]], weights)
			for k in range(self.n_outputs)
		]

		return np.hstack([g for g, _ in found]), np.hstack([h for _, h in found])

	def start(self, labels: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
		shares = _class_shares(labels, weights, self.n_outputs)

		return np.array([_logit(share) for share in shares]) / self.binary.scale

	def transform(self, raw: np.ndarray) -> np.ndarray:
		return sigmoid(self.binary.scale * raw)


class CustomObjective(LGBMObjective):
	"""Objective given as a function of the labels and raw scores, starting from 0."""

	metric = ""

	def __init__(self, function: Callable[..., Any], n_outputs: int) -> None:
		super().__init__("custom", n_outputs)
		self.function = function
		self.n_arguments = len(inspect.signature(function).parameters)
		if self.n_arguments not in (2, 3, 4):
			raise TypeError(
				"Self-defined objective function should have 2, 3 or 4 arguments, "
				f"got {self.n_arguments}"
			)

		self.given_weights: np.ndarray | None = None
		self.group_sizes: np.ndarray | None = None

	def gradients(
		self, labels: np.ndarray, raw: np.ndarray, weights: np.ndarray | None
	) -> tuple[np.ndarray, np.ndarray]:
		"""Gradients and Hessians that the function gives, which apply no weights of their own."""
		scores = raw[:, 0] if self.n_outputs == 1 else raw
		arguments = [labels.astype(np.float32), scores, self.given_weights, self.group_sizes]
		gradients, hessians = self.function(*arguments[: self.n_arguments])
		gradients, hessians = np.asarray(gradients, np.float64), np.asarray(hessians, np.float64)

		n_samples, n_outputs = raw.shape
		if gradients.size != n_samples * n_outputs or hessians.size != n_samples * n_outputs:
			raise ValueError(
				f"Lengths of gradient ({gradients.size}) and Hessian ({hessians.size}) don't match "
				f"training data length ({n_samples}) * number of models per one iteration "
				f"({n_outputs})"
			)

		return _as_columns(gradients, raw.shape), _as_columns(hessians, raw.shape)

	def start(self, labels: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
		return np.zeros(self.n_outputs)


def objective_for(
	objective: Objective, params: LGBMParams, *, classifier: bool, n_classes: int
) -> LGBMObjective:
	"""Objective for the ``objective`` argument of a model fitted to ``n_classes`` classes."""
	n_outputs = n_classes if classifier and n_classes > 2 else params.num_class
	if callable(objective):
		return CustomObjective(objective, n_outputs)

	name = NAMES.get(objective)
	if name in MULTICLASS:
		if n_outputs < 2:
			raise ValueError(
				"Number of classes should be specified and greater than 1 for multiclass training"
			)
	elif n_outputs != 1:
		raise ValueError("Number of classes must be 1 for non-multiclass training")

	if name is None:
		if objective in RANKING:
			raise ValueError("Ranking tasks require query information")
		if objective in UNSET:
			raise ValueError("No objective function provided")

		raise ValueError(f"Unknown objective type name: {objective}")

	found = _named(name, params, n_outputs, square_root=params.reg_sqrt and name in SQUARE_ROOTED)
	if name == "regression" and objective in ROOT_ALIASES:
		found.metric = "rmse"

	return found


def _named(name: str, params: LGBMParams, n_outputs: int, *, square_root: bool) -> LGBMObjective:
	if name in ("binary", "multiclassova"):
		if params.is_unbalance and params.scale_pos_weight not in (None, 1.0):
			raise ValueError("Cannot set is_unbalance and scale_pos_weight at the same time")

		binary = _Binary(
			name, params.sigmoid, params.scale_pos_weight, unbalanced=params.is_unbalance
		)
		return binary if name == "binary" else _OneVersusAll(name, n_outputs, binary)

	makers: dict[str, Callable[[], LGBMObjective]] = {
		"regression": lambda: _SquaredError(name, square_root=square_root),
		"regression_l1": lambda: _AbsoluteError(name, square_root=square_root),
		"quantile": lambda: _Quantile(name, params.alpha, square_root=square_root),
		"huber": lambda: _Huber(name, params.alpha),
		"fair": lambda: _Fair(name, params.fair_c, square_root=square_root),
		"mape": lambda: _AbsolutePercentageError(name, square_root=square_root),
		"poisson": lambda: _Poisson(name, params.poisson_max_delta_step),
		"gamma": lambda: _Gamma(name),
		"tweedie": lambda: _Tweedie(name, params.tweedie_variance_power),
		"cross_entropy": lambda: _CrossEntropy(name),
		"cross_entropy_lambda": lambda: _CrossEntropyLambda(name),
		"multiclass": lambda: _Softmax(name, n_outputs),
	}

	return makers[name]()


def _mean(values: np.ndarray, weights: np.ndarray | None) -> float | None:
	"""Weighted mean of ``values``, None if the weights add up to 0."""
	if weights is None:
		return float(values.mean())

	total = weights.sum()

	return float(weights @ values / total) if total else None


def _class_shares(labels: np.ndarray, weights: np.ndarray | None, n_classes: int) -> np.ndarray:
	weights = np.ones(len(labels)) if weights is None else weights
	totals = np.bincount(labels.astype(np.intp), weights, minlength=n_classes)
	total = totals.sum()
	shares = totals / total if total else np.full(n_classes, 1 / n_classes)

	return np.clip(shares, SMALLEST_PROBABILITY, 1 - SMALLEST_PROBABILITY)


def _logit(probability: float) -> float:
	clipped = min(max(probability, SMALLEST_PROBABILITY), 1 - SMALLEST_PROBABILITY)

	return float(np.log(clipped / (1 - clipped)))


def _logistic(positive: np.ndarray, raw: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
	"""Gradients and Hessians of the logistic loss of ``scale`` times the raw scores."""
	signs = np.where(positive, 1.0, -1.0)
	responses = -signs * scale / (1 + np.exp(signs * scale * raw))
	sizes = np.abs(responses)

	return responses, sizes * (scale - sizes)


def _check_probabilities(name: str, labels: np.ndarray) -> None:
	outside = np.flatnonzero((labels < 0) | (labels > 1))
	if len(outside):
		index = int(outside[0])
		raise ValueError(
			f"[{name}]: does not tolerate element [#{index} = {labels[index]:g}] outside [0, 1]"
		)


def _check_classes(labels: np.ndarray, n_classes: int) -> None:
	outside = np.flatnonzero((labels < 0) | (labels >= n_classes))
	if len(outside):
		raise ValueError(
			f"Label must be in [0, {n_classes}), but found {int(labels[outside[0]])} in label"
		)


def _percentile_start(labels: np.ndarray, alpha: float, weights: np.ndarray | None) -> np.ndarray:
	# LightGBM keeps the starting percentile, unlike those of the leaves, in single precision.
	return as_single(np.array([percentile(labels, alpha, weights)]))


def _as_columns(values: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
	# A flat array lists the samples of one class after another.
	if values.ndim == 1:
		return values.reshape(shape[1], shape[0]).T

	return values.reshape(shape)
