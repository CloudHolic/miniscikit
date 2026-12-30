"""Losses in the form that training uses, with their starting scores."""

from collections.abc import Callable
from typing import Protocol, runtime_checkable

import numpy as np

from minisk._losses.expectile import Expectile
from minisk._losses.focal import Focal
from minisk._losses.logistic import Logistic
from minisk._losses.lq import Lq
from minisk._losses.poisson import Poisson
from minisk._losses.squared_error import SquaredError
from minisk._losses.tweedie import Tweedie
from minisk.extra.catboost._objectives.losses import (
	AbsolutePercentage,
	CoxHazard,
	GaussianLikelihood,
	LogCoshCenters,
	LogLinearPinball,
	MultiClass,
	OneVersusAll,
	OpenHuber,
	Pinball,
	PresentSquaredError,
	SquaredPercentage,
)
from minisk.extra.catboost._objectives.survival import DISTRIBUTIONS, AcceleratedFailureTime
from minisk.extra.catboost._settings.descriptions import Description
from minisk.extra.catboost._target_rows import TargetRows

MARGIN = 1e-6
WIDEST_MARGIN = 0.01


class TrainingLoss(Protocol):
	"""Loss of samples from columns of targets and raw scores."""

	def loss(self, y: np.ndarray, raw: np.ndarray, /) -> np.ndarray:
		"""Loss of each sample."""
		...

	def gradient(self, y: np.ndarray, raw: np.ndarray, /) -> np.ndarray:
		"""Derivative of the loss by each raw score."""
		...

	def hessian(self, y: np.ndarray, raw: np.ndarray, /) -> np.ndarray:
		"""Second derivative by each raw score, or by each pair of them."""
		...


@runtime_checkable
class ExactLeaves(Protocol):
	"""Loss whose best leaf values can be found without steps."""

	def leaf_values(
		self,
		y: np.ndarray,
		raw: np.ndarray,
		weights: np.ndarray,
		leaves: np.ndarray,
		n_leaves: int,
	) -> np.ndarray:
		"""Values of the leaves that minimize the loss when added to ``raw``."""
		...


class Objective:
	"""What training needs to know of a loss, with the weights already multiplied in."""

	# Whether only the differences of the raw scores matter, so that the leaves average to 0.
	centers_leaves = False
	# Whether pairs of samples, rather than their targets, tell what to learn.
	reads_pairs = False
	# Whether the pairs between the leaves settle the values of all of them together.
	joins_leaves = False

	def __init__(self, n_outputs: int, *, always_starts: bool = False) -> None:
		self.n_outputs = n_outputs
		# Whether training starts from the average even if it is not asked to.
		self.always_starts = always_starts

	def prepared(self, targets: TargetRows, rng: np.random.Generator) -> TargetRows:
		"""The ``targets`` with all that the loss reads, after a check of them."""
		return targets

	def drawn(self, targets: TargetRows, raw: np.ndarray, rng: np.random.Generator) -> TargetRows:
		"""The ``targets`` with what the loss draws at random for these raw scores."""
		return targets

	def gradients(self, targets: TargetRows, raw: np.ndarray) -> np.ndarray:
		"""Weighted slope toward a lower loss of each sample and output."""
		return self.derivatives(targets, raw)[0]

	def derivatives(self, targets: TargetRows, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		"""The gradients with the weighted second derivatives by each output, or by each pair."""
		raise NotImplementedError

	def divisors(self, targets: TargetRows) -> np.ndarray:
		"""Weight of each sample that its gradient is averaged by."""
		return targets.weights

	def total(self, targets: TargetRows, raw: np.ndarray) -> float:
		"""Weighted sum of the losses."""
		raise NotImplementedError

	def exact_leaves(
		self, targets: TargetRows, raw: np.ndarray, leaves: np.ndarray, n_leaves: int
	) -> np.ndarray:
		"""Values of the leaves that minimize the loss when added to ``raw``."""
		raise NotImplementedError

	def start(self, targets: TargetRows) -> np.ndarray:
		"""Best raw scores for all the samples alike."""
		raise NotImplementedError


class LossObjective(Objective):
	"""Objective of a loss that has a name."""

	def __init__(
		self,
		loss: TrainingLoss,
		n_outputs: int,
		start: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
		*,
		always_starts: bool = False,
	) -> None:
		super().__init__(n_outputs, always_starts=always_starts)
		self.loss = loss
		self._start = start

	def gradients(self, targets: TargetRows, raw: np.ndarray) -> np.ndarray:
		"""Weighted slope toward a lower loss of each sample and output."""
		return -self.loss.gradient(targets.y, raw) * targets.weights[:, np.newaxis]

	def derivatives(self, targets: TargetRows, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		"""The gradients with the weighted second derivatives by each output, or by each pair."""
		curvatures = self.loss.hessian(targets.y, raw)
		factors = targets.weights.reshape(-1, *[1] * (curvatures.ndim - 1))

		return self.gradients(targets, raw), curvatures * factors

	def total(self, targets: TargetRows, raw: np.ndarray) -> float:
		"""Weighted sum of the losses."""
		return float(self.loss.loss(targets.y, raw) @ targets.weights)

	def exact_leaves(
		self, targets: TargetRows, raw: np.ndarray, leaves: np.ndarray, n_leaves: int
	) -> np.ndarray:
		"""Values of the leaves that minimize the loss when added to ``raw``."""
		if not isinstance(self.loss, ExactLeaves):
			raise TypeError(f"{type(self.loss).__name__} has no exact leaf values")

		return self.loss.leaf_values(targets.y, raw, targets.weights, leaves, n_leaves)

	def start(self, targets: TargetRows) -> np.ndarray:
		"""Best raw scores for all the samples alike."""
		if self._start is not None:
			return self._start(targets.y, targets.weights)

		nowhere = np.zeros((len(targets), self.n_outputs))

		return self.exact_leaves(targets, nowhere, np.zeros(len(targets), dtype=np.intp), 1)[0]


def objective_for(loss: Description, n_targets: int, n_classes: int) -> LossObjective:
	"""Objective of the ``loss``, whose options are checked here."""
	match loss.name:
		case "RMSE" | "MultiRMSE":
			return LossObjective(SquaredError(), n_targets, _averages)
		case "MultiRMSEWithMissingValues":
			return LossObjective(PresentSquaredError(), n_targets, _averages)
		case "MAE":
			return LossObjective(Pinball([0.5], MARGIN), 1)
		case "Quantile":
			alpha = loss.real("alpha", 0.5, low=0, high=1)
			return LossObjective(Pinball([alpha], _margin(loss)), 1)
		case "MultiQuantile":
			alphas = _alphas(loss)
			return LossObjective(Pinball(alphas, _margin(loss)), len(alphas))
		case "MAPE":
			return LossObjective(AbsolutePercentage(), 1)
		case "RMSPE":
			return LossObjective(SquaredPercentage(), 1)
		case "LogCosh":
			return LossObjective(LogCoshCenters(), 1)
		case "LogLinQuantile":
			alpha = loss.real("alpha", 0.5, low=0, high=1, open_low=True, open_high=True)
			return LossObjective(LogLinearPinball(alpha), 1)
		case "Lq":
			return LossObjective(Lq(loss.real("q", low=1)), 1)
		case "Huber":
			return LossObjective(OpenHuber(loss.real("delta", low=0, open_low=True)), 1)
		case "Expectile":
			return LossObjective(Expectile(loss.real("alpha", low=0, high=1)), 1)
		case "Poisson":
			return LossObjective(Poisson(), 1)
		case "Tweedie":
			power = loss.real("variance_power", low=1, high=2, open_low=True, open_high=True)
			return LossObjective(Tweedie(power), 1)
		case "RMSEWithUncertainty":
			return LossObjective(
				GaussianLikelihood(), 2, _average_and_deviation, always_starts=True
			)
		case "Cox":
			return LossObjective(CoxHazard(), 1)
		case "SurvivalAft":
			distribution = loss.options.get("dist", "Normal")
			if distribution not in DISTRIBUTIONS:
				raise ValueError(
					f"dist of SurvivalAft must be one of {', '.join(DISTRIBUTIONS)}, "
					f"got {distribution!r}"
				)
			scale = loss.real("scale", 1.0, low=0, open_low=True)
			return LossObjective(AcceleratedFailureTime(distribution, scale), 1)
		case "Logloss" | "CrossEntropy" | "MultiLogloss" | "MultiCrossEntropy":
			return LossObjective(Logistic(), n_targets, _log_odds)
		case "Focal":
			alpha = loss.real("focal_alpha", low=0, high=1, open_low=True, open_high=True)
			return LossObjective(Focal(alpha, loss.real("focal_gamma", low=0, open_low=True)), 1)
		case "MultiClass":
			return LossObjective(MultiClass(), n_classes)
		case "MultiClassOneVsAll":
			return LossObjective(OneVersusAll(), n_classes)
		case _:
			raise ValueError(f"{loss.name} loss is not supported")


def check_targets(loss: str, y: np.ndarray) -> None:
	"""Raise an error if the ``loss`` has no meaning for some of the targets."""
	match loss:
		case "Poisson" | "Tweedie" | "LogLinQuantile" if (y < 0).any():
			raise ValueError(f"Targets of {loss} must be non-negative")
		case "RMSPE" if (y == 0).any():
			raise ValueError("Targets of RMSPE must not be 0")
		case "MultiRMSEWithMissingValues" if np.isnan(y).all(axis=0).any():
			raise ValueError("Every column of the targets must have a value that is not missing")
		case "SurvivalAft":
			if y.shape[1] != 2:
				raise ValueError(
					"Survival regression objective/metrics require 2-dimensional target"
				)
			lower, upper = y.T
			if ((lower <= 0) & (upper <= 0)).any() or ((upper > 0) & (lower > upper)).any():
				raise ValueError(
					"Targets of SurvivalAft must be a lower and an upper time, at least one of "
					"them positive and the lower not above the upper"
				)


def _margin(loss: Description) -> float:
	return loss.real("delta", MARGIN, low=0, high=WIDEST_MARGIN)


def _alphas(loss: Description) -> list[float]:
	texts = loss.options.get("alpha", "").split(",")
	if len(texts) < 2:
		raise ValueError("Parameter alpha should contain at least two quantiles separated by comma")

	return [Description(loss.name, {"alpha": text}).real("alpha", low=0, high=1) for text in texts]


def _averages(y: np.ndarray, weights: np.ndarray) -> np.ndarray:
	"""Weighted average of the values of each target that are not missing."""
	shares = np.where(np.isnan(y), 0.0, weights[:, np.newaxis])
	totals = shares.sum(axis=0)
	sums = (np.nan_to_num(y) * shares).sum(axis=0)

	return np.divide(sums, totals, out=np.zeros(y.shape[1]), where=totals > 0)


def _log_odds(y: np.ndarray, weights: np.ndarray) -> np.ndarray:
	epsilon = np.finfo(np.float64).eps
	chances = np.clip(_averages(y, weights), epsilon, 1 - epsilon)

	return np.log(chances / (1 - chances))


def _average_and_deviation(y: np.ndarray, weights: np.ndarray) -> np.ndarray:
	average = _averages(y, weights)
	variance = _averages((y - average) ** 2, weights)

	return np.concatenate([average, np.log(np.maximum(variance, MARGIN**2)) / 2])
