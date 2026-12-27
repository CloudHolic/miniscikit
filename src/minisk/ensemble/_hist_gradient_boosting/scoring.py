"""Scores after each round, and the rule that ends the training once they stop improving."""

import inspect
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from minisk._boosting.raw_scores import RawScores
from minisk._core.labels import as_labels
from minisk._core.roc import ranked_totals, roc_area
from minisk._core.scores import matches, r2
from minisk.ensemble._hist_gradient_boosting.data import Samples

MAX_SCORED_SAMPLES = 10_000


def _accuracy(truth: np.ndarray, predicted: np.ndarray, weights: np.ndarray) -> float:
	return float(np.average(matches(as_labels(truth), as_labels(predicted)), weights=weights))


def _r2(truth: np.ndarray, predicted: np.ndarray, weights: np.ndarray) -> float:
	return r2(_as_numbers(truth), _as_numbers(predicted), weights)


def _negated_mse(truth: np.ndarray, predicted: np.ndarray, weights: np.ndarray) -> float:
	errors = (_as_numbers(truth) - _as_numbers(predicted)) ** 2

	return -float(np.average(errors, weights=weights))


def _negated_rmse(truth: np.ndarray, predicted: np.ndarray, weights: np.ndarray) -> float:
	return -float(np.sqrt(-_negated_mse(truth, predicted, weights)))


METRICS = {
	"accuracy": _accuracy,
	"r2": _r2,
	"neg_mean_squared_error": _negated_mse,
	"neg_root_mean_squared_error": _negated_rmse,
}
SCORERS = ("loss", "roc_auc", *METRICS)


@dataclass(frozen=True)
class ScoredSamples:
	"""Samples to score, which stand in these ``rows`` of the raw predictions."""

	samples: Samples
	scores: RawScores
	rows: np.ndarray | slice

	@property
	def raw(self) -> np.ndarray:
		"""Raw predictions of the samples after the last round."""
		return self.scores.current[self.rows]


class EarlyStopping:
	"""Scores of the training and maybe the validation samples, the last of which decide."""

	def __init__(
		self,
		score: Callable[[Samples, np.ndarray], float],
		parts: list[ScoredSamples],
		histories: list[list[float]],
		n_iter_no_change: int,
		tol: float,
	) -> None:
		self.score = score
		self.parts = parts
		self.histories = histories
		self.n_iter_no_change = n_iter_no_change
		self.tol = tol

	def record(self) -> None:
		"""Add the scores after the last round."""
		for part, history in zip(self.parts, self.histories, strict=True):
			history.append(self.score(part.samples, part.raw))

	def runs_out(self) -> bool:
		"""Whether none of the latest scores is better than the one just before them."""
		scores = self.histories[-1]
		if len(scores) <= self.n_iter_no_change:
			return False

		reference, *recent = scores[-self.n_iter_no_change - 1 :]

		return not any(score > reference + self.tol for score in recent)


def scored_rows(y: np.ndarray, rng: np.random.Generator, *, stratified: bool) -> np.ndarray:
	"""Rows of at most ``MAX_SCORED_SAMPLES`` samples, with each class in proportion."""
	if len(y) <= MAX_SCORED_SAMPLES:
		return np.arange(len(y))

	order = rng.permutation(len(y))
	if stratified:
		order = order[np.argsort(y[order], kind="stable")]
	steps = np.arange(MAX_SCORED_SAMPLES) + rng.random()

	return order[(steps * (len(y) / MAX_SCORED_SAMPLES)).astype(np.intp)]


def area_under_curve(y: np.ndarray, raw: np.ndarray, weights: np.ndarray) -> float:
	"""Area under the receiver operating characteristic curve of 2 classes."""
	return roc_area(*ranked_totals(y == 1, raw[:, 0], weights))


def takes_weights(function: Callable[..., object]) -> bool:
	"""Whether the function has the argument ``sample_weight``."""
	parameters = inspect.signature(function).parameters

	return "sample_weight" in parameters or any(
		parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
	)


def _as_numbers(values: np.ndarray) -> np.ndarray:
	try:
		return values.astype(np.float64)
	except ValueError:
		raise ValueError("Scores of errors need numbers, but the classes are strings") from None
