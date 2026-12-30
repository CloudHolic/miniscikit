"""Losses and metrics defined by the user."""

from collections.abc import Sequence
from typing import Any

import numpy as np

from minisk.extra.catboost._objectives.objective import Objective
from minisk.extra.catboost._target_rows import TargetRows


class MultiTargetCustomObjective:
	"""Base of the losses of several targets that are defined by the user."""

	def calc_ders_multi(
		self, approxes: np.ndarray, targets: np.ndarray, weight: float
	) -> tuple[Sequence[float], Sequence[Sequence[float]]]:
		"""First and second derivatives of one sample, with the signs of the loss changed."""
		raise NotImplementedError


class MultiTargetCustomMetric:
	"""Base of the metrics of several targets that are defined by the user."""

	def evaluate(
		self,
		approxes: Sequence[np.ndarray],
		targets: Sequence[np.ndarray],
		weight: np.ndarray | None,
	) -> tuple[float, float]:
		"""Sum of the errors and of the weights, from the raw scores and targets by column."""
		raise NotImplementedError

	def is_max_optimal(self) -> bool:
		"""Whether greater values are better."""
		raise NotImplementedError

	def get_final_error(self, error: float, weight: float) -> float:
		"""Metric from the sums of the errors and of the weights."""
		raise NotImplementedError


MultiRegressionCustomObjective = MultiTargetCustomObjective
MultiRegressionCustomMetric = MultiTargetCustomMetric


class CustomObjective(Objective):
	"""Objective of a loss defined by the user, who multiplies the weights in."""

	def __init__(self, loss: Any, n_outputs: int, *, weighted: bool) -> None:
		super().__init__(n_outputs)
		self.loss = loss
		self.weighted = weighted
		self.several_targets = isinstance(loss, MultiTargetCustomObjective)
		self.by_sample = self.several_targets or n_outputs > 1
		method = "calc_ders_multi" if self.by_sample else "calc_ders_range"
		if not hasattr(loss, method):
			raise ValueError(f"loss_function for {n_outputs} outputs must have {method}: {loss!r}")

	def derivatives(self, targets: TargetRows, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		"""The gradients with the weighted second derivatives by each output, or by each pair."""
		y, weights = targets.y, targets.weights
		if not self.by_sample:
			given = weights if self.weighted else None
			pairs = np.array(self.loss.calc_ders_range(raw[:, 0], y[:, 0], given), dtype=np.float64)
			if pairs.shape != (len(y), 2):
				raise ValueError(
					f"calc_ders_range must return 2 derivatives for each of the {len(y)} samples, "
					f"got an array of shape {pairs.shape}"
				)
			return pairs[:, :1], -pairs[:, 1:]

		labels = list(y) if self.several_targets else y[:, 0].tolist()
		first = np.empty(raw.shape)
		second = np.empty((*raw.shape, raw.shape[1]))
		for row, (scores, target, weight) in enumerate(
			zip(raw, labels, weights.tolist(), strict=True)
		):
			slopes, bends = self.loss.calc_ders_multi(scores, target, weight)
			slopes, bends = np.asarray(slopes), np.asarray(bends)
			if slopes.shape != first.shape[1:] or bends.shape != second.shape[1:]:
				raise ValueError(
					f"calc_ders_multi must return {raw.shape[1]} first derivatives and the matrix "
					f"of second derivatives, got shapes {slopes.shape} and {bends.shape}"
				)
			first[row], second[row] = slopes, bends

		return first, -second


class CustomMetric:
	"""Metric defined by the user, as a function of targets, raw scores and weights."""

	def __init__(self, metric: Any, *, several_targets: bool) -> None:
		for method in ("evaluate", "is_max_optimal", "get_final_error"):
			if not callable(getattr(metric, method, None)):
				raise ValueError(
					f"eval_metric must be a string or an object with {method}, got {metric!r}"
				)
		if isinstance(metric, MultiTargetCustomMetric) != several_targets:
			raise ValueError(
				"Custom eval metric should be inherited from MultiTargetCustomMetric for "
				"multi-target objective, and only for it"
			)

		self.metric = metric
		self.several_targets = several_targets
		self.name = type(metric).__name__
		self.maximize = bool(metric.is_max_optimal())

	def __call__(self, y: np.ndarray, raw: np.ndarray, weights: np.ndarray) -> float:
		"""Metric of the raw scores."""
		targets = tuple(y.T) if self.several_targets else y[:, 0]
		given = None if (weights == 1).all() else weights
		error, total = self.metric.evaluate(tuple(raw.T), targets, given)

		return float(self.metric.get_final_error(error, total))
