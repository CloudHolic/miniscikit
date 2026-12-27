"""Objectives: the targets of the trees, the values of their leaves and the scores of rounds."""

from abc import ABC, abstractmethod

import numpy as np

from minisk._boosting.leaf_values import renew_leaves
from minisk._boosting.quantiles import lower_quantile
from minisk._losses.absolute_error import AbsoluteError
from minisk._losses.exponential import Exponential
from minisk._losses.huber import Huber
from minisk._losses.logistic import Logistic
from minisk._losses.loss import Loss
from minisk._losses.quantile import Quantile
from minisk._losses.softmax import Softmax
from minisk._losses.squared_error import SquaredError
from minisk._trees.structure import Tree
from minisk.ensemble._gradient_boosting.data import Samples
from minisk.ensemble._gradient_boosting.initial import (
	ConstantRegressor,
	InitialClassifier,
	InitialEstimator,
	PriorClassifier,
)

MIN_CURVATURE = 1e-150
PROBABILITY_MARGIN = float(np.finfo(np.float64).eps)


class Objective(ABC):
	"""Loss that the trees lower, with ``n_outputs`` trees in each round."""

	n_outputs = 1

	def __init__(self, loss: Loss, score_scale: float = 1.0) -> None:
		self.loss = loss
		self.score_scale = score_scale

	@abstractmethod
	def prior(self) -> InitialEstimator:
		"""Estimator of the best constant prediction."""

	@abstractmethod
	def starting_scores(self, init: InitialEstimator, X: np.ndarray) -> np.ndarray:
		"""Raw predictions, one column per output, that give the predictions of ``init``."""

	def fitted_to(self, data: Samples) -> Objective:
		"""Objective of the next round, given the predictions so far."""
		return self

	def targets(self, data: Samples) -> np.ndarray:
		"""Negative gradients that the trees of the round fit, one column per output."""
		return -self.loss.gradient(self._outputs(data.y), data.raw)

	def with_leaf_values(self, tree: Tree, data: Samples, rows: np.ndarray, output: int) -> Tree:
		"""``tree`` with the leaf values that lower the loss of the ``rows`` the most."""
		return renew_leaves(
			tree, data.X, rows, lambda members: self._leaf_value(data, members, output)
		)

	def score(self, data: Samples, chosen: np.ndarray | None = None) -> float:
		"""Weighted mean loss of the ``chosen`` samples, NaN if they have no weight."""
		losses, weights = self.loss.loss(self._outputs(data.y), data.raw), data.weights
		if chosen is not None:
			losses, weights = losses[chosen], weights[chosen]
		if not weights.any():
			return np.nan

		return self.score_scale * float(np.average(losses, weights=weights))

	@abstractmethod
	def _leaf_value(self, data: Samples, members: np.ndarray, output: int) -> float: ...

	def _outputs(self, y: np.ndarray) -> np.ndarray:
		return y[:, np.newaxis]


class _ResidualObjective(Objective):
	def starting_scores(self, init: InitialEstimator, X: np.ndarray) -> np.ndarray:
		return np.asarray(init.predict(X), dtype=np.float64).reshape(len(X), 1)

	def _leaf_value(self, data: Samples, members: np.ndarray, output: int) -> float:
		residuals = data.y[members] - data.raw[members, output]

		return self._center(residuals, data.weights[members])

	@abstractmethod
	def _center(self, residuals: np.ndarray, weights: np.ndarray) -> float: ...


class SquaredErrorObjective(_ResidualObjective):
	"""Squared error."""

	def __init__(self) -> None:
		super().__init__(SquaredError(), score_scale=2.0)

	def prior(self) -> InitialEstimator:
		"""Estimator of the mean."""
		return ConstantRegressor()

	def _center(self, residuals: np.ndarray, weights: np.ndarray) -> float:
		return float(np.average(residuals, weights=weights))


class AbsoluteErrorObjective(_ResidualObjective):
	"""Absolute error."""

	def __init__(self) -> None:
		super().__init__(AbsoluteError())

	def prior(self) -> InitialEstimator:
		"""Estimator of the median."""
		return ConstantRegressor(quantile=0.5)

	def targets(self, data: Samples) -> np.ndarray:
		"""Sign of each residual, positive for 0."""
		return np.where(self._outputs(data.y) >= data.raw, 1.0, -1.0)

	def _center(self, residuals: np.ndarray, weights: np.ndarray) -> float:
		return lower_quantile(residuals, 0.5, weights)


class QuantileObjective(_ResidualObjective):
	"""Pinball loss of the ``alpha`` quantile."""

	def __init__(self, alpha: float) -> None:
		super().__init__(Quantile(alpha))
		self.alpha = alpha

	def prior(self) -> InitialEstimator:
		"""Estimator of the quantile."""
		return ConstantRegressor(quantile=self.alpha)

	def targets(self, data: Samples) -> np.ndarray:
		"""``alpha`` for targets of at least the prediction, and ``alpha - 1`` for the others."""
		return np.where(self._outputs(data.y) >= data.raw, self.alpha, self.alpha - 1)

	def _center(self, residuals: np.ndarray, weights: np.ndarray) -> float:
		return lower_quantile(residuals, self.alpha, weights)


class HuberObjective(_ResidualObjective):
	"""Huber loss, quadratic up to the ``alpha`` quantile of the absolute residuals."""

	def __init__(self, alpha: float, delta: float = 1.0) -> None:
		super().__init__(Huber(delta))
		self.alpha = alpha
		self.delta = delta

	def prior(self) -> InitialEstimator:
		"""Estimator of the median."""
		return ConstantRegressor(quantile=0.5)

	def fitted_to(self, data: Samples) -> Objective:
		"""Objective whose loss is quadratic up to the current quantile."""
		delta = lower_quantile(np.abs(data.y - data.raw[:, 0]), self.alpha, data.weights)

		# The loss is undefined for 0, which the quantile is once most targets are met exactly.
		return HuberObjective(self.alpha, max(delta, float(np.finfo(np.float64).tiny)))

	def _center(self, residuals: np.ndarray, weights: np.ndarray) -> float:
		median = lower_quantile(residuals, 0.5, weights)
		clipped = np.clip(residuals - median, -self.delta, self.delta)

		return median + float(np.average(clipped, weights=weights))


class _ProbabilityObjective(Objective):
	n_classes = 2

	def prior(self) -> InitialEstimator:
		return PriorClassifier()

	def starting_scores(self, init: InitialEstimator, X: np.ndarray) -> np.ndarray:
		if not isinstance(init, InitialClassifier):
			raise ValueError(f"The initial estimator {init!r} needs the method predict_proba")

		probabilities = np.asarray(init.predict_proba(X), dtype=np.float64)
		if probabilities.shape != (len(X), self.n_classes):
			raise ValueError(
				f"The initial estimator must predict {self.n_classes} probabilities per sample, "
				f"got the shape {probabilities.shape}"
			)

		return self._raw_scores(np.clip(probabilities, PROBABILITY_MARGIN, 1 - PROBABILITY_MARGIN))

	def _raw_scores(self, probabilities: np.ndarray) -> np.ndarray:
		return self.loss.link(probabilities[:, 1:])

	def _leaf_value(self, data: Samples, members: np.ndarray, output: int) -> float:
		y, raw, weights = self._outputs(data.y[members]), data.raw[members], data.weights[members]
		slope = float(weights @ self.loss.gradient(y, raw)[:, output])
		curvature = float(weights @ self.loss.hessian(y, raw)[:, output])

		return 0.0 if curvature < MIN_CURVATURE else -slope / curvature


class BinaryObjective(_ProbabilityObjective):
	"""Logistic loss of 2 classes."""

	def __init__(self) -> None:
		super().__init__(Logistic(), score_scale=2.0)


class ExponentialObjective(_ProbabilityObjective):
	"""Exponential loss of 2 classes."""

	def __init__(self) -> None:
		super().__init__(Exponential())


class MulticlassObjective(_ProbabilityObjective):
	"""Logistic loss of several classes, each with its own trees."""

	def __init__(self, n_classes: int) -> None:
		super().__init__(Softmax())
		self.n_outputs = n_classes
		self.n_classes = n_classes

	def _raw_scores(self, probabilities: np.ndarray) -> np.ndarray:
		scores = self.loss.link(probabilities)

		return scores - scores.mean(axis=1, keepdims=True)

	def _leaf_value(self, data: Samples, members: np.ndarray, output: int) -> float:
		share = (self.n_classes - 1) / self.n_classes

		return share * super()._leaf_value(data, members, output)

	def _outputs(self, y: np.ndarray) -> np.ndarray:
		return y
