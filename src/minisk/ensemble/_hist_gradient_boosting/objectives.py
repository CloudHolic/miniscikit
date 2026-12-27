"""Objectives: the starting predictions, the gradients and the values of the leaves."""

import numpy as np

from minisk._boosting.leaf_values import renew_leaves
from minisk._boosting.quantiles import lower_quantile
from minisk._losses.absolute_error import AbsoluteError
from minisk._losses.gamma import Gamma
from minisk._losses.logistic import Logistic
from minisk._losses.loss import Loss
from minisk._losses.poisson import Poisson
from minisk._losses.quantile import Quantile
from minisk._losses.softmax import Softmax
from minisk._losses.squared_error import SquaredError
from minisk._trees.structure import Tree
from minisk.ensemble._hist_gradient_boosting.data import Samples

PROBABILITY_MARGIN = float(np.finfo(np.float64).eps)


class Objective:
	"""Loss that the trees lower, with ``n_outputs`` trees in each round."""

	n_outputs = 1

	def __init__(self, loss: Loss) -> None:
		self.loss = loss

	def check(self, y: np.ndarray) -> None:
		"""Raise an error if the loss is not defined for one of the targets."""

	def start(self, data: Samples) -> np.ndarray:
		"""Best constant raw prediction of each output."""
		return self.loss.link(np.average(self._outputs(data.y), axis=0, weights=data.weights))

	def derivatives(self, y: np.ndarray, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		"""Gradients and Hessians of the loss, one column per output."""
		outputs = self._outputs(y)

		return self.loss.gradient(outputs, raw), self.loss.hessian(outputs, raw)

	def with_leaf_values(
		self,
		tree: Tree,
		prepared: np.ndarray,
		data: Samples,
		raw: np.ndarray,
		directions: np.ndarray,
	) -> Tree:
		"""``tree`` with the leaf values that lower the loss the most."""
		return tree

	def score(self, data: Samples, raw: np.ndarray) -> float:
		"""Negated mean loss, without the terms that only depend on the targets."""
		losses = self.loss.loss(self._outputs(data.y), raw)

		return -float(np.average(losses, weights=data.weights))

	def _outputs(self, y: np.ndarray) -> np.ndarray:
		return y[:, np.newaxis]


class SquaredErrorObjective(Objective):
	"""Squared error."""

	def __init__(self) -> None:
		super().__init__(SquaredError())


class PoissonObjective(Objective):
	"""Poisson deviance, for non-negative targets."""

	def __init__(self) -> None:
		super().__init__(Poisson())

	def check(self, y: np.ndarray) -> None:
		"""Raise an error if a target is negative."""
		if (y < 0).any():
			raise ValueError('loss="poisson" needs non-negative targets')

	def start(self, data: Samples) -> np.ndarray:
		"""Logarithm of the mean."""
		if not np.average(data.y, weights=data.weights) > 0:
			raise ValueError('loss="poisson" needs targets with a positive mean')

		return super().start(data)


class GammaObjective(Objective):
	"""Gamma deviance, for positive targets."""

	def __init__(self) -> None:
		super().__init__(Gamma())

	def check(self, y: np.ndarray) -> None:
		"""Raise an error if a target is not positive."""
		if (y <= 0).any():
			raise ValueError('loss="gamma" needs positive targets')


class QuantileObjective(Objective):
	"""Loss whose best constant prediction is the quantile at ``level``."""

	def __init__(self, loss: Loss, level: float) -> None:
		super().__init__(loss)
		self.level = level

	def start(self, data: Samples) -> np.ndarray:
		"""Quantile of the targets."""
		return np.array([self._quantile(data.y, data.weights)])

	def derivatives(self, y: np.ndarray, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		"""Gradients of the loss and Hessians of 1, one column per output."""
		# The loss has no gradient at 0, so a target met exactly counts as one above.
		sides = np.where(self._outputs(y) >= raw, 1.0, -1.0)

		return self.loss.gradient(sides, np.zeros_like(raw)), np.ones_like(raw)

	def with_leaf_values(
		self,
		tree: Tree,
		prepared: np.ndarray,
		data: Samples,
		raw: np.ndarray,
		directions: np.ndarray,
	) -> Tree:
		"""``tree`` with the quantile of the residuals in each leaf."""
		residuals, weights = data.y - raw[:, 0], data.weights

		def value(members: np.ndarray) -> float:
			return self._quantile(residuals[members], None if weights is None else weights[members])

		return renew_leaves(tree, prepared, np.arange(len(prepared)), value, directions)

	def _quantile(self, values: np.ndarray, weights: np.ndarray | None) -> float:
		if weights is None:
			return float(np.quantile(values, self.level))

		return lower_quantile(values, self.level, weights)


class AbsoluteErrorObjective(QuantileObjective):
	"""Absolute error."""

	def __init__(self) -> None:
		super().__init__(AbsoluteError(), 0.5)


class PinballObjective(QuantileObjective):
	"""Pinball loss of the quantile at ``level``."""

	def __init__(self, level: float) -> None:
		super().__init__(Quantile(level), level)


class BinaryObjective(Objective):
	"""Logistic loss of 2 classes."""

	def __init__(self) -> None:
		super().__init__(Logistic())

	def start(self, data: Samples) -> np.ndarray:
		"""Logit of the share of the second class."""
		share = np.average(data.y, weights=data.weights)

		return self.loss.link(np.clip([share], PROBABILITY_MARGIN, 1 - PROBABILITY_MARGIN))


class MulticlassObjective(Objective):
	"""Logistic loss of several classes, each with its own trees."""

	def __init__(self, n_classes: int) -> None:
		super().__init__(Softmax())
		self.n_outputs = n_classes

	def start(self, data: Samples) -> np.ndarray:
		"""Logarithm of the share of each class, less their mean."""
		counts = np.bincount(data.y.astype(np.intp), data.weights, minlength=self.n_outputs)
		start = self.loss.link(np.maximum(counts / counts.sum(), PROBABILITY_MARGIN))

		return start - start.mean()

	def _outputs(self, y: np.ndarray) -> np.ndarray:
		return y
