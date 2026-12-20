"""Impurity criteria computed from per-sample statistics that add up over a node."""

from typing import Protocol

import numpy as np

from minisk._trees.monotonic import Bounds


class Objective(Protocol):
	"""Criterion whose statistics hold the sample weight in column 0."""

	def score(self, sums: np.ndarray, bounds: Bounds) -> np.ndarray:
		"""Score of each node, so that a split gains the children's scores less the parent's."""
		...

	def impurity(self, sums: np.ndarray) -> np.ndarray:
		"""Impurity of each node, averaged over the outputs."""
		...

	def value(self, sums: np.ndarray) -> np.ndarray:
		"""Prediction of one node, one row per output."""
		...

	def mean(self, sums: np.ndarray, bounds: Bounds) -> np.ndarray:
		"""Mean of the first target in each node, counting the last class as 1 and others as 0."""
		...

	def clip(self, value: np.ndarray, lower: float, upper: float) -> np.ndarray:
		"""Prediction ``value`` of one node with its mean kept within ``[lower, upper]``."""
		...


class _Classification:
	def __init__(self, n_classes: list[int]) -> None:
		self.n_classes = n_classes
		self.starts = 1 + np.cumsum([0, *n_classes[:-1]])

	def statistics(self, targets: np.ndarray, weights: np.ndarray) -> np.ndarray:
		"""Weight of each sample followed by its weighted class indicators."""
		indicators = [
			np.eye(n)[column] for n, column in zip(self.n_classes, targets.T, strict=True)
		]

		return _with_weights(weights, *indicators)

	def value(self, sums: np.ndarray) -> np.ndarray:
		value = np.zeros((len(self.n_classes), max(self.n_classes)))
		for output, (start, n) in enumerate(zip(self.starts, self.n_classes, strict=True)):
			value[output, :n] = sums[start : start + n] / sums[0]

		return value

	def mean(self, sums: np.ndarray, bounds: Bounds) -> np.ndarray:
		return sums[..., -1] / sums[..., 0]

	def clip(self, value: np.ndarray, lower: float, upper: float) -> np.ndarray:
		positive = value[0, -1]
		if lower <= positive <= upper:
			return value

		clipped = value.copy()
		clipped[0, -1] = min(max(positive, lower), upper)
		clipped[0, :-1] = 1 - clipped[0, -1]

		return clipped

	def _per_output(self, terms: np.ndarray) -> np.ndarray:
		return np.add.reduceat(terms, self.starts, axis=-1).mean(axis=-1)


class Gini(_Classification):
	"""Probability that two samples drawn with replacement belong to different classes."""

	def score(self, sums: np.ndarray, bounds: Bounds) -> np.ndarray:
		return self._per_output(sums**2) / sums[..., 0]

	def impurity(self, sums: np.ndarray) -> np.ndarray:
		return 1 - self._per_output((sums / sums[..., :1]) ** 2)


class Entropy(_Classification):
	"""Shannon entropy in bits of the class proportions."""

	def score(self, sums: np.ndarray, bounds: Bounds) -> np.ndarray:
		return self._per_output(_xlog2x(sums)) - _xlog2x(sums[..., 0])

	def impurity(self, sums: np.ndarray) -> np.ndarray:
		return -self._per_output(_xlog2x(sums / sums[..., :1]))


class _Regression:
	def __init__(self, n_outputs: int) -> None:
		self.n_outputs = n_outputs

	def value(self, sums: np.ndarray) -> np.ndarray:
		return (self._target_sums(sums) / sums[0])[:, np.newaxis]

	def mean(self, sums: np.ndarray, bounds: Bounds) -> np.ndarray:
		return self._target_sums(sums)[..., 0] / sums[..., 0]

	def clip(self, value: np.ndarray, lower: float, upper: float) -> np.ndarray:
		return np.clip(value, lower, upper)

	def _target_sums(self, sums: np.ndarray) -> np.ndarray:
		return sums[..., 1 : 1 + self.n_outputs]

	def _extra_sums(self, sums: np.ndarray) -> np.ndarray:
		return sums[..., 1 + self.n_outputs :]


class SquaredError(_Regression):
	"""Weighted variance of the targets."""

	def statistics(self, targets: np.ndarray, weights: np.ndarray) -> np.ndarray:
		"""Weight of each sample followed by its weighted targets and their squares."""
		return _with_weights(weights, targets, targets**2)

	def score(self, sums: np.ndarray, bounds: Bounds) -> np.ndarray:
		return (self._target_sums(sums) ** 2).mean(axis=-1) / sums[..., 0]

	def impurity(self, sums: np.ndarray) -> np.ndarray:
		means = self._target_sums(sums) / sums[..., :1]

		return (self._extra_sums(sums) / sums[..., :1] - means**2).mean(axis=-1)


class Poisson(_Regression):
	"""Mean Poisson deviance of the targets from their mean, for non-negative targets."""

	def statistics(self, targets: np.ndarray, weights: np.ndarray) -> np.ndarray:
		"""Weight of each sample followed by its weighted targets and their ``y log y``."""
		return _with_weights(weights, targets, _xlogx(targets))

	def score(self, sums: np.ndarray, bounds: Bounds) -> np.ndarray:
		# A node whose targets are all zero would predict a mean of zero, which has no log.
		totals = self._target_sums(sums)
		positive = (totals > 0).all(axis=-1)
		logs = np.log(totals / sums[..., :1], out=np.zeros_like(totals), where=totals > 0)

		return np.where(positive, (totals * logs).mean(axis=-1), -np.inf)

	def impurity(self, sums: np.ndarray) -> np.ndarray:
		totals = self._target_sums(sums)
		logs = np.log(totals / sums[..., :1], out=np.zeros_like(totals), where=totals > 0)

		return ((self._extra_sums(sums) - totals * logs) / sums[..., :1]).mean(axis=-1)


def _with_weights(weights: np.ndarray, *columns: np.ndarray) -> np.ndarray:
	"""The weights followed by the weighted columns."""
	return np.column_stack([np.ones(len(weights)), *columns]) * weights[:, np.newaxis]


def _xlogx(values: np.ndarray) -> np.ndarray:
	return values * np.log(values, out=np.zeros_like(values), where=values > 0)


def _xlog2x(values: np.ndarray) -> np.ndarray:
	return values * np.log2(values, out=np.zeros_like(values), where=values > 0)
