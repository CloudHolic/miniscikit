"""Losses that compare the samples of each group with their average or their sum."""

import numpy as np

from minisk.extra.catboost._objectives.losses import Pinball
from minisk.extra.catboost._objectives.objective import Objective
from minisk.extra.catboost._target_rows import TargetRows, groups_of


class RankingObjective(Objective):
	"""Base of the losses of groups, which start from 0 and have one output."""

	def __init__(self) -> None:
		super().__init__(1)

	def prepared(self, targets: TargetRows, rng: np.random.Generator) -> TargetRows:
		"""The ``targets`` with all that the loss reads, after a check of them."""
		groups_of(targets)

		return targets

	def average(self, targets: TargetRows, raw: np.ndarray) -> float:
		"""Value of the loss as a metric."""
		return self.total(targets, raw) / float(targets.weights.sum())


class GroupSquaredError(RankingObjective):
	"""``QueryRMSE``."""

	def derivatives(self, targets: TargetRows, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		"""The gradients with the weighted second derivatives."""
		weights = targets.weights[:, np.newaxis]

		return weights * _deviations(targets, raw), weights

	def total(self, targets: TargetRows, raw: np.ndarray) -> float:
		"""Weighted sum of the losses."""
		return float(targets.weights @ _deviations(targets, raw)[:, 0] ** 2)

	def average(self, targets: TargetRows, raw: np.ndarray) -> float:
		"""Value of the loss as a metric."""
		return float(np.sqrt(super().average(targets, raw)))


class GroupSoftmax(RankingObjective):
	"""``QuerySoftMax``."""

	def __init__(self, scale: float, regularization: float) -> None:
		super().__init__()
		self.scale = scale
		self.regularization = regularization

	def prepared(self, targets: TargetRows, rng: np.random.Generator) -> TargetRows:
		"""The ``targets`` with all that the loss reads, after a check of them."""
		if (targets.y < 0).any():
			raise ValueError("Targets of QuerySoftMax must be non-negative")

		return super().prepared(targets, rng)

	def derivatives(self, targets: TargetRows, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		"""The gradients with the weighted second derivatives."""
		groups, gains = groups_of(targets), targets.weights * targets.y[:, 0]
		totals = groups.sums(gains)[groups.codes]
		shares = np.exp(self._log_shares(targets, raw))
		gradients = self.scale * (gains - totals * shares)
		hessians = self.scale * shares * (1 - shares) + self.regularization
		hessians *= self.scale * totals

		return gradients[:, np.newaxis], hessians[:, np.newaxis]

	def total(self, targets: TargetRows, raw: np.ndarray) -> float:
		"""Weighted sum of the losses."""
		gains = targets.weights * targets.y[:, 0]
		gained = gains > 0

		return -float(gains[gained] @ self._log_shares(targets, raw)[gained])

	def average(self, targets: TargetRows, raw: np.ndarray) -> float:
		"""Value of the loss as a metric."""
		gains = float(targets.weights @ targets.y[:, 0])

		return self.total(targets, raw) / gains if gains else 0.0

	def _log_shares(self, targets: TargetRows, raw: np.ndarray) -> np.ndarray:
		"""Logarithm of the part of each sample in the weighted exponentials of its group."""
		groups = groups_of(targets)
		scores = self.scale * raw[:, 0]
		highest = np.full(len(groups), -np.inf)
		np.maximum.at(highest, groups.codes, np.where(targets.weights > 0, scores, -np.inf))
		# Groups without any weight have no part in the loss.
		highest[np.isinf(highest)] = 0

		scores = np.where(targets.weights > 0, scores - highest[groups.codes], -np.inf)
		sums = groups.sums(targets.weights * np.exp(scores))[groups.codes]
		shares = np.divide(targets.weights, sums, out=np.zeros(len(targets)), where=sums > 0)

		return scores + np.log(shares, out=np.zeros(len(targets)), where=shares > 0)


class GroupQuantile(RankingObjective):
	"""``GroupQuantile``, where the average residual of a group is taken as fixed."""

	def __init__(self, alpha: float, margin: float) -> None:
		super().__init__()
		self.loss = Pinball([alpha], margin)

	def derivatives(self, targets: TargetRows, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		"""The gradients with the weighted second derivatives."""
		deviations = _deviations(targets, raw)
		slopes = -self.loss.gradient(deviations, np.zeros(raw.shape))

		return slopes * targets.weights[:, np.newaxis], np.zeros(raw.shape)

	def total(self, targets: TargetRows, raw: np.ndarray) -> float:
		"""Weighted sum of the losses."""
		losses = self.loss.loss(_deviations(targets, raw), np.zeros(raw.shape))

		return float(losses @ targets.weights)

	def exact_leaves(
		self, targets: TargetRows, raw: np.ndarray, leaves: np.ndarray, n_leaves: int
	) -> np.ndarray:
		"""Values of the leaves that minimize the loss when added to ``raw``."""
		deviations = _deviations(targets, raw)

		return self.loss.leaf_values(
			deviations, np.zeros(raw.shape), targets.weights, leaves, n_leaves
		)


def _deviations(targets: TargetRows, raw: np.ndarray) -> np.ndarray:
	"""Residual of each sample less the weighted average of its group."""
	groups, weights = groups_of(targets), targets.weights
	residuals = (targets.y - raw)[:, 0]
	sums, totals = groups.sums(weights * residuals), groups.sums(weights)
	averages = np.divide(sums, totals, out=np.zeros(len(groups)), where=totals > 0)

	return (residuals - averages[groups.codes])[:, np.newaxis]
