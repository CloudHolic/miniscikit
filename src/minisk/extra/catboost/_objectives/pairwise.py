"""Losses that compare the samples of each group in pairs."""

from dataclasses import replace

import numpy as np

from minisk._ranking.groups import Groups
from minisk._ranking.lambdas import damping, pair_slopes, row_slopes, scaled_by_gaps
from minisk._ranking.pairs import WeightedPairs, top_pairs
from minisk.extra.catboost._objectives.groupwise import RankingObjective
from minisk.extra.catboost._objectives.label_pairs import check_group_weights, with_pairs
from minisk.extra.catboost._objectives.rank_measures import SwapMeasure
from minisk.extra.catboost._target_rows import TargetRows, groups_of, pairs_of

# Weight of the first pair of an order for each unit between the labels.
CLASSIC_WEIGHT = 0.15


class PairLogit(RankingObjective):
	"""``PairLogit``, or ``PairLogitPairwise`` if it ``joins_leaves``."""

	centers_leaves = True
	reads_pairs = True

	def __init__(self, max_pairs: float, *, joins_leaves: bool) -> None:
		super().__init__()
		self.max_pairs = max_pairs
		self.joins_leaves = joins_leaves

	def prepared(self, targets: TargetRows, rng: np.random.Generator) -> TargetRows:
		"""The ``targets`` with all that the loss reads, after a check of them."""
		return with_pairs(targets, self.max_pairs, rng)

	def derivatives(self, targets: TargetRows, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		"""The gradients with the weighted second derivatives."""
		pairs = pairs_of(targets)
		slopes = pair_slopes(pairs.weights, pairs.gaps(raw[:, 0]))
		gradients, hessians = row_slopes(pairs, *slopes, len(targets))

		return -gradients[:, np.newaxis], hessians[:, np.newaxis]

	def divisors(self, targets: TargetRows) -> np.ndarray:
		"""Weight of all the pairs that each sample is in."""
		pairs, n_rows = pairs_of(targets), len(targets)
		wins = np.bincount(pairs.winners, pairs.weights, n_rows)

		return wins + np.bincount(pairs.losers, pairs.weights, n_rows)

	def total(self, targets: TargetRows, raw: np.ndarray) -> float:
		"""Weighted sum of the losses."""
		pairs = pairs_of(targets)

		return float(pairs.weights @ np.logaddexp(0, -pairs.gaps(raw[:, 0])))

	def average(self, targets: TargetRows, raw: np.ndarray) -> float:
		"""Value of the loss as a metric."""
		weight = float(pairs_of(targets).weights.sum())

		return self.total(targets, raw) / weight if weight else 0.0


class YetiRank(PairLogit):
	"""``YetiRank``, whose pairs are neighbors in random orders near that of the scores."""

	reads_pairs = False

	def __init__(
		self,
		measure: SwapMeasure | None,
		n_orders: int,
		noise: str,
		noise_scale: float,
		reach: float,
		decay: float,
		*,
		joins_leaves: bool,
	) -> None:
		super().__init__(np.inf, joins_leaves=joins_leaves)
		# What the weights of the pairs change, or None for weights that fall with the place.
		self.measure = measure
		self.n_orders = n_orders
		self.noise = noise
		self.noise_scale = noise_scale
		self.reach = reach
		self.decay = decay

	def prepared(self, targets: TargetRows, rng: np.random.Generator) -> TargetRows:
		"""The ``targets`` with all that the loss reads, after a check of them."""
		check_group_weights(targets, groups_of(targets))
		if self.measure is not None:
			self.measure.check(targets.y)

		return targets

	def drawn(self, targets: TargetRows, raw: np.ndarray, rng: np.random.Generator) -> TargetRows:
		"""The ``targets`` with what the loss draws at random for these raw scores."""
		groups, n_rows, n_orders = groups_of(targets), len(targets), self.n_orders
		copies = Groups(
			np.concatenate([groups.codes + copy * len(groups) for copy in range(n_orders)])
		)
		labels = np.tile(targets.y[:, 0], n_orders)
		scores = np.tile(raw[:, 0], n_orders)
		if self.noise == "Gumbel":
			# The noise that goes by this name is the difference of two Gumbel variables.
			scores += rng.logistic(size=len(scores))
		elif self.noise == "Gauss":
			scores += self.noise_scale * rng.normal(size=len(scores))
		order = copies.order(scores)

		if self.measure is None:
			pairs = top_pairs(copies, labels, order, np.inf, 1)
			places = copies.places(order)
			first = places[pairs.by_place(places)[0]]
			weights = CLASSIC_WEIGHT * self.decay**first * pairs.gaps(labels)
		else:
			labels = self.measure.labels(labels)
			pairs = top_pairs(copies, labels, order, self.measure.rule.top, self.reach)
			weights = self.measure.changes(copies, pairs, labels, order)

		winners, losers = pairs.winners % n_rows, pairs.losers % n_rows
		weights = weights * targets.weights[winners] / n_orders

		return replace(targets, pairs=WeightedPairs(winners, losers, weights).merged(n_rows))


class LambdaMart(RankingObjective):
	"""``LambdaMart``."""

	def __init__(self, measure: SwapMeasure, scale: float, *, normalizes: bool) -> None:
		super().__init__()
		self.measure = measure
		self.scale = scale
		self.normalizes = normalizes

	def prepared(self, targets: TargetRows, rng: np.random.Generator) -> TargetRows:
		"""The ``targets`` with all that the loss reads, after a check of them."""
		self.measure.check(targets.y)

		return super().prepared(targets, rng)

	def derivatives(self, targets: TargetRows, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		"""The gradients with the weighted second derivatives."""
		groups, scores = groups_of(targets), raw[:, 0]
		labels, order = self.measure.labels(targets.y[:, 0]), groups.order(scores)
		pairs = top_pairs(groups, labels, order, self.measure.rule.top)
		changes = self.measure.changes(groups, pairs, labels, order)
		if self.normalizes:
			changes = scaled_by_gaps(changes, groups, pairs, scores)

		slopes, curvatures = pair_slopes(self.scale * changes, self.scale * pairs.gaps(scores))
		gradients, hessians = row_slopes(pairs, slopes, self.scale * curvatures, len(targets))
		factors = targets.weights
		if self.normalizes:
			factors = factors * damping(groups, pairs, slopes)[groups.codes]

		return -(gradients * factors)[:, np.newaxis], (hessians * factors)[:, np.newaxis]
