"""Losses that estimate the slopes of a measure of the ranking from random scores."""

from dataclasses import dataclass, replace

import numpy as np

from minisk._core.numeric import sigmoid
from minisk._ranking.cascades import Cascade
from minisk._ranking.groups import Groups
from minisk._ranking.pairs import top_pairs
from minisk.extra.catboost._objectives.groupwise import RankingObjective
from minisk.extra.catboost._objectives.rank_measures import (
	BY_CHANCE,
	BY_RELEVANCE,
	GainRule,
	check_chances,
)
from minisk.extra.catboost._target_rows import TargetRows, groups_of, noise_of


class StochasticFilter(RankingObjective):
	"""``StochasticFilter``, which learns which samples to keep in their given order."""

	def __init__(self, scale: float, n_estimates: int) -> None:
		super().__init__()
		self.scale = scale
		self.n_estimates = n_estimates

	def prepared(self, targets: TargetRows, rng: np.random.Generator) -> TargetRows:
		"""The ``targets`` with all that the loss reads, after a check of them."""
		return replace(super().prepared(targets, rng), given_places=np.arange(len(targets)))

	def drawn(self, targets: TargetRows, raw: np.ndarray, rng: np.random.Generator) -> TargetRows:
		"""The ``targets`` with what the loss draws at random for these raw scores."""
		return replace(targets, noise=rng.random((len(targets), self.n_estimates)))

	def derivatives(self, targets: TargetRows, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		"""The gradients with the weighted second derivatives."""
		groups, scores = groups_of(targets), raw[:, 0]
		chances = sigmoid(self.scale * scores)
		expected = groups.sums(_kept_gains(targets, scores >= 0))

		slopes = np.zeros(len(targets))
		for numbers in noise_of(targets).T:
			kept = numbers < chances
			rewards = groups.sums(_kept_gains(targets, kept)) - expected
			slopes += rewards[groups.codes] * (kept - chances)
		slopes *= targets.weights / self.n_estimates

		return slopes[:, np.newaxis], np.zeros(raw.shape)

	def total(self, targets: TargetRows, raw: np.ndarray) -> float:
		"""Weighted sum of the losses."""
		return -float(targets.weights @ _kept_gains(targets, raw[:, 0] >= 0))


@dataclass(frozen=True)
class StepMeasure:
	"""Measure by its steps when a sample moves one place, for ``StochasticRank``."""

	name: str
	rule: GainRule
	# Chance that a reader whom a sample does not satisfy goes on to the next one.
	decay: float

	@property
	def filters(self) -> bool:
		"""Whether samples with negative scores are left out of the ranking."""
		return self.name == "FilteredDCG"

	def check(self, y: np.ndarray) -> None:
		"""Raise an error if the measure has no meaning for some of the targets."""
		if self.name in BY_CHANCE:
			check_chances(self.name, y)

	def values(self, groups: Groups, labels: np.ndarray) -> np.ndarray:
		"""What each sample adds to the measure where all of it counts."""
		if self.name in BY_RELEVANCE:
			return (labels > 0).astype(np.float64)
		if self.name in BY_CHANCE:
			return labels

		gains = self.rule.gains(labels)
		if self.name != "NDCG":
			return gains

		ideal = self.rule.ideal(groups, gains)[groups.codes]

		return np.divide(gains, ideal, out=np.zeros(len(gains)), where=ideal > 0)

	def cascade(self, groups: Groups, values: np.ndarray, order: np.ndarray) -> Cascade:
		"""Chance that readers get to each sample, all of them if no sample satisfies any."""
		if self.name in (*BY_RELEVANCE, *BY_CHANCE):
			return Cascade(groups, (1 - values) * self.decay, order)

		return Cascade(groups, np.ones(len(values)), order)

	def falls(self, places: np.ndarray) -> np.ndarray:
		"""How much less a unit counts one place after each of the ``places``."""
		return self.rule.shares(places) - self.decay * self.rule.shares(places + 1)


class StochasticRank(RankingObjective):
	"""``StochasticRank``, which smooths a measure of the ranking by noise in the scores."""

	def __init__(
		self, measure: StepMeasure, scale: float, shift: float, margin: float, n_estimates: int
	) -> None:
		super().__init__()
		self.measure = measure
		self.scale = scale
		self.shift = shift
		self.margin = margin
		self.n_estimates = n_estimates

	def prepared(self, targets: TargetRows, rng: np.random.Generator) -> TargetRows:
		"""The ``targets`` with all that the loss reads, after a check of them."""
		self.measure.check(targets.y)

		return super().prepared(targets, rng)

	def drawn(self, targets: TargetRows, raw: np.ndarray, rng: np.random.Generator) -> TargetRows:
		"""The ``targets`` with what the loss draws at random for these raw scores."""
		return replace(targets, noise=rng.normal(size=(len(targets), self.n_estimates)))

	def derivatives(self, targets: TargetRows, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		"""The gradients with the weighted second derivatives."""
		groups, labels, scores = groups_of(targets), targets.y[:, 0], raw[:, 0]
		values = self.measure.values(groups, labels)
		centers = scores - self.shift * self.scale * labels

		slopes = np.zeros(len(targets))
		for noise in noise_of(targets).T:
			slopes += self._slopes(groups, values, centers, self.scale * noise)
		slopes /= self.n_estimates
		if not self.measure.filters:
			slopes = self._projected(groups, slopes, scores)

		return (targets.weights * slopes)[:, np.newaxis], np.zeros(raw.shape)

	def _slopes(
		self, groups: Groups, values: np.ndarray, centers: np.ndarray, noise: np.ndarray
	) -> np.ndarray:
		"""Slope of the smoothed measure by the score of each sample, given those of the others."""
		measure, scores = self.measure, centers + noise
		order = groups.order(scores)
		places = groups.places(order)
		pairs = top_pairs(groups, values, order, measure.rule.top)
		upper, lower = pairs.by_place(places)
		cascade = measure.cascade(groups, values, order)

		deviations = np.full(len(centers), self.scale)
		if not measure.filters:
			# Only the differences of the scores matter, so the noise is taken given its average.
			others = np.maximum(groups.sizes - 1, 1)[groups.codes]
			centers = centers + (groups.sums(noise)[groups.codes] - noise) / others
			deviations = deviations * np.sqrt((others + 1) / others)

		def passing(moved: np.ndarray, passed: np.ndarray) -> np.ndarray:
			"""Density of the score of ``moved`` at that of ``passed``, if it has a place."""
			densities = _normal(scores[passed], centers[moved], deviations[moved])
			return np.where(scores[passed] > 0, densities, 0.0) if measure.filters else densities

		gaps = values[upper] - values[lower]
		falls = cascade.without(upper, lower) * measure.falls(places[lower] - 1)
		slopes = np.zeros(len(scores))
		slopes += np.bincount(upper, gaps * falls * passing(upper, lower), len(scores))
		falls = cascade.reaches[upper] * measure.falls(places[upper])
		slopes -= np.bincount(lower, gaps * falls * passing(lower, upper), len(scores))
		if measure.filters:
			kept = (scores > 0).astype(np.float64)
			last = groups.sums(kept)[groups.codes] - kept
			slopes += values * measure.rule.shares(last) * _normal(0.0, centers, deviations)

		return slopes

	def _projected(self, groups: Groups, slopes: np.ndarray, scores: np.ndarray) -> np.ndarray:
		"""The ``slopes`` without the parts that move or stretch all the scores of a group."""
		slopes = slopes - (groups.sums(slopes) / groups.sizes)[groups.codes]
		centered = scores - (groups.sums(scores) / groups.sizes)[groups.codes]
		lengths = np.sqrt(groups.sums(centered**2)) + self.margin
		# Two samples can only move apart, which stretches their scores.
		shares = np.where(groups.sizes > 2, groups.sums(slopes * centered) / lengths**2, 0.0)

		return slopes - centered * shares[groups.codes]


def _kept_gains(targets: TargetRows, kept: np.ndarray) -> np.ndarray:
	"""Label of each sample over its place among those of its group that are ``kept``."""
	groups, labels, given_places = groups_of(targets), targets.y[:, 0], targets.given_places
	if given_places is None:
		raise ValueError("The loss has not been given the order of the samples")
	places = groups.running_sums(kept.astype(np.float64), groups.order(-given_places))

	return np.divide(labels, places, out=np.zeros(len(labels)), where=kept)


def _normal(points: np.ndarray | float, centers: np.ndarray, deviations: np.ndarray) -> np.ndarray:
	"""Density of the normal distribution at the ``points``."""
	distances = (points - centers) / deviations

	return np.exp(-(distances**2) / 2) / (deviations * np.sqrt(2 * np.pi))
