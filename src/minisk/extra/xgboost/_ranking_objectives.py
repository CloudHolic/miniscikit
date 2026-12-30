"""Objectives of ranking: the pairs in each group and how much each pair matters."""

import math

import numpy as np

from minisk._ranking.gains import discounts, ideal_gains
from minisk._ranking.lambdas import damping, pair_slopes, row_slopes, scaled_by_gaps
from minisk._ranking.pairs import Pairs, random_pairs, top_pairs
from minisk._ranking.swaps import gain_changes, precision_changes
from minisk.extra.xgboost._group_data import (
	QueryGroups,
	as_gains,
	as_ranking_scores,
	check_relevance,
)
from minisk.extra.xgboost._objectives import MIN_HESSIAN, RANKING, Objective, XGBObjective
from minisk.extra.xgboost._parameters import XGBParams

SMALLEST_RATIO = 1e-16
# Most places whose bias is estimated when the pairs are random.
MAX_PLACES = 32


class PositionBias:
	"""How much the place of a sample in the input made it look relevant, or not."""

	def __init__(self, places: np.ndarray, n_places: int, norm: float) -> None:
		self.places = places
		self.power = 1 / (1 + norm)
		self.relevant = np.ones(n_places)
		self.irrelevant = np.ones(n_places)

	def corrections(self, pairs: Pairs) -> np.ndarray:
		"""Factor of each pair that undoes the bias."""
		inside, winners, losers = self._inside(pairs)
		won, lost = self.relevant[winners], self.irrelevant[losers]
		known = (won >= SMALLEST_RATIO) & (lost >= SMALLEST_RATIO)
		factors = np.ones(len(pairs))
		factors[inside[known]] = 1 / (won[known] * lost[known])

		return factors

	def learn(self, pairs: Pairs, costs: np.ndarray) -> None:
		"""Estimate the bias anew from the cost of each pair."""
		inside, winners, losers = self._inside(pairs)
		costs = costs[inside]
		self.relevant, self.irrelevant = (
			self._ratios(self.relevant, winners, costs, self.irrelevant[losers]),
			self._ratios(self.irrelevant, losers, costs, self.relevant[winners]),
		)

	def _inside(self, pairs: Pairs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
		"""Pairs whose places are both among those estimated, and the places."""
		winners, losers = self.places[pairs.winners], self.places[pairs.losers]
		inside = np.flatnonzero(np.maximum(winners, losers) < len(self.relevant))

		return inside, winners[inside], losers[inside]

	def _ratios(
		self, current: np.ndarray, places: np.ndarray, costs: np.ndarray, others: np.ndarray
	) -> np.ndarray:
		known = others >= SMALLEST_RATIO
		totals = np.bincount(places[known], costs[known] / others[known], len(current))
		if totals[0] < SMALLEST_RATIO:
			return current

		return (totals / totals[0]) ** self.power


class RankingObjective(XGBObjective):
	"""``rank:pairwise``, and the base of those that weight the pairs."""

	measure = "ndcg"

	def __init__(self, params: XGBParams, query: QueryGroups, rng: np.random.Generator) -> None:
		super().__init__()
		self.params = params
		self.query = query
		self.rng = rng

		groups, limit = query.groups, params.lambdarank_num_pair_per_sample
		self.takes_top = params.lambdarank_pair_method == "topk"
		self.top = limit if self.takes_top else math.inf
		self.metric = f"{self.measure}@{limit}" if self.takes_top else self.measure
		self.group_weights = query.weights * len(groups) / query.weights.sum()
		self.bias = None
		if params.lambdarank_unbiased:
			places = groups.places(np.arange(len(groups.codes)))
			n_places = min(
				limit if self.takes_top else MAX_PLACES, int(groups.sizes.max(initial=1))
			)
			self.bias = PositionBias(places, n_places, params.lambdarank_bias_norm)

	def gradients(
		self, targets: np.ndarray, margins: np.ndarray, weights: np.ndarray
	) -> tuple[np.ndarray, np.ndarray]:
		"""Weighted gradients and Hessians of the raw scores, one column per output."""
		groups, params = self.query.groups, self.params
		labels, scores = targets[:, 0], as_ranking_scores(margins)
		order = groups.order(scores)
		if self.takes_top:
			pairs = top_pairs(groups, labels, order, self.top)
		else:
			n_draws = params.lambdarank_num_pair_per_sample
			pairs = random_pairs(groups, labels, n_draws, self.rng)

		changes, gaps = self._changes(pairs, labels, order), pairs.gaps(scores)
		if params.lambdarank_score_normalization:
			changes = scaled_by_gaps(changes, groups, pairs, scores)
		slopes, curvatures = pair_slopes(changes, gaps)
		curvatures = 2 * np.maximum(curvatures, MIN_HESSIAN * changes)
		if self.bias is not None:
			corrections = self.bias.corrections(pairs)
			slopes, curvatures = slopes * corrections, curvatures * corrections
			self.bias.learn(pairs, changes * np.logaddexp(0, -gaps))

		factors = self.group_weights
		if params.lambdarank_normalization:
			factors = factors * (
				damping(groups, pairs, slopes)
				if self.takes_top
				else 1 / params.lambdarank_num_pair_per_sample
			)
		gradients, hessians = row_slopes(pairs, slopes, curvatures, len(labels))
		scales = factors[groups.codes]

		return (gradients * scales)[:, np.newaxis], (hessians * scales)[:, np.newaxis]

	def base_score(self, targets: np.ndarray, weights: np.ndarray, *, weighted: bool) -> np.ndarray:
		"""Fixed starting score of 0, as only the differences of the scores matter."""
		return np.zeros(1)

	def _changes(self, pairs: Pairs, labels: np.ndarray, order: np.ndarray) -> np.ndarray:
		"""How much each pair matters."""
		return np.ones(len(pairs))


class GainObjective(RankingObjective):
	"""``rank:ndcg``."""

	def check(self, targets: np.ndarray) -> None:
		"""Raise an error if a target is outside the range of the objective."""
		as_gains(targets[:, 0], exponential=self.params.ndcg_exp_gain)

	def _changes(self, pairs: Pairs, labels: np.ndarray, order: np.ndarray) -> np.ndarray:
		groups = self.query.groups
		gains = as_gains(labels, exponential=self.params.ndcg_exp_gain)
		ideal = ideal_gains(groups, gains, self.top)[groups.codes[pairs.winners]]

		return gain_changes(pairs, gains, discounts(groups.places(order))) / ideal


class PrecisionObjective(RankingObjective):
	"""``rank:map``."""

	measure = "map"

	def check(self, targets: np.ndarray) -> None:
		"""Raise an error if a target is outside the range of the objective."""
		check_relevance("rank:map", targets)

	def _changes(self, pairs: Pairs, labels: np.ndarray, order: np.ndarray) -> np.ndarray:
		return precision_changes(self.query.groups, pairs, labels, order)


def ranking_objective_for(
	objective: Objective, params: XGBParams, query: QueryGroups, rng: np.random.Generator
) -> RankingObjective:
	"""Objective named ``objective`` for samples in the groups of ``query``."""
	if callable(objective):
		raise ValueError("custom objective function not supported by XGBRanker")

	kinds = dict(zip(RANKING, (GainObjective, PrecisionObjective, RankingObjective), strict=True))
	if objective not in kinds:
		raise ValueError(
			f"objective of XGBRanker must be one of {list(RANKING)}, got {objective!r}"
		)

	return kinds[objective](params, query, rng)
