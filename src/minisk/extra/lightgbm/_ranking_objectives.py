"""Objectives of ranking, whose gradients depend on the other samples of the group."""

import numpy as np

from minisk._ranking.gains import discounts, ideal_gains
from minisk._ranking.groups import Groups
from minisk._ranking.lambdas import damping, pair_slopes, row_slopes, scaled_by_gaps
from minisk._ranking.pairs import top_pairs
from minisk._ranking.swaps import gain_changes
from minisk.extra.lightgbm._data import check_degrees
from minisk.extra.lightgbm._objectives import LGBMObjective
from minisk.extra.lightgbm._parameters import LGBMParams

# Largest lead of the best score over the second whose exponential is still far from overflow.
MAX_LEAD = 500.0


class RankingObjective(LGBMObjective):
	"""Base of the objectives of ranking, which start from 0 and predict the raw scores."""

	margin_decides = True

	def __init__(self, name: str, params: LGBMParams, groups: Groups) -> None:
		super().__init__(name)
		self.params = params
		self.groups = groups

	def check(self, labels: np.ndarray, weights: np.ndarray | None) -> None:
		"""Raise an error if a label is outside the range of the objective."""
		check_degrees(labels, len(self.params.label_gain))

	def start(self, labels: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
		"""Starting score of 0, as only the differences of the scores matter."""
		return np.zeros(1)


class LambdaRank(RankingObjective):
	"""``lambdarank``."""

	def _derivatives(self, labels: np.ndarray, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		groups, params = self.groups, self.params
		top, scale = params.lambdarank_truncation_level, params.sigmoid
		order = groups.order(raw)
		pairs = top_pairs(groups, labels, order, top)
		codes = groups.codes[pairs.winners]

		gains = params.label_gain[labels.astype(np.intp)]
		ideal = ideal_gains(groups, gains, top)[codes]
		changes = gain_changes(pairs, gains, discounts(groups.places(order)))
		changes = np.divide(changes, ideal, out=np.zeros(len(pairs)), where=ideal > 0)
		if params.lambdarank_norm:
			changes = scaled_by_gaps(changes, groups, pairs, raw)

		slopes, curvatures = pair_slopes(scale * changes, scale * pairs.gaps(raw))
		gradients, hessians = row_slopes(pairs, slopes, scale * curvatures, len(raw))
		if not params.lambdarank_norm:
			return gradients, hessians

		factors = damping(groups, pairs, slopes)[groups.codes]

		return gradients * factors, hessians * factors


class CrossEntropyNDCG(RankingObjective):
	"""``rank_xendcg``."""

	def __init__(self, name: str, params: LGBMParams, groups: Groups) -> None:
		super().__init__(name, params, groups)
		self.rng = np.random.default_rng(params.seeds.objective)

	def _derivatives(self, labels: np.ndarray, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		groups = self.groups
		order = groups.order(raw)
		first = order[groups.starts]
		second = order[groups.starts + np.minimum(groups.sizes - 1, 1)]

		masses = np.exp(np.minimum(raw - raw[second][groups.codes], MAX_LEAD))
		others = self._others(masses, first)
		shares, misses = masses / (masses + others), others / (masses + others)
		relevance = np.exp2(labels) - self.rng.random(len(labels))
		targets = relevance / groups.sums(relevance)[groups.codes]

		# LightGBM scales the gradient by the inverse of the full Hessian, expanded to the second
		# order around its diagonal.
		alone = groups.sizes[groups.codes] == 1
		terms = np.divide(shares - targets, misses, out=np.zeros(len(raw)), where=~alone)
		totals = terms
		for _ in range(2):
			terms = np.divide(
				shares * self._others(terms, first), misses, out=np.zeros(len(raw)), where=~alone
			)
			totals = totals + terms

		return misses * totals, shares * misses

	def _others(self, values: np.ndarray, first: np.ndarray) -> np.ndarray:
		"""Sum of the ``values`` of the other rows of the group of each row."""
		# A row far ahead of its group holds a value that would round the rest away, so it is kept
		# out of the total that the others are taken from.
		groups = self.groups
		rest = values.copy()
		rest[first] = 0.0
		totals = groups.sums(rest)[groups.codes]
		others = values[first][groups.codes] + (totals - values)
		others[first] = totals[first]

		return others


def ranking_objective_for(name: str, params: LGBMParams, groups: Groups) -> RankingObjective:
	"""Objective with any of its names for samples in these ``groups``."""
	if params.num_class != 1:
		raise ValueError("Number of classes must be 1 for non-multiclass training")
	if name == "lambdarank":
		return LambdaRank(name, params, groups)

	return CrossEntropyNDCG("rank_xendcg", params, groups)
