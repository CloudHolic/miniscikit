"""Metrics of the ranking in each group, averaged over the groups."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np

from minisk._ranking.gains import average_precisions, discounted_gains, ideal_gains
from minisk._ranking.pairs import top_pairs
from minisk.extra.xgboost._group_data import (
	QueryGroups,
	as_gains,
	as_ranking_scores,
	check_relevance,
)
from minisk.extra.xgboost._metrics import UserMetric, interpolated_areas

type RankingMetric = Callable[[np.ndarray, np.ndarray, QueryGroups], float]

LISTS = ("ndcg", "map", "pre")
AREAS = ("auc", "aucpr")


@dataclass(frozen=True)
class NamedRankingMetric:
	"""Metric of the ranking in each group with the same uses as a ``NamedMetric``."""

	name: str
	function: RankingMetric
	maximize: bool

	def value(
		self,
		targets: np.ndarray,
		predictions: np.ndarray,
		weights: np.ndarray,
		query: QueryGroups | None,
	) -> float:
		"""Value of the metric for these ``predictions``."""
		if query is None:
			raise ValueError(f"Metric {self.name!r} needs groups")

		return self.function(targets[:, 0], as_ranking_scores(predictions), query)


def user_ranking_metric(function: UserMetric) -> RankingMetric:
	"""Mean of the user's ``function`` over the groups by their sizes, 1 for a single sample."""

	def metric(labels: np.ndarray, scores: np.ndarray, query: QueryGroups) -> float:
		sizes, starts = query.groups.sizes, query.groups.starts[1:]
		parts = zip(np.split(labels, starts), np.split(scores, starts), strict=True)
		values = [1.0 if len(y) == 1 else float(function(y, p)) for y, p in parts]

		return float(sizes @ values / sizes.sum())

	return metric


def ranking_metric_for(name: str, *, exponential_gain: bool) -> RankingMetric | None:
	"""Metric of this name from labels, scores and groups, or None if it takes no groups."""
	if name in AREAS:
		return _auc if name == "auc" else _aucpr

	base, _, cut = name.removesuffix("-").partition("@")
	if base not in LISTS:
		return None

	# A minus sign after the name makes a group without relevant samples count as the worst.
	top, empty = _top(name, cut), 0.0 if name.endswith("-") else 1.0
	match base:
		case "ndcg":
			return partial(_ndcg, top=top, empty=empty, exponential_gain=exponential_gain)
		case "map":
			return partial(_map, top=top, empty=empty)
		case _:
			return partial(_precision, top=top)


def _top(name: str, cut: str) -> float:
	if not cut:
		return math.inf

	try:
		top = float(cut)
	except ValueError:
		top = math.nan
	if not top.is_integer() or top < 1:
		raise ValueError(f"The number after @ must be a positive integer, got {name!r}")

	return top


def _mean(values: np.ndarray, weights: np.ndarray) -> float:
	return float(values @ weights / weights.sum())


def _ndcg(
	labels: np.ndarray,
	scores: np.ndarray,
	query: QueryGroups,
	*,
	top: float,
	empty: float,
	exponential_gain: bool,
) -> float:
	groups, gains = query.groups, as_gains(labels, exponential=exponential_gain)
	ideal = ideal_gains(groups, gains, top)
	found = discounted_gains(groups, gains, groups.places(groups.order(scores)), top)

	return _mean(
		np.divide(found, ideal, out=np.full(len(groups), empty), where=ideal > 0), query.weights
	)


def _map(
	labels: np.ndarray, scores: np.ndarray, query: QueryGroups, *, top: float, empty: float
) -> float:
	check_relevance("map", labels)
	groups = query.groups
	precisions = average_precisions(groups, labels, groups.order(scores), top)

	return _mean(np.where(groups.sums(labels) > 0, precisions, empty), query.weights)


def _precision(labels: np.ndarray, scores: np.ndarray, query: QueryGroups, *, top: float) -> float:
	check_relevance("pre", labels)
	groups = query.groups
	places = groups.places(groups.order(scores))
	counts = groups.sums(np.where(places < top, labels, 0.0))

	return _mean(counts / np.minimum(groups.sizes, top), query.weights)


def _auc(labels: np.ndarray, scores: np.ndarray, query: QueryGroups) -> float:
	"""Part of the pairs with different labels that are in order, half of it for equal scores."""
	groups = query.groups
	pairs = top_pairs(groups, labels, groups.order(scores), math.inf)
	codes, gaps = groups.codes[pairs.winners], pairs.gaps(scores)
	counts = np.bincount(codes, minlength=len(groups))
	ordered = np.bincount(codes, (np.sign(gaps) + 1) / 2, len(groups))
	kept = counts > 0
	if not query.weights[kept].any():
		return math.nan

	return _mean(ordered[kept] / counts[kept], query.weights[kept])


def _aucpr(labels: np.ndarray, scores: np.ndarray, query: QueryGroups) -> float:
	"""Area under the precision-recall curve of each group that has both kinds of labels."""
	if ((labels < 0) | (labels > 1)).any():
		raise ValueError("PR-AUC supports only binary relevance for learning to rank.")

	groups = query.groups
	order = groups.order(scores)
	codes, ranked = groups.codes[order], scores[order]
	true = groups.running_sums(labels, order)[order]
	false = groups.running_sums(1 - labels, order)[order]

	# The curve of a group starts at 0 and only has a point after the last of equal scores.
	ends = np.flatnonzero((np.diff(ranked, append=0) != 0) | (np.diff(codes, append=-1) != 0))
	codes, true, false = codes[ends], true[ends], false[ends]
	first = np.diff(codes, prepend=-1) != 0
	true_before = np.where(first, 0.0, np.roll(true, 1))
	false_before = np.where(first, 0.0, np.roll(false, 1))
	areas = np.bincount(codes, interpolated_areas(true_before, false_before, true, false))

	totals = groups.sums(labels)
	kept = (totals > 0) & (totals < groups.sizes)
	if not query.weights[kept].any():
		return math.nan

	return _mean(areas[kept] / totals[kept], query.weights[kept])
