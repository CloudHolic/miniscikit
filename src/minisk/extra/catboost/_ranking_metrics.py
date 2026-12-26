"""Metrics of the ranking in each group, averaged over the groups."""

from collections.abc import Callable

import numpy as np

from minisk._core.numeric import sigmoid
from minisk._ranking.gains import average_precisions
from minisk._ranking.groups import Groups
from minisk._ranking.pairs import top_pairs
from minisk.extra.catboost._descriptions import Description
from minisk.extra.catboost._loss_traits import LOSSES
from minisk.extra.catboost._metric_functions import average
from minisk.extra.catboost._rank_measures import check_chances, gain_rule
from minisk.extra.catboost._ranking_objectives import ranking_objective_for
from minisk.extra.catboost._target_rows import TargetRows, groups_of, pairs_of

type GroupValues = Callable[[Ranking], np.ndarray]

# Number of halvings that leave nothing of a range of scores in double precision.
HALVINGS = 100


class Ranking:
	"""Samples in the order of their scores, where the lower of two labels with one score leads."""

	def __init__(self, targets: TargetRows, scores: np.ndarray) -> None:
		self.targets = targets
		self.groups = groups_of(targets)
		self.labels = targets.y[:, 0]
		self.scores = scores
		self.order = np.lexsort((self.labels, -scores, self.groups.codes))
		self.places = self.groups.places(self.order)


def ranking_metric_for(description: Description) -> Callable[[TargetRows, np.ndarray], float]:
	"""Metric of a ranking from the targets and raw scores, whose options are checked here."""
	name = description.name
	if name in LOSSES:
		return ranking_objective_for(description).average
	if name == "PairAccuracy":
		return _pair_accuracy
	if name == "QueryCrossEntropy":
		alpha = description.real("alpha", 0.95, low=0, high=1)
		return lambda targets, raw: _cross_entropy(targets, raw[:, 0], alpha)

	of_groups = _group_values(description)

	return lambda targets, raw: average(
		of_groups(Ranking(targets, raw[:, 0])), group_weights(targets)
	)


def loss_metric(loss: Description, *, by_chance: bool) -> Description:
	"""Metric recorded for a ``loss``, where the targets may all be chances."""
	options = loss.options
	match loss.name:
		case "YetiRank" | "YetiRankPairwise":
			name, kept = "PFound" if by_chance else "NDCG", ()
		case "PairLogit" | "PairLogitPairwise":
			name, kept = "PairLogit", ("max_pairs",)
		case "StochasticFilter":
			name, kept = "FilteredDCG", ()
		case "StochasticRank":
			name, kept = options["metric"], ("top", "type", "denominator", "decay")
		case "LambdaMart":
			name = options.get("metric", "NDCG")
			kept = ("top", "type", "denominator") if name in ("NDCG", "DCG") else ()
		case _:
			return loss

	return Description(
		name, {option: text for option, text in options.items() if option in (*kept, "hints")}
	)


def group_weights(targets: TargetRows) -> np.ndarray:
	"""Weight of each group, which only weights given for the groups make differ."""
	groups = groups_of(targets)

	return groups.firsts(targets.weights) if targets.weighs_groups else np.ones(len(groups))


def _group_values(description: Description) -> GroupValues:
	"""Value of a metric for each group."""
	name = description.name
	match name:
		case "DCG" | "NDCG":
			return _gained(description)
		case "FilteredDCG":
			return _filtered(description)
		case "ERR" | "MRR" | "PFound":
			return _stopping(description)
		case "QueryAUC":
			kind = description.choice("type", "Classic", ("Classic", "Ranking"))
			return _classic_areas if kind == "Classic" else _ranking_areas

	if name == "AverageGain" and "top" not in description.options:
		raise ValueError("AverageGain metric requires top param")
	top, border = description.limit("top"), description.real("border", 0.5)

	def values(ranking: Ranking) -> np.ndarray:
		groups, places = ranking.groups, ranking.places
		sizes = np.minimum(groups.sizes, top)
		if name == "AverageGain":
			return groups.sums(np.where(places < top, ranking.labels, 0.0)) / sizes

		relevant = (ranking.labels > border).astype(np.float64)
		if name == "MAP":
			return average_precisions(groups, relevant, ranking.order, top)
		found, totals = groups.sums(relevant * (places < top)), groups.sums(relevant)
		if name == "PrecisionAt":
			return found / sizes

		return np.divide(found, totals, out=np.ones(len(groups)), where=totals > 0)

	return values


def _gained(description: Description) -> GroupValues:
	rule = gain_rule(description)

	def values(ranking: Ranking) -> np.ndarray:
		groups, gains = ranking.groups, rule.gains(ranking.labels)
		found = groups.sums(gains * rule.shares(ranking.places))
		if description.name == "DCG":
			return found

		ideal = rule.ideal(groups, gains)

		return np.divide(found, ideal, out=np.ones(len(groups)), where=ideal > 0)

	return values


def _filtered(description: Description) -> GroupValues:
	rule = gain_rule(description, denominator="Position")
	sort = description.choice("sort", "None", ("None", "ByPrediction", "ByTarget"))

	def values(ranking: Ranking) -> np.ndarray:
		groups, kept = ranking.groups, ranking.scores >= 0
		order = ranking.order
		if sort != "ByPrediction":
			order = groups.order(ranking.labels if sort == "ByTarget" else np.zeros(len(kept)))
		places = groups.running_sums(kept.astype(np.float64), order) - 1

		return groups.sums(np.where(kept, rule.gains(ranking.labels), 0.0) * _shares(places, kept))

	def _shares(places: np.ndarray, kept: np.ndarray) -> np.ndarray:
		return rule.discount(np.where(kept, places, 0.0))

	return values


def _stopping(description: Description) -> GroupValues:
	"""Metric of readers who go down the ranking until a sample satisfies them."""
	name, top = description.name, description.limit("top")
	border = description.real("border", 0.5) if name == "MRR" else 0.0
	decay = description.real("decay", 0.85, low=0, high=1) if name == "PFound" else 1.0

	def values(ranking: Ranking) -> np.ndarray:
		groups, order, places = ranking.groups, ranking.order, ranking.places
		chances, seen = ranking.labels, places < top
		if name == "MRR":
			chances = (chances > border).astype(np.float64)
		check_chances(name, chances)

		subgroups = ranking.targets.subgroups
		if name == "PFound" and subgroups is not None:
			# Readers skip what says the same as a sample that they have met.
			keys = groups.codes * (subgroups.max() + 1) + subgroups
			first = np.zeros(len(order), dtype=bool)
			first[order[np.unique(keys[order], return_index=True)[1]]] = True
			seen = seen & first

		goes_on = np.where(seen, (1 - chances) * decay, 1.0)
		found = np.where(seen, chances * groups.products_before(goes_on, order), 0.0)

		return groups.sums(found if name == "PFound" else found / (places + 1))

	return values


def _classic_areas(ranking: Ranking) -> np.ndarray:
	"""Area under the ROC curve of each group for labels that may be chances, 0 if undefined."""
	groups, labels, weights = ranking.groups, ranking.labels, ranking.targets.weights
	check_chances("QueryAUC with type=Classic, unlike type=Ranking,", labels)
	order = np.lexsort((ranking.scores, groups.codes))
	positive, negative = weights * labels, weights * (1 - labels)

	# Half of the negative weight at the same score counts as below a positive sample.
	below = groups.running_sums(negative, order)[order]
	codes, scores = groups.codes[order], ranking.scores[order]
	starts = np.flatnonzero((np.diff(codes, prepend=-1) != 0) | (np.diff(scores, prepend=0) != 0))
	run = np.repeat(np.arange(len(starts)), np.diff(starts, append=len(order)))
	tied = np.bincount(run, negative[order])
	ends = np.append(starts[1:], len(order)) - 1
	concordant = np.bincount(codes, positive[order] * (below[ends] - tied / 2)[run], len(groups))
	totals = groups.sums(positive) * groups.sums(negative)

	return np.divide(concordant, totals, out=np.zeros(len(groups)), where=totals > 0)


def _ranking_areas(ranking: Ranking) -> np.ndarray:
	"""Part of the pairs of each group that are in order, half of it for equal scores."""
	groups, weights = ranking.groups, ranking.targets.weights
	pairs = top_pairs(groups, ranking.labels, ranking.order, np.inf)
	codes = groups.codes[pairs.winners]
	products = weights[pairs.winners] * weights[pairs.losers]
	ordered = products * (np.sign(pairs.gaps(ranking.scores)) + 1) / 2
	totals = np.bincount(codes, products, len(groups))
	concordant = np.bincount(codes, ordered, len(groups))

	return np.divide(concordant, totals, out=np.zeros(len(groups)), where=totals > 0)


def _pair_accuracy(targets: TargetRows, raw: np.ndarray) -> float:
	"""Part of the pairs whose winner has the higher score."""
	pairs = pairs_of(targets)

	return average(pairs.gaps(raw[:, 0]) > 0, pairs.weights)


def _cross_entropy(targets: TargetRows, scores: np.ndarray, alpha: float) -> float:
	"""Cross entropy of the scores, and of the scores moved so that each group averages right."""
	groups, labels, weights = groups_of(targets), targets.y[:, 0], targets.weights
	check_chances("QueryCrossEntropy", labels)

	def losses(raw: np.ndarray) -> np.ndarray:
		return np.logaddexp(0, raw) - labels * raw

	varying = groups.varying(labels)[groups.codes]
	moved = losses(scores + _shifts(groups, labels, scores, weights)[groups.codes])

	return average((1 - alpha) * losses(scores) + alpha * np.where(varying, moved, 0.0), weights)


def _shifts(
	groups: Groups, labels: np.ndarray, scores: np.ndarray, weights: np.ndarray
) -> np.ndarray:
	"""Number to add to the scores of each group so that its chances have the average label."""
	sums, totals = groups.sums(weights * labels), groups.sums(weights)
	varies = (sums > 0) & (sums < totals)
	odds = np.zeros(len(groups))
	odds[varies] = np.log(sums[varies] / (totals - sums)[varies])

	order = groups.order(scores)
	low = odds - scores[order[groups.starts]]
	high = odds - scores[order[groups.starts + groups.sizes - 1]]
	for _ in range(HALVINGS):
		middle = (low + high) / 2
		is_below = groups.sums(weights * sigmoid(scores + middle[groups.codes])) < sums
		low, high = np.where(is_below, middle, low), np.where(is_below, high, middle)

	return (low + high) / 2
