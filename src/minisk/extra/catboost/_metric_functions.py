"""Values of the metrics, from the targets, the raw scores and the weights of the samples."""

import math

import numpy as np

from minisk._core.roc import class_pair_areas, ranked_totals, roc_area


def average(values: np.ndarray, weights: np.ndarray) -> float:
	"""Weighted average of the ``values``, 0 if nothing has a weight."""
	total = weights.sum()

	return float(values @ weights / total) if total else 0.0


def root_mean_square(y: np.ndarray, raw: np.ndarray, weights: np.ndarray) -> float:
	"""Root of the mean squared errors of the present targets, summed over the outputs."""
	present = ~np.isnan(y)
	errors = np.where(present, raw - np.nan_to_num(y), 0.0) ** 2
	totals = weights @ present
	means = np.divide(weights @ errors, totals, out=np.zeros(len(totals)), where=totals > 0)

	return math.sqrt(means.sum())


def symmetric_percentage(y: np.ndarray, raw: np.ndarray) -> np.ndarray:
	"""Absolute error of each sample in percent of the mean size of its target and prediction."""
	sizes = np.abs(y) + np.abs(raw)

	return np.divide(200 * np.abs(raw - y), sizes, out=np.zeros(len(y)), where=sizes > 0)


def squared_log_error(y: np.ndarray, raw: np.ndarray) -> np.ndarray:
	"""Squared error of the logarithm of each prediction, NaN for one below -1."""
	if (y <= -1).any():
		raise ValueError("Targets of MSLE must be greater than -1")

	with np.errstate(invalid="ignore", divide="ignore"):
		return (np.log1p(raw) - np.log1p(y)) ** 2


def interval_distance(y: np.ndarray, raw: np.ndarray) -> np.ndarray:
	"""Distance of each predicted time from the interval that holds the true one."""
	times = np.exp(raw[:, 0])
	lower, upper = y.T
	upper = np.where(upper > 0, upper, np.inf)

	return np.maximum(0, np.maximum(lower - times, times - upper))


def confusion(
	truth: np.ndarray, predicted: np.ndarray, weights: np.ndarray, n_classes: int
) -> np.ndarray:
	"""Weight of the samples of each class, by row, that are predicted to be each class."""
	cells = truth.astype(np.intp) * n_classes + predicted

	return np.bincount(cells, weights, n_classes**2).reshape(n_classes, n_classes)


def precision(table: np.ndarray) -> float:
	"""Share of the second class among the samples predicted to be it, 0 if there are none."""
	return _ratio(table[1, 1], table[:, 1].sum(), 0.0)


def recall(table: np.ndarray) -> float:
	"""Share of the samples of the second class that are found, 1 if there are none."""
	return _ratio(table[1, 1], table[1].sum(), 1.0)


def f_score(table: np.ndarray, beta: float = 1.0) -> float:
	"""Harmonic mean of the precision and the recall, which weighs ``beta`` squared times more."""
	hits = (1 + beta**2) * table[1, 1]

	return _ratio(hits, hits + table[0, 1] + beta**2 * table[1, 0], 1.0)


def balanced_accuracy(table: np.ndarray) -> float:
	"""Mean recall of the two classes."""
	return (recall(table) + recall(table[::-1, ::-1])) / 2


def total_f1(table: np.ndarray, averaging: str) -> float:
	"""F1 scores of all the classes, averaged in one of the ways."""
	hits, totals = np.diag(table), table.sum(axis=1)
	if averaging == "Micro":
		return _ratio(hits.sum(), totals.sum(), 0.0)

	sizes = totals + table.sum(axis=0)
	scores = np.divide(2 * hits, sizes, out=np.ones(len(table)), where=sizes > 0)

	return average(scores, totals) if averaging == "Weighted" else float(scores.mean())


def correlation(table: np.ndarray) -> float:
	"""Matthews correlation coefficient, 0 if all are of one class or predicted to be."""
	total, truth, predicted = table.sum(), table.sum(axis=1), table.sum(axis=0)
	spread = (total**2 - truth @ truth) * (total**2 - predicted @ predicted)
	if spread <= 0:
		return 0.0

	return float((np.trace(table) * total - truth @ predicted) / math.sqrt(spread))


def kappa(table: np.ndarray, *, by_distance: bool) -> float:
	"""Cohen's kappa, where errors may count by the squared distance between the classes."""
	numbers = np.arange(len(table))
	distances = np.subtract.outer(numbers, numbers)
	costs = distances**2 if by_distance else distances != 0
	total = table.sum()
	by_chance = np.outer(table.sum(axis=1), table.sum(axis=0))

	return 1 - _ratio((costs * table).sum() * total, (costs * by_chance).sum(), 0.0)


def auc(chances: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> float:
	"""Area under the ROC curve for labels that may be probabilities, 0 with a single class."""
	positive = np.repeat([True, False], len(scores))
	shares = np.concatenate([weights * chances, weights * (1 - chances)])

	return _defined(roc_area(*ranked_totals(positive, np.tile(scores, 2), shares)))


def ranking_auc(y: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> float:
	"""Share of the pairs with different targets that the scores put in the same order."""
	labels = np.unique(y, return_inverse=True)[1]
	distinct, ranks = np.unique(scores, return_inverse=True)
	concordant = total = 0.0

	# Two labels differ first in a single bit, where the greater one has 1.
	for bit in range(int(labels.max()).bit_length()):
		is_upper = (labels >> bit) & 1 == 1
		starts = (labels >> (bit + 1)) * len(distinct)
		order = np.argsort((starts + ranks)[~is_upper], kind="stable")
		keys = (starts + ranks)[~is_upper][order]
		sums = np.concatenate([[0.0], np.cumsum(weights[~is_upper][order])])

		start, rank, weight = starts[is_upper], ranks[is_upper], weights[is_upper]
		first, last = np.searchsorted(keys, start), np.searchsorted(keys, start + len(distinct))
		below = sums[np.searchsorted(keys, start + rank)]
		up_to = sums[np.searchsorted(keys, start + rank, side="right")]
		concordant += float(weight @ ((below + up_to) / 2 - sums[first]))
		total += float(weight @ (sums[last] - sums[first]))

	return _ratio(concordant, total, 0.0)


def mu_auc(y: np.ndarray, raw: np.ndarray, weights: np.ndarray, costs: np.ndarray) -> float:
	"""Mean area over the pairs of classes, 0 for a pair of which one is missing."""
	return float(np.mean([_defined(area) for area in class_pair_areas(y, raw, weights, costs)]))


def precision_recall_area(positive: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> float:
	"""Area under the lines that join the points of precision and recall."""
	true, false = ranked_totals(positive, scores, weights)
	if not true[-1]:
		raise ValueError("PRAUC needs samples of the positive class")
	found = true + false
	precisions = np.divide(true, found, out=np.ones(len(true)), where=found > 0)

	return float(np.trapezoid(precisions, true / true[-1]))


def likelihood_gain(y: np.ndarray, losses: np.ndarray, weights: np.ndarray) -> float:
	"""Log-likelihood above that of the average label, for each positive sample."""
	chance = average(y, weights)
	entropy = 0.0
	if 0 < chance < 1:
		entropy = -chance * math.log(chance) - (1 - chance) * math.log(1 - chance)

	return _ratio(entropy * weights.sum() - losses @ weights, float(y @ weights), 0.0)


def hinge(y: np.ndarray, raw: np.ndarray) -> np.ndarray:
	"""Hinge loss of each sample by the margin of its class over the best of the others."""
	rows, codes = np.arange(len(y)), y.astype(np.intp)
	others = raw.copy()
	others[rows, codes] = -np.inf

	return np.maximum(0, 1 - (raw[rows, codes] - others.max(axis=1)))


def _ratio(part: float, whole: float, default: float) -> float:
	return float(part / whole) if whole else default


def _defined(area: float) -> float:
	return 0.0 if math.isnan(area) else area
