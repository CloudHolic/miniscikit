"""Points of the receiver operating characteristic curve and the area under it."""

import math

import numpy as np


def ranked_totals(
	positive: np.ndarray, scores: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
	"""Weight of the positives and negatives scored at least each distinct score, descending."""
	order = np.argsort(-scores, kind="stable")

	# Samples with equal scores cannot be separated, so the curve only has a point after the last.
	ends = np.flatnonzero(np.diff(scores[order], append=-np.inf))
	# A sample may also be positive in part.
	true = np.cumsum((weights * positive)[order])[ends]
	false = np.cumsum((weights * (1 - positive))[order])[ends]

	return np.concatenate([[0.0], true]), np.concatenate([[0.0], false])


def roc_area(true: np.ndarray, false: np.ndarray) -> float:
	"""Area under the curve through these totals, NaN without both positives and negatives."""
	if true[-1] == 0 or false[-1] == 0:
		return math.nan

	return float(np.trapezoid(true, false) / (true[-1] * false[-1]))


def class_pair_areas(
	y: np.ndarray, raw: np.ndarray, weights: np.ndarray, costs: np.ndarray
) -> list[float]:
	"""Area for each pair of classes, told apart by the difference of their costs."""
	n_classes = len(costs)
	areas = []
	for a in range(n_classes):
		for b in range(a + 1, n_classes):
			pair = (y == a) | (y == b)
			scores = raw[pair] @ (costs[b] - costs[a])
			areas.append(roc_area(*ranked_totals(y[pair] == a, scores, weights[pair])))

	return areas
