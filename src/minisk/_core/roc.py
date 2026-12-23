"""Points of the receiver operating characetristic curve and the area under it."""

import math

import numpy as np


def ranked_totals(
	positive: np.ndarray, scores: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
	"""Weight of the positives and negatives scored at least each distinct score, descending."""
	order = np.argsort(-scores, kind="stable")

	# Samples with equal scores cannot be separated, so the curve only has a point after the last.
	ends = np.flatnonzero(np.diff(scores[order], append=-np.inf))
	true = np.cumsum(np.where(positive[order], weights[order], 0.0))[ends]
	false = np.cumsum(np.where(positive[order], 0.0, weights[order]))[ends]

	return np.concatenate([[0.0], true]), np.concatenate([[0.0], false])


def roc_area(true: np.ndarray, false: np.ndarray) -> float:
	"""Area under the curve through these totals, NaN without both positives and negatives."""
	if true[-1] == 0 or false[-1] == 0:
		return math.nan

	return float(np.trapezoid(true, false) / (true[-1] * false[-1]))
