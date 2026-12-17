"""Area under the receiver operating characteristic curve."""

import warnings
from itertools import combinations
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_columns, as_weights
from minisk._core.labels import as_labels
from minisk.exceptions import UndefinedMetricWarning


def roc_auc_score(
	y_true: ArrayLike,
	y_score: ArrayLike,
	*,
	average: Literal["micro", "macro", "samples", "weighted"] | None = "macro",
	sample_weight: ArrayLike | None = None,
	max_fpr: float | None = None,
	multi_class: Literal["raise", "ovr", "ovo"] = "raise",
	labels: ArrayLike | None = None,
) -> float | np.ndarray:
	"""Return the probability that a positive sample gets a higher score than a negative one.

	Binary targets need the scores of the greater label. Multiclass targets need one column of
	probabilities per class, in the order of ``labels`` or else of the sorted classes, and compare
	each class with the rest ("ovr") or with each other class ("ovo"). Indicator matrices need one
	column of scores per label.

	``max_fpr`` limits the area to lower false positive rates, rescaled so that random scores still
	get 0.5.
	"""
	if average not in {"micro", "macro", "samples", "weighted", None}:
		raise ValueError(f"Unknown average {average!r}")
	if multi_class not in {"raise", "ovr", "ovo"}:
		raise ValueError(f"Unknown multi_class {multi_class!r}")
	if max_fpr is not None and not 0 < max_fpr <= 1:
		raise ValueError(f"max_fpr must be in (0, 1], got {max_fpr}")

	truth, scores = as_labels(y_true), as_columns(y_score)
	if len(truth) != len(scores):
		raise ValueError(f"y_true has {len(truth)} samples, but y_score has {len(scores)}")

	weights = as_weights(sample_weight, len(truth))
	limit = 1.0 if max_fpr is None else max_fpr
	if truth.ndim == 2:
		return _average_area(_positives(truth, scores), scores, weights, average, limit)

	classes = np.unique(truth)
	if len(classes) <= 2 and scores.shape[1] == 1:
		return _area(truth == classes[-1], scores[:, 0], weights, limit)
	if scores.shape[1] <= 2:
		raise ValueError("y_score needs one column if y_true is binary, or else one per class")
	if multi_class == "raise":
		raise ValueError("Multiclass targets need multi_class to be 'ovr' or 'ovo'")
	if limit != 1:
		raise ValueError("max_fpr is not supported for multiclass targets")

	members = _members(truth, scores, classes if labels is None else np.asarray(labels))
	if multi_class == "ovr":
		if average == "samples":
			raise ValueError("average='samples' is not supported for multiclass targets")

		return _average_area(members, scores, weights, average, limit)

	if sample_weight is not None:
		raise ValueError("sample_weight is not supported with multi_class='ovo'")
	if average is None:
		raise NotImplementedError("average=None is not supported with multi_class='ovo'")
	if average not in {"macro", "weighted"}:
		raise ValueError(f"average={average!r} is not supported with multi_class='ovo'")

	return _pairwise_area(members, scores, weighted=average == "weighted")


def _positives(indicators: np.ndarray, scores: np.ndarray) -> np.ndarray:
	"""Return where an indicator matrix marks a label as present."""
	if indicators.shape != scores.shape:
		raise ValueError(f"y_true has shape {indicators.shape}, but y_score has {scores.shape}")
	if not any(np.isin(indicators, values).all() for values in ([0, 1], [-1, 1])):
		raise ValueError("Label indicators must be 0 and 1, or -1 and 1")

	return indicators == 1


def _members(truth: np.ndarray, scores: np.ndarray, classes: np.ndarray) -> np.ndarray:
	"""Return which class, given by the column, each sample belongs to."""
	if not np.allclose(scores.sum(axis=1), 1):
		raise ValueError("Multiclass scores must be probabilities that sum to 1 for each sample")
	if not np.array_equal(classes, np.unique(classes)):
		raise ValueError("labels must be a sorted 1D array without duplicates")
	if len(classes) != scores.shape[1]:
		raise ValueError(f"Got {scores.shape[1]} columns of scores for {len(classes)} classes")

	members = truth[:, np.newaxis] == classes
	if not members.any(axis=1).all():
		raise ValueError("y_true contains classes that are not in labels")

	return members


def _average_area(
	positives: np.ndarray,
	scores: np.ndarray,
	weights: np.ndarray,
	average: str | None,
	limit: float,
) -> float | np.ndarray:
	"""Treat each column as a binary problem and average the areas."""
	n_columns = positives.shape[1]

	if average == "micro":
		return _area(positives.ravel(), scores.ravel(), np.repeat(weights, n_columns), limit)
	if average == "samples":
		equal = np.ones(n_columns)
		rows = zip(positives, scores, strict=True)
		return _weighted_mean(np.array([_area(*row, equal, limit) for row in rows]), weights)

	columns = zip(positives.T, scores.T, strict=True)
	areas = np.array([_area(*column, weights, limit) for column in columns])

	if average is None:
		return areas

	return float(areas.mean()) if average == "macro" else _weighted_mean(areas, weights @ positives)


def _pairwise_area(members: np.ndarray, scores: np.ndarray, *, weighted: bool) -> float:
	"""Average the areas of all pairs of classes, using only the samples of each pair."""
	areas, sizes = [], []
	for pair in combinations(np.flatnonzero(members.any(axis=0)), 2):
		rows = members[:, pair].any(axis=1)
		equal = np.ones(np.count_nonzero(rows))
		areas.append(np.mean([_area(members[rows, c], scores[rows, c], equal, 1.0) for c in pair]))
		sizes.append(len(equal))

	return float(np.average(areas, weights=sizes if weighted else None))


def _weighted_mean(areas: np.ndarray, weights: np.ndarray) -> float:
	"""Average the areas, leaving out undefined ones that have no weight."""
	used = weights != 0
	return float(np.average(areas[used], weights=weights[used])) if used.any() else 0.0


def _area(positive: np.ndarray, scores: np.ndarray, weights: np.ndarray, limit: float) -> float:
	"""Return the area of a binary problem up to the false positive rate ``limit``."""
	order = np.argsort(-scores)

	# Samples with equal scores cannot be separated, so the curve only has a point after the last.
	is_last = np.append(np.diff(scores[order]) != 0, True)
	true_positives = np.cumsum((weights * positive)[order])[is_last]
	false_positives = np.cumsum((weights * ~positive)[order])[is_last]

	if true_positives[-1] == 0 or false_positives[-1] == 0:
		warnings.warn(
			"The area is undefined without both positive and negative samples",
			UndefinedMetricWarning,
			stacklevel=3,
		)
		return np.nan

	tpr = np.append(0, true_positives / true_positives[-1])
	fpr = np.append(0, false_positives / false_positives[-1])
	inside = fpr <= limit
	area = np.trapezoid(
		np.append(tpr[inside], np.interp(limit, fpr, tpr)), np.append(fpr[inside], limit)
	)
	random_area = limit**2 / 2

	return float((1 + (area - random_area) / (limit - random_area)) / 2)
