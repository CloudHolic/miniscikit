"""Class labels of classification targets."""

import numpy as np
from numpy.typing import ArrayLike


def as_labels(values: ArrayLike) -> np.ndarray:
	"""Convert the input to one class label per sample, or to a label indicator matrix.

	An indicator matrix has one row per sample and one column per label, with at least 2 columns
	and at most 2 distinct values.
	"""
	labels = np.asarray(values)
	if labels.ndim == 2 and labels.shape[1] == 1:
		labels = labels[:, 0]

	if labels.ndim not in {1, 2} or labels.size == 0:
		raise ValueError(f"Expected at least one label in a 1D or 2D array, got {labels.shape}")
	if not is_numeric(labels) and not all(isinstance(label, str) for label in labels.flat):
		raise ValueError("Labels must be all numbers or all strings")
	if labels.dtype.kind == "f" and not (np.isfinite(labels) & (labels == np.trunc(labels))).all():
		raise ValueError("Labels must be whole numbers, got continuous values")
	if labels.ndim == 2 and (not is_numeric(labels) or len(np.unique(labels)) > 2):
		raise ValueError("A 2D array of labels must be numeric with at most 2 distinct values")

	return labels


def is_numeric(labels: np.ndarray) -> bool:
	"""Return whether the labels are numbers or booleans rather than strings."""
	return labels.dtype.kind in "biuf"
