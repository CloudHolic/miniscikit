"""Class labels of classification targets."""

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_flat


def as_labels(values: ArrayLike) -> np.ndarray:
	"""Convert the input to one class label per sample, or to a label indicator matrix."""
	labels = _as_label_array(values)
	if labels.ndim == 2 and (not is_numeric(labels) or len(np.unique(labels)) > 2):
		raise ValueError("A 2D array of labels must be numeric with at most 2 distinct values")

	return labels


def as_class_codes(values: ArrayLike) -> tuple[list[np.ndarray], np.ndarray]:
	"""Sorted classes of each output, and the position of each label among them."""
	labels = _as_label_array(values)
	found = [np.unique(column, return_inverse=True) for column in labels.reshape(len(labels), -1).T]

	return [classes for classes, _ in found], np.stack([codes for _, codes in found], axis=1)


def as_single_labels(values: ArrayLike, n_samples: int) -> tuple[np.ndarray, np.ndarray]:
	"""Sorted classes, at least 2, and the position of the only label of each sample among them."""
	classes, codes = as_class_codes(as_flat(values))
	if len(classes) > 1:
		raise ValueError(f"y must have one label per sample, got {len(classes)} columns")
	if len(codes) != n_samples:
		raise ValueError(f"y has {len(codes)} samples, but X has {n_samples}")
	if len(classes[0]) < 2:
		raise ValueError(f"y must have at least 2 classes, got only {classes[0][0]!r}")

	return classes[0], codes[:, 0]


def as_known_codes(values: ArrayLike, classes: np.ndarray, n_samples: int) -> np.ndarray:
	"""Position of the only label of each sample among the sorted ``classes``."""
	labels = as_labels(as_flat(values))
	if labels.shape != (n_samples,):
		raise ValueError(f"Expected {n_samples} labels in a 1D array, got shape {labels.shape}")
	if is_numeric(labels) != is_numeric(classes):
		raise ValueError("Cannot mix numeric labels with string labels")

	codes = np.minimum(np.searchsorted(classes, labels), len(classes) - 1)
	unknown = classes[codes] != labels
	if unknown.any():
		raise ValueError(f"Labels {np.unique(labels[unknown])} are not among the classes {classes}")

	return codes


def is_numeric(labels: np.ndarray) -> bool:
	"""Whether the labels are numbers or booleans rather than strings."""
	return labels.dtype.kind in "biuf"


def _as_label_array(values: ArrayLike) -> np.ndarray:
	labels = np.asarray(values)
	if labels.ndim == 2 and labels.shape[1] == 1:
		labels = labels[:, 0]

	if labels.ndim not in {1, 2} or labels.size == 0:
		raise ValueError(f"Expected at least one label in a 1D or 2D array, got {labels.shape}")
	if not is_numeric(labels) and not all(isinstance(label, str) for label in labels.flat):
		raise ValueError("Labels must be all numbers or all strings")
	if labels.dtype.kind == "f" and not (np.isfinite(labels) & (labels == np.trunc(labels))).all():
		raise ValueError("Labels must be whole numbers, got continuous values")

	return labels
