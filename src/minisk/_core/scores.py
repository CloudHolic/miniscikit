"""Agreement of predicted targets with the true ones."""

import numpy as np

from minisk._core.labels import is_numeric


def check_same_shape(truth: np.ndarray, predicted: np.ndarray) -> None:
	"""Raise an error if the true and predicted targets differ in shape."""
	if truth.shape != predicted.shape:
		raise ValueError(f"y_true has shape {truth.shape}, but y_pred has {predicted.shape}")


def matches(truth: np.ndarray, predicted: np.ndarray) -> np.ndarray:
	"""Whether every label of each sample is predicted correctly."""
	check_same_shape(truth, predicted)
	if is_numeric(truth) != is_numeric(predicted):
		raise ValueError("Cannot compare numeric labels with string labels")

	equal = truth == predicted

	return equal if equal.ndim == 1 else equal.all(axis=1)


def r2(truth: np.ndarray, predicted: np.ndarray, weights: np.ndarray) -> float:
	"""Weighted coefficient of determination averaged over the target columns."""
	check_same_shape(truth, predicted)

	residual = weights @ (truth - predicted) ** 2
	total = weights @ (truth - np.average(truth, axis=0, weights=weights)) ** 2

	# A constant target is explained only by predicting it exactly.
	unexplained = np.divide(
		residual, total, out=np.where(residual == 0, 0.0, 1.0), where=total != 0
	)

	return float(np.mean(1 - unexplained))
