"""Metrics that compare predictions with the true targets."""

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_matrix, as_vector, as_weights
from minisk._core.labels import as_labels, is_numeric


def accuracy_score(
	y_true: ArrayLike,
	y_pred: ArrayLike,
	*,
	normalize: bool = True,
	sample_weight: ArrayLike | None = None,
) -> float:
	"""Return the fraciton of correct samples, or their total weight if ot ``normalize``.

	A sample with multiple labels is correct only if all of them are.
	"""
	truth, predicted = as_labels(y_true), as_labels(y_pred)
	_check_same_shape(truth, predicted)
	if is_numeric(truth) != is_numeric(predicted):
		raise ValueError("Cannot compare numeric labels with string labels")

	matches = truth == predicted
	correct = matches if matches.ndim == 1 else matches.all(axis=1)
	weights = as_weights(sample_weight, len(correct))

	return float(np.average(correct, weights=weights) if normalize else weights @ correct)


def mean_squared_error(
	y_true: ArrayLike,
	y_pred: ArrayLike,
	*,
	sample_weight: ArrayLike | None = None,
	multioutput: Literal["raw_values", "uniform_average"] | ArrayLike = "uniform_average",
) -> float | np.ndarray:
	"""Return the mean squared error, averaged over the outputs.

	``multioutput`` can also be the weight of each output in that average, or ``"raw_values"`` to
	get one error per output.
	"""
	truth, predicted = _as_outputs(y_true), _as_outputs(y_pred)
	_check_same_shape(truth, predicted)

	squares = (truth - predicted) ** 2
	errors = np.average(squares, axis=0, weights=as_weights(sample_weight, len(squares)))

	if isinstance(multioutput, str):
		if multioutput == "raw_values":
			return errors.astype(squares.dtype)
		if multioutput == "uniform_average":
			return float(errors.mean())

		raise ValueError(f"Unknown multioutput {multioutput!r}")

	if len(errors) == 1:
		raise ValueError("Output weights need more than one output")

	return float(np.average(errors, weights=as_vector(multioutput, len(errors))))


def _as_outputs(values: ArrayLike) -> np.ndarray:
	"""Convert the input to a matrix with one column per output."""
	outputs = np.asarray(values)

	return as_matrix(outputs[:, np.newaxis] if outputs.ndim == 1 else outputs)


def _check_same_shape(truth: np.ndarray, predicted: np.ndarray) -> None:
	if truth.shape != predicted.shape:
		raise ValueError(f"y_true has shape {truth.shape}, but y_pred has {predicted}.shape")
