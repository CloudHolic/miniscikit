"""Metrics that compare predictions with the true targets."""

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_columns, as_vector, as_weights
from minisk._core.labels import as_labels
from minisk._core.parameters import check_choice, check_same_shape
from minisk._core.scores import matches


def accuracy_score(
	y_true: ArrayLike,
	y_pred: ArrayLike,
	*,
	normalize: bool = True,
	sample_weight: ArrayLike | None = None,
) -> float:
	"""Fraction of correct samples, or their total weight if not ``normalize``."""
	correct = matches(as_labels(y_true), as_labels(y_pred))
	weights = as_weights(sample_weight, len(correct))

	return float(np.average(correct, weights=weights) if normalize else weights @ correct)


def mean_squared_error(
	y_true: ArrayLike,
	y_pred: ArrayLike,
	*,
	sample_weight: ArrayLike | None = None,
	multioutput: Literal["raw_values", "uniform_average"] | ArrayLike = "uniform_average",
) -> float | np.ndarray:
	"""Mean squared error averaged over the outputs."""
	truth, predicted = as_columns(y_true), as_columns(y_pred)
	check_same_shape(truth, predicted)

	squares = (truth - predicted) ** 2
	errors = np.average(squares, axis=0, weights=as_weights(sample_weight, len(squares)))

	if isinstance(multioutput, str):
		check_choice("multioutput", multioutput, ("raw_values", "uniform_average"))
		if multioutput == "raw_values":
			return errors.astype(squares.dtype)

		return float(errors.mean())

	if len(errors) == 1:
		raise ValueError("Output weights need more than one output")

	return float(np.average(errors, weights=as_vector(multioutput, len(errors))))
