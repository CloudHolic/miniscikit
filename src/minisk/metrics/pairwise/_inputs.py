"""Conversion of samples that are not numbers and of tables computed beforehand."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_matrix


def as_rows(first: ArrayLike, second: ArrayLike | None) -> tuple[np.ndarray, np.ndarray]:
	"""Two tables of values of any type, which are one array if there is no second."""
	a = np.asarray(first)
	b = a if second is None else np.asarray(second)
	if a.ndim != 2 or b.ndim != 2 or a.size == 0 or b.size == 0:
		raise ValueError(f"Expected non-empty 2D arrays, got shapes {a.shape} and {b.shape}")

	return a, b


def as_precomputed(
	table: ArrayLike,
	others: ArrayLike | None,
	parameters: Mapping[str, Any],
	*,
	allow_nan: bool = False,
	allow_infinity: bool = False,
) -> np.ndarray:
	"""A table of the values between samples and ``others``, or each other if there are none."""
	if parameters:
		raise ValueError(f'metric="precomputed" has no parameters, got {", ".join(parameters)}')

	values = as_matrix(table, allow_nan=allow_nan, allow_infinity=allow_infinity)
	n_columns = len(values) if others is None else len(np.asarray(others))
	if values.shape[1] != n_columns:
		raise ValueError(f"x must hold values for {n_columns} samples, got {values.shape[1]}")

	return values
