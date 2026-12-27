"""Conversion of the samples to compare."""

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_matrix


def as_pair(
	first: ArrayLike,
	second: ArrayLike | None,
	*,
	allow_nan: bool = False,
	allow_infinity: bool = False,
	copy: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
	"""Two matrices of the same features and type, which are one array if there is no second."""
	a = as_matrix(first, allow_nan=allow_nan, allow_infinity=allow_infinity, copy=copy)
	if second is None or second is first:
		return a, a

	b = as_matrix(second, allow_nan=allow_nan, allow_infinity=allow_infinity, copy=copy)
	if a.shape[1] != b.shape[1]:
		raise ValueError(f"X has {a.shape[1]} features, but Y has {b.shape[1]}")

	dtype = np.result_type(a, b)
	return a.astype(dtype, copy=False), b.astype(dtype, copy=False)
