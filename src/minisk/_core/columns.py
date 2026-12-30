"""Arrays that hold one column per output or feature."""

import numpy as np


def squeezed(values: np.ndarray) -> np.ndarray:
	"""Values of a single column as a 1D array, or every column as it is."""
	return values[:, 0] if values.shape[1] == 1 else values


def group_sums(groups: np.ndarray, values: np.ndarray, n_groups: int) -> np.ndarray:
	"""Sum of each column over the rows of each group."""
	return np.stack(
		[np.bincount(groups, column, minlength=n_groups) for column in values.T], axis=1
	)
