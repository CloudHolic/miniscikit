"""Conversion of the arguments that UMAP takes in fitting."""

from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_matrix

type Finite = bool | Literal["allow-nan"]
type Knn = Sequence[ArrayLike | None]


def allowed_values(ensure_all_finite: Finite) -> dict[str, bool]:
	"""Which values that are not finite may be in the samples."""
	if ensure_all_finite not in (True, False, "allow-nan"):
		raise ValueError(
			f'ensure_all_finite must be a boolean or "allow-nan", got {ensure_all_finite!r}'
		)

	return {
		"allow_nan": ensure_all_finite in (False, "allow-nan"),
		"allow_infinity": ensure_all_finite is False,
	}


def as_neighbors(knn: Knn, n_samples: int, n_neighbors: int) -> tuple[np.ndarray, np.ndarray]:
	"""The nearest ``n_neighbors`` of each sample from the given ones."""
	if len(knn) not in (2, 3) or knn[1] is None or (len(knn) == 3 and knn[2] is not None):
		raise ValueError("precomputed_knn must hold neighbors and distances, and then only None")

	neighbors, distances = np.asarray(knn[0]), as_matrix(knn[1], allow_infinity=True)
	if neighbors.shape != distances.shape or len(neighbors) != n_samples:
		raise ValueError(
			f"precomputed_knn must hold two arrays with {n_samples} rows, "
			f"got shapes {neighbors.shape} and {distances.shape}"
		)
	if neighbors.shape[1] < n_neighbors:
		raise ValueError(
			f"precomputed_knn holds {neighbors.shape[1]} neighbors, but {n_neighbors} are needed"
		)
	if neighbors.dtype.kind not in "iu" or (neighbors < 0).any() or (neighbors >= n_samples).any():
		raise ValueError("precomputed_knn must number the neighbors from 0")
	if distances[:, 0].any() or (np.diff(distances) < 0).any():
		raise ValueError("precomputed_knn must start with the sample itself and go by distance")

	return neighbors[:, :n_neighbors], distances[:, :n_neighbors].astype(np.float64)
