"""Distance between samples with missing values."""

import numpy as np

from minisk._distances.metric import Metric


class NanEuclidean(Metric):
	"""Euclidean distance on the features present in both samples, scaled up to all of them."""

	def between(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
		"""Distances along the last axis of arrays that broadcast, NaN if no feature is shared."""
		differences = a - b
		missing = np.isnan(differences)
		squares = np.where(missing, 0, differences) ** 2
		n_present = np.count_nonzero(~missing, axis=-1)
		scales = differences.shape[-1] / np.where(n_present == 0, np.nan, n_present)

		return np.sqrt(squares.sum(axis=-1) * scales)
