"""Numbering of the values of categorical features."""

import numpy as np

from minisk._trees.structure import N_CATEGORIES


class CategoryCodes:
	"""Sorted distinct values of each categorical feature."""

	def __init__(self, X: np.ndarray, categorical: np.ndarray) -> None:
		self.features = np.flatnonzero(categorical)
		self.values = [np.unique(X[~np.isnan(X[:, j]), j]) for j in self.features]

		for feature, values in zip(self.features, self.values, strict=True):
			if len(values) > N_CATEGORIES:
				raise ValueError(
					f"Categorical feature {feature} has {len(values)} distinct values, "
					f"more than {N_CATEGORIES}"
				)

		self.n_categories = np.zeros(X.shape[1], dtype=np.intp)
		self.n_categories[self.features] = [len(values) for values in self.values]

	def encode(self, X: np.ndarray) -> np.ndarray:
		"""Copy of ``X`` with the number of each category, NaN for values not seen in fitting."""
		encoded = X.copy()

		for feature, values in zip(self.features, self.values, strict=True):
			column = X[:, feature]
			codes = np.searchsorted(values, column)
			known = codes < len(values)
			known[known] = values[codes[known]] == column[known]
			encoded[:, feature] = np.where(known, codes, np.nan)

		return encoded
