"""Categorical features and the categories seen in training."""

from collections.abc import Sequence

import numpy as np

MAX_CATEGORY = 2**24
FEATURE_TYPES = {"q": False, "float": False, "int": False, "i": False, "c": True}


def categorical_features(feature_types: Sequence[str] | None, n_features: int) -> np.ndarray:
	"""Whether each feature is categorical, from types such as ``"q"`` and ``"c"``."""
	if feature_types is None:
		return np.zeros(n_features, dtype=bool)

	types = list(feature_types) if isinstance(feature_types, list | tuple) else None
	if types is None or len(types) != n_features or any(t not in FEATURE_TYPES for t in types):
		raise ValueError(
			f"feature_types must list one of {sorted(FEATURE_TYPES)} for each of the "
			f"{n_features} features, got {feature_types!r}"
		)

	return np.array([FEATURE_TYPES[t] for t in types])


def check_categories(x: np.ndarray, categorical: np.ndarray) -> None:
	"""Raise an error if a categorical feature holds a value that is not a category."""
	values = x[:, categorical]
	present = values[~np.isnan(values)]
	if ((present < 0) | (present >= MAX_CATEGORY)).any():
		raise ValueError(
			"Categorical value should be non-negative and less than "
			f"{MAX_CATEGORY} in training data"
		)


class Categories:
	"""Number of categories of each categorical feature, one more than the largest seen."""

	def __init__(self, x: np.ndarray, categorical: np.ndarray) -> None:
		self.features = np.flatnonzero(categorical)
		self.counts = np.zeros(x.shape[1], dtype=np.intp)
		for feature in self.features:
			column = x[:, feature]
			present = column[~np.isnan(column)]
			self.counts[feature] = int(present.max()) + 1 if len(present) else 0

	def encode(self, x: np.ndarray) -> np.ndarray:
		"""Copy of ``x`` with each category truncated, and its count if it is past the largest."""
		encoded = x.copy()

		for feature in self.features:
			column = np.trunc(x[:, feature])
			count = self.counts[feature]
			known = (column >= 0) & (column < count)
			encoded[:, feature] = np.where(np.isnan(column), np.nan, np.where(known, column, count))

		return encoded
