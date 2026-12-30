"""Categories of the categorical features: which ones get a bin, and the bin of each value."""

import numpy as np

from minisk._core.caller import warn_caller

MAX_CATEGORY = 2**31 - 1
KEPT_SHARE = 0.99


def check_categories(x: np.ndarray, categorical: np.ndarray) -> None:
	"""Raise an error for a category too large for int32, and warn about negative ones."""
	for feature in np.flatnonzero(categorical).tolist():
		values = np.trunc(x[:, feature])
		if (values >= MAX_CATEGORY).any():
			raise ValueError(
				f"Categorical feature {feature} must have values less than {MAX_CATEGORY}, "
				f"got {values[values >= MAX_CATEGORY][0]!r}"
			)
		if (values < 0).any():
			warn_caller(
				"Met negative value in categorical features, will convert it to NaN",
				UserWarning,
			)


def category_bins(column: np.ndarray, max_bin: int, min_data_in_bin: int) -> np.ndarray:
	"""Categories that get a bin of their own, the most frequent first."""
	values = np.trunc(column)
	valid = values[values >= 0].astype(np.int64)
	categories, counts = np.unique(valid, return_counts=True)
	order = np.lexsort((categories, -counts))

	# The rarest categories past 99% of the samples share the bin of the missing values.
	cut = np.floor(KEPT_SHARE * len(valid) + 0.5)
	limit = min(len(categories) + int(len(valid) < len(values)), max_bin)
	kept: list[int] = []
	used = 0
	for rank, index in enumerate(order.tolist()):
		if not (used < cut or len(kept) + 1 < limit):
			break
		if counts[index] < min_data_in_bin and rank > 1:
			break

		kept.append(int(categories[index]))
		used += int(counts[index])

	return np.array(kept, dtype=np.int64)


def category_codes(column: np.ndarray, kept: np.ndarray) -> np.ndarray:
	"""Position of each value among the ``kept`` categories, NaN for any other value."""
	values = np.trunc(column)
	codes = np.full(len(column), np.nan)
	if not len(kept):
		return codes

	order = np.argsort(kept)
	valid = (values >= 0) & (values < MAX_CATEGORY)
	found = np.searchsorted(kept[order], values[valid])
	found = np.minimum(found, len(kept) - 1)
	known = kept[order][found] == values[valid]
	codes[np.flatnonzero(valid)[known]] = order[found[known]]

	return codes
