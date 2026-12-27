"""Bins of the features and the conversion of samples to them."""

import numpy as np

from minisk._trees.categories import CategoryCodes

MAX_BINNED_SAMPLES = 200_000
# Larger edges are moved here, so that every edge is finite.
LARGEST_EDGE = 1e300


class Bins:
	"""Bins of each feature, which are its categories if it is categorical."""

	def __init__(
		self,
		x: np.ndarray,
		weights: np.ndarray | None,
		categorical: np.ndarray,
		max_bins: int,
		rng: np.random.Generator,
	) -> None:
		self.categories = CategoryCodes(x, categorical)
		self.n_categories = self.categories.n_categories
		too_many = np.flatnonzero(self.n_categories > max_bins)
		if len(too_many):
			raise ValueError(
				f"Categorical feature {too_many[0]} has {self.n_categories[too_many[0]]} distinct "
				f"values, more than max_bins={max_bins}"
			)

		x = self.prepare(x)
		if len(x) > MAX_BINNED_SAMPLES:
			chances = None if weights is None else weights / weights.sum()
			rows = rng.choice(len(x), MAX_BINNED_SAMPLES, replace=chances is not None, p=chances)
			# The weights already decided how often each sample was drawn.
			x, weights = x[rows], None

		self.thresholds = [
			np.full(n_categories, -np.inf)
			if is_categorical
			else np.append(_edges(column, weights, max_bins), np.inf)
			for column, is_categorical, n_categories in zip(
				x.T, categorical, self.n_categories, strict=True
			)
		]
		self.n_bins = np.array([len(thresholds) for thresholds in self.thresholds])

	def prepare(self, x: np.ndarray) -> np.ndarray:
		"""Copy of ``x`` with the number of each category, NaN for unknown ones."""
		prepared = self.categories.encode(x)

		# Trees take finite values, and the largest ones share the bins of the infinities.
		infinite = np.isinf(prepared)
		prepared[infinite] = np.copysign(np.finfo(np.float64).max, prepared[infinite])

		return prepared

	def codes(self, prepared: np.ndarray) -> np.ndarray:
		"""Bin of each value of samples given by ``prepare``, past the last bin if missing."""
		codes = np.empty(prepared.shape, dtype=np.intp)

		for feature, thresholds in enumerate(self.thresholds):
			column = prepared[:, feature]
			missing = np.isnan(column)
			if self.n_categories[feature]:
				found = np.where(missing, 0, column).astype(np.intp)
			else:
				found = np.searchsorted(thresholds[:-1], column, side="left")
			codes[:, feature] = np.where(missing, len(thresholds), found)

		return codes


def _edges(column: np.ndarray, weights: np.ndarray | None, max_bins: int) -> np.ndarray:
	"""Largest value of each bin but the last, halfway between distinct values or quantiles."""
	present = ~np.isnan(column)
	if weights is not None:
		present &= weights > 0
	values = column[present]
	order = np.argsort(values, kind="stable")
	values = values[order]

	distinct = np.unique(values)
	if len(distinct) <= max_bins:
		return np.minimum(distinct[1:] / 2 + distinct[:-1] / 2, LARGEST_EDGE)

	totals = np.arange(1.0, len(values) + 1)
	if weights is not None:
		totals = np.cumsum(weights[present][order])
	targets = np.linspace(0, 100, max_bins + 1)[1:-1] / 100 * totals[-1]

	# A quantile that the cumulative weight meets exactly lies halfway to the next value.
	last = len(values) - 1
	low = values[np.minimum(np.searchsorted(totals, targets, side="left"), last)]
	high = values[np.minimum(np.searchsorted(totals, targets, side="right"), last)]

	return np.unique(np.minimum(low / 2 + high / 2, LARGEST_EDGE))
