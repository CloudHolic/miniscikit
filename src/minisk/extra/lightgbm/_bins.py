"""Bins of the features, built from a sample of the rows, and the conversion of samples to them."""

import numpy as np

from minisk.extra.lightgbm._categories import category_bins, category_codes
from minisk.extra.lightgbm._parameters import LGBMParams

# Values this close to 0 count as 0, so that 0 always has a bin of its own.
ZERO = float(np.float32(1e-35))
# A split above the last bin, which leaves only the missing values on the right, sits here.
TOP = 1e300
NONE, NAN, ZERO_MISSING, CATEGORY = "none", "nan", "zero", "category"


class Bins:
	"""Bins of each feature, the kind of its missing values and the features worth splitting on."""

	def __init__(
		self,
		x: np.ndarray,
		categorical: np.ndarray,
		params: LGBMParams,
		max_bins: np.ndarray,
		rng: np.random.Generator,
	) -> None:
		n_samples = len(x)
		count = params.bin_construct_sample_cnt
		rows = np.sort(rng.choice(n_samples, count, replace=False)) if n_samples > count else None
		sample = x if rows is None else x[rows]

		self.kinds: list[str] = []
		self.uppers: list[np.ndarray] = []
		self.thresholds: list[np.ndarray] = []
		self.categories: list[np.ndarray] = []
		for column, is_categorical, max_bin in zip(sample.T, categorical, max_bins, strict=True):
			if is_categorical:
				kept = category_bins(column, int(max_bin), params.min_data_in_bin)
				self.kinds.append(CATEGORY)
				self.categories.append(kept)
				self.uppers.append(np.zeros(0))
				self.thresholds.append(np.full(len(kept), -np.inf))
				continue

			kind = _missing_kind(column, params)
			values = column if kind == NAN else np.nan_to_num(column, nan=0.0)
			present = values[~np.isnan(values)]
			uppers = _numeric_uppers(present, int(max_bin) - (kind == NAN), params.min_data_in_bin)
			# With two bins the only split is between 0 and the rest, so 0 counts as a value.
			if kind == ZERO_MISSING and len(uppers) <= 2:
				kind = NONE
			self.kinds.append(kind)
			self.categories.append(np.zeros(0, dtype=np.int64))
			self.uppers.append(uppers)
			self.thresholds.append(np.append(uppers[:-1], TOP))

		self.n_bins = np.array([len(thresholds) for thresholds in self.thresholds])
		self.n_categories = np.where(categorical, self.n_bins, 0)
		codes = self.codes(self.prepare(sample))
		self.usable = self._usable(codes, params)
		self.both_sides = self._both_sides(codes)

	@property
	def n_total_bins(self) -> np.ndarray:
		"""Number of bins of each feature, its bin of missing values included."""
		missing = np.array([kind in (NAN, CATEGORY) for kind in self.kinds])

		return self.n_bins + missing

	def prepare(self, x: np.ndarray) -> np.ndarray:
		"""Copy of ``x`` with NaN for every missing value and the bin of each category."""
		prepared = x.astype(np.float64, copy=True)

		for feature, kind in enumerate(self.kinds):
			column = prepared[:, feature]
			if kind == CATEGORY:
				prepared[:, feature] = category_codes(column, self.categories[feature])
			elif kind == ZERO_MISSING:
				column[np.abs(column) <= ZERO] = np.nan

		# Trees take finite values, and the largest ones share the bins of the infinities.
		infinite = np.isinf(prepared)
		prepared[infinite] = np.copysign(np.finfo(np.float64).max, prepared[infinite])

		return prepared

	def codes(self, prepared: np.ndarray) -> np.ndarray:
		"""Bin of each value of samples given by ``prepare``, past the last bin if missing."""
		codes = np.empty(prepared.shape, dtype=np.intp)

		for feature, (kind, thresholds) in enumerate(zip(self.kinds, self.thresholds, strict=True)):
			column = prepared[:, feature]
			if kind == CATEGORY:
				found = np.nan_to_num(column).astype(np.intp)
			else:
				found = np.searchsorted(thresholds[:-1], column, side="left")
			# A feature without missing values in fitting reads them as 0.
			missing = np.searchsorted(thresholds[:-1], 0.0) if kind == NONE else len(thresholds)
			codes[:, feature] = np.where(np.isnan(column), missing, found)

		return codes

	def _usable(self, codes: np.ndarray, params: LGBMParams) -> np.ndarray:
		"""Features with two bins and, if filtered, a split with enough samples on each side."""
		usable = self.n_total_bins > 1
		minimum = params.min_data_in_leaf
		if not params.feature_pre_filter or minimum == 0:
			return usable

		n_samples = len(codes)
		for feature in np.flatnonzero(usable):
			counts = np.bincount(codes[:, feature], minlength=self.n_bins[feature] + 1)
			# Categories count in the order of their bins as well, the rest last.
			left = np.cumsum(_in_bin_order(counts, self.kinds[feature], self.uppers[feature]))
			usable[feature] = ((left >= minimum) & (n_samples - left >= minimum)).any()

		return usable

	def _both_sides(self, codes: np.ndarray) -> np.ndarray:
		"""Whether each feature tries its missing values on both sides of a split."""
		both = np.array([kind in (NAN, ZERO_MISSING) for kind in self.kinds])
		for feature in np.flatnonzero(both):
			# LightGBM keeps missing zeros on the left once the lowest bin, below 0, holds 70% of
			# the sample.
			below_zero = self.uppers[feature][0] < 0
			if self.kinds[feature] == ZERO_MISSING and below_zero:
				both[feature] = np.mean(codes[:, feature] == 0) < 0.7

		return both


def _numeric_uppers(values: np.ndarray, max_bin: int, min_data_in_bin: int) -> np.ndarray:
	"""Upper end of each bin of ``values``, ending with inf."""
	if max_bin == 1:
		return np.array([np.inf])

	negative, positive = values[values < -ZERO], values[values > ZERO]
	uppers: list[float] = []
	if len(negative):
		share = len(negative) / (len(negative) + len(positive)) * (max_bin - 1)
		uppers += _greedy(negative, max(1, int(share)), min_data_in_bin)
		uppers.append(-ZERO)

	n_right = max_bin - 1 - len(uppers)
	if len(positive) and n_right > 0:
		uppers.append(ZERO)
		uppers += _greedy(positive, n_right, min_data_in_bin)

	return np.array([*uppers, np.inf])


def _greedy(values: np.ndarray, max_bin: int, min_data_in_bin: int) -> list[float]:
	"""Inner upper ends of at most ``max_bin`` bins of values of one sign."""
	distinct, counts = np.unique(values, return_counts=True)
	n_distinct, total = len(distinct), len(values)
	ends: list[int] = []

	if n_distinct <= max_bin:
		current = 0
		for i in range(n_distinct - 1):
			current += counts[i]
			if current >= min_data_in_bin:
				ends.append(i)
				current = 0
	else:
		max_bin = max(1, min(max_bin, total // min_data_in_bin))
		large = counts >= total / max_bin
		rest_bins = max_bin - int(large.sum())
		rest = total - int(counts[large].sum())
		mean = rest / rest_bins if rest_bins > 0 else np.inf
		current = 0
		for i in range(n_distinct - 1):
			if not large[i]:
				rest -= counts[i]
			current += counts[i]
			if large[i] or current >= mean or (large[i + 1] and current >= max(1.0, mean / 2)):
				ends.append(i)
				if len(ends) >= max_bin - 1:
					break
				current = 0
				if not large[i]:
					rest_bins -= 1
					mean = rest / rest_bins if rest_bins > 0 else np.inf

	# A value on a boundary goes to the bin below, so the boundary sits just above the middle.
	return [float(np.nextafter((distinct[i] + distinct[i + 1]) / 2, np.inf)) for i in ends]


def _missing_kind(column: np.ndarray, params: LGBMParams) -> str:
	if not params.use_missing:
		return NONE
	if params.zero_as_missing:
		return ZERO_MISSING

	return NAN if np.isnan(column).any() else NONE


def _in_bin_order(counts: np.ndarray, kind: str, uppers: np.ndarray) -> np.ndarray:
	"""Counts of the bins in their own order, with the missing values in the bin of 0 or last."""
	if kind != ZERO_MISSING:
		return counts

	in_order = counts[:-1].copy()
	in_order[int(np.searchsorted(uppers, 0.0))] += counts[-1]

	return in_order
