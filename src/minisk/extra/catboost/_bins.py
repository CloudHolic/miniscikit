"""Borders of the numerical features, and the bins between them."""

import numpy as np

from minisk.extra.catboost._borders import select_borders
from minisk.extra.catboost._data import Samples
from minisk.extra.catboost._settings.feature_settings import BorderRule

BORDER_SAMPLE = 200000
LARGEST = np.finfo(np.float32).max


class Bins:
	"""Borders of each numerical feature, and the side on which its missing values are."""

	def __init__(
		self,
		samples: Samples,
		rules: list[BorderRule],
		ignored: np.ndarray,
		rng: np.random.Generator,
	) -> None:
		skipped = ignored | samples.categorical
		self.forbids_nan = np.array([rule.nan_mode == "Forbidden" for rule in rules]) & ~skipped
		self.nan_is_largest = np.array([rule.nan_mode == "Max" for rule in rules])
		self.check(samples)

		numbers = samples.numbers
		if len(numbers) > BORDER_SAMPLE:
			numbers = numbers[rng.choice(len(numbers), BORDER_SAMPLE, replace=False)]
		self.borders = [
			np.zeros(0, dtype=np.float32) if skip else _borders_of(values, rule, feature)
			for feature, (values, rule, skip) in enumerate(
				zip(numbers.T, rules, skipped, strict=True)
			)
		]

	def check(self, samples: Samples) -> None:
		"""Raise an error if a feature holds NaN where its ``nan_mode`` forbids them."""
		if np.isnan(samples.numbers[:, self.forbids_nan]).any():
			raise ValueError(
				"There are nan factors and nan values for float features are not allowed. "
				"Set nan_mode != Forbidden."
			)

	def codes(self, samples: Samples) -> np.ndarray:
		"""Number of borders below each value, one column per feature."""
		found = np.empty(samples.numbers.shape, dtype=np.int32)
		for feature, borders in enumerate(self.borders):
			values = samples.numbers[:, feature]
			found[:, feature] = np.searchsorted(borders, values)
			nan_bin = len(borders) if self.nan_is_largest[feature] else 0
			found[np.isnan(values), feature] = nan_bin

		return found


def _borders_of(values: np.ndarray, rule: BorderRule, feature: int) -> np.ndarray:
	missing = np.isnan(values)
	present = values[~missing]
	if rule.kind == "Uniform" and np.isinf(present).any():
		raise ValueError(f"Uniform borders need finite values, but feature {feature} has infinity")
	if not missing.any():
		return select_borders(present, rule.count, rule.kind)

	# One more border tells the missing values apart from all others.
	apart = LARGEST if rule.nan_mode == "Max" else -LARGEST
	borders = select_borders(present, rule.count - 1, rule.kind) if rule.count > 1 else []

	return np.unique(np.append(borders, apart).astype(np.float32))
