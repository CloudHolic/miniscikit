"""Combinations of categorical features, and the numbers of the categories that they make."""

import numpy as np

from minisk.extra.catboost._columns.column import Column, Condition, CtrColumn, Projection
from minisk.extra.catboost._data import Samples


def combinations(
	path: list[tuple[Column, float]], categorical: list[int], max_complexity: int
) -> list[Projection]:
	"""Projections with one more of the ``categorical`` features than the ``path`` asked of."""
	asked = {
		Condition(column, threshold)
		for column, threshold in path
		if not isinstance(column, CtrColumn)
	}
	bases = [Projection((), tuple(sorted(asked, key=repr)))] if asked else []
	bases += [column.projection for column, _ in path if isinstance(column, CtrColumn)]
	found = [
		Projection(tuple(sorted((*base.categories, feature))), base.conditions)
		for base in bases
		for feature in categorical
		if feature not in base.categories
	]

	# All the conditions together count as one feature.
	return [
		projection
		for projection in dict.fromkeys(found)
		if len(projection.categories) + bool(projection.conditions) <= max_complexity
	]


class Categories:
	"""Categories that a projection makes of some samples, numbered from 0."""

	def __init__(self, projection: Projection, samples: Samples, limit: int | None) -> None:
		self.projection = projection
		self._texts = [np.unique(samples.categories[feature]) for feature in projection.categories]
		self._joined: list[np.ndarray] = []
		numbers, *others = self._parts(samples)
		for part, size in zip(others, self._sizes()[1:], strict=True):
			joint = numbers * size + part
			known, numbers = np.unique(joint, return_inverse=True)
			self._joined.append(known)
		self._merged = _merged(numbers, limit)
		self.numbers = self._merged[numbers]

	def of(self, samples: Samples) -> np.ndarray:
		"""Number of the category of each of other ``samples``, -1 for a new one."""
		numbers, *others = self._parts(samples)
		for part, size, known in zip(others, self._sizes()[1:], self._joined, strict=True):
			joint = np.where((numbers < 0) | (part < 0), -1, numbers * size + part)
			numbers = _places(joint, known)

		return np.append(self._merged, -1)[numbers]

	def _parts(self, samples: Samples) -> list[np.ndarray]:
		texts = [
			_places(samples.categories[feature], known)
			for feature, known in zip(self.projection.categories, self._texts, strict=True)
		]
		conditions = [condition.holds(samples) for condition in self.projection.conditions]

		return texts + [held.astype(np.int64) for held in conditions]

	def _sizes(self) -> list[int]:
		return [len(known) for known in self._texts] + [2] * len(self.projection.conditions)


def _merged(numbers: np.ndarray, limit: int | None) -> np.ndarray:
	"""New number of each category, where the rarest ones share the last of the ``limit``."""
	_, first, counts = np.unique(numbers, return_index=True, return_counts=True)
	if limit is None or len(counts) <= limit:
		return np.arange(len(counts))

	ranks = np.empty(len(counts), dtype=np.int64)
	ranks[np.lexsort((first, -counts))] = np.arange(len(counts))

	return np.minimum(ranks, limit - 1)


def _places(values: np.ndarray, known: np.ndarray) -> np.ndarray:
	"""Place of each value among the sorted ``known`` ones, or -1."""
	places = np.minimum(np.searchsorted(known, values), len(known) - 1)

	return np.where(known[places] == values, places, -1)
