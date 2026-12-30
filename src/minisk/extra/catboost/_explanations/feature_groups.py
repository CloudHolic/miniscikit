"""Groups of features that act as one in explanations, and the share of each feature."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from minisk.extra.catboost._columns.column import Column


@dataclass(frozen=True)
class FeatureGroups:
	"""Sets of features to which columns belong, each of which acts as one player."""

	# Number of the set of each column.
	of_column: np.ndarray
	# Part of what a set does that each feature gets, one row for each set.
	shares: np.ndarray


def feature_groups(columns: list[Column], n_features: int) -> FeatureGroups:
	"""Sets of features that own the ``columns``."""
	numbers = {owners: i for i, owners in enumerate(dict.fromkeys(c.owners for c in columns))}

	return FeatureGroups(
		np.array([numbers[column.owners] for column in columns], dtype=np.int64),
		equal_shares(numbers, n_features),
	)


def equal_shares(parts: Iterable[tuple[int, ...]], n_features: int) -> np.ndarray:
	"""Part of each feature in each of the ``parts``, whose members count alike."""
	rows = [np.bincount(members, minlength=n_features) / len(members) for members in parts]

	return np.array(rows).reshape(-1, n_features)
