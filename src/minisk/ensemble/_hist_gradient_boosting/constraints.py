"""Reading of the interaction constraints."""

from collections.abc import Iterable
from itertools import combinations
from typing import Literal

from minisk._core.inputs import as_integer
from minisk._core.parameters import check_choice

type Interactions = Literal["pairwise", "no_interactions"] | Iterable[Iterable[int]] | None


def interaction_sets(interaction_cst: Interactions, n_features: int) -> list[frozenset[int]] | None:
	"""Sets of features that may share a path, the features in no given set forming another."""
	if interaction_cst is None:
		return None

	if isinstance(interaction_cst, str):
		check_choice("interaction_cst", interaction_cst, ("pairwise", "no_interactions"))
		size = 2 if interaction_cst == "pairwise" else 1
		sets = [frozenset(features) for features in combinations(range(n_features), size)]
	elif isinstance(interaction_cst, Iterable):
		sets = [_as_features(features, n_features) for features in interaction_cst]
	else:
		raise ValueError(f"interaction_cst must hold sets of features, got {interaction_cst!r}")

	rest = frozenset(range(n_features)).difference(*sets)

	return [*sets, rest] if rest else sets


def _as_features(features: object, n_features: int) -> frozenset[int]:
	if isinstance(features, str) or not isinstance(features, Iterable):
		raise ValueError(f"interaction_cst must hold sets of features, got {features!r}")

	return frozenset(
		as_integer("A feature in interaction_cst", feature, low=0, high=n_features - 1)
		for feature in features
	)
