"""Reading of the monotone and interaction constraints."""

import json
from collections.abc import Sequence

import numpy as np

type MonotoneConstraints = str | Sequence[int] | None
type InteractionConstraints = str | Sequence[Sequence[int]] | None


def monotone_directions(constraints: MonotoneConstraints, n_features: int) -> np.ndarray:
	"""Direction of each feature, 1 for increasing, -1 for decreasing and 0 for none."""
	if constraints is None:
		return np.zeros(n_features, dtype=np.intp)
	if isinstance(constraints, dict):
		raise ValueError("Constrained features are not a subset of training data feature names")

	if isinstance(constraints, str):
		text = constraints.strip()
		if not (text.startswith("(") and text.endswith(")")):
			raise ValueError(f'monotone_constraints must look like "(1,0,-1)", got {constraints!r}')
		parts = [part.strip() for part in text[1:-1].split(",") if part.strip()]
		values = [_integer(part, constraints) for part in parts]
	elif isinstance(constraints, tuple | list):
		values = [_integer(value, constraints) for value in constraints]
	else:
		raise ValueError(
			f"monotone_constraints must be a tuple, list or string, got {constraints!r}"
		)

	if len(values) > n_features:
		raise ValueError(
			"size of monotone constraint should be less or equal to the number of features"
		)

	directions = np.zeros(n_features, dtype=np.intp)
	directions[: len(values)] = np.sign(values)

	return directions


def interaction_groups(
	constraints: InteractionConstraints, n_features: int
) -> list[frozenset[int]] | None:
	"""Groups of features allowed to share a path, each feature in none forming its own."""
	if constraints is None:
		return None

	if isinstance(constraints, str):
		try:
			groups = json.loads(constraints)
		except json.JSONDecodeError:
			raise ValueError(
				f'interaction_constraints must look like "[[0, 1], [2]]", got {constraints!r}'
			) from None
	else:
		groups = constraints

	valid = isinstance(groups, list | tuple) and all(
		isinstance(group, list | tuple)
		and all(
			isinstance(f, int) and not isinstance(f, bool) and 0 <= f < n_features for f in group
		)
		for group in groups
	)
	if not valid:
		raise ValueError(
			f"interaction_constraints must list groups of feature indices below {n_features}, "
			f"got {constraints!r}"
		)

	found = [frozenset(int(f) for f in group) for group in groups]
	covered = set().union(*found)

	return found + [frozenset([f]) for f in range(n_features) if f not in covered]


def _integer(value: object, constraints: object) -> int:
	try:
		number = int(value) if isinstance(value, str) else value
	except ValueError:
		number = None
	if isinstance(number, bool) or not isinstance(number, int | np.integer):
		raise ValueError(f"monotone_constraints must hold integers, got {constraints!r}")

	return int(number)
