"""Checks and conversions of the groups in which samples are ranked, and of their pairs."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from minisk._ranking.groups import Groups
from minisk._ranking.pairs import WeightedPairs
from minisk.extra.catboost._data import as_weights
from minisk.extra.catboost._target_rows import GroupData


@dataclass(frozen=True)
class GroupArguments:
	"""What ``fit`` was given about the groups of the samples."""

	group_id: ArrayLike | None = None
	group_weight: ArrayLike | None = None
	eval_group_id: ArrayLike | None = None
	pairs: ArrayLike | None = None
	pairs_weight: ArrayLike | None = None
	subgroup_id: ArrayLike | None = None


def group_data(given: GroupArguments, n_samples: int) -> GroupData:
	"""Groups of the samples, which are those that the pairs connect if only these are given."""
	groups = as_groups("group_id", given.group_id, n_samples)
	pairs = as_pairs(given.pairs, given.pairs_weight, n_samples)
	weights = as_group_weights(given.group_weight, groups)
	if pairs is not None and groups is None:
		groups = _linked_groups(pairs, n_samples)
	elif pairs is not None and groups is not None:
		apart = np.flatnonzero(groups.codes[pairs.winners] != groups.codes[pairs.losers])
		if len(apart):
			raise ValueError(f"The samples of pairs[{apart[0]}] are in different groups")

	return GroupData(groups, pairs, weights, as_subgroups(given.subgroup_id, groups))


def as_groups(name: str, group_id: ArrayLike | None, n_samples: int) -> Groups | None:
	"""Groups of the samples, each of which must be a run of rows, or None if there are none."""
	if group_id is None:
		return None

	texts = _as_texts(name, group_id, n_samples)
	codes = np.cumsum(np.concatenate([[False], texts[1:] != texts[:-1]]))[:n_samples]
	if len(np.unique(texts)) <= codes.max(initial=-1):
		raise ValueError(f"{name} must keep the samples of each group next to each other")

	return Groups(codes)


def as_subgroups(subgroup_id: ArrayLike | None, groups: Groups | None) -> np.ndarray | None:
	"""Number of the subgroup of each sample, or None if there are none."""
	if subgroup_id is None:
		return None
	if groups is None:
		raise ValueError("You should provide group_id when providing subgroup_id.")

	texts = _as_texts("subgroup_id", subgroup_id, len(groups.codes))

	return np.unique(texts, return_inverse=True)[1]


def as_group_weights(group_weight: ArrayLike | None, groups: Groups | None) -> np.ndarray | None:
	"""Weight of the group of each sample, or None if there are none."""
	if group_weight is None:
		return None
	if groups is None:
		raise ValueError("You should provide group_id when providing group_weight.")

	weights = as_weights(group_weight, len(groups.codes), "group_weight")
	if weights is not None and groups.varying(weights).any():
		raise ValueError("group_weight must be the same for all the samples of a group")

	return weights


def as_pairs(
	pairs: ArrayLike | None, pairs_weight: ArrayLike | None, n_samples: int
) -> WeightedPairs | None:
	"""Pairs of the sample that wins and the one that loses, or None if there are none."""
	if pairs is None:
		if pairs_weight is not None:
			raise ValueError("You should provide pairs when providing pairs_weight.")
		return None

	rows = np.asarray(pairs)
	if not rows.size:
		raise ValueError("pairs must not be empty")
	if rows.ndim != 2 or rows.shape[1] != 2 or rows.dtype.kind not in "iu":
		raise ValueError(
			f"pairs must hold two integers for each pair, got {rows.dtype} in an array of shape "
			f"{rows.shape}"
		)
	if (rows < 0).any() or (rows >= n_samples).any():
		raise ValueError(f"pairs must hold indices of samples in [0, {n_samples})")

	winners, losers = rows.astype(np.intp).T
	if (winners == losers).any():
		raise ValueError("pairs must not hold a sample with itself")
	weights = as_weights(pairs_weight, len(rows), "pairs_weight")

	return WeightedPairs(winners, losers, np.ones(len(rows)) if weights is None else weights)


def eval_group_ids(
	given: ArrayLike | None, *, several: bool, n_sets: int
) -> list[ArrayLike | None]:
	"""Identifiers of the groups of each evaluation set, where ``several`` sets are in a list."""
	if given is None:
		return [None] * n_sets
	if not several:
		if not n_sets:
			raise ValueError("eval_group_id needs eval_set")
		return [given]
	if not isinstance(given, list) or len(given) != n_sets:
		raise ValueError(f"eval_group_id must be a list with an item for each of the {n_sets} sets")

	return [*given]


def _linked_groups(pairs: WeightedPairs, n_samples: int) -> Groups:
	"""Groups of the samples that a chain of ``pairs`` connects, some with a single sample."""
	lowest = np.arange(n_samples)
	while True:
		links = np.minimum(lowest[pairs.winners], lowest[pairs.losers])
		found = lowest.copy()
		for rows in (pairs.winners, pairs.losers):
			np.minimum.at(found, rows, links)
			np.minimum.at(found, lowest[rows], links)
		found = found[found]
		if (found == lowest).all():
			return Groups(np.unique(lowest, return_inverse=True)[1])
		lowest = found


def _as_texts(name: str, identifiers: ArrayLike, n_samples: int) -> np.ndarray:
	"""Text of the identifier of each sample."""
	# Mixed identifiers of a list keep their own types only as objects.
	values = (
		identifiers
		if isinstance(identifiers, np.ndarray)
		else np.asarray(identifiers, dtype=object)
	)
	if values.ndim != 1:
		raise ValueError(f"{name} must be 1 dimensional, got an array of shape {values.shape}")
	if len(values) != n_samples:
		raise ValueError(
			f"Length of {name}={len(values)} and length of data={n_samples} are different."
		)

	return np.array([_as_text(name, i, value) for i, value in enumerate(values.tolist())])


def _as_text(name: str, position: int, value: object) -> str:
	if isinstance(value, bytes):
		return value.decode()
	if not isinstance(value, str | int | np.integer | np.bool_):
		raise ValueError(
			f"{name}[{position}] = {value!r} is unsuitable (should be string or integral type)"
		)

	return str(value)
