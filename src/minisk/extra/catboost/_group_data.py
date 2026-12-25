"""Checks and conversions of the groups in which samples are ranked, and of their weights."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from minisk._ranking.groups import Groups
from minisk.extra.catboost._data import as_weights


@dataclass(frozen=True)
class GroupArguments:
	"""What ``fit`` was given about the groups of the samples."""

	group_id: ArrayLike | None = None
	group_weight: ArrayLike | None = None
	eval_group_id: ArrayLike | None = None


def as_groups(name: str, group_id: ArrayLike | None, n_samples: int) -> Groups | None:
	"""Groups of the samples, each of which must be a run of rows, or None if there are none."""
	if group_id is None:
		return None

	# Mixed identifiers of a list keep their own types only as objects.
	values = group_id if isinstance(group_id, np.ndarray) else np.asarray(group_id, dtype=object)
	if values.ndim != 1:
		raise ValueError(f"{name} must be 1 dimensional, got an array of shape {values.shape}")
	if len(values) != n_samples:
		raise ValueError(
			f"Length of {name}={len(values)} and length of data={n_samples} are different."
		)

	texts = np.array([_as_text(name, i, value) for i, value in enumerate(values.tolist())])
	codes = np.cumsum(np.concatenate([[False], texts[1:] != texts[:-1]]))[:n_samples]
	if len(np.unique(texts)) <= codes.max(initial=-1):
		raise ValueError(f"{name} must keep the samples of each group next to each other")

	return Groups(codes)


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


def _as_text(name: str, position: int, value: object) -> str:
	if isinstance(value, bytes):
		return value.decode()
	if not isinstance(value, str | int | np.integer | np.bool_):
		raise ValueError(
			f"{name}[{position}] = {value!r} is unsuitable (should be string or integral type)"
		)

	return str(value)
