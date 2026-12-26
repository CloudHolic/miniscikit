"""Samples that are kept out of the training to evaluate the model."""

from math import ceil, floor

import numpy as np

from minisk._ranking.groups import Groups
from minisk.extra.catboost._parameters import HoldOut
from minisk.extra.catboost._target_rows import TargetRows


def held_rows(held: HoldOut, targets: TargetRows, classes: np.ndarray | None) -> np.ndarray:
	"""Whether each row is taken for evaluation, by whole groups or alike from every class."""
	if targets.groups is not None:
		return _held_groups(held, targets.groups)[targets.groups.codes]

	n_rows = len(targets)
	order = _order(held, n_rows)

	chosen = np.zeros(n_rows, dtype=bool)
	codes = np.zeros(n_rows) if classes is None else classes
	for code in np.unique(codes):
		rows = order[codes[order] == code]
		# A class must not vanish from the training.
		n_held = min(ceil(held.fraction * len(rows)), len(rows) - 1)
		chosen[rows[len(rows) - n_held :]] = True

	return chosen


def _held_groups(held: HoldOut, groups: Groups) -> np.ndarray:
	"""Whether each group is taken for evaluation, which leaves enough rows for the training."""
	n_groups = len(groups)
	if n_groups < 2:
		raise ValueError("eval_fraction needs at least 2 groups")

	order = _order(held, n_groups)
	n_rows = floor((1 - held.fraction) * len(groups.codes))
	n_kept = int(np.searchsorted(np.cumsum(groups.sizes[order]), n_rows)) + 1
	chosen = np.zeros(n_groups, dtype=bool)
	chosen[order[min(n_kept, n_groups - 1) :]] = True

	return chosen


def _order(held: HoldOut, size: int) -> np.ndarray:
	"""Order in which the last ones are taken for evaluation."""
	if held.has_time:
		return np.arange(size)

	return np.random.default_rng(held.random_seed).permutation(size)
