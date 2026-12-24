"""Samples that are kept out of the training to evaluate the model."""

from math import ceil

import numpy as np

from minisk.extra.catboost._parameters import HoldOut


def held_rows(held: HoldOut, n_rows: int, classes: np.ndarray | None) -> np.ndarray:
	"""Whether each row is taken for evaluation, in the same proportion from every class."""
	order = np.arange(n_rows)
	if not held.has_time:
		order = np.random.default_rng(held.random_seed).permutation(n_rows)

	chosen = np.zeros(n_rows, dtype=bool)
	codes = np.zeros(n_rows) if classes is None else classes
	for code in np.unique(codes):
		rows = order[codes[order] == code]
		# A class must not vanish from the training.
		n_held = min(ceil(held.fraction * len(rows)), len(rows) - 1)
		chosen[rows[len(rows) - n_held :]] = True

	return chosen
