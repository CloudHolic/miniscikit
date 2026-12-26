"""Random orders of the rows of the training."""

import numpy as np

from minisk._ranking.groups import Groups
from minisk.extra.catboost._parameters import CatBoostParams

N_STRUCTURE_ORDERS = 3
MAX_BLOCK = 256


def row_orders(
	n_rows: int, groups: Groups | None, params: CatBoostParams, rng: np.random.Generator
) -> tuple[list[np.ndarray], np.ndarray]:
	"""Orders by which the structures of the trees are chosen, and one that gives the leaves."""
	if params.has_time:
		# The rows of a group that pairs connect need not be neighbors.
		given = np.arange(n_rows) if groups is None else np.argsort(groups.codes, kind="stable")
		return [given], given

	if groups is not None:
		orders = [_shuffled_groups(groups, rng) for _ in range(N_STRUCTURE_ORDERS)]
		return orders, _shuffled_groups(groups, rng)

	size = params.fold_permutation_block or min(MAX_BLOCK, n_rows // 1000 + 1)
	base = rng.permutation(n_rows)
	others = [_shuffled_blocks(base, size, rng) for _ in range(N_STRUCTURE_ORDERS - 1)]

	return [base, *others], _shuffled_blocks(base, size, rng)


def _shuffled_blocks(order: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
	"""The ``order`` cut into blocks of ``size`` rows, the last of which may be shorter."""
	blocks = rng.permutation(-(-len(order) // size))
	places = (blocks[:, np.newaxis] * size + np.arange(size)).ravel()

	return order[places[places < len(order)]]


def _shuffled_groups(groups: Groups, rng: np.random.Generator) -> np.ndarray:
	"""Rows of one random group after another, themselves in a random order."""
	places = rng.permutation(len(groups))

	return np.lexsort((rng.random(len(groups.codes)), places[groups.codes]))
