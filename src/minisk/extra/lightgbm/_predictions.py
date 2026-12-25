"""Raw scores, leaves and contributions that the trees of some rounds give to samples."""

import numpy as np

from minisk._boosting.ensemble import TreeEnsemble
from minisk._trees.shap import tree_contributions
from minisk.extra.lightgbm._parameters import PredictionOptions


def raw_predictions(
	ensemble: TreeEnsemble,
	samples: np.ndarray,
	rounds: tuple[int, int],
	*,
	averaged: bool,
	early_stop: PredictionOptions | None,
) -> np.ndarray:
	"""Raw scores, each sample taking no more trees once its margin is large enough."""
	start, stop = rounds
	step = max(stop - start, 1) if early_stop is None else early_stop.frequency
	raw = np.zeros((len(samples), len(ensemble.base)))
	totals, active = raw.copy(), np.arange(len(samples))

	for first in range(start, stop, step):
		last = min(first + step, stop)
		totals[active] += ensemble.raw(samples[active], first, last)
		raw[active] = totals[active] / (last - start) if averaged else totals[active]
		if early_stop is not None:
			active = active[_margins(raw[active]) <= early_stop.margin]
			if not len(active):
				break

	return raw


def leaf_numbers(
	ensemble: TreeEnsemble,
	leaf_tables: list[np.ndarray],
	samples: np.ndarray,
	rounds: tuple[int, int],
) -> np.ndarray:
	"""Number of the leaf that each sample reaches in each tree, as int32."""
	first, last = (ensemble.round_starts[bound] for bound in rounds)
	nodes = ensemble.apply(samples, rounds[1])[:, first:]
	leaves = [table[column] for table, column in zip(leaf_tables[first:last], nodes.T, strict=True)]
	found = np.column_stack(leaves) if leaves else np.zeros((len(samples), 0))

	return found.astype(np.int32)


def contributions(
	ensemble: TreeEnsemble, samples: np.ndarray, rounds: tuple[int, int], *, averaged: bool
) -> np.ndarray:
	"""Contributions of the features and their base, one block of columns per output."""
	n_samples, n_features = samples.shape
	found = np.zeros((n_samples, len(ensemble.base), n_features + 1))
	players = np.arange(n_features)
	start, stop = rounds
	for index in range(ensemble.round_starts[start], ensemble.round_starts[stop]):
		tree, output = ensemble.trees[index], ensemble.outputs[index]
		added = tree_contributions(
			tree, samples, np.asarray(tree.n_node_samples), players, n_features
		)
		found[:, output] += ensemble.weights[index] * added[:, 0]
	if averaged and stop > start:
		found /= stop - start

	return found.reshape(n_samples, -1)


def _margins(raw: np.ndarray) -> np.ndarray:
	"""Distance of each sample from the other classes, in raw scores."""
	if raw.shape[1] == 1:
		return 2 * np.abs(raw[:, 0])

	top = np.sort(raw, axis=1)[:, -2:]

	return top[:, 1] - top[:, 0]
