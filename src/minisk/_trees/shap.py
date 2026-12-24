"""Exact Shapley values of the features in the predictions of a tree."""

from dataclasses import dataclass

import numpy as np

from minisk._trees.structure import Tree, goes_left


@dataclass(frozen=True)
class _Path:
	"""Features split on above a node, the shares that follow each, and the subset weights."""

	features: list[int]
	zeros: list[float]
	ones: np.ndarray
	weights: np.ndarray


def tree_contributions(
	tree: Tree, X: np.ndarray, covers: np.ndarray, n_features: int
) -> np.ndarray:
	"""Contribution of each feature to the prediction of each sample, and last their base."""
	values = tree.value[:, 0, 0]
	contributions = np.zeros((len(X), n_features + 1))
	contributions[:, -1] = _expected(tree, values, covers, 0)

	empty = _Path([], [], np.zeros((0, len(X))), np.zeros((0, len(X))))
	_recurse(tree, X, covers, values, 0, empty, 1.0, np.ones(len(X)), -1, contributions)

	return contributions


def _expected(tree: Tree, values: np.ndarray, covers: np.ndarray, node: int) -> float:
	"""Mean of the leaf values under ``node`` weighted by their covers."""
	left, right = int(tree.children_left[node]), int(tree.children_right[node])
	if left == -1:
		return float(values[node])

	total = covers[left] * _expected(tree, values, covers, left)
	total += covers[right] * _expected(tree, values, covers, right)

	return float(total / covers[node])


def _recurse(
	tree: Tree,
	X: np.ndarray,
	covers: np.ndarray,
	values: np.ndarray,
	node: int,
	path: _Path,
	zero: float,
	one: np.ndarray,
	feature: int,
	contributions: np.ndarray,
) -> None:
	path = _extend(path, zero, one, feature)
	left, right = int(tree.children_left[node]), int(tree.children_right[node])

	if left == -1:
		for index in range(1, len(path.features)):
			weight = _unwound_sum(path, index)
			change = path.ones[index] - path.zeros[index]
			contributions[:, path.features[index]] += weight * change * values[node]
		return

	split = int(tree.feature[node])
	goes = goes_left(tree, X[:, split], np.full(len(X), node))
	incoming_zero, incoming_one = 1.0, np.ones(len(X))

	# A feature met again is taken out of the path and put back with both splits combined.
	if split in path.features:
		index = path.features.index(split)
		incoming_zero, incoming_one = path.zeros[index], path.ones[index]
		path = _unwind(path, index)

	for child, follows in ((left, goes), (right, ~goes)):
		share = incoming_zero * covers[child] / covers[node]
		_recurse(
			tree,
			X,
			covers,
			values,
			child,
			path,
			share,
			incoming_one * follows,
			split,
			contributions,
		)


def _extend(path: _Path, zero: float, one: np.ndarray, feature: int) -> _Path:
	depth = len(path.features)
	start = np.full((1, one.shape[0]), 1.0 if depth == 0 else 0.0)
	weights = np.vstack([path.weights, start])

	for i in range(depth - 1, -1, -1):
		weights[i + 1] += one * weights[i] * (i + 1) / (depth + 1)
		weights[i] = zero * weights[i] * (depth - i) / (depth + 1)

	return _Path(
		[*path.features, feature], [*path.zeros, zero], np.vstack([path.ones, one]), weights
	)


def _unwind(path: _Path, index: int) -> _Path:
	depth = len(path.features) - 1
	one, zero = path.ones[index], path.zeros[index]
	hot = one != 0
	divisor = np.where(hot, one, 1.0)
	weights = path.weights.copy()
	portion = weights[depth].copy()

	for i in range(depth - 1, -1, -1):
		kept = weights[i].copy()
		weights[i] = np.where(
			hot,
			portion * (depth + 1) / ((i + 1) * divisor),
			weights[i] * (depth + 1) / (zero * (depth - i)),
		)
		portion = kept - weights[i] * zero * (depth - i) / (depth + 1)

	others = [i for i in range(depth + 1) if i != index]

	return _Path(
		[path.features[i] for i in others],
		[path.zeros[i] for i in others],
		path.ones[others],
		weights[:depth],
	)


def _unwound_sum(path: _Path, index: int) -> np.ndarray:
	"""Total weight of the subsets of the path without the feature at ``index``."""
	depth = len(path.features) - 1
	one, zero = path.ones[index], path.zeros[index]
	hot = one != 0
	divisor = np.where(hot, one, 1.0)
	portion = path.weights[depth]
	hot_total, cold_total = np.zeros_like(one), np.zeros_like(one)

	for i in range(depth - 1, -1, -1):
		part = portion / ((i + 1) * divisor)
		hot_total += part
		portion = path.weights[i] - part * zero * (depth - i)
		cold_total += path.weights[i] / (zero * (depth - i))

	return np.where(hot, hot_total, cold_total) * (depth + 1)
