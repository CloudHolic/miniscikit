"""Exact Shapley values of the features, or of groups of them, in the predictions of a tree."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from minisk._trees.structure import Tree, goes_left


@dataclass(frozen=True)
class _Path:
	"""Players met above a node, the shares that follow each, and the weights of the subsets."""

	players: list[int]
	zeros: list[float]
	ones: np.ndarray
	weights: np.ndarray


def tree_contributions(
	tree: Tree, x: np.ndarray, covers: np.ndarray, players: np.ndarray, n_players: int
) -> np.ndarray:
	"""Contribution of each player to each output of each sample, and last their base."""
	values = tree.value[:, :, 0]
	contributions = np.zeros((len(x), values.shape[1], n_players + 1))
	contributions[:, :, -1] = expected_values(tree, covers)[0]

	for leaf, path in _paths(tree, x, covers, players):
		for index in range(1, len(path.players)):
			weight = _unwound_sum(path, index) * (path.ones[index] - path.zeros[index])
			contributions[:, :, path.players[index]] += weight[:, np.newaxis] * values[leaf]

	return contributions


def tree_interactions(
	tree: Tree, x: np.ndarray, covers: np.ndarray, players: np.ndarray, n_players: int
) -> np.ndarray:
	"""Half of the interaction of each two players in each output of each sample."""
	values = tree.value[:, :, 0]
	interactions = np.zeros((len(x), values.shape[1], n_players, n_players))

	for leaf, path in _paths(tree, x, covers, players):
		for index in range(2, len(path.players)):
			rest, player = _unwind(path, index), path.players[index]
			effect = (path.ones[index] - path.zeros[index]) / 2
			for other in range(1, index):
				weight = effect * _unwound_sum(rest, other) * (rest.ones[other] - rest.zeros[other])
				added = weight[:, np.newaxis] * values[leaf]
				interactions[:, :, player, rest.players[other]] += added
				interactions[:, :, rest.players[other], player] += added

	return interactions


def expected_values(tree: Tree, covers: np.ndarray) -> np.ndarray:
	"""Mean of the values of the leaves under each node, weighted by their covers."""
	means = tree.value[:, :, 0].copy()
	stack, splits = [0], []
	while stack:
		node = stack.pop()
		if tree.children_left[node] != -1:
			splits.append(node)
			stack += [int(tree.children_left[node]), int(tree.children_right[node])]

	for node in reversed(splits):
		children = (int(tree.children_left[node]), int(tree.children_right[node]))
		means[node] = sum(_share(covers, child, node) * means[child] for child in children)

	return means


def _share(covers: np.ndarray, child: int, node: int) -> float:
	"""Share of the cover of ``node`` in ``child``, even where nothing covers them."""
	return float(covers[child] / covers[node]) if covers[node] > 0 else 0.5


def _paths(
	tree: Tree, x: np.ndarray, covers: np.ndarray, players: np.ndarray
) -> Iterator[tuple[int, _Path]]:
	"""Leaves that a sample or any cover reaches, each with the path to it."""
	start = _Path([], [], np.zeros((0, len(x))), np.zeros((0, len(x))))

	return _paths_below(tree, x, covers, players, 0, _extend(start, 1.0, np.ones(len(x)), -1))


def _paths_below(
	tree: Tree, x: np.ndarray, covers: np.ndarray, players: np.ndarray, node: int, path: _Path
) -> Iterator[tuple[int, _Path]]:
	left, right = int(tree.children_left[node]), int(tree.children_right[node])
	if left == -1:
		yield node, path
		return

	split = int(tree.feature[node])
	goes = goes_left(tree, x[:, split], np.full(len(x), node))
	player = int(players[split])
	incoming_zero, incoming_one = 1.0, np.ones(len(x))

	# A player met again is taken out of the path and put back with both splits combined.
	if player in path.players:
		index = path.players.index(player)
		incoming_zero, incoming_one = path.zeros[index], path.ones[index]
		path = _unwind(path, index)

	for child, follows in ((left, goes), (right, ~goes)):
		share = incoming_zero * _share(covers, child, node)
		reached = incoming_one * follows
		if share > 0 or reached.any():
			below = _extend(path, share, reached, player)
			yield from _paths_below(tree, x, covers, players, child, below)


def _extend(path: _Path, zero: float, one: np.ndarray, player: int) -> _Path:
	depth = len(path.players)
	start = np.full((1, one.shape[0]), 1.0 if depth == 0 else 0.0)
	weights = np.vstack([path.weights, start])

	for i in range(depth - 1, -1, -1):
		weights[i + 1] += one * weights[i] * (i + 1) / (depth + 1)
		weights[i] = zero * weights[i] * (depth - i) / (depth + 1)

	return _Path([*path.players, player], [*path.zeros, zero], np.vstack([path.ones, one]), weights)


def _unwind(path: _Path, index: int) -> _Path:
	depth = len(path.players) - 1
	one, zero = path.ones[index], path.zeros[index]
	hot = one != 0
	divisor = np.where(hot, one, 1.0)
	# Nothing comes through a player that lets through neither the sample nor any cover.
	cold = zero if zero > 0 else 1.0
	weights = path.weights.copy()
	portion = weights[depth].copy()

	for i in range(depth - 1, -1, -1):
		kept = weights[i].copy()
		weights[i] = np.where(
			hot,
			portion * (depth + 1) / ((i + 1) * divisor),
			weights[i] * (depth + 1) / (cold * (depth - i)),
		)
		portion = kept - weights[i] * zero * (depth - i) / (depth + 1)

	others = [i for i in range(depth + 1) if i != index]

	return _Path(
		[path.players[i] for i in others],
		[path.zeros[i] for i in others],
		path.ones[others],
		weights[:depth],
	)


def _unwound_sum(path: _Path, index: int) -> np.ndarray:
	"""Total weight of the subsets of the path without the player at ``index``."""
	depth = len(path.players) - 1
	one, zero = path.ones[index], path.zeros[index]
	hot = one != 0
	divisor = np.where(hot, one, 1.0)
	# Nothing comes through a player that lets through neither the sample nor any cover.
	cold = zero if zero > 0 else 1.0
	portion = path.weights[depth]
	hot_total, cold_total = np.zeros_like(one), np.zeros_like(one)

	for i in range(depth - 1, -1, -1):
		part = portion / ((i + 1) * divisor)
		hot_total += part
		portion = path.weights[i] - part * zero * (depth - i)
		cold_total += path.weights[i] / (cold * (depth - i))

	return np.where(hot, hot_total, cold_total) * (depth + 1)
