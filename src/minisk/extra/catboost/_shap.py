"""Shapley values of the features in the predictions of a model."""

from collections.abc import Callable
from enum import Enum
from itertools import combinations
from math import factorial

import numpy as np

from minisk._trees.shap import expected_values, tree_contributions, tree_interactions
from minisk._trees.structure import Tree, goes_left
from minisk.extra.catboost._data import Samples
from minisk.extra.catboost._feature_groups import FeatureGroups
from minisk.extra.catboost._model_trees import asked_columns
from minisk.extra.catboost._trained_model import TrainedModel

# Reference samples that are compared with all the explained ones at a time.
CHUNK = 64


class EShapCalcType(Enum):
	"""Ways to compute Shapley values."""

	Regular = "Regular"
	Approximate = "Approximate"
	Exact = "Exact"


def by_feature(contributions: np.ndarray, groups: FeatureGroups) -> np.ndarray:
	"""Contributions of the features from those of the ``groups``, with the base last in both."""
	return np.concatenate([contributions[..., :-1] @ groups.shares, contributions[..., -1:]], -1)


def group_contributions(
	model: TrainedModel,
	samples: Samples,
	groups: FeatureGroups,
	kind: EShapCalcType = EShapCalcType.Regular,
) -> np.ndarray:
	"""Contribution of each group to each raw score of each sample, and last their base."""
	if kind is EShapCalcType.Exact:
		return _over_leaves(model, samples, groups, model.leaf_weights())

	explain = tree_contributions if kind is EShapCalcType.Regular else _tree_steps
	matrix, n_groups = model.matrix(samples), len(groups.shares)
	found = _bases(model, len(samples), n_groups)
	for tree in model.ensemble.trees:
		found += model.scale * explain(tree, matrix, _covers(tree), groups.of_column, n_groups)

	return found


def feature_interactions(
	model: TrainedModel, samples: Samples, groups: FeatureGroups
) -> np.ndarray:
	"""Interactions of the features, with their own effects on the diagonal and the base last."""
	n_groups, n_features = groups.shares.shape
	contributions, matrix = group_contributions(model, samples, groups), model.matrix(samples)
	between = np.zeros((*contributions.shape[:2], n_groups, n_groups))
	for tree in model.ensemble.trees:
		between += model.scale * tree_interactions(
			tree, matrix, _covers(tree), groups.of_column, n_groups
		)

	own = (contributions[:, :, :-1] - between.sum(axis=3)) @ groups.shares
	found = np.zeros((*own.shape[:2], n_features + 1, n_features + 1))
	found[:, :, :-1, :-1] = groups.shares.T @ between @ groups.shares
	diagonal = np.arange(n_features)
	found[:, :, diagonal, diagonal] += own
	found[:, :, -1, -1] = contributions[:, :, -1]

	return found


def contributions_against(
	model: TrainedModel, samples: Samples, reference: Samples, groups: FeatureGroups
) -> np.ndarray:
	"""Contributions to the difference from the mean raw scores of the ``reference``."""
	matrix = model.matrix(reference)
	weights = [
		np.bincount(model.leaves(index, matrix), minlength=len(nodes)).astype(np.float64)
		for index, nodes in enumerate(model.leaf_nodes)
	]

	return _over_leaves(model, samples, groups, weights)


def rescaled_contributions(
	model: TrainedModel,
	samples: Samples,
	reference: Samples,
	groups: FeatureGroups,
	outcome: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
	"""Contributions to an ``outcome`` of the raw scores of each sample."""
	_check_symmetric(model)
	n_trees, shape = model.ensemble.n_rounds, (len(samples), len(model.ensemble.base))
	raw, references = (model.raw(part, 0, n_trees) for part in (samples, reference))
	matrix, reference_matrix = model.matrix(samples), model.matrix(reference)
	reached = outcome(raw)
	found = np.zeros((*shape, len(groups.shares) + 1))

	for start in range(0, len(reference), CHUNK):
		chunk = slice(start, start + CHUNK)
		scores = references[chunk]
		parts = np.zeros((len(scores), *shape, len(groups.shares)))
		for index in range(n_trees):
			# Reference samples in one leaf of a tree are alike.
			leaves, alike = np.unique(
				model.leaves(index, reference_matrix[chunk]), return_inverse=True
			)
			single = np.eye(len(model.leaf_nodes[index]))[leaves]
			added = _against(model, index, single, groups)[0]
			parts += added[np.ix_(alike, model.leaves(index, matrix))]

		for contributions, score in zip(parts, scores, strict=True):
			before = outcome(np.broadcast_to(score, shape))
			moves = raw - score
			factors = np.divide(reached - before, moves, out=np.zeros(shape), where=moves != 0)
			found[:, :, :-1] += contributions * factors[:, :, np.newaxis]
			found[:, :, -1] += before

	return found / len(reference)


def _covers(tree: Tree) -> np.ndarray:
	assert tree.weighted_n_node_samples is not None

	return tree.weighted_n_node_samples


def _bases(model: TrainedModel, n_samples: int, n_groups: int) -> np.ndarray:
	"""Contributions before those of the trees."""
	found = np.zeros((n_samples, len(model.ensemble.base), n_groups + 1))
	found[:, :, -1] = model.ensemble.base

	return found


def _check_symmetric(model: TrainedModel) -> None:
	if not model.symmetric:
		raise ValueError(
			"SHAP values of type 'Exact' or with reference_data are supported only for symmetric "
			"trees"
		)


def _tree_steps(
	tree: Tree, x: np.ndarray, covers: np.ndarray, players: np.ndarray, n_players: int
) -> np.ndarray:
	"""Changes of the expected value on the way to the leaf, given to the players that ask."""
	means = expected_values(tree, covers)
	found = np.zeros((len(x), means.shape[1], n_players + 1))
	found[:, :, -1] = means[0]
	nodes, rows = np.zeros(len(x), dtype=np.int64), np.arange(len(x))

	while len(rows := rows[tree.children_left[nodes[rows]] != -1]):
		at = nodes[rows]
		left = goes_left(tree, x[rows, tree.feature[at]], at)
		nodes[rows] = np.where(left, tree.children_left[at], tree.children_right[at])
		found[rows, :, players[tree.feature[at]]] += means[nodes[rows]] - means[at]

	return found


def _over_leaves(
	model: TrainedModel, samples: Samples, groups: FeatureGroups, weights: list[np.ndarray]
) -> np.ndarray:
	"""Contributions against a background spread over the leaves of each tree by ``weights``."""
	_check_symmetric(model)
	matrix = model.matrix(samples)
	found = _bases(model, len(samples), len(groups.shares))
	for index, spread in enumerate(weights):
		added, base = _against(model, index, spread[np.newaxis] / spread.sum(), groups)
		found[:, :, :-1] += added[0, model.leaves(index, matrix)]
		found[:, :, -1] += base[0]

	return found


def _against(
	model: TrainedModel, index: int, spreads: np.ndarray, groups: FeatureGroups
) -> tuple[np.ndarray, np.ndarray]:
	"""Contributions in each leaf of a tree against each background, and the bases of these.

	A background is a row of ``spreads``, the parts of it that are in each leaf.
	"""
	tree, nodes = model.ensemble.trees[index], model.leaf_nodes[index]
	values = model.scale * tree.value[nodes, :, 0]
	# One axis for each question, of which the last one asked comes first.
	askers = groups.of_column[asked_columns(tree)[::-1]]
	players, n_axes = np.unique(askers).tolist(), len(askers)
	answers = (2,) * n_axes
	table = values.reshape(*answers, -1)
	spread = spreads.reshape(-1, *answers)
	found = np.zeros((len(spreads), *answers, values.shape[1], len(groups.shares)))

	# With the answers of a team fixed, those of the other players follow the background.
	for size in range(len(players) + 1):
		for team in combinations(players, size):
			fixed = np.isin(askers, team)
			own = tuple((np.flatnonzero(fixed) + 1).tolist())
			others = tuple((np.flatnonzero(~fixed) + 1).tolist())
			chances = spread.sum(axis=own, keepdims=True)[..., np.newaxis]
			worth = (chances * table).sum(axis=others, keepdims=True)
			orders = factorial(len(players))
			for player in players:
				if player in team:
					share = factorial(size - 1) * factorial(len(players) - size) / orders
				else:
					share = -factorial(size) * factorial(len(players) - size - 1) / orders
				found[..., player] += share * worth

	n_leaves = len(nodes)

	return found.reshape(len(spreads), n_leaves, values.shape[1], -1), spreads @ values
