"""Importance of the features by the leaves of the trees, by the loss or by two samples."""

from collections.abc import Iterator
from enum import Enum
from itertools import accumulate, combinations, pairwise

import numpy as np

from minisk._trees.shap import expected_values
from minisk._trees.structure import Tree
from minisk.extra.catboost._columns.column import Column, OneHotColumn
from minisk.extra.catboost._data import Samples, TrainingData
from minisk.extra.catboost._explanations.feature_groups import FeatureGroups, equal_shares
from minisk.extra.catboost._explanations.shap import group_contributions
from minisk.extra.catboost._metrics.metric import Metric
from minisk.extra.catboost._model_trees import asked_columns, node_covers
from minisk.extra.catboost._trained_model import TrainedModel


class EFstrType(Enum):
	"""Kinds of feature importance."""

	PredictionValuesChange = 0
	LossFunctionChange = 1
	FeatureImportance = 2
	Interaction = 3
	ShapValues = 4
	PredictionDiff = 5
	ShapInteractionValues = 6
	SageValues = 7


def prediction_changes(
	model: TrainedModel, covers: list[np.ndarray], n_features: int
) -> np.ndarray:
	"""Percent of each feature in how much the answers change the values of the leaves."""
	columns = model.columns.columns
	totals = np.zeros(len(columns))
	for index, weights in enumerate(covers):
		for column, values, parts in _alternatives(model, index, weights):
			sums = parts.sum(axis=0)
			shares = np.divide(parts.prod(axis=0), sums, out=np.zeros(len(sums)), where=sums > 0)
			changes = (values[0] - values[1]) ** 2
			totals[column] += (shares @ changes).sum()

	found = totals @ equal_shares([column.elements for column in columns], n_features)

	return 100 * found / found.sum() if found.any() else found


def split_interactions(model: TrainedModel, n_features: int) -> np.ndarray:
	"""Rows of two features and the percent of their interaction, the strongest first."""
	units: dict[object, int] = {}
	# The categories that are told apart one by one belong to one feature.
	owners = [units.setdefault(_unit(column), len(units)) for column in model.columns.columns]
	totals = np.zeros((len(units), len(units)))
	for index, tree in enumerate(model.ensemble.trees):
		values = tree.value[model.leaf_nodes[index], :, 0].sum(axis=1)
		if model.symmetric:
			askers = [owners[column] for column in asked_columns(tree)]
			answers = 1 - 2 * (np.arange(len(values))[:, np.newaxis] >> np.arange(len(askers)) & 1)
		else:
			askers, answers = list(range(len(units))), _turns(model, index, owners, len(units))
		strengths = np.abs((answers.T * values) @ answers)
		for first, second in combinations(range(len(askers)), 2):
			totals[askers[first], askers[second]] += strengths[first, second]

	np.fill_diagonal(totals, 0)
	elements = {owners[i]: column.elements for i, column in enumerate(model.columns.columns)}
	shares = equal_shares([elements[unit] for unit in range(len(units))], n_features)
	found = shares.T @ totals @ shares
	found = np.triu(found + found.T, 1)
	first, second = np.nonzero(found)
	scores = 100 * found[first, second] / totals.sum()
	order = np.argsort(-scores, kind="stable")

	return np.column_stack([first, second, scores])[order]


def loss_changes(
	model: TrainedModel, data: TrainingData, groups: FeatureGroups, metric: Metric
) -> np.ndarray:
	"""Rise of the loss when the contributions of each feature are taken out."""
	n_features = data.samples.n_features
	raw = model.raw(data.samples, 0, model.ensemble.n_rounds)
	if data.baseline is not None:
		raw += data.baseline
	contributions = group_contributions(model, data.samples, groups)
	# The simplest column of a group tells which features share its part.
	simplest: dict[int, tuple[int, ...]] = {}
	for group, column in zip(groups.of_column.tolist(), model.columns.columns, strict=True):
		simplest[group] = min(simplest.get(group, column.elements), column.elements, key=len)
	shares = equal_shares([simplest[group] for group in range(len(simplest))], n_features)
	merits = [
		metric.merit(metric.value(data.targets, raw - contributions[:, :, group]))
		for group in range(len(simplest))
	]

	return (metric.merit(metric.value(data.targets, raw)) - np.array(merits)) @ shares


def prediction_difference(model: TrainedModel, pair: Samples) -> np.ndarray:
	"""How far a change of each feature alone can bring the predictions of two samples closer."""
	raw = model.raw(pair, 0, model.ensemble.n_rounds)[:, 0]
	matrix = model.matrix(pair)
	found = np.zeros(pair.n_features)
	for sample, other in ((0, 1), (1, 0)):
		sign = 1 if raw[sample] >= raw[other] else -1
		row = _with_places_of_missing(matrix[sample], model.columns.columns)
		for column, falls in _falls(model, row).items():
			borders = sorted(falls)
			below = [falls[border] for border in reversed(borders) if border < row[column]]
			above = [falls[border] for border in borders if border >= row[column]]
			reached = [sign * total for side in (below, above) for total in accumulate(side)]
			found[model.columns.columns[column].features[0]] += max([0.0, *reached])

	return found


def _alternatives(
	model: TrainedModel, index: int, weights: np.ndarray
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
	"""Column of each question of a tree, with the values and covers on either side of it."""
	tree, nodes = model.ensemble.trees[index], model.leaf_nodes[index]
	if model.symmetric:
		leaves = np.arange(len(nodes))
		for level, column in enumerate(asked_columns(tree)):
			left = leaves[leaves >> level & 1 == 0]
			sides = np.stack([left, left + (1 << level)])
			yield column, tree.value[nodes, :, 0][sides], weights[sides]
		return

	covers = node_covers(tree, nodes, weights)
	means = expected_values(tree, covers)
	for node in np.flatnonzero(tree.children_left != -1).tolist():
		sides = np.array([[tree.children_left[node]], [tree.children_right[node]]])
		yield int(tree.feature[node]), means[sides], covers[sides]


def _unit(column: Column) -> object:
	return column.feature if isinstance(column, OneHotColumn) else column


def _turns(model: TrainedModel, index: int, owners: list[int], n_units: int) -> np.ndarray:
	"""How much more often the way to each leaf turns left than right at each unit."""
	tree = model.ensemble.trees[index]
	turns = np.zeros((tree.node_count, n_units))
	# The children of a node always come after it.
	for node in np.flatnonzero(tree.children_left != -1).tolist():
		for child, turn in ((tree.children_left[node], 1), (tree.children_right[node], -1)):
			turns[child] = turns[node]
			turns[child, owners[tree.feature[node]]] += turn

	return turns[model.leaf_nodes[index]]


def _with_places_of_missing(row: np.ndarray, columns: list[Column]) -> np.ndarray:
	"""Values of a sample with those that are missing beyond all the borders."""
	places = [-np.inf if column.missing_go_to_left else np.inf for column in columns]

	return np.where(np.isnan(row), places, row)


def _falls(model: TrainedModel, row: np.ndarray) -> dict[int, dict[float, float]]:
	"""Fall of the raw score when only the answer about a border changes, by column and border."""
	found: dict[int, dict[float, float]] = {}
	for tree in model.ensemble.trees:
		path = _path(tree, 0, row)
		for node, child in pairwise(path):
			other = int(tree.children_left[node] + tree.children_right[node] - child)
			fall = tree.value[path[-1], 0, 0] - tree.value[_path(tree, other, row)[-1], 0, 0]
			borders = found.setdefault(int(tree.feature[node]), {})
			border = float(tree.threshold[node])
			borders[border] = borders.get(border, 0.0) + model.scale * float(fall)

	return found


def _path(tree: Tree, node: int, row: np.ndarray) -> list[int]:
	"""Nodes from ``node`` down to the leaf that a sample reaches."""
	path = [node]
	while tree.children_left[node] != -1:
		left = row[tree.feature[node]] <= tree.threshold[node]
		node = int(tree.children_left[node] if left else tree.children_right[node])
		path.append(node)

	return path
