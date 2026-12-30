"""Rounds of training, each of which adds a tree for every output."""

from dataclasses import dataclass

import numpy as np

from minisk._boosting.ensemble import TreeEnsemble
from minisk._boosting.leaf_values import with_values
from minisk._boosting.raw_scores import RawScores
from minisk._core.inputs import as_single
from minisk._trees.growth import grow_greedy
from minisk._trees.histogram import HistogramSplits
from minisk._trees.structure import Tree
from minisk._trees.sums import SumMeasure
from minisk.ensemble._hist_gradient_boosting.bins import Bins
from minisk.ensemble._hist_gradient_boosting.data import Samples
from minisk.ensemble._hist_gradient_boosting.growth import HistGrowthRules
from minisk.ensemble._hist_gradient_boosting.objectives import Objective
from minisk.ensemble._hist_gradient_boosting.scoring import EarlyStopping
from minisk.ensemble._hist_gradient_boosting.second_order import HistSecondOrder
from minisk.ensemble._hist_gradient_boosting.splits import HistCategoryRules, HistSplitRules

MIN_HESSIAN_LEAF = 1e-3


@dataclass(frozen=True)
class TrainingParams:
	"""Parameters of the trees and the constraints on their splits."""

	learning_rate: float
	min_samples_leaf: int
	l2_regularization: float
	growth: HistGrowthRules
	directions: np.ndarray


def train(
	data: Samples,
	bins: Bins,
	objective: Objective,
	params: TrainingParams,
	seeds: list[int],
	ensemble: TreeEnsemble,
	scores: list[RawScores],
	stopping: EarlyStopping | None,
) -> None:
	"""Add a round for each of the ``seeds``, keeping the ``scores`` of ``data`` and others."""
	prepared = scores[0].samples
	codes = bins.codes(prepared)
	has_missing = (codes == bins.n_bins).any(axis=0)
	split_rules, category_rules = HistSplitRules(has_missing), HistCategoryRules(has_missing)
	second_order = HistSecondOrder(params.l2_regularization)

	def grown(gradients: np.ndarray, hessians: np.ndarray, rng: np.random.Generator) -> Tree:
		search = HistogramSplits(
			codes,
			bins.thresholds,
			SumMeasure(second_order.statistics(gradients, hessians), second_order),
			split_rules,
			params.min_samples_leaf,
			MIN_HESSIAN_LEAF,
			bins.n_categories,
			params.directions,
			category_rules,
		)
		tree, _ = grow_greedy(search, np.arange(len(codes)), params.growth, rng)

		return tree

	if stopping is not None and ensemble.n_rounds == 0:
		stopping.record()

	for seed in seeds:
		rng = np.random.default_rng(seed)
		raw = scores[0].current
		gradients, hessians = (
			_weighted(values, data.weights) for values in objective.derivatives(data.y, raw)
		)

		trees: list[tuple[Tree, int | None, float]] = []
		for output in range(objective.n_outputs):
			tree = grown(gradients[:, [output]], hessians[:, [output]], rng)
			if tree.node_count == 1:
				tree = with_values(tree, np.zeros_like(tree.value))
			tree = objective.with_leaf_values(tree, prepared, data, raw, params.directions)
			trees.append((with_values(tree, params.learning_rate * tree.value), output, 1.0))

		ensemble.append(trees)
		for found in scores:
			found.update(ensemble, reweighted=False)

		if stopping is not None:
			stopping.record()
			if stopping.runs_out():
				return


def _weighted(values: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
	"""``values`` times the ``weights`` if any, rounded to single precision."""
	if weights is not None:
		values = values * weights[:, np.newaxis]

	return as_single(values)
