"""Rounds of training, each of which adds trees for every output to the model."""

import numpy as np

from minisk._boosting.ensemble import TreeEnsemble
from minisk._boosting.raw_scores import RawScores
from minisk._trees.growth import SplitSearch, grow_greedy
from minisk._trees.histogram import HistogramSplits
from minisk._trees.second_order import SecondOrder, SecondOrderMeasure
from minisk._trees.splits import SortedSplits
from minisk._trees.structure import Tree
from minisk.extra.xgboost._bins import Bins
from minisk.extra.xgboost._categories import Categories
from minisk.extra.xgboost._constraints import interaction_sets, monotone_directions
from minisk.extra.xgboost._data import TrainingData, as_feature_weights
from minisk.extra.xgboost._dropout import Dropout
from minisk.extra.xgboost._evaluation import Evaluation
from minisk.extra.xgboost._features import FeatureSampler
from minisk.extra.xgboost._growth import XGBGrowthRules
from minisk.extra.xgboost._objectives import XGBObjective
from minisk.extra.xgboost._parameters import XGBParams
from minisk.extra.xgboost._pruning import prune_by_gain
from minisk.extra.xgboost._sampling import sample_rows
from minisk.extra.xgboost._splits import XGBCategoryRules, XGBSplitRules


def train(
	data: TrainingData,
	base: np.ndarray,
	categories: Categories,
	params: XGBParams,
	objective: XGBObjective,
	evaluation: Evaluation,
	rng: np.random.Generator,
) -> tuple[TreeEnsemble, list[np.ndarray]]:
	"""Trees fitted to the ``data`` on top of the raw scores ``base``, and their gains."""
	if not len(data.samples):
		return _without_samples(base, params)

	return _Training(data, base, categories, params, objective, evaluation, rng).result()


class _Training:
	def __init__(
		self,
		data: TrainingData,
		base: np.ndarray,
		categories: Categories,
		params: XGBParams,
		objective: XGBObjective,
		evaluation: Evaluation,
		rng: np.random.Generator,
	) -> None:
		self.data = data
		self.categories = categories
		self.params = params
		self.objective = objective
		self.evaluation = evaluation
		self.rng = rng
		self.ensemble = TreeEnsemble(base)
		self.gains: list[np.ndarray] = []
		self.outputs = _tree_outputs(params, len(base))

		samples, n_features = data.samples, data.samples.shape[1]
		self.directions = monotone_directions(params.monotone_constraints, n_features)
		self.interactions = interaction_sets(params.interaction_constraints, n_features)
		self.feature_weights = as_feature_weights(params.feature_weights, n_features)
		self.exact = params.tree_method == "exact"
		self.split_rules = XGBSplitRules(np.isnan(samples).any(axis=0), exact=self.exact)
		self.category_rules = XGBCategoryRules(
			categories,
			params.max_cat_to_onehot,
			params.max_cat_threshold,
			params.reg_lambda,
			_tree_width(params, len(base)),
		)
		self.bins = (
			Bins(samples, data.weights, params.max_bin, categories.counts)
			if params.tree_method == "hist"
			else None
		)

		self.dropout = (
			Dropout(
				params.rate_drop,
				params.one_drop,
				params.skip_drop,
				weighted=params.weighted_drop,
				forest=params.forest_normalized,
				learning_rate=params.learning_rate,
			)
			if params.dropout
			else None
		)
		self.scores = RawScores(samples, data.margins, keep_trees=params.dropout)
		self.evaluation_scores = [
			RawScores(found.samples, found.margins, keep_trees=params.dropout)
			for found in evaluation.sets
		]

	def result(self) -> tuple[TreeEnsemble, list[np.ndarray]]:
		for iteration in range(self.params.n_estimators):
			self._add_round()
			predictions = [
				self.objective.transform(found.current) for found in self.evaluation_scores
			]
			if self.evaluation.record(iteration, predictions):
				break

		return self.ensemble, self.gains

	def _add_round(self) -> None:
		ensemble, params, data = self.ensemble, self.params, self.data
		dropped = np.zeros(0, dtype=np.intp)
		margins = self.scores.current
		if self.dropout is not None:
			dropped = self.dropout.choose(ensemble.weights, self.rng)
			margins = self.scores.without(ensemble.weights, dropped)

		gradients, hessians = self.objective.gradients(data.targets, margins, data.weights)
		grown = []
		for output in self.outputs:
			columns = slice(None) if output is None else slice(output, output + 1)
			for _ in range(params.num_parallel_tree):
				tree, gains = self._grown(gradients[:, columns], hessians[:, columns])
				grown.append((tree, output))
				self.gains.append(gains)

		weight = params.learning_rate / params.num_parallel_tree
		if self.dropout is not None:
			weight *= self.dropout.rescale(ensemble.weights, dropped)

		ensemble.append([(tree, output, weight) for tree, output in grown])
		for scores in [self.scores, *self.evaluation_scores]:
			scores.update(ensemble, reweighted=len(dropped) > 0)

	def _grown(self, gradients: np.ndarray, hessians: np.ndarray) -> tuple[Tree, np.ndarray]:
		"""Tree grown on a sample of the rows, with the gains of its splits."""
		params = self.params
		rows, factors = sample_rows(
			gradients, hessians, params.subsample, params.gradient_based, self.rng
		)
		if not len(rows):
			return _leaf_tree(gradients.shape[1]), np.zeros(1)

		if factors is not None:
			gradients, hessians = gradients.copy(), hessians.copy()
			gradients[rows] *= factors[:, np.newaxis]
			hessians[rows] *= factors[:, np.newaxis]

		search = self._search(gradients, hessians)
		sampler = FeatureSampler(
			self.data.samples.shape[1],
			(params.colsample_bytree, params.colsample_bylevel, params.colsample_bynode),
			self.feature_weights,
			self.interactions,
			self.rng,
		)
		rules = XGBGrowthRules(
			params.max_depth,
			None if self.exact else params.max_leaves or None,
			params.lossguide and not self.exact,
			0.0 if self.exact else params.gamma,
			sampler,
		)
		tree, gains = grow_greedy(search, rows, rules, self.rng)
		if self.exact and params.gamma > 0:
			return prune_by_gain(tree, gains, params.gamma)

		return tree, gains

	def _search(self, gradients: np.ndarray, hessians: np.ndarray) -> SplitSearch:
		"""Search of the splits of one tree, by the sorted values or by the bins of the samples."""
		params, samples, n_categories = self.params, self.data.samples, self.categories.counts
		n_outputs = gradients.shape[1]
		second_order = SecondOrder(
			n_outputs, params.reg_lambda, params.reg_alpha, params.max_delta_step
		)
		measure = SecondOrderMeasure(gradients, hessians, second_order)
		leaf_weight = params.min_child_weight * n_outputs
		if self.exact:
			return SortedSplits(
				samples, measure, self.split_rules, 1, leaf_weight, n_categories, self.directions
			)

		bins = self.bins
		if bins is None:
			cut_weights = hessians.sum(axis=1) * self.data.weights
			bins = Bins(samples, cut_weights, params.max_bin, n_categories)

		return HistogramSplits(
			bins.codes,
			bins.thresholds,
			measure,
			self.split_rules,
			1,
			leaf_weight,
			n_categories,
			self.directions,
			self.category_rules,
		)


def _tree_width(params: XGBParams, n_outputs: int) -> int:
	"""Number of outputs that the leaves of each tree hold."""
	return n_outputs if params.multi_output_tree else 1


def _tree_outputs(params: XGBParams, n_outputs: int) -> list[int | None]:
	"""Output that each tree of a round adds to, or None for a tree that adds to all of them."""
	return [None] if _tree_width(params, n_outputs) > 1 else list(range(n_outputs))


def _without_samples(base: np.ndarray, params: XGBParams) -> tuple[TreeEnsemble, list[np.ndarray]]:
	"""Trees of a single leaf that adds nothing, as many as there would be with samples."""
	ensemble, gains = TreeEnsemble(base), []
	leaf = _leaf_tree(_tree_width(params, len(base)))
	weight = params.learning_rate / params.num_parallel_tree
	for _ in range(params.n_estimators):
		trees = [
			(leaf, output, weight)
			for output in _tree_outputs(params, len(base))
			for _ in range(params.num_parallel_tree)
		]
		ensemble.append(trees)
		gains += [np.zeros(1) for _ in trees]

	return ensemble, gains


def _leaf_tree(width: int) -> Tree:
	return Tree(
		[-1],
		[-1],
		[-2],
		[-2.0],
		np.zeros((1, width, 1)),
		impurity=[0.0],
		n_node_samples=[0],
		weighted_n_node_samples=[0.0],
	)
