"""Rounds of training, each of which adds a tree to the model."""

from dataclasses import dataclass, replace

import numpy as np

from minisk._boosting.ensemble import TreeEnsemble
from minisk._trees.growth import grow_greedy
from minisk._trees.oblivious import grow_oblivious
from minisk._trees.structure import Tree
from minisk.extra.catboost._bins import Bins
from minisk.extra.catboost._columns.column import ModelColumns
from minisk.extra.catboost._columns.ctrs import CtrTables, TrainingCtrs
from minisk.extra.catboost._columns.target_classes import TargetClasses
from minisk.extra.catboost._data import TrainingData
from minisk.extra.catboost._evaluation import Evaluation, History, ScoredSet
from minisk.extra.catboost._metrics.metric import Metrics
from minisk.extra.catboost._model_trees import asked_columns, finished, leaf_nodes, leaf_numbers
from minisk.extra.catboost._objectives.objective import Objective
from minisk.extra.catboost._parameters import CatBoostParams
from minisk.extra.catboost._sampling import RowSampler
from minisk.extra.catboost._settings.descriptions import name_of
from minisk.extra.catboost._target_rows import pairs_of
from minisk.extra.catboost._trained_model import TrainedModel
from minisk.extra.catboost._tree_building.candidates import (
	CtrQuestions,
	CtrRules,
	QuestionPool,
	categorical_uses,
	plain_blocks,
)
from minisk.extra.catboost._tree_building.evidence import (
	PairTreeEvidence,
	TreeEvidence,
	own_gradients,
)
from minisk.extra.catboost._tree_building.folds import Segment, row_orders, training_folds
from minisk.extra.catboost._tree_building.growth import CatBoostGrowthRules
from minisk.extra.catboost._tree_building.leaf_estimation import (
	LeafRule,
	LeafSamples,
	estimate,
	leaf_sums,
	row_values,
)
from minisk.extra.catboost._tree_building.monotone import Isotonic, direction
from minisk.extra.catboost._tree_building.noise import langevin_deviation, score_noise
from minisk.extra.catboost._tree_building.penalties import Selection
from minisk.extra.catboost._tree_building.question_scorers import PairScorer, QuestionScorer
from minisk.extra.catboost._tree_building.splits import NodeSearch, SymmetricSearch


@dataclass(frozen=True)
class TrainingResult:
	"""Model with the record of its training."""

	model: TrainedModel
	history: History
	# Raw scores that the model gives to the samples of each evaluation set.
	eval_scores: list[np.ndarray]


def train(
	data: TrainingData,
	eval_sets: dict[str, TrainingData],
	params: CatBoostParams,
	objective: Objective,
	metrics: Metrics,
) -> TrainingResult:
	"""Model of the ``data``, whose number of trees the last of the evaluation sets may settle."""
	return _Training(data, eval_sets, params, objective, metrics).result()


class _Training:
	def __init__(
		self,
		data: TrainingData,
		eval_sets: dict[str, TrainingData],
		params: CatBoostParams,
		objective: Objective,
		metrics: Metrics,
	) -> None:
		self.data = data
		self.eval_sets = list(eval_sets.values())
		self.params = params
		self.objective = objective
		self.rng = np.random.default_rng(params.random_seed)

		samples = data.samples
		others = [other.samples for other in self.eval_sets]
		bins = Bins(samples, params.borders, params.ignored_features, self.rng)
		for other in others:
			bins.check(other)
		one_hot, counted = categorical_uses(samples, params)
		plain = plain_blocks(samples, bins, one_hot)
		if not plain and not counted:
			raise ValueError("All features are either constant or ignored.")

		self.training_ctrs = TrainingCtrs(
			samples, TargetClasses(data.targets.y, name_of(params.loss_function)), params, others
		)
		rules = CtrRules(
			{
				feature: params.per_feature_ctr.get(feature, params.simple_ctr)
				for feature in counted
			},
			params.combinations_ctr,
			# Trees whose nodes ask different questions do not combine categories.
			params.max_ctr_complexity if params.grow_policy == "SymmetricTree" else 1,
		)

		n_rows, n_outputs = len(samples), objective.n_outputs
		base = np.zeros(n_outputs)
		if data.baseline is None and (params.boost_from_average or objective.always_starts):
			base = objective.start(data.targets).astype(np.float32)
		raw = data.start(base)
		last = np.arange(n_rows)
		orders = [last]
		if params.boosting_type == "Ordered" or rules.need_order:
			orders, last = row_orders(n_rows, data.targets.groups, params, self.rng)
		self.folds, self.averaging = training_folds(
			self.training_ctrs, orders, last, data.targets, raw, params
		)
		self.pools = [
			QuestionPool(plain, CtrQuestions(rules, fold.ordered_ctrs), params.rsm, self.rng)
			for fold in self.folds
		]
		structure_only = [fold for fold in self.folds if fold is not self.averaging]
		self.every_fold = [*structure_only, self.averaging]

		self.selection = Selection(params, self.training_ctrs)
		self.sampler = RowSampler(params, data.targets.groups, self.rng)
		self.trained = TrainedModel(
			TreeEnsemble(base),
			ModelColumns(),
			CtrTables(),
			bins,
			[],
			params.grow_policy == "SymmetricTree",
		)
		self.eval_bins = [self.trained.ctr_tables.bins_of(other) for other in others]
		# Factor by which all that is learned shrinks before each tree.
		self.factors: list[float] = []
		self.evaluation = Evaluation(
			ScoredSet("learn", data.targets, self.averaging.segments[0].raw),
			[
				ScoredSet(name, other.targets, other.start(base))
				for name, other in eval_sets.items()
			],
			metrics,
			params,
		)

	def result(self) -> TrainingResult:
		for index in range(self.params.iterations):
			self._shrink(index)
			self._add_tree(index)
			if self.evaluation.record(index):
				break

		self._finish(self.evaluation.n_kept(len(self.factors)))
		scores = [
			self.trained.raw(other.samples, 0, self.trained.ensemble.n_rounds)
			+ (0 if other.baseline is None else other.baseline)
			for other in self.eval_sets
		]

		return TrainingResult(self.trained, self.evaluation.history(), scores)

	def _shrink(self, n_trees: int) -> None:
		"""Bring all that the model has learned closer to 0."""
		rate = self.params.model_shrink_rate if n_trees else 0.0
		constant = self.params.model_shrink_mode == "Constant"
		factor = 1 - (rate * self.params.learning_rate if constant else rate / max(n_trees, 1))
		self.factors.append(factor)
		if factor == 1:
			return

		for fold in self.every_fold:
			for segment in fold.segments:
				segment.raw *= factor
		for scored in self.evaluation.others:
			scored.raw[:] *= factor

	def _finish(self, n_kept: int) -> None:
		"""Leave the model as it was after ``n_kept`` trees, with leaves that hold all factors."""
		self.trained.factors = np.array(self.factors)
		self.trained.keep(0, n_kept)
		ensemble = self.trained.ensemble
		shares = np.cumprod(self.trained.factors[::-1])[::-1]
		ensemble.base *= shares[0]
		for index, share in enumerate([*shares[1:].tolist(), 1.0]):
			ensemble.trees[index].value *= self.params.learning_rate * share

	def _add_tree(self, index: int) -> None:
		self.training_ctrs.forget_combinations()
		columns = ModelColumns()
		tree = self._structure(int(self.rng.integers(len(self.folds))), columns, index)
		nodes = leaf_nodes(tree)
		leaves = leaf_numbers(tree, nodes)
		rule = self._leaf_rule(tree, columns)

		# Each order leads the rows to leaves of its own, whose values change its raw scores.
		for fold in self.every_fold:
			matrix = columns.matrix(self.data.samples, fold.ordered_ctrs.bins)
			reached = leaves[tree.apply(matrix)]
			for segment in fold.segments:
				values = self._update(segment, reached[segment.rows], len(nodes), rule)

		# The averaging fold is the last one.
		weights = leaf_sums(self.data.targets.weights, reached, len(nodes))
		used = np.unique(tree.feature[tree.feature >= 0])
		numbers = np.zeros(len(columns.columns), dtype=np.int64)
		for number in used.tolist():
			numbers[number] = self.trained.columns.number(columns.columns[number])
		self.training_ctrs.add_tables(columns.columns, self.trained.ctr_tables)
		steps = self.params.learning_rate * values
		for scored, other, bins in zip(
			self.evaluation.others, self.eval_sets, self.eval_bins, strict=True
		):
			scored.raw[:] += steps[leaves[tree.apply(columns.matrix(other.samples, bins))]]

		tree = finished(tree, numbers, nodes, values, weights)
		self.trained.ensemble.append([(tree, None, 1.0)])
		self.trained.leaf_nodes.append(nodes)
		self.sampler.remember(steps)

	def _structure(self, order: int, columns: ModelColumns, index: int) -> Tree:
		"""Tree of questions chosen by the gradients of the fold in this ``order``."""
		params, objective = self.params, self.objective
		fold, pool = self.folds[order], self.pools[order]
		pool.ctr_questions.forget_combinations()
		drawn = [
			objective.drawn(segment.targets, segment.raw, self.rng) for segment in fold.segments
		]
		gradients = [
			objective.gradients(targets, segment.raw)
			for targets, segment in zip(drawn, fold.segments, strict=True)
		]
		symmetric = params.grow_policy == "SymmetricTree"
		weights = [
			objective.divisors(targets) if symmetric else targets.weights for targets in drawn
		]
		noise = score_noise(params, own_gradients(fold, gradients), index, self.rng)
		draws_by_level = params.sampling_frequency == "PerTreeLevel"
		n_rows = len(self.data.samples)
		if objective.joins_leaves:
			pairs = pairs_of(drawn[0])
			joint = PairTreeEvidence(
				gradients[0], pairs, self.sampler, draws_by_level=draws_by_level
			)
			by_pairs = PairScorer(params.l2_leaf_reg, noise)
			search = SymmetricSearch(pool, joint, by_pairs, self.selection, columns)
			return grow_oblivious(search, n_rows, params.depth)

		evidence = TreeEvidence(
			fold,
			gradients,
			weights,
			params.l2_leaf_reg,
			self.sampler,
			draws_by_level=draws_by_level,
		)
		scorer = QuestionScorer(params.score_function, params.monotone_constraints, noise)
		if symmetric:
			search = SymmetricSearch(pool, evidence, scorer, self.selection, columns)
			return grow_oblivious(search, n_rows, params.depth)

		rules = CatBoostGrowthRules(params, pool, self.selection, columns, objective.n_outputs)
		nodes = NodeSearch(pool.blocks, evidence, scorer, columns)

		return grow_greedy(nodes, np.arange(n_rows), rules, self.rng)[0]

	def _leaf_rule(self, tree: Tree, columns: ModelColumns) -> LeafRule:
		params = self.params
		directions = params.monotone_constraints
		questions = []
		if directions.any():
			questions = [
				(level, direction(columns.columns[number], directions))
				for level, number in enumerate(asked_columns(tree))
			]

		return LeafRule(
			params.leaf_estimation_method,
			params.leaf_estimation_iterations,
			params.leaf_estimation_backtracking == "AnyImprovement",
			Isotonic(questions),
			False,
			langevin_deviation(params),
			params.l2_leaf_reg * float(self.data.targets.weights.mean()),
			self.objective.centers_leaves,
			params.l2_leaf_reg if self.objective.joins_leaves else None,
		)

	def _update(
		self, segment: Segment, leaves: np.ndarray, n_leaves: int, rule: LeafRule
	) -> np.ndarray:
		"""Values for the ``segment``, by leaf or by row, which change its raw scores."""
		params, n_body, targets = self.params, segment.body, segment.targets
		weights = targets.weights
		# Values that follow monotone features are regularized alike in every segment.
		l2 = rule.noise_l2
		if rule.isotonic.is_trivial:
			l2 = params.l2_leaf_reg * float(weights[:n_body].mean())

		def part(rows: slice, l2: float | np.ndarray) -> LeafSamples:
			inside = targets if n_body == len(targets) else targets.rows(rows)
			return LeafSamples(inside, segment.raw[rows], leaves[rows], n_leaves, l2)

		body, rest = part(slice(n_body), l2), slice(n_body, None)
		has_columns = self.objective.n_outputs > 1 or targets.y.shape[1] > 1
		if n_body < len(targets) and (has_columns or params.approx_on_full_history):
			tail_l2 = l2
			if not has_columns:
				averages = np.cumsum(weights) / np.arange(1, len(weights) + 1)
				tail_l2 = params.l2_leaf_reg * averages[rest, np.newaxis]
			values = row_values(self.objective, body, part(rest, tail_l2), rule, self.rng)
			segment.raw += params.learning_rate * values
		else:
			if n_body < len(targets):
				rule = replace(rule, fits_steps=True, centers=False)
			values = estimate(self.objective, body, rule, self.rng)
			segment.raw += params.learning_rate * values[leaves]

		return values
