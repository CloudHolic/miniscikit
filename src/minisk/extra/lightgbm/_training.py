"""Rounds of training, each of which adds a tree for every output to the model."""

from dataclasses import dataclass

import numpy as np

from minisk._boosting.ensemble import TreeEnsemble
from minisk._boosting.leaf_values import with_values
from minisk._boosting.linear_leaves import LinearLeaves
from minisk._boosting.raw_scores import RawScores
from minisk._core.inputs import as_single
from minisk._trees.growth import grow_greedy
from minisk._trees.histogram import HistogramSplits
from minisk._trees.structure import Tree
from minisk.extra.lightgbm._bins import Bins
from minisk.extra.lightgbm._constraints import SplitConstraints
from minisk.extra.lightgbm._data import TrainingData, as_init_scores
from minisk.extra.lightgbm._dropout import Dropout
from minisk.extra.lightgbm._evaluation import Evaluation
from minisk.extra.lightgbm._features import drawn
from minisk.extra.lightgbm._growth import LGBMGrowthRules
from minisk.extra.lightgbm._linear_trees import constant_leaves, fitted_leaves
from minisk.extra.lightgbm._objectives import LGBMObjective
from minisk.extra.lightgbm._parameters import LGBMParams
from minisk.extra.lightgbm._quantization import quantized
from minisk.extra.lightgbm._renewal import with_percentiles, with_raw_values
from minisk.extra.lightgbm._sampling import RowSampler
from minisk.extra.lightgbm._second_order import LGBMMeasure, LGBMSecondOrder
from minisk.extra.lightgbm._splits import LGBMCategoryRules, LGBMSplitRules


@dataclass(frozen=True)
class TrainingResult:
	"""Trees of the model with the gains of their splits and the numbers of their leaves."""

	ensemble: TreeEnsemble
	gains: list[np.ndarray]
	leaf_tables: list[np.ndarray]


def train(
	data: TrainingData,
	bins: Bins,
	params: LGBMParams,
	objective: LGBMObjective,
	constraints: SplitConstraints,
	evaluation: Evaluation,
) -> TrainingResult:
	"""Trees fitted to the ``data``, whose number the ``evaluation`` may settle."""
	return _Training(data, bins, params, objective, constraints, evaluation).result()


@dataclass(frozen=True)
class _Round:
	"""Raw scores that a round of trees improves, with its rows and the gradients there."""

	scores: np.ndarray
	rows: np.ndarray
	gradients: np.ndarray
	hessians: np.ndarray
	# Whether the trees add to nothing before them, and so hold the starting score.
	starts: bool


class _Training:
	def __init__(
		self,
		data: TrainingData,
		bins: Bins,
		params: LGBMParams,
		objective: LGBMObjective,
		constraints: SplitConstraints,
		evaluation: Evaluation,
	) -> None:
		self.data = data
		self.bins = bins
		self.params = params
		self.objective = objective
		self.constraints = constraints
		self.evaluation = evaluation
		self.forest, self.dart = params.boosting == "rf", params.boosting == "dart"
		self.scale = 1.0 if self.forest else params.learning_rate

		self.ensemble = TreeEnsemble(np.zeros(objective.n_outputs))
		self.gains: list[np.ndarray] = []
		self.leaf_tables: list[np.ndarray] = []

		# A tree that cannot split in the first round holds the starting score all the same.
		self.base = self.first_leaf = np.zeros(objective.n_outputs)
		if data.init_scores is None:
			self.first_leaf = objective.start(data.targets, data.weights)
			if params.boost_from_average:
				self.base = self.first_leaf

		self.samples = bins.prepare(data.samples)
		self.codes = bins.codes(self.samples)
		self.scores = self._raw_scores(self.samples, data.init_scores)
		self.evaluation_scores = [
			self._raw_scores(
				bins.prepare(found.samples),
				as_init_scores(found.init_score, len(found.samples), objective.n_outputs),
			)
			for found in evaluation.sets
		]

		seeds = params.seeds
		self.split_rules = LGBMSplitRules(
			bins,
			np.random.default_rng(seeds.extra) if params.extra_trees else None,
			quantized=params.use_quantized_grad,
		)
		self.category_rules = LGBMCategoryRules(
			bins.n_categories < params.max_cat_to_onehot,
			cat_smooth=params.cat_smooth,
			cat_l2=params.cat_l2,
			max_cat_threshold=params.max_cat_threshold,
			min_data_per_group=params.min_data_per_group,
			min_samples_leaf=params.leaf_samples,
			min_weight_leaf=params.min_sum_hessian_in_leaf,
		)
		self.second_order = LGBMSecondOrder(
			params.lambda_l2, params.lambda_l1, params.max_delta_step, params.path_smooth
		)

		positive = data.targets > 0 if objective.name == "binary" else None
		self.sampler = RowSampler(
			params, positive, data.groups, np.random.default_rng(seeds.bagging)
		)
		self.features = np.flatnonzero(bins.usable)
		self.feature_rng = np.random.default_rng(seeds.feature_fraction)
		self.dropout = Dropout(params, np.random.default_rng(seeds.drop))
		self.rounding_rng = (
			np.random.default_rng(seeds.quantization) if params.stochastic_rounding else None
		)
		self.derivatives: tuple[np.ndarray, np.ndarray] | None = None

	def result(self) -> TrainingResult:
		for _ in range(self.params.num_iterations):
			self._add_round()
			if self.evaluation.record(self._evaluated(), self.ensemble.n_rounds):
				break

		best = self.evaluation.best_iteration
		if best:
			self.ensemble.truncate(self.evaluation.n_rounds[best - 1])
		n_trees = len(self.ensemble.trees)

		return TrainingResult(self.ensemble, self.gains[:n_trees], self.leaf_tables[:n_trees])

	def _add_round(self) -> None:
		ensemble = self.ensemble
		round_weights = ensemble.weights[ensemble.round_starts[:-1]]
		rounds = np.zeros(0, dtype=np.intp)
		if self.dart:
			rounds = self.dropout.choose(round_weights)
		dropped = self._trees_of(rounds)

		fitted = self._round(dropped)
		grown = self._grown(fitted)
		# A round without a split is left out, but the next one may draw other rows or features.
		if not fitted.starts and all(tree.node_count == 1 for tree, _, _ in grown):
			return

		weight = 1.0
		if self.dart:
			weight, factor = self.dropout.rescale(round_weights, rounds)
			ensemble.weights[dropped] *= factor

		trees: list[tuple[Tree, int | None, float]] = []
		leaf_models: list[LinearLeaves | None] = []
		for output, (tree, gains, leaf_table) in enumerate(grown):
			finished, leaf_model = self._finished(tree, output, fitted)
			trees.append((finished, output, weight))
			leaf_models.append(leaf_model)
			self.gains.append(_kept_gains(gains))
			self.leaf_tables.append(leaf_table)

		ensemble.append(trees, leaf_models)
		for scores in [self.scores, *self.evaluation_scores]:
			scores.update(ensemble, reweighted=len(dropped) > 0)

	def _trees_of(self, rounds: np.ndarray) -> np.ndarray:
		starts = self.ensemble.round_starts
		trees = [tree for r in rounds.tolist() for tree in range(starts[r], starts[r + 1])]

		return np.array(trees, dtype=np.intp)

	def _round(self, dropped: np.ndarray) -> _Round:
		"""Next round, fitted to the raw scores without the ``dropped`` trees."""
		iteration = self.ensemble.n_rounds
		starts = self.forest or iteration == 0
		if starts:
			scores = self.scores.start + self.base
		elif self.dart:
			scores = self.scores.without(self.ensemble.weights, dropped)
		else:
			scores = self.scores.current

		# The trees of a random forest share their gradients, even those drawn at random.
		if self.derivatives is None or not self.forest:
			self.derivatives = self.objective.gradients(
				self.data.targets, scores, self.data.weights
			)
		gradients, hessians = (as_single(values) for values in self.derivatives)

		rows, factors = self.sampler.rows(iteration, gradients, hessians)
		if factors is not None:
			gradients = as_single(gradients * factors[:, np.newaxis])
			hessians = as_single(hessians * factors[:, np.newaxis])

		return _Round(scores, rows, gradients, hessians, starts)

	def _grown(self, fitted: _Round) -> list[tuple[Tree, np.ndarray, np.ndarray]]:
		"""Tree of each output, with the gains of its splits and the numbers of its leaves."""
		params, bins = self.params, self.bins
		gradients, hessians = fitted.gradients, fitted.hessians
		if params.use_quantized_grad:
			n_levels = params.num_grad_quant_bins
			gradients = quantized(gradients, n_levels / 2, self.rounding_rng)
			hessians = quantized(hessians, n_levels, self.rounding_rng)

		grown = []
		for output in range(self.objective.n_outputs):
			search = HistogramSplits(
				self.codes,
				bins.thresholds,
				LGBMMeasure(gradients[:, output], hessians[:, output], self.second_order),
				self.split_rules,
				params.leaf_samples,
				params.min_sum_hessian_in_leaf,
				bins.n_categories,
				self.constraints.directions,
				self.category_rules,
			)
			rules = LGBMGrowthRules(
				drawn(self.features, params.feature_fraction, self.feature_rng),
				self.constraints,
				num_leaves=params.num_leaves,
				max_depth=params.max_depth,
				min_gain=params.min_gain_to_split,
				node_fraction=params.feature_fraction_bynode,
			)
			tree, gains = grow_greedy(search, fitted.rows, rules, self.feature_rng)
			self.split_rules.route_missing(tree)
			grown.append((tree, gains, rules.leaf_table(tree)))

		return grown

	def _finished(
		self, tree: Tree, output: int, fitted: _Round
	) -> tuple[Tree, LinearLeaves | None]:
		"""``tree`` with the values that it adds to the raw scores, and any linear models."""
		offset = self.base[output] if fitted.starts else 0.0
		if tree.node_count == 1:
			value = self.first_leaf[output] if fitted.starts else 0.0
			finished = with_values(tree, np.full_like(tree.value, value))
			constants = finished.value[:, 0, 0]
		else:
			renewed = self._renewed(tree, output, fitted)
			finished = with_values(tree, self.scale * renewed.value + offset)
			constants = (self.scale * tree.value + offset)[:, 0, 0]

		if self.scores.linear_inputs is None:
			return finished, None

		# Outside random forests the first round keeps constant leaves, at their values before any
		# renewal like the leaves left without a fit later on.
		if tree.node_count == 1 or (fitted.starts and not self.forest):
			return finished, constant_leaves(constants)

		return finished, fitted_leaves(
			finished,
			self.samples,
			self.scores.linear_inputs,
			fitted.rows,
			fitted.gradients[:, output],
			fitted.hessians[:, output],
			self.bins.n_categories == 0,
			constants,
			linear_lambda=self.params.linear_lambda,
			learning_rate=self.scale,
			offset=offset,
		)

	def _renewed(self, tree: Tree, output: int, fitted: _Round) -> Tree:
		"""``tree`` with new values in its leaves if the objective or the rounding asks for it."""
		objective, params, data = self.objective, self.params, self.data
		if objective.renewal is not None:
			return with_percentiles(
				tree,
				self.samples,
				fitted.rows,
				data.targets - fitted.scores[:, output],
				float(objective.renewal),
				objective.leaf_weights(data.targets, data.weights),
				self.constraints.directions,
			)
		if params.use_quantized_grad and params.quant_train_renew_leaf:
			return with_raw_values(
				tree,
				self.samples,
				fitted.rows,
				fitted.gradients[:, output],
				fitted.hessians[:, output],
				self.second_order,
				self.constraints.directions,
			)

		return tree

	def _raw_scores(self, samples: np.ndarray, start: np.ndarray | None) -> RawScores:
		"""Raw scores of samples used in training, starting from ``start`` or else 0."""
		if start is None:
			start = np.zeros((len(samples), self.objective.n_outputs))

		return RawScores(
			samples,
			start,
			keep_trees=self.dart,
			# LightGBM keeps the values that the linear models of these samples read in single
			# precision.
			linear_inputs=as_single(samples) if self.params.linear_tree else None,
		)

	def _evaluated(self) -> list[np.ndarray]:
		"""Raw scores of each evaluation set, which a random forest averages over its trees."""
		if not self.forest:
			return [found.current for found in self.evaluation_scores]

		n_rounds = self.ensemble.n_rounds

		return [
			found.start + (found.current - found.start) / n_rounds
			for found in self.evaluation_scores
		]


def _kept_gains(gains: np.ndarray) -> np.ndarray:
	# LightGBM keeps the gain of each split to 6 significant digits in single precision.
	return as_single(np.array([float(f"{gain:g}") for gain in gains.tolist()]))
