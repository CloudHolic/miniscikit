"""Rounds of training, each of which adds a tree for every output."""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from minisk._core.random import MAX_SEED
from minisk.ensemble._gradient_boosting.data import Samples
from minisk.ensemble._gradient_boosting.objectives import Objective
from minisk.tree import DecisionTreeRegressor


@dataclass
class Rounds:
	"""Trees and scores of each round, with NaN where no sample is out of bag."""

	trees: list[list[DecisionTreeRegressor]] = field(default_factory=list)
	train_scores: list[float] = field(default_factory=list)
	oob_scores: list[float] = field(default_factory=list)
	oob_improvements: list[float] = field(default_factory=list)

	def copy(self) -> Rounds:
		"""Rounds that can be continued without changing these."""
		return Rounds(
			list(self.trees),
			list(self.train_scores),
			list(self.oob_scores),
			list(self.oob_improvements),
		)


@dataclass(frozen=True)
class TrainingParams:
	"""Parameters of the rounds."""

	learning_rate: float
	subsample: float
	n_iter_no_change: int | None
	tol: float


def train(
	data: Samples,
	validation: Samples | None,
	objective: Objective,
	params: TrainingParams,
	seeds: list[int],
	new_tree: Callable[[int], DecisionTreeRegressor],
	rounds: Rounds,
	stops: Callable[[np.ndarray], bool],
) -> None:
	"""Add a round for each of the ``seeds``, until the scores or ``stops`` end the training."""
	patience = (
		None if params.n_iter_no_change is None else _Patience(params.n_iter_no_change, params.tol)
	)

	for seed in seeds:
		rng = np.random.default_rng(seed)
		current = objective.fitted_to(data)
		sampled = _drawn(len(data.y), params.subsample, rng)
		previous = rounds.oob_scores[-1] if rounds.oob_scores else np.nan
		if np.isnan(previous):
			previous = current.score(data, ~sampled)

		trees = _grown(data, current, sampled, new_tree, rng)
		data.add(trees, params.learning_rate)
		oob_score = current.score(data, ~sampled)

		rounds.trees.append(trees)
		rounds.train_scores.append(current.score(data, sampled))
		rounds.oob_scores.append(oob_score)
		rounds.oob_improvements.append(previous - oob_score)

		if stops(sampled):
			return
		if validation is not None and patience is not None:
			validation.add(trees, params.learning_rate)
			if patience.runs_out(current.score(validation)):
				return


class _Patience:
	def __init__(self, n_rounds: int, tol: float) -> None:
		self.recent = [np.inf] * n_rounds
		self.tol = tol

	def runs_out(self, score: float) -> bool:
		if score + self.tol >= max(self.recent):
			return True
		self.recent = [*self.recent[1:], score]

		return False


def _drawn(n_samples: int, subsample: float, rng: np.random.Generator) -> np.ndarray:
	if subsample == 1:
		return np.ones(n_samples, dtype=bool)

	sampled = np.zeros(n_samples, dtype=bool)
	sampled[rng.choice(n_samples, max(1, int(subsample * n_samples)), replace=False)] = True

	return sampled


def _grown(
	data: Samples,
	objective: Objective,
	sampled: np.ndarray,
	new_tree: Callable[[int], DecisionTreeRegressor],
	rng: np.random.Generator,
) -> list[DecisionTreeRegressor]:
	targets = objective.targets(data)
	weights = data.weights * sampled
	rows = np.flatnonzero(weights)
	trees = []

	for output, seed in enumerate(rng.integers(MAX_SEED, size=objective.n_outputs).tolist()):
		tree = new_tree(seed).fit(data.X, targets[:, output], weights)
		tree.tree_ = objective.with_leaf_values(tree.tree_, data, rows, output)
		trees.append(tree)

	return trees
