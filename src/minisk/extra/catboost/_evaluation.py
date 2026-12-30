"""Evaluation of a model while it is trained, which finds its best iteration."""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from minisk.extra.catboost._data import TrainingData, as_samples, as_table, training_data
from minisk.extra.catboost._group_data import as_groups
from minisk.extra.catboost._labels import Labels
from minisk.extra.catboost._metrics.metric import Metrics
from minisk.extra.catboost._parameters import CatBoostParams
from minisk.extra.catboost._target_rows import GroupData, TargetRows

type EvalSets = tuple[ArrayLike, ArrayLike] | list[tuple[ArrayLike, ArrayLike]]
type EvalMetric = str | object

# What a rise of the metric is still worth one iteration later.
DECAY = 0.99


@dataclass(frozen=True)
class ScoredSet:
	"""Targets of a set of samples with the raw scores that training updates in place."""

	name: str
	targets: TargetRows
	raw: np.ndarray


@dataclass(frozen=True)
class History:
	"""Metrics of each set by their names, one value for each iteration that was evaluated."""

	values: dict[str, dict[str, list[float]]]
	best_scores: dict[str, dict[str, float]]
	best_iteration: int | None


class Evaluation:
	"""Metrics after each iteration, of which one on the last evaluation set is decisive."""

	def __init__(
		self,
		training: ScoredSet,
		others: list[ScoredSet],
		metrics: Metrics,
		params: CatBoostParams,
	) -> None:
		self.training = training
		self.others = others
		self.metrics = metrics
		self.params = params
		self.values: dict[str, dict[str, list[float]]] = {
			scored.name: {} for scored in (training, *others)
		}
		self.progress = _Progress(params)

	def record(self, index: int) -> bool:
		"""Compute the metrics after iteration ``index``, and tell whether training must stop."""
		params, detects = self.params, self.progress.detects and bool(self.others)
		is_due = index % params.metric_period == 0 or index + 1 == params.iterations
		for scored in (self.training, *self.others):
			for metric in self.metrics.recorded:
				if scored is self.training and not metric.on_training:
					continue
				decides = metric is self.metrics.decisive and scored in self.others[-1:]
				if not (is_due or (decides and detects)):
					continue
				value = metric.value(scored.targets, scored.raw)
				self.values[scored.name].setdefault(metric.name, []).append(value)
				if decides:
					self.progress.add(index, metric.merit(value))

		return detects and self.progress.is_over(index)

	def n_kept(self, n_trees: int) -> int:
		"""Number of trees of the best model, out of the ``n_trees`` that were made."""
		best = self.progress.best_allowed
		if not self.params.use_best_model or best is None:
			return n_trees

		return best + 1

	def history(self) -> History:
		"""All that was recorded, with the best value of each metric."""
		by_name = {metric.name: metric for metric in self.metrics.recorded}
		best_scores = {
			scored: {name: max(values, key=by_name[name].merit) for name, values in found.items()}
			for scored, found in self.values.items()
		}

		return History(self.values, best_scores, self.progress.best)


def evaluation_pairs(eval_set: EvalSets | None) -> list[tuple[ArrayLike, ArrayLike]]:
	"""Samples and targets of each evaluation set."""
	pairs = [eval_set] if isinstance(eval_set, tuple) else eval_set
	if pairs is None:
		return []
	if not isinstance(pairs, list) or not all(isinstance(pair, tuple) for pair in pairs):
		raise ValueError(
			f"Invalid type of 'eval_set': {type(eval_set)}, while expected (x, y) or a list thereof"
		)
	for pair in pairs:
		if len(pair) != 2 or any(part is None for part in pair):
			raise ValueError(f"'eval_set' must consist of pairs (x, y), got {len(pair)} parts")

	return pairs


def evaluation_sets(
	pairs: list[tuple[ArrayLike, ArrayLike]],
	group_ids: list[ArrayLike | None],
	labels: Labels,
	categorical: tuple[int, ...],
	n_features: int,
) -> dict[str, TrainingData]:
	"""Evaluation sets by the names under which their metrics are recorded."""
	found = {}

	for number, ((x, y), group_id) in enumerate(zip(pairs, group_ids, strict=True)):
		name = "validation" if len(pairs) == 1 else f"validation_{number}"
		samples = as_samples(as_table(x, one_row=False), categorical)
		if samples.n_features != n_features:
			raise ValueError(
				f"Training data have {n_features} features, but {name} has {samples.n_features}"
			)

		targets = labels.convert(y, len(samples))
		if targets.shape[1] != labels.targets.shape[1]:
			raise ValueError(
				f"Training data have {labels.targets.shape[1]} targets, but {name} has "
				f"{targets.shape[1]}"
			)

		groups = as_groups("eval_group_id", group_id, len(samples))
		found[name] = training_data(
			samples, targets, None, labels.multipliers, None, GroupData(groups)
		)

	return found


class _Progress:
	"""Best iteration so far, and whether the iterations after it are in vain."""

	def __init__(self, params: CatBoostParams) -> None:
		self.params = params
		self.detects = params.od_type == "Iter" or (
			params.od_type == "IncToDec" and params.od_pval > 0
		)
		self.merits: list[float] = []
		self.best: int | None = None
		# Best of the iterations that leave as many trees as there must be.
		self.best_allowed: int | None = None
		self._highest = self._highest_allowed = -math.inf

	def add(self, index: int, merit: float) -> None:
		self.merits.append(merit)
		if self.best is None or merit > self._highest:
			self.best, self._highest = index, merit
		if index + 1 < self.params.best_model_min_trees:
			return
		if self.best_allowed is None or merit > self._highest_allowed:
			self.best_allowed, self._highest_allowed = index, merit

	def is_over(self, index: int) -> bool:
		if self.best is None or index - self.best < self.params.od_wait:
			return False

		return self.params.od_type == "Iter" or self._chance() < self.params.od_pval

	def _chance(self) -> float:
		"""Chance that the fall since the highest merit is part of a rise."""
		merits = np.array(self.merits)
		highest_after = np.maximum.accumulate(merits[::-1])[::-1]
		ages = np.arange(len(merits))[::-1]
		rise = (DECAY**ages * (highest_after - merits)).max()

		return math.exp(-0.5 * (merits.max() - merits[-1]) / rise) if rise else 0.0
