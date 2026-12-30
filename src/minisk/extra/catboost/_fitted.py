"""Result of a training, with what later calls must know of it."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_integer
from minisk.extra.catboost._data import Samples, as_samples, as_table
from minisk.extra.catboost._evaluation import History
from minisk.extra.catboost._metrics.traits import Task
from minisk.extra.catboost._parameters import CatBoostParams
from minisk.extra.catboost._trained_model import TrainedModel


@dataclass
class Fitted:
	"""All that training leaves in a model."""

	model: TrainedModel
	params: CatBoostParams
	loss_name: str | None
	task: Task
	# Conversion of targets to those that training takes.
	convert: Callable[[ArrayLike, int], np.ndarray]
	classes: np.ndarray | None
	multipliers: np.ndarray | None
	categorical: tuple[int, ...]
	n_features: int
	given: Mapping[str, Any]
	history: History
	eval_scores: list[np.ndarray]
	# Names of the features, and those that are still listed.
	names: list[str]
	listed: list[int]

	@property
	def n_trees(self) -> int:
		"""Number of trees."""
		return self.model.ensemble.n_rounds

	def new_samples(self, data: ArrayLike) -> tuple[Samples, bool]:
		"""Samples to predict, and whether they are a single one that was given as a row."""
		table = as_table(data, one_row=True)
		samples = as_samples(table, self.categorical)
		if samples.n_features != self.n_features:
			raise ValueError(f"Expected {self.n_features} features, got {samples.n_features}")
		self.model.bins.check(samples)

		return samples, np.ndim(data) == 1

	def tree_range(self, start: int, stop: int) -> tuple[int, int]:
		"""Checked first tree and end of the trees to use, where 0 stands for all of them."""
		return self.checked_range(start, as_integer("ntree_end", stop) or self.n_trees)

	def checked_range(self, start: int, stop: int) -> tuple[int, int]:
		"""First tree and end of the trees to use, of which there must be some."""
		start, stop = as_integer("ntree_start", start), as_integer("ntree_end", stop)
		if not 0 <= start < stop <= self.n_trees:
			raise ValueError(
				f"Empty or invalid tree range [{start}, {stop}) of {self.n_trees} trees"
			)

		return start, stop
