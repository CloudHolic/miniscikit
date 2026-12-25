"""Metrics of the ranking in each group, averaged over the groups."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import ClassVar

import numpy as np

from minisk._ranking.gains import average_precisions, discounted_gains, ideal_gains
from minisk._ranking.groups import Groups
from minisk.extra.lightgbm._data import check_degrees
from minisk.extra.lightgbm._objectives import RANKING, LGBMObjective
from minisk.extra.lightgbm._parameters import LGBMParams

NAMES = {
	**dict.fromkeys(("ndcg", *RANKING), "ndcg"),
	**dict.fromkeys(("map", "mean_average_precision"), "map"),
}


@dataclass(frozen=True)
class RankingMetric:
	"""Metric of the first rows of each group with the same uses as a ``Metric``."""

	name: str
	function: Callable[[np.ndarray, np.ndarray, Groups], np.ndarray]
	n_degrees: int | None
	maximize: ClassVar[bool] = True
	uses_raw_scores: ClassVar[bool] = True

	def check(self, labels: np.ndarray, weights: np.ndarray | None, groups: Groups | None) -> None:
		"""Raise an error if the metric is not defined for these labels or without groups."""
		if groups is None:
			raise ValueError(f"The {self.name} metric requires query information")
		if self.n_degrees is not None:
			check_degrees(labels, self.n_degrees)

	def value(
		self,
		labels: np.ndarray,
		predictions: np.ndarray,
		weights: np.ndarray,
		groups: Groups | None,
	) -> float:
		"""Mean over the groups, each weighing as much as its mean sample."""
		if groups is None:
			raise ValueError(f"The {self.name} metric requires query information")

		values = self.function(labels, predictions[:, 0], groups)
		shares = groups.sums(weights) / groups.sizes

		return float(shares @ values / shares.sum())


def ranking_metrics_for(
	name: str, params: LGBMParams, objective: LGBMObjective
) -> list[RankingMetric]:
	"""Metric with any of its names at each of the places asked for, or none for other names."""
	if name not in NAMES:
		return []
	if objective.n_outputs > 1:
		raise ValueError("Multiclass objective and metrics don't match")

	if NAMES[name] == "map":
		return [RankingMetric(f"map@{top}", partial(_map, top=top), None) for top in params.eval_at]

	gains = params.label_gain

	return [
		RankingMetric(f"ndcg@{top}", partial(_ndcg, top=top, label_gain=gains), len(gains))
		for top in params.eval_at
	]


def _ndcg(
	labels: np.ndarray, scores: np.ndarray, groups: Groups, *, top: int, label_gain: np.ndarray
) -> np.ndarray:
	gains = label_gain[labels.astype(np.intp)]
	ideal = ideal_gains(groups, gains, top)
	found = discounted_gains(groups, gains, groups.places(groups.order(scores)), top)

	return np.divide(found, ideal, out=np.ones(len(groups)), where=ideal > 0)


def _map(labels: np.ndarray, scores: np.ndarray, groups: Groups, *, top: int) -> np.ndarray:
	relevant = (labels > 0.5).astype(np.float64)
	precisions = average_precisions(groups, relevant, groups.order(scores), top)

	return np.where(groups.sums(relevant) > 0, precisions, 1.0)
