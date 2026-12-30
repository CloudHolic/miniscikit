"""XGBoost Ranker."""

from collections.abc import Sequence
from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.columns import squeezed
from minisk.extra.xgboost._data import as_target_columns
from minisk.extra.xgboost._evaluation import EvalSet, paired_eval_sets
from minisk.extra.xgboost._group_data import QueryGroups, as_query_groups
from minisk.extra.xgboost._model import XGBBase


class XGBRanker(XGBBase):
	"""XGBoost Ranker."""

	def __init__(self, *, objective: str = "rank:ndcg", **kwargs: Any) -> None:
		super().__init__(objective=objective, **kwargs)

	def fit(
		self,
		x: ArrayLike,
		y: ArrayLike,
		*,
		group: ArrayLike | None = None,
		qid: ArrayLike | None = None,
		sample_weight: ArrayLike | None = None,
		base_margin: ArrayLike | None = None,
		eval_set: EvalSet | None = None,
		eval_group: Sequence[ArrayLike | None] | None = None,
		eval_qid: Sequence[ArrayLike | None] | None = None,
		sample_weight_eval_set: Sequence[ArrayLike | None] | None = None,
		base_margin_eval_set: Sequence[ArrayLike | None] | None = None,
	) -> Self:
		"""Fit the trees to the order of the samples in each group, with a weight per group."""
		samples = np.asarray(x)
		query = as_query_groups(group, qid, sample_weight, len(samples))
		queries = _eval_queries(eval_set, eval_group, eval_qid, sample_weight_eval_set)
		eval_weights = [found.row_weights for found in queries]
		self._fit(
			samples,
			_as_label_column(y, len(samples)),
			kind="ranking",
			n_classes=0,
			sample_weight=query.row_weights,
			base_margin=base_margin,
			eval_sets=paired_eval_sets(eval_set, eval_weights, base_margin_eval_set, queries),
			query=query,
		)

		return self

	def predict(
		self,
		x: ArrayLike,
		*,
		output_margin: bool = False,
		validate_features: bool = True,
		base_margin: ArrayLike | None = None,
		iteration_range: tuple[int, int] | None = None,
	) -> np.ndarray:
		"""Score of each sample, by which those of a group are ranked, as float32."""
		return squeezed(self._margins(x, base_margin, iteration_range)).astype(np.float32)

	def score(
		self,
		x: ArrayLike,
		y: ArrayLike,
		*,
		group: ArrayLike | None = None,
		qid: ArrayLike | None = None,
	) -> float:
		"""Value of the last metric of the training for the ranks of these samples."""
		margins = self._margins(x, None, None)
		labels = _as_label_column(y, len(margins))
		query = as_query_groups(group, qid, None, len(margins))
		metrics = self._evaluation.metrics
		if not metrics:
			raise ValueError("score needs eval_metric when the default metric is disabled")

		return metrics[-1].value(labels, margins, query.row_weights, query)


def _as_label_column(y: ArrayLike, n_samples: int) -> np.ndarray:
	labels = as_target_columns(y, n_samples)
	if labels.shape[1] != 1:
		raise ValueError("multi-output for LTR is not yet supported.")

	return labels


def _eval_queries(
	eval_set: EvalSet | None,
	groups: Sequence[ArrayLike | None] | None,
	qids: Sequence[ArrayLike | None] | None,
	weights: Sequence[ArrayLike | None] | None,
) -> list[QueryGroups]:
	"""Groups of each evaluation set."""
	sets = list(eval_set or [])
	columns = []
	for name, given in (
		("eval_group", groups),
		("eval_qid", qids),
		("sample_weight_eval_set", weights),
	):
		values = [None] * len(sets) if given is None else list(given)
		if len(values) != len(sets):
			raise ValueError(
				f"{name}'s length does not equal `eval_set`'s length, "
				f"expecting {len(sets)}, got {len(values)}"
			)
		columns.append(values)

	return [
		as_query_groups(group, qid, weight, len(np.asarray(x)))
		for (x, _), group, qid, weight in zip(sets, *columns, strict=True)
	]
