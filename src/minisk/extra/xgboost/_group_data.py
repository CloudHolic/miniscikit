"""Groups of the samples to rank, and the labels and scores compared within them."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_single, as_whole_numbers
from minisk._ranking.gains import exponential_gains
from minisk._ranking.groups import Groups
from minisk.extra.xgboost._data import as_sample_weights

MAX_DEGREE = 31


@dataclass(frozen=True)
class QueryGroups:
	"""Groups of the samples to rank with a weight for each, and whether those were given."""

	groups: Groups
	weights: np.ndarray
	weighted: bool

	@property
	def row_weights(self) -> np.ndarray:
		"""Weight of the group of each sample."""
		return self.weights[self.groups.codes]


def as_query_groups(
	group: ArrayLike | None,
	qid: ArrayLike | None,
	sample_weight: ArrayLike | None,
	n_samples: int,
) -> QueryGroups:
	"""Groups given by their sizes or by the query of each sample, with a weight for each."""
	if group is not None and qid is not None:
		raise ValueError("Only one of `group` and `qid` can be given")
	if group is not None:
		sizes = as_whole_numbers("group", group, low=1).astype(np.int64)
		codes = np.repeat(np.arange(len(sizes)), sizes)
	elif qid is not None:
		codes = _codes_of_queries(qid)
	else:
		raise ValueError("Either `group` or `qid` is required for ranking task")
	if len(codes) != n_samples:
		raise ValueError(
			f"Invalid query group structure. The groups have {len(codes)} rows in all, "
			f"but the data has {n_samples}."
		)

	groups = Groups(codes)
	if sample_weight is not None and np.shape(sample_weight) != (len(groups),):
		raise ValueError(
			"Size of weight must equal to the number of query groups when ranking group is used."
		)

	weights = as_sample_weights(sample_weight, len(groups))

	return QueryGroups(groups, weights, sample_weight is not None)


def as_gains(labels: np.ndarray, *, exponential: bool) -> np.ndarray:
	"""Gain of each relevance degree, which is the degree itself unless ``exponential``."""
	if not exponential:
		if (labels < 0).any():
			raise ValueError("Relevance degrees must be non-negative")

		return labels

	if (labels < 0).any() or (labels != np.floor(labels)).any():
		raise ValueError(
			"When using relevance degree as target, label must be either 0 or positive integer."
		)
	if (labels > MAX_DEGREE).any():
		raise ValueError(
			f"Relevance degrees must be at most {MAX_DEGREE} when the exponential NDCG gain "
			"function is used. Set `ndcg_exp_gain` to False to use custom gains."
		)

	return exponential_gains(labels)


def as_ranking_scores(margins: np.ndarray) -> np.ndarray:
	"""Scores of a single column as float32 values in float64."""
	# Equal scores keep the order of the samples, which rounding errors of float64 sums would break.
	return as_single(margins[:, 0])


def check_relevance(name: str, labels: np.ndarray) -> None:
	"""Raise an error if a label is not 0 or 1."""
	if not np.isin(labels, (0, 1)).all():
		raise ValueError(f"{name} can only be used with binary labels.")


def _codes_of_queries(qid: ArrayLike) -> np.ndarray:
	queries = as_whole_numbers("qid", qid)
	if (queries[1:] < queries[:-1]).any():
		raise ValueError("`qid` must be sorted in non-decreasing order along with data.")

	return np.cumsum(np.diff(queries, prepend=queries[:1]) != 0)
