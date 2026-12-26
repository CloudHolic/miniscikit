"""Orders of the rows in which training sees them, with the raw scores of each."""

from dataclasses import dataclass
from math import ceil

import numpy as np

from minisk.extra.catboost._ctrs import OrderedCtrs, TrainingCtrs
from minisk.extra.catboost._parameters import CatBoostParams
from minisk.extra.catboost._target_rows import TargetRows

SMALL = 500


@dataclass
class Segment:
	"""Start of an order whose raw scores come from the leaf values of its first ``body`` rows."""

	rows: np.ndarray
	targets: TargetRows
	raw: np.ndarray
	body: int
	# The rows from here on judge the questions.
	judged_from: int


@dataclass(frozen=True, eq=False)
class Fold:
	"""Statistics of the categories in an order of the rows, and the segments of the order."""

	ctrs: OrderedCtrs
	segments: list[Segment]


def training_folds(
	ctrs: TrainingCtrs,
	orders: list[np.ndarray],
	last: np.ndarray,
	targets: TargetRows,
	raw: np.ndarray,
	params: CatBoostParams,
) -> tuple[list[Fold], Fold]:
	"""Folds that settle the structures of the trees, and the one that gives the leaves."""
	averaging = _whole_fold(OrderedCtrs(ctrs, last), targets, raw)
	if params.boosting_type == "Ordered":
		folds = [
			_ordered_fold(OrderedCtrs(ctrs, order), targets, raw, params.fold_len_multiplier)
			for order in orders
		]
	else:
		folds = [
			averaging if order is last else _whole_fold(OrderedCtrs(ctrs, order), targets, raw)
			for order in orders
		]

	return folds, averaging


def _whole_fold(ctrs: OrderedCtrs, targets: TargetRows, raw: np.ndarray) -> Fold:
	"""Fold with the single segment of all the rows, which judge the questions themselves."""
	rows = np.arange(len(raw))

	return Fold(ctrs, [Segment(rows, targets, raw.copy(), len(rows), 0)])


def _ordered_fold(
	ctrs: OrderedCtrs, targets: TargetRows, raw: np.ndarray, multiplier: float
) -> Fold:
	"""Fold with segments that grow by ``multiplier``, judged by the rows past their bodies."""
	n_rows, groups = len(raw), targets.groups
	ends = np.arange(n_rows) + 1 if groups is None else _group_ends(groups.codes[ctrs.order])
	body = int(ends[0 if n_rows <= SMALL else min(n_rows // 50, 100) - 1])
	segments = []
	while not segments or body < n_rows:
		stop = int(ends[min(ceil(body * float(np.float32(multiplier))), n_rows) - 1])
		rows = ctrs.order[:stop]
		segments.append(Segment(rows, targets.rows(rows), raw[rows], body, body))
		body = stop

	return Fold(ctrs, segments)


def _group_ends(codes: np.ndarray) -> np.ndarray:
	"""Number of rows up to the end of the group of each row, where groups are runs of codes."""
	last = np.flatnonzero(np.diff(codes, append=-1))

	return last[np.searchsorted(last, np.arange(len(codes)))] + 1
