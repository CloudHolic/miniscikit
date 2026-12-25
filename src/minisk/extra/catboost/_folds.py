"""Orders of the rows in which training sees them, with the raw scores of each."""

from dataclasses import dataclass
from math import ceil

import numpy as np

from minisk._ranking.groups import Groups
from minisk.extra.catboost._ctrs import OrderedCtrs

SMALL = 500


@dataclass
class Segment:
	"""Start of an order whose raw scores come from the leaf values of its first ``body`` rows."""

	rows: np.ndarray
	raw: np.ndarray
	body: int
	# The rows from here on judge the questions.
	judged_from: int


@dataclass(frozen=True, eq=False)
class Fold:
	"""Statistics of the categories in an order of the rows, and the segments of the order."""

	ctrs: OrderedCtrs
	segments: list[Segment]


def whole_fold(ctrs: OrderedCtrs, raw: np.ndarray) -> Fold:
	"""Fold with the single segment of all the rows, which judge the questions themselves."""
	rows = np.arange(len(raw))

	return Fold(ctrs, [Segment(rows, raw.copy(), len(rows), 0)])


def ordered_fold(
	ctrs: OrderedCtrs, raw: np.ndarray, multiplier: float, groups: Groups | None
) -> Fold:
	"""Fold with segments that grow by ``multiplier``, judged by the rows past their bodies."""
	n_rows = len(raw)
	ends = np.arange(n_rows) + 1 if groups is None else _group_ends(groups.codes[ctrs.order])
	body = int(ends[0 if n_rows <= SMALL else min(n_rows // 50, 100) - 1])
	segments = []
	while not segments or body < n_rows:
		stop = int(ends[min(ceil(body * float(np.float32(multiplier))), n_rows) - 1])
		rows = ctrs.order[:stop]
		segments.append(Segment(rows, raw[rows], body, body))
		body = stop

	return Fold(ctrs, segments)


def _group_ends(codes: np.ndarray) -> np.ndarray:
	"""Number of rows up to the end of the group of each row, where groups are runs of codes."""
	last = np.flatnonzero(np.diff(codes, append=-1))

	return last[np.searchsorted(last, np.arange(len(codes)))] + 1
