"""Orders of the rows in which training sees them, with the raw scores of each."""

from dataclasses import dataclass
from math import ceil

import numpy as np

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


def ordered_fold(ctrs: OrderedCtrs, raw: np.ndarray, multiplier: float) -> Fold:
	"""Fold with segments that grow by ``multiplier``, judged by the rows past their bodies."""
	n_rows = len(raw)
	body = 1 if n_rows <= SMALL else min(n_rows // 50, 100)
	segments = []
	while not segments or body < n_rows:
		stop = min(ceil(body * float(np.float32(multiplier))), n_rows)
		rows = ctrs.order[:stop]
		segments.append(Segment(rows, raw[rows], body, body))
		body = stop

	return Fold(ctrs, segments)
