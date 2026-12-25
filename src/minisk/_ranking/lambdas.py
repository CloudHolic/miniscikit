"""Slopes of the pairs of a ranking and their sums on the rows."""

import numpy as np

from minisk._core.numeric import sigmoid
from minisk._ranking.groups import Groups
from minisk._ranking.pairs import Pairs

SMALLEST_GAP = 0.01


def scaled_by_gaps(
	changes: np.ndarray, groups: Groups, pairs: Pairs, scores: np.ndarray
) -> np.ndarray:
	"""The ``changes`` made smaller for scores far apart, in groups whose scores are not all one."""
	varying = groups.varying(scores)[groups.codes[pairs.winners]]

	return np.where(varying, changes / (SMALLEST_GAP + np.abs(pairs.gaps(scores))), changes)


def pair_slopes(changes: np.ndarray, gaps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	"""Size of the first derivative and the second one of the logistic loss of each pair."""
	slopes = changes * sigmoid(-gaps)

	return slopes, slopes * sigmoid(gaps)


def row_slopes(
	pairs: Pairs, slopes: np.ndarray, curvatures: np.ndarray, n_rows: int
) -> tuple[np.ndarray, np.ndarray]:
	"""Gradient and Hessian of each row, from those of the pairs that it is in."""
	wins, losses = (np.bincount(rows, slopes, n_rows) for rows in (pairs.winners, pairs.losers))
	hessians = np.bincount(pairs.winners, curvatures, n_rows)
	hessians += np.bincount(pairs.losers, curvatures, n_rows)

	return losses - wins, hessians


def damping(groups: Groups, pairs: Pairs, slopes: np.ndarray) -> np.ndarray:
	"""Factor of each group that keeps the sum of its slopes from growing with its pairs."""
	totals = 2 * np.bincount(groups.codes[pairs.winners], slopes, len(groups))
	logs = np.log1p(totals) / np.log(2)

	return np.divide(logs, totals, out=np.ones(len(groups)), where=totals > 0)
