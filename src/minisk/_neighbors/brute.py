"""Search that compares every pair of samples."""

from collections.abc import Iterator

import numpy as np

from minisk._core.blocks import row_blocks
from minisk._distances.metric import Metric


def search_all(
	metric: Metric, x: np.ndarray, radius: float
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
	"""Samples and their neighbors, a block of samples at a time."""
	for rows in row_blocks(len(x), x.size):
		samples, neighbors = np.nonzero(metric.within(x[rows], x, radius))
		yield samples + rows.start, neighbors
