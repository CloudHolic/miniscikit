"""Search that skips the nodes too far from a sample."""

from collections.abc import Iterator

import numpy as np

from minisk._distances.blocks import MAX_VALUES, row_blocks
from minisk._distances.metric import Metric
from minisk._neighbors.bounds import Bounds
from minisk._neighbors.nodes import Nodes


def search_nodes(
	metric: Metric, X: np.ndarray, radius: float, nodes: Nodes, bounds: Bounds
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
	"""Samples and their neighbors, a block of samples at a time."""
	n_leaves = np.count_nonzero(nodes.children == -1)

	for block in row_blocks(len(X), n_leaves * X.shape[1]):
		samples = np.arange(block.start, block.stop)
		reached = np.zeros(len(samples), dtype=np.intp)

		while len(samples):
			near = bounds.gaps(X[samples], reached) <= radius
			samples, reached = samples[near], reached[near]
			children = nodes.children[reached]
			ends = children == -1
			yield from _search_leaves(metric, X, radius, nodes, samples[ends], reached[ends])

			samples = np.tile(samples[~ends], 2)
			reached = np.concatenate([children[~ends], children[~ends] + 1])


def _search_leaves(
	metric: Metric,
	X: np.ndarray,
	radius: float,
	nodes: Nodes,
	samples: np.ndarray,
	leaves: np.ndarray,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
	"""Neighbors of each sample in the leaf beside it."""
	sizes = nodes.stops[leaves] - nodes.starts[leaves]
	parts = np.cumsum(sizes) * X.shape[1] // MAX_VALUES

	for part in np.unique(parts):
		chosen = parts == part
		counts = sizes[chosen]
		firsts = np.repeat(nodes.starts[leaves[chosen]] - np.cumsum(counts) + counts, counts)
		candidates = nodes.order[firsts + np.arange(len(firsts))]
		repeated = np.repeat(samples[chosen], counts)
		near = metric.between(X[repeated], X[candidates]) <= radius
		yield repeated[near], candidates[near]
