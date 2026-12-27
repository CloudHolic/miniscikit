"""Division of samples into nodes of nearby ones."""

from collections.abc import Iterator

import numpy as np


class Nodes:
	"""Binary tree whose nodes split at the median of their widest feature."""

	def __init__(self, x: np.ndarray, leaf_size: int) -> None:
		self.order = np.arange(len(x))
		starts, stops, children = [0], [len(x)], []

		while len(children) < len(starts):
			start, stop = starts[len(children)], stops[len(children)]
			rows = self.order[start:stop]
			spreads = np.ptp(x[rows], axis=0)
			if len(rows) <= leaf_size or not spreads.any():
				children.append(-1)
				continue

			middle = len(rows) // 2
			self.order[start:stop] = rows[np.argpartition(x[rows, spreads.argmax()], middle)]
			children.append(len(starts))
			starts += [start, start + middle]
			stops += [start + middle, stop]

		self.starts = np.array(starts)
		self.stops = np.array(stops)
		# The left child of each node, right before the right one, or -1 for a leaf.
		self.children = np.array(children)

	def members(self) -> Iterator[np.ndarray]:
		"""Rows of the samples in each node."""
		for start, stop in zip(self.starts, self.stops, strict=True):
			yield self.order[start:stop]
