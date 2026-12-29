"""Nested cells that stand for the points inside them."""

import numpy as np

DEPTH = 20
GROUP_SIZE = 64


class Cells:
	"""Square cells, each split into halves along every axis until it holds one point."""

	starts: np.ndarray
	stops: np.ndarray
	widths: np.ndarray
	first_children: np.ndarray
	last_children: np.ndarray

	def __init__(self, points: np.ndarray) -> None:
		n_axes = points.shape[1]
		lowest = points.min(axis=0)
		width = float((points.max(axis=0) - lowest).max()) or 1.0

		codes = _interleaved((points - lowest) / width)
		self.order = np.argsort(codes, kind="stable")
		self.points = points[self.order]
		self._split(codes[self.order], width, n_axes)

		shifted = (self.points - lowest).astype(np.float64)
		sums = np.concatenate([np.zeros((1, n_axes)), np.cumsum(shifted, axis=0)])
		self.counts = self.stops - self.starts
		self.centers = (sums[self.stops] - sums[self.starts]) / self.counts[:, np.newaxis] + lowest
		# The similarity of a point to itself is exactly 1 only if its cell has the same position.
		single = self.counts == 1
		self.centers[single] = self.points[self.starts[single]]

	def _split(self, codes: np.ndarray, width: float, n_axes: int) -> None:
		starts, stops = np.array([0]), np.array([len(codes)])
		levels = [(starts, stops, np.array([width]))]
		first_children, last_children = [], []
		n_cells = 1

		for level in range(1, DEPTH + 1):
			splits = stops - starts > 1
			if not splits.any():
				break

			prefixes = codes >> (n_axes * (DEPTH - level))
			edges = np.flatnonzero(np.diff(prefixes, prepend=-1, append=-1))
			parents = np.searchsorted(starts, edges[:-1], side="right") - 1
			inside = (parents >= 0) & (edges[:-1] < stops[parents]) & splits[parents]
			parents = parents[inside]

			ends = n_cells + np.cumsum(np.bincount(parents, minlength=len(starts)))
			first_children.append(np.concatenate([[n_cells], ends[:-1]]))
			last_children.append(ends)

			starts, stops = edges[:-1][inside], edges[1:][inside]
			levels.append((starts, stops, np.full(len(starts), width / 2**level)))
			n_cells += len(starts)

		first_children.append(np.full(len(starts), n_cells))
		last_children.append(np.full(len(starts), n_cells))
		self.starts, self.stops, self.widths = map(np.concatenate, zip(*levels, strict=True))
		self.first_children = np.concatenate(first_children)
		self.last_children = np.concatenate(last_children)

	def views(self, angle: float) -> tuple[np.ndarray, np.ndarray]:
		"""Where each group of points begins in the list of the cells that it sees, and the list."""
		starts = np.arange(0, len(self.points), GROUP_SIZE)
		stops = np.minimum(starts + GROUP_SIZE, len(self.points))
		lowest = np.minimum.reduceat(self.points, starts)
		highest = np.maximum.reduceat(self.points, starts)

		seen_by, seen = [], []
		groups, cells = np.arange(len(starts)), np.zeros(len(starts), dtype=np.intp)
		while len(groups):
			centers = self.centers[cells]
			gaps = np.maximum(np.maximum(lowest[groups] - centers, centers - highest[groups]), 0)
			small = self.widths[cells] ** 2 < angle**2 * np.vecdot(gaps, gaps)
			# A cell that shares points with the group would push them away from themselves.
			apart = (self.stops[cells] <= starts[groups]) | (self.starts[cells] >= stops[groups])
			whole = self.first_children[cells] == self.last_children[cells]
			whole |= small & apart
			seen_by.append(groups[whole])
			seen.append(cells[whole])

			groups, cells = groups[~whole], cells[~whole]
			counts = self.last_children[cells] - self.first_children[cells]
			groups = np.repeat(groups, counts)
			offsets = np.repeat(self.last_children[cells] - np.cumsum(counts), counts)
			cells = offsets + np.arange(len(groups))

		owners = np.concatenate(seen_by)
		order = np.argsort(owners, kind="stable")
		edges = np.searchsorted(owners[order], np.arange(len(starts) + 1))

		return edges, np.concatenate(seen)[order]


def _interleaved(places: np.ndarray) -> np.ndarray:
	"""Numbers that sort points in the unit cube by the nested cells that hold them."""
	steps = np.minimum(places * 2.0**DEPTH, 2**DEPTH - 1).astype(np.int64)
	n_axes = places.shape[1]
	codes = np.zeros(len(places), dtype=np.int64)
	for axis in range(n_axes):
		for bit in range(DEPTH):
			codes |= ((steps[:, axis] >> bit) & 1) << (bit * n_axes + axis)

	return codes
