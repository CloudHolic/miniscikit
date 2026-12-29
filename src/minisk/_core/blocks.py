"""Division of large computations into blocks that fit in memory."""

from collections.abc import Iterator

# Largest number of values in one temporary array.
MAX_VALUES = 2**23


def row_blocks(n_rows: int, width: int, max_values: int = MAX_VALUES) -> Iterator[slice]:
	"""Slices of the rows, each of which needs ``width`` values in a temporary array."""
	size = max(1, max_values // width)

	for start in range(0, n_rows, size):
		yield slice(start, min(start + size, n_rows))
