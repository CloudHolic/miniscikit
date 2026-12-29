"""Linear equations with triangular matrices."""

import numpy as np

_BLOCK = 64


def solve_lower(lower: np.ndarray, right: np.ndarray) -> np.ndarray:
	"""Solution ``x`` of ``lower @ x = right`` for one or more columns."""
	size = len(lower)
	if size <= _BLOCK:
		return np.linalg.solve(lower, right)

	# Halving leaves almost all of the work to matrix products.
	half = size // 2
	top = solve_lower(lower[:half, :half], right[:half])
	bottom = solve_lower(lower[half:, half:], right[half:] - lower[half:, :half] @ top)

	return np.concatenate([top, bottom])


def solve_upper(upper: np.ndarray, right: np.ndarray) -> np.ndarray:
	"""Solution ``x`` of ``upper @ x = right`` for one or more columns."""
	# Reversing the order of the unknowns and the equations makes the matrix lower triangular.
	return solve_lower(upper[::-1, ::-1], right[::-1])[::-1]


def solve_factored(lower: np.ndarray, right: np.ndarray) -> np.ndarray:
	"""Solution for the matrix of which ``lower`` is the Cholesky factor."""
	return solve_upper(lower.T, solve_lower(lower, right))


def invert_lower(lower: np.ndarray) -> np.ndarray:
	"""Inverse of a lower triangular matrix, which is lower triangular too."""
	size = len(lower)
	if size <= _BLOCK:
		return np.tril(np.linalg.inv(lower))

	half = size // 2
	top, bottom = invert_lower(lower[:half, :half]), invert_lower(lower[half:, half:])
	inverse = np.zeros_like(lower)
	inverse[:half, :half] = top
	inverse[half:, half:] = bottom
	inverse[half:, :half] = -bottom @ (lower[half:, :half] @ top)

	return inverse
