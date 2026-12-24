"""LU decomposition."""

import numpy as np

_BLOCK = 64


def pivoted_lower(a: np.ndarray) -> np.ndarray:
	"""P^T L of the partially pivoted LU decomposition PA = LU of a tall matrix."""
	n_rows, n_cols = a.shape
	work = a.copy()
	order = np.arange(n_rows)

	# Columns are factored in blocks so that most of the update is one matrix product.
	for start in range(0, n_cols, _BLOCK):
		end = min(start + _BLOCK, n_cols)
		for j in range(start, end):
			pivot = j + int(np.argmax(np.abs(work[j:, j])))

			work[[j, pivot]] = work[[pivot, j]]
			order[[j, pivot]] = order[[pivot, j]]

			if work[j, j] != 0:
				work[j + 1 :, j] /= work[j, j]
				work[j + 1 :, j + 1 : end] -= np.outer(work[j + 1 :, j], work[j, j + 1 : end])

		if end < n_cols:
			l_block = np.tril(work[start:end, start:end], -1) + np.eye(end - start, dtype=a.dtype)
			work[start:end, end:] = np.linalg.solve(l_block, work[start:end, end:])
			work[end:, end:] -= work[end:, start:end] @ work[start:end, end:]

	lower = np.tril(work, -1) + np.eye(n_rows, n_cols, dtype=a.dtype)

	return lower[np.argsort(order)]


def solve_fully_pivoted(a: np.ndarray, b: np.ndarray) -> np.ndarray:
	"""Solution of the square ``a x = b`` by LU with complete pivoting, 0 past the rank of ``a``."""
	n = len(a)
	work = a.astype(np.float64, copy=True)
	rhs = b.astype(np.float64, copy=True)
	columns = np.arange(n)

	for k in range(n):
		corner = np.abs(work[k:, k:])
		row, column = divmod(int(np.argmax(corner)), n - k)
		work[[k, k + row]] = work[[k + row, k]]
		rhs[[k, k + row]] = rhs[[k + row, k]]
		work[:, [k, k + column]] = work[:, [k + column, k]]
		columns[[k, k + column]] = columns[[k + column, k]]
		if work[k, k] == 0:
			break

		work[k + 1 :, k] /= work[k, k]
		work[k + 1 :, k + 1 :] -= np.outer(work[k + 1 :, k], work[k, k + 1 :])

	for i in range(1, n):
		rhs[i] -= work[i, :i] @ rhs[:i]

	# Pivots this small next to the largest are taken as 0, and their unknowns with them.
	pivots = np.abs(np.diag(work))
	rank = int((pivots > n * np.finfo(np.float64).eps * pivots.max()).sum()) if n else 0
	solution = np.zeros(n)
	for i in reversed(range(rank)):
		solution[i] = (rhs[i] - work[i, i + 1 : rank] @ solution[i + 1 : rank]) / work[i, i]

	found = np.zeros(n)
	found[columns] = solution

	return found
