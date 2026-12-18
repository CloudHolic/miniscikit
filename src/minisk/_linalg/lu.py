"""LU decomposition with partial pivoting."""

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
