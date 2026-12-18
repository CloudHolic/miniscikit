"""Partial decompositions by Lanczos iteration."""

import numpy as np


def partial_svd(
	X: np.ndarray, k: int, *, tol: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""``k`` largest singular triplets by Golub-Kahan-Lanczos bidiagonalization."""
	if X.shape[0] < X.shape[1]:
		u, s, vt = partial_svd(X.T, k, tol=tol, rng=rng)
		return vt.T, s, u.T

	n_rows, n_cols = X.shape
	tiny = float(np.finfo(X.dtype).eps * np.linalg.norm(X))
	threshold = max(tol, float(np.finfo(X.dtype).eps))

	left = np.zeros((n_cols, n_rows), X.dtype)
	right = np.zeros((n_cols, n_cols), X.dtype)

	alpha = np.zeros(n_cols, X.dtype)
	beta = np.zeros(n_cols, X.dtype)

	start = rng.uniform(-1, 1, n_cols).astype(X.dtype)
	right[0] = start / np.linalg.norm(start)

	done = 0
	steps = min(max(2 * k + 1, 20), n_cols)

	while True:
		for j in range(done, steps):
			w = X @ right[j] - (beta[j - 1] * left[j - 1] if j else 0)
			alpha[j], left[j] = _extend(w, left[:j], tiny, rng)
			if j + 1 < n_cols:
				w = X.T @ left[j] - alpha[j] * right[j]
				beta[j], right[j + 1] = _extend(w, right[: j + 1], tiny, rng)

		done = steps
		bidiagonal = np.diag(alpha[:steps]) + np.diag(beta[: steps - 1], 1)
		p, s, qt = np.linalg.svd(bidiagonal)

		# X V = U B holds exactly, so the only error is beta times the last row of the left vectors.
		residual = np.abs(beta[steps - 1] * p[-1, :k])
		if steps == n_cols or np.all(residual <= threshold * s[0]):
			break

		steps = min(2 * steps, n_cols)

	return left[:steps].T @ p[:, :k], s[:k], qt[:k] @ right[:steps]


def _extend(
	w: np.ndarray, basis: np.ndarray, tiny: float, rng: np.random.Generator
) -> tuple[float, np.ndarray]:
	w = _orthogonalize(w, basis)
	norm = float(np.linalg.norm(w))
	if norm > tiny:
		return norm, w / norm

	# The Krylov space is exhausted, so continue with any direction outside it.
	w = _orthogonalize(rng.uniform(-1, 1, len(w)).astype(w.dtype), basis)

	return 0.0, w / np.linalg.norm(w)


def _orthogonalize(w: np.ndarray, basis: np.ndarray) -> np.ndarray:
	# A second pass removes what rounding left after the first.
	for _ in range(2):
		w = w - basis.T @ (basis @ w)

	return w
