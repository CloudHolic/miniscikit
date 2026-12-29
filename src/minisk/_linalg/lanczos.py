"""Partial decompositions by Lanczos iteration."""

from collections.abc import Callable

import numpy as np


def partial_svd(
	x: np.ndarray, k: int, *, tol: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""``k`` largest singular triplets by Golub-Kahan-Lanczos bidiagonalization."""
	if x.shape[0] < x.shape[1]:
		u, s, vt = partial_svd(x.T, k, tol=tol, rng=rng)
		return vt.T, s, u.T

	n_rows, n_cols = x.shape
	tiny = float(np.finfo(x.dtype).eps * np.linalg.norm(x))
	threshold = max(tol, float(np.finfo(x.dtype).eps))

	left = np.zeros((n_cols, n_rows), x.dtype)
	right = np.zeros((n_cols, n_cols), x.dtype)

	alpha = np.zeros(n_cols, x.dtype)
	beta = np.zeros(n_cols, x.dtype)

	start = rng.uniform(-1, 1, n_cols).astype(x.dtype)
	right[0] = start / np.linalg.norm(start)

	done = 0
	steps = min(max(2 * k + 1, 20), n_cols)

	while True:
		for j in range(done, steps):
			w = x @ right[j] - (beta[j - 1] * left[j - 1] if j else 0)
			alpha[j], left[j] = _extend(w, left[:j], tiny, rng)
			if j + 1 < n_cols:
				w = x.T @ left[j] - alpha[j] * right[j]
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


def top_eigenvectors(
	product: Callable[[np.ndarray], np.ndarray],
	known: np.ndarray,
	k: int,
	*,
	tol: float,
	max_steps: int,
	rng: np.random.Generator,
) -> np.ndarray:
	"""``k`` eigenvectors of a symmetric matrix after the ``known`` one, by largest eigenvalue."""
	n_most = min(max_steps, len(known) - 1)
	basis = known[np.newaxis]
	alpha, beta = np.empty(0), np.empty(0)
	tiny = float(np.finfo(np.float64).eps * np.linalg.norm(product(known)))
	following = _extend(rng.uniform(-1, 1, len(known)), basis, tiny, rng)[1]

	done = 0
	steps = min(max(2 * k + 1, 20), n_most)

	while True:
		basis = np.concatenate([basis, np.empty((steps - done, len(known)))])
		alpha = np.concatenate([alpha, np.empty(steps - done)])
		beta = np.concatenate([beta, np.zeros(steps - done)])

		for j in range(done, steps):
			basis[j + 1] = following
			w = product(following)
			alpha[j] = w @ following
			if j + 2 < len(known):
				beta[j], following = _extend(w, basis[: j + 2], tiny, rng)

		done = steps
		tridiagonal = np.diag(alpha) + np.diag(beta[:-1], 1) + np.diag(beta[:-1], -1)
		vectors = np.linalg.eigh(tridiagonal)[1][:, ::-1][:, :k]

		if done == n_most or np.all(np.abs(beta[-1] * vectors[-1]) <= tol):
			return basis[1:].T @ vectors

		steps = min(2 * steps, n_most)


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
