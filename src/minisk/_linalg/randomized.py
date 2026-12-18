"""Randomized singular value decomposition."""

from typing import Literal

import numpy as np

from minisk._linalg.lu import pivoted_lower


def randomized_svd(
	X: np.ndarray,
	k: int,
	*,
	n_oversamples: int,
	n_iter: int,
	normalizer: Literal["none", "QR", "LU"],
	rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""Approximate the ``k`` largest singular triplets from a random sample of the range."""
	if X.shape[0] < X.shape[1]:
		u, s, vt = randomized_svd(
			X.T, k, n_oversamples=n_oversamples, n_iter=n_iter, normalizer=normalizer, rng=rng
		)
		return vt.T, s, u.T

	# More samples than columns cannot span more than the whole range.
	n_random = min(k + n_oversamples, X.shape[1])
	basis = X @ rng.standard_normal((X.shape[1], n_random)).astype(X.dtype)
	for _ in range(n_iter):
		basis = X @ _normalize(X.T @ _normalize(basis, normalizer), normalizer)

	basis = np.linalg.qr(basis)[0]
	u, s, vt = np.linalg.svd(basis.T @ X, full_matrices=False)

	return (basis @ u)[:, :k], s[:k], vt[:k]


def _normalize(basis: np.ndarray, normalizer: Literal["none", "QR", "LU"]) -> np.ndarray:
	if normalizer == "QR":
		return np.linalg.qr(basis)[0]
	if normalizer == "LU":
		return pivoted_lower(basis)

	return basis
