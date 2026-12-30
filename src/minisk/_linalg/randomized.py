"""Randomized singular value decomposition."""

from typing import Literal

import numpy as np

from minisk._linalg.lu import pivoted_lower


def randomized_svd(
	x: np.ndarray,
	k: int,
	*,
	n_oversamples: int,
	n_iter: int,
	normalizer: Literal["none", "QR", "LU"],
	rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""Approximately the ``k`` largest singular triplets, from a random sample of the range."""
	if x.shape[0] < x.shape[1]:
		u, s, vt = randomized_svd(
			x.T, k, n_oversamples=n_oversamples, n_iter=n_iter, normalizer=normalizer, rng=rng
		)
		return vt.T, s, u.T

	# More samples than columns cannot span more than the whole range.
	n_random = min(k + n_oversamples, x.shape[1])
	basis = x @ rng.standard_normal((x.shape[1], n_random)).astype(x.dtype)
	for _ in range(n_iter):
		basis = x @ _normalize(x.T @ _normalize(basis, normalizer), normalizer)

	basis = np.linalg.qr(basis)[0]
	u, s, vt = np.linalg.svd(basis.T @ x, full_matrices=False)

	return (basis @ u)[:, :k], s[:k], vt[:k]


def _normalize(basis: np.ndarray, normalizer: Literal["none", "QR", "LU"]) -> np.ndarray:
	if normalizer == "QR":
		return np.linalg.qr(basis)[0]
	if normalizer == "LU":
		return pivoted_lower(basis)

	return basis
