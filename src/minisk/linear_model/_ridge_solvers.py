"""Solvers of least squares with a squared penalty, for each column of the targets."""

import numpy as np

from minisk._linalg.krylov import conjugate_gradient, lsqr
from minisk._optimize.lbfgsb import minimize_lbfgsb
from minisk._optimize.minimum import Minimum
from minisk.linear_model._averaged_gradient import averaged_gradient


def solve_svd(x: np.ndarray, y: np.ndarray, alphas: np.ndarray) -> list[Minimum]:
	"""Minimum for each target from the singular values, the one of the smallest norm."""
	u, s, vt = np.linalg.svd(x, full_matrices=False)
	kept = s > np.finfo(x.dtype).eps * max(x.shape) * s[0]
	u, s, vt = u[:, kept], s[kept], vt[kept]

	return _exact((y.T @ u * (s / (s**2 + alphas[:, np.newaxis]))) @ vt)


def solve_cholesky(x: np.ndarray, y: np.ndarray, alphas: np.ndarray) -> list[Minimum] | None:
	"""Minimum for each target from the normal equations, or None if they are singular."""
	wide = x.shape[0] < x.shape[1]
	matrix, right = (x.T, y) if wide else (x, x.T @ y)
	gram = matrix.T @ matrix

	solution = np.empty_like(right)
	for alpha in np.unique(alphas):
		system = gram + alpha * np.eye(len(gram), dtype=x.dtype)
		if _is_singular(system, alpha):
			return None
		same = alphas == alpha
		solution[:, same] = np.linalg.solve(system, right[:, same])

	return _exact((x.T @ solution if wide else solution).T)


def solve_conjugate_gradient(
	x: np.ndarray, y: np.ndarray, alphas: np.ndarray, *, tol: float, max_iter: int | None
) -> list[Minimum]:
	"""Minimum for each target by conjugate gradients on the normal equations."""
	wide = x.shape[0] < x.shape[1]
	matrix, right = (x.T, y) if wide else (x, x.T @ y)

	found = [
		conjugate_gradient(
			lambda v, alpha=alpha: matrix.T @ (matrix @ v) + alpha * v,
			b,
			limit=tol * float(np.linalg.norm(b)),
			max_iter=10 * len(b) if max_iter is None else max_iter,
		)
		for alpha, b in zip(alphas, right.T, strict=True)
	]

	solutions = np.stack([solution for solution, _, _ in found])
	coefficients = solutions @ x if wide else solutions

	return [
		Minimum(row, n_iter, converged)
		for row, (_, n_iter, converged) in zip(coefficients, found, strict=True)
	]


def solve_lsqr(
	x: np.ndarray, y: np.ndarray, alphas: np.ndarray, *, tol: float, max_iter: int | None
) -> list[Minimum]:
	"""Minimum for each target by bidiagonalization."""
	limit = 2 * x.shape[1] if max_iter is None else max_iter

	return [
		Minimum(*lsqr(x, target, damp=float(np.sqrt(alpha)), tol=tol, max_iter=limit))
		for alpha, target in zip(alphas, y.T, strict=True)
	]


def solve_averaged_gradient(
	x: np.ndarray,
	y: np.ndarray,
	alphas: np.ndarray,
	*,
	unbiased: bool,
	tol: float,
	max_iter: int | None,
	rng: np.random.Generator,
) -> list[Minimum]:
	"""Minimum for each target by stochastic average gradients."""
	return [
		averaged_gradient(
			x,
			lambda i, raw, target=target: raw - target[i],
			np.zeros(x.shape[1], x.dtype),
			curvatures=1.0,
			l2=float(alpha) / len(x),
			unbiased=unbiased,
			tol=tol,
			max_iter=1000 if max_iter is None else max_iter,
			rng=rng,
		)
		for alpha, target in zip(alphas, y.T, strict=True)
	]


def solve_nonnegative(
	x: np.ndarray, y: np.ndarray, alphas: np.ndarray, *, tol: float, max_iter: int | None
) -> list[Minimum]:
	"""Minimum for each target over coefficients that are not negative."""
	return [
		minimize_lbfgsb(
			lambda coefficients, alpha=alpha, target=target: _value_and_gradient(
				x, target, alpha, coefficients
			),
			np.zeros(x.shape[1]),
			lower=np.zeros(x.shape[1]),
			max_iter=15000 if max_iter is None else max_iter,
			gradient_tol=tol,
			value_tol=tol,
		)
		for alpha, target in zip(alphas, y.T, strict=True)
	]


def _exact(coefficients: np.ndarray) -> list[Minimum]:
	return [Minimum(row, 1, True) for row in coefficients]


def _value_and_gradient(
	x: np.ndarray, y: np.ndarray, alpha: float, coefficients: np.ndarray
) -> tuple[float, np.ndarray]:
	residual = x @ coefficients - y

	value = float(residual @ residual + alpha * coefficients @ coefficients) / 2

	return value, x.T @ residual + alpha * coefficients


def _is_singular(system: np.ndarray, alpha: float) -> bool:
	try:
		diagonal = np.diag(np.linalg.cholesky(system))
	except np.linalg.LinAlgError:
		return True

	# Without a penalty, rounding can leave a singular matrix barely positive definite.
	threshold = np.finfo(system.dtype).eps * len(system)

	return bool(alpha == 0 and (diagonal.min() / diagonal.max()) ** 2 <= threshold)
