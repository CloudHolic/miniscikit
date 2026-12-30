"""Linear systems and least squares solved by products with the matrix."""

from collections.abc import Callable

import numpy as np

type Product = Callable[[np.ndarray], np.ndarray]

MAX_CONDITION = 1e8


def conjugate_gradient(
	product: Product, b: np.ndarray, *, limit: float, max_iter: int
) -> tuple[np.ndarray, int, bool]:
	"""Solution of a positive definite system, its steps, and whether its residual is small."""
	x = np.zeros_like(b)
	residual = b.copy()
	direction = residual
	squared = residual @ residual

	for n_iter in range(max_iter):
		if np.sqrt(squared) <= limit:
			return x, n_iter, True
		image = product(direction)
		curvature = direction @ image
		if curvature <= 0:
			return x, n_iter, False

		step = squared / curvature
		x = x + step * direction
		residual = residual - step * image
		previous, squared = squared, residual @ residual
		direction = residual + squared / previous * direction

	return x, max_iter, bool(np.sqrt(squared) <= limit)


def lsqr(
	x: np.ndarray, b: np.ndarray, *, damp: float, tol: float, max_iter: int
) -> tuple[np.ndarray, int, bool]:
	"""Damped least squares by Paige and Saunders (1982), its steps, and whether they sufficed."""
	eps = np.finfo(np.float64).eps
	solution = np.zeros(x.shape[1], x.dtype)

	b_norm = float(np.linalg.norm(b))
	left, _ = _normalized(b)
	right, alpha = _normalized(x.T @ left)
	if alpha * b_norm == 0:
		return solution, 0, True

	search = right
	rho_bar, phi_bar = alpha, b_norm
	damped = squared_norm = squared_searches = 0.0

	for n_iter in range(1, max_iter + 1):
		previous = alpha
		left, beta = _normalized(x @ right - alpha * left)
		right, alpha = _normalized(x.T @ left - beta * right)
		squared_norm += previous**2 + beta**2 + damp**2

		# One rotation removes the damping, and another the entry below the diagonal.
		rho_damped = np.hypot(rho_bar, damp)
		damped += (damp / rho_damped * phi_bar) ** 2
		phi_bar *= rho_bar / rho_damped
		rho = np.hypot(rho_damped, beta)
		cosine, sine = rho_damped / rho, beta / rho
		phi, phi_bar = cosine * phi_bar, sine * phi_bar
		rho_bar = -cosine * alpha

		solution = solution + phi / rho * search
		squared_searches += float(search @ search) / rho**2
		search = right - sine * alpha / rho * search

		norm = np.sqrt(squared_norm)
		residual = np.sqrt(phi_bar**2 + damped)
		normal_residual = alpha * abs(sine * phi) / (norm * residual + eps)
		scale = norm * float(np.linalg.norm(solution)) / b_norm
		if (
			normal_residual <= max(tol, eps)
			or residual / b_norm <= max(tol, eps) * (1 + scale)
			or norm * np.sqrt(squared_searches) >= MAX_CONDITION
		):
			return solution, n_iter, True

	return solution, max_iter, False


def _normalized(vector: np.ndarray) -> tuple[np.ndarray, float]:
	norm = float(np.linalg.norm(vector))

	return (vector / norm if norm > 0 else vector), norm
