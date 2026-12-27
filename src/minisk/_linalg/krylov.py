"""Linear systems and least squares solved by products with the matrix."""

from collections.abc import Callable

import numpy as np

type Product = Callable[[np.ndarray], np.ndarray]

_MAX_CONDITION = 1e8


def conjugate_gradient(
	product: Product, b: np.ndarray, *, limit: float, max_iter: int
) -> np.ndarray:
	"""Solution of a positive definite system up to a residual norm of ``limit``."""
	x = np.zeros_like(b)
	residual = b.copy()
	direction = residual
	squared = residual @ residual

	for _ in range(max_iter):
		if np.sqrt(squared) <= limit:
			break
		image = product(direction)
		curvature = direction @ image
		if curvature <= 0:
			break

		step = squared / curvature
		x = x + step * direction
		residual = residual - step * image
		previous, squared = squared, residual @ residual
		direction = residual + squared / previous * direction

	return x


def lsqr(
	x: np.ndarray, b: np.ndarray, *, damp: float, tol: float, max_iter: int
) -> tuple[np.ndarray, int]:
	"""Damped least squares solution by Paige and Saunders (1982), and its iterations."""
	eps = np.finfo(np.float64).eps
	solution = np.zeros(x.shape[1], x.dtype)

	b_norm = float(np.linalg.norm(b))
	left, _ = _normalized(b)
	right, alpha = _normalized(x.T @ left)
	if alpha * b_norm == 0:
		return solution, 0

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
			or norm * np.sqrt(squared_searches) >= _MAX_CONDITION
		):
			return solution, n_iter

	return solution, max_iter


def _normalized(vector: np.ndarray) -> tuple[np.ndarray, float]:
	norm = float(np.linalg.norm(vector))

	return (vector / norm if norm > 0 else vector), norm
