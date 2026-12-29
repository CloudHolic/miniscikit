"""Matérn covariance for any smoothness, from modified Bessel functions of the second kind."""

import math

import numpy as np

_N_NODES = 28
# Before and after these scaled distances, the curve is 1 and 0 up to rounding.
_NEAREST, _FARTHEST = 2.0**-450, 2.0**40


def matern_curve(nu: float, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	"""Covariances at the scaled distances ``x``, and their falls per unit of ``log(x)``."""
	inside = (x >= _NEAREST) & (x <= _FARTHEST)
	values, falls = np.where(x > _FARTHEST, 0.0, 1.0), np.zeros_like(x)
	if not inside.any():
		return values, falls

	# The integrals are too slow for every pair, but on each octave a polynomial is as accurate.
	fractions, exponents = np.frexp(x[inside])
	first, last = exponents.min(), exponents.max()
	angles = np.pi * (np.arange(_N_NODES) + 0.5) / _N_NODES
	nodes = np.ldexp((np.cos(angles) + 3) / 4, np.arange(first, last + 1)[:, np.newaxis])
	basis = np.cos(np.outer(angles, np.arange(_N_NODES))) * 2 / _N_NODES
	basis[:, 0] /= 2

	octaves, places = exponents - first, 4 * fractions - 3
	for curve, target in zip(_exact(nu, nodes), (values, falls), strict=True):
		target[inside] = _chebyshev(curve @ basis, octaves, places)

	return values, falls


def _chebyshev(coefficients: np.ndarray, rows: np.ndarray, places: np.ndarray) -> np.ndarray:
	"""Sums of Chebyshev polynomials at the places in [-1, 1], by Clenshaw's recurrence."""
	current = previous = np.zeros_like(places)
	for column in coefficients.T[:0:-1]:
		current, previous = 2 * places * current - previous + column[rows], current

	return places * current - previous + coefficients[rows, 0]


def _exact(nu: float, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	"""What ``matern_curve`` gives, by integrals and a recurrence in ``nu``."""
	order = nu - math.ceil(nu) + 1
	logs = _log_covariance(order, x)
	if nu <= 1:
		factor = (1 - nu) * math.log(2) - math.lgamma(nu)
		return np.exp(logs), np.exp(factor + (nu + 1) * np.log(x) + _log_bessel(1 - nu, x))

	# Ratios of successive orders neither overflow nor vanish, unlike the covariances.
	ratios = np.exp(_log_covariance(order + 1, x) - logs)
	for step in range(1, round(nu - order)):
		logs += np.log(ratios)
		ratios = 1 + x**2 / (4 * (order + step) * (order + step - 1)) / ratios

	return np.exp(logs) * ratios, np.exp(logs) * x**2 / (2 * (nu - 1))


def _log_covariance(order: float, x: np.ndarray) -> np.ndarray:
	factor = (1 - order) * math.log(2) - math.lgamma(order)

	return factor + order * np.log(x) + _log_bessel(order, x)


def _log_bessel(order: float, x: np.ndarray) -> np.ndarray:
	"""Log of the integral of ``exp(-x * cosh(t)) * cosh(order * t)`` over positive ``t``."""
	ends = np.arccosh(1 + 45 / x + order * np.log(1 + 90 / x) / x)
	n_steps = max(130, math.ceil(4 * ends.max()))
	steps = ends / n_steps

	totals = np.full_like(x, 0.5)
	for i in range(1, n_steps + 1):
		t = i * steps
		totals += np.exp(-2 * x * np.sinh(t / 2) ** 2) * np.cosh(order * t)

	return np.log(totals * steps) - x
