"""Kernels computed in place of the products or the squared distances of samples."""

import numpy as np


def polynomial(products: np.ndarray, *, gamma: float, coef0: float, degree: float) -> np.ndarray:
	"""Powers of the scaled and shifted products."""
	# In-place operations keep float32 even if a parameter is a float64 scalar.
	products *= gamma
	products += coef0
	products **= degree

	return products


def gaussian(squared_distances: np.ndarray, *, gamma: float) -> np.ndarray:
	"""Exponentials that decay with the squared distances."""
	squared_distances *= -gamma

	return np.exp(squared_distances, out=squared_distances)


def sigmoid(products: np.ndarray, *, gamma: float, coef0: float) -> np.ndarray:
	"""Hyperbolic tangents of the scaled and shifted products."""
	products *= gamma
	products += coef0

	return np.tanh(products, out=products)
