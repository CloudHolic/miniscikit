"""Prior distributions of the parameters."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_floats
from minisk._gaussian.covariances import COVARIANCE_FORMS


@dataclass(frozen=True)
class Priors:
	"""Parameters of the priors, in shapes that fit the sums they are added to."""

	start: np.ndarray
	transitions: np.ndarray
	means: np.ndarray
	mean_weights: np.ndarray
	covariances: np.ndarray
	covariance_weights: np.ndarray


def covariance_priors(
	covariance_type: str,
	scales: ArrayLike,
	weights: ArrayLike,
	n_components: int,
	n_features: int,
) -> tuple[np.ndarray, np.ndarray]:
	"""What the prior adds to the ``scatters`` and ``totals`` of the form of the covariances."""
	form = COVARIANCE_FORMS[covariance_type]
	if covariance_type == "tied":
		weight = broadcast_prior("covars_weight", weights, (), shared=True, low=0)
		scale = _scale_matrices(scales, (n_features, n_features), shared=True)
		return scale, np.maximum(weight - n_features, 0)

	weights = broadcast_prior("covars_weight", weights, (n_components, 1), low=0)[:, 0]
	if covariance_type == "full":
		scales = _scale_matrices(scales, (n_components, n_features, n_features))
		return scales, form.totals(np.maximum(weights - n_features, 0))

	scales = broadcast_prior("covars_prior", scales, (n_components, n_features), low=0)
	if covariance_type == "spherical":
		scales = scales.mean(axis=1)

	return scales, form.totals(np.maximum(weights - 1, 0))


def broadcast_prior(
	name: str,
	values: ArrayLike,
	shape: tuple[int, ...],
	*,
	shared: bool = False,
	low: float | None = None,
) -> np.ndarray:
	"""Values of the shape, where a 1D array has one per state unless all states share them."""
	array = as_floats(values).astype(np.float64)
	if array.ndim == 1 and not shared:
		array = array.reshape(-1, *[1] * (len(shape) - 1))
	try:
		array = np.broadcast_to(array, shape)
	except ValueError:
		raise ValueError(f"{name} of the shape {np.shape(values)} does not fit {shape}") from None
	if not np.isfinite(array).all():
		raise ValueError(f"{name} contains NaN or infinity")
	if low is not None and (array < low).any():
		raise ValueError(f"{name} must be at least {low}, got {array.min()}")

	return array


def concentrations(name: str, values: ArrayLike, shape: tuple[int, ...]) -> np.ndarray:
	"""Parameters of the Dirichlet prior of each row of probabilities."""
	array = broadcast_prior(name, values, shape, shared=True)
	if (array <= 0).any():
		raise ValueError(f"{name} must be positive, got {array.min()}")

	return array


def _scale_matrices(
	values: ArrayLike, shape: tuple[int, ...], *, shared: bool = False
) -> np.ndarray:
	matrices = broadcast_prior("covars_prior", values, shape, shared=shared)
	if np.ndim(values) < (1 if shared else 2):
		matrices = matrices * np.eye(shape[-1])

	eigenvalues = np.linalg.eigvalsh(matrices)
	symmetric = np.allclose(matrices, matrices.swapaxes(-1, -2))
	if not symmetric or (eigenvalues < -1e-10 * np.abs(eigenvalues).max()).any():
		raise ValueError("covars_prior must hold symmetric matrices without negative eigenvalues")

	return matrices
