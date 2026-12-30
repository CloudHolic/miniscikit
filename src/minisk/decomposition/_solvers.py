"""Decompositions of samples into their directions of the most variance."""

from dataclasses import dataclass
from typing import Literal

import numpy as np

type Solver = Literal["auto", "full", "covariance_eigh", "arpack", "randomized"]


@dataclass(frozen=True)
class Decomposition:
	"""Directions of centered samples in the order of their variance."""

	samples: np.ndarray
	directions: np.ndarray
	singular_values: np.ndarray
	variances: np.ndarray
	total_variance: np.floating
	# Variances along all directions, unless only some of these were computed.
	spectrum: np.ndarray | None
	# Coordinates of the samples divided by the singular values, unless not computed.
	left: np.ndarray | None

	def coordinates(self, n_components: int) -> np.ndarray:
		"""Coordinates of the samples along the first directions."""
		if self.left is None:
			return self.samples @ self.directions[:n_components].T

		return self.left[:, :n_components] * self.singular_values[:n_components]

	def noise_variance(self, n_components: int) -> np.floating:
		"""Mean variance along the directions after the first ones."""
		limit = min(self.samples.shape)
		if n_components == limit:
			return self.variances.dtype.type(0)
		if self.spectrum is not None:
			return self.spectrum[n_components:].mean()

		return (self.total_variance - self.variances[:n_components].sum()) / (limit - n_components)

	def is_negligible(self) -> np.ndarray:
		"""Whether what each direction holds is within the rounding errors."""
		precision = np.finfo(self.samples.dtype).eps

		return self.singular_values <= max(self.samples.shape) * precision * self.singular_values[0]


def by_covariance(x: np.ndarray) -> Decomposition:
	"""Directions of centered samples from the eigenvectors of their covariance."""
	n_samples, rank = len(x), min(x.shape)
	eigenvalues, eigenvectors = np.linalg.eigh(x.T @ x / (n_samples - 1))

	# Rounding can make eigenvalues of a singular covariance slightly negative.
	spectrum = np.maximum(eigenvalues[::-1], 0)
	variances = spectrum[:rank]
	directions = eigenvectors[:, ::-1].T[:rank]
	directions = directions * _signs(directions)

	return Decomposition(
		x,
		directions,
		np.sqrt(variances * (n_samples - 1)),
		variances,
		variances.sum(),
		spectrum,
		None,
	)


def by_singular_values(
	x: np.ndarray, found: tuple[np.ndarray, np.ndarray, np.ndarray], *, complete: bool
) -> Decomposition:
	"""Directions of centered samples from all or the largest of their singular triplets."""
	left, singular_values, directions = found
	variances = singular_values**2 / (len(x) - 1)
	signs = _signs(directions)

	return Decomposition(
		x,
		directions * signs,
		singular_values,
		variances,
		# The ratios are shares of all the variance, not only of the components found.
		variances.sum() if complete else x.var(axis=0, ddof=1).sum(),
		variances if complete else None,
		left * signs[:, 0],
	)


def choose_solver(
	svd_solver: Solver, n_components: float | str | None, n_samples: int, n_features: int
) -> Solver:
	"""The solver itself, or the fastest one for the shape if it is ``auto``."""
	if svd_solver != "auto":
		return svd_solver

	if n_features <= 1000 and n_samples >= 10 * n_features:
		return "covariance_eigh"

	limit = 0.8 * min(n_samples, n_features)
	few = isinstance(n_components, int | np.integer) and 1 <= n_components < limit
	if max(n_samples, n_features) > 500 and few:
		return "randomized"

	return "full"


def truncated_rank(
	n_components: float | str | None, solver: Solver, n_samples: int, n_features: int
) -> int:
	"""Number of components that a solver of only some of them has to find."""
	limit = min(n_samples, n_features)
	if solver == "arpack":
		limit -= 1

	if n_components is None:
		n_components = limit

	if not isinstance(n_components, int | np.integer) or not 1 <= n_components <= limit:
		raise ValueError(
			f"svd_solver={solver!r} needs an integer n_components from 1 to {limit}, "
			f"got {n_components!r}"
		)

	return int(n_components)


def _signs(directions: np.ndarray) -> np.ndarray:
	"""Signs that make the largest entry of each direction positive, since they are arbitrary."""
	largest = np.abs(directions).argmax(axis=1)

	return np.sign(directions[np.arange(len(directions)), largest])[:, np.newaxis]
