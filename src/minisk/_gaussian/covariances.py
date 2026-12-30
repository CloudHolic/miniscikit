"""Covariance matrices of several Gaussians, stored in one of four forms."""

from abc import ABC, abstractmethod

import numpy as np

from minisk._core.parameters import check_choice


class CovarianceForm(ABC):
	"""A restriction on the covariances, which also decides the shape they are stored in."""

	@abstractmethod
	def shape(self, n_components: int, n_features: int) -> tuple[int, ...]:
		"""Shape that the covariances are stored in."""

	@abstractmethod
	def n_parameters(self, n_components: int, n_features: int) -> int:
		"""Number of values that the covariances are free to take."""

	@abstractmethod
	def scatters(self, x: np.ndarray, weights: np.ndarray, means: np.ndarray) -> np.ndarray:
		"""Weighted sums of squares around each mean, where each has a column of weights."""

	@abstractmethod
	def totals(self, counts: np.ndarray) -> np.ndarray:
		"""Weight in each of the ``scatters``, given that of each component."""

	@abstractmethod
	def matrices(self, covariances: np.ndarray, n_components: int, n_features: int) -> np.ndarray:
		"""One whole matrix per component."""

	@abstractmethod
	def repeated(self, matrix: np.ndarray, n_components: int) -> np.ndarray:
		"""Covariances that are all as close to one matrix as the form allows."""

	@abstractmethod
	def with_diagonal(self, covariances: np.ndarray, amount: float) -> np.ndarray:
		"""Covariances with the amount added to every variance."""

	@abstractmethod
	def check(self, name: str, values: np.ndarray) -> None:
		"""Raise an error unless the matrices are symmetric and positive definite."""

	@abstractmethod
	def precision_factors(self, covariances: np.ndarray) -> np.ndarray:
		"""Upper triangular ``u`` for each covariance, whose inverse is ``u @ u.T``."""

	@abstractmethod
	def inverses(self, values: np.ndarray) -> np.ndarray:
		"""Inverse of each matrix."""

	@abstractmethod
	def log_densities(self, x: np.ndarray, means: np.ndarray, factors: np.ndarray) -> np.ndarray:
		"""Log density of each sample under each Gaussian, given the ``precision_factors``."""


class _Matrices(CovarianceForm):
	def with_diagonal(self, covariances: np.ndarray, amount: float) -> np.ndarray:
		return covariances + amount * np.eye(covariances.shape[-1])

	def check(self, name: str, values: np.ndarray) -> None:
		message = f"{name} must hold symmetric positive definite matrices"
		if not np.allclose(values, values.swapaxes(-1, -2)):
			raise ValueError(message)

		try:
			np.linalg.cholesky(values)
		except np.linalg.LinAlgError as error:
			raise ValueError(message) from error

	def precision_factors(self, covariances: np.ndarray) -> np.ndarray:
		lower = np.linalg.cholesky(covariances)

		return np.triu(np.linalg.inv(lower).swapaxes(-1, -2))

	def inverses(self, values: np.ndarray) -> np.ndarray:
		factors = self.precision_factors(values)

		return factors @ factors.swapaxes(-1, -2)

	def log_densities(self, x: np.ndarray, means: np.ndarray, factors: np.ndarray) -> np.ndarray:
		factors = np.broadcast_to(factors, (len(means), *factors.shape[-2:]))
		whitened = [(x - mean) @ factor for mean, factor in zip(means, factors, strict=True)]
		scales = np.diagonal(factors, axis1=1, axis2=2)

		return _standard_log_densities(whitened, scales)


class Full(_Matrices):
	"""A matrix for each component."""

	def shape(self, n_components: int, n_features: int) -> tuple[int, ...]:
		return n_components, n_features, n_features

	def n_parameters(self, n_components: int, n_features: int) -> int:
		return n_components * n_features * (n_features + 1) // 2

	def scatters(self, x: np.ndarray, weights: np.ndarray, means: np.ndarray) -> np.ndarray:
		deviations = (x - mean for mean in means)

		return np.stack([(d.T * w) @ d for d, w in zip(deviations, weights.T, strict=True)])

	def totals(self, counts: np.ndarray) -> np.ndarray:
		return counts[:, np.newaxis, np.newaxis]

	def matrices(self, covariances: np.ndarray, n_components: int, n_features: int) -> np.ndarray:
		return covariances

	def repeated(self, matrix: np.ndarray, n_components: int) -> np.ndarray:
		return np.tile(matrix, (n_components, 1, 1))


class Tied(_Matrices):
	"""One matrix that all components share."""

	def shape(self, n_components: int, n_features: int) -> tuple[int, ...]:
		return n_features, n_features

	def n_parameters(self, n_components: int, n_features: int) -> int:
		return n_features * (n_features + 1) // 2

	def scatters(self, x: np.ndarray, weights: np.ndarray, means: np.ndarray) -> np.ndarray:
		return Full().scatters(x, weights, means).sum(axis=0)

	def totals(self, counts: np.ndarray) -> np.ndarray:
		return counts.sum()

	def matrices(self, covariances: np.ndarray, n_components: int, n_features: int) -> np.ndarray:
		return np.broadcast_to(covariances, (n_components, n_features, n_features))

	def repeated(self, matrix: np.ndarray, n_components: int) -> np.ndarray:
		return matrix


class _Variances(CovarianceForm):
	def with_diagonal(self, covariances: np.ndarray, amount: float) -> np.ndarray:
		return covariances + amount

	def check(self, name: str, values: np.ndarray) -> None:
		if (values <= 0).any():
			raise ValueError(f"{name} must hold positive values")

	def precision_factors(self, covariances: np.ndarray) -> np.ndarray:
		if (covariances <= 0).any():
			raise np.linalg.LinAlgError("A variance is not positive")

		return 1 / np.sqrt(covariances)

	def inverses(self, values: np.ndarray) -> np.ndarray:
		return 1 / values

	def log_densities(self, x: np.ndarray, means: np.ndarray, factors: np.ndarray) -> np.ndarray:
		scales = np.broadcast_to(factors.reshape(len(means), -1), means.shape)
		whitened = [(x - mean) * scale for mean, scale in zip(means, scales, strict=True)]

		return _standard_log_densities(whitened, scales)


class Diagonal(_Variances):
	"""A variance for each feature of each component."""

	def shape(self, n_components: int, n_features: int) -> tuple[int, ...]:
		return n_components, n_features

	def n_parameters(self, n_components: int, n_features: int) -> int:
		return n_components * n_features

	def scatters(self, x: np.ndarray, weights: np.ndarray, means: np.ndarray) -> np.ndarray:
		return np.stack([w @ (x - mean) ** 2 for mean, w in zip(means, weights.T, strict=True)])

	def totals(self, counts: np.ndarray) -> np.ndarray:
		return counts[:, np.newaxis]

	def matrices(self, covariances: np.ndarray, n_components: int, n_features: int) -> np.ndarray:
		return covariances[:, :, np.newaxis] * np.eye(n_features)

	def repeated(self, matrix: np.ndarray, n_components: int) -> np.ndarray:
		return np.tile(np.diag(matrix), (n_components, 1))


class Spherical(_Variances):
	"""A variance for each component, the same for all features."""

	def shape(self, n_components: int, n_features: int) -> tuple[int, ...]:
		return (n_components,)

	def n_parameters(self, n_components: int, n_features: int) -> int:
		return n_components

	def scatters(self, x: np.ndarray, weights: np.ndarray, means: np.ndarray) -> np.ndarray:
		return Diagonal().scatters(x, weights, means).mean(axis=1)

	def totals(self, counts: np.ndarray) -> np.ndarray:
		return counts

	def matrices(self, covariances: np.ndarray, n_components: int, n_features: int) -> np.ndarray:
		return covariances[:, np.newaxis, np.newaxis] * np.eye(n_features)

	def repeated(self, matrix: np.ndarray, n_components: int) -> np.ndarray:
		return np.full(n_components, np.diag(matrix).mean())


COVARIANCE_FORMS: dict[str, CovarianceForm] = {
	"full": Full(),
	"tied": Tied(),
	"diag": Diagonal(),
	"spherical": Spherical(),
}


def _standard_log_densities(whitened: list[np.ndarray], scales: np.ndarray) -> np.ndarray:
	"""Log densities where ``scales`` are what the features were multiplied by."""
	distances = np.stack([(z**2).sum(axis=1) for z in whitened], axis=1)
	n_features = scales.shape[1]

	return np.log(scales).sum(axis=1) - 0.5 * (n_features * np.log(2 * np.pi) + distances)


def covariance_form(covariance_type: str) -> CovarianceForm:
	"""The form with a name, which is that of the argument ``covariance_type``."""
	check_choice("covariance_type", covariance_type, COVARIANCE_FORMS)

	return COVARIANCE_FORMS[covariance_type]
