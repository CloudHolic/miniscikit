"""Expectation-maximization for mixtures of Gaussians."""

from dataclasses import dataclass

import numpy as np

from minisk._core.numeric import logsumexp
from minisk._gaussian.covariances import CovarianceForm


@dataclass(frozen=True)
class Mixture:
	"""Parameters of a mixture of Gaussians, with the ``precision_factors`` of its form."""

	form: CovarianceForm
	weights: np.ndarray
	means: np.ndarray
	covariances: np.ndarray
	factors: np.ndarray

	def log_joint(self, x: np.ndarray) -> np.ndarray:
		"""Log density of each sample together with each component."""
		with np.errstate(divide="ignore"):
			log_weights = np.log(self.weights)

		return self.form.log_densities(x, self.means, self.factors) + log_weights


@dataclass(frozen=True)
class Run:
	"""Mixture reached from one start, with the mean log-likelihood before each update."""

	mixture: Mixture
	bounds: list[float]
	converged: bool


def mixture_of(
	form: CovarianceForm, weights: np.ndarray, means: np.ndarray, covariances: np.ndarray
) -> Mixture:
	"""Mixture with these parameters, whose covariances must be positive definite."""
	try:
		factors = form.precision_factors(covariances)
	except np.linalg.LinAlgError as error:
		raise ValueError(
			"The covariance of a component is not positive definite, which happens if it has too "
			"few distinct samples. Use fewer components or a larger reg_covar"
		) from error

	return Mixture(form, weights, means, covariances, factors)


def estimate(
	form: CovarianceForm, x: np.ndarray, responsibilities: np.ndarray, reg_covar: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""Most likely weights, means and covariances, given the probabilities of the components."""
	# The small addition keeps the mean of a component without samples finite.
	counts = responsibilities.sum(axis=0) + 10 * np.finfo(np.float64).eps
	means = responsibilities.T @ x / counts[:, np.newaxis]
	covariances = form.scatters(x, responsibilities, means) / form.totals(counts)

	return counts / counts.sum(), means, form.with_diagonal(covariances, reg_covar)


def maximize_likelihood(
	x: np.ndarray, start: Mixture, *, bound: float, reg_covar: float, tol: float, max_iter: int
) -> Run:
	"""Run from a start, whose mean log-likelihood was ``bound`` before its last update."""
	mixture = start
	bounds: list[float] = []

	for _ in range(max_iter):
		log_joint = mixture.log_joint(x)
		log_densities = logsumexp(log_joint, axis=1, keepdims=True)
		responsibilities = np.exp(log_joint - log_densities)
		mixture = mixture_of(mixture.form, *estimate(mixture.form, x, responsibilities, reg_covar))

		previous, bound = bound, float(log_densities.mean())
		bounds.append(bound)
		if abs(bound - previous) < tol:
			return Run(mixture, bounds, True)

	return Run(mixture, bounds, False)
