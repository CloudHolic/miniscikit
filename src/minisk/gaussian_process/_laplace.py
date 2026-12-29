"""Gaussian process classification of two classes by Laplace's approximation."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.numeric import sigmoid
from minisk._linalg.triangular import invert_lower, solve_factored, solve_lower
from minisk.gaussian_process._logistic_normal import logistic_normal_mean
from minisk.gaussian_process._theta_search import Optimizer, most_likely_kernel
from minisk.gaussian_process.kernels import Kernel


@dataclass(frozen=True)
class Posterior:
	"""Normal approximation, at its mode, of the function values given the labels."""

	log_likelihood: float
	# Mode multiplied by the inverse of the covariance.
	weights: np.ndarray
	probabilities: np.ndarray
	# Square roots of the curvatures of the log likelihood of each label.
	roots: np.ndarray
	# Cholesky factor of the identity plus the covariance scaled by the roots on both sides.
	lower: np.ndarray


class LaplaceClassifier:
	"""Classifier of two classes by the sign of a function."""

	kernel_: Kernel
	log_marginal_likelihood_value_: float

	def __init__(
		self,
		kernel: Kernel,
		*,
		optimizer: Optimizer,
		n_restarts: int,
		max_iter: int,
		warm_start: bool,
		rng: np.random.Generator,
	) -> None:
		self._start = kernel
		self._optimizer = optimizer
		self._n_restarts = n_restarts
		self._max_iter = max_iter
		self._warm_start = warm_start
		self._rng = rng

	def fit(self, samples: np.ndarray, positive: np.ndarray) -> Self:
		"""Find the most likely kernel and the function values given the labels."""
		self._samples, self._labels = samples, positive.astype(np.float64)
		self._last_weights = np.zeros(len(samples))
		self.kernel_, self.log_marginal_likelihood_value_ = most_likely_kernel(
			self._start,
			self._log_likelihood,
			optimizer=self._optimizer,
			n_restarts=self._n_restarts,
			rng=self._rng,
		)
		self._posterior = self._approximate(self.kernel_(samples))

		return self

	def predict(self, samples: np.ndarray) -> np.ndarray:
		"""1 for the samples of the positive class, 0 for the others."""
		return (self._latent_means(self._cross(samples)) > 0).astype(np.intp)

	def predict_proba(self, samples: np.ndarray) -> np.ndarray:
		"""Probabilities of the negative and the positive class."""
		positive = logistic_normal_mean(*self.latent_mean_and_variance(samples))

		return np.stack([1 - positive, positive], axis=1)

	def latent_mean_and_variance(self, samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		"""Mean and variance of the function at the samples."""
		cross = self._cross(samples)
		explained = solve_lower(self._posterior.lower, (cross * self._posterior.roots).T)
		variances = self.kernel_.diag(samples) - (explained**2).sum(axis=0)

		return self._latent_means(cross), variances

	def log_marginal_likelihood(
		self, theta: ArrayLike, *, eval_gradient: bool, clone_kernel: bool
	) -> tuple[float, np.ndarray]:
		"""Log likelihood of the labels under the kernel with the given ``theta``."""
		kernel = self.kernel_
		if clone_kernel:
			kernel = kernel.clone_with_theta(theta)
		else:
			kernel.theta = theta

		return self._log_likelihood(kernel, eval_gradient)

	def _cross(self, samples: np.ndarray) -> np.ndarray:
		return self.kernel_(samples, self._samples)

	def _latent_means(self, cross: np.ndarray) -> np.ndarray:
		return cross @ (self._labels - self._posterior.probabilities)

	def _log_likelihood(self, kernel: Kernel, eval_gradient: bool) -> tuple[float, np.ndarray]:
		if eval_gradient:
			covariance, derivatives = kernel(self._samples, eval_gradient=True)
		else:
			covariance, derivatives = kernel(self._samples), np.empty((0, 0, 0))

		try:
			posterior = self._approximate(covariance)
		except np.linalg.LinAlgError:
			return -math.inf, np.zeros(derivatives.shape[2])
		if not eval_gradient:
			return posterior.log_likelihood, np.empty(0)

		return posterior.log_likelihood, _gradient(posterior, self._labels, covariance, derivatives)

	def _approximate(self, covariance: np.ndarray) -> Posterior:
		posterior = _find_mode(covariance, self._labels, self._last_weights, self._max_iter)
		if self._warm_start:
			self._last_weights = posterior.weights

		return posterior


def _find_mode(
	covariance: np.ndarray, labels: np.ndarray, start: np.ndarray, max_iter: int
) -> Posterior:
	"""Mode by Newton's method from weights, in the form that never inverts the covariance."""

	def height(weights: np.ndarray, mode: np.ndarray) -> float:
		return float(-0.5 * weights @ mode - np.logaddexp(0, (1 - 2 * labels) * mode).sum())

	weights, mode, last = start, covariance @ start, -math.inf
	reached = height(weights, mode)
	if reached < -len(labels) * math.log(2):
		# The weights of a very different covariance may be worse than none.
		weights, mode = np.zeros_like(weights), np.zeros_like(mode)
		reached = height(weights, mode)

	for step in range(1, max_iter + 1):
		probabilities = sigmoid(mode)
		curvatures = probabilities * (1 - probabilities)
		roots = np.sqrt(curvatures)
		scaled = roots[:, np.newaxis] * covariance * roots
		scaled[np.diag_indices(len(scaled))] += 1
		lower = np.linalg.cholesky(scaled)

		targets = curvatures * mode + labels - probabilities
		aim = targets - roots * solve_factored(lower, roots * (covariance @ targets))
		weights, mode, reached = _climb(height, covariance, (weights, mode, reached), aim)
		value = reached - float(np.log(np.diag(lower)).sum())
		# The value may fall on the way, since its determinant belongs to the previous mode.
		if abs(value - last) < 1e-10 or step == max_iter:
			break
		last = value

	return Posterior(value, weights, probabilities, roots, lower)


def _climb(
	height: Callable[[np.ndarray, np.ndarray], float],
	covariance: np.ndarray,
	current: tuple[np.ndarray, np.ndarray, float],
	aim: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
	"""Weights, mode and height at ``aim``, or nearer to the current ones if that is higher."""
	weights, mode, reached = current
	aimed_mode = covariance @ aim
	share = 1.0
	while share > 1e-10:
		next_weights = weights + share * (aim - weights)
		next_mode = mode + share * (aimed_mode - mode)
		next_height = height(next_weights, next_mode)
		if next_height >= reached - 1e-10:
			return next_weights, next_mode, next_height
		share /= 2

	return current


def _gradient(
	posterior: Posterior, labels: np.ndarray, covariance: np.ndarray, derivatives: np.ndarray
) -> np.ndarray:
	n_samples = len(labels)
	probabilities, roots = posterior.probabilities, posterior.roots
	inverse_lower = invert_lower(posterior.lower)
	scaled = inverse_lower * roots
	precision = scaled.T @ scaled

	# The derivative by the covariance while the mode stays, except for a factor of one half.
	slopes = np.outer(posterior.weights, posterior.weights) - precision
	direct = 0.5 * slopes.ravel() @ derivatives.reshape(n_samples**2, -1)

	# The mode moves with the covariance, which changes the curvatures.
	explained = inverse_lower @ (roots[:, np.newaxis] * covariance)
	variances = np.diag(covariance) - (explained**2).sum(axis=0)
	by_mode = -0.5 * variances * roots**2 * (1 - 2 * probabilities)
	pushes = np.tensordot(labels - probabilities, derivatives, axes=1)
	moves = pushes - covariance @ (precision @ pushes)

	return direct + by_mode @ moves
