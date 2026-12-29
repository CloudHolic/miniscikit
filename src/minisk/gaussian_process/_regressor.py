"""Gaussian process regression."""

import math
from typing import Literal, Self, overload

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.caller import warn_caller
from minisk._core.estimator import Regressor
from minisk._core.inputs import as_columns, as_flag, as_integer, as_matrix, as_real
from minisk._core.random import Seed, as_generator
from minisk._linalg.triangular import invert_lower, solve_lower, solve_upper
from minisk.exceptions import NotFittedError
from minisk.gaussian_process._theta_search import Optimizer, most_likely_kernel, starting_kernel
from minisk.gaussian_process.kernels import Kernel


class GaussianProcessRegressor(Regressor):
	"""Regression on functions whose covariance is a kernel."""

	x_train_: np.ndarray
	y_train_: np.ndarray
	kernel_: Kernel
	l_: np.ndarray
	alpha_: np.ndarray
	log_marginal_likelihood_value_: float

	def __init__(
		self,
		kernel: Kernel | None = None,
		*,
		alpha: float | ArrayLike = 1e-10,
		optimizer: Optimizer = "fmin_l_bfgs_b",
		n_restarts_optimizer: int = 0,
		normalize_y: bool = False,
		copy_x_train: bool = True,
		n_targets: int | None = None,
		random_state: Seed = None,
	) -> None:
		self.kernel = kernel
		self.alpha = alpha
		self.optimizer = optimizer
		self.n_restarts_optimizer = n_restarts_optimizer
		self.normalize_y = normalize_y
		self.copy_x_train = copy_x_train
		self.n_targets = n_targets
		self.random_state = random_state

	def fit(self, x: ArrayLike, y: ArrayLike) -> Self:
		"""Find the most likely kernel and condition the functions on the data."""
		kernel = starting_kernel(self.kernel)
		copy = as_flag("copy_x_train", self.copy_x_train)
		samples = _as_samples(x, kernel, copy=copy)
		targets = as_columns(y).astype(np.float64)
		if len(targets) != len(samples):
			raise ValueError(f"y has {len(targets)} samples, but x has {len(samples)}")
		if self._n_targets() not in (None, targets.shape[1]):
			raise ValueError(f"n_targets is {self.n_targets}, but y has {targets.shape[1]} columns")

		center, scale = np.zeros(targets.shape[1]), np.ones(targets.shape[1])
		if as_flag("normalize_y", self.normalize_y):
			center, spread = targets.mean(axis=0), targets.std(axis=0)
			scale = np.where(spread == 0, 1, spread)
			targets = (targets - center) / scale
		noise = _as_noise(self.alpha, len(samples))

		kernel, likelihood = most_likely_kernel(
			kernel,
			lambda candidate, eval_gradient: _log_likelihood(
				candidate, samples, targets, noise, eval_gradient=eval_gradient
			),
			optimizer=self.optimizer,
			n_restarts=self.n_restarts_optimizer,
			rng=as_generator(self.random_state),
		)
		try:
			lower = np.linalg.cholesky(_with_noise(kernel(samples), noise))
		except np.linalg.LinAlgError as error:
			raise np.linalg.LinAlgError(
				f"The kernel {kernel} is not positive definite on x, try to increase alpha"
			) from error

		shape = np.shape(y)
		self.x_train_, self.y_train_ = samples, targets.reshape(shape)
		self.kernel_, self.log_marginal_likelihood_value_ = kernel, likelihood
		self.l_ = lower
		self.alpha_ = _solve(lower, targets).reshape(shape)
		self._center, self._scale, self._noise = center, scale, noise
		if samples.ndim == 2:
			self.n_features_in_ = samples.shape[1]

		return self

	@overload
	def predict(
		self,
		x: ArrayLike,
		return_std: Literal[False] = False,
		return_cov: Literal[False] = False,
	) -> np.ndarray: ...

	@overload
	def predict(
		self, x: ArrayLike, return_std: Literal[True], return_cov: Literal[False] = False
	) -> tuple[np.ndarray, np.ndarray]: ...

	@overload
	def predict(
		self, x: ArrayLike, return_std: Literal[False] = False, *, return_cov: Literal[True]
	) -> tuple[np.ndarray, np.ndarray]: ...

	def predict(
		self, x: ArrayLike, return_std: bool = False, return_cov: bool = False
	) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
		"""Mean of the functions at the samples, with the standard deviation or covariance."""
		if return_std and return_cov:
			raise RuntimeError("Only one of return_std and return_cov can be True")

		fitted = hasattr(self, "alpha_")
		kernel = self.kernel_ if fitted else starting_kernel(self.kernel)
		if fitted and kernel.requires_vector_input:
			samples = self._as_new_samples(x)
		else:
			samples = _as_samples(x, kernel)

		if fitted:
			cross = kernel(samples, self.x_train_)
			means = cross @ self.alpha_.reshape(len(self.x_train_), -1)
			means = means * self._scale + self._center
			scale = self._scale
		else:
			cross = np.empty((len(samples), 0))
			scale = np.ones(self._n_targets() or 1)
			means = np.zeros((len(samples), len(scale)))
		if means.shape[1] == 1:
			means, scale = means[:, 0], scale[0]
		if not return_std and not return_cov:
			return means

		# The training data take away the part of the covariance that they explain.
		explained = solve_lower(self.l_, cross.T) if fitted else cross.T
		if return_cov:
			covariance = kernel(samples) - explained.T @ explained
			return means, np.multiply.outer(covariance, scale**2)

		variances = kernel.diag(samples) - (explained**2).sum(axis=0)
		if (variances < 0).any():
			warn_caller("Some predicted variances are negative and set to 0", UserWarning)
			variances = np.maximum(variances, 0)

		return means, np.multiply.outer(np.sqrt(variances), scale)

	def sample_y(self, x: ArrayLike, n_samples: int = 1, random_state: Seed = 0) -> np.ndarray:
		"""Values at the samples of functions drawn at random, along the last axis."""
		size = as_integer("n_samples", n_samples, low=0)
		rng = as_generator(random_state)
		means, covariances = self.predict(x, return_cov=True)
		if means.ndim == 1:
			return rng.multivariate_normal(means, covariances, size).T

		draws = [
			rng.multivariate_normal(means[:, i], covariances[..., i], size).T
			for i in range(means.shape[1])
		]
		return np.stack(draws, axis=1)

	def log_marginal_likelihood(
		self,
		theta: ArrayLike | None = None,
		eval_gradient: bool = False,
		clone_kernel: bool = True,
	) -> float | tuple[float, np.ndarray]:
		"""Log likelihood of the training data under the kernel with the given ``theta``."""
		self._check_fitted()
		if theta is None:
			if eval_gradient:
				raise ValueError("The gradient needs a value of theta")
			return self.log_marginal_likelihood_value_

		kernel = self.kernel_
		if clone_kernel:
			kernel = kernel.clone_with_theta(theta)
		else:
			kernel.theta = theta
		targets = self.y_train_.reshape(len(self.x_train_), -1)
		value, gradient = _log_likelihood(
			kernel, self.x_train_, targets, self._noise, eval_gradient=eval_gradient
		)

		return (value, gradient) if eval_gradient else value

	def _check_fitted(self) -> None:
		# A kernel may take samples that have no features to count.
		if not hasattr(self, "alpha_"):
			raise NotFittedError(f"{type(self).__name__} is not fitted yet, call fit first")

	def _n_targets(self) -> int | None:
		return None if self.n_targets is None else as_integer("n_targets", self.n_targets, low=1)


def _as_samples(x: ArrayLike, kernel: Kernel, *, copy: bool = False) -> np.ndarray:
	if kernel.requires_vector_input:
		return as_matrix(x, copy=copy)

	return np.array(x) if copy else np.asarray(x)


def _as_noise(alpha: float | ArrayLike, n_samples: int) -> np.ndarray:
	"""Variance of the noise in each target."""
	if np.ndim(alpha) == 0:
		return np.full(n_samples, as_real("alpha", alpha, low=0))

	noise = np.asarray(alpha, dtype=np.float64)
	if noise.shape not in {(1,), (n_samples,)}:
		raise ValueError(f"alpha must be a number or have {n_samples} values, got {noise.shape}")
	if not (np.isfinite(noise) & (noise >= 0)).all():
		raise ValueError("alpha must be finite and non-negative")

	return np.broadcast_to(noise, n_samples).copy()


def _with_noise(covariance: np.ndarray, noise: np.ndarray) -> np.ndarray:
	noisy = covariance.copy()
	noisy[np.diag_indices(len(noise))] += noise

	return noisy


def _solve(lower: np.ndarray, right: np.ndarray) -> np.ndarray:
	"""Solution for the matrix of which ``lower`` is the Cholesky factor."""
	return solve_upper(lower.T, solve_lower(lower, right))


def _log_likelihood(
	kernel: Kernel,
	samples: np.ndarray,
	targets: np.ndarray,
	noise: np.ndarray,
	*,
	eval_gradient: bool,
) -> tuple[float, np.ndarray]:
	if eval_gradient:
		covariance, derivatives = kernel(samples, eval_gradient=True)
	else:
		covariance, derivatives = kernel(samples), np.empty((0, 0, 0))

	try:
		lower = np.linalg.cholesky(_with_noise(covariance, noise))
	except np.linalg.LinAlgError:
		return -math.inf, np.zeros(derivatives.shape[2])

	n_samples, n_targets = targets.shape
	weights = _solve(lower, targets)
	log_determinant = 2 * np.log(np.diag(lower)).sum()
	value = -0.5 * (
		np.vdot(targets, weights)
		+ n_targets * (log_determinant + n_samples * math.log(2 * math.pi))
	)
	if not eval_gradient:
		return float(value), np.empty(0)

	# The derivative by the covariance, except for a factor of one half.
	inverse_lower = invert_lower(lower)
	slopes = weights @ weights.T
	slopes -= n_targets * (inverse_lower.T @ inverse_lower)
	gradient = 0.5 * slopes.ravel() @ derivatives.reshape(n_samples**2, -1)

	return float(value), gradient
