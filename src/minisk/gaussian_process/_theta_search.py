"""Search for the kernel under which the training data are the most likely."""

import copy
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.caller import warn_caller
from minisk._core.inputs import as_integer
from minisk._core.parameters import check_choice
from minisk._optimize.lbfgsb import minimize_lbfgsb
from minisk.exceptions import ConvergenceWarning
from minisk.gaussian_process.kernels import RBF, CompoundKernel, ConstantKernel, Kernel

type Optimizer = Literal["fmin_l_bfgs_b"] | Callable[..., tuple[np.ndarray, float]] | None
# Log likelihood under a kernel, and its gradient by theta, which is empty unless asked for.
type Likelihood = Callable[[Kernel, bool], tuple[float, np.ndarray]]


def starting_kernel(kernel: Kernel | None) -> Kernel:
	"""Copy of the kernel to start from, or the default one."""
	if kernel is None:
		return ConstantKernel() * RBF()
	if not isinstance(kernel, Kernel) or isinstance(kernel, CompoundKernel):
		raise ValueError(f"kernel must be a single kernel or None, got {kernel!r}")

	return copy.deepcopy(kernel)


def most_likely_kernel(
	kernel: Kernel,
	likelihood: Likelihood,
	*,
	optimizer: Optimizer,
	n_restarts: int,
	rng: np.random.Generator,
) -> tuple[Kernel, float]:
	"""The best kernel found from ``kernel`` and random starts, and its log likelihood."""
	n_restarts = as_integer("n_restarts_optimizer", n_restarts, low=0)
	if optimizer is not None and not callable(optimizer):
		check_choice("optimizer", optimizer, ("fmin_l_bfgs_b",))
	if optimizer is None or kernel.n_dims == 0:
		return kernel, likelihood(kernel, False)[0]

	def objective(theta: np.ndarray, eval_gradient: bool = True) -> Any:
		value, gradient = likelihood(kernel.clone_with_theta(theta), eval_gradient)
		return (-value, -gradient) if eval_gradient else -value

	bounds = kernel.bounds
	starts = kernel.theta[np.newaxis]
	if n_restarts > 0:
		if not np.isfinite(bounds).all():
			raise ValueError("n_restarts_optimizer needs finite bounds on every hyperparameter")
		drawn = rng.uniform(*bounds.T, size=(n_restarts, len(bounds)))
		starts = np.concatenate([starts, drawn])

	search = optimizer if callable(optimizer) else _minimize
	theta, value = min(
		(search(objective, start, bounds=bounds) for start in starts), key=lambda found: found[1]
	)
	best = kernel.clone_with_theta(theta)
	_warn_near_bounds(best)

	return best, -float(value)


def kernel_at(kernel: Kernel, theta: ArrayLike, *, clone: bool) -> Kernel:
	"""The kernel with the given ``theta``, which is a copy if ``clone`` is True."""
	if clone:
		return kernel.clone_with_theta(theta)
	kernel.theta = theta

	return kernel


def covariance_of(
	kernel: Kernel, samples: np.ndarray, *, eval_gradient: bool
) -> tuple[np.ndarray, np.ndarray]:
	"""Kernels between the samples and their derivatives by theta, which are empty if not asked."""
	if eval_gradient:
		return kernel(samples, eval_gradient=True)

	return kernel(samples), np.empty((0, 0, 0))


def _minimize(
	objective: Callable[[np.ndarray], tuple[float, np.ndarray]],
	start: np.ndarray,
	bounds: np.ndarray,
) -> tuple[np.ndarray, float]:
	lower, upper = bounds.T
	found = minimize_lbfgsb(
		objective,
		start,
		lower=lower,
		upper=upper,
		max_iter=15000,
		gradient_tol=1e-5,
		value_tol=1e7 * float(np.finfo(np.float64).eps),
	)
	if not found.converged:
		warn_caller(
			f"The search for the hyperparameters stopped after {found.n_iter} steps",
			ConvergenceWarning,
		)

	return found.x, objective(found.x)[0]


def _warn_near_bounds(kernel: Kernel) -> None:
	names = [
		f"dimension {i} of {hyperparameter.name}"
		for hyperparameter in kernel.hyperparameters
		if not hyperparameter.fixed
		for i in range(hyperparameter.n_elements)
	]
	for name, value, (low, high) in zip(names, kernel.theta, kernel.bounds, strict=True):
		for side, bound, change in (("lower", low, "Decreasing"), ("upper", high, "Increasing")):
			if np.isclose(value, bound):
				warn_caller(
					f"The best value found for {name} is close to its {side} bound "
					f"{np.exp(bound):.6g}. {change} the bound may give a better value",
					ConvergenceWarning,
				)
