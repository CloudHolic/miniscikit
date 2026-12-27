"""Coefficients of penalized least squares along a sequence of penalties."""

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_columns, as_flag, as_integer, as_matrix, as_real, as_shaped
from minisk._core.random import Seed
from minisk.linear_model._coordinate_descent import (
	Descent,
	JointProblem,
	Penalty,
	descend,
	single_problem,
	warn_unless_converged,
)
from minisk.linear_model._descent_options import Selection, gram_matrix, order_generator

type Path = (
	tuple[np.ndarray, np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]
)


def enet_path(
	x: ArrayLike,
	y: ArrayLike,
	*,
	l1_ratio: float = 0.5,
	eps: float = 1e-3,
	alphas: int | ArrayLike = 100,
	precompute: bool | Literal["auto"] | ArrayLike = "auto",
	xy: ArrayLike | None = None,
	copy_x: bool = True,
	coef_init: ArrayLike | None = None,
	return_n_iter: bool = False,
	positive: bool = False,
	max_iter: int = 1000,
	tol: float = 1e-4,
	selection: Selection = "cyclic",
	random_state: Seed = None,
) -> Path:
	"""Penalties from the largest, with the coefficients and the dual gap at each of them."""
	l1_ratio = as_real("l1_ratio", l1_ratio, low=0, high=1)
	eps = as_real("eps", eps, low=0, open_low=True)
	max_iter = as_integer("max_iter", max_iter, low=1)
	tol = as_real("tol", tol, low=0)
	rng = order_generator(selection, random_state)

	x = as_matrix(x, copy=as_flag("copy_x", copy_x))
	targets = as_columns(y).astype(x.dtype)
	if len(targets) != len(x):
		raise ValueError(f"y has {len(targets)} samples, but x has {len(x)}")
	joint = np.ndim(y) == 2
	if as_flag("positive", positive) and joint:
		raise ValueError("positive=True needs a single target in a 1D array")
	if not joint:
		targets = targets[:, 0]

	products = x.T @ targets if xy is None else as_shaped("xy", xy, (x.T @ targets).shape, x.dtype)
	gram = None if joint else gram_matrix(precompute, x)
	start = np.zeros_like(products)
	if coef_init is not None:
		start = as_shaped("coef_init", coef_init, products.T.shape, x.dtype).T

	if isinstance(alphas, int | np.integer):
		count = as_integer("alphas", alphas, low=1)
		sequence = _grid(products, len(x) * l1_ratio, eps, count, positive=positive)
	else:
		sequence = _penalties(alphas)

	path: list[Descent] = []
	for alpha in sequence.tolist():
		penalty = Penalty(alpha * l1_ratio * len(x), alpha * (1 - l1_ratio) * len(x))
		problem = (
			JointProblem(x, targets, start, penalty)
			if joint
			else single_problem(x, targets, start, penalty, gram, products, positive=positive)
		)
		path.append(descend(problem, tol=tol, max_iter=max_iter, rng=rng))
		start = path[-1].coefficients
	warn_unless_converged(path)

	coefficients = np.zeros((*products.T.shape, 0), x.dtype)
	if path:
		coefficients = np.stack([descent.coefficients.T for descent in path], axis=-1)
	gaps = np.array([descent.gap / len(x) for descent in path])
	if return_n_iter:
		return sequence, coefficients, gaps, [descent.n_iter for descent in path]

	return sequence, coefficients, gaps


def lasso_path(
	x: ArrayLike,
	y: ArrayLike,
	*,
	eps: float = 1e-3,
	alphas: int | ArrayLike = 100,
	precompute: bool | Literal["auto"] | ArrayLike = "auto",
	xy: ArrayLike | None = None,
	copy_x: bool = True,
	coef_init: ArrayLike | None = None,
	return_n_iter: bool = False,
	positive: bool = False,
	max_iter: int = 1000,
	tol: float = 1e-4,
	selection: Selection = "cyclic",
	random_state: Seed = None,
) -> Path:
	"""Penalties from the largest, with the coefficients and the dual gap at each of them."""
	return enet_path(
		x,
		y,
		l1_ratio=1.0,
		eps=eps,
		alphas=alphas,
		precompute=precompute,
		xy=xy,
		copy_x=copy_x,
		coef_init=coef_init,
		return_n_iter=return_n_iter,
		positive=positive,
		max_iter=max_iter,
		tol=tol,
		selection=selection,
		random_state=random_state,
	)


def _grid(
	products: np.ndarray, scale: float, eps: float, count: int, *, positive: bool
) -> np.ndarray:
	if scale == 0:
		raise ValueError("l1_ratio=0 has no largest penalty to start from, so give the alphas")

	# The smallest penalty that leaves every coefficient at zero.
	sizes = np.linalg.norm(products, axis=1) if products.ndim == 2 else np.abs(products)
	largest = float((products if positive else sizes).max()) / scale
	smallest = float(np.finfo(products.dtype).resolution)
	if largest <= smallest:
		return np.full(count, smallest)

	return np.geomspace(largest, largest * eps, count)


def _penalties(alphas: ArrayLike) -> np.ndarray:
	penalties = np.asarray(alphas, dtype=np.float64)
	if penalties.ndim != 1:
		raise ValueError(f"alphas must be an integer or a 1D array, got {alphas!r}")
	if not (np.isfinite(penalties) & (penalties >= 0)).all():
		raise ValueError("alphas must be finite and non-negative")

	return np.sort(penalties)[::-1]
