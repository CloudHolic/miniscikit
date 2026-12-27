"""Gaussian mixture model."""

import math
from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.caller import warn_caller
from minisk._core.estimator import Estimator
from minisk._core.inputs import as_flag, as_integer, as_matrix, as_real, as_shaped
from minisk._core.numeric import logsumexp, softmax
from minisk._core.parameters import check_choice, check_enough_samples, check_probabilities
from minisk._core.random import Seed, as_generator
from minisk._gaussian.covariances import COVARIANCE_FORMS, CovarianceForm
from minisk.exceptions import ConvergenceWarning
from minisk.mixture._expectation_maximization import (
	Mixture,
	Run,
	estimate,
	maximize_likelihood,
	mixture_of,
)
from minisk.mixture._initialization import INITIALIZATIONS, initial_responsibilities


class GaussianMixture(Estimator):
	"""Density that is a weighted sum of Gaussians, each a component of the mixture."""

	weights_: np.ndarray
	means_: np.ndarray
	covariances_: np.ndarray
	precisions_: np.ndarray
	precisions_cholesky_: np.ndarray
	converged_: bool
	n_iter_: int
	lower_bound_: float
	lower_bounds_: list[float]

	def __init__(
		self,
		n_components: int = 1,
		*,
		covariance_type: Literal["full", "tied", "diag", "spherical"] = "full",
		tol: float = 1e-3,
		reg_covar: float = 1e-6,
		max_iter: int = 100,
		n_init: int = 1,
		init_params: Literal["kmeans", "k-means++", "random", "random_from_data"] = "kmeans",
		weights_init: ArrayLike | None = None,
		means_init: ArrayLike | None = None,
		precisions_init: ArrayLike | None = None,
		random_state: Seed = None,
		warm_start: bool = False,
	) -> None:
		self.n_components = n_components
		self.covariance_type = covariance_type
		self.tol = tol
		self.reg_covar = reg_covar
		self.max_iter = max_iter
		self.n_init = n_init
		self.init_params = init_params
		self.weights_init = weights_init
		self.means_init = means_init
		self.precisions_init = precisions_init
		self.random_state = random_state
		self.warm_start = warm_start

	def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> Self:
		"""Find the most likely mixture, keeping the best of ``n_init`` runs."""
		n_components = as_integer("n_components", self.n_components, low=1)
		reg_covar = as_real("reg_covar", self.reg_covar, low=0)
		tol = as_real("tol", self.tol, low=0)
		max_iter = as_integer("max_iter", self.max_iter, low=0)
		n_init = as_integer("n_init", self.n_init, low=1)
		warm_start = as_flag("warm_start", self.warm_start)
		check_choice("init_params", self.init_params, INITIALIZATIONS)
		form = self._form()
		rng = as_generator(self.random_state)

		X = as_matrix(X)
		check_enough_samples(len(X), n_components=n_components)
		if len(X) < 2:
			raise ValueError("A covariance needs at least 2 samples, got 1")
		samples = X.astype(np.float64)

		if warm_start and hasattr(self, "means_"):
			starts, bound = [self._reached(form, n_components, X.shape[1])], self.lower_bound_
		else:
			n_runs = 1 if warm_start else n_init
			given = self._given(form, n_components, X.shape[1])
			starts = [self._start(form, samples, given, reg_covar, rng) for _ in range(n_runs)]
			bound = -np.inf

		runs = [
			maximize_likelihood(
				samples, start, bound=bound, reg_covar=reg_covar, tol=tol, max_iter=max_iter
			)
			for start in starts
		]
		best = max(runs, key=lambda run: run.bounds[-1] if run.bounds else bound)
		self._store(best, bound, X)
		if max_iter > 0 and not best.converged:
			warn_caller(
				"The best run did not converge, try a larger max_iter or tol, or other init_params",
				ConvergenceWarning,
			)

		return self

	def fit_predict(self, X: ArrayLike, y: ArrayLike | None = None) -> np.ndarray:
		"""Fit to the samples and return the most probable component of each."""
		return self.fit(X).predict(X)

	def predict(self, X: ArrayLike) -> np.ndarray:
		"""Most probable component of each sample."""
		return self._log_joint(X).argmax(axis=1)

	def predict_proba(self, X: ArrayLike) -> np.ndarray:
		"""Probability of each component for each sample."""
		return softmax(self._log_joint(X), axis=1)

	def score_samples(self, X: ArrayLike) -> np.ndarray:
		"""Log density of each sample."""
		return logsumexp(self._log_joint(X), axis=1)

	def score(self, X: ArrayLike, y: ArrayLike | None = None) -> float:
		"""Mean log density of the samples."""
		return float(self.score_samples(X).mean())

	def sample(self, n_samples: int = 1) -> tuple[np.ndarray, np.ndarray]:
		"""Random samples and the component of each, in the order of the components."""
		self._check_fitted()
		n_samples = as_integer("n_samples", n_samples, low=1)
		rng = as_generator(self.random_state)

		weights = self.weights_.astype(np.float64)
		components = np.repeat(
			np.arange(len(weights)), rng.multinomial(n_samples, weights / weights.sum())
		)
		matrices = self._form().matrices(self.covariances_, *self.means_.shape)
		factors = np.linalg.cholesky(matrices.astype(np.float64))
		noise = rng.standard_normal((n_samples, self.n_features_in_))
		samples = self.means_[components] + np.einsum("nij,nj->ni", factors[components], noise)

		return samples, components

	def aic(self, X: ArrayLike) -> float:
		"""Akaike information criterion on the samples, where lower is better."""
		log_likelihood = float(self.score_samples(X).sum())

		return 2 * self._n_parameters() - 2 * log_likelihood

	def bic(self, X: ArrayLike) -> float:
		"""Bayesian information criterion on the samples, where lower is better."""
		log_densities = self.score_samples(X)
		penalty = self._n_parameters() * math.log(len(log_densities))

		return penalty - 2 * float(log_densities.sum())

	def _form(self) -> CovarianceForm:
		check_choice("covariance_type", self.covariance_type, COVARIANCE_FORMS)

		return COVARIANCE_FORMS[self.covariance_type]

	def _log_joint(self, X: ArrayLike) -> np.ndarray:
		X = self._as_new_samples(X)
		mixture = Mixture(
			self._form(),
			self.weights_,
			self.means_,
			self.covariances_,
			self.precisions_cholesky_,
		)

		return mixture.log_joint(X.astype(np.float64)).astype(X.dtype)

	def _n_parameters(self) -> int:
		n_components, n_features = self.means_.shape
		n_covariances = self._form().n_parameters(n_components, n_features)

		return n_components - 1 + n_components * n_features + n_covariances

	def _given(
		self, form: CovarianceForm, n_components: int, n_features: int
	) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
		weights = means = covariances = None
		dtype = np.dtype(np.float64)

		if self.weights_init is not None:
			weights = as_shaped("weights_init", self.weights_init, (n_components,), dtype)
			check_probabilities("weights_init", weights)
		if self.means_init is not None:
			means = as_shaped("means_init", self.means_init, (n_components, n_features), dtype)
		if self.precisions_init is not None:
			shape = form.shape(n_components, n_features)
			precisions = as_shaped("precisions_init", self.precisions_init, shape, dtype)
			form.check("precisions_init", precisions)
			covariances = form.inverses(precisions)

		return weights, means, covariances

	def _start(
		self,
		form: CovarianceForm,
		X: np.ndarray,
		given: tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None],
		reg_covar: float,
		rng: np.random.Generator,
	) -> Mixture:
		weights, means, covariances = given
		if weights is None or means is None or covariances is None:
			responsibilities = initial_responsibilities(X, self.n_components, self.init_params, rng)
			found = estimate(form, X, responsibilities, reg_covar)
			weights = found[0] if weights is None else weights
			means = found[1] if means is None else means
			covariances = found[2] if covariances is None else covariances

		return mixture_of(form, weights, means, covariances)

	def _reached(self, form: CovarianceForm, n_components: int, n_features: int) -> Mixture:
		dtype = np.dtype(np.float64)
		means = as_shaped("means_", self.means_, (n_components, n_features), dtype)
		shape = form.shape(n_components, n_features)
		covariances = as_shaped("covariances_", self.covariances_, shape, dtype)

		return mixture_of(form, self.weights_, means, covariances)

	def _store(self, run: Run, bound: float, X: np.ndarray) -> None:
		mixture = run.mixture
		self.weights_ = mixture.weights.astype(X.dtype)
		self.means_ = mixture.means.astype(X.dtype)
		self.covariances_ = mixture.covariances.astype(X.dtype)
		self.precisions_cholesky_ = mixture.factors.astype(X.dtype)
		self.precisions_ = mixture.form.inverses(mixture.covariances).astype(X.dtype)
		self.converged_ = run.converged
		self.n_iter_ = len(run.bounds)
		self.lower_bounds_ = run.bounds
		self.lower_bound_ = run.bounds[-1] if run.bounds else bound
		self.n_features_in_ = X.shape[1]
