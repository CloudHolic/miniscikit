
"""Hidden Markov model with Gaussian emissions."""

import math
from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.caller import warn_caller
from minisk._core.estimator import Estimator
from minisk._core.inputs import as_integer, as_matrix, as_real, as_shaped
from minisk._core.parameters import check_choice, check_enough_samples, check_probabilities
from minisk._core.random import Seed, as_generator
from minisk._gaussian.covariances import COVARIANCE_FORMS, CovarianceForm
from minisk.cluster import KMeans
from minisk.exceptions import NotFittedError
from minisk.extra.hmmlearn._data import sequences_of
from minisk.extra.hmmlearn._inference import (
	FORWARD_BACKWARD,
	ForwardBackward,
	Posterior,
	most_likely_path,
	path_log_probability,
)
from minisk.extra.hmmlearn._monitor import ConvergenceMonitor
from minisk.extra.hmmlearn._priors import (
	Priors,
	broadcast_prior,
	concentrations,
	covariance_priors,
)
from minisk.extra.hmmlearn._training import Parameters, train

_ATTRIBUTES = {"s": "startprob_", "t": "transmat_", "m": "means_", "c": "_covars"}
_DECODERS = ("viterbi", "map")


class GaussianHMM(Estimator):
	"""Sequences whose hidden states follow a Markov chain and emit samples of Gaussians."""

	startprob_: np.ndarray
	transmat_: np.ndarray
	means_: np.ndarray
	monitor_: ConvergenceMonitor

	def __init__(
		self,
		n_components: int = 1,
		covariance_type: Literal["spherical", "diag", "full", "tied"] = "diag",
		min_covar: float = 1e-3,
		startprob_prior: ArrayLike = 1.0,
		transmat_prior: ArrayLike = 1.0,
		means_prior: ArrayLike = 0,
		means_weight: ArrayLike = 0,
		covars_prior: ArrayLike = 1e-2,
		covars_weight: ArrayLike = 1,
		algorithm: Literal["viterbi", "map"] = "viterbi",
		random_state: Seed = None,
		n_iter: int = 10,
		tol: float = 1e-2,
		params: str = "stmc",
		init_params: str = "stmc",
		implementation: Literal["log", "scaling"] = "log",
	) -> None:
		self.n_components = n_components
		self.covariance_type = covariance_type
		self.min_covar = min_covar
		self.startprob_prior = startprob_prior
		self.transmat_prior = transmat_prior
		self.means_prior = means_prior
		self.means_weight = means_weight
		self.covars_prior = covars_prior
		self.covars_weight = covars_weight
		self.algorithm = algorithm
		self.random_state = random_state
		self.n_iter = n_iter
		self.tol = tol
		self.params = params
		self.init_params = init_params
		self.implementation = implementation

	@property
	def n_features(self) -> int:
		"""Number of features that each state emits."""
		self._check_set("means_")

		return np.shape(self.means_)[-1]

	@property
	def covars_(self) -> np.ndarray:
		"""Covariance matrix of each state, set in the shape of the ``covariance_type``."""
		self._check_set("_covars", "means_")
		covariances = self._as_covariances(self._covars, self.n_features)

		return self._form().matrices(covariances, self.n_components, self.n_features).copy()

	@covars_.setter
	def covars_(self, values: ArrayLike) -> None:
		self._covars = self._as_covariances(values, np.atleast_1d(values).shape[-1])

	def fit(self, X: ArrayLike, lengths: ArrayLike | None = None) -> Self:
		"""Find the parameters that make the sequences and the priors most likely."""
		monitor = ConvergenceMonitor(
			as_real("tol", self.tol), as_integer("n_iter", self.n_iter, low=0)
		)
		check_choice("covariance_type", self.covariance_type, COVARIANCE_FORMS)
		check_choice("algorithm", self.algorithm, _DECODERS)
		forward_backward = self._forward_backward()
		for name, letters in (("params", self.params), ("init_params", self.init_params)):
			if not isinstance(letters, str) or not set(letters) <= set(_ATTRIBUTES):
				raise ValueError(f"{name} must hold only the letters of 'stmc', got {letters!r}")

		X = as_matrix(X).astype(np.float64)
		sequences = sequences_of(lengths, len(X))
		priors = self._priors(X.shape[1])
		start = self._start(X)
		sizes = self._parameter_counts(X.shape[1])
		n_updated = sum(sizes[letter] for letter in set(self.params))
		if n_updated > X.size:
			warn_caller(
				f"{n_updated} parameters are fitted to only {X.size} values, "
				"which has no unique solution",
				UserWarning,
			)

		reached = train(
			X,
			sequences,
			start,
			priors,
			forward_backward=forward_backward,
			updated=self.params,
			monitor=monitor,
		)
		self.startprob_ = reached.start
		self.transmat_ = reached.transitions
		self.means_ = reached.means
		self._covars = reached.covariances
		self.monitor_ = monitor

		return self

	def decode(
		self,
		X: ArrayLike,
		lengths: ArrayLike | None = None,
		algorithm: Literal["viterbi", "map"] | None = None,
	) -> tuple[float, np.ndarray]:
		"""Log probability of the decoded states together with the samples, and the states."""
		algorithm = self.algorithm if algorithm is None else algorithm
		check_choice("algorithm", algorithm, _DECODERS)
		forward_backward = self._forward_backward()

		parameters, log_densities = self._observe(X, lengths)
		chain = parameters.start, parameters.transitions
		if algorithm == "viterbi":
			paths = [most_likely_path(*chain, part) for part in log_densities]
		else:
			paths = [forward_backward(*chain, part).states.argmax(axis=1) for part in log_densities]
		scores = [
			path_log_probability(path, *chain, part)
			for path, part in zip(paths, log_densities, strict=True)
		]

		return sum(scores), np.concatenate(paths)

	def predict(self, X: ArrayLike, lengths: ArrayLike | None = None) -> np.ndarray:
		"""State of each sample, decoded by ``algorithm``."""
		return self.decode(X, lengths)[1]

	def predict_proba(self, X: ArrayLike, lengths: ArrayLike | None = None) -> np.ndarray:
		"""Probability of each state for each sample, given its whole sequence."""
		return self.score_samples(X, lengths)[1]

	def score_samples(
		self, X: ArrayLike, lengths: ArrayLike | None = None
	) -> tuple[float, np.ndarray]:
		"""Log-likelihood of the sequences, and the probability of each state for each sample."""
		posteriors = self._posteriors(X, lengths)

		return (
			sum(posterior.log_likelihood for posterior in posteriors),
			np.concatenate([posterior.states for posterior in posteriors]),
		)

	def score(self, X: ArrayLike, lengths: ArrayLike | None = None) -> float:
		"""Log-likelihood of the sequences."""
		return self.score_samples(X, lengths)[0]

	def aic(self, X: ArrayLike, lengths: ArrayLike | None = None) -> float:
		"""Akaike information criterion on the sequences, where lower is better."""
		log_likelihood = self.score(X, lengths)

		return 2 * sum(self._parameter_counts(self.n_features).values()) - 2 * log_likelihood

	def bic(self, X: ArrayLike, lengths: ArrayLike | None = None) -> float:
		"""Bayesian information criterion on the sequences, where lower is better."""
		log_likelihood, states = self.score_samples(X, lengths)
		n_parameters = sum(self._parameter_counts(self.n_features).values())

		return n_parameters * math.log(len(states)) - 2 * log_likelihood

	def sample(
		self, n_samples: int = 1, random_state: Seed = None, currstate: int | None = None
	) -> tuple[np.ndarray, np.ndarray]:
		"""One random sequence and its states, starting in the state ``currstate`` if given."""
		parameters = self._parameters()
		n_samples = as_integer("n_samples", n_samples, low=1)
		rng = as_generator(self.random_state if random_state is None else random_state)

		n_components, n_features = parameters.means.shape
		draws = rng.random(n_samples)
		steps = np.cumsum(parameters.transitions, axis=1)
		steps /= steps[:, -1:]
		if currstate is None:
			first = np.cumsum(parameters.start)
			state = int(np.searchsorted(first / first[-1], draws[0], side="right"))
		else:
			state = as_integer("currstate", currstate, low=0, high=n_components - 1)

		states = np.full(n_samples, state)
		for t in range(1, n_samples):
			state = int(np.searchsorted(steps[state], draws[t], side="right"))
			states[t] = state

		matrices = parameters.form.matrices(parameters.covariances, n_components, n_features)
		factors = np.linalg.cholesky(matrices)
		noise = rng.standard_normal((n_samples, n_features))

		return parameters.means[states] + np.einsum("nij,nj->ni", factors[states], noise), states

	def get_stationary_distribution(self) -> np.ndarray:
		"""Probabilities of the states that a transition leaves unchanged."""
		self._check_set("transmat_")
		n_components = self._n_states()
		transitions = self._as_probabilities("transmat_", (n_components, n_components))

		# The last equation makes the probabilities sum to 1.
		equations = np.vstack([transitions.T - np.eye(len(transitions)), np.ones(len(transitions))])
		solution = np.linalg.lstsq(equations, np.eye(len(equations))[-1])[0]
		solution = np.maximum(solution, 0)

		return solution / solution.sum()

	def _n_states(self) -> int:
		return as_integer("n_components", self.n_components, low=1)

	def _form(self) -> CovarianceForm:
		check_choice("covariance_type", self.covariance_type, COVARIANCE_FORMS)

		return COVARIANCE_FORMS[self.covariance_type]

	def _forward_backward(self) -> ForwardBackward:
		check_choice("implementation", self.implementation, FORWARD_BACKWARD)

		return FORWARD_BACKWARD[self.implementation]

	def _check_set(self, *names: str) -> None:
		for name in names:
			if not hasattr(self, name):
				raise NotFittedError(f"{name.strip('_')} is not set, call fit or set it first")

	def _as_covariances(self, values: ArrayLike, n_features: int) -> np.ndarray:
		form = self._form()
		n_components = self._n_states()
		shape = form.shape(n_components, n_features)
		covariances = as_shaped("covars_", values, shape, np.dtype(np.float64))
		form.check("covars_", covariances)

		return covariances

	def _as_probabilities(self, name: str, shape: tuple[int, ...]) -> np.ndarray:
		probabilities = as_shaped(name, getattr(self, name), shape, np.dtype(np.float64))
		check_probabilities(name, probabilities)

		return probabilities

	def _parameters(self) -> Parameters:
		self._check_set("startprob_", "transmat_", "means_", "_covars")
		n_components = self._n_states()
		n_features = self.n_features

		return Parameters(
			self._form(),
			self._as_probabilities("startprob_", (n_components,)),
			self._as_probabilities("transmat_", (n_components, n_components)),
			as_shaped("means_", self.means_, (n_components, n_features), np.dtype(np.float64)),
			self._as_covariances(self._covars, n_features),
		)

	def _parameter_counts(self, n_features: int) -> dict[str, int]:
		n_components = self._n_states()

		return {
			"s": n_components - 1,
			"t": n_components * (n_components - 1),
			"m": n_components * n_features,
			"c": self._form().n_parameters(n_components, n_features),
		}

	def _priors(self, n_features: int) -> Priors:
		n_components = self._n_states()
		means = broadcast_prior("means_prior", self.means_prior, (n_components, n_features))
		weights = broadcast_prior("means_weight", self.means_weight, (n_components, 1), low=0)

		return Priors(
			concentrations("startprob_prior", self.startprob_prior, (n_components,)),
			concentrations("transmat_prior", self.transmat_prior, (n_components, n_components)),
			means,
			weights[:, 0],
			*covariance_priors(
				self.covariance_type,
				self.covars_prior,
				self.covars_weight,
				n_components,
				n_features,
			),
		)

	def _start(self, X: np.ndarray) -> Parameters:
		n_components, n_features = self._n_states(), X.shape[1]
		min_covar = as_real("min_covar", self.min_covar, low=0)
		rng = as_generator(self.random_state)
		form = self._form()

		present = {letter for letter, name in _ATTRIBUTES.items() if hasattr(self, name)}
		replaced = [letter for letter in _ATTRIBUTES if letter in present & set(self.init_params)]
		if replaced:
			warn_caller(
				f"The parameters {', '.join(replaced)} are already set, but they start again "
				"because init_params has their letters",
				UserWarning,
			)
		kept = present - set(self.init_params)
		even = np.full(n_components, 1 / n_components)

		if "s" in kept:
			start = self._as_probabilities("startprob_", (n_components,))
		else:
			start = rng.dirichlet(even)
		if "t" in kept:
			transitions = self._as_probabilities("transmat_", (n_components, n_components))
		else:
			transitions = rng.dirichlet(even, n_components)
		if "m" in kept:
			shape = n_components, n_features
			means = as_shaped("means_", self.means_, shape, np.dtype(np.float64))
		else:
			check_enough_samples(len(X), n_components=n_components)
			seed = int(rng.integers(2**32))
			means = KMeans(n_components, n_init=10, random_state=seed).fit(X).cluster_centers_
		if "c" in kept:
			covariances = self._as_covariances(self._covars, n_features)
		else:
			if len(X) < 2:
				raise ValueError("The first covariances need at least 2 samples, got 1")
			whole = np.atleast_2d(np.cov(X.T))
			covariances = form.with_diagonal(form.repeated(whole, n_components), min_covar)

		return Parameters(form, start, transitions, means, covariances)

	def _observe(
		self, X: ArrayLike, lengths: ArrayLike | None
	) -> tuple[Parameters, list[np.ndarray]]:
		parameters = self._parameters()
		X = as_matrix(X).astype(np.float64)
		if X.shape[1] != self.n_features:
			raise ValueError(f"Expected {self.n_features} features, got {X.shape[1]}")
		log_densities = parameters.log_densities(X)

		return parameters, [log_densities[rows] for rows in sequences_of(lengths, len(X))]

	def _posteriors(self, X: ArrayLike, lengths: ArrayLike | None) -> list[Posterior]:
		forward_backward = self._forward_backward()
		parameters, log_densities = self._observe(X, lengths)

		return [
			forward_backward(parameters.start, parameters.transitions, part)
			for part in log_densities
		]
