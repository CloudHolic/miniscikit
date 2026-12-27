"""Expectation-maximization for hidden Markov models."""

from dataclasses import dataclass

import numpy as np

from minisk._gaussian.covariances import CovarianceForm
from minisk.extra.hmmlearn._inference import ForwardBackward, Posterior
from minisk.extra.hmmlearn._monitor import ConvergenceMonitor
from minisk.extra.hmmlearn._priors import Priors


@dataclass(frozen=True)
class Parameters:
	"""Parameters of a hidden Markov model whose states emit samples of Gaussians."""

	form: CovarianceForm
	start: np.ndarray
	transitions: np.ndarray
	means: np.ndarray
	covariances: np.ndarray

	def precision_factors(self) -> np.ndarray:
		"""Factors of the inverse covariances, which must be positive definite."""
		try:
			return self.form.precision_factors(self.covariances)
		except np.linalg.LinAlgError as error:
			raise ValueError(
				"The covariance of a state is not positive definite, which happens if it has too "
				"few distinct samples. Use fewer states or a larger covars_prior"
			) from error

	def log_densities(self, X: np.ndarray) -> np.ndarray:
		"""Log density of each sample in each state."""
		return self.form.log_densities(X, self.means, self.precision_factors())


def train(
	X: np.ndarray,
	sequences: list[slice],
	parameters: Parameters,
	priors: Priors,
	*,
	forward_backward: ForwardBackward,
	updated: str,
	monitor: ConvergenceMonitor,
) -> Parameters:
	"""Parameters after updating those named by the letters in ``updated``."""
	while not monitor.converged:
		log_densities = parameters.log_densities(X)
		posteriors = [
			forward_backward(parameters.start, parameters.transitions, log_densities[rows])
			for rows in sequences
		]
		parameters = _update(X, posteriors, parameters, priors, updated)
		monitor.report(sum(posterior.log_likelihood for posterior in posteriors))

	parameters.precision_factors()

	return parameters


def _update(
	X: np.ndarray, posteriors: list[Posterior], old: Parameters, priors: Priors, updated: str
) -> Parameters:
	start, transitions, means, covariances = old.start, old.transitions, old.means, old.covariances
	states = np.concatenate([posterior.states for posterior in posteriors])
	counts = states.sum(axis=0)

	if "s" in updated:
		firsts = np.sum([posterior.states[0] for posterior in posteriors], axis=0)
		start = _probabilities(firsts + priors.start - 1, start)
	if "t" in updated:
		moves = np.sum([posterior.transitions for posterior in posteriors], axis=0)
		transitions = _probabilities(moves + priors.transitions - 1, transitions)
	if "m" in updated:
		weights = priors.mean_weights[:, np.newaxis]
		sums = weights * priors.means + states.T @ X
		means = _ratio(sums, weights + counts[:, np.newaxis], means)
	if "c" in updated:
		scatters = old.form.scatters(X, states, means)
		scatters = scatters + old.form.scatters(priors.means, np.diag(priors.mean_weights), means)
		totals = priors.covariance_weights + old.form.totals(counts)
		covariances = _ratio(priors.covariances + scatters, totals, covariances)

	return Parameters(old.form, start, transitions, means, covariances)


def _probabilities(counts: np.ndarray, old: np.ndarray) -> np.ndarray:
	# A probability of 0 rules a transition out, which a prior must not undo.
	counts = np.where(old == 0, 0, np.maximum(counts, 0))

	return _ratio(counts, counts.sum(axis=-1, keepdims=True), old)


def _ratio(sums: np.ndarray, totals: np.ndarray, old: np.ndarray) -> np.ndarray:
	"""Ratios, or the old values of states that nothing is known about."""
	totals = np.broadcast_to(totals, sums.shape)

	return np.divide(sums, totals, out=old.copy(), where=totals > np.finfo(np.float64).tiny)
