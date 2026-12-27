"""Probabilities and most likely path of the hidden states of one sequence."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from minisk._core.numeric import softmax


@dataclass(frozen=True)
class Posterior:
	"""What the observations of a sequence tell about its states."""

	log_likelihood: float
	states: np.ndarray
	transitions: np.ndarray


type ForwardBackward = Callable[[np.ndarray, np.ndarray, np.ndarray], Posterior]


def log_forward_backward(
	start: np.ndarray, transitions: np.ndarray, log_densities: np.ndarray
) -> Posterior:
	"""Posterior computed with the logarithms of all probabilities."""
	n_samples = len(log_densities)
	with np.errstate(divide="ignore"):
		log_transitions = np.log(transitions)
		forward = np.empty_like(log_densities)
		forward[0] = np.log(start) + log_densities[0]

	for t in range(1, n_samples):
		arriving = np.logaddexp.reduce(forward[t - 1][:, np.newaxis] + log_transitions, axis=0)
		forward[t] = arriving + log_densities[t]

	backward = np.zeros_like(log_densities)
	expected = np.zeros_like(transitions)
	for t in range(n_samples - 1, 0, -1):
		leaving = log_transitions + log_densities[t] + backward[t]
		backward[t - 1] = np.logaddexp.reduce(leaving, axis=1)
		# The whole log-likelihood has a rounding error that is too large to divide by.
		total = np.logaddexp.reduce(forward[t - 1] + backward[t - 1])
		expected += np.exp(forward[t - 1][:, np.newaxis] + leaving - total)

	log_likelihood = float(np.logaddexp.reduce(forward[-1]))

	return Posterior(log_likelihood, softmax(forward + backward, axis=1), expected)


def scaled_forward_backward(
	start: np.ndarray, transitions: np.ndarray, log_densities: np.ndarray
) -> Posterior:
	"""Posterior computed with probabilities that are scaled to sum to 1 at each step."""
	peaks = log_densities.max(axis=1, keepdims=True)
	densities = np.exp(log_densities - peaks)
	forward = np.empty_like(densities)
	scales = np.empty(len(densities))

	arriving = start
	for t, density in enumerate(densities):
		joint = arriving * density
		scales[t] = joint.sum()
		if scales[t] == 0:
			raise ValueError("The probabilities are too small to scale, use implementation='log'")
		forward[t] = joint / scales[t]
		arriving = forward[t] @ transitions

	backward = np.ones_like(densities)
	weighted = densities / scales[:, np.newaxis]
	for t in range(len(densities) - 1, 0, -1):
		weighted[t] *= backward[t]
		backward[t - 1] = transitions @ weighted[t]

	expected = transitions * (forward[:-1].T @ weighted[1:])
	log_likelihood = float(np.log(scales).sum() + peaks.sum())

	return Posterior(log_likelihood, forward * backward, expected)


FORWARD_BACKWARD: dict[str, ForwardBackward] = {
	"log": log_forward_backward,
	"scaling": scaled_forward_backward,
}


def most_likely_path(
	start: np.ndarray, transitions: np.ndarray, log_densities: np.ndarray
) -> np.ndarray:
	"""States with the highest probability as a whole, found by the Viterbi algorithm."""
	with np.errstate(divide="ignore"):
		log_transitions = np.log(transitions)
		best = np.log(start) + log_densities[0]

	origins = np.zeros(log_densities.shape, np.int64)
	for t in range(1, len(log_densities)):
		arriving = best[:, np.newaxis] + log_transitions
		origins[t] = arriving.argmax(axis=0)
		best = arriving.max(axis=0) + log_densities[t]

	path = np.empty(len(log_densities), np.int64)
	path[-1] = best.argmax()
	for t in range(len(path) - 1, 0, -1):
		path[t - 1] = origins[t, path[t]]

	return path


def path_log_probability(
	path: np.ndarray, start: np.ndarray, transitions: np.ndarray, log_densities: np.ndarray
) -> float:
	"""Log probability of the path together with the observations."""
	with np.errstate(divide="ignore"):
		log_steps = np.log(transitions[path[:-1], path[1:]])
		log_first = np.log(start[path[0]])

	return float(log_first + log_steps.sum() + log_densities[np.arange(len(path)), path].sum())
