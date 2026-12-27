"""Record of the training of a hidden Markov model."""

from dataclasses import dataclass, field

from minisk._core.caller import warn_caller
from minisk.exceptions import ConvergenceWarning


@dataclass
class ConvergenceMonitor:
	"""Log-likelihood before each update, which decides when the training ends."""

	tol: float
	n_iter: int
	history: list[float] = field(default_factory=list)

	@property
	def iter(self) -> int:
		"""Number of updates."""
		return len(self.history)

	@property
	def converged(self) -> bool:
		"""Whether the updates ran out or the last gain was below ``tol``."""
		if self.iter == self.n_iter:
			return True

		return self.iter > 1 and self.history[-1] - self.history[-2] < self.tol

	def report(self, log_likelihood: float) -> None:
		"""Record the log-likelihood of one more update."""
		if self.history and log_likelihood < self.history[-1] - 1e-10 * abs(self.history[-1]):
			warn_caller(
				f"The log-likelihood fell from {self.history[-1]} to {log_likelihood}, "
				"which priors far from the data can cause",
				ConvergenceWarning,
			)
		self.history.append(log_likelihood)
