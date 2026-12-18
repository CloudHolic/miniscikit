"""Exceptions and warnings raised across the library."""


class ConvergenceWarning(UserWarning):
	"""Issued when an iterative algorithm ends without a proper solution."""


class NotFittedError(ValueError, AttributeError):
	"""Raised when an estimator is used before it has been fitted."""


class UndefinedMetricWarning(UserWarning):
	"""Issued when a metric is undefined for the given input."""
