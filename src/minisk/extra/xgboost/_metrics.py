"""Evaluation metrics, each comparing the targets with the predictions."""

import math
from collections.abc import Callable

import numpy as np

type Metric = Callable[[np.ndarray, np.ndarray, np.ndarray], float]

EPSILON = 1e-16
MAXIMIZED = {"auc", "aucpr"}


def metric_for(name: str, *, huber_slope: float, alphas: np.ndarray | None) -> Metric:
	"""Metric of this name, from targets, predictions and sample weights, one row per sample."""
	base, _, argument = name.partition("@")
	match base:
		case "rmse":
			return lambda y, p, w: math.sqrt(_mean((p - y) ** 2, w))
		case "rmsle":
			return lambda y, p, w: math.sqrt(_mean((np.log1p(p) - np.log1p(y)) ** 2, w))
		case "mae":
			return lambda y, p, w: _mean(np.abs(p - y), w)
		case "mape":
			return lambda y, p, w: _mean(np.abs((y - p) / y), w)
		case "mphe":
			delta = huber_slope
			return lambda y, p, w: _mean(delta**2 * (np.sqrt(1 + ((p - y) / delta) ** 2) - 1), w)
		case "logloss":
			return _logloss
		case "error":
			threshold = float(argument) if argument else 0.5
			return lambda y, p, w: _mean((p > threshold) != y, w)
		case "merror":
			return lambda y, p, w: _mean(p.argmax(axis=1) != y[:, 0], w)
		case "mlogloss":
			return _multi_logloss
		case "auc":
			return lambda y, p, w: _per_class(_auc, y, p, w, weighted=True)
		case "aucpr":
			return lambda y, p, w: _per_class(_aucpr, y, p, w, weighted=False)
		case "poisson-nloglik":
			return lambda y, p, w: _mean(p - y * np.log(p) + _log_gamma(y + 1), w)
		case "gamma-nloglik":
			return lambda y, p, w: _mean(y / p + np.log(p), w)
		case "gamma-deviance":
			return lambda y, p, w: _mean(2 * (np.log(p / y) + y / p - 1), w)
		case "tweedie-nloglik":
			power = float(argument) if argument else 1.5
			if not 1 <= power < 2:
				raise ValueError(f"tweedie variance power must be in [1, 2), got {power}")
			return lambda y, p, w: _mean(
				-y * p ** (1 - power) / (1 - power) + p ** (2 - power) / (2 - power), w
			)
		case "cox-nloglik":
			return _cox
		case "quantile":
			if alphas is None:
				raise ValueError('metric "quantile" needs quantile_alpha')
			return lambda y, p, w: _pinball(y, p, w, alphas)

	raise ValueError(f"Unknown metric: {name!r}")


def _mean(values: np.ndarray, weights: np.ndarray) -> float:
	"""Weighted mean over the samples and their outputs."""
	values = values.reshape(len(weights), -1)

	return float((weights @ values).sum() / (weights.sum() * values.shape[1]))


def _logloss(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
	"""Log loss with each probability kept above 0, as it is for a raw score taken as one."""
	positive, negative = np.maximum(p, EPSILON), np.maximum(1 - p, EPSILON)

	return _mean(-(y * np.log(positive) + (1 - y) * np.log(negative)), w)


def _multi_logloss(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
	chosen = p[np.arange(len(p)), y[:, 0].astype(np.intp)]

	return _mean(-np.log(np.clip(chosen, EPSILON, 1 - EPSILON)), w)


def _log_gamma(values: np.ndarray) -> np.ndarray:
	return np.vectorize(math.lgamma, otypes=[np.float64])(values)


def _cox(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
	"""Negative partial log-likelihood per event, which ignores the sample weights."""
	times, margins = np.abs(y[:, 0]), np.log(p[:, 0])
	events = y[:, 0] > 0
	distinct, codes = np.unique(times, return_inverse=True)
	shift = margins.max()
	risks = np.cumsum(np.bincount(codes, np.exp(margins - shift), minlength=len(distinct))[::-1])[
		::-1
	]
	terms = margins[events] - shift - np.log(risks[codes[events]])

	return float(-terms.sum() / events.sum())


def _pinball(y: np.ndarray, p: np.ndarray, w: np.ndarray, alphas: np.ndarray) -> float:
	residuals = y - p
	losses = np.maximum(alphas * residuals, (alphas - 1) * residuals)

	return float(np.mean([w @ column / w.sum() for column in losses.T]))


def _per_class(
	area: Callable[[np.ndarray, np.ndarray, np.ndarray], float],
	y: np.ndarray,
	p: np.ndarray,
	w: np.ndarray,
	*,
	weighted: bool,
) -> float:
	"""Area for two classes, or the mean of the areas of each class against the others."""
	if p.ndim == 1 or p.shape[1] == 1:
		return area(y.reshape(len(y), -1)[:, 0] == 1, p.reshape(len(p), -1)[:, 0], w)

	labels = y[:, 0].astype(np.intp)
	areas = np.array([area(labels == k, p[:, k], w) for k in range(p.shape[1])])
	if not weighted:
		return float(areas.mean())

	shares = np.bincount(labels, w, minlength=p.shape[1])

	return float(shares @ areas / shares.sum())


def _curve(
	positive: np.ndarray, scores: np.ndarray, w: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
	"""Weight of the positives and negatives scored at least each distinct score, descending."""
	order = np.argsort(-scores, kind="stable")
	ends = np.flatnonzero(np.diff(scores[order], append=-np.inf))
	true = np.cumsum(np.where(positive[order], w[order], 0.0))[ends]
	false = np.cumsum(np.where(positive[order], 0.0, w[order]))[ends]

	return np.concatenate([[0.0], true]), np.concatenate([[0.0], false])


def _auc(positive: np.ndarray, scores: np.ndarray, w: np.ndarray) -> float:
	true, false = _curve(positive, scores, w)
	if true[-1] == 0 or false[-1] == 0:
		return math.nan

	return float(np.trapezoid(true, false) / (true[-1] * false[-1]))


def _aucpr(positive: np.ndarray, scores: np.ndarray, w: np.ndarray) -> float:
	"""Area under the precision-recall curve, interpolated between its points."""
	true, false = _curve(positive, scores, w)
	if true[-1] == 0:
		return math.nan

	area = 0.0
	for a in range(len(true) - 1):
		step = true[a + 1] - true[a]
		if step <= 0:
			continue
		slope = (false[a + 1] - false[a]) / step
		start, growth = true[a] + false[a], 1 + slope
		area += step / growth
		if start > 0:
			area += (true[a] - start / growth) / growth * math.log((start + growth * step) / start)

	return area / true[-1]
