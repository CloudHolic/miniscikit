"""Line search of Moré and Thuente (1994)."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

type Objective = Callable[[np.ndarray], tuple[float, np.ndarray]]

# Shares of the first slope that the value has to follow and that may be left at the end.
DECREASE, CURVATURE = 1e-3, 0.9
# Relative width at which an interval is too narrow to search on.
WIDTH = 0.1


@dataclass(frozen=True)
class Point:
	"""A point with the value and the gradient of the objective there."""

	x: np.ndarray
	value: float
	gradient: np.ndarray


@dataclass(frozen=True)
class _Trial:
	step: float
	value: float
	slope: float


def line_search(
	objective: Objective,
	start: Point,
	direction: np.ndarray,
	*,
	step: float,
	max_step: float,
	max_evaluations: int,
) -> Point | None:
	"""Point along ``direction`` that meets the strong Wolfe conditions, or None if not found."""
	slope = float(start.gradient @ direction)
	required = DECREASE * slope

	best = other = _Trial(0.0, start.value, slope)
	bracketed, first_stage = False, True
	interval, previous_interval = max_step, 2 * max_step
	low, high = 0.0, 5 * step

	for _ in range(max_evaluations):
		x = start.x + step * direction
		value, gradient = objective(x)
		if not np.isfinite(value):
			max_step = max(step, best.step)
			step = (best.step + step) / 2
			continue

		point = Point(x, value, gradient)
		trial = _Trial(step, value, float(gradient @ direction))
		bound = start.value + step * required

		if value <= bound and abs(trial.slope) <= -CURVATURE * slope:
			return point
		if step == max_step and value <= bound and trial.slope <= required:
			return point
		if bracketed and (step <= low or step >= high or high - low <= WIDTH * high):
			return point if value <= start.value else None

		first_stage = first_stage and not (value <= bound and trial.slope >= 0)
		# Until a step decreases enough, the search is on the function minus the required line.
		tilt = required if first_stage and bound < value <= best.value else 0.0
		best, other, step, bracketed = _update(
			_tilted(best, tilt), _tilted(other, tilt), _tilted(trial, tilt), bracketed, low, high
		)
		best, other = _tilted(best, -tilt), _tilted(other, -tilt)

		if bracketed:
			if abs(other.step - best.step) >= 0.66 * previous_interval:
				step = best.step + 0.5 * (other.step - best.step)
			previous_interval, interval = interval, abs(other.step - best.step)
			low, high = min(best.step, other.step), max(best.step, other.step)
		else:
			low, high = step + 1.1 * (step - best.step), step + 4 * (step - best.step)

		step = min(max(step, 0.0), max_step)
		if bracketed and (step <= low or step >= high or high - low <= WIDTH * high):
			step = best.step

	return None


def _tilted(trial: _Trial, tilt: float) -> _Trial:
	return _Trial(trial.step, trial.value - trial.step * tilt, trial.slope - tilt)


def _update(
	best: _Trial, other: _Trial, trial: _Trial, bracketed: bool, low: float, high: float
) -> tuple[_Trial, _Trial, float, bool]:
	"""The interval that holds a minimizer after a trial, and the next step inside it."""
	opposite = trial.slope * best.slope < 0

	if trial.value > best.value:
		cubic, quadratic = _cubic(best, trial), _quadratic(best, trial)
		closer = abs(cubic - best.step) < abs(quadratic - best.step)
		step = cubic if closer else cubic + (quadratic - cubic) / 2

		return best, trial, step, True

	secant = _secant(best, trial)
	if opposite:
		cubic = _cubic(trial, best)
		step = cubic if abs(cubic - trial.step) > abs(secant - trial.step) else secant

		return trial, best, step, True

	if abs(trial.slope) < abs(best.slope):
		cubic = _cubic(trial, best, bounded=False)
		ahead = (cubic - trial.step) * (trial.step - best.step) > 0
		if not (np.isfinite(cubic) and ahead):
			cubic = high if trial.step > best.step else low

		nearer = abs(cubic - trial.step) < abs(secant - trial.step)
		if bracketed:
			step = cubic if nearer else secant
			limit = trial.step + 0.66 * (other.step - trial.step)
			step = min(limit, step) if trial.step > best.step else max(limit, step)
		else:
			step = min(max(secant if nearer else cubic, low), high)

		return trial, other, step, bracketed

	if bracketed:
		return trial, other, _cubic(trial, other), True

	return trial, other, high if trial.step > best.step else low, False


def _cubic(a: _Trial, b: _Trial, *, bounded: bool = True) -> float:
	"""Minimizer of the cubic through two trials, infinite if it has none and is not bounded."""
	theta = 3 * (a.value - b.value) / (b.step - a.step) + a.slope + b.slope
	scale = max(abs(theta), abs(a.slope), abs(b.slope))
	radicand = (theta / scale) ** 2 - (a.slope / scale) * (b.slope / scale)
	if radicand <= 0 and not bounded:
		return np.inf

	gamma = scale * np.sqrt(max(radicand, 0.0))
	if b.step < a.step:
		gamma = -gamma
	ratio = (gamma - a.slope + theta) / (2 * gamma - a.slope + b.slope)

	return a.step + ratio * (b.step - a.step)


def _quadratic(a: _Trial, b: _Trial) -> float:
	"""Minimizer of the parabola through both values and the slope at ``a``."""
	mean_slope = (a.value - b.value) / (b.step - a.step)

	return a.step + a.slope / (mean_slope + a.slope) / 2 * (b.step - a.step)


def _secant(a: _Trial, b: _Trial) -> float:
	"""Minimizer of the parabola through both slopes."""
	if a.slope == b.slope:
		return np.inf if b.step > a.step else -np.inf

	return b.step + b.slope / (b.slope - a.slope) * (a.step - b.step)
