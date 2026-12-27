"""Bounds on the penalty parameter."""

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_flag, as_matrix, as_real
from minisk._core.labels import as_single_labels
from minisk._core.parameters import check_choice


def l1_min_c(
	x: ArrayLike,
	y: ArrayLike,
	*,
	loss: Literal["squared_hinge", "log"] = "squared_hinge",
	fit_intercept: bool = True,
	intercept_scaling: float = 1.0,
) -> float:
	"""Largest ``c`` for which an absolute penalty leaves every coefficient at zero."""
	check_choice("loss", loss, ("squared_hinge", "log"))
	scaling = as_real("intercept_scaling", intercept_scaling, low=0, open_low=True)
	x = as_matrix(x).astype(np.float64, copy=False)
	classes, codes = as_single_labels(y, len(x))
	if as_flag("fit_intercept", fit_intercept):
		x = np.column_stack([x, np.full(len(x), scaling)])

	signs = np.where(codes[:, np.newaxis] == np.arange(len(classes)), 1.0, -1.0)
	steepest = np.abs(signs.T @ x).max()
	if steepest == 0:
		raise ValueError("The coefficients are zero for every c, since no feature tells y apart")

	return float((0.5 if loss == "squared_hinge" else 2.0) / steepest)
