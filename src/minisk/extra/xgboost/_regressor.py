"""XGBoost Regressor."""

from collections.abc import Sequence
from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.columns import squeezed
from minisk._core.estimator import Regressor
from minisk.extra.xgboost._data import as_target_columns
from minisk.extra.xgboost._evaluation import EvalSet, paired_eval_sets
from minisk.extra.xgboost._model import XGBBase
from minisk.extra.xgboost._objectives import Objective


class XGBRegressor(XGBBase, Regressor):
	"""XGBoost Regressor."""

	def __init__(self, *, objective: Objective = "reg:squarederror", **kwargs: Any) -> None:
		super().__init__(objective=objective, **kwargs)

	def fit(
		self,
		x: ArrayLike,
		y: ArrayLike,
		*,
		sample_weight: ArrayLike | None = None,
		base_margin: ArrayLike | None = None,
		eval_set: EvalSet | None = None,
		sample_weight_eval_set: Sequence[ArrayLike | None] | None = None,
		base_margin_eval_set: Sequence[ArrayLike | None] | None = None,
	) -> Self:
		"""Fit the trees to the targets, round after round."""
		samples = np.asarray(x)
		eval_sets = paired_eval_sets(eval_set, sample_weight_eval_set, base_margin_eval_set)
		self._fit(
			samples,
			as_target_columns(y, len(samples)),
			kind="regression",
			n_classes=0,
			sample_weight=sample_weight,
			base_margin=base_margin,
			eval_sets=eval_sets,
		)

		return self

	def predict(
		self,
		x: ArrayLike,
		*,
		output_margin: bool = False,
		validate_features: bool = True,
		base_margin: ArrayLike | None = None,
		iteration_range: tuple[int, int] | None = None,
	) -> np.ndarray:
		"""Predicted targets, or raw scores if ``output_margin``, as float32."""
		margins = self._margins(x, base_margin, iteration_range)
		predictions = margins if output_margin else self._objective.transform(margins)

		return squeezed(predictions).astype(np.float32)
