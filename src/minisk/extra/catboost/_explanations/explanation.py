"""Importance of the features of a trained model, as it is asked for."""

from dataclasses import dataclass, field, replace
from functools import partial

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_flag, as_integer, as_member
from minisk._core.parameters import check_choice
from minisk.extra.catboost._data import TrainingData, as_baseline, as_weights, training_data
from minisk.extra.catboost._explanations.feature_groups import FeatureGroups, feature_groups
from minisk.extra.catboost._explanations.importance import (
	EFstrType,
	loss_changes,
	prediction_changes,
	prediction_difference,
	split_interactions,
)
from minisk.extra.catboost._explanations.sage import sage_values
from minisk.extra.catboost._explanations.shap import (
	EShapCalcType,
	by_feature,
	contributions_against,
	feature_interactions,
	group_contributions,
	rescaled_contributions,
)
from minisk.extra.catboost._fitted import Fitted
from minisk.extra.catboost._group_data import GroupArguments, group_data
from minisk.extra.catboost._metrics.metric import Metric, metric_of_loss
from minisk.extra.catboost._objectives.label_pairs import with_pairs
from minisk.extra.catboost._predictions import chances
from minisk.extra.catboost._settings.loss_traits import is_ranking

type Data = ArrayLike | tuple[ArrayLike, ArrayLike]


@dataclass(frozen=True)
class ImportanceArguments:
	"""Samples to find the importance by, and how."""

	data: Data | None
	sample_weight: ArrayLike | None
	baseline: ArrayLike | None
	shap_mode: str
	model_output: str
	interaction_indices: list[int | str] | None
	shap_calc_type: EShapCalcType | str
	reference_data: Data | None
	sage_n_samples: int
	sage_batch_size: int
	sage_detect_convergence: bool
	grouping: GroupArguments = field(default_factory=GroupArguments)


def feature_importance(
	fitted: Fitted, kind: EFstrType | str, given: ImportanceArguments
) -> np.ndarray:
	"""Importance of the features, for the whole model or for each of the samples."""
	model, kind = fitted.model, as_member("importance_type", kind, EFstrType)
	if kind is EFstrType.FeatureImportance:
		ranks = is_ranking(fitted.loss_name)
		kind = EFstrType.LossFunctionChange if ranks else EFstrType.PredictionValuesChange
	if kind is EFstrType.Interaction:
		return split_interactions(model, fitted.n_features)
	if given.data is None:
		if kind is EFstrType.PredictionValuesChange:
			return prediction_changes(model, model.leaf_weights(), fitted.n_features)
		raise ValueError(f"{kind.name} needs data")

	explained, has_labels = _explained(fitted, given.data, given)
	match kind:
		case EFstrType.LossFunctionChange | EFstrType.SageValues:
			if not has_labels:
				raise ValueError(f"{kind.name} needs data=(x, y) with the targets")
			metric = metric_of_loss(fitted.task)
			judged = _judged(explained, metric, fitted.params.random_seed)
			if kind is EFstrType.SageValues:
				return _sage_values(fitted, judged, metric, given)
			groups = feature_groups(model.columns.columns, fitted.n_features)
			return loss_changes(model, judged, groups, metric)
		case EFstrType.PredictionDiff:
			if len(explained.samples) != 2 or fitted.categorical or fitted.task.n_outputs > 1:
				raise ValueError(
					"PredictionDiff needs two samples, and a model with one output and "
					"without categorical features"
				)
			return prediction_difference(model, explained.samples)
		case EFstrType.ShapValues | EFstrType.ShapInteractionValues:
			return _contributions(fitted, kind, given, explained, has_labels=has_labels)

	covers = model.leaf_covers(explained.samples, explained.targets.weights)

	return prediction_changes(model, covers, fitted.n_features)


def _explained(fitted: Fitted, data: Data, given: ImportanceArguments) -> tuple[TrainingData, bool]:
	"""Samples to explain with all that is given of them, and whether that has the targets."""
	x, y = data if isinstance(data, tuple) else (data, None)
	samples, _ = fitted.new_samples(x)
	n_samples, multipliers = len(samples), fitted.multipliers
	if y is None:
		targets, multipliers = np.zeros((n_samples, fitted.task.n_targets)), None
	else:
		targets = fitted.convert(y, n_samples)
	if targets.shape[1] != fitted.task.n_targets:
		raise ValueError(f"Expected {fitted.task.n_targets} targets, got {targets.shape[1]}")

	found = training_data(
		samples,
		targets,
		as_weights(given.sample_weight, n_samples),
		multipliers,
		as_baseline(given.baseline, n_samples, fitted.task.n_outputs),
		group_data(given.grouping, n_samples),
	)

	return found, y is not None


def _judged(explained: TrainingData, metric: Metric, seed: int) -> TrainingData:
	"""Samples with the pairs that the ``metric`` reads, if it does."""
	if metric.max_pairs is None:
		return explained

	targets = with_pairs(explained.targets, metric.max_pairs, np.random.default_rng(seed))

	return replace(explained, targets=targets)


def _sage_values(
	fitted: Fitted, explained: TrainingData, metric: Metric, given: ImportanceArguments
) -> np.ndarray:
	return sage_values(
		fitted.model,
		explained,
		metric,
		n_rounds=as_integer("sage_n_samples", given.sage_n_samples, low=1),
		batch_size=as_integer("sage_batch_size", given.sage_batch_size, low=1),
		stops_early=as_flag("sage_detect_convergence", given.sage_detect_convergence),
		rng=np.random.default_rng(fitted.params.random_seed),
	)


def _contributions(
	fitted: Fitted,
	kind: EFstrType,
	given: ImportanceArguments,
	explained: TrainingData,
	*,
	has_labels: bool,
) -> np.ndarray:
	"""Contributions of the features, or of each two of them, to the prediction of each sample."""
	check_choice("shap_mode", given.shap_mode, ("Auto", "UsePreCalc", "NoPreCalc"))
	groups = feature_groups(fitted.model.columns.columns, fitted.n_features)
	way = as_member("shap_calc_type", given.shap_calc_type, EShapCalcType)
	if kind is EFstrType.ShapValues:
		found = _shap_values(fitted, given, explained, groups, way, has_labels=has_labels)
	elif way is not EShapCalcType.Regular or given.reference_data is not None:
		raise ValueError(
			"Only 'Regular' SHAP without reference_data is supported for ShapInteractionValues"
		)
	else:
		found = feature_interactions(fitted.model, explained.samples, groups)
		found = _chosen(found, given.interaction_indices, fitted.names)

	return found[:, 0] if fitted.task.n_outputs == 1 else found


def _shap_values(
	fitted: Fitted,
	given: ImportanceArguments,
	explained: TrainingData,
	groups: FeatureGroups,
	way: EShapCalcType,
	*,
	has_labels: bool,
) -> np.ndarray:
	"""Contributions of the features to each output of each sample, and last their base."""
	model, samples, output = fitted.model, explained.samples, given.model_output
	check_choice("model_output", output, ("Raw", "Probability", "LossFunction"))
	if output != "Raw" and given.reference_data is None:
		raise ValueError(f"model_output={output!r} needs reference_data")

	if given.reference_data is None:
		found = group_contributions(model, samples, groups, way)
	else:
		x = given.reference_data
		reference, _ = fitted.new_samples(x[0] if isinstance(x, tuple) else x)
		match output:
			case "Raw":
				found = contributions_against(model, samples, reference, groups)
			case "Probability":
				if fitted.classes is None:
					raise ValueError("Probabilities need a model that classifies")
				found = rescaled_contributions(
					model, samples, reference, groups, partial(chances, loss=fitted.loss_name)
				)
			case _:
				if is_ranking(fitted.loss_name):
					raise ValueError("A ranking loss has no value for a sample alone")
				if not has_labels or fitted.task.n_outputs > 1:
					raise ValueError(
						"model_output='LossFunction' needs data=(x, y) with the targets, and a "
						"model with one output"
					)
				loss = partial(metric_of_loss(fitted.task).of_each, explained.targets.y)
				found = rescaled_contributions(model, samples, reference, groups, loss)

	found = by_feature(found, groups)

	# The other output is not a prediction but the logarithm of its deviation.
	return found[:, :1] if fitted.loss_name == "RMSEWithUncertainty" else found


def _chosen(found: np.ndarray, indices: list[int | str] | None, names: list[str]) -> np.ndarray:
	"""Interactions of all the features, or of only the two that are given."""
	if indices is None:
		return found
	if not isinstance(indices, list) or len(indices) != 2:
		raise ValueError(f"interaction_indices must be a list of two features, got {indices!r}")

	pair, last = [], found.shape[-1] - 1
	for given in indices:
		if isinstance(given, str) and given not in names:
			raise ValueError(f"No feature is named {given!r}")
		number = names.index(given) if isinstance(given, str) else given
		pair.append(as_integer("interaction_indices", number, low=0, high=last - 1))

	kept = [*dict.fromkeys(pair), last]
	chosen = found[:, :, kept][:, :, :, kept]
	if len(kept) == 3:
		chosen[:, :, [0, 1], [0, 1]] = 0

	return chosen
