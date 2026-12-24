"""Leaf estimation, starting value and sampling that each loss allows and uses by default."""

from dataclasses import dataclass, replace

from minisk.extra.catboost._descriptions import Description

# Losses with an output for each class, for each label, and with probabilities for labels.
MULTICLASS = ("MultiClass", "MultiClassOneVsAll")
MULTILABEL = ("MultiLogloss", "MultiCrossEntropy")
PROBABILITY = ("CrossEntropy", "MultiCrossEntropy")


@dataclass(frozen=True)
class LossTraits:
	"""What the parameters may be and are by default when a loss is trained."""

	classifies: bool = False
	# Whether the labels are 0 and 1, rather than probabilities or numbers of the classes.
	binary_labels: bool = False
	# Default number of steps of a long training, None where the method can't be used.
	newton_steps: int | None = 1
	gradient_steps: int = 1
	has_exact_leaves: bool = False
	# Whether training starts from the average by default, None where it can't.
	starts_from_average: bool | None = None
	samples_by_bayesian: bool = False
	multiple_targets: bool = False
	options: tuple[str, ...] = ()

	@property
	def method(self) -> str:
		"""Default leaf estimation method."""
		if self.has_exact_leaves:
			return "Exact"

		return "Gradient" if self.newton_steps is None else "Newton"


_MEDIAN = LossTraits(newton_steps=None, has_exact_leaves=True, starts_from_average=True)
_QUANTILE = replace(_MEDIAN, options=("alpha", "delta"))
_SQUARED = LossTraits(starts_from_average=True, samples_by_bayesian=True, multiple_targets=True)
_LABELS = LossTraits(classifies=True, newton_steps=10, gradient_steps=40, multiple_targets=True)
_BINARY = replace(
	_LABELS, multiple_targets=False, starts_from_average=False, options=("proba_border",)
)
_CLASSES = LossTraits(classifies=True, gradient_steps=10, samples_by_bayesian=True)

LOSSES = {
	"RMSE": LossTraits(starts_from_average=True),
	"MAE": _MEDIAN,
	"Quantile": _QUANTILE,
	"MultiQuantile": _QUANTILE,
	"MAPE": _MEDIAN,
	"RMSPE": LossTraits(has_exact_leaves=True, starts_from_average=False),
	"LogCosh": LossTraits(has_exact_leaves=True),
	"LogLinQuantile": LossTraits(newton_steps=None, options=("alpha",)),
	"Lq": LossTraits(options=("q",)),
	"Huber": LossTraits(options=("delta",)),
	"Expectile": LossTraits(newton_steps=5, gradient_steps=10, options=("alpha",)),
	"Poisson": LossTraits(newton_steps=10),
	"Tweedie": LossTraits(options=("variance_power",)),
	"RMSEWithUncertainty": LossTraits(),
	"Cox": LossTraits(),
	"SurvivalAft": LossTraits(multiple_targets=True, options=("dist", "scale")),
	"MultiRMSE": _SQUARED,
	"MultiRMSEWithMissingValues": _SQUARED,
	"Logloss": replace(_BINARY, binary_labels=True),
	"CrossEntropy": _BINARY,
	"Focal": LossTraits(
		classifies=True, binary_labels=True, options=("focal_alpha", "focal_gamma")
	),
	"MultiClass": _CLASSES,
	"MultiClassOneVsAll": _CLASSES,
	"MultiLogloss": replace(_LABELS, binary_labels=True),
	"MultiCrossEntropy": _LABELS,
}


def traits_of(loss: Description) -> LossTraits:
	"""Traits of the ``loss``, after a check of its name and the names of its options."""
	if loss.name not in LOSSES:
		raise ValueError(f"{loss.name} loss is not supported")

	traits = LOSSES[loss.name]
	loss.check_options((*traits.options, "hints"))
	if loss.name == "Lq" and loss.real("q", low=1) < 2:
		return replace(traits, newton_steps=None)

	return traits
