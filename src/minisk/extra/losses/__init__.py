"""Losses of raw predictions with their first and second derivatives."""

from minisk._losses.absolute_error import AbsoluteError
from minisk._losses.cox import Cox
from minisk._losses.fair import Fair
from minisk._losses.gamma import Gamma
from minisk._losses.hinge import Hinge
from minisk._losses.huber import Huber
from minisk._losses.logistic import Logistic
from minisk._losses.poisson import Poisson
from minisk._losses.pseudo_huber import PseudoHuber
from minisk._losses.quantile import Quantile
from minisk._losses.softmax import Softmax
from minisk._losses.squared_error import SquaredError
from minisk._losses.squared_log_error import SquaredLogError
from minisk._losses.tweedie import Tweedie

__all__ = [
	"AbsoluteError",
	"Cox",
	"Fair",
	"Gamma",
	"Hinge",
	"Huber",
	"Logistic",
	"Poisson",
	"PseudoHuber",
	"Quantile",
	"Softmax",
	"SquaredError",
	"SquaredLogError",
	"Tweedie",
]
