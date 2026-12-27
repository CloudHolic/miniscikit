"""Support vector machines."""

from minisk.svm._classifiers import SVC, NuSVC
from minisk.svm._linear_classifier import LinearSVC
from minisk.svm._linear_regressor import LinearSVR
from minisk.svm._one_class import OneClassSVM
from minisk.svm._penalty_bounds import l1_min_c
from minisk.svm._regressors import SVR, NuSVR

__all__ = ["SVC", "SVR", "LinearSVC", "LinearSVR", "NuSVC", "NuSVR", "OneClassSVM", "l1_min_c"]
