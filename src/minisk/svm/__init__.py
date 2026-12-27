"""Support vector machines."""

from minisk.svm._classifiers import SVC, NuSVC
from minisk.svm._one_class import OneClassSVM
from minisk.svm._regressors import SVR, NuSVR

__all__ = ["SVC", "SVR", "NuSVC", "NuSVR", "OneClassSVM"]
