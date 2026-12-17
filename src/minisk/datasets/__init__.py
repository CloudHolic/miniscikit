"""Synthetic datasets."""

from minisk.datasets._blobs import make_blobs
from minisk.datasets._classification import make_classification
from minisk.datasets._moons import make_moons
from minisk.datasets._regression import make_regression

__all__ = ["make_blobs", "make_classification", "make_moons", "make_regression"]
