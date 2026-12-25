"""Warnings about what the code that calls the package gave to it."""

import os
import warnings
from pathlib import Path

PACKAGE = str(Path(__file__).parents[1]) + os.sep


def warn_caller(message: str, category: type[Warning]) -> None:
	"""Warn at the line outside the package that led here, however deep the call is."""
	warnings.warn(message, category, skip_file_prefixes=(PACKAGE,))
