"""Learning rate chosen from the number of rows and iterations."""

import math

DEFAULT_RATE = 0.03
LARGEST_RATE = 0.5
LOSS_GROUPS = {
	"RMSE": "RMSE",
	"Logloss": "Logloss",
	"MultiLogloss": "Logloss",
	"MultiCrossEntropy": "Logloss",
	"MultiClass": "MultiClass",
}
# Slope by the log of the rows, intercept, and slope by the log of the thousands of iterations,
# for each loss, whether it starts from the average, and whether the best iteration is kept.
COEFFICIENTS = {
	("RMSE", True, False): (0.158, -4.287, -0.813),
	("RMSE", True, True): (0.157, -4.062, -0.610),
	("RMSE", False, False): (0.178, -4.473, -0.760),
	("RMSE", False, True): (0.189, -4.383, -0.623),
	("Logloss", False, False): (0.427, -7.525, -0.917),
	("Logloss", False, True): (0.247, -5.158, -0.435),
	("Logloss", True, False): (0.408, -7.299, -0.928),
	("Logloss", True, True): (0.246, -5.127, -0.451),
	("MultiClass", False, False): (0.051, -2.889, -0.845),
	("MultiClass", False, True): (0.020, -2.364, -0.382),
}


def automatic_rate(
	loss: str, n_rows: int, iterations: int, *, keeps_best: bool, from_average: bool
) -> float:
	"""Learning rate for training ``loss`` with these numbers of rows and iterations."""
	if loss not in LOSS_GROUPS:
		return DEFAULT_RATE

	by_rows, intercept, by_iterations = COEFFICIENTS[LOSS_GROUPS[loss], from_average, keeps_best]
	rate = math.exp(
		by_rows * math.log(n_rows) + intercept + by_iterations * math.log(iterations / 1000)
	)
	rounded = math.floor(rate * 1e6 + 0.5) / 1e6

	return min(rounded or rate, LARGEST_RATE)
