import numpy as np

def intraclass_correlation_fisher(x1, x2):
    # Find indices where NaN values are present in either array
    nan_indices = np.isnan(x1) | np.isnan(x2)

    # Remove NaN indices from both arrays
    x1 = x1[~nan_indices]
    x2 = x2[~nan_indices]
    N = len(x1)
    x_bar = 0.5 * np.sum(x1 + x2) / N
    s2 = 0.5 * (np.sum((x1 - x_bar) ** 2) + np.sum((x2 - x_bar) ** 2)) / N
    numerator = np.sum((x1 - x_bar) * (x2 - x_bar))
    denominator = N * s2
    r = numerator / denominator
    return r

def intraclass_correlation_pearson(x1, x2):
    # Find indices where NaN values are present in either array
    nan_indices = np.isnan(x1) | np.isnan(x2)

    # Remove NaN indices from both arrays
    x1 = x1[~nan_indices]
    x2 = x2[~nan_indices]
    N = len(x1)
    x1_bar = np.sum(x1) / N
    x2_bar = np.sum(x2) / N
    numerator = np.sum((x1 - x1_bar) * (x2 - x2_bar))
    denominator = np.sqrt((np.sum((x1 - x1_bar) ** 2) * np.sum((x2 - x2_bar) ** 2)))
    r = numerator / denominator
    return r


