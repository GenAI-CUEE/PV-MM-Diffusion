"""Sample-based CRPS, as used to score PVMM's stored samples.

Copied from the evaluation pipeline that produced the reported numbers (function crps_samples, unchanged).
"""
import numpy as np


def crps_samples(pv_true, pv_samples, kind="biased"):
    """Empirical CRPS from samples. pv_true (N, H), pv_samples (N, S, H). Returns (N, H).

    kind='biased'  integral of the empirical CDF, matches the papers' definition
    kind='fair'    unbiased in S, use for cross-method comparison
    """
    x = np.sort(np.asarray(pv_samples, dtype=np.float64), axis=1)
    y = np.asarray(pv_true, dtype=np.float64)[:, None, :]
    s = x.shape[1]
    term1 = np.abs(x - y).mean(axis=1)
    i = np.arange(s, dtype=np.float64)[None, :, None]
    g = ((2.0 * i - (s - 1.0)) * x).sum(axis=1)          # sum_{i<j} |x_i - x_j|
    if s == 1:
        return term1
    if kind == "biased":
        return term1 - g / (s ** 2)
    if kind == "fair":
        return term1 - g / (s * (s - 1.0))
    raise ValueError(kind)
