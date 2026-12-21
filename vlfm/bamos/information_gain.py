"""NumPy adaptation of BAMOS planning/utility.py:ig_loc, Eq.4 (MIT).

All hypotheses, including the exterior, must appear in pi and r. Units: nats.
"""
import numpy as np


def binary_entropy(p):
    p = np.asarray(p, dtype=float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any(): raise ValueError('entropy probability')
    # Explicit 0 log 0 avoids NaNs at deterministic observations.
    with np.errstate(divide='ignore', invalid='ignore'):
        return -np.where(p > 0, p * np.log(p), 0) - np.where(p < 1, (1 - p) * np.log1p(-p), 0)


def information_gain(probabilities, r):
    pi = np.asarray(probabilities, float)
    r = np.atleast_2d(np.asarray(r, float))
    if pi.ndim != 1 or r.shape[1] != len(pi) or (pi < 0).any() or not np.isclose(pi.sum(), 1):
        raise ValueError('belief')
    p_detect = r @ pi
    ig = binary_entropy(p_detect) - (binary_entropy(r) * pi).sum(axis=1)
    return np.maximum(ig, 0), p_detect
