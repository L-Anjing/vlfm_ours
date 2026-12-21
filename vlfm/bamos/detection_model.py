"""BAMOS Eq.2 with constant area response; parameters are uncalibrated hypotheses."""
import numpy as np


def detection_probability(visibility, eta_t=0.5, eta_f=0.01):
    if not 0 <= eta_t <= 1 or not 0 <= eta_f <= 1: raise ValueError('detector probabilities')
    v = np.asarray(visibility, dtype=float)
    if not np.isfinite(v).all() or ((v < 0) | (v > 1)).any(): raise ValueError('visibility')
    return eta_f + (1 - eta_f) * eta_t * v


def negative_likelihood(visibility, eta_t=0.5, eta_f=0.01):
    # Divide every hypothesis by the same (1-eta_f) factor. Hidden and exterior
    # hypotheses have likelihood 1 exactly; equivalent posterior to Eq.3.
    if eta_f == 1: return np.zeros_like(visibility, dtype=float)
    return (1 - detection_probability(visibility, eta_t, eta_f)) / (1 - eta_f)


def positive_likelihood(xy, centroids, visibility, workspace_area, sigma, eta_t, eta_f):
    """Eq.3 / runner.integrate: false-positive uniform + true Gaussian mixture.

    2D constant sigma, no size/surface-bias correction. Confidence never enters.
    Exterior has false-positive likelihood only. Equal instance mixture models
    one representative target, not independent multi-instance existence.
    """
    gaussians = []
    for c in centroids:
        delta = xy - np.asarray(c)[:2]
        gaussians.append(np.exp(-0.5 * np.sum(delta * delta, axis=1) / sigma**2) / (2 * np.pi * sigma**2))
    if not gaussians: return None
    density = np.mean(gaussians, axis=0)
    true = (1 - eta_f) * eta_t * np.asarray(visibility[:-1]) * density
    return np.r_[eta_f / workspace_area + true, eta_f / workspace_area]
