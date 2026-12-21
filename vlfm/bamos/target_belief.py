"""2D representative target location + exterior hypothesis.

Bayesian log update adapted from BAMOS LocationBelief.update[_with_log_likelihood],
commit 685a0de; see LICENSE.BAMOS. Spatial prior and expansion are this project's
adaptation to unknown-layout VLFM, rather than BAMOS's fixed known candidate set.
"""
import math
import numpy as np


class TargetBelief:

    def __init__(self, resolution=0.5, extent=25.0, prior_sigma=15.0):
        if resolution <= 0 or prior_sigma <= 0 or extent <= 0: raise ValueError('grid parameters')
        self.resolution, self.prior_sigma = resolution, prior_sigma
        n = int(np.ceil(extent / resolution))
        self.bounds = (-n, n, -n, n)
        self._build_prior()
        self.reset()

    def _build_prior(self):
        x0, x1, y0, y1 = self.bounds
        self.keys = np.array([(x, y) for x in range(x0, x1) for y in range(y0, y1)], dtype=int)
        self.xy = (self.keys + 0.5) * self.resolution

        def interval(k):
            a = k * self.resolution / (self.prior_sigma * np.sqrt(2))
            b = (k + 1) * self.resolution / (self.prior_sigma * np.sqrt(2))
            return np.fromiter((0.5 * (math.erf(hi) - math.erf(lo)) for lo, hi in zip(a, b)), float)

        self.spatial_prior = interval(self.keys[:, 0]) * interval(self.keys[:, 1])
        self.prior = np.r_[self.spatial_prior, max(0., 1. - self.spatial_prior.sum())]

    def reset(self):
        with np.errstate(divide='ignore'):
            self.log_probability = np.log(self.prior)
        self.version = 0

    @property
    def probabilities(self):
        return np.exp(self.log_probability)

    @property
    def unknown_mass(self):
        return float(self.probabilities[-1])

    def expand(self, extent):
        """Refine exterior into new cells according to conditional Gaussian prior.

        Existing posterior masses are unchanged, with no renormalization of old
        evidence. VLFM's fixed map normally needs no expansion.
        """
        n = int(np.ceil(extent / self.resolution))
        if n <= self.bounds[1]: return
        old = {tuple(k): p for k, p in zip(self.keys, self.probabilities[:-1])}
        exterior = self.unknown_mass
        prior_exterior = self.prior[-1]
        self.bounds = (-n, n, -n, n)
        self._build_prior()
        vals = np.array(
            [old.get(tuple(k), exterior * p / prior_exterior) for k, p in zip(self.keys, self.spatial_prior)])
        vals = np.r_[vals, exterior * self.prior[-1] / prior_exterior]
        with np.errstate(divide='ignore'):
            self.log_probability = np.log(vals)
        self.version += 1

    def update(self, likelihood):
        likelihood = np.asarray(likelihood, dtype=float)
        if likelihood.shape != self.log_probability.shape or not np.isfinite(likelihood).all() or (likelihood
                                                                                                   < 0).any():
            raise ValueError('invalid likelihood')
        with np.errstate(divide='ignore'):
            unnorm = self.log_probability + np.log(likelihood)
        m = unnorm.max()
        if not np.isfinite(m): return {'updated': False, 'reason': 'model_inconsistency'}
        lse = m + np.log(np.exp(unnorm - m).sum())
        self.log_probability = unnorm - lse
        self.version += 1
        return {'updated': True, 'reason': 'bayes', 'log_evidence': float(lse)}
