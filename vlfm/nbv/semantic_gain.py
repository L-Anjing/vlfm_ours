"""Fixed dev calibration and physical gates for ExpectedArea ablations."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

CONFIG = Path(__file__).resolve().parents[2] / "config/semantic_calibration.json"
METHODS = {
    "global_legacy_sem_uniform_reobs": ("Global-Only Legacy Semantic + Uniform Re-obs", "legacy"),
    "uniform_global_local_legacy_sem": ("Uniform Global + Local-Only Legacy Semantic", "local_legacy"),
    "global_legacy_neutral_unseen_uniform_reobs": ("Global Legacy Semantic + Neutral Unseen Prior", "neutral_legacy"),
    "global_centered_relevance_uniform_reobs": ("Global Centered Target-Relevance + Uniform Re-obs", "centered_relevance"),
    "global_target_attenuation_uniform_reobs": ("Global Target-Relevance Attenuation + Uniform Re-obs", "target_attenuation"),
    "global_obs_attenuation_uniform_reobs": ("Global Observation-Only Attenuation + Uniform Re-obs", "obs_only_attenuation"),
}


@lru_cache(None)
def calibration():
    return json.loads(CONFIG.read_text())


def weights(mode, support, values=None, reference=None, beta_obs=None):
    mask = support >= .25
    w = np.ones(support.shape, dtype=np.float64)
    c = support[mask].astype(float)
    if mode == "obs_only_attenuation":
        w[mask] -= beta_obs * c
        return w
    v = values[mask].astype(float)
    if mode == "neutral_legacy":
        w[mask] = .5 + 3.75 * np.maximum(v, 0)
    else:
        z = np.tanh((v - reference["mu"]) / (reference["sigma"] + 1e-6))
        w[mask] += c * (.5 * np.minimum(z, 0) +
                        (.35 * np.maximum(z, 0) if mode == "centered_relevance" else 0))
    return w


def uniform_score(cand):
    return getattr(cand, "physical_score", cand.score)


def physical_gain(cand):
    return getattr(cand, "physical_gain", cand.j_unc)


def physical_order(pool):
    # Stable tie break uses original generation order, before semantic sorting.
    return sorted(pool, key=lambda pair: -uniform_score(pair[0]))


def relative_gate(score, pool, ratio):
    return score >= ratio * max(0., max(uniform_score(c) for c, _ in pool))
