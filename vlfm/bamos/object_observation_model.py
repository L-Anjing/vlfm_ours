"""Project measured 3D surfaces into CURRENT raw depth; no map/GT visibility."""
import numpy as np
from .object_association import sample


def visible_points(cloud, obs, tolerance=.08):
    xyz = np.asarray(cloud)[:, :3]
    camera = (xyz - obs.pose[:3, 3]) @ obs.pose[:3, :3]
    d = camera[:, 0]
    safe = np.maximum(d, 1e-8)
    height, width = obs.depth.shape
    uf = -camera[:, 1] * obs.fx / safe + width // 2
    vf = -camera[:, 2] * obs.fy / safe + height // 2
    inside = (d > max(obs.min_depth, .2)) & (d < obs.max_depth * .95)
    inside &= (uf >= 1) & (uf < width-1) & (vf >= 1) & (vf < height-1)
    u = np.clip(np.rint(uf).astype(int), 1, width-2)
    v = np.clip(np.rint(vf).astype(int), 1, height-2)
    valid = np.ones(len(d), bool)
    nearest = np.full(len(d), np.inf)
    for du in (-1, 0, 1):
        for dv in (-1, 0, 1):
            raw = obs.depth[v+dv, u+du]
            valid &= np.isfinite(raw) & (raw > 0) & (raw < 1)
            nearest = np.minimum(nearest, raw * (obs.max_depth-obs.min_depth) + obs.min_depth)
    return inside & valid & (d <= nearest + tolerance)


def observation_likelihood(cloud, obs, config):
    visibility = float(visible_points(sample(cloud), obs).mean())
    # PF is an associated false-detection rate for this hypothesis, not an
    # image-level false positive floor. Both likelihoods share the opportunity.
    return visibility, config.detection_probability * visibility, config.false_association_probability * visibility
