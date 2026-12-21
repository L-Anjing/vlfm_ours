"""Small deterministic spatial association, not category-wide merging/tracking."""
import numpy as np


def sample(cloud, n=128):
    return cloud[np.linspace(0, len(cloud) - 1, min(n, len(cloud))).astype(int), :3]


def match_cloud(cloud, hypotheses, category, config):
    a = sample(cloud)
    candidates = []
    for h in hypotheses:
        if h.category != category: continue
        b = sample(h.point_cloud)
        if np.linalg.norm(a.mean(0) - b.mean(0)) > config.association_distance: continue
        distance = np.linalg.norm(a[:, None] - b[None, :], axis=2)
        overlap = max(float((distance.min(0) < config.overlap_distance).mean()),
                      float((distance.min(1) < config.overlap_distance).mean()))
        if overlap >= config.min_overlap: candidates.append((h, overlap))
    if len(candidates) > 1: return None, 'ambiguous', [h.hypothesis_id for h, _ in candidates]
    if candidates: return candidates[0][0], 'matched', []
    return None, 'new', []
