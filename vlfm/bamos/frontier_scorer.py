"""Our VLFM/BAMOS fusion; this normalization is not from original BAMOS."""
import numpy as np
from .detection_model import detection_probability
from .information_gain import information_gain
from .visibility import map_indices, predicted_visibility


def normalize(values):
    x = np.asarray(values, float)
    if not len(x): return x
    if not np.isfinite(x).all(): raise ValueError('nonfinite score')
    span = np.ptp(x)
    return (x - x.min()) / span if span > 1e-12 else np.zeros_like(x)


def joint_ranking(semantic, ig, fusion_lambda):
    """Stable min-max per decision. Constant/missing IG falls back unchanged."""
    s = np.asarray(semantic, float)
    g = np.asarray(ig, float)
    if not 0 <= fusion_lambda <= 1: raise ValueError('lambda')
    original = np.arange(len(s))
    sn = normalize(s)
    if fusion_lambda == 0: return original, sn, 'lambda_zero'
    if g.shape != s.shape or not np.isfinite(g).all(): return original, sn, 'ig_unavailable'
    if len(g) < 2 or np.ptp(g) <= 1e-12: return original, sn, 'ig_constant'
    score = (1 - fusion_lambda) * sn + fusion_lambda * normalize(g)
    return np.argsort(-score, kind='stable'), score, 'joint'


def reachable_view(frontier, robot_xy, obstacle_map, reachable):
    # Reachable surrogate <=0.5m before the existing Frontier, never a new
    # navigation target. No assumption of executable arbitrary yaw is made.
    d = np.asarray(frontier) - robot_xy
    length = np.linalg.norm(d)
    direction = d / max(length, 1e-12)
    points = np.asarray(frontier)[None, :] - np.minimum(np.linspace(0, .5, 6), length)[:, None] * direction
    px, ok = map_indices(points, obstacle_map)
    valid = ok & reachable[px[:, 1], px[:, 0]]
    choices = np.flatnonzero(valid)
    return points[choices[0]] if len(choices) else None


def score_frontiers(belief, frontiers, semantic, robot_xy, heading, obstacle_map, fov, max_depth, config):
    import cv2
    if obstacle_map is None:
        return [], np.arange(len(frontiers)), np.asarray(semantic), 'map_unavailable'
    # Connected component of known traversable space; no ground-truth geometry.
    known = (obstacle_map.explored_area & obstacle_map._navigable_map.astype(bool)).astype('uint8')
    rp, inside = map_indices(np.asarray(robot_xy)[None, :], obstacle_map)
    reachable = np.zeros_like(known, bool)
    if inside[0] and known[rp[0, 1], rp[0, 0]]:
        flooded = known.copy()
        cv2.floodFill(flooded, None, tuple(rp[0]), 2, flags=4)
        reachable = flooded == 2
    rows = []
    igs = []
    for i, (frontier, value) in enumerate(zip(frontiers, semantic)):
        q = reachable_view(frontier, np.asarray(robot_xy), obstacle_map, reachable)
        delta = np.asarray(frontier) - robot_xy
        yaw = float(np.arctan2(delta[1], delta[0])) if np.linalg.norm(delta) > 1e-6 else float(heading)
        visible = np.zeros(len(belief.xy), bool) if q is None else predicted_visibility(
            belief.xy, q, yaw, obstacle_map, fov, max_depth)
        r = detection_probability(np.r_[visible, 0.], config.detection_probability, config.false_positive_probability)
        ig, p = information_gain(belief.probabilities, r)
        igs.append(float(ig[0]))
        rows.append({
            'frontier_id': f'{frontier[0]:.4f},{frontier[1]:.4f}',
            'frontier_xy': np.asarray(frontier).tolist(),
            'semantic_score_raw': float(value),
            'predicted_view_xy': q.tolist() if q is not None else None,
            'predicted_yaw': yaw,
            'prediction_reason': 'known_reachable_approach' if q is not None else 'no_known_reachable_view',
            'predicted_visible_cells': int(visible.sum()),
            'predicted_detection_probability': float(p[0]),
            'information_gain': float(ig[0]),
            'original_rank': i
        })
    order, joint, reason = joint_ranking(semantic, igs, config.fusion_lambda)
    gn = normalize(igs)
    sn = normalize(semantic)
    ranks = np.argsort(order)
    for i, row in enumerate(rows):
        row.update(semantic_score_normalized=float(sn[i]),
                   information_gain_normalized=float(gn[i]),
                   joint_score=float(joint[i]),
                   joint_rank=int(ranks[i]))
    return rows, order, joint, reason


def preview_selection(policy, points, values, cycle_values):
    """Read-only deployed hysteresis/cycle preview, from _get_best_frontier.

    Counterfactual uses the current actual policy history, not an independent
    rollout. Final actual selection is logged after original postprocessing.
    """
    from vlfm.utils.geometry_utils import closest_point_within_threshold
    if not len(points): return None
    last = policy._last_frontier
    if not np.array_equal(last, np.zeros(2)):
        matches = [i for i, p in enumerate(points) if np.array_equal(p, last)]
        index = matches[0] if matches else closest_point_within_threshold(points, last, threshold=.5)
        if index != -1 and values[index] + .01 > policy._last_value: return points[index]
    robot = policy._observations_cache['robot_xy']
    for p in points:
        if not policy._acyclic_enforcer.check_cyclic(robot, p, cycle_values): return p
    # Mirror deployed fallback without repairing/changing its distance choice.
    raw = policy._observations_cache.get('frontier_sensor', points)
    return points[max(range(len(raw)), key=lambda i: np.linalg.norm(raw[i] - robot))]
