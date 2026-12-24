"""Side-effect-free N3-B2 candidate planning and bounded semantic fusion."""
from copy import deepcopy
import numpy as np


def candidate_plan(navigator, obstacle_map, pose, frontier, horizon=10):
    """Plan on private copies, preserving counters, maps and resolver state."""
    if horizon < 1:
        raise ValueError('horizon must be positive')
    private = deepcopy(navigator)
    result = private._plan(deepcopy(obstacle_map), np.array(pose, copy=True),
                           np.array(frontier, copy=True))
    result = deepcopy(result)
    if isinstance(result, dict):
        result['prediction_actions'] = list(result.get('actions', []))[:horizon]
        # The planner includes the initial pose. Keep only executed successors.
        n = len(result['prediction_actions'])
        result['prediction_poses'] = list(result.get('predicted', []))[1:n + 1]
    return result


def gains(views, binary, accumulated, cell_area=.0025):
    """Both memories share exactly the same deduplicated BEV support."""
    binary = np.asarray(binary).reshape(-1)
    accumulated = np.asarray(accumulated).reshape(-1)
    if binary.shape != accumulated.shape:
        raise ValueError('memory support differs')
    if np.any((accumulated < 0) | (accumulated > 1)):
        raise ValueError('evidence outside [0,1]')
    arrays = [np.asarray(v, dtype=np.int64).reshape(-1) for v in views]
    ids = np.unique(np.concatenate(arrays)) if arrays else np.empty(0, dtype=np.int64)
    if len(ids) and (ids.min() < 0 or ids.max() >= binary.size):
        raise ValueError('visibility outside memory support')
    return dict(area=len(ids)*cell_area,
                binary=float((1-binary[ids]).sum())*cell_area,
                accumulated=float((1-accumulated[ids]).sum())*cell_area)


def choose(values, gain, supported, mode='tie', epsilon=.01, weight=.015, g0=5.):
    """Unknown support retains original priority. Missing semantics stay missing."""
    v = np.asarray(values, float)
    g = np.asarray(gain, float)
    ok = np.asarray(supported, bool) & np.isfinite(g) & (g >= 0)
    valid = np.isfinite(v) & (v != -1)
    if not len(v):
        return None
    first = int(np.argmax(np.where(valid, v, -np.inf))) if valid.any() else 0
    if len(v) == 1 or not valid[first] or not ok[first]:
        return first
    close = valid & (v >= v[first]-epsilon)
    if mode == 'tie':
        if not np.all(ok[close]):
            return first
        options = np.flatnonzero(close)
        best = options[np.argmax(g[options])]
        return int(best) if g[best] > g[first]+1e-9 else first
    if mode != 'soft':
        raise ValueError(mode)
    # An unsupported semantic competitor prevents an unfair bonus comparison.
    if not np.all(ok[valid]):
        return first
    score = np.where(valid, v + weight*g/(g+g0), -np.inf)
    return int(np.argmax(score))
