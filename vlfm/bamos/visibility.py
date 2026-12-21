"""Measured RGB-D visibility and predicted map visibility are separate functions.

VLFM camera coordinates: forward +x, left +y, up +z. Target hypotheses use a
horizontal plane, explicitly not full 3D volume visibility.
"""
import numpy as np


def actual_visibility(xy, obs, target_height=0.8):
    xyz = np.c_[xy, np.full(len(xy), target_height)]
    camera = (xyz - obs.pose[:3, 3]) @ obs.pose[:3, :3]
    forward = camera[:, 0]
    safe = np.maximum(forward, 1e-10)
    h, w = obs.depth.shape
    uf = -camera[:, 1] * obs.fx / safe + w // 2
    vf = -camera[:, 2] * obs.fy / safe + h // 2
    inside = (forward > obs.min_depth) & (forward < obs.max_depth) & (uf >= 1) & (uf < w - 1) & (vf >= 1) & (vf < h - 1)
    u = np.clip(np.rint(uf).astype(int), 1, w - 2)
    v = np.clip(np.rint(vf).astype(int), 1, h - 2)
    # Require a valid 3x3 patch; use its nearest surface to avoid seeing through
    # holes or thin occluders. Invalid/saturated depth never implies visibility.
    valid = np.ones(len(xy), bool)
    nearest = np.full(len(xy), np.inf)
    for dv in (-1, 0, 1):
        for du in (-1, 0, 1):
            d = obs.depth[v + dv, u + du]
            valid &= np.isfinite(d) & (d > 0) & (d < 1)
            nearest = np.minimum(nearest, d * (obs.max_depth - obs.min_depth) + obs.min_depth)
    return inside & valid & (forward <= nearest + 0.03)


def map_indices(xy, obstacle_map):
    # BaseMap._xy_to_px returns (column,row), including its axis reversal.
    px = obstacle_map._xy_to_px(np.asarray(xy))
    ok = (px[:, 0] >= 0) & (px[:, 0] < obstacle_map.size) & (px[:, 1] >= 0) & (px[:, 1] < obstacle_map.size)
    px = np.clip(px, 0, obstacle_map.size - 1)
    return px, ok


def predicted_visibility(xy, position, yaw, obstacle_map, fov, max_depth):
    """Conservative 2D ray traversal: unknown/occupied cells block transmission.

    Endpoint occupancy is allowed (a target can be on furniture); every preceding
    cell must be observed and clear. Heading is the predicted arrival direction,
    not an executed yaw or an oracle best orientation.
    """
    delta = xy - np.asarray(position)
    distance = np.linalg.norm(delta, axis=1)
    angle = np.arctan2(delta[:, 1], delta[:, 0]) - yaw
    angle = np.arctan2(np.sin(angle), np.cos(angle))
    visible = (distance > 0.1) & (distance < max_depth) & (np.abs(angle) < fov / 2)
    ids = np.flatnonzero(visible)
    if not len(ids): return visible
    # Sample at <= half map cell spacing, with vectorization over hypotheses.
    endpoint_px, _ = map_indices(xy, obstacle_map)
    n = max(2, int(np.ceil(max_depth * obstacle_map.pixels_per_meter * 2)))
    for t in np.linspace(0, 1, n, endpoint=False):
        if not len(ids): break
        points = np.asarray(position) + delta[ids] * t
        px, ok = map_indices(points, obstacle_map)
        endpoint_cell = (px == endpoint_px[ids]).all(axis=1)
        clear = ok & obstacle_map.explored_area[px[:, 1], px[:, 0]] & (
            ~obstacle_map._map[px[:, 1], px[:, 0]].astype(bool) | endpoint_cell)
        visible[ids[~clear]] = False
        ids = ids[clear]
    return visible
