"""Map-supported predicted observation of known surfaces for existing frontiers.

The virtual approach pose(s) only score an existing VLFM frontier; they never
become navigation goals and no future RGB-D or GT is used.  Unknown cells are
never assumed visible or free: they are absent from the observed surface map,
and BEV rays stop at the first unknown cell.
"""
import math
import numpy as np

from .surface_evidence import quality_from_geometry


def find_virtual_site(grid, point, robot_xy, config):
    ray = np.asarray(point, float) - np.asarray(robot_xy, float)
    dist = float(np.linalg.norm(ray))
    if dist < 1e-5:
        return None
    direction = ray / dist
    ppm = float(grid.pixels_per_meter)
    max_off = min(dist, float(config.virtual_max_site_distance))
    offsets = np.arange(0.0, max_off + 1e-6, 1.0 / ppm)
    if not len(offsets):
        return None
    sites = np.asarray(point, float)[None, :] - offsets[:, None] * direction[None, :]
    cols, rows = grid._xy_to_px(sites).T
    inside = ((cols >= 0) & (rows >= 0) & (cols < grid.size) & (rows < grid.size))
    if not inside.any():
        return None
    ids = np.flatnonzero(inside)
    valid = (grid.explored_area[rows[ids], cols[ids]] &
             grid._navigable_map[rows[ids], cols[ids]].astype(bool))
    ids = ids[valid]
    if not len(ids):
        return None
    target = min(float(config.virtual_site_distances[0]), max_off)
    i = int(ids[np.argmin(np.abs(offsets[ids] - target))])
    yaw = float(np.arctan2(direction[1], direction[0]))
    return sites[i], yaw


def unknown_boundary(grid, site, yaw, config, obs):
    """Unique first unknown cells reachable in the virtual FOV (metres of width)."""
    ppm = float(grid.pixels_per_meter)
    width = int(obs["width"])
    height = int(obs["height"])
    fx, near, far = float(obs["fx"]), float(obs["near"]), float(obs["far"])
    half = float(np.arctan(width / (2.0 * fx)))
    far_eff = far * float(config.virtual_far_fraction)
    cols, rows = grid._xy_to_px(np.asarray(site, float)[None, :]).T
    col0, row0 = int(cols[0]), int(rows[0])
    n_angles = max(3, int(np.ceil(2.0 * half * far_eff * ppm)) + 1)
    angles = yaw + np.linspace(-half, half, n_angles)
    lengths = np.arange(0.5, far_eff * ppm + 1e-6, 0.5)
    if not len(lengths):
        return 0.0, 0
    rr = row0 + np.rint(np.cos(angles)[:, None] * lengths[None, :]).astype(int)
    cc = col0 - np.rint(np.sin(angles)[:, None] * lengths[None, :]).astype(int)
    inside = (rr >= 0) & (rr < grid.size) & (cc >= 0) & (cc < grid.size)
    idx = np.clip(rr * grid.size + cc, 0, grid.size ** 2 - 1)
    known = grid.explored_area | grid._map.astype(bool)
    known_flat = known.ravel()
    obstacle_flat = grid._map.astype(bool).ravel()
    unexplored = (~known_flat[idx]) & inside
    blocked = (~inside) | unexplored | obstacle_flat[idx]
    reachable = np.logical_and.accumulate(~blocked, axis=1)
    prefix = np.ones_like(blocked)
    prefix[:, 1:] = reachable[:, :-1]
    boundary = np.unique(idx[prefix & unexplored])
    return float(len(boundary) / ppm), int(len(boundary))


def surface_features(policy, surface, point, robot_xy, config):
    """Predicted re-observable known surface evidence for one frontier point."""
    grid = policy._obstacle_map
    base = dict(valid=False, approach=None, yaw=None, support_m2=0.0,
                support_voxels=0, repetition_D=None, remaining_G_m2=None,
                unknown_boundary_m=0.0, unknown_boundary_cells=0,
                known_voxels_visible=0, redundant=False, reason="")
    if surface is None or surface.obs_params is None or not surface.enabled:
        base["reason"] = "no_surface_observation"
        return base
    site_result = find_virtual_site(grid, point, robot_xy, config)
    if site_result is None:
        base["reason"] = "no_known_approach_site"
        return base
    site, yaw = site_result
    obs = surface.obs_params
    ub_m, ub_cells = unknown_boundary(grid, site, yaw, config, obs)
    base.update(approach=site.tolist(), yaw=yaw,
                unknown_boundary_m=ub_m, unknown_boundary_cells=ub_cells)
    if not len(surface.obs_ids):
        base["reason"] = "no_known_surfaces"
        return base
    xy = surface.obs_xy.astype(np.float64)
    z = surface.obs_z.astype(np.float64)
    dx = xy[:, 0] - site[0]
    dy = xy[:, 1] - site[1]
    c, s = math.cos(yaw), math.sin(yaw)
    fwd = dx * c + dy * s
    left = -dx * s + dy * c
    up = z - float(surface.camera_height)
    near, far = float(obs["near"]), float(obs["far"])
    fx, fy = float(obs["fx"]), float(obs["fy"])
    width, height = int(obs["width"]), int(obs["height"])
    far_eff = far * float(config.virtual_far_fraction)
    radial = np.sqrt(fwd * fwd + left * left + up * up)
    coarse = ((fwd > near) & (radial <= far_eff) &
              (np.abs(dx) <= far_eff) & (np.abs(dy) <= far_eff))
    if not coarse.any():
        base["reason"] = "no_surface_in_virtual_range"
        return base
    idx = np.flatnonzero(coarse)
    f = fwd[idx]
    l = left[idx]
    u_z = up[idx]
    uf = width // 2 - fx * l / np.maximum(f, 1e-9)
    vf = height // 2 - fy * u_z / np.maximum(f, 1e-9)
    inside = ((f > near) & (uf >= 1) & (uf < width - 1) & (vf >= 1) & (vf < height - 1))
    if not inside.any():
        base["reason"] = "no_surface_in_virtual_image"
        return base
    idx = idx[inside]
    f, l, u_z = f[inside], l[inside], u_z[inside]
    uf, vf = uf[inside], vf[inside]
    q_pred = quality_from_geometry(np.stack((f, l, u_z), axis=1), near, far,
                                   fx, fy, width // 2, height // 2,
                                   far_fraction=float(config.virtual_far_fraction))
    keep = q_pred > 0
    if not keep.any():
        base["reason"] = "zero_predicted_quality"
        return base
    idx, f, uf, vf, q_pred = idx[keep], f[keep], uf[keep], vf[keep], q_pred[keep]
    # Conservative z-buffer on the observed surface map: nearer observed surfaces
    # occlude farther ones.  Unknown/occluded surfaces were never inserted.
    bin_size = int(config.virtual_pixel_bin)
    nb_u = int(np.ceil(width / bin_size))
    nb_v = int(np.ceil(height / bin_size))
    bu = np.clip((uf / bin_size).astype(int), 0, nb_u - 1)
    bv = np.clip((vf / bin_size).astype(int), 0, nb_v - 1)
    bidx = bv * nb_u + bu
    zmin = np.full(nb_u * nb_v, np.inf, np.float64)
    np.minimum.at(zmin, bidx, f)
    visible = f <= zmin[bidx] + float(config.virtual_occlusion_tolerance)
    if not visible.any():
        base["reason"] = "all_surfaces_occluded"
        return base
    idx = idx[visible]
    w = q_pred[visible].astype(np.float64)
    e_vals = surface.values_for_ids(surface.obs_ids[idx]).astype(np.float64)
    total_w = float(w.sum())
    support_m2 = total_w * surface.cell_area
    d = float(np.dot(w, e_vals) / max(total_w, 1e-12))
    g = float(np.dot(w, 1.0 - e_vals) * surface.cell_area)
    redundant = bool(
        support_m2 >= float(config.min_known_support) and
        d >= float(config.tau_repeat) and
        ub_m < float(config.min_open_unknown))
    reason = "redundant_known_surface" if redundant else (
        "open_unknown_preserved" if support_m2 >= float(config.min_known_support) and
        d >= float(config.tau_repeat) else "insufficient_or_under_searched")
    base.update(valid=True, support_m2=float(support_m2),
                support_voxels=int(len(idx)), repetition_D=d,
                remaining_G_m2=g, known_voxels_visible=int(len(idx)),
                redundant=redundant, reason=reason)
    return base
