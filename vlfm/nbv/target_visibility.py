"""Target-aware visibility & observation quality for instance verification (D2-VisFix).

Fixes target self-occlusion without modifying general-purpose navigation/collision
visibility (``ray_clear_of_obstacles`` remains untouched):
  - Distinguishes target-owned occupied cells (from 3D target point-cloud support or
    a tight connected target-surface component) from independent intermediate obstacles.
  - Never allows visibility through an unrelated intermediate obstacle or wall.
  - Uses visible surface geometry when point-cloud support is available.
"""
import math
from typing import Iterable, Optional, Sequence, Set, Tuple

import numpy as np

from vlfm.nbv.refbelief_lite import SensorFOVParams


def _xy_to_rc(xy: Sequence[float], ppm: float, origin: int) -> Tuple[int, int]:
    return (
        int(round(float(xy[0]) * ppm + origin)),
        int(round(origin - float(xy[1]) * ppm)),
    )


def _bresenham_cells(start_rc: Tuple[int, int], end_rc: Tuple[int, int]) -> list:
    r0, c0 = int(start_rc[0]), int(start_rc[1])
    r1, c1 = int(end_rc[0]), int(end_rc[1])
    dr = abs(r1 - r0)
    dc = abs(c1 - c0)
    sr = 1 if r0 < r1 else -1
    sc = 1 if c0 < c1 else -1
    err = dr - dc
    r, c = r0, c0
    cells = []
    while True:
        cells.append((r, c))
        if r == r1 and c == c1:
            break
        e2 = 2 * err
        if e2 > -dc:
            err -= dc
            r += sr
        if e2 < dr:
            err += dr
            c += sc
    return cells


def estimate_target_footprint_cells(
    centroid_xy: Sequence[float],
    occupied: np.ndarray,
    ppm: float,
    origin: int,
    cloud_points_xy: Optional[np.ndarray] = None,
    max_fallback_radius_m: float = 0.30,
) -> Set[Tuple[int, int]]:
    """Estimate grid cells owned by the target object itself.

    1. When 3D/2D target point-cloud support ``cloud_points_xy`` is available,
       projects all cloud points onto the BEV grid and includes their 1-cell
       immediate rasterization neighborhood (strictly limited to cells within
       ``1 cell`` of observed target points).
    2. When only a centroid is available (e.g., weak detection without SAM cloud),
       runs a bounded flood-fill on ``occupied`` starting ONLY from occupied cells
       within 1 cell of ``centroid_xy`` and strictly capped at ``max_fallback_radius_m``,
       so it can cover the target's own occupied pixel cluster without ever jumping
       across free space onto an unrelated wall or furniture item.
    """
    h, w = occupied.shape
    owned: Set[Tuple[int, int]] = set()
    c_rc = _xy_to_rc(centroid_xy, ppm, origin)
    if 0 <= c_rc[0] < h and 0 <= c_rc[1] < w:
        owned.add(c_rc)

    if cloud_points_xy is not None and len(cloud_points_xy) > 0:
        pts = np.asarray(cloud_points_xy, dtype=float).reshape(-1, 2)
        c_arr = np.asarray(centroid_xy, dtype=float).reshape(2)
        # Filter extreme outlier points (>1.2m from centroid)
        dists = np.linalg.norm(pts - c_arr[None, :], axis=1)
        pts = pts[dists <= 1.2]
        for p in pts:
            pr, pc = _xy_to_rc(p, ppm, origin)
            if 0 <= pr < h and 0 <= pc < w:
                owned.add((pr, pc))
                # 1-cell surface rasterization halo (0.05m at 20ppm) for depth/grid alignment
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        nr, nc = pr + dr, pc + dc
                        if 0 <= nr < h and 0 <= nc < w and occupied[nr, nc]:
                            owned.add((nr, nc))
        return owned

    # Centroid-only fallback: tight connected-component on occupied cells touching centroid
    max_r_cells = max(1, int(round(max_fallback_radius_m * ppm)))
    seeds = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            nr, nc = c_rc[0] + dr, c_rc[1] + dc
            if 0 <= nr < h and 0 <= nc < w and occupied[nr, nc]:
                seeds.append((nr, nc))
                owned.add((nr, nc))

    stack = list(seeds)
    while stack:
        r, c = stack.pop()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if (nr, nc) in owned:
                continue
            if not (0 <= nr < h and 0 <= nc < w) or not occupied[nr, nc]:
                continue
            if math.hypot(nr - c_rc[0], nc - c_rc[1]) <= max_r_cells:
                owned.add((nr, nc))
                stack.append((nr, nc))
    return owned


def ray_target_aware_visible(
    occupied: np.ndarray,
    cam_rc: Tuple[int, int],
    target_rc: Tuple[int, int],
    target_owned_cells: Optional[Set[Tuple[int, int]]] = None,
) -> Tuple[bool, Optional[Tuple[int, int]]]:
    """Check if a camera ray reaches the target without hitting an unrelated obstacle.

    Returns ``(is_visible, hit_surface_rc)``:
      - Walks from ``cam_rc`` to ``target_rc`` (skipping ``cam_rc`` itself).
      - The moment the ray enters any cell in ``target_owned_cells`` or reaches
        ``target_rc``, the target's own surface is visible -> returns ``(True, cell)``.
      - If the ray hits ANY occupied cell NOT in ``target_owned_cells`` before
        reaching the target -> blocked by external obstacle/wall -> ``(False, None)``.
    """
    h, w = occupied.shape
    sr, sc = int(cam_rc[0]), int(cam_rc[1])
    tr, tc = int(target_rc[0]), int(target_rc[1])
    if not (0 <= sr < h and 0 <= sc < w and 0 <= tr < h and 0 <= tc < w):
        return False, None
    owned = target_owned_cells if target_owned_cells is not None else {(tr, tc)}

    cells = _bresenham_cells((sr, sc), (tr, tc))
    for idx, cell in enumerate(cells):
        if idx == 0:
            continue
        if cell in owned or cell == (tr, tc):
            return True, cell
        if occupied[cell[0], cell[1]]:
            # Independent intermediate obstacle or wall strictly before target surface
            return False, None
    return True, (tr, tc)


def predict_target_view_quality(
    target_xy: Sequence[float],
    cam_xy: Sequence[float],
    cam_yaw: float,
    sensor: SensorFOVParams,
    occupied: Optional[np.ndarray] = None,
    ppm: float = 20.0,
    origin: int = 500,
    target_owned_cells: Optional[Set[Tuple[int, int]]] = None,
    cloud_points_xy: Optional[np.ndarray] = None,
) -> float:
    """Target-aware single-view observation quality Q_pred(h | v) in [0, 1].

    1. Checks FOV & sensor range against target centroid (or visible surface point).
    2. When ``occupied`` is provided, checks ``ray_target_aware_visible`` against the
       target centroid and (if provided) up to 4 representative surface points from
       ``cloud_points_xy``, taking the highest-quality unobstructed visible surface view.
    3. Any independent intermediate obstacle/wall returns ``0.0``.
    """
    cxy = np.asarray(cam_xy, dtype=float).reshape(2)
    txy = np.asarray(target_xy, dtype=float).reshape(2)
    ch, sh = math.cos(float(cam_yaw)), math.sin(float(cam_yaw))

    def _geom_quality(pt_xy: np.ndarray) -> float:
        dx = float(pt_xy[0] - cxy[0])
        dy = float(pt_xy[1] - cxy[1])
        dist = math.hypot(dx, dy)
        if dist < sensor.min_range_m or dist > sensor.max_range_m:
            return 0.0
        x_cam = dx * ch + dy * sh
        y_cam = -dx * sh + dy * ch
        if x_cam <= 0.0:
            return 0.0
        if abs(math.atan2(y_cam, max(x_cam, 1e-9))) > sensor.half_fov_rad:
            return 0.0
        q = math.exp(
            -0.5 * (y_cam / max(sensor.sigma_r_m, 1e-6)) ** 2
            - 0.5 * ((x_cam - sensor.optimal_range_m) / max(sensor.sigma_a_m, 1e-6)) ** 2
        )
        return float(max(0.0, min(1.0, q)))

    if occupied is None:
        return _geom_quality(txy)

    owned = target_owned_cells
    if owned is None:
        owned = estimate_target_footprint_cells(txy, occupied, ppm, origin, cloud_points_xy=cloud_points_xy)

    cam_rc = _xy_to_rc(cxy, ppm, origin)
    # Candidate target points: centroid + up to 4 closest surface points from cloud
    eval_pts: list = [txy]
    if cloud_points_xy is not None and len(cloud_points_xy) > 0:
        pts = np.asarray(cloud_points_xy, dtype=float).reshape(-1, 2)
        d_cam = np.linalg.norm(pts - cxy[None, :], axis=1)
        order = np.argsort(d_cam)
        step = max(1, len(order) // 4)
        for idx in order[: 4 * step : step][:4]:
            eval_pts.append(pts[int(idx)])

    best_q = 0.0
    for pt in eval_pts:
        q_geom = _geom_quality(pt)
        if q_geom <= best_q:
            continue
        t_rc = _xy_to_rc(pt, ppm, origin)
        vis, hit_rc = ray_target_aware_visible(occupied, cam_rc, t_rc, target_owned_cells=owned)
        if not vis:
            continue
        # Evaluate quality at actual visible hit surface if closer than centroid
        if hit_rc is not None:
            hit_xy = np.array([(hit_rc[0] - origin) / ppm, (origin - hit_rc[1]) / ppm], dtype=float)
            q_hit = _geom_quality(hit_xy)
            q_eff = max(q_hit, q_geom) if q_hit > 0.0 else q_geom
        else:
            q_eff = q_geom
        if q_eff > best_q:
            best_q = q_eff
    return float(best_q)
