"""Stage-1 Geo-NBV vs RefBelief-Lite planning skeleton (pure Python/NumPy).

Controlled 4-arm ablation over Original VLFM (G0):
  - G0 ("vlfm"):              Original VLFM untouched (handled when disabled).
  - G1 ("geo_nbv"):           Pure geometric NBV (frontier_probes + connected
                              component reachability + 2D raycast U_sp gain
                              - lambda_cost * A* path length; zero semantics).
  - G2 ("refbelief_unified"): Unified global frontiers V_fr U historical
                              waypoints V_hist scored by
                              J(w) = alpha_tar * J_tar(w)
                                     + lambda_unc * J_unc(w)
                                     - lambda_cost * c_t(w).
  - G3 ("refbelief_full"):    G2 + bounded (<= 6 discrete actions) local active
                              re-observation within R = 3.0 m executed via
                              AStarLookaheadNavigator.align_heading + safe steps.

Zero ROS2, zero ROSE2, zero RPP, zero external VLM/LLM dependencies.
Decouples geometric occupancy grid (Depth) from camera FOV/range parameters
via SensorFOVParams so thermal cameras can be swapped in directly in Stage 2.
"""
from collections import deque
from dataclasses import asdict, dataclass, field
import heapq
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from vlfm.navigation.astar_lookahead import (
    AStarLookaheadConfig,
    AStarLookaheadNavigator,
    MOVE_FORWARD,
    SafeGrid,
    TURN_LEFT,
    TURN_RIGHT,
    _NEIGHBORS,
    _connected_labels,
    _wrap_angle,
    astar_grid_path,
    build_safe_grid,
    segment_clear_xy,
)


REF_BELIEF_MODES = (
    "geo_nbv",
    "refbelief_unified",
    "refbelief_full",
    "sem_nbv",
    "geo_nbv_reobs",
    "sem_nbv_reobs",
)
FALLBACK_ONLY_HIST_MODES = ("geo_nbv", "sem_nbv", "geo_nbv_reobs", "sem_nbv_reobs")


@dataclass(frozen=True)
class SensorFOVParams:
    """Decoupled camera FOV & spatial support parameters (RGB-D now, thermal later)."""
    fov_deg: float = 79.0
    min_range_m: float = 0.5
    max_range_m: float = 3.0
    sigma_r_m: float = 0.5  # lateral std (m)
    sigma_a_m: float = 1.0  # longitudinal std (m)
    optimal_range_m: float = 1.75  # peak longitudinal distance (m)

    @property
    def half_fov_rad(self) -> float:
        return math.radians(0.5 * self.fov_deg)


@dataclass(frozen=True)
class RefBeliefLiteConfig:
    exploration_mode: str = "vlfm"  # "vlfm" | "geo_nbv" | "refbelief_unified" | "refbelief_full"
    global_nav_backend: str = "pointnav"  # "pointnav" | "astar_lookahead"
    sensor: SensorFOVParams = field(default_factory=SensorFOVParams)

    # Spatial support aggregation: historical max (window_k=None) or last K frames
    support_window_k: Optional[int] = None

    # Raycast & scoring parameters (calibrated & frozen via 2-ep pre-run check:
    #   alpha_tar * J_tar ~ 0.30±0.21, lambda_unc * J_unc ~ 0.26±0.16, lambda_cost * c_t ~ 0.22±0.15)
    n_rays: int = 37
    ray_step_m: float = 0.05
    decay_length_m: float = 3.0  # ell = 3.0m for kappa_w(q) = exp(-d / ell)
    unknown_boundary_weight: float = 10.0  # first-hit unknown boundary cell weight
    alpha_tar: float = 5.0  # scales raw VLFM J_tar (~0.06) to match J_unc & cost
    lambda_unc: float = 0.60
    lambda_cost: float = 0.04

    # Frontier probe sampling (adapted from thermal_detection_explore/nbv_planner.py)
    probe_min_dist_m: float = 1.0
    probe_max_dist_m: float = 2.2
    probe_min_robot_dist_m: float = 0.65
    probe_fallback_min_m: float = 0.35
    probe_fallback_max_m: float = 2.8
    probe_separation_m: float = 0.65
    probes_per_frontier: int = 2
    max_frontier_candidates: int = 20

    # Historical waypoints (RefBeliefNav Appendix A.4, G2 & G3 only)
    hist_t_scale: float = 6.0  # T_hist
    hist_tau: float = 0.20  # tau_hist calibrated for indoor HM3D room visibility
    hist_min_sep_m: float = 1.8
    hist_max_waypoints: int = 16
    hist_min_dist_from_robot_m: float = 1.5
    hist_min_age_steps: int = 18
    hist_min_j_tar: float = 0.025

    # Local active re-observation (G3 / G3c / G4c)
    local_radius_m: float = 3.0
    local_tau_rel: float = 0.18  # semantic relevance threshold tau_rel
    local_tau_sp: float = 0.50  # spatial uncertainty threshold tau_sp
    local_min_trigger_cells: int = 10
    local_geom_min_trigger_cells: int = 36  # pure-geometry U_sp trigger threshold (G3c)
    local_max_actions: int = 6
    local_cooldown_steps: int = 22
    local_pose_cooldown_steps: int = 40
    local_pose_cooldown_radius_m: float = 1.5
    local_min_step: int = 16  # avoid noisy re-obs right after 360-deg init spin
    local_min_gain: float = 0.28
    local_geom_min_gain: float = 0.55
    local_min_j_tar: float = 0.015
    local_rel_score_ratio: float = 0.65
    local_turn_cost_m: float = 0.12

    # Persistence breaking & anti-stall
    min_hold_gain: float = 0.20
    switch_margin: float = 0.25
    switch_cooldown_steps: int = 5
    arrival_tol_m: float = 0.45
    max_hold_steps_without_progress: int = 22
    stall_net_disp_m: float = 0.25
    suppress_cooldown_steps: int = 40
    suppress_radius_m: float = 0.75

    # Robot / Habitat discrete step geometry
    forward_step_m: float = 0.25
    turn_angle_deg: float = 30.0
    align_hysteresis_deg: float = 20.0
    robot_radius_m: float = 0.18

    def __post_init__(self) -> None:
        valid = ("vlfm",) + REF_BELIEF_MODES
        if self.exploration_mode not in valid:
            raise ValueError(f"Unsupported exploration_mode: {self.exploration_mode}")
        if self.global_nav_backend not in ("pointnav", "astar_lookahead"):
            raise ValueError(f"Unsupported global_nav_backend: {self.global_nav_backend}")
        if self.local_max_actions > 6 or self.local_max_actions < 1:
            raise ValueError("local_max_actions must be in [1, 6]")

    @classmethod
    def from_env(cls) -> "RefBeliefLiteConfig":
        mode = os.environ.get("VLFM_EXPLORATION_MODE", "vlfm").strip().lower()
        global_nav = os.environ.get("VLFM_NBV_GLOBAL_NAV", "pointnav").strip().lower()
        kwargs: Dict[str, Any] = dict(exploration_mode=mode, global_nav_backend=global_nav)
        if os.environ.get("VLFM_REF_ALPHA_TAR"):
            kwargs["alpha_tar"] = float(os.environ["VLFM_REF_ALPHA_TAR"])
        if os.environ.get("VLFM_REF_LAMBDA_COST"):
            kwargs["lambda_cost"] = float(os.environ["VLFM_REF_LAMBDA_COST"])
        if os.environ.get("VLFM_REF_LAMBDA_UNC"):
            kwargs["lambda_unc"] = float(os.environ["VLFM_REF_LAMBDA_UNC"])
        if os.environ.get("VLFM_REF_TAU_REL"):
            kwargs["local_tau_rel"] = float(os.environ["VLFM_REF_TAU_REL"])
        if os.environ.get("VLFM_REF_TAU_SP"):
            kwargs["local_tau_sp"] = float(os.environ["VLFM_REF_TAU_SP"])
        return cls(**kwargs)

    @property
    def enabled(self) -> bool:
        return self.exploration_mode in REF_BELIEF_MODES

    @property
    def use_semantics(self) -> bool:
        return self.exploration_mode in ("refbelief_unified", "refbelief_full", "sem_nbv", "sem_nbv_reobs")

    @property
    def use_historical_waypoints(self) -> bool:
        """Whether to record historical waypoints (active in G2/G3, fallback-only in G1/G2c/G3c/G4c)."""
        return self.exploration_mode in REF_BELIEF_MODES

    @property
    def hist_fallback_only(self) -> bool:
        """True in G1/G2c/G3c/G4c: never pick historical waypoints while valid frontier probes exist."""
        return self.exploration_mode in FALLBACK_ONLY_HIST_MODES

    @property
    def use_local_reobs(self) -> bool:
        return self.exploration_mode in ("refbelief_full", "geo_nbv_reobs", "sem_nbv_reobs")

    @property
    def local_reobs_geom_only(self) -> bool:
        return self.exploration_mode == "geo_nbv_reobs"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def snap_yaw_discrete(yaw: float, step_deg: float = 30.0) -> float:
    """Snap yaw (rad) to the nearest Habitat discrete heading grid."""
    step_rad = math.radians(step_deg)
    k = int(round(_wrap_angle(float(yaw)) / step_rad))
    return _wrap_angle(k * step_rad)


def batched_bresenham_visible(
    occupied: np.ndarray,
    explored: np.ndarray,
    start_rc: Tuple[int, int],
    endpoints_rc: np.ndarray,
) -> np.ndarray:
    """Vectorized 2D Bresenham line-of-sight gate (adapted from thermal_detection_explore).

    Returns boolean mask of endpoints that are known-free and unobstructed from
    ``start_rc``. Any occupied or unknown cell strictly along the ray blocks
    visibility (chi_t = 0 behind walls or unknown cells).
    """
    pts = np.asarray(endpoints_rc, dtype=np.int32).reshape(-1, 2)
    n = len(pts)
    visible = np.zeros(n, dtype=bool)
    if n == 0:
        return visible

    h, w = occupied.shape
    sr, sc = int(start_rc[0]), int(start_rc[1])
    if not (0 <= sr < h and 0 <= sc < w):
        return visible

    r = np.full(n, sr, dtype=np.int32)
    c = np.full(n, sc, dtype=np.int32)
    dr = np.abs(pts[:, 0] - r)
    dc = np.abs(pts[:, 1] - c)
    step_r = np.where(r < pts[:, 0], 1, -1).astype(np.int32)
    step_c = np.where(c < pts[:, 1], 1, -1).astype(np.int32)
    err = dr - dc
    active = np.ones(n, dtype=bool)
    first_step = True

    while active.any():
        idx = np.flatnonzero(active)
        rr = r[idx]
        cc = c[idx]
        at_end = (rr == pts[idx, 0]) & (cc == pts[idx, 1])
        is_free = explored[rr, cc] & ~occupied[rr, cc]
        if first_step:
            # Allow ray to exit start cell even if noisy depth touches start.
            visible[idx[at_end & is_free]] = True
            cont = ~at_end
            first_step = False
        else:
            visible[idx[at_end & is_free]] = True
            cont = is_free & ~at_end

        active[idx[~cont]] = False
        keep = idx[cont]
        if len(keep) == 0:
            break
        twice = 2 * err[keep]
        adv_r = twice > -dc[keep]
        adv_c = twice < dr[keep]
        r[keep] += adv_r.astype(np.int32) * step_r[keep]
        c[keep] += adv_c.astype(np.int32) * step_c[keep]
        err[keep] -= adv_r.astype(np.int32) * dc[keep]
        err[keep] += adv_c.astype(np.int32) * dr[keep]
    return visible


def ray_clear_of_obstacles(
    occupied: np.ndarray,
    start_rc: Tuple[int, int],
    end_rc: Tuple[int, int],
) -> bool:
    """Check if straight Bresenham line from start_rc to end_rc hits no occupied cell."""
    h, w = occupied.shape
    r0, c0 = int(start_rc[0]), int(start_rc[1])
    r1, c1 = int(end_rc[0]), int(end_rc[1])
    if not (0 <= r0 < h and 0 <= c0 < w and 0 <= r1 < h and 0 <= c1 < w):
        return False
    dr = abs(r1 - r0)
    dc = abs(c1 - c0)
    sr = 1 if r0 < r1 else -1
    sc = 1 if c0 < c1 else -1
    err = dr - dc
    r, c = r0, c0
    first = True
    while True:
        if not first and occupied[r, c]:
            return False
        if r == r1 and c == c1:
            return True
        first = False
        e2 = 2 * err
        if e2 > -dc:
            err -= dc
            r += sr
        if e2 < dr:
            err += dr
            c += sc


def multi_target_astar_costs_m(
    grid: SafeGrid,
    start_cell: Tuple[int, int],
    target_cells: Sequence[Tuple[int, int]],
    max_expansions: int = 250_000,
) -> Dict[Tuple[int, int], float]:
    """Exact 8-neighbor orthogonal-clearance shortest-path lengths (meters).

    Uses the exact same neighbor transition and diagonal-clearance rules as
    ``vlfm.navigation.astar_lookahead.astar_grid_path`` so every returned cost
    matches individual 2D A* path length to floating-point precision, while
    computing all candidate costs in a single expansion pass.
    """
    start = (int(start_cell[0]), int(start_cell[1]))
    targets = {
        (int(t[0]), int(t[1]))
        for t in target_cells
        if grid.is_safe_cell(int(t[0]), int(t[1]))
    }
    if not targets or not grid.is_safe_cell(*start):
        return {}

    found: Dict[Tuple[int, int], float] = {}
    if start in targets:
        found[start] = 0.0
        if len(found) == len(targets):
            return found

    safe = grid.safe
    size = grid.size
    heap: List[Tuple[float, int, int]] = [(0.0, start[0], start[1])]
    dist: Dict[Tuple[int, int], float] = {start: 0.0}
    expansions = 0

    while heap and len(found) < len(targets):
        g, i, j = heapq.heappop(heap)
        node = (i, j)
        if g > dist.get(node, float("inf")) + 1e-12:
            continue
        if node in targets:
            found[node] = g / grid.ppm
            if len(found) == len(targets):
                break
        expansions += 1
        if expansions > max_expansions:
            break
        for di, dj, step_c in _NEIGHBORS:
            ni, nj = i + di, j + dj
            if not (0 <= ni < size and 0 <= nj < size) or not safe[ni, nj]:
                continue
            if di != 0 and dj != 0:
                if not (safe[i + di, j] and safe[i, j + dj]):
                    continue
            ng = g + step_c
            nxt = (ni, nj)
            if ng + 1e-12 < dist.get(nxt, float("inf")):
                dist[nxt] = ng
                heapq.heappush(heap, (ng, ni, nj))
    return found


def compute_single_astar_cost_m(
    grid: SafeGrid,
    start_cell: Tuple[int, int],
    goal_cell: Tuple[int, int],
) -> Optional[float]:
    """Direct 2D A* path length (meters) via astar_lookahead.astar_grid_path."""
    path = astar_grid_path(grid, start_cell, goal_cell)
    if not path:
        return None
    if len(path) == 1:
        return 0.0
    total_cells = 0.0
    for (i0, j0), (i1, j1) in zip(path[:-1], path[1:]):
        total_cells += math.hypot(i1 - i0, j1 - j0)
    return float(total_cells / grid.ppm)


class SpatialBeliefMap:
    """2D Spatial Support B_sp(q) & Uncertainty U_sp(q) = 1 - max_i B_sp,i(q).

    Geometry (Depth occupied/explored arrays) and sensor FOV/range parameters
    are decoupled so thermal sensors can replace RGB-D camera parameters cleanly.
    """

    def __init__(
        self,
        size: int = 1000,
        ppm: float = 20.0,
        sensor: Optional[SensorFOVParams] = None,
        window_k: Optional[int] = None,
    ) -> None:
        self.size = int(size)
        self.ppm = float(ppm)
        self.origin = self.size // 2
        self.sensor = sensor or SensorFOVParams()
        self.window_k = window_k
        self._b_sp = np.zeros((self.size, self.size), dtype=np.float32)
        self._recent_frames: deque = deque(maxlen=int(window_k)) if window_k else deque()
        self.last_view_coverage: float = 0.0

    def reset(self) -> None:
        self._b_sp.fill(0.0)
        self._recent_frames.clear()
        self.last_view_coverage = 0.0

    @property
    def b_sp(self) -> np.ndarray:
        return self._b_sp

    @property
    def u_sp(self) -> np.ndarray:
        return 1.0 - self._b_sp

    def xy_to_rc(self, xy: Sequence[float]) -> Tuple[int, int]:
        return (
            int(round(float(xy[0]) * self.ppm + self.origin)),
            int(round(self.origin - float(xy[1]) * self.ppm)),
        )

    def update(
        self,
        robot_xy: Sequence[float],
        heading: float,
        occupied: np.ndarray,
        explored: np.ndarray,
        sensor_params: Optional[SensorFOVParams] = None,
        origin: Optional[int] = None,
    ) -> float:
        """Update B_sp(q) from Depth occupancy + decoupled sensor FOV params.

        Returns unobstructed FOV coverage ratio C_view,t in [0, 1].
        """
        if getattr(self, "collect_visible", False):
            empty = np.empty(0, dtype=np.int32)
            self.visible = (empty, empty, empty, empty, empty)
        occ = np.asarray(occupied, dtype=bool)
        exp = np.asarray(explored, dtype=bool)
        if occ.shape != self._b_sp.shape:
            self.size = int(occ.shape[0])
            self.origin = self.size // 2 if origin is None else int(origin)
            self._b_sp = np.zeros((self.size, self.size), dtype=np.float32)
            self._recent_frames.clear()
        elif origin is not None:
            self.origin = int(origin)

        sp = sensor_params or self.sensor
        rx, ry = float(robot_xy[0]), float(robot_xy[1])
        h = float(heading)
        ch, sh = math.cos(h), math.sin(h)

        start_rc = self.xy_to_rc((rx, ry))
        rad_cells = int(math.ceil(sp.max_range_m * self.ppm)) + 1
        r0 = max(0, start_rc[0] - rad_cells)
        r1 = min(self.size, start_rc[0] + rad_cells + 1)
        c0 = max(0, start_rc[1] - rad_cells)
        c1 = min(self.size, start_rc[1] + rad_cells + 1)
        if r0 >= r1 or c0 >= c1:
            self.last_view_coverage = 0.0
            return 0.0

        rr, cc = np.mgrid[r0:r1, c0:c1]
        wx = (rr - self.origin) / self.ppm
        wy = (self.origin - cc) / self.ppm
        dx = wx - rx
        dy = wy - ry
        # Camera frame: x_cam forward along optical axis, y_cam left lateral
        x_cam = dx * ch + dy * sh
        y_cam = -dx * sh + dy * ch
        dist = np.hypot(dx, dy)
        angle = np.abs(np.arctan2(y_cam, np.maximum(x_cam, 1e-9)))
        in_sector = (
            (x_cam > 0.0)
            & (dist >= sp.min_range_m)
            & (dist <= sp.max_range_m)
            & (angle <= sp.half_fov_rad)
        )
        n_sector = int(np.count_nonzero(in_sector))
        if n_sector == 0:
            self.last_view_coverage = 0.0
            return 0.0

        cand_r = rr[in_sector]
        cand_c = cc[in_sector]
        endpoints = np.stack([cand_r, cand_c], axis=1)
        vis_mask = batched_bresenham_visible(occ, exp, start_rc, endpoints)
        n_vis = int(np.count_nonzero(vis_mask))
        c_view = float(n_vis / max(1, n_sector))
        self.last_view_coverage = c_view

        if n_vis > 0:
            vr = cand_r[vis_mask]
            vc = cand_c[vis_mask]
            vx = x_cam[in_sector][vis_mask]
            vy = y_cam[in_sector][vis_mask]
            # Peak-normalized anisotropic Gaussian in camera frame (RefBeliefNav Sec. 3.3)
            support = np.exp(
                -0.5 * (vy / max(sp.sigma_r_m, 1e-6)) ** 2
                - 0.5 * ((vx - sp.optimal_range_m) / max(sp.sigma_a_m, 1e-6)) ** 2
            ).astype(np.float32)
            if getattr(self, "collect_visible", False):
                self.visible = (vr, vc, support, vx, vy)
            if self.window_k is not None:
                self._recent_frames.append((vr, vc, support))
                self._b_sp.fill(0.0)
                for fr, fc, fs in self._recent_frames:
                    np.maximum.at(self._b_sp, (fr, fc), fs)
            else:
                self._b_sp[vr, vc] = np.maximum(self._b_sp[vr, vc], support)
        elif self.window_k is not None:
            self._recent_frames.append(
                (np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.float32))
            )
            self._b_sp.fill(0.0)
            for fr, fc, fs in self._recent_frames:
                if len(fr):
                    np.maximum.at(self._b_sp, (fr, fc), fs)

        return c_view


@dataclass
class HistoricalWaypoint:
    pose_xy: np.ndarray
    yaw: float
    step_added: int
    c_view: float


@dataclass
class ViewpointCandidate:
    kind: str  # "frontier" | "historical" | "local_reobs"
    pose_xy: np.ndarray  # reachable safe observation position
    yaw: float  # discrete 30-deg viewing heading (rad)
    goal_xy: np.ndarray  # raw frontier xy (or pose_xy for hist/local)
    cost_m: float
    j_tar: float = 0.0
    j_unc: float = 0.0
    score: float = float("-inf")
    actions: List[int] = field(default_factory=list)
    n_known_cells: int = 0
    n_unknown_hits: int = 0
    frontier_idx: int = -1


def evaluate_viewpoint_raycast(
    pose_xy: Sequence[float],
    yaw: float,
    occupied: np.ndarray,
    explored: np.ndarray,
    u_sp: np.ndarray,
    val_2d: Optional[np.ndarray],
    ppm: float,
    origin: int,
    config: RefBeliefLiteConfig,
    sensor_params: Optional[SensorFOVParams] = None,
) -> Tuple[float, float, int, int]:
    """2D raycast over candidate FOV terminating at first occupied or unknown cell.

    Returns ``(j_tar, j_unc, n_known_cells, n_unknown_hits)`` with exponential
    distance decay kappa_w(q) = exp(-r / ell) (ell = config.decay_length_m).
    Never sees through obstacles or past the first unknown boundary cell.
    """
    sp = sensor_params or config.sensor
    size = int(occupied.shape[0])
    rx, ry = float(pose_xy[0]), float(pose_xy[1])
    half_fov = sp.half_fov_rad
    n_rays = max(5, int(config.n_rays))
    angles = float(yaw) + np.linspace(-half_fov, half_fov, n_rays)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    step_m = float(config.ray_step_m)
    n_steps = int(math.floor(sp.max_range_m / step_m))
    cell_area = (1.0 / float(ppm)) ** 2
    inv_ell = 1.0 / max(float(config.decay_length_m), 1e-6)
    use_sem = val_2d is not None and config.use_semantics
    w_unk = float(config.unknown_boundary_weight)

    seen_known: Dict[int, float] = {}  # flat cell idx -> min ray distance
    seen_unk: Dict[int, Tuple[float, float]] = {}  # flat cell idx -> (dist, adj_v)

    for ray_i in range(n_rays):
        ca = float(cos_a[ray_i])
        sa = float(sin_a[ray_i])
        last_v = 0.0
        for s_idx in range(1, n_steps + 1):
            r_m = s_idx * step_m
            wx = rx + r_m * ca
            wy = ry + r_m * sa
            gi = int(round(wx * ppm + origin))
            gj = int(round(origin - wy * ppm))
            if gi < 0 or gi >= size or gj < 0 or gj >= size:
                break
            if occupied[gi, gj]:
                break
            if not explored[gi, gj]:
                # First unknown boundary hit: record if within sensor range and STOP ray.
                if r_m >= sp.min_range_m:
                    flat = gi * size + gj
                    prev = seen_unk.get(flat)
                    if prev is None or r_m < prev[0]:
                        seen_unk[flat] = (r_m, last_v)
                break
            if use_sem:
                v_here = float(val_2d[gi, gj])
                if v_here > 0.0:
                    last_v = v_here
            if r_m >= sp.min_range_m:
                flat = gi * size + gj
                if flat not in seen_known or r_m < seen_known[flat]:
                    seen_known[flat] = r_m

    j_tar = 0.0
    j_unc = 0.0
    if seen_known:
        flats = np.fromiter(seen_known.keys(), dtype=np.int64, count=len(seen_known))
        dists = np.fromiter(seen_known.values(), dtype=np.float64, count=len(seen_known))
        gi = flats // size
        gj = flats % size
        kappa = np.exp(-dists * inv_ell)
        u_vals = u_sp[gi, gj].astype(np.float64)
        j_unc += float(np.sum(kappa * u_vals) * cell_area)
        if use_sem:
            v_vals = val_2d[gi, gj].astype(np.float64)
            pos = v_vals > 0.0
            if np.any(pos):
                j_tar += float(np.sum(kappa[pos] * v_vals[pos] * u_vals[pos]) * cell_area)

    if seen_unk:
        dists_u = np.array([v[0] for v in seen_unk.values()], dtype=np.float64)
        kappa_u = np.exp(-dists_u * inv_ell)
        j_unc += float(np.sum(kappa_u) * w_unk * cell_area)
        if use_sem:
            v_adj = np.array([v[1] for v in seen_unk.values()], dtype=np.float64)
            pos_u = v_adj > 0.0
            if np.any(pos_u):
                j_tar += float(np.sum(kappa_u[pos_u] * v_adj[pos_u]) * w_unk * cell_area)

    return float(j_tar), float(j_unc), len(seen_known), len(seen_unk)


def generate_frontier_probes(
    frontiers: np.ndarray,
    robot_xy: np.ndarray,
    occupied: np.ndarray,
    explored: np.ndarray,
    safe_grid: SafeGrid,
    reachable_mask: np.ndarray,
    config: RefBeliefLiteConfig,
) -> List[Tuple[np.ndarray, float, np.ndarray, int]]:
    """Sample reachable safe observation poses around frontiers (1.0m ~ 2.5m annulus).

    Adapted from thermal_detection_explore's ``frontier_probes``:
      1. Restricts strictly to ``reachable_mask & safe_grid.safe`` (4-connected).
      2. Enforces obstacle-free line of sight from probe to frontier (no wall cutting).
      3. Aligns yaw toward local unknown boundary cells, snapped to 30-deg grid.

    Returns list of ``(probe_xy, discrete_yaw, raw_frontier_xy, frontier_idx)``.
    """
    frs = np.asarray(frontiers, dtype=float).reshape(-1, 2)
    if len(frs) == 0:
        return []

    ppm = safe_grid.ppm
    origin = safe_grid.origin
    size = safe_grid.size
    valid_safe = reachable_mask & safe_grid.safe
    if not np.any(valid_safe):
        return []

    # Pre-subsample safe cells on a 2-cell parity grid (0.10m) for speed
    ys_all, xs_all = np.where(valid_safe)
    if len(ys_all) == 0:
        return []
    parity = (ys_all % 2 == 0) & (xs_all % 2 == 0)
    if np.any(parity):
        cand_r = ys_all[parity]
        cand_c = xs_all[parity]
    else:
        cand_r, cand_c = ys_all, xs_all
    cand_xy = np.stack([(cand_r - origin) / ppm, (origin - cand_c) / ppm], axis=1)
    robot_xy = np.asarray(robot_xy, dtype=float).reshape(2)
    dist_to_robot = np.linalg.norm(cand_xy - robot_xy[None, :], axis=1)

    selected_global: List[Tuple[np.ndarray, float, np.ndarray, int]] = []
    chosen_xy_list: List[np.ndarray] = []

    for f_idx, f_xy in enumerate(frs):
        f_rc = safe_grid.xy_to_cell(f_xy)
        d_f = np.linalg.norm(cand_xy - f_xy[None, :], axis=1)

        # Primary band: [1.0m, 2.2m] annulus away from robot; fallback if tight corridor
        far_from_robot = dist_to_robot >= config.probe_min_robot_dist_m
        in_primary = (d_f >= config.probe_min_dist_m) & (d_f <= config.probe_max_dist_m) & far_from_robot
        pool_idx = np.flatnonzero(in_primary)
        if len(pool_idx) == 0:
            in_fb = (d_f >= config.probe_fallback_min_m) & (d_f <= config.probe_fallback_max_m) & far_from_robot
            pool_idx = np.flatnonzero(in_fb)
        if len(pool_idx) == 0:
            in_any = (d_f >= config.probe_fallback_min_m) & (d_f <= config.probe_fallback_max_m)
            pool_idx = np.flatnonzero(in_any)
        if len(pool_idx) == 0:
            continue

        # Prefer probes near optimal observation standoff (~1.6m) and close to robot
        rank_key = dist_to_robot[pool_idx] + 0.6 * np.abs(d_f[pool_idx] - 1.65)
        order = pool_idx[np.argsort(rank_key)]

        # Local unknown centroid around frontier for aiming into unknown space
        u_rad = int(round(0.6 * ppm))
        ur0, ur1 = max(0, f_rc[0] - u_rad), min(size, f_rc[0] + u_rad + 1)
        uc0, uc1 = max(0, f_rc[1] - u_rad), min(size, f_rc[1] + u_rad + 1)
        unk_r, unk_c = np.where(~explored[ur0:ur1, uc0:uc1])
        if len(unk_r) > 0:
            aim_xy = np.array(
                [
                    (float(np.mean(unk_r + ur0)) - origin) / ppm,
                    (origin - float(np.mean(unk_c + uc0))) / ppm,
                ],
                dtype=float,
            )
        else:
            aim_xy = f_xy.copy()

        taken_here = 0
        for idx in order:
            p_xy = cand_xy[idx]
            if any(
                float(np.linalg.norm(p_xy - prev_xy)) < config.probe_separation_m
                for prev_xy in chosen_xy_list
            ):
                continue
            p_rc = (int(cand_r[idx]), int(cand_c[idx]))
            # Verify straight line from probe to frontier does not cut through walls
            if not ray_clear_of_obstacles(occupied, p_rc, f_rc):
                continue
            raw_yaw = math.atan2(aim_xy[1] - p_xy[1], aim_xy[0] - p_xy[0])
            disc_yaw = snap_yaw_discrete(raw_yaw, config.turn_angle_deg)
            selected_global.append((p_xy.copy(), float(disc_yaw), f_xy.copy(), int(f_idx)))
            chosen_xy_list.append(p_xy.copy())
            taken_here += 1
            if taken_here >= config.probes_per_frontier:
                break
            if len(selected_global) >= config.max_frontier_candidates:
                break
        if len(selected_global) >= config.max_frontier_candidates:
            break

    return selected_global


class RefBeliefLitePlanner:
    """Unified Stage-1 Geo-NBV / RefBelief-Lite planner (G1 / G2 / G3)."""

    def __init__(
        self,
        config: RefBeliefLiteConfig,
        map_size: int = 1000,
        ppm: float = 20.0,
    ) -> None:
        self.config = config
        self.map_size = int(map_size)
        self.ppm = float(ppm)
        self.spatial_map = SpatialBeliefMap(
            size=self.map_size,
            ppm=self.ppm,
            sensor=config.sensor,
            window_k=config.support_window_k,
        )
        self._astar_cfg = AStarLookaheadConfig(
            forward_step=config.forward_step_m,
            turn_angle_deg=config.turn_angle_deg,
            turn_threshold_deg=config.align_hysteresis_deg,
            robot_radius_m=config.robot_radius_m,
        )
        self._astar_nav = AStarLookaheadNavigator(self._astar_cfg)
        self.reset()

    def reset(self) -> None:
        self.spatial_map.reset()
        self._astar_nav.reset()

        # Historical waypoints (G2/G3)
        self.historical_waypoints: List[HistoricalWaypoint] = []
        self._last_hist_step: int = -1

        # Active global target tracking
        self._active_goal_xy: Optional[np.ndarray] = None
        self._active_probe_xy: Optional[np.ndarray] = None
        self._active_yaw: float = 0.0
        self._active_kind: str = "frontier"
        self._active_set_step: int = -999
        self._hold_start_xy: Optional[np.ndarray] = None
        self._hold_start_step: int = 0
        self._suppressed: List[Tuple[np.ndarray, int]] = []

        # Active local re-observation execution state (G3 / G3c / G4c)
        self._local_active: bool = False
        self._local_target_xy: Optional[np.ndarray] = None
        self._local_target_yaw: float = 0.0
        self._local_queue: deque = deque()
        self._local_budget_remaining: int = 0
        self._last_local_end_step: int = -999
        self._local_pose_cooldowns: List[Tuple[np.ndarray, int]] = []

        # Fallback historical waypoint arrival heading alignment state
        self._hist_align_active: bool = False
        self._hist_align_yaw: float = 0.0
        self._hist_align_budget: int = 0

        # Multi-target post-discovery suppression centers (empty in single-object mode)
        self._discovered_centers: List[np.ndarray] = []
        self._discovered_suppress_radius_m: float = 1.0

        # Candidate score-component telemetry (for calibration audit)
        self._comp_j_tar: List[float] = []
        self._comp_w_j_tar: List[float] = []
        self._comp_w_j_unc: List[float] = []
        self._comp_cost: List[float] = []
        self._comp_score: List[float] = []

        # Shadow VLFM persistence tracker (strictly read-only for process audit!)
        self._shadow_vlfm_last_value: float = float("-inf")
        self._shadow_vlfm_last_frontier: Optional[np.ndarray] = None

        # Process audit & telemetry counters
        self.explore_steps: int = 0
        self.rank_diff_steps: int = 0
        self.effective_goal_change_steps: int = 0
        self.effective_change_on_rank_diff: int = 0
        self.hist_waypoint_selected_count: int = 0
        self.hist_waypoint_steps: int = 0
        self.reobs_trigger_count: int = 0
        self.reobs_steps_executed: int = 0
        self.persistence_breaks: int = 0
        self.stall_breaks: int = 0
        self.last_decision: Dict[str, Any] = {}

    def set_discovered_suppression(
        self, centers_xy: Sequence[Sequence[float]], radius_m: float = 1.0
    ) -> None:
        self._discovered_centers = [np.asarray(c, dtype=float).reshape(2) for c in centers_xy]
        self._discovered_suppress_radius_m = float(radius_m)

    def _is_near_discovered(self, xy: np.ndarray) -> bool:
        for c in self._discovered_centers:
            if float(np.linalg.norm(xy - c)) <= self._discovered_suppress_radius_m:
                return True
        return False

    def _is_local_pose_cooled(self, xy: np.ndarray, step: int) -> bool:
        self._local_pose_cooldowns = [
            (p, exp_s) for (p, exp_s) in self._local_pose_cooldowns if exp_s > step
        ]
        for p, _ in self._local_pose_cooldowns:
            if float(np.linalg.norm(xy - p)) <= self.config.local_pose_cooldown_radius_m:
                return True
        return False

    def _extract_value_2d(self, value_map: Any) -> Optional[np.ndarray]:
        if value_map is None or not self.config.use_semantics:
            return None
        vmap = getattr(value_map, "_value_map", None)
        if vmap is None:
            return None
        arr = np.asarray(vmap, dtype=np.float32)
        if arr.ndim == 3:
            return np.max(arr, axis=-1) if arr.shape[-1] > 1 else arr[:, :, 0]
        return arr

    def update_from_observation(
        self,
        robot_xy: Sequence[float],
        heading: float,
        obstacle_map: Any,
        target_detected: bool = False,
        step: Optional[int] = None,
        sensor_params: Optional[SensorFOVParams] = None,
    ) -> float:
        """Update B_sp(q)/U_sp(q) from Depth occupancy map & decoupled FOV params."""
        occ = np.asarray(getattr(obstacle_map, "_map"), dtype=bool)
        exp = np.asarray(getattr(obstacle_map, "explored_area"), dtype=bool)
        origin_arr = getattr(obstacle_map, "_episode_pixel_origin", None)
        origin = int(np.ravel(origin_arr)[0]) if origin_arr is not None else occ.shape[0] // 2
        c_view = self.spatial_map.update(
            robot_xy=robot_xy,
            heading=heading,
            occupied=occ,
            explored=exp,
            sensor_params=sensor_params,
            origin=origin,
        )

        if target_detected and self._local_active:
            self._local_active = False
            self._local_queue.clear()
            self._local_budget_remaining = 0

        # Historical waypoint insertion (RefBeliefNav Appendix A.4, G2/G3 only)
        if self.config.use_historical_waypoints and step is not None and not target_detected:
            self._maybe_add_historical_waypoint(
                np.asarray(robot_xy, dtype=float).reshape(2),
                float(heading),
                int(step),
                c_view,
                obstacle_map,
            )
        return c_view

    def _maybe_add_historical_waypoint(
        self,
        robot_xy: np.ndarray,
        heading: float,
        step: int,
        c_view: float,
        obstacle_map: Any,
    ) -> bool:
        dt = float(step - self._last_hist_step) if self._last_hist_step >= 0 else float(step + 1)
        s_hist = float(c_view) * (dt / max(dt + self.config.hist_t_scale, 1e-6))
        if s_hist < self.config.hist_tau:
            return False
        safe_grid = build_safe_grid(obstacle_map, self._astar_cfg)
        if not safe_grid.is_safe_xy(robot_xy):
            return False
        disc_yaw = snap_yaw_discrete(heading, self.config.turn_angle_deg)
        for hw in self.historical_waypoints:
            d = float(np.linalg.norm(robot_xy - hw.pose_xy))
            if d < self.config.hist_min_sep_m:
                if d < 0.50 or abs(_wrap_angle(disc_yaw - hw.yaw)) < math.radians(60.0):
                    return False
        self.historical_waypoints.append(
            HistoricalWaypoint(
                pose_xy=robot_xy.copy(),
                yaw=float(disc_yaw),
                step_added=int(step),
                c_view=float(c_view),
            )
        )
        self._last_hist_step = int(step)
        if len(self.historical_waypoints) > self.config.hist_max_waypoints:
            # Drop oldest waypoint
            self.historical_waypoints.pop(0)
        return True

    def _is_suppressed(self, xy: np.ndarray, step: int) -> bool:
        self._suppressed = [(p, exp_s) for (p, exp_s) in self._suppressed if exp_s > step]
        for p, _ in self._suppressed:
            if float(np.linalg.norm(xy - p)) <= self.config.suppress_radius_m:
                return True
        return False

    def _suppress(self, xy: np.ndarray, step: int) -> None:
        self._suppressed.append((xy.copy(), int(step) + self.config.suppress_cooldown_steps))

    def _shadow_vlfm_frontier(
        self,
        frontiers: np.ndarray,
        value_map: Any,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Read-only shadow of Original VLFM top-1 and persisted frontier for audit."""
        if value_map is None or len(frontiers) == 0:
            return None, None
        try:
            sorted_pts, sorted_vals = value_map.sort_waypoints(frontiers, 0.5)
        except Exception:
            return None, None
        if len(sorted_pts) == 0:
            return None, None
        top1_pt = np.asarray(sorted_pts[0], dtype=float).reshape(2)
        top1_val = float(sorted_vals[0])

        persisted_pt = top1_pt
        persisted_val = top1_val
        if self._shadow_vlfm_last_frontier is not None:
            dists = np.linalg.norm(frontiers - self._shadow_vlfm_last_frontier[None, :], axis=1)
            nearest_i = int(np.argmin(dists))
            if dists[nearest_i] < 1.0:
                if not (top1_val + 0.01 > self._shadow_vlfm_last_value):
                    persisted_pt = np.asarray(frontiers[nearest_i], dtype=float).reshape(2)
                    # Find its value
                    idx_match = int(np.argmin(np.linalg.norm(sorted_pts - persisted_pt[None, :], axis=1)))
                    persisted_val = float(sorted_vals[idx_match])
        self._shadow_vlfm_last_frontier = persisted_pt.copy()
        self._shadow_vlfm_last_value = float(persisted_val)
        return top1_pt, persisted_pt

    def _score_candidate(
        self,
        pose_xy: np.ndarray,
        yaw: float,
        cost_m: float,
        occupied: np.ndarray,
        explored: np.ndarray,
        u_sp: np.ndarray,
        val_2d: Optional[np.ndarray],
        ppm: float,
        origin: int,
    ) -> Tuple[float, float, float, int, int]:
        j_tar, j_unc, n_k, n_u = evaluate_viewpoint_raycast(
            pose_xy, yaw, occupied, explored, u_sp, val_2d, ppm, origin, self.config
        )
        if self.config.use_semantics:
            score = (
                self.config.alpha_tar * j_tar
                + self.config.lambda_unc * j_unc
                - self.config.lambda_cost * cost_m
            )
        else:
            score = j_unc - self.config.lambda_cost * cost_m
        return float(score), float(j_tar), float(j_unc), n_k, n_u

    def _has_local_reobs_trigger(
        self,
        robot_xy: np.ndarray,
        explored: np.ndarray,
        occupied: np.ndarray,
        u_sp: np.ndarray,
        val_2d: Optional[np.ndarray],
        ppm: float,
        origin: int,
    ) -> bool:
        if not self.config.use_local_reobs:
            return False
        if not self.config.local_reobs_geom_only and val_2d is None:
            return False
        rc = self.spatial_map.xy_to_rc(robot_xy)
        rad = int(math.ceil(self.config.local_radius_m * ppm))
        r0, r1 = max(0, rc[0] - rad), min(self.spatial_map.size, rc[0] + rad + 1)
        c0, c1 = max(0, rc[1] - rad), min(self.spatial_map.size, rc[1] + rad + 1)
        if r0 >= r1 or c0 >= c1:
            return False
        rr, cc = np.mgrid[r0:r1, c0:c1]
        wx = (rr - origin) / ppm
        wy = (origin - cc) / ppm
        in_r = ((wx - robot_xy[0]) ** 2 + (wy - robot_xy[1]) ** 2) <= (self.config.local_radius_m ** 2)
        if self._discovered_centers:
            r2 = self._discovered_suppress_radius_m ** 2
            for cx, cy in self._discovered_centers:
                in_r &= ((wx - cx) ** 2 + (wy - cy) ** 2) > r2
        base_mask = (
            in_r
            & explored[r0:r1, c0:c1]
            & ~occupied[r0:r1, c0:c1]
            & (u_sp[r0:r1, c0:c1] > self.config.local_tau_sp)
        )
        if self.config.local_reobs_geom_only:
            return int(np.count_nonzero(base_mask)) >= self.config.local_geom_min_trigger_cells
        assert val_2d is not None
        trigger_mask = base_mask & (val_2d[r0:r1, c0:c1] >= self.config.local_tau_rel)
        return int(np.count_nonzero(trigger_mask)) >= self.config.local_min_trigger_cells

    def generate_local_reobs_candidates(
        self,
        robot_xy: np.ndarray,
        heading: float,
        safe_grid: SafeGrid,
        occupied: np.ndarray,
        explored: np.ndarray,
        u_sp: np.ndarray,
        val_2d: Optional[np.ndarray],
    ) -> List[ViewpointCandidate]:
        """Sample discrete terminal poses reachable in <= 6 Habitat actions (G3)."""
        max_k = int(self.config.local_max_actions)
        fwd = float(self.config.forward_step_m)
        dtheta = math.radians(self.config.turn_angle_deg)
        ppm = safe_grid.ppm
        origin = safe_grid.origin

        # BFS over exact discrete Habitat action transitions:
        #   state = (pose_xy, heading, actions_tuple)
        # Deduplicate on (0.12m spatial cell, 30-deg yaw bin) keeping shortest sequence.
        start_xy = np.asarray(robot_xy, dtype=float).reshape(2)
        start_h = float(heading)
        q: deque = deque([(start_xy, start_h, ())])
        visited: Dict[Tuple[int, int, int], int] = {
            (
                int(round(start_xy[0] / 0.12)),
                int(round(start_xy[1] / 0.12)),
                int(round(_wrap_angle(start_h) / dtheta)) % 12,
            ): 0
        }
        terminal_states: List[Tuple[np.ndarray, float, List[int]]] = []

        while q:
            xy, h, acts = q.popleft()
            depth = len(acts)
            if depth >= max_k:
                continue
            for act in (TURN_LEFT, TURN_RIGHT, MOVE_FORWARD):
                if act == MOVE_FORWARD:
                    nxy = xy + fwd * np.array([math.cos(h), math.sin(h)], dtype=float)
                    if float(np.linalg.norm(nxy - start_xy)) > self.config.local_radius_m:
                        continue
                    if not safe_grid.is_safe_xy(nxy):
                        continue
                    if not segment_clear_xy(xy, nxy, safe_grid, self._astar_cfg.line_sample_cells):
                        continue
                    nh = h
                elif act == TURN_LEFT:
                    # Avoid useless L immediately after R
                    if acts and acts[-1] == TURN_RIGHT:
                        continue
                    nxy = xy
                    nh = _wrap_angle(h + dtheta)
                else:
                    if acts and acts[-1] == TURN_LEFT:
                        continue
                    nxy = xy
                    nh = _wrap_angle(h - dtheta)

                key = (
                    int(round(nxy[0] / 0.12)),
                    int(round(nxy[1] / 0.12)),
                    int(round(nh / dtheta)) % 12,
                )
                nd = depth + 1
                if key in visited and visited[key] <= nd:
                    continue
                visited[key] = nd
                nacts = acts + (act,)
                terminal_states.append((nxy, nh, list(nacts)))
                if nd < max_k and len(terminal_states) < 120:
                    q.append((nxy, nh, nacts))

        if not terminal_states:
            return []

        # Subsample diverse discrete terminal poses (cap at 24 to keep step fast)
        if len(terminal_states) > 24:
            # Prefer varied headings and moderate step counts (1..6)
            step_idx = np.linspace(0, len(terminal_states) - 1, 24, dtype=int)
            eval_states = [terminal_states[int(i)] for i in step_idx]
        else:
            eval_states = terminal_states

        cands: List[ViewpointCandidate] = []
        for p_xy, yaw, acts in eval_states:
            n_fwd = sum(1 for a in acts if a == MOVE_FORWARD)
            n_turn = len(acts) - n_fwd
            cost_m = n_fwd * fwd + n_turn * self.config.local_turn_cost_m
            score, j_tar, j_unc, n_k, n_u = self._score_candidate(
                p_xy, yaw, cost_m, occupied, explored, u_sp, val_2d, ppm, origin
            )
            cands.append(
                ViewpointCandidate(
                    kind="local_reobs",
                    pose_xy=p_xy.copy(),
                    yaw=float(yaw),
                    goal_xy=p_xy.copy(),
                    cost_m=float(cost_m),
                    j_tar=j_tar,
                    j_unc=j_unc,
                    score=score,
                    actions=acts,
                    n_known_cells=n_k,
                    n_unknown_hits=n_u,
                )
            )
        cands.sort(key=lambda c: c.score, reverse=True)
        return cands

    def _step_local_reobs(
        self,
        robot_xy: np.ndarray,
        heading: float,
        safe_grid: SafeGrid,
        step: int,
    ) -> Optional[Tuple[int, Dict[str, Any]]]:
        """Execute one step of active G3 local re-observation within strict <= 6 budget."""
        if not self._local_active:
            return None
        if self._local_budget_remaining <= 0:
            self._local_active = False
            self._last_local_end_step = int(step)
            return None

        # Prefer planned discrete queue when still safe; else use align_heading
        # toward target yaw without resetting the remaining budget!
        next_act: Optional[int] = None
        reason = "local_reobs_queue"
        if self._local_queue:
            cand_act = int(self._local_queue.popleft())
            if cand_act == MOVE_FORWARD:
                nxt_xy = robot_xy + self.config.forward_step_m * np.array(
                    [math.cos(heading), math.sin(heading)], dtype=float
                )
                if safe_grid.is_safe_xy(nxt_xy) and segment_clear_xy(
                    robot_xy, nxt_xy, safe_grid, self._astar_cfg.line_sample_cells
                ):
                    next_act = MOVE_FORWARD
                else:
                    # Blocked mid-maneuver: align toward target yaw instead of colliding
                    self._local_queue.clear()
                    turn_act, _ = self._astar_nav.align_heading(
                        self._local_target_yaw, current_yaw=heading
                    )
                    if turn_act is not None:
                        next_act = int(turn_act)
                        reason = "local_reobs_align_fallback"
            else:
                next_act = cand_act
        else:
            turn_act, _ = self._astar_nav.align_heading(
                self._local_target_yaw, current_yaw=heading
            )
            if turn_act is not None:
                next_act = int(turn_act)
                reason = "local_reobs_align_heading"

        if next_act is None:
            self._local_active = False
            self._last_local_end_step = int(step)
            return None

        self._local_budget_remaining -= 1
        self.reobs_steps_executed += 1
        if self._local_budget_remaining <= 0:
            self._local_active = False
            self._last_local_end_step = int(step)

        info = {
            "step": int(step),
            "mode": self.config.exploration_mode,
            "decision": "local_reobs_exec",
            "reason": reason,
            "action": int(next_act),
            "budget_remaining": int(self._local_budget_remaining),
            "target_xy": np.round(self._local_target_xy, 3).tolist()
            if self._local_target_xy is not None
            else None,
            "target_yaw_deg": round(math.degrees(self._local_target_yaw), 1),
        }
        return int(next_act), info

    def select_and_act(
        self,
        policy: Any,
        robot_xy: Sequence[float],
        heading: float,
        frontiers: np.ndarray,
        obstacle_map: Any,
        value_map: Any,
        step: int,
    ) -> Tuple[str, Optional[int], Optional[np.ndarray], Dict[str, Any]]:
        """Select next viewpoint (global frontier / historical / local re-obs) & act.

        Returns ``(exec_mode, direct_action, goal_xy, decision_info)`` where
        ``exec_mode`` is one of ``"local_reobs"``, ``"global_pointnav"``,
        ``"global_astar"``, or ``"stop"``.
        """
        self.explore_steps += 1
        rxy = np.asarray(robot_xy, dtype=float).reshape(2)
        h = float(heading)
        frs = np.asarray(frontiers, dtype=float).reshape(-1, 2)

        occupied = np.asarray(getattr(obstacle_map, "_map"), dtype=bool)
        explored = np.asarray(getattr(obstacle_map, "explored_area"), dtype=bool)
        safe_grid = build_safe_grid(obstacle_map, self._astar_cfg)
        ppm = safe_grid.ppm
        origin = safe_grid.origin
        u_sp = self.spatial_map.u_sp
        val_2d = self._extract_value_2d(value_map)

        # Read-only shadow VLFM frontier for process audit (skip for strict pure-geometry check if value_map is None)
        vlfm_top1, vlfm_persisted = self._shadow_vlfm_frontier(frs, value_map)

        # 0) Continue fallback historical waypoint arrival heading alignment if active
        if self._hist_align_active:
            if self._hist_align_budget > 0:
                turn_act, _ = self._astar_nav.align_heading(self._hist_align_yaw, current_yaw=h)
                if turn_act is not None:
                    self._hist_align_budget -= 1
                    self.hist_waypoint_steps += 1
                    self.rank_diff_steps += 1
                    self.effective_goal_change_steps += 1
                    self.effective_change_on_rank_diff += 1
                    info = {
                        "step": int(step),
                        "mode": self.config.exploration_mode,
                        "decision": "hist_fallback_align",
                        "reason": "align_heading_on_arrival",
                        "action": int(turn_act),
                        "budget_remaining": int(self._hist_align_budget),
                    }
                    self.last_decision = info
                    return "local_reobs", int(turn_act), None, info
            self._hist_align_active = False

        # 0b) If we just arrived at an active fallback historical waypoint, align heading before consuming it
        if (
            self.config.hist_fallback_only
            and self._active_kind == "historical"
            and self._active_goal_xy is not None
            and float(np.linalg.norm(rxy - self._active_goal_xy)) <= self.config.arrival_tol_m
        ):
            arrived_xy = self._active_goal_xy.copy()
            target_yaw = float(self._active_yaw)
            self._suppress(arrived_xy, step)
            self.historical_waypoints = [
                hw
                for hw in self.historical_waypoints
                if float(np.linalg.norm(hw.pose_xy - arrived_xy)) > 0.75
            ]
            self._active_goal_xy = None
            self._active_probe_xy = None
            self.persistence_breaks += 1
            turn_act, _ = self._astar_nav.align_heading(target_yaw, current_yaw=h)
            if turn_act is not None:
                self._hist_align_active = True
                self._hist_align_yaw = target_yaw
                self._hist_align_budget = 5
                self.hist_waypoint_steps += 1
                self.rank_diff_steps += 1
                self.effective_goal_change_steps += 1
                self.effective_change_on_rank_diff += 1
                info = {
                    "step": int(step),
                    "mode": self.config.exploration_mode,
                    "decision": "hist_fallback_align",
                    "reason": "align_heading_on_arrival",
                    "action": int(turn_act),
                    "budget_remaining": int(self._hist_align_budget),
                }
                self.last_decision = info
                return "local_reobs", int(turn_act), None, info

        # 1) Continue active G3/G3c/G4c local re-observation if in progress (<= 6 actions)
        if self._local_active:
            res = self._step_local_reobs(rxy, h, safe_grid, step)
            if res is not None:
                act, info = res
                self.rank_diff_steps += 1
                self.effective_goal_change_steps += 1
                self.effective_change_on_rank_diff += 1
                self.last_decision = info
                return "local_reobs", act, None, info

        # 2) Build connected-component reachability mask from robot pose
        start_cell, _ = safe_grid.snap_start_cell(rxy, self._astar_cfg.snap_start_cells)
        if start_cell is None:
            start_cell = safe_grid.xy_to_cell(rxy)
        labels = _connected_labels(safe_grid)
        start_lbl = int(labels[start_cell]) if safe_grid.in_bounds(*start_cell) else 0
        if start_lbl > 0:
            reachable = labels == start_lbl
        else:
            reachable = safe_grid.safe.copy()

        # 3) Generate exploration candidates V_fr (frontier_probes)
        raw_probes = generate_frontier_probes(
            frs, rxy, occupied, explored, safe_grid, reachable, self.config
        )
        # Collect target cells for single-pass exact 2D A* cost
        probe_cells: List[Tuple[int, int]] = [
            safe_grid.xy_to_cell(p_xy) for (p_xy, _, _, _) in raw_probes
        ]

        # Score frontier probes first
        costs_map = multi_target_astar_costs_m(safe_grid, start_cell, probe_cells)
        frontier_cands: List[ViewpointCandidate] = []
        for p_xy, yaw, f_xy, f_idx in raw_probes:
            if self._is_suppressed(f_xy, step) or self._is_near_discovered(f_xy):
                continue
            pcell = safe_grid.xy_to_cell(p_xy)
            c_m = costs_map.get(pcell)
            if c_m is None:
                continue
            score, j_tar, j_unc, n_k, n_u = self._score_candidate(
                p_xy, yaw, c_m, occupied, explored, u_sp, val_2d, ppm, origin
            )
            self._comp_j_tar.append(j_tar)
            self._comp_w_j_tar.append(self.config.alpha_tar * j_tar if self.config.use_semantics else 0.0)
            self._comp_w_j_unc.append(
                self.config.lambda_unc * j_unc if self.config.use_semantics else j_unc
            )
            self._comp_cost.append(self.config.lambda_cost * c_m)
            self._comp_score.append(score)
            frontier_cands.append(
                ViewpointCandidate(
                    kind="frontier",
                    pose_xy=p_xy,
                    yaw=yaw,
                    goal_xy=f_xy,
                    cost_m=c_m,
                    j_tar=j_tar,
                    j_unc=j_unc,
                    score=score,
                    n_known_cells=n_k,
                    n_unknown_hits=n_u,
                    frontier_idx=f_idx,
                )
            )

        # Historical waypoints V_hist:
        #   - active in legacy G2/G3 (not hist_fallback_only)
        #   - STRICTLY fallback-only in G1/G2c/G3c/G4c when len(frontier_cands) == 0
        global_cands: List[ViewpointCandidate] = list(frontier_cands)
        allow_hist_now = (
            self.config.use_historical_waypoints
            and bool(self.historical_waypoints)
            and (not self.config.hist_fallback_only or len(frontier_cands) == 0)
        )
        if allow_hist_now:
            hist_entries: List[Tuple[np.ndarray, float]] = []
            hist_cells: List[Tuple[int, int]] = []
            for hw in self.historical_waypoints:
                if (step - hw.step_added) < self.config.hist_min_age_steps and not self.config.hist_fallback_only:
                    continue
                if float(np.linalg.norm(hw.pose_xy - rxy)) < self.config.hist_min_dist_from_robot_m:
                    continue
                if self._is_suppressed(hw.pose_xy, step) or self._is_near_discovered(hw.pose_xy):
                    continue
                hcell = safe_grid.xy_to_cell(hw.pose_xy)
                if not (safe_grid.is_safe_cell(*hcell) and reachable[hcell]):
                    continue
                hist_cells.append(hcell)
                hist_entries.append((hw.pose_xy, hw.yaw))
                if val_2d is not None:
                    rad = int(round(2.5 * ppm))
                    r0, r1 = max(0, hcell[0] - rad), min(safe_grid.size, hcell[0] + rad + 1)
                    c0, c1 = max(0, hcell[1] - rad), min(safe_grid.size, hcell[1] + rad + 1)
                    patch_s = (
                        val_2d[r0:r1, c0:c1]
                        * u_sp[r0:r1, c0:c1]
                        * (explored[r0:r1, c0:c1] & ~occupied[r0:r1, c0:c1])
                    )
                    if patch_s.size > 0 and float(np.max(patch_s)) > 0.05:
                        flat_i = int(np.argmax(patch_s))
                        pr = r0 + flat_i // patch_s.shape[1]
                        pc = c0 + flat_i % patch_s.shape[1]
                        tx = (pr - origin) / ppm
                        ty = (origin - pc) / ppm
                        alt_yaw = snap_yaw_discrete(
                            math.atan2(ty - hw.pose_xy[1], tx - hw.pose_xy[0]),
                            self.config.turn_angle_deg,
                        )
                        if abs(_wrap_angle(alt_yaw - hw.yaw)) >= math.radians(25.0):
                            hist_entries.append((hw.pose_xy, alt_yaw))
            if hist_cells:
                h_costs = multi_target_astar_costs_m(safe_grid, start_cell, hist_cells)
                for h_xy, h_yaw in hist_entries:
                    hcell = safe_grid.xy_to_cell(h_xy)
                    c_m = h_costs.get(hcell)
                    if c_m is None:
                        continue
                    score, j_tar, j_unc, n_k, n_u = self._score_candidate(
                        h_xy, h_yaw, c_m, occupied, explored, u_sp, val_2d, ppm, origin
                    )
                    if self.config.use_semantics and not self.config.hist_fallback_only and j_tar < self.config.hist_min_j_tar:
                        continue
                    global_cands.append(
                        ViewpointCandidate(
                            kind="historical",
                            pose_xy=h_xy.copy(),
                            yaw=float(h_yaw),
                            goal_xy=h_xy.copy(),
                            cost_m=c_m,
                            j_tar=j_tar,
                            j_unc=j_unc,
                            score=score,
                            n_known_cells=n_k,
                            n_unknown_hits=n_u,
                        )
                    )

        global_cands.sort(key=lambda c: c.score, reverse=True)

        # Fallback if all probes were suppressed or unreachable: closest non-discovered frontier
        if not global_cands:
            if len(frs) == 0:
                info = {
                    "step": int(step),
                    "mode": self.config.exploration_mode,
                    "decision": "no_candidates_stop",
                    "reason": "no_frontiers_or_hist",
                }
                self.last_decision = info
                return "stop", 0, None, info
            dists = np.linalg.norm(frs - rxy[None, :], axis=1)
            best_i = int(np.argmin(dists))
            fb_xy = frs[best_i].copy()
            fb_yaw = snap_yaw_discrete(math.atan2(fb_xy[1] - rxy[1], fb_xy[0] - rxy[0]))
            global_cands.append(
                ViewpointCandidate(
                    kind="frontier",
                    pose_xy=fb_xy,
                    yaw=fb_yaw,
                    goal_xy=fb_xy,
                    cost_m=float(dists[best_i]),
                    score=0.0,
                    frontier_idx=best_i,
                )
            )

        best_global = global_cands[0]

        # 4) Check G3 / G3c / G4c local active re-observation trigger
        best_local: Optional[ViewpointCandidate] = None
        if (
            self.config.use_local_reobs
            and step >= self.config.local_min_step
            and (step - self._last_local_end_step) >= self.config.local_cooldown_steps
            and not self._is_local_pose_cooled(rxy, step)
            and self._has_local_reobs_trigger(rxy, explored, occupied, u_sp, val_2d, ppm, origin)
        ):
            local_cands = self.generate_local_reobs_candidates(
                rxy, h, safe_grid, occupied, explored, u_sp, val_2d
            )
            if local_cands:
                top_loc = local_cands[0]
                if self.config.local_reobs_geom_only:
                    loc_ok = (
                        top_loc.j_unc >= self.config.local_geom_min_gain
                        and top_loc.score >= self.config.local_rel_score_ratio * max(0.0, best_global.score)
                        and len(top_loc.actions) > 0
                    )
                else:
                    loc_gain = self.config.alpha_tar * top_loc.j_tar + self.config.lambda_unc * top_loc.j_unc
                    loc_ok = (
                        loc_gain >= self.config.local_min_gain
                        and top_loc.j_tar >= self.config.local_min_j_tar
                        and top_loc.score >= self.config.local_rel_score_ratio * max(0.0, best_global.score)
                        and len(top_loc.actions) > 0
                    )
                if loc_ok:
                    best_local = top_loc

        if best_local is not None:
            self.reobs_trigger_count += 1
            self.persistence_breaks += 1
            self._local_pose_cooldowns.append((rxy.copy(), int(step) + self.config.local_pose_cooldown_steps))
            self._local_active = True
            self._local_target_xy = best_local.pose_xy.copy()
            self._local_target_yaw = float(best_local.yaw)
            self._local_queue = deque(best_local.actions[: self.config.local_max_actions])
            self._local_budget_remaining = min(self.config.local_max_actions, len(self._local_queue))
            res = self._step_local_reobs(rxy, h, safe_grid, step)
            if res is not None:
                act, info = res
                info["decision"] = "local_reobs_start"
                info["score"] = round(best_local.score, 4)
                info["j_tar"] = round(best_local.j_tar, 4)
                info["j_unc"] = round(best_local.j_unc, 4)
                info["plan_len"] = len(best_local.actions)
                self.rank_diff_steps += 1
                self.effective_goal_change_steps += 1
                self.effective_change_on_rank_diff += 1
                self.last_decision = info
                return "local_reobs", act, None, info

        # 5) Persistence breaking & switching logic for global target
        chosen = best_global
        reason = "best_overall"

        if self._active_goal_xy is not None:
            # Check arrival or stall
            dist_to_active = float(np.linalg.norm(rxy - (self._active_probe_xy if self._active_probe_xy is not None else self._active_goal_xy)))
            stalled = (
                self._hold_start_xy is not None
                and (step - self._hold_start_step) >= self.config.max_hold_steps_without_progress
                and float(np.linalg.norm(rxy - self._hold_start_xy)) < self.config.stall_net_disp_m
            )
            if dist_to_active <= self.config.arrival_tol_m:
                self._suppress(self._active_goal_xy, step)
                if self._active_kind == "historical":
                    self.historical_waypoints = [
                        hw
                        for hw in self.historical_waypoints
                        if float(np.linalg.norm(hw.pose_xy - self._active_goal_xy)) > 0.75
                    ]
                    if self.config.hist_fallback_only:
                        turn_act, _ = self._astar_nav.align_heading(self._active_yaw, current_yaw=h)
                        if turn_act is not None:
                            self._hist_align_active = True
                            self._hist_align_yaw = float(self._active_yaw)
                            self._hist_align_budget = 5
                            self._active_goal_xy = None
                            self.persistence_breaks += 1
                            self.hist_waypoint_steps += 1
                            self.rank_diff_steps += 1
                            self.effective_goal_change_steps += 1
                            self.effective_change_on_rank_diff += 1
                            info = {
                                "step": int(step),
                                "mode": self.config.exploration_mode,
                                "decision": "hist_fallback_align",
                                "reason": "align_heading_on_arrival",
                                "action": int(turn_act),
                                "budget_remaining": int(self._hist_align_budget),
                            }
                            self.last_decision = info
                            return "local_reobs", int(turn_act), None, info
                self.persistence_breaks += 1
                reason = "arrived_switch"
            elif stalled:
                self._suppress(self._active_goal_xy, step)
                if self._active_kind == "historical":
                    self.historical_waypoints = [
                        hw
                        for hw in self.historical_waypoints
                        if float(np.linalg.norm(hw.pose_xy - self._active_goal_xy)) > 0.75
                    ]
                self.stall_breaks += 1
                self.persistence_breaks += 1
                reason = "stall_switch"
            else:
                # Re-evaluate active target remaining gain
                matched_active: Optional[ViewpointCandidate] = None
                for c in global_cands:
                    if float(np.linalg.norm(c.goal_xy - self._active_goal_xy)) <= 1.0:
                        matched_active = c
                        break
                if matched_active is None:
                    self.persistence_breaks += 1
                    reason = "active_vanished_switch"
                else:
                    rem_gain = (
                        self.config.alpha_tar * matched_active.j_tar + self.config.lambda_unc * matched_active.j_unc
                        if self.config.use_semantics
                        else matched_active.j_unc
                    )
                    cooled = (step - self._active_set_step) >= self.config.switch_cooldown_steps
                    if rem_gain < self.config.min_hold_gain:
                        self.persistence_breaks += 1
                        reason = "low_gain_switch"
                    elif cooled and best_global.score > matched_active.score + self.config.switch_margin:
                        self.persistence_breaks += 1
                        reason = "higher_score_switch"
                    else:
                        chosen = matched_active
                        reason = "hold_active"

        switched_goal = (
            self._active_goal_xy is None
            or float(np.linalg.norm(chosen.goal_xy - self._active_goal_xy)) > 0.75
        )
        if switched_goal:
            self._active_goal_xy = chosen.goal_xy.copy()
            self._active_probe_xy = chosen.pose_xy.copy()
            self._active_yaw = float(chosen.yaw)
            self._active_kind = chosen.kind
            self._active_set_step = int(step)
            self._hold_start_xy = rxy.copy()
            self._hold_start_step = int(step)
            if chosen.kind == "historical":
                self.hist_waypoint_selected_count += 1
        else:
            self._active_probe_xy = chosen.pose_xy.copy()
            if self._hold_start_xy is not None and float(np.linalg.norm(rxy - self._hold_start_xy)) >= self.config.stall_net_disp_m:
                self._hold_start_xy = rxy.copy()
                self._hold_start_step = int(step)

        if chosen.kind == "historical":
            self.hist_waypoint_steps += 1

        # Process audit against read-only shadow VLFM selection
        rank_diff_now = False
        if vlfm_top1 is not None:
            if best_global.kind != "frontier" or float(np.linalg.norm(best_global.goal_xy - vlfm_top1)) > 0.50:
                rank_diff_now = True
                self.rank_diff_steps += 1
        if vlfm_persisted is not None:
            if chosen.kind != "frontier" or float(np.linalg.norm(chosen.goal_xy - vlfm_persisted)) > 0.50:
                self.effective_goal_change_steps += 1
                if rank_diff_now:
                    self.effective_change_on_rank_diff += 1

        nav_goal_xy = chosen.pose_xy if chosen.kind == "historical" else chosen.goal_xy
        info = {
            "step": int(step),
            "mode": self.config.exploration_mode,
            "decision": f"global_{chosen.kind}",
            "reason": reason,
            "n_global_cands": len(global_cands),
            "n_hist_pool": len(self.historical_waypoints),
            "chosen_kind": chosen.kind,
            "chosen_goal_xy": np.round(nav_goal_xy, 3).tolist(),
            "chosen_probe_xy": np.round(chosen.pose_xy, 3).tolist(),
            "chosen_score": round(chosen.score, 4),
            "chosen_j_tar": round(chosen.j_tar, 4),
            "chosen_j_unc": round(chosen.j_unc, 4),
            "chosen_cost_m": round(chosen.cost_m, 3),
        }
        self.last_decision = info

        if self.config.global_nav_backend == "astar_lookahead":
            nav_res = self._astar_nav.act(
                rxy, h, nav_goal_xy, obstacle_map, step, stop=False, allow_fallback=True, safe_grid=safe_grid
            )
            info["astar_status"] = nav_res.status
            return "global_astar", int(nav_res.action), nav_goal_xy, info

        return "global_pointnav", None, nav_goal_xy, info

    def summary_stats(self) -> Dict[str, Any]:
        eff_rate_all = self.effective_goal_change_steps / max(1, self.explore_steps)
        eff_rate_given_rank = self.effective_change_on_rank_diff / max(1, self.rank_diff_steps)
        return {
            "exploration_mode": self.config.exploration_mode,
            "global_nav_backend": self.config.global_nav_backend,
            "explore_steps": int(self.explore_steps),
            "rank_diff_steps": int(self.rank_diff_steps),
            "effective_goal_change_steps": int(self.effective_goal_change_steps),
            "effective_change_on_rank_diff": int(self.effective_change_on_rank_diff),
            "effective_selection_change_rate": round(eff_rate_all, 6),
            "effective_change_given_rank_diff": round(eff_rate_given_rank, 6),
            "hist_waypoint_pool_size": len(self.historical_waypoints),
            "hist_waypoint_selected_count": int(self.hist_waypoint_selected_count),
            "hist_waypoint_steps": int(self.hist_waypoint_steps),
            "reobs_trigger_count": int(self.reobs_trigger_count),
            "reobs_steps_executed": int(self.reobs_steps_executed),
            "reobs_mean_steps_per_trigger": round(
                self.reobs_steps_executed / max(1, self.reobs_trigger_count), 3
            )
            if self.reobs_trigger_count > 0
            else 0.0,
            "persistence_breaks": int(self.persistence_breaks),
            "stall_breaks": int(self.stall_breaks),
            "u_sp_mean": round(float(np.mean(self.spatial_map.u_sp)), 4),
            "score_components": self.score_component_stats(),
        }

    def score_component_stats(self) -> Dict[str, Any]:
        def _ms(arr: List[float]) -> Dict[str, float]:
            if not arr:
                return {"mean": 0.0, "std": 0.0, "n": 0}
            a = np.asarray(arr, dtype=np.float64)
            return {
                "mean": round(float(np.mean(a)), 5),
                "std": round(float(np.std(a)), 5),
                "n": int(len(a)),
            }

        return {
            "raw_j_tar": _ms(self._comp_j_tar),
            "weighted_j_tar": _ms(self._comp_w_j_tar),
            "weighted_j_unc": _ms(self._comp_w_j_unc),
            "weighted_cost": _ms(self._comp_cost),
            "total_score": _ms(self._comp_score),
            "alpha_tar": float(self.config.alpha_tar),
            "lambda_unc": float(self.config.lambda_unc),
            "lambda_cost": float(self.config.lambda_cost),
        }
