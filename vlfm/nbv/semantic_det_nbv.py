"""MVP Semantic & Detection-Aware Next-Best-View (NBV) exploration planner.

Unifies global frontier exploration and low-cost local active re-observation
under a single 2D BEV expected-discovery objective:

    G(v) = sum_{x in FOV(v)} V(x) * P_rem(x) * P_D(x | v) * dA  -  lambda * C(v)

Modes (selected via VLFM_EXPLORATION_MODE, default "vlfm"):
  - "vlfm":        disabled (Original VLFM untouched, bit-for-bit identical)
  - "geom_nbv":    pure geometric NBV ablation (V(x) = 1.0, P_D in {0, 1})
  - "sem_det_nbv": full Semantic & Detection-Aware NBV

Reuses existing ObstacleMap, ValueMap, and 2D A* / safe-grid helpers from
vlfm/navigation/astar_lookahead.py with zero new VLM or ROS2 dependencies.
"""
from collections import deque
from dataclasses import asdict, dataclass, field
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from vlfm.navigation.astar_lookahead import (
    AStarLookaheadConfig,
    AStarLookaheadNavigator,
    MOVE_FORWARD,
    STOP,
    SafeGrid,
    TURN_LEFT,
    TURN_RIGHT,
    _connected_labels,
    build_safe_grid,
    plan_path,
    segment_clear_xy,
)


@dataclass(frozen=True)
class NBVConfig:
    exploration_mode: str = "vlfm"  # "vlfm" | "geom_nbv" | "sem_det_nbv"
    global_nav_backend: str = "pointnav"  # "pointnav" | "astar_lookahead"
    fov_deg: float = 79.0
    min_range_m: float = 0.5
    max_range_m: float = 4.5
    optimal_dist_low_m: float = 1.5
    optimal_dist_high_m: float = 2.5
    max_pd: float = 0.75
    n_rays: int = 45
    ray_step_m: float = 0.10
    unknown_lookahead_m: float = 1.5
    default_v_prior: float = 0.18
    lambda_cost: float = 0.04
    local_radius_m: float = 3.0
    local_trigger_thresh: float = 0.16
    local_max_actions: int = 6
    local_turn_cost_m: float = 0.15
    local_cooldown_steps: int = 12
    local_min_gain: float = 0.12
    local_switch_margin: float = 0.08
    global_switch_margin: float = 0.12
    min_hold_gain: float = 0.05
    max_hold_steps_without_progress: int = 24
    stall_net_disp_m: float = 0.25
    suppress_cooldown_steps: int = 45
    suppress_radius_m: float = 0.75
    forward_step_m: float = 0.25
    turn_angle_deg: float = 30.0
    robot_radius_m: float = 0.18

    def __post_init__(self) -> None:
        if self.exploration_mode not in ("vlfm", "geom_nbv", "sem_det_nbv"):
            raise ValueError(f"Unsupported exploration_mode: {self.exploration_mode}")
        if self.global_nav_backend not in ("pointnav", "astar_lookahead"):
            raise ValueError(f"Unsupported global_nav_backend: {self.global_nav_backend}")

    @classmethod
    def from_env(cls) -> "NBVConfig":
        mode = os.environ.get("VLFM_EXPLORATION_MODE", "vlfm").strip().lower()
        global_nav = os.environ.get("VLFM_NBV_GLOBAL_NAV", "pointnav").strip().lower()
        kwargs: Dict[str, Any] = dict(exploration_mode=mode, global_nav_backend=global_nav)
        if os.environ.get("VLFM_NBV_LAMBDA"):
            kwargs["lambda_cost"] = float(os.environ["VLFM_NBV_LAMBDA"])
        if os.environ.get("VLFM_NBV_LOCAL_THRESH"):
            kwargs["local_trigger_thresh"] = float(os.environ["VLFM_NBV_LOCAL_THRESH"])
        return cls(**kwargs)

    @property
    def enabled(self) -> bool:
        return self.exploration_mode != "vlfm"

    @property
    def is_geom_only(self) -> bool:
        return self.exploration_mode == "geom_nbv"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class NBVCandidate:
    kind: str  # "global_frontier" | "local_reobs"
    pose_xy: np.ndarray  # reachable discrete/safe terminal position (x, y)
    yaw: float  # discrete terminal heading (rad)
    goal_xy: np.ndarray  # raw frontier xy (global) or pose_xy (local)
    cost_m: float
    gain: float = 0.0
    score: float = float("-inf")
    actions: List[int] = field(default_factory=list)
    visible_known_cells: int = 0
    visible_unknown_cells: int = 0


def detection_probability_curve(
    dist_m: np.ndarray,
    rel_angle_rad: np.ndarray,
    config: NBVConfig,
    geom_binary: bool = False,
) -> np.ndarray:
    """Detector-aware P_D(x | v) with non-monotonic distance & angular response.

    - Peak (~0.75) in [1.5 m, 2.5 m] near optical axis.
    - Smoothly decays to ~0 when too close (< 0.5 m) or too far (> 4.5 m).
    - In geom_binary=True (geom_nbv ablation), returns {0.0, 1.0} within FOV & range.
    """
    d = np.asarray(dist_m, dtype=np.float32)
    ang = np.abs(np.asarray(rel_angle_rad, dtype=np.float32))
    half_fov = math.radians(config.fov_deg * 0.5)
    in_fov = (ang <= half_fov + 1e-6) & (d >= config.min_range_m) & (d <= config.max_range_m)

    if geom_binary:
        return np.where(in_fov, 1.0, 0.0).astype(np.float32)

    # Non-monotonic distance factor in [0, 1]
    f_dist = np.zeros_like(d, dtype=np.float32)
    near_lo = config.min_range_m
    opt_lo = config.optimal_dist_low_m
    opt_hi = config.optimal_dist_high_m
    far_hi = config.max_range_m

    # Rising ramp: (min_range_m, opt_lo)
    m_rise = in_fov & (d < opt_lo)
    if np.any(m_rise):
        u = np.clip((d[m_rise] - near_lo) / max(opt_lo - near_lo, 1e-6), 0.0, 1.0)
        f_dist[m_rise] = 0.15 + 0.85 * np.sin(0.5 * math.pi * u)

    # Optimal plateau: [opt_lo, opt_hi]
    m_opt = in_fov & (d >= opt_lo) & (d <= opt_hi)
    f_dist[m_opt] = 1.0

    # Falling decay: (opt_hi, max_range_m]
    m_fall = in_fov & (d > opt_hi)
    if np.any(m_fall):
        u = np.clip((d[m_fall] - opt_hi) / max(far_hi - opt_hi, 1e-6), 0.0, 1.0)
        f_dist[m_fall] = np.cos(0.5 * math.pi * u) ** 1.5

    # Horizontal bearing response (peaks at center, tapers toward FOV edge)
    ang_ratio = np.clip(ang / max(half_fov, 1e-6), 0.0, 1.0)
    f_ang = 0.35 + 0.65 * (np.cos(0.5 * math.pi * ang_ratio) ** 2)

    return (config.max_pd * f_dist * f_ang * in_fov).astype(np.float32)


def raycast_fov_cells(
    pose_xy: Sequence[float],
    yaw: float,
    occupied: np.ndarray,
    explored: np.ndarray,
    ppm: float,
    origin: int,
    config: NBVConfig,
    stop_at_unknown: bool = True,
    geom_binary: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized 2D ray-casting from (pose_xy, yaw) on BEV grid.

    Coordinate convention (matching ObstacleMap, ValueMap, SafeGrid):
      row = origin + round(x * ppm)
      col = origin - round(y * ppm)

    Rays stop at the first known obstacle (including the obstacle cell itself,
    blocking everything behind it). When stop_at_unknown=True (future view
    simulation), rays also terminate at the first unknown cell and return those
    boundary cells separately for semantic frontier valuation.

    Returns 7 arrays:
      (known_flat_idx, known_pd, known_area, unk_flat_idx, unk_pd, unk_area, unk_prev_flat_idx)
    """
    h, w = occupied.shape
    fov_rad = math.radians(config.fov_deg)
    half_fov = 0.5 * fov_rad
    d_theta = fov_rad / max(1, config.n_rays)
    rel_angles = np.linspace(-half_fov, half_fov, config.n_rays, dtype=np.float32)
    world_angles = float(yaw) + rel_angles
    radii = np.arange(
        config.min_range_m,
        config.max_range_m + 1e-6,
        config.ray_step_m,
        dtype=np.float32,
    )  # shape (R,)
    # Exact polar area element dA(r) = r * d_theta * dr for every (ray, step)
    sector_area_grid = np.broadcast_to((radii * d_theta * config.ray_step_m)[None, :], (len(rel_angles), len(radii)))

    # Grid positions along rays: shape (N_rays, R)
    x0, y0 = float(pose_xy[0]), float(pose_xy[1])
    xs = x0 + np.cos(world_angles)[:, None] * radii[None, :]
    ys = y0 + np.sin(world_angles)[:, None] * radii[None, :]
    rr = np.rint(xs * ppm).astype(np.int32) + origin
    cc = origin - np.rint(ys * ppm).astype(np.int32)

    inside = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
    rr_c = np.clip(rr, 0, h - 1)
    cc_c = np.clip(cc, 0, w - 1)

    is_obs = occupied[rr_c, cc_c] & inside
    is_known = (explored[rr_c, cc_c] | occupied[rr_c, cc_c]) & inside
    is_unk = (~is_known) & inside

    if stop_at_unknown:
        blocker = (~inside) | is_obs | is_unk
    else:
        blocker = (~inside) | is_obs

    # Check clearance from robot origin up to min_range_m (cannot see through wall at < 0.5m)
    near_r = np.arange(0.05, config.min_range_m, 0.05, dtype=np.float32)
    if len(near_r) > 0:
        n_xs = x0 + np.cos(world_angles)[:, None] * near_r[None, :]
        n_ys = y0 + np.sin(world_angles)[:, None] * near_r[None, :]
        n_rr = np.rint(n_xs * ppm).astype(np.int32) + origin
        n_cc = origin - np.rint(n_ys * ppm).astype(np.int32)
        n_in = (n_rr >= 0) & (n_rr < h) & (n_cc >= 0) & (n_cc < w)
        n_rrc = np.clip(n_rr, 0, h - 1)
        n_ccc = np.clip(n_cc, 0, w - 1)
        ray_blocked_near = np.any((~n_in) | (occupied[n_rrc, n_ccc] & n_in), axis=1)
    else:
        ray_blocked_near = np.zeros(len(rel_angles), dtype=bool)

    clear_upto = np.logical_and.accumulate(~blocker, axis=1)
    prefix_clear = np.ones_like(clear_upto, dtype=bool)
    prefix_clear[:, 1:] = clear_upto[:, :-1]
    prefix_clear &= ~ray_blocked_near[:, None]

    vis_known_mask = prefix_clear & inside & (is_known if stop_at_unknown else True)
    vis_unk_mask = prefix_clear & is_unk if stop_at_unknown else np.zeros_like(inside, dtype=bool)

    pd_grid = detection_probability_curve(
        np.broadcast_to(radii[None, :], rr.shape),
        np.broadcast_to(rel_angles[:, None], rr.shape),
        config,
        geom_binary=geom_binary,
    )

    # Aggregate unique known cells: max P_D and summed polar area (exact physical integral!)
    if np.any(vis_known_mask):
        k_flat = (rr_c[vis_known_mask].astype(np.int64) * w + cc_c[vis_known_mask].astype(np.int64))
        k_pd = pd_grid[vis_known_mask]
        k_area = sector_area_grid[vis_known_mask]
        order = np.argsort(k_flat, kind="stable")
        k_flat_s = k_flat[order]
        k_pd_s = k_pd[order]
        k_area_s = k_area[order]
        uniq_k, starts = np.unique(k_flat_s, return_index=True)
        uniq_k_pd = np.maximum.reduceat(k_pd_s, starts)
        uniq_k_area = np.add.reduceat(k_area_s, starts)
    else:
        uniq_k = np.zeros(0, dtype=np.int64)
        uniq_k_pd = np.zeros(0, dtype=np.float32)
        uniq_k_area = np.zeros(0, dtype=np.float32)

    # Unknown boundary rays: integrate polar area of unexplored wedge behind boundary (up to unknown_lookahead_m)
    if np.any(vis_unk_mask):
        u_r_idx, u_k_idx = np.nonzero(vis_unk_mask)
        u_flat = rr_c[u_r_idx, u_k_idx].astype(np.int64) * w + cc_c[u_r_idx, u_k_idx].astype(np.int64)
        prev_k = np.maximum(0, u_k_idx - 1)
        u_prev_flat = rr_c[u_r_idx, prev_k].astype(np.int64) * w + cc_c[u_r_idx, prev_k].astype(np.int64)
        r_start = radii[u_k_idx]
        r_end = np.minimum(config.max_range_m, r_start + config.unknown_lookahead_m)
        r_mid = 0.5 * (r_start + r_end)
        u_area = 0.5 * (r_end * r_end - r_start * r_start) * d_theta
        u_pd = detection_probability_curve(r_mid, rel_angles[u_r_idx], config, geom_binary=geom_binary)
        order = np.argsort(u_flat, kind="stable")
        uniq_u, starts = np.unique(u_flat[order], return_index=True)
        uniq_u_pd = np.maximum.reduceat(u_pd[order], starts)
        uniq_u_area = np.add.reduceat(u_area[order], starts)
        uniq_u_prev = u_prev_flat[order][starts]
    else:
        uniq_u = np.zeros(0, dtype=np.int64)
        uniq_u_pd = np.zeros(0, dtype=np.float32)
        uniq_u_area = np.zeros(0, dtype=np.float32)
        uniq_u_prev = np.zeros(0, dtype=np.int64)

    return uniq_k, uniq_k_pd, uniq_k_area, uniq_u, uniq_u_pd, uniq_u_area, uniq_u_prev


# Compact discrete local re-observation action primitives (<= 6 actions)
LOCAL_ACTION_PLANS: List[List[int]] = [
    [TURN_LEFT],
    [TURN_RIGHT],
    [TURN_LEFT, TURN_LEFT],
    [TURN_RIGHT, TURN_RIGHT],
    [TURN_LEFT, TURN_LEFT, TURN_LEFT],
    [TURN_RIGHT, TURN_RIGHT, TURN_RIGHT],
    [TURN_LEFT, TURN_LEFT, TURN_LEFT, TURN_LEFT],
    [TURN_RIGHT, TURN_RIGHT, TURN_RIGHT, TURN_RIGHT],
    [MOVE_FORWARD, MOVE_FORWARD],
    [MOVE_FORWARD, MOVE_FORWARD, TURN_LEFT],
    [MOVE_FORWARD, MOVE_FORWARD, TURN_RIGHT],
    [MOVE_FORWARD, MOVE_FORWARD, TURN_LEFT, TURN_LEFT],
    [MOVE_FORWARD, MOVE_FORWARD, TURN_RIGHT, TURN_RIGHT],
    [MOVE_FORWARD, MOVE_FORWARD, MOVE_FORWARD, MOVE_FORWARD],
    [MOVE_FORWARD, MOVE_FORWARD, MOVE_FORWARD, MOVE_FORWARD, TURN_LEFT, TURN_LEFT],
    [MOVE_FORWARD, MOVE_FORWARD, MOVE_FORWARD, MOVE_FORWARD, TURN_RIGHT, TURN_RIGHT],
    [TURN_LEFT, TURN_LEFT, MOVE_FORWARD, MOVE_FORWARD],
    [TURN_RIGHT, TURN_RIGHT, MOVE_FORWARD, MOVE_FORWARD],
    [TURN_LEFT, MOVE_FORWARD, MOVE_FORWARD, MOVE_FORWARD],
    [TURN_RIGHT, MOVE_FORWARD, MOVE_FORWARD, MOVE_FORWARD],
    [TURN_LEFT, TURN_LEFT, MOVE_FORWARD, MOVE_FORWARD, MOVE_FORWARD, MOVE_FORWARD],
    [TURN_RIGHT, TURN_RIGHT, MOVE_FORWARD, MOVE_FORWARD, MOVE_FORWARD, MOVE_FORWARD],
]


class SemanticDetNBVPlanner:
    """Stateful per-episode Semantic & Detection-Aware NBV planner."""

    def __init__(self, config: NBVConfig, map_size: int = 1000, ppm: float = 20.0):
        self.config = config
        self.size = int(map_size)
        self.ppm = float(ppm)
        self.origin = self.size // 2
        self.cell_area = 1.0 / (self.ppm * self.ppm)
        self.astar_cfg = AStarLookaheadConfig(
            robot_radius_m=config.robot_radius_m,
            forward_step=config.forward_step_m,
            turn_angle_deg=config.turn_angle_deg,
        )
        self.astar_nav = AStarLookaheadNavigator(self.astar_cfg)
        self.reset()

    def reset(self) -> None:
        self.p_rem = np.ones((self.size, self.size), dtype=np.float32)
        self.astar_nav.reset()
        self.local_queue: deque = deque()
        self.local_cooldown_until: int = -1
        self.active_global_goal: Optional[np.ndarray] = None
        self.active_global_approach: Optional[np.ndarray] = None
        self.active_global_yaw: Optional[float] = None
        self.active_global_start_step: int = -1
        self.active_global_start_xy: Optional[np.ndarray] = None
        self.suppressed_goals: List[Tuple[np.ndarray, int]] = []  # (xy, expire_step)
        self.visited_local_poses: List[Tuple[np.ndarray, float, int]] = []
        self.reobs_trigger_count: int = 0
        self.reobs_steps_executed: int = 0
        self.persistence_breaks: int = 0
        self.stall_breaks: int = 0
        self.last_decision: Dict[str, Any] = {}

    def _ensure_shape(self, obstacle_map: Any) -> None:
        h, w = obstacle_map._map.shape
        if h != self.size or w != self.size:
            self.size = int(h)
            self.origin = self.size // 2
            self.ppm = float(getattr(obstacle_map, "pixels_per_meter", 20.0))
            self.cell_area = 1.0 / (self.ppm * self.ppm)
            self.p_rem = np.ones((self.size, self.size), dtype=np.float32)

    def update_from_observation(
        self,
        robot_xy: Sequence[float],
        heading: float,
        obstacle_map: Any,
        target_detected: bool,
        step: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Bayesian negative update on P_rem when current frame has NO target detection."""
        self._ensure_shape(obstacle_map)
        if target_detected:
            return {"updated": False, "reason": "target_detected", "cells": 0}

        occupied = obstacle_map._map.astype(bool)
        explored = obstacle_map.explored_area.astype(bool)
        k_flat, k_pd, _, _, _, _, _ = raycast_fov_cells(
            robot_xy,
            float(heading),
            occupied,
            explored,
            self.ppm,
            self.origin,
            self.config,
            stop_at_unknown=False,
            geom_binary=self.config.is_geom_only,
        )
        if len(k_flat) == 0:
            return {"updated": False, "reason": "no_visible_cells", "cells": 0}

        p_flat = self.p_rem.ravel()
        before_sum = float(p_flat[k_flat].sum())
        p_flat[k_flat] = np.clip(p_flat[k_flat] * (1.0 - k_pd), 0.0, 1.0)
        after_sum = float(p_flat[k_flat].sum())
        return {
            "updated": True,
            "cells": int(len(k_flat)),
            "delta_mass": round((before_sum - after_sum) * self.cell_area, 5),
        }

    def _semantic_grid(self, value_map: Any) -> Optional[np.ndarray]:
        if self.config.is_geom_only or value_map is None:
            return None
        vm = getattr(value_map, "_value_map", None)
        if vm is None:
            return None
        if vm.ndim == 3:
            return vm[..., 0]
        return vm

    def _effective_lambda(self, v_grid: Optional[np.ndarray]) -> float:
        if self.config.is_geom_only:
            # In geom_nbv V(x)=1.0 (~4-5x higher than BLIP-2 cosine ~0.20) and P_D=1.0 (~1.4x higher)
            return float(self.config.lambda_cost) * 5.0
        return float(self.config.lambda_cost)

    def score_candidate(
        self,
        cand: NBVCandidate,
        occupied: np.ndarray,
        explored: np.ndarray,
        v_grid: Optional[np.ndarray],
    ) -> NBVCandidate:
        """Compute G(v) = sum_{x in FOV(v)} V(x) * P_rem(x) * P_D(x | v) * dA - lambda * C(v)."""
        k_flat, k_pd, k_area, u_flat, u_pd, u_area, u_prev = raycast_fov_cells(
            cand.pose_xy,
            cand.yaw,
            occupied,
            explored,
            self.ppm,
            self.origin,
            self.config,
            stop_at_unknown=True,
            geom_binary=self.config.is_geom_only,
        )
        p_flat = self.p_rem.ravel()

        # Known visible region gain (exact polar area integral in semantic-m^2)
        if len(k_flat) > 0:
            if self.config.is_geom_only or v_grid is None:
                v_k = np.ones(len(k_flat), dtype=np.float32)
            else:
                v_k = v_grid.ravel()[k_flat].astype(np.float32)
                v_k = np.where(v_k > 1e-6, v_k, self.config.default_v_prior * 0.5)
            known_gain = float(np.sum(v_k * p_flat[k_flat] * k_pd * k_area))
        else:
            known_gain = 0.0

        # Unknown boundary rays (doorways into unexplored space, P_rem = 1.0)
        if len(u_flat) > 0:
            if self.config.is_geom_only or v_grid is None:
                v_u = np.ones(len(u_flat), dtype=np.float32)
            else:
                v_adj = v_grid.ravel()[u_prev].astype(np.float32)
                pos = v_grid[v_grid > 0]
                v_prior = float(np.median(pos)) if pos.size > 20 else self.config.default_v_prior
                v_u = np.where(v_adj > 1e-6, v_adj, v_prior)
            unk_gain = float(np.sum(v_u * u_pd * u_area))
        else:
            unk_gain = 0.0

        total_gain = known_gain + unk_gain
        lam = self._effective_lambda(v_grid)
        cand.gain = float(total_gain)
        cand.score = float(total_gain - lam * cand.cost_m)
        cand.visible_known_cells = int(len(k_flat))
        cand.visible_unknown_cells = int(len(u_flat))
        return cand

    def _snap_discrete_yaw(self, target_yaw: float, current_yaw: float) -> float:
        step_rad = math.radians(self.config.turn_angle_deg)
        delta = (target_yaw - current_yaw + math.pi) % (2.0 * math.pi) - math.pi
        k = int(round(delta / step_rad))
        return float((current_yaw + k * step_rad + math.pi) % (2.0 * math.pi) - math.pi)

    def _is_suppressed(self, xy: np.ndarray, step: int) -> bool:
        self.suppressed_goals = [(g, exp) for g, exp in self.suppressed_goals if exp > step]
        for g, _ in self.suppressed_goals:
            if float(np.linalg.norm(xy - g)) <= self.config.suppress_radius_m:
                return True
        return False

    def _has_local_opportunity(
        self,
        robot_xy: np.ndarray,
        explored: np.ndarray,
        occupied: np.ndarray,
        v_grid: Optional[np.ndarray],
    ) -> bool:
        """Check whether a high-semantic, under-searched patch exists within local_radius_m."""
        r_px = int(math.ceil(self.config.local_radius_m * self.ppm))
        ri = int(round(robot_xy[0] * self.ppm)) + self.origin
        cj = self.origin - int(round(robot_xy[1] * self.ppm))
        r0, r1 = max(0, ri - r_px), min(self.size, ri + r_px + 1)
        c0, c1 = max(0, cj - r_px), min(self.size, cj + r_px + 1)
        if r1 <= r0 or c1 <= c0:
            return False
        known_patch = explored[r0:r1, c0:c1] | occupied[r0:r1, c0:c1]
        if not np.any(known_patch):
            return False
        p_patch = self.p_rem[r0:r1, c0:c1]
        if self.config.is_geom_only or v_grid is None:
            # Pure geometric: check if there are unobserved cells (p_rem > 0.5) nearby
            return bool(np.sum(known_patch & (p_patch > 0.5)) >= 15)
        v_patch = v_grid[r0:r1, c0:c1]
        pot = v_patch * p_patch
        return bool(np.sum(known_patch & (pot >= self.config.local_trigger_thresh)) >= 12)

    def _generate_local_candidates(
        self,
        robot_xy: np.ndarray,
        heading: float,
        safe_grid: SafeGrid,
        step: int,
    ) -> List[NBVCandidate]:
        """Roll out discrete action sequences (<=6 steps) on SafeGrid for exact terminal poses."""
        step_rad = math.radians(self.config.turn_angle_deg)
        fwd = self.config.forward_step_m
        self.visited_local_poses = [
            (p, y, s) for (p, y, s) in self.visited_local_poses if (step - s) < 40
        ]

        cands: List[NBVCandidate] = []
        seen_terminals = set()
        for plan in LOCAL_ACTION_PLANS:
            if len(plan) > self.config.local_max_actions:
                continue
            x, y, th = float(robot_xy[0]), float(robot_xy[1]), float(heading)
            valid = True
            n_fwd = 0
            n_turn = 0
            for act in plan:
                if act == TURN_LEFT:
                    th = (th + step_rad + math.pi) % (2.0 * math.pi) - math.pi
                    n_turn += 1
                elif act == TURN_RIGHT:
                    th = (th - step_rad + math.pi) % (2.0 * math.pi) - math.pi
                    n_turn += 1
                elif act == MOVE_FORWARD:
                    nx = x + fwd * math.cos(th)
                    ny = y + fwd * math.sin(th)
                    if not segment_clear_xy((x, y), (nx, ny), safe_grid):
                        valid = False
                        break
                    x, y = nx, ny
                    n_fwd += 1
            if not valid:
                continue
            term_xy = np.array([x, y], dtype=float)
            # Skip already recently inspected local poses
            too_recent = False
            for vp, vy, _ in self.visited_local_poses:
                d_ang = abs(((th - vy + math.pi) % (2.0 * math.pi)) - math.pi)
                if float(np.linalg.norm(term_xy - vp)) < 0.35 and d_ang < math.radians(25.0):
                    too_recent = True
                    break
            if too_recent:
                continue
            key = (int(round(x * 10)), int(round(y * 10)), int(round(math.degrees(th) / 15.0)))
            if key in seen_terminals:
                continue
            seen_terminals.add(key)
            cost_m = n_fwd * fwd + n_turn * self.config.local_turn_cost_m
            cands.append(
                NBVCandidate(
                    kind="local_reobs",
                    pose_xy=term_xy,
                    yaw=th,
                    goal_xy=term_xy.copy(),
                    cost_m=cost_m,
                    actions=list(plan),
                )
            )
        return cands

    def _generate_global_candidates(
        self,
        robot_xy: np.ndarray,
        heading: float,
        frontiers: np.ndarray,
        safe_grid: SafeGrid,
        labels: np.ndarray,
        step: int,
    ) -> List[NBVCandidate]:
        """Generate reachable discrete-heading viewpoints for each VLFM frontier."""
        cands: List[NBVCandidate] = []
        frontiers = np.asarray(frontiers, dtype=float).reshape(-1, 2)
        if len(frontiers) == 0:
            return cands

        # Pre-check if all frontiers are suppressed -> allow all if so
        non_supp = [f for f in frontiers if not self._is_suppressed(f, step)]
        active_frontiers = non_supp if non_supp else list(frontiers)

        step_rad = math.radians(self.config.turn_angle_deg)
        for f_xy in active_frontiers:
            plan = plan_path(robot_xy, f_xy, safe_grid, self.astar_cfg, labels=labels)
            if not plan.reachable or plan.approach_xy is None:
                continue
            app_xy = np.asarray(plan.approach_xy, dtype=float)
            # Heading pointing from approach point into the frontier/unknown region
            vec = f_xy - app_xy
            if float(np.linalg.norm(vec)) < 0.15:
                vec = f_xy - robot_xy
            base_yaw = math.atan2(float(vec[1]), float(vec[0])) if float(np.linalg.norm(vec)) > 1e-4 else heading
            disc_yaw = self._snap_discrete_yaw(base_yaw, heading)

            # Evaluate 2 discrete headings (direct + slight offset) and keep best
            yaws = [disc_yaw]
            if float(np.linalg.norm(f_xy - robot_xy)) < 4.0:
                yaws.append(float((disc_yaw + step_rad + math.pi) % (2.0 * math.pi) - math.pi))
                yaws.append(float((disc_yaw - step_rad + math.pi) % (2.0 * math.pi) - math.pi))
            for yw in yaws:
                cands.append(
                    NBVCandidate(
                        kind="global_frontier",
                        pose_xy=app_xy,
                        yaw=yw,
                        goal_xy=f_xy.copy(),
                        cost_m=max(0.1, float(plan.length)),
                    )
                )
        return cands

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
        """Unified NBV selection & dual-mode action dispatch.

        Returns:
          (exec_mode, direct_action_int_or_None, global_goal_xy_or_None, telemetry_dict)
          - exec_mode == "local_reobs": direct_action_int is returned (execute directly)
          - exec_mode == "global_pointnav": global_goal_xy is passed to original PointNav
          - exec_mode == "global_astar": direct_action_int is computed via AStarLookahead
          - exec_mode == "stop": no frontiers left
        """
        self._ensure_shape(obstacle_map)
        robot_xy_arr = np.asarray(robot_xy, dtype=float).reshape(2)
        heading_f = float(heading)
        occupied = obstacle_map._map.astype(bool)
        explored = obstacle_map.explored_area.astype(bool)
        v_grid = self._semantic_grid(value_map)

        safe_grid = build_safe_grid(obstacle_map, self.astar_cfg)

        # 1. Continue executing an active Local Re-observation micro-plan (<= 6 steps)
        if len(self.local_queue) > 0:
            next_act = int(self.local_queue.popleft())
            # Safety verify forward step before executing
            if next_act == MOVE_FORWARD:
                nx = robot_xy_arr[0] + self.config.forward_step_m * math.cos(heading_f)
                ny = robot_xy_arr[1] + self.config.forward_step_m * math.sin(heading_f)
                if not segment_clear_xy(robot_xy_arr, (nx, ny), safe_grid):
                    # Abort local micro-plan safely and fall through to normal selection
                    self.local_queue.clear()
                    self.local_cooldown_until = step + self.config.local_cooldown_steps
                else:
                    self.reobs_steps_executed += 1
                    info = {
                        "step": step,
                        "mode": self.config.exploration_mode,
                        "decision": "local_reobs_continue",
                        "action": next_act,
                        "queue_remaining": len(self.local_queue),
                    }
                    self.last_decision = info
                    return "local_reobs", next_act, None, info
            else:
                self.reobs_steps_executed += 1
                info = {
                    "step": step,
                    "mode": self.config.exploration_mode,
                    "decision": "local_reobs_continue",
                    "action": next_act,
                    "queue_remaining": len(self.local_queue),
                }
                self.last_decision = info
                return "local_reobs", next_act, None, info

        # 2. Check stall on active global frontier
        stalled = False
        if self.active_global_goal is not None and self.active_global_start_xy is not None:
            elapsed = step - self.active_global_start_step
            disp = float(np.linalg.norm(robot_xy_arr - self.active_global_start_xy))
            if elapsed >= self.config.max_hold_steps_without_progress and disp < self.config.stall_net_disp_m:
                stalled = True
                self.stall_breaks += 1
                self.suppressed_goals.append(
                    (self.active_global_goal.copy(), step + self.config.suppress_cooldown_steps)
                )
                self.active_global_goal = None
                self.active_global_approach = None
                self.active_global_yaw = None

        # 3. Build unified candidate pool V_t = Global Frontiers U Local Re-obs
        labels = _connected_labels(safe_grid)
        global_cands = self._generate_global_candidates(
            robot_xy_arr, heading_f, frontiers, safe_grid, labels, step
        )
        local_cands: List[NBVCandidate] = []
        if step >= self.local_cooldown_until and self._has_local_opportunity(
            robot_xy_arr, explored, occupied, v_grid
        ):
            local_cands = self._generate_local_candidates(robot_xy_arr, heading_f, safe_grid, step)

        # Score all candidates with unified G(v)
        for c in global_cands:
            self.score_candidate(c, occupied, explored, v_grid)
        for c in local_cands:
            self.score_candidate(c, occupied, explored, v_grid)

        best_global = max(global_cands, key=lambda c: c.score) if global_cands else None
        best_local = max(local_cands, key=lambda c: c.score) if local_cands else None

        # Evaluate currently tracked global frontier (if still present & reachable)
        curr_cand: Optional[NBVCandidate] = None
        if self.active_global_goal is not None and global_cands:
            near = [
                c for c in global_cands
                if float(np.linalg.norm(c.goal_xy - self.active_global_goal)) <= 0.75
            ]
            if near:
                curr_cand = max(near, key=lambda c: c.score)

        # 4. Persistence-breaking unified selection
        chosen: Optional[NBVCandidate] = None
        broke_persistence = False
        reason = "best_overall"

        # Scale thresholds consistently for geom_nbv (where V=1.0, ~5x higher than BLIP-2 cosine ~0.20)
        scale = 5.0 if self.config.is_geom_only else 1.0
        min_hold_g = self.config.min_hold_gain * scale
        local_min_g = self.config.local_min_gain * scale
        local_sw_m = self.config.local_switch_margin * scale
        global_sw_m = self.config.global_switch_margin * scale

        if curr_cand is not None and curr_cand.gain >= min_hold_g:
            # Check if a high-gain Local Re-observation candidate warrants interrupting
            if (
                best_local is not None
                and best_local.gain >= local_min_g
                and best_local.score > curr_cand.score + local_sw_m
            ):
                chosen = best_local
                broke_persistence = True
                reason = "interrupt_for_local_reobs"
            # Or if another global frontier clearly outperforms the current one
            elif (
                best_global is not None
                and float(np.linalg.norm(best_global.goal_xy - curr_cand.goal_xy)) > 0.75
                and best_global.score > curr_cand.score + global_sw_m
            ):
                chosen = best_global
                broke_persistence = True
                reason = "switch_higher_nbv_global"
            else:
                chosen = curr_cand
                reason = "hold_active_nbv_global"
        else:
            if curr_cand is not None:
                broke_persistence = True
                reason = "drop_low_gain_global"
            # Pick best between local re-obs (if above min gain) and global frontiers
            eligible = []
            if best_global is not None:
                eligible.append(best_global)
            if best_local is not None and best_local.gain >= local_min_g:
                eligible.append(best_local)
            if eligible:
                chosen = max(eligible, key=lambda c: c.score)

        if broke_persistence:
            self.persistence_breaks += 1

        # 5. Dispatch execution
        if chosen is not None and chosen.kind == "local_reobs" and len(chosen.actions) > 0:
            self.reobs_trigger_count += 1
            self.local_cooldown_until = step + len(chosen.actions) + self.config.local_cooldown_steps
            self.visited_local_poses.append((chosen.pose_xy.copy(), chosen.yaw, step))
            self.local_queue = deque(chosen.actions)
            first_act = int(self.local_queue.popleft())
            self.reobs_steps_executed += 1
            info = {
                "step": step,
                "mode": self.config.exploration_mode,
                "decision": "local_reobs_start",
                "reason": reason,
                "n_global_cands": len(global_cands),
                "n_local_cands": len(local_cands),
                "chosen_score": round(chosen.score, 5),
                "chosen_gain": round(chosen.gain, 5),
                "chosen_cost_m": round(chosen.cost_m, 3),
                "plan_len": len(chosen.actions),
                "action": first_act,
            }
            self.last_decision = info
            return "local_reobs", first_act, None, info

        # Global frontier target (fallback to closest raw frontier if A* found none reachable)
        if chosen is not None:
            goal_xy = chosen.goal_xy.copy()
            app_xy = chosen.pose_xy.copy()
            if (
                self.active_global_goal is None
                or float(np.linalg.norm(goal_xy - self.active_global_goal)) > 0.75
            ):
                self.active_global_goal = goal_xy.copy()
                self.active_global_approach = app_xy.copy()
                self.active_global_yaw = chosen.yaw
                self.active_global_start_step = step
                self.active_global_start_xy = robot_xy_arr.copy()
            else:
                self.active_global_goal = goal_xy.copy()
                self.active_global_approach = app_xy.copy()
        elif len(frontiers) > 0:
            # Fallback if safe_grid disconnected from all frontiers
            f_arr = np.asarray(frontiers, dtype=float).reshape(-1, 2)
            dists = np.linalg.norm(f_arr - robot_xy_arr[None, :], axis=1)
            goal_xy = f_arr[int(np.argmin(dists))].copy()
            reason = "fallback_closest_frontier"
        else:
            info = {"step": step, "mode": self.config.exploration_mode, "decision": "no_frontiers_stop"}
            self.last_decision = info
            return "stop", STOP, None, info

        info = {
            "step": step,
            "mode": self.config.exploration_mode,
            "decision": "global_frontier",
            "reason": reason,
            "stalled_prev": stalled,
            "n_global_cands": len(global_cands),
            "n_local_cands": len(local_cands),
            "chosen_goal_xy": [round(float(goal_xy[0]), 4), round(float(goal_xy[1]), 4)],
            "chosen_score": round(chosen.score, 5) if chosen is not None else None,
            "chosen_gain": round(chosen.gain, 5) if chosen is not None else None,
            "chosen_cost_m": round(chosen.cost_m, 3) if chosen is not None else None,
        }
        self.last_decision = info

        if self.config.global_nav_backend == "astar_lookahead":
            res = self.astar_nav.act(
                robot_xy_arr, heading_f, goal_xy, obstacle_map, step=step, stop=False, allow_fallback=True
            )
            return "global_astar", int(res.action), goal_xy, info

        return "global_pointnav", None, goal_xy, info

    def summary_stats(self) -> Dict[str, Any]:
        return {
            "exploration_mode": self.config.exploration_mode,
            "global_nav_backend": self.config.global_nav_backend,
            "reobs_trigger_count": int(self.reobs_trigger_count),
            "reobs_steps_executed": int(self.reobs_steps_executed),
            "persistence_breaks": int(self.persistence_breaks),
            "stall_breaks": int(self.stall_breaks),
            "p_rem_mean_explored": None,
        }
