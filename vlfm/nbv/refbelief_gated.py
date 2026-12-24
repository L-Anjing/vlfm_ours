"""Multiplicative Uncertainty-Gated Semantic NBV (M-G2m, M-G4m, M-G5m).

Replaces additive semantic scoring with implicit anti-reobservation gating:

    J_gated(w) = sum_{q in O_t(w)} kappa_w(q) * (alpha_0 + alpha_1 * V_sem(q)) * U_sp(q) * dA
                 - lambda_cost * c_t(w)

Modes:
  - "sem_nbv_gated"            (M-G2m): frontier probes + J_gated + 2D A* cost;
                                        hist waypoints fallback-only; no local re-obs.
  - "sem_nbv_gated_reobs"      (M-G4m): M-G2m + bounded <=6-step align_heading local re-obs
                                        weighted by (alpha_0 + alpha_1 * V_sem) * U_sp.
  - "sem_nbv_gated_reobs_hist" (M-G5m): M-G4m + Appendix A.4 historical waypoints active
                                        during normal exploration (with align_heading on arrival).

Strictly isolated from existing modes (vlfm, geo_nbv, sem_nbv, geo_nbv_reobs, sem_nbv_reobs).
"""
from collections import deque
from dataclasses import asdict, dataclass
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from vlfm.navigation.astar_lookahead import (
    _connected_labels,
    _wrap_angle,
    build_safe_grid,
)
from vlfm.nbv.refbelief_lite import (
    RefBeliefLiteConfig,
    RefBeliefLitePlanner,
    SensorFOVParams,
    ViewpointCandidate,
    generate_frontier_probes,
    multi_target_astar_costs_m,
    snap_yaw_discrete,
)

GATED_MODES = (
    "sem_nbv_gated",
    "sem_nbv_gated_reobs",
    "sem_nbv_gated_reobs_hist",
)


@dataclass(frozen=True)
class GatedNBVConfig(RefBeliefLiteConfig):
    exploration_mode: str = "sem_nbv_gated"
    # Multiplicative weights: E[alpha_0 + alpha_1 * V_sem] ~ 1.0 matching M-G1 unit scale
    # On HM3D ValueMap, E[V_sem | visible] ~ 0.133 -> 0.50 + 3.75 * 0.133 = 1.00
    alpha_0: float = 0.50
    alpha_1: float = 3.75
    lambda_cost: float = 0.04

    # Local re-observation thresholds in gated gain units (comparable to M-G1/M-G4c)
    local_gated_min_gain: float = 0.28
    local_gated_min_sem_contrib: float = 0.05

    def __post_init__(self) -> None:
        if self.exploration_mode not in GATED_MODES:
            raise ValueError(f"Unsupported gated exploration_mode: {self.exploration_mode}")
        if self.global_nav_backend not in ("pointnav", "astar_lookahead"):
            raise ValueError(f"Unsupported global_nav_backend: {self.global_nav_backend}")
        if self.local_max_actions > 6 or self.local_max_actions < 1:
            raise ValueError("local_max_actions must be in [1, 6]")

    @classmethod
    def from_env(cls) -> "GatedNBVConfig":
        mode = os.environ.get("VLFM_EXPLORATION_MODE", "sem_nbv_gated").strip().lower()
        global_nav = os.environ.get("VLFM_NBV_GLOBAL_NAV", "pointnav").strip().lower()
        kwargs: Dict[str, Any] = dict(exploration_mode=mode, global_nav_backend=global_nav)
        if os.environ.get("VLFM_GATED_ALPHA_0"):
            kwargs["alpha_0"] = float(os.environ["VLFM_GATED_ALPHA_0"])
        if os.environ.get("VLFM_GATED_ALPHA_1"):
            kwargs["alpha_1"] = float(os.environ["VLFM_GATED_ALPHA_1"])
        if os.environ.get("VLFM_REF_LAMBDA_COST"):
            kwargs["lambda_cost"] = float(os.environ["VLFM_REF_LAMBDA_COST"])
        return cls(**kwargs)

    @property
    def enabled(self) -> bool:
        return True

    @property
    def use_semantics(self) -> bool:
        return True

    @property
    def use_historical_waypoints(self) -> bool:
        return True

    @property
    def hist_fallback_only(self) -> bool:
        # M-G2m & M-G4m: fallback-only; M-G5m: active during normal exploration
        return self.exploration_mode in ("sem_nbv_gated", "sem_nbv_gated_reobs")

    @property
    def use_local_reobs(self) -> bool:
        return self.exploration_mode in ("sem_nbv_gated_reobs", "sem_nbv_gated_reobs_hist")

    @property
    def local_reobs_geom_only(self) -> bool:
        return False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def evaluate_viewpoint_gated_raycast(
    pose_xy: Sequence[float],
    yaw: float,
    occupied: np.ndarray,
    explored: np.ndarray,
    u_sp: np.ndarray,
    val_2d: Optional[np.ndarray],
    ppm: float,
    origin: int,
    config: GatedNBVConfig,
    sensor_params: Optional[SensorFOVParams] = None,
) -> Tuple[float, float, float, int, int]:
    """2D raycast computing multiplicative uncertainty-gated gain J_gated_gain(w).

    Ray terminates at (and includes) the first occupied or unknown cell.
    For every reached cell q in O_t(w) with r in [min_range, max_range]:
        gain += kappa_w(q) * (alpha_0 + alpha_1 * V_sem(q)) * U_sp(q) * dA
    When U_sp(q) == 0 (cleared or post-discovery suppressed), total contribution is 0.0.

    Returns ``(gated_gain, sem_contrib, unc_base, n_known_cells, n_unknown_hits)``.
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
    a0 = float(config.alpha_0)
    a1 = float(config.alpha_1)
    w_unk = float(config.unknown_boundary_weight)

    seen_known: Dict[int, float] = {}
    seen_unk: Dict[int, Tuple[float, float]] = {}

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
                # First occupied cell stops the ray (included in O_t only if uncleared & within range)
                break
            if not explored[gi, gj]:
                if r_m >= sp.min_range_m:
                    flat = gi * size + gj
                    prev = seen_unk.get(flat)
                    if prev is None or r_m < prev[0]:
                        seen_unk[flat] = (r_m, last_v)
                break
            if val_2d is not None:
                v_here = float(val_2d[gi, gj])
                if v_here > 0.0:
                    last_v = v_here
            if r_m >= sp.min_range_m:
                flat = gi * size + gj
                if flat not in seen_known or r_m < seen_known[flat]:
                    seen_known[flat] = r_m

    unc_base = 0.0
    sem_contrib = 0.0

    if seen_known:
        flats = np.fromiter(seen_known.keys(), dtype=np.int64, count=len(seen_known))
        dists = np.fromiter(seen_known.values(), dtype=np.float64, count=len(seen_known))
        gi = flats // size
        gj = flats % size
        kappa = np.exp(-dists * inv_ell)
        u_vals = np.clip(u_sp[gi, gj].astype(np.float64), 0.0, 1.0)
        unc_base += float(np.sum(kappa * u_vals) * cell_area)
        if val_2d is not None:
            v_vals = np.maximum(val_2d[gi, gj].astype(np.float64), 0.0)
            sem_contrib += float(np.sum(kappa * v_vals * u_vals) * cell_area)

    if seen_unk:
        flats_u = np.fromiter(seen_unk.keys(), dtype=np.int64, count=len(seen_unk))
        dists_u = np.array([v[0] for v in seen_unk.values()], dtype=np.float64)
        v_adj = np.maximum(np.array([v[1] for v in seen_unk.values()], dtype=np.float64), 0.0)
        gi_u = flats_u // size
        gj_u = flats_u % size
        # Respect post-discovery suppression even on boundary cells (u_sp == 0 inside 1.0m disk)
        u_vals_u = np.clip(u_sp[gi_u, gj_u].astype(np.float64), 0.0, 1.0)
        kappa_u = np.exp(-dists_u * inv_ell)
        unc_base += float(np.sum(kappa_u * u_vals_u) * w_unk * cell_area)
        if val_2d is not None:
            sem_contrib += float(np.sum(kappa_u * v_adj * u_vals_u) * w_unk * cell_area)

    gated_gain = a0 * unc_base + a1 * sem_contrib
    return float(gated_gain), float(sem_contrib), float(unc_base), len(seen_known), len(seen_unk)


class GatedRefBeliefPlanner(RefBeliefLitePlanner):
    """Multiplicative uncertainty-gated planner (M-G2m / M-G4m / M-G5m)."""

    def __init__(
        self,
        config: GatedNBVConfig,
        map_size: int = 1000,
        ppm: float = 20.0,
    ) -> None:
        super().__init__(config=config, map_size=map_size, ppm=ppm)
        self.config: GatedNBVConfig = config

    def reset(self) -> None:
        super().reset()
        self._comp_gated_gain: List[float] = []
        self._comp_a0_unc: List[float] = []
        self._comp_a1_sem: List[float] = []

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
        gated_gain, sem_contrib, unc_base, n_k, n_u = evaluate_viewpoint_gated_raycast(
            pose_xy, yaw, occupied, explored, u_sp, val_2d, ppm, origin, self.config
        )
        score = gated_gain - self.config.lambda_cost * cost_m
        # Store sem_contrib in j_tar slot and gated_gain in j_unc slot for uniform diagnostics
        return float(score), float(sem_contrib), float(gated_gain), n_k, n_u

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

        vlfm_top1, vlfm_persisted = self._shadow_vlfm_frontier(frs, value_map)

        # 0) Continue historical waypoint arrival align_heading if active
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
                        "decision": "hist_arrival_align",
                        "reason": "align_heading_on_arrival",
                        "action": int(turn_act),
                        "budget_remaining": int(self._hist_align_budget),
                    }
                    self.last_decision = info
                    return "local_reobs", int(turn_act), None, info
            self._hist_align_active = False

        # 0b) Arrival at ANY historical waypoint (M-G5m active OR M-G2m/M-G4m fallback) -> align_heading
        if (
            self._active_kind == "historical"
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
                    "decision": "hist_arrival_align",
                    "reason": "align_heading_on_arrival",
                    "action": int(turn_act),
                    "budget_remaining": int(self._hist_align_budget),
                }
                self.last_decision = info
                return "local_reobs", int(turn_act), None, info

        # 1) Continue active local re-observation if in progress (<= 6 actions)
        if self._local_active:
            res = self._step_local_reobs(rxy, h, safe_grid, step)
            if res is not None:
                act, info = res
                self.rank_diff_steps += 1
                self.effective_goal_change_steps += 1
                self.effective_change_on_rank_diff += 1
                self.last_decision = info
                return "local_reobs", act, None, info

        # 2) Connected-component reachability
        start_cell, _ = safe_grid.snap_start_cell(rxy, self._astar_cfg.snap_start_cells)
        if start_cell is None:
            start_cell = safe_grid.xy_to_cell(rxy)
        labels = _connected_labels(safe_grid)
        start_lbl = int(labels[start_cell]) if safe_grid.in_bounds(*start_cell) else 0
        reachable = (labels == start_lbl) if start_lbl > 0 else safe_grid.safe.copy()

        # 3) Score frontier probes
        raw_probes = generate_frontier_probes(
            frs, rxy, occupied, explored, safe_grid, reachable, self.config
        )
        probe_cells = [safe_grid.xy_to_cell(p_xy) for (p_xy, _, _, _) in raw_probes]
        costs_map = multi_target_astar_costs_m(safe_grid, start_cell, probe_cells)

        frontier_cands: List[ViewpointCandidate] = []
        for p_xy, yaw, f_xy, f_idx in raw_probes:
            if self._is_suppressed(f_xy, step) or self._is_near_discovered(f_xy):
                continue
            pcell = safe_grid.xy_to_cell(p_xy)
            c_m = costs_map.get(pcell)
            if c_m is None:
                continue
            gated_gain, sem_contrib, unc_base, n_k, n_u = evaluate_viewpoint_gated_raycast(
                p_xy, yaw, occupied, explored, u_sp, val_2d, ppm, origin, self.config
            )
            score = gated_gain - self.config.lambda_cost * c_m
            self._comp_gated_gain.append(gated_gain)
            self._comp_a0_unc.append(self.config.alpha_0 * unc_base)
            self._comp_a1_sem.append(self.config.alpha_1 * sem_contrib)
            self._comp_j_tar.append(sem_contrib)
            self._comp_w_j_tar.append(self.config.alpha_1 * sem_contrib)
            self._comp_w_j_unc.append(self.config.alpha_0 * unc_base)
            self._comp_cost.append(self.config.lambda_cost * c_m)
            self._comp_score.append(score)
            frontier_cands.append(
                ViewpointCandidate(
                    kind="frontier",
                    pose_xy=p_xy,
                    yaw=yaw,
                    goal_xy=f_xy,
                    cost_m=c_m,
                    j_tar=sem_contrib,
                    j_unc=gated_gain,
                    score=score,
                    n_known_cells=n_k,
                    n_unknown_hits=n_u,
                    frontier_idx=f_idx,
                )
            )

        # Historical waypoints: fallback-only in M-G2m/M-G4m; active in M-G5m (gated purely by U_sp!)
        global_cands: List[ViewpointCandidate] = list(frontier_cands)
        allow_hist_now = bool(self.historical_waypoints) and (
            not self.config.hist_fallback_only or len(frontier_cands) == 0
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
                        (self.config.alpha_0 + self.config.alpha_1 * np.maximum(val_2d[r0:r1, c0:c1], 0.0))
                        * u_sp[r0:r1, c0:c1]
                        * (explored[r0:r1, c0:c1] & ~occupied[r0:r1, c0:c1])
                    )
                    if patch_s.size > 0 and float(np.max(patch_s)) > 0.25:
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
                    gated_gain, sem_contrib, unc_base, n_k, n_u = evaluate_viewpoint_gated_raycast(
                        h_xy, h_yaw, occupied, explored, u_sp, val_2d, ppm, origin, self.config
                    )
                    score = gated_gain - self.config.lambda_cost * c_m
                    # No artificial blacklist: purely gated by U_sp -> cleared spots naturally score <= 0
                    global_cands.append(
                        ViewpointCandidate(
                            kind="historical",
                            pose_xy=h_xy.copy(),
                            yaw=float(h_yaw),
                            goal_xy=h_xy.copy(),
                            cost_m=c_m,
                            j_tar=sem_contrib,
                            j_unc=gated_gain,
                            score=score,
                            n_known_cells=n_k,
                            n_unknown_hits=n_u,
                        )
                    )

        global_cands.sort(key=lambda c: c.score, reverse=True)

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

        # 4) Local active re-observation (M-G4m / M-G5m) weighted by (alpha_0 + alpha_1 * V_sem) * U_sp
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
                # top_loc.j_unc stores gated_gain, top_loc.j_tar stores raw sem_contrib
                sem_weighted = self.config.alpha_1 * top_loc.j_tar
                if (
                    top_loc.j_unc >= self.config.local_gated_min_gain
                    and sem_weighted >= self.config.local_gated_min_sem_contrib
                    and top_loc.score >= self.config.local_rel_score_ratio * max(0.0, best_global.score)
                    and len(top_loc.actions) > 0
                ):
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
                info["gated_gain"] = round(best_local.j_unc, 4)
                info["sem_contrib"] = round(best_local.j_tar, 4)
                info["plan_len"] = len(best_local.actions)
                self.rank_diff_steps += 1
                self.effective_goal_change_steps += 1
                self.effective_change_on_rank_diff += 1
                self.last_decision = info
                return "local_reobs", act, None, info

        # 5) Persistence breaking & switching logic
        chosen = best_global
        reason = "best_overall"
        if self._active_goal_xy is not None:
            dist_to_active = float(
                np.linalg.norm(
                    rxy - (self._active_probe_xy if self._active_probe_xy is not None else self._active_goal_xy)
                )
            )
            stalled = (
                self._hold_start_xy is not None
                and (step - self._hold_start_step) >= self.config.max_hold_steps_without_progress
                and float(np.linalg.norm(rxy - self._hold_start_xy)) < self.config.stall_net_disp_m
            )
            if dist_to_active <= self.config.arrival_tol_m:
                self._suppress(self._active_goal_xy, step)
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
                matched_active: Optional[ViewpointCandidate] = None
                for c in global_cands:
                    if float(np.linalg.norm(c.goal_xy - self._active_goal_xy)) <= 1.0:
                        matched_active = c
                        break
                if matched_active is None:
                    self.persistence_breaks += 1
                    reason = "active_vanished_switch"
                else:
                    rem_gain = matched_active.j_unc  # gated_gain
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
            if (
                self._hold_start_xy is not None
                and float(np.linalg.norm(rxy - self._hold_start_xy)) >= self.config.stall_net_disp_m
            ):
                self._hold_start_xy = rxy.copy()
                self._hold_start_step = int(step)

        if chosen.kind == "historical":
            self.hist_waypoint_steps += 1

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
            "chosen_gated_gain": round(chosen.j_unc, 4),
            "chosen_sem_contrib": round(chosen.j_tar, 4),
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
            "gated_gain": _ms(self._comp_gated_gain),
            "a0_unc": _ms(self._comp_a0_unc),
            "a1_sem": _ms(self._comp_a1_sem),
            "weighted_cost": _ms(self._comp_cost),
            "total_score": _ms(self._comp_score),
            "alpha_0": float(self.config.alpha_0),
            "alpha_1": float(self.config.alpha_1),
            "lambda_cost": float(self.config.lambda_cost),
        }
