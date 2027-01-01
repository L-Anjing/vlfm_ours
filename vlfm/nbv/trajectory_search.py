"""Unified Trajectory-Based Active Search primitives (E0, E1, E2, E3, F2, F3).

Cohesive, reusable, side-effect-free functions operating on 2D BEV maps:
  - E0: ``evaluate_spatial_gain()`` — expected-area spatial marginal gain with
        bounded unknown-space visibility ``P_vis = exp(-d_unknown / ell_unknown)``
        (no empirical 10x boundary multiplier, unique cell accounting, read-only).
  - E1: ``predict_action_trajectory()`` & ``estimate_action_cost()`` — A* +
        lookahead discrete kinematic rollout counting forward, turn, and final
        heading alignment actions exactly once.
  - E2: ``evaluate_trajectory_gain()`` — trajectory-conditioned marginal spatial
        gain over a sequence of predicted poses with independent virtual memory
        (zero double-counting, bounded global prefix + non-overlapping terminal).
  - E3: ``construct_rejoin_trajectory()`` & ``evaluate_counterfactual_gain()`` —
        progress-aligned counterfactual comparison ``pi_alt`` vs ``pi_0`` to a
        shared physical-arc-length rejoin state ``s_rejoin``.
  - F2/F3: ``VirtualEvidenceMemory`` & ``evaluate_instance_gain()`` — quality-aware
        marginal verification gain ``max(0, Q_pred - max_i [Q_i * rho(v, v_i)])``
        with independent virtual hypothesis memory along predicted trajectories.
"""
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from vlfm.navigation.astar_lookahead import (
    MOVE_FORWARD,
    SafeGrid,
    TURN_LEFT,
    TURN_RIGHT,
    _wrap_angle,
    astar_grid_path,
    segment_clear_xy,
)
from vlfm.nbv.refbelief_lite import SensorFOVParams
from vlfm.nbv.target_visibility import predict_target_view_quality


@dataclass
class PredictedTrajectory:
    poses: List[Tuple[np.ndarray, float]]  # [(xy, yaw), ...] after each action
    actions: List[int]
    cost_actions: int
    feasible: bool = True
    rejoin_xy: Optional[np.ndarray] = None
    rejoin_yaw: float = 0.0


@dataclass
class CounterfactualResult:
    delta_j: float
    delta_gs: float
    delta_gv: float
    delta_cost: int
    gs_alt: float
    gs_ref: float
    gv_alt: float
    gv_ref: float
    cost_alt: int
    cost_ref: int
    feasible: bool
    rejoin_xy: Optional[np.ndarray] = None
    alt_traj: Optional[PredictedTrajectory] = None
    ref_traj: Optional[PredictedTrajectory] = None


def _align_turn_actions(
    cur_yaw: float,
    target_yaw: float,
    turn_angle_deg: float = 30.0,
    tol_deg: float = 20.0,
) -> Tuple[List[int], List[float]]:
    """Compute exact discrete turn actions & intermediate yaws to align heading."""
    step_rad = math.radians(turn_angle_deg)
    tol_rad = math.radians(tol_deg)
    acts: List[int] = []
    yaws: List[float] = []
    yaw = _wrap_angle(float(cur_yaw))
    tgt = _wrap_angle(float(target_yaw))
    for _ in range(7):
        err = _wrap_angle(tgt - yaw)
        if abs(err) <= tol_rad:
            break
        if err > 0.0:
            acts.append(int(TURN_LEFT))
            yaw = _wrap_angle(yaw + step_rad)
        else:
            acts.append(int(TURN_RIGHT))
            yaw = _wrap_angle(yaw - step_rad)
        yaws.append(yaw)
    return acts, yaws


def predict_action_trajectory(
    start_xy: Sequence[float],
    start_yaw: float,
    goal_xy: Sequence[float],
    safe_grid: SafeGrid,
    *,
    target_yaw: Optional[float] = None,
    forward_step_m: float = 0.25,
    turn_angle_deg: float = 30.0,
    turn_tol_deg: float = 20.0,
    lookahead_m: float = 0.65,
    arrival_tol_m: float = 0.35,
    max_actions: int = 80,
    astar_path_xy: Optional[Sequence[np.ndarray]] = None,
) -> PredictedTrajectory:
    """Predict discrete Habitat action sequence & poses along an A* route.

    Used strictly as a kinematic prediction model (never claimed to be an exact
    PointNav rollout). Counts every forward move, initial/intermediate turn, and
    optional final heading alignment action exactly once.
    """
    xy = np.asarray(start_xy, dtype=float).reshape(2).copy()
    yaw = _wrap_angle(float(start_yaw))
    gxy = np.asarray(goal_xy, dtype=float).reshape(2)

    if astar_path_xy is None:
        s_cell, _ = safe_grid.snap_start_cell(xy, 4)
        if s_cell is None:
            s_cell = safe_grid.xy_to_cell(xy)
        g_cell, _ = safe_grid.snap_start_cell(gxy, 4)
        if g_cell is None:
            g_cell = safe_grid.xy_to_cell(gxy)
        grid_path = astar_grid_path(safe_grid, s_cell, g_cell)
        if not grid_path:
            return PredictedTrajectory(poses=[], actions=[], cost_actions=0, feasible=False)
        ppm, origin = safe_grid.ppm, safe_grid.origin
        path_xy = [np.array([(ci - origin) / ppm, (origin - cj) / ppm], dtype=float) for ci, cj in grid_path]
    else:
        path_xy = [np.asarray(p, dtype=float).reshape(2) for p in astar_path_xy]
        if not path_xy:
            return PredictedTrajectory(poses=[], actions=[], cost_actions=0, feasible=False)

    actions: List[int] = []
    poses: List[Tuple[np.ndarray, float]] = []
    step_rad = math.radians(turn_angle_deg)
    tol_rad = math.radians(turn_tol_deg)

    # Follow lookahead waypoints along A* path
    wp_idx = 0
    while len(actions) < max_actions:
        if float(np.linalg.norm(gxy - xy)) <= arrival_tol_m:
            break
        # Advance waypoint index to lookahead_m ahead of current xy
        while wp_idx + 1 < len(path_xy) and float(np.linalg.norm(path_xy[wp_idx] - xy)) < lookahead_m:
            wp_idx += 1
        target_pt = path_xy[wp_idx] if wp_idx < len(path_xy) else gxy
        if float(np.linalg.norm(target_pt - xy)) < 1e-4:
            if wp_idx + 1 < len(path_xy):
                wp_idx += 1
                target_pt = path_xy[wp_idx]
            else:
                break
        des_yaw = math.atan2(target_pt[1] - xy[1], target_pt[0] - xy[0])
        err = _wrap_angle(des_yaw - yaw)
        if abs(err) > tol_rad:
            if err > 0.0:
                act = int(TURN_LEFT)
                yaw = _wrap_angle(yaw + step_rad)
            else:
                act = int(TURN_RIGHT)
                yaw = _wrap_angle(yaw - step_rad)
            actions.append(act)
            poses.append((xy.copy(), yaw))
        else:
            nxt_xy = xy + forward_step_m * np.array([math.cos(yaw), math.sin(yaw)], dtype=float)
            if safe_grid.is_safe_xy(nxt_xy) and segment_clear_xy(xy, nxt_xy, safe_grid, 4):
                xy = nxt_xy
                actions.append(int(MOVE_FORWARD))
                poses.append((xy.copy(), yaw))
            else:
                # Snap slightly toward next path node if discrete grid corner blocks forward step
                if wp_idx + 1 < len(path_xy):
                    wp_idx += 1
                    nxt_dir = path_xy[wp_idx] - xy
                    nd = float(np.linalg.norm(nxt_dir))
                    if nd > 1e-4:
                        xy = xy + min(forward_step_m, nd) * (nxt_dir / nd)
                        actions.append(int(MOVE_FORWARD))
                        poses.append((xy.copy(), yaw))
                        continue
                break

    # Final heading alignment if requested
    if target_yaw is not None and len(actions) < max_actions:
        t_acts, t_yaws = _align_turn_actions(yaw, target_yaw, turn_angle_deg=turn_angle_deg, tol_deg=turn_tol_deg)
        for ta, ty in zip(t_acts, t_yaws):
            if len(actions) >= max_actions:
                break
            actions.append(ta)
            poses.append((xy.copy(), ty))
            yaw = ty

    reached = float(np.linalg.norm(gxy - xy)) <= max(arrival_tol_m + 0.35, 0.70) or len(actions) >= max_actions
    return PredictedTrajectory(
        poses=poses,
        actions=actions,
        cost_actions=len(actions),
        feasible=reached,
    )


def estimate_action_cost(
    start_xy: Sequence[float],
    start_yaw: float,
    goal_xy: Sequence[float],
    safe_grid: SafeGrid,
    *,
    astar_dist_m: Optional[float] = None,
    first_step_xy: Optional[Sequence[float]] = None,
    target_yaw: Optional[float] = None,
    forward_step_m: float = 0.25,
    turn_angle_deg: float = 30.0,
    turn_tol_deg: float = 20.0,
) -> int:
    """Fast unified discrete action cost estimate C(pi) = forward + initial/final turns.

    When ``astar_dist_m`` is already computed by ``multi_target_astar_costs_m``,
    combines exact initial heading turn count + ``ceil(astar_dist_m / forward_step_m)``
    + final alignment turn count in O(1). Otherwise falls back to ``predict_action_trajectory``.
    """
    if astar_dist_m is not None:
        sxy = np.asarray(start_xy, dtype=float).reshape(2)
        aim_pt = np.asarray(first_step_xy if first_step_xy is not None else goal_xy, dtype=float).reshape(2)
        d_vec = aim_pt - sxy
        init_turns = 0
        end_yaw = _wrap_angle(float(start_yaw))
        if float(np.linalg.norm(d_vec)) > 0.15:
            des_yaw = math.atan2(d_vec[1], d_vec[0])
            t_acts, t_yaws = _align_turn_actions(start_yaw, des_yaw, turn_angle_deg=turn_angle_deg, tol_deg=turn_tol_deg)
            init_turns = len(t_acts)
            if t_yaws:
                end_yaw = t_yaws[-1]
        fwd_steps = int(math.ceil(max(0.0, float(astar_dist_m)) / max(forward_step_m, 1e-6)))
        final_turns = 0
        if target_yaw is not None:
            f_acts, _ = _align_turn_actions(end_yaw, target_yaw, turn_angle_deg=turn_angle_deg, tol_deg=turn_tol_deg)
            final_turns = len(f_acts)
        return int(init_turns + fwd_steps + final_turns)

    traj = predict_action_trajectory(
        start_xy,
        start_yaw,
        goal_xy,
        safe_grid,
        target_yaw=target_yaw,
        forward_step_m=forward_step_m,
        turn_angle_deg=turn_angle_deg,
        turn_tol_deg=turn_tol_deg,
    )
    return int(traj.cost_actions)


def evaluate_spatial_gain(
    pose_xy: Sequence[float],
    yaw: float,
    occupied: np.ndarray,
    explored: np.ndarray,
    q_best: np.ndarray,
    val_2d: Optional[np.ndarray],
    ppm: float,
    origin: int,
    sensor: SensorFOVParams,
    *,
    alpha_0: float = 0.50,
    alpha_1: float = 3.75,
    use_semantics: bool = True,
    decay_length_m: float = 3.0,
    n_rays: int = 25,
    ray_step_m: float = 0.10,
    ell_unknown_m: float = 1.2,
    virtual_q: Optional[Dict[int, float]] = None,
    update_virtual_q: bool = False,
    weights_2d=None,
    support_2d=None,
    neutral_legacy=False,
    diagnostics=None,
    residual_mode: str = "positive",
    excluded_cells=None,
    cell_records=None,
) -> Tuple[float, float, float, int, int]:
    """E0: Unified expected-area spatial marginal observation gain.

    G_s(v) = sum_q [ P_vis(q|v) * kappa(q,v) * w_sem(q) * max(0, Q_pred(q|v) - Q_best(q)) * cell_area ]

    - Known free space: P_vis = 1.0, stops at occupied cells.
    - Unknown space beyond first unknown boundary: continues up to sensor.max_range_m
      with bounded expected visibility P_vis = exp(-d_unknown / ell_unknown_m) and
      Q_best = 0.0 (no empirical 10x boundary multiplier).
    - Unique spatial cell accounting across overlapping rays (keeps max P_vis * Q_pred per cell).
    - Never modifies live ``occupied``, ``explored``, or ``q_best``.
    - If ``virtual_q`` dict is supplied, reads prior virtual observation quality from it
      and (if ``update_virtual_q=True``) updates ``virtual_q`` in place for trajectory rollouts.

    Returns ``(g_total, g_known, g_unknown, n_known_cells, n_unknown_cells)``.
    """
    size = int(occupied.shape[0])
    rx, ry = float(pose_xy[0]), float(pose_xy[1])
    ch, sh = math.cos(float(yaw)), math.sin(float(yaw))
    n_r = max(5, int(n_rays))
    angles = float(yaw) + np.linspace(-sensor.half_fov_rad, sensor.half_fov_rad, n_r)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    step_m = float(ray_step_m)
    n_steps = int(math.floor(sensor.max_range_m / step_m))
    cell_area = (1.0 / float(ppm)) ** 2
    inv_ell = 1.0 / max(float(decay_length_m), 1e-6)
    inv_ell_u = 1.0 / max(float(ell_unknown_m), 1e-6)
    inv_sr2 = 1.0 / max(sensor.sigma_r_m, 1e-6) ** 2
    inv_sa2 = 1.0 / max(sensor.sigma_a_m, 1e-6) ** 2
    use_sem = bool(use_semantics and val_2d is not None)

    # Unique cell maps: flat_idx -> (r_m, p_vis, adj_sem_val)
    seen_known: Dict[int, float] = {}
    seen_unk: Dict[int, Tuple[float, float, float]] = {}

    uniform_known = uniform_unknown = inherited = 0.
    unsupported = 0
    for ray_i in range(n_r):
        window = []
        ca = float(cos_a[ray_i])
        sa = float(sin_a[ray_i])
        last_v = 1.0 if weights_2d is not None else 0.0
        d_unknown = 0.0
        in_unknown = False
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
                if not in_unknown:
                    if weights_2d is not None and not neutral_legacy:
                        recent = [w for dist, w in window if r_m - dist <= .5 + 1e-9]
                        last_v = sum(recent) / len(recent) if recent else 1.
                    in_unknown = True
                    d_unknown = 0.0
                else:
                    d_unknown += step_m
                p_vis = math.exp(-d_unknown * inv_ell_u)
                if p_vis < 0.05:
                    break
                if r_m >= sensor.min_range_m:
                    flat = gi * size + gj
                    prev = seen_unk.get(flat)
                    if prev is None or p_vis > prev[1]:
                        seen_unk[flat] = (r_m, p_vis, last_v)
            else:
                if in_unknown:
                    # Do not propagate past unknown back into disconnected known rooms
                    break
                if weights_2d is not None:
                    if neutral_legacy:
                        # Preserve last positive supported value, with neutral fallback.
                        if support_2d[gi, gj] >= .25 and val_2d[gi, gj] > 0:
                            last_v = float(weights_2d[gi, gj])
                    else:
                        window.append((r_m, float(weights_2d[gi, gj])))
                elif use_sem:
                    vh = float(val_2d[gi, gj])
                    if vh > 0.0:
                        last_v = vh
                if r_m >= sensor.min_range_m:
                    flat = gi * size + gj
                    if flat not in seen_known or r_m < seen_known[flat]:
                        seen_known[flat] = r_m

    g_known = 0.0
    g_unknown = 0.0

    if seen_known:
        flats = np.fromiter(seen_known.keys(), dtype=np.int64, count=len(seen_known))
        dists = np.fromiter(seen_known.values(), dtype=np.float64, count=len(seen_known))
        gi = flats // size
        gj = flats % size
        wx = (gi - origin) / ppm
        wy = (origin - gj) / ppm
        dx = wx - rx
        dy = wy - ry
        x_cam = dx * ch + dy * sh
        y_cam = -dx * sh + dy * ch
        q_hat = np.exp(-0.5 * (y_cam * y_cam) * inv_sr2 - 0.5 * ((x_cam - sensor.optimal_range_m) ** 2) * inv_sa2)
        kappa = np.exp(-dists * inv_ell)

        q_prev = q_best[gi, gj].astype(np.float64)
        if virtual_q is not None and len(virtual_q) > 0:
            for k_i, fl in enumerate(flats):
                vq = virtual_q.get(int(fl))
                if vq is not None and vq > q_prev[k_i]:
                    q_prev[k_i] = vq

        if residual_mode == "matched_binary050":
            from .pointnav_controls import matched_residual
            dq = matched_residual(q_hat, q_prev)
        elif residual_mode == "multiplicative":
            dq = q_hat * np.maximum(0.0, 1.0 - q_prev)
        elif residual_mode == "positive":
            dq = np.maximum(0.0, q_hat - q_prev)
        else:
            raise ValueError(f"Unsupported residual_mode: {residual_mode}")
        if excluded_cells is not None:
            dq[excluded_cells.flat[flats]] = 0.
        if cell_records is not None:
            cell_records.append((flats, q_hat, kappa * dq * cell_area, False))
        if diagnostics is not None:
            uniform_known = float(np.sum(kappa * dq) * cell_area)
            if support_2d is not None:
                unsupported += int(np.sum(support_2d[gi, gj] < .25))
        if weights_2d is not None:
            w_sem = weights_2d[gi, gj]
        elif use_sem:
            w_sem = alpha_0 + alpha_1 * np.maximum(val_2d[gi, gj].astype(np.float64), 0.0)
        else:
            w_sem = alpha_0
        g_known = float(np.sum(kappa * w_sem * dq) * cell_area)

        if virtual_q is not None and update_virtual_q:
            for k_i, fl in enumerate(flats):
                qh = float(q_hat[k_i])
                if qh > q_prev[k_i]:
                    virtual_q[int(fl)] = qh

    if seen_unk:
        flats_u = np.fromiter(seen_unk.keys(), dtype=np.int64, count=len(seen_unk))
        vals_u = list(seen_unk.values())
        dists_u = np.array([v[0] for v in vals_u], dtype=np.float64)
        pvis_u = np.array([v[1] for v in vals_u], dtype=np.float64)
        v_adj = np.maximum(np.array([v[2] for v in vals_u], dtype=np.float64), 0.0)
        gi_u = flats_u // size
        gj_u = flats_u % size
        wx_u = (gi_u - origin) / ppm
        wy_u = (origin - gj_u) / ppm
        dx_u = wx_u - rx
        dy_u = wy_u - ry
        x_cam_u = dx_u * ch + dy_u * sh
        y_cam_u = -dx_u * sh + dy_u * ch
        q_hat_u = np.exp(
            -0.5 * (y_cam_u * y_cam_u) * inv_sr2 - 0.5 * ((x_cam_u - sensor.optimal_range_m) ** 2) * inv_sa2
        )
        kappa_u = np.exp(-dists_u * inv_ell)

        q_prev_u = np.zeros_like(q_hat_u)
        if virtual_q is not None and len(virtual_q) > 0:
            for k_i, fl in enumerate(flats_u):
                vq = virtual_q.get(int(fl))
                if vq is not None:
                    q_prev_u[k_i] = vq

        if residual_mode == "matched_binary050":
            from .pointnav_controls import matched_residual
            dq_u = matched_residual(q_hat_u, q_prev_u)
        else:
            dq_u = np.maximum(0.0, q_hat_u - q_prev_u)
        if excluded_cells is not None:
            dq_u[excluded_cells.flat[flats_u]] = 0.
        if cell_records is not None:
            cell_records.append((flats_u, q_hat_u, pvis_u * kappa_u * dq_u * cell_area, True))
        w_sem_u = (alpha_0 + alpha_1 * v_adj) if use_sem else alpha_0
        if weights_2d is not None:
            w_sem_u = v_adj
        if diagnostics is not None:
            physical = pvis_u * kappa_u * dq_u * cell_area
            uniform_unknown = float(np.sum(pvis_u * kappa_u * dq_u) * cell_area)
            inherited = float(np.sum(physical * (np.abs(w_sem_u - 1.) > 1e-12)))
            if support_2d is not None:
                unsupported += int(np.sum(support_2d[gi_u, gj_u] < .25))
        g_unknown = float(np.sum(pvis_u * kappa_u * w_sem_u * dq_u) * cell_area)

        if virtual_q is not None and update_virtual_q:
            for k_i, fl in enumerate(flats_u):
                # Discounted expected quality update in unknown space
                q_eff = float(pvis_u[k_i] * q_hat_u[k_i])
                if q_eff > q_prev_u[k_i]:
                    virtual_q[int(fl)] = q_eff

    if diagnostics is not None:
        diagnostics.update(uniform=uniform_known + uniform_unknown, weighted=g_known + g_unknown,
                           unknown=uniform_unknown, inherited=inherited, unsupported=unsupported,
                           cells=len(seen_known) + len(seen_unk))
    return float(g_known + g_unknown), float(g_known), float(g_unknown), len(seen_known), len(seen_unk)


def evaluate_trajectory_gain(
    poses: Sequence[Tuple[np.ndarray, float]],
    occupied: np.ndarray,
    explored: np.ndarray,
    q_best: np.ndarray,
    val_2d: Optional[np.ndarray],
    ppm: float,
    origin: int,
    sensor: SensorFOVParams,
    *,
    alpha_0: float = 0.50,
    alpha_1: float = 3.75,
    use_semantics: bool = True,
    decay_length_m: float = 3.0,
    n_rays: int = 25,
    ray_step_m: float = 0.10,
    ell_unknown_m: float = 1.2,
    terminal_pose: Optional[Tuple[np.ndarray, float]] = None,
    subsample_stride: int = 1,
) -> Tuple[float, float, float]:
    """E2: Trajectory-conditioned marginal spatial gain using independent virtual memory.

    Evaluates each pose in ``poses`` sequentially against an independent ``virtual_q``
    overlay (never mutating live ``q_best``), so overlapping FOVs never double-count
    the same spatial cell. Optionally evaluates ``terminal_pose`` (e.g., global frontier
    viewpoint) against the post-prefix ``virtual_q`` so prefix and terminal gain never overlap.

    Returns ``(g_total, g_prefix, g_terminal)``.
    """
    virtual_q: Dict[int, float] = {}
    g_prefix = 0.0
    stride = max(1, int(subsample_stride))
    eval_poses = list(poses[::stride])
    if poses and (len(poses) - 1) % stride != 0:
        eval_poses.append(poses[-1])

    for p_xy, p_yaw in eval_poses:
        gt, _, _, _, _ = evaluate_spatial_gain(
            p_xy,
            p_yaw,
            occupied,
            explored,
            q_best,
            val_2d,
            ppm,
            origin,
            sensor,
            alpha_0=alpha_0,
            alpha_1=alpha_1,
            use_semantics=use_semantics,
            decay_length_m=decay_length_m,
            n_rays=n_rays,
            ray_step_m=ray_step_m,
            ell_unknown_m=ell_unknown_m,
            virtual_q=virtual_q,
            update_virtual_q=True,
        )
        g_prefix += gt

    g_term = 0.0
    if terminal_pose is not None:
        g_term, _, _, _, _ = evaluate_spatial_gain(
            terminal_pose[0],
            terminal_pose[1],
            occupied,
            explored,
            q_best,
            val_2d,
            ppm,
            origin,
            sensor,
            alpha_0=alpha_0,
            alpha_1=alpha_1,
            use_semantics=use_semantics,
            decay_length_m=decay_length_m,
            n_rays=n_rays,
            ray_step_m=ray_step_m,
            ell_unknown_m=ell_unknown_m,
            virtual_q=virtual_q,
            update_virtual_q=True,
        )

    return float(g_prefix + g_term), float(g_prefix), float(g_term)


class VirtualEvidenceMemory:
    """Independent virtual copy of per-hypothesis view quality memory for rollout prediction.

    Guarantees that:
      - Correlated consecutive predicted views along a trajectory never double-count G_v.
      - Live hypothesis states are NEVER mutated during candidate evaluation.
    """

    def __init__(
        self,
        hypotheses: Sequence[Any],
        sigma_phi_rad: float,
        sigma_pos_m: float,
    ) -> None:
        self._sigma_phi_rad = float(sigma_phi_rad)
        self._sigma_pos_m = float(sigma_pos_m)
        self._inv_2s_phi = 0.5 / max(self._sigma_phi_rad, 1e-6) ** 2
        self._inv_2s_pos = 0.5 / max(self._sigma_pos_m, 1e-6) ** 2
        # hyp_id -> list of (cam_xy, phi, q_i)
        self._views: Dict[int, List[Tuple[np.ndarray, float, float]]] = {}
        self._hyps: Dict[int, Any] = {}
        for h in hypotheses:
            hid = int(h.hyp_id)
            self._hyps[hid] = h
            vlist: List[Tuple[np.ndarray, float, float]] = []
            # Support both (xy, phi) legacy tuples and (xy, phi, q_i) quality-aware tuples
            for v in list(getattr(h, "pos_views", [])) + list(getattr(h, "neg_views", [])):
                if len(v) >= 3:
                    vlist.append((np.asarray(v[0], dtype=float).reshape(2), float(v[1]), float(v[2])))
                else:
                    vlist.append((np.asarray(v[0], dtype=float).reshape(2), float(v[1]), float(getattr(h, "max_pos_quality", 0.5))))
            self._views[hid] = vlist

    def _max_effective_prior_q(self, hid: int, cam_xy: np.ndarray, phi: float) -> float:
        best = 0.0
        for p_prev, phi_prev, q_prev in self._views.get(hid, []):
            d_ang = _wrap_angle(phi - phi_prev)
            d_pos2 = float(np.sum((cam_xy - p_prev) ** 2))
            rho = math.exp(-d_ang * d_ang * self._inv_2s_phi) * math.exp(-d_pos2 * self._inv_2s_pos)
            eff = q_prev * rho
            if eff > best:
                best = eff
        return float(max(0.0, min(1.0, best)))

    def evaluate_pose_and_update(
        self,
        cam_xy: Sequence[float],
        cam_yaw: float,
        sensor: SensorFOVParams,
        occupied: Optional[np.ndarray],
        ppm: float,
        origin: int,
        allowed_hyp_ids: Optional[Set[int]] = None,
        use_target_aware_vis: bool = True,
        update_memory: bool = True,
    ) -> Tuple[float, Optional[int]]:
        """F2/F3: G_v(v) = sum_h W_h * max(0, Q_pred(h|v) - max_i [Q_i(h) * rho(v, v_i)])."""
        cxy = np.asarray(cam_xy, dtype=float).reshape(2)
        total = 0.0
        best_hid: Optional[int] = None
        best_contrib = 0.0

        for hid, h in self._hyps.items():
            if allowed_hyp_ids is not None and hid not in allowed_hyp_ids:
                continue
            if float(getattr(h, "weight", 0.0)) <= 0.0:
                continue
            hxy = np.asarray(h.centroid_3d[:2], dtype=float)
            if use_target_aware_vis:
                q_hat = predict_target_view_quality(
                    hxy,
                    cxy,
                    cam_yaw,
                    sensor,
                    occupied=occupied,
                    ppm=ppm,
                    origin=origin,
                    cloud_points_xy=getattr(h, "cloud_xy", None),
                )
            else:
                from vlfm.nbv.search_verify_nbv import predict_single_view_quality

                q_hat = predict_single_view_quality(
                    hxy, cxy, cam_yaw, sensor, occupied=occupied, ppm=ppm, origin=origin
                )
            if q_hat <= 0.0:
                continue
            phi = float(math.atan2(float(cxy[1]) - float(hxy[1]), float(cxy[0]) - float(hxy[0])))
            prior_eff = self._max_effective_prior_q(hid, cxy, phi)
            dq = max(0.0, q_hat - prior_eff)
            if dq <= 1e-6:
                continue
            contrib = float(h.weight) * dq
            total += contrib
            if contrib > best_contrib:
                best_contrib = contrib
                best_hid = hid
            if update_memory:
                self._views[hid].append((cxy.copy(), phi, float(q_hat)))

        return float(total), best_hid


def evaluate_instance_gain(
    poses: Sequence[Tuple[np.ndarray, float]],
    hypotheses: Sequence[Any],
    sensor: SensorFOVParams,
    occupied: Optional[np.ndarray],
    ppm: float,
    origin: int,
    sigma_phi_rad: float,
    sigma_pos_m: float,
    allowed_hyp_ids: Optional[Set[int]] = None,
    use_target_aware_vis: bool = True,
) -> Tuple[float, Optional[int]]:
    """Evaluate cumulative quality-aware verification gain along a predicted trajectory."""
    if not hypotheses or not poses:
        return 0.0, None
    vmem = VirtualEvidenceMemory(hypotheses, sigma_phi_rad=sigma_phi_rad, sigma_pos_m=sigma_pos_m)
    total_gv = 0.0
    best_hid: Optional[int] = None
    best_step_gv = 0.0
    for p_xy, p_yaw in poses:
        gv, hid = vmem.evaluate_pose_and_update(
            p_xy,
            p_yaw,
            sensor,
            occupied,
            ppm,
            origin,
            allowed_hyp_ids=allowed_hyp_ids,
            use_target_aware_vis=use_target_aware_vis,
            update_memory=True,
        )
        total_gv += gv
        if gv > best_step_gv and hid is not None:
            best_step_gv = gv
            best_hid = hid
    return float(total_gv), best_hid


def select_rejoin_state(
    robot_xy: Sequence[float],
    global_goal_xy: Sequence[float],
    safe_grid: SafeGrid,
    rejoin_arc_length_m: float = 2.5,
) -> Optional[Tuple[np.ndarray, float, List[np.ndarray]]]:
    """Select safe rejoin state s_rejoin = (x_r, y_r, yaw_r) along reference A* route.

    Returns ``(rejoin_xy, rejoin_yaw, full_astar_path_xy)`` or ``None`` if unreachable.
    """
    rxy = np.asarray(robot_xy, dtype=float).reshape(2)
    gxy = np.asarray(global_goal_xy, dtype=float).reshape(2)
    s_cell, _ = safe_grid.snap_start_cell(rxy, 4)
    g_cell, _ = safe_grid.snap_start_cell(gxy, 4)
    if s_cell is None or g_cell is None:
        return None
    grid_path = astar_grid_path(safe_grid, s_cell, g_cell)
    if not grid_path:
        return None

    ppm, origin = safe_grid.ppm, safe_grid.origin
    path_xy = [np.array([(ci - origin) / ppm, (origin - cj) / ppm], dtype=float) for ci, cj in grid_path]
    if len(path_xy) == 1:
        yaw_r = math.atan2(gxy[1] - rxy[1], gxy[0] - rxy[0]) if float(np.linalg.norm(gxy - rxy)) > 1e-4 else 0.0
        return path_xy[0], float(yaw_r), path_xy

    arc = 0.0
    rejoin_idx = len(path_xy) - 1
    for i in range(1, len(path_xy)):
        arc += float(np.linalg.norm(path_xy[i] - path_xy[i - 1]))
        if arc >= float(rejoin_arc_length_m):
            rejoin_idx = i
            break

    rejoin_xy = path_xy[rejoin_idx]
    if rejoin_idx + 1 < len(path_xy):
        dv = path_xy[rejoin_idx + 1] - rejoin_xy
    else:
        dv = rejoin_xy - path_xy[max(0, rejoin_idx - 1)]
    rejoin_yaw = math.atan2(dv[1], dv[0]) if float(np.linalg.norm(dv)) > 1e-4 else 0.0
    return rejoin_xy, float(rejoin_yaw), path_xy


def construct_rejoin_trajectory(
    local_poses: Sequence[Tuple[np.ndarray, float]],
    local_actions: Sequence[int],
    rejoin_xy: np.ndarray,
    rejoin_yaw: float,
    safe_grid: SafeGrid,
    *,
    remaining_budget: int = 500,
    forward_step_m: float = 0.25,
    turn_angle_deg: float = 30.0,
    turn_tol_deg: float = 20.0,
    max_rejoin_actions: int = 40,
) -> PredictedTrajectory:
    """Construct complete local-plus-reconnection trajectory ending at s_rejoin."""
    if not local_poses or not local_actions:
        return PredictedTrajectory(poses=[], actions=[], cost_actions=0, feasible=False)
    rem_after_local = int(remaining_budget) - len(local_actions)
    if rem_after_local < 0:
        return PredictedTrajectory(poses=[], actions=[], cost_actions=0, feasible=False)

    end_xy, end_yaw = local_poses[-1]
    reconn = predict_action_trajectory(
        end_xy,
        end_yaw,
        rejoin_xy,
        safe_grid,
        target_yaw=rejoin_yaw,
        forward_step_m=forward_step_m,
        turn_angle_deg=turn_angle_deg,
        turn_tol_deg=turn_tol_deg,
        max_actions=min(max_rejoin_actions, max(1, rem_after_local)),
    )
    if not reconn.feasible:
        return PredictedTrajectory(poses=[], actions=[], cost_actions=0, feasible=False)

    full_poses = list(local_poses) + list(reconn.poses)
    full_actions = list(local_actions) + list(reconn.actions)
    if len(full_actions) > int(remaining_budget):
        full_poses = full_poses[: int(remaining_budget)]
        full_actions = full_actions[: int(remaining_budget)]
    return PredictedTrajectory(
        poses=full_poses,
        actions=full_actions,
        cost_actions=len(full_actions),
        feasible=True,
        rejoin_xy=rejoin_xy.copy(),
        rejoin_yaw=float(rejoin_yaw),
    )


def evaluate_counterfactual_gain(
    ref_traj: PredictedTrajectory,
    alt_traj: PredictedTrajectory,
    occupied: np.ndarray,
    explored: np.ndarray,
    q_best: np.ndarray,
    val_2d: Optional[np.ndarray],
    ppm: float,
    origin: int,
    sensor: SensorFOVParams,
    *,
    lambda_cost_per_action: float = 0.008,
    lambda_v: float = 0.55,
    alpha_0: float = 0.50,
    alpha_1: float = 3.75,
    use_semantics: bool = True,
    decay_length_m: float = 3.0,
    n_rays: int = 25,
    ray_step_m: float = 0.10,
    ell_unknown_m: float = 1.2,
    hypotheses: Optional[Sequence[Any]] = None,
    allowed_hyp_ids: Optional[Set[int]] = None,
    sigma_phi_rad: float = math.radians(30.0),
    sigma_pos_m: float = 1.0,
    use_target_aware_vis: bool = True,
    subsample_stride: int = 2,
) -> CounterfactualResult:
    """E3 / F3: Progress-aligned counterfactual utility Delta_J(pi_alt vs pi_0).

    Delta_J = (G_s(pi_alt) - G_s(pi_0))
              + lambda_v * (G_v(pi_alt) - G_v(pi_0))
              - lambda_c * (C(pi_alt) - C(pi_0))

    Identical reference and alternative trajectories strictly yield Delta_J == 0.0.
    """
    if not ref_traj.feasible or not alt_traj.feasible:
        return CounterfactualResult(
            delta_j=float("-inf"),
            delta_gs=0.0,
            delta_gv=0.0,
            delta_cost=0,
            gs_alt=0.0,
            gs_ref=0.0,
            gv_alt=0.0,
            gv_ref=0.0,
            cost_alt=alt_traj.cost_actions,
            cost_ref=ref_traj.cost_actions,
            feasible=False,
        )

    gs_ref, _, _ = evaluate_trajectory_gain(
        ref_traj.poses,
        occupied,
        explored,
        q_best,
        val_2d,
        ppm,
        origin,
        sensor,
        alpha_0=alpha_0,
        alpha_1=alpha_1,
        use_semantics=use_semantics,
        decay_length_m=decay_length_m,
        n_rays=n_rays,
        ray_step_m=ray_step_m,
        ell_unknown_m=ell_unknown_m,
        subsample_stride=subsample_stride,
    )
    gs_alt, _, _ = evaluate_trajectory_gain(
        alt_traj.poses,
        occupied,
        explored,
        q_best,
        val_2d,
        ppm,
        origin,
        sensor,
        alpha_0=alpha_0,
        alpha_1=alpha_1,
        use_semantics=use_semantics,
        decay_length_m=decay_length_m,
        n_rays=n_rays,
        ray_step_m=ray_step_m,
        ell_unknown_m=ell_unknown_m,
        subsample_stride=subsample_stride,
    )

    gv_ref = 0.0
    gv_alt = 0.0
    if hypotheses:
        gv_ref, _ = evaluate_instance_gain(
            ref_traj.poses,
            hypotheses,
            sensor,
            occupied,
            ppm,
            origin,
            sigma_phi_rad=sigma_phi_rad,
            sigma_pos_m=sigma_pos_m,
            allowed_hyp_ids=allowed_hyp_ids,
            use_target_aware_vis=use_target_aware_vis,
        )
        gv_alt, _ = evaluate_instance_gain(
            alt_traj.poses,
            hypotheses,
            sensor,
            occupied,
            ppm,
            origin,
            sigma_phi_rad=sigma_phi_rad,
            sigma_pos_m=sigma_pos_m,
            allowed_hyp_ids=allowed_hyp_ids,
            use_target_aware_vis=use_target_aware_vis,
        )

    d_gs = gs_alt - gs_ref
    d_gv = gv_alt - gv_ref
    d_c = int(alt_traj.cost_actions) - int(ref_traj.cost_actions)
    d_j = d_gs + float(lambda_v) * d_gv - float(lambda_cost_per_action) * float(d_c)

    return CounterfactualResult(
        delta_j=float(d_j),
        delta_gs=float(d_gs),
        delta_gv=float(d_gv),
        delta_cost=d_c,
        gs_alt=float(gs_alt),
        gs_ref=float(gs_ref),
        gv_alt=float(gv_alt),
        gv_ref=float(gv_ref),
        cost_alt=int(alt_traj.cost_actions),
        cost_ref=int(ref_traj.cost_actions),
        feasible=True,
        rejoin_xy=alt_traj.rejoin_xy,
        alt_traj=alt_traj,
        ref_traj=ref_traj,
    )
