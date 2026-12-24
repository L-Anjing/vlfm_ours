"""P0 Search-Verify Decoupled NBV (M-SN, M-D1, M-D2) — pure 2D BEV Python/NumPy.

Implements four targeted P0 architectural fixes over the RefBelief-Lite backbone:
  Fix 1: Decoupled Search + Verification objective:
           J(v) = G_search(v) + lambda_v * G_verify(v) - lambda_c * C(v)
  Fix 2: Two-tier marginal observation gain:
           - Scalar marginal quality for general space:
               dQ_search(q | v) = max(0, Q_hat(q | v) - Q_best(q))
               G_search(v) = sum_{q in O_t(v)} kappa_w(q) * (alpha_0 + alpha_1 * V_sem(q)) * dQ_search(q | v) * dA
           - 6-sector (60-deg) directional marginal quality for suspected hypotheses:
               dQ_verify(h | v) = max(0, Q_hat(h | v) - Q_best(h, k(h, v)))
               G_verify(v) = sum_{h in H_sus} W_h * dQ_verify(h | v)
  Fix 3: Instance-level suppression & two-tier hypothesis lifecycle (SUSPECTED / CONFIRMED / REJECTED)
         WITHOUT 1.0 m spatial zeroing of Q_best(q). Pluggable ``ingest_clue`` entry point ready for
         Stage-2 thermal anomalies.
  Fix 4: Explicit score-margin switching hysteresis ``J(v_new) - J(v_curr) > delta_switch`` +
         stability telemetry (switches/100 steps, ping-pong switches, abandoned path meters).

Modes:
  - "spatialnav_style"   (M-SN): Simplified SpatialNav-style scalar count/diminishing-return baseline
                                 (not a full paper reproduction); no semantics, no G_verify.
  - "marginal_search"    (M-D1): Scalar marginal G_search - lambda_c * C + <=6-step local re-obs +
                                 instance-level suppression + hysteresis; G_verify disabled.
  - "search_verify_full" (M-D2): M-D1 + decoupled G_verify + two-tier hypothesis lifecycle +
                                 6-sector directional marginal gain + local verification poses.
"""
from collections import deque
from dataclasses import asdict, dataclass, field
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from vlfm.navigation.astar_lookahead import (
    AStarLookaheadConfig,
    AStarLookaheadNavigator,
    MOVE_FORWARD,
    SafeGrid,
    TURN_LEFT,
    TURN_RIGHT,
    _connected_labels,
    _wrap_angle,
    build_safe_grid,
    segment_clear_xy,
)
from vlfm.nbv.refbelief_lite import (
    HistoricalWaypoint,
    RefBeliefLiteConfig,
    SensorFOVParams,
    SpatialBeliefMap,
    ViewpointCandidate,
    batched_bresenham_visible,
    generate_frontier_probes,
    multi_target_astar_costs_m,
    ray_clear_of_obstacles,
    snap_yaw_discrete,
)

SEARCH_VERIFY_MODES = (
    "spatialnav_style",
    "marginal_search",
    "search_verify_full",
)


@dataclass(frozen=True)
class SearchVerifyConfig(RefBeliefLiteConfig):
    exploration_mode: str = "search_verify_full"

    # Fix 1 & 2A: Search gain weights (calibrated & frozen via 2-ep check:
    #   g_search ~ 0.24±0.15, weighted_cost(lc=0.025) ~ 0.12±0.08, delta_switch=0.15)
    alpha_0: float = 0.50
    alpha_1: float = 3.75
    lambda_v: float = 0.55  # G_verify weight (M-D2)
    lambda_cost: float = 0.025  # A* path length cost (global, per meter)
    lambda_local_action: float = 0.035  # per discrete action cost for local <=6-step views

    # M-SN simplified SpatialNav-style parameters
    sn_c_max: float = 5.0  # S_t(q) in [1, C_max], R_t(q) = (C_max - S_t) / (C_max - 1)

    # Fix 2B & Fix 3: Hypothesis lifecycle & 6-sector verification (M-D2)
    n_sectors: int = 6  # 60 deg per azimuth sector
    hyp_assoc_radius_m: float = 1.0
    hyp_confirm_quality: float = 0.55  # clear observation threshold Q >= 0.55
    hyp_min_pos_views: int = 2  # >=2 consistent views to confirm SUSPECTED
    hyp_min_neg_views: int = 2  # >=2 clear negative views to reject SUSPECTED
    hyp_view_sep_m: float = 0.25  # minimum camera motion to count a distinct view
    hyp_local_verify_radius_m: float = 3.5
    weak_coco_low_conf: float = 0.45  # weak/borderline clue lower bound for COCO (accept=0.80)
    weak_non_coco_low_conf: float = 0.25  # weak/borderline clue lower bound for non-COCO (accept=0.40)

    # Local re-observation / verification budgets & cooldowns
    local_max_actions: int = 6
    local_cooldown_steps: int = 18
    local_verify_cooldown_steps: int = 8  # shorter cooldown for active hypothesis verification
    local_pose_cooldown_steps: int = 35
    local_pose_cooldown_radius_m: float = 1.4
    local_min_step: int = 16
    local_search_min_gain: float = 0.28
    local_verify_min_gain: float = 0.18
    local_sn_min_gain: float = 0.30
    local_rel_score_ratio: float = 0.65

    # Fix 4: Score-margin switching hysteresis
    delta_switch: float = 0.15  # switch global target only if J(new) - J(curr) > delta_switch
    min_hold_gain: float = 0.12
    switch_cooldown_steps: int = 4
    arrival_tol_m: float = 0.45
    max_hold_steps_without_progress: int = 22
    stall_net_disp_m: float = 0.25
    suppress_cooldown_steps: int = 40
    suppress_radius_m: float = 0.75

    def __post_init__(self) -> None:
        if self.exploration_mode not in SEARCH_VERIFY_MODES:
            raise ValueError(f"Unsupported search-verify mode: {self.exploration_mode}")
        if self.global_nav_backend not in ("pointnav", "astar_lookahead"):
            raise ValueError(f"Unsupported global_nav_backend: {self.global_nav_backend}")
        if not (1 <= self.local_max_actions <= 6):
            raise ValueError("local_max_actions must be in [1, 6]")
        if self.sn_c_max <= 1.0:
            raise ValueError("sn_c_max must be > 1.0")

    @classmethod
    def from_env(cls) -> "SearchVerifyConfig":
        mode = os.environ.get("VLFM_EXPLORATION_MODE", "search_verify_full").strip().lower()
        global_nav = os.environ.get("VLFM_NBV_GLOBAL_NAV", "pointnav").strip().lower()
        kwargs: Dict[str, Any] = dict(exploration_mode=mode, global_nav_backend=global_nav)
        for env_k, field_k in [
            ("VLFM_SV_ALPHA_0", "alpha_0"),
            ("VLFM_SV_ALPHA_1", "alpha_1"),
            ("VLFM_SV_LAMBDA_V", "lambda_v"),
            ("VLFM_SV_LAMBDA_COST", "lambda_cost"),
            ("VLFM_SV_DELTA_SWITCH", "delta_switch"),
        ]:
            if os.environ.get(env_k):
                kwargs[field_k] = float(os.environ[env_k])
        return cls(**kwargs)

    @property
    def enabled(self) -> bool:
        return True

    @property
    def is_spatialnav_style(self) -> bool:
        return self.exploration_mode == "spatialnav_style"

    @property
    def use_semantics(self) -> bool:
        return self.exploration_mode in ("marginal_search", "search_verify_full")

    @property
    def use_verify(self) -> bool:
        return self.exploration_mode == "search_verify_full"

    @property
    def use_historical_waypoints(self) -> bool:
        return True

    @property
    def hist_fallback_only(self) -> bool:
        return True

    @property
    def use_local_reobs(self) -> bool:
        return True

    @property
    def disable_spatial_zeroing(self) -> bool:
        """Fix 3: All P0 arms use instance-level suppression only (NEVER zero Q_best/U_sp)."""
        return True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def azimuth_sector(hyp_xy: Sequence[float], cam_xy: Sequence[float], n_sectors: int = 6) -> int:
    """Compute viewing azimuth sector k in [0, n_sectors - 1] from hypothesis toward camera."""
    psi = math.atan2(float(cam_xy[1]) - float(hyp_xy[1]), float(cam_xy[0]) - float(hyp_xy[0]))
    norm = (psi + math.pi) / (2.0 * math.pi)  # [0, 1)
    return int(math.floor(norm * n_sectors)) % n_sectors


def predict_single_view_quality(
    target_xy: Sequence[float],
    cam_xy: Sequence[float],
    cam_yaw: float,
    sensor: SensorFOVParams,
    occupied: Optional[np.ndarray] = None,
    ppm: float = 20.0,
    origin: int = 500,
) -> float:
    """Predict scalar single-view observation quality Q_hat(q | v) in [0, 1]."""
    dx = float(target_xy[0]) - float(cam_xy[0])
    dy = float(target_xy[1]) - float(cam_xy[1])
    dist = math.hypot(dx, dy)
    if dist < sensor.min_range_m or dist > sensor.max_range_m:
        return 0.0
    ch, sh = math.cos(float(cam_yaw)), math.sin(float(cam_yaw))
    x_cam = dx * ch + dy * sh
    y_cam = -dx * sh + dy * ch
    if x_cam <= 0.0:
        return 0.0
    angle = abs(math.atan2(y_cam, max(x_cam, 1e-9)))
    if angle > sensor.half_fov_rad:
        return 0.0
    if occupied is not None:
        h, w = occupied.shape
        c0 = (int(round(float(cam_xy[0]) * ppm + origin)), int(round(origin - float(cam_xy[1]) * ppm)))
        c1 = (int(round(float(target_xy[0]) * ppm + origin)), int(round(origin - float(target_xy[1]) * ppm)))
        if not (0 <= c0[0] < h and 0 <= c0[1] < w and 0 <= c1[0] < h and 0 <= c1[1] < w):
            return 0.0
        if not ray_clear_of_obstacles(occupied, c0, c1):
            return 0.0
    q = math.exp(
        -0.5 * (y_cam / max(sensor.sigma_r_m, 1e-6)) ** 2
        - 0.5 * ((x_cam - sensor.optimal_range_m) / max(sensor.sigma_a_m, 1e-6)) ** 2
    )
    return float(max(0.0, min(1.0, q)))


@dataclass
class TargetHypothesis:
    hyp_id: int
    centroid_3d: np.ndarray
    status: str  # "SUSPECTED" | "CONFIRMED" | "REJECTED"
    first_step: int
    last_pos_step: int
    sector_best_q: np.ndarray  # shape (K_sec,)
    positive_views: int = 1
    positive_sectors: Set[int] = field(default_factory=set)
    negative_views: int = 0
    negative_sectors: Set[int] = field(default_factory=set)
    max_conf: float = 0.0
    max_pos_quality: float = 0.0
    weight: float = 1.0  # W_h: 1.0 while SUSPECTED, 0.0 once CONFIRMED or REJECTED
    was_initially_suspected: bool = True
    confirm_step: Optional[int] = None
    reject_step: Optional[int] = None
    last_pos_cam_xy: Optional[np.ndarray] = None
    last_neg_cam_xy: Optional[np.ndarray] = None
    last_neg_step: int = -999
    source: str = "rgb"  # pluggable: "rgb" | "weak_rgb" | "thermal"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hyp_id": int(self.hyp_id),
            "centroid_3d": [round(float(v), 4) for v in self.centroid_3d],
            "status": self.status,
            "first_step": int(self.first_step),
            "confirm_step": None if self.confirm_step is None else int(self.confirm_step),
            "reject_step": None if self.reject_step is None else int(self.reject_step),
            "positive_views": int(self.positive_views),
            "negative_views": int(self.negative_views),
            "n_pos_sectors": len(self.positive_sectors),
            "n_neg_sectors": len(self.negative_sectors),
            "max_conf": round(float(self.max_conf), 4),
            "max_pos_quality": round(float(self.max_pos_quality), 4),
            "was_initially_suspected": bool(self.was_initially_suspected),
            "weight": float(self.weight),
            "source": self.source,
        }


class HypothesisManager:
    """Two-tier instance memory (SUSPECTED / CONFIRMED / REJECTED) with 6-sector tracking.

    Pluggable ``ingest_clue`` accepts standard RGB detections, weak/borderline RGB clues,
    or Stage-2 thermal anomalies through the exact same interface.
    """

    def __init__(self, config: SearchVerifyConfig) -> None:
        self.config = config
        self.reset()

    def reset(self) -> None:
        self.hypotheses: List[TargetHypothesis] = []
        self._next_id: int = 0
        self.verify_recovery_count: int = 0  # SUSPECTED -> CONFIRMED promotions
        self.false_clue_reject_count: int = 0  # SUSPECTED -> REJECTED demotions
        self.immediate_confirm_count: int = 0

    def suspected(self) -> List[TargetHypothesis]:
        return [h for h in self.hypotheses if h.status == "SUSPECTED" and h.weight > 0.0]

    def confirmed(self) -> List[TargetHypothesis]:
        return [h for h in self.hypotheses if h.status == "CONFIRMED"]

    def _find_match(self, centroid_3d: np.ndarray) -> Optional[TargetHypothesis]:
        best_h: Optional[TargetHypothesis] = None
        best_d = float("inf")
        for h in self.hypotheses:
            d = float(np.linalg.norm(centroid_3d - h.centroid_3d))
            if d <= self.config.hyp_assoc_radius_m and d < best_d:
                best_d = d
                best_h = h
        return best_h

    def ingest_clue(
        self,
        centroid_3d: Sequence[float],
        conf: float,
        cam_xy: Sequence[float],
        cam_yaw: float,
        step: int,
        is_high_tier: bool,
        occupied: Optional[np.ndarray] = None,
        ppm: float = 20.0,
        origin: int = 500,
        source: str = "rgb",
    ) -> Tuple[TargetHypothesis, bool]:
        """Ingest a target clue (accepted high-tier detection, weak clue, or thermal anomaly).

        Returns ``(hypothesis, newly_confirmed)``.
        """
        c3 = np.asarray(centroid_3d, dtype=float).reshape(3)
        cxy = np.asarray(cam_xy, dtype=float).reshape(2)
        q_view = predict_single_view_quality(
            c3[:2], cxy, cam_yaw, self.config.sensor, occupied=occupied, ppm=ppm, origin=origin
        )
        # If detection came from just outside 3.0m sensor peak, give small baseline quality
        if q_view <= 0.0:
            dist = float(np.linalg.norm(c3[:2] - cxy))
            q_view = max(0.05, min(0.45, math.exp(-0.5 * ((dist - self.config.sensor.optimal_range_m) / 1.5) ** 2)))
        sec = azimuth_sector(c3[:2], cxy, self.config.n_sectors)

        matched = self._find_match(c3)
        if matched is not None:
            matched.sector_best_q[sec] = max(float(matched.sector_best_q[sec]), q_view)
            matched.max_conf = max(matched.max_conf, float(conf))
            matched.max_pos_quality = max(matched.max_pos_quality, q_view)
            matched.last_pos_step = int(step)

            if matched.status == "CONFIRMED":
                # Instance-level deduplication: update centroid running mean, W_h stays 0.0
                n = matched.positive_views
                matched.centroid_3d = (matched.centroid_3d * n + c3) / float(n + 1)
                matched.positive_views = n + 1
                matched.positive_sectors.add(sec)
                matched.weight = 0.0
                return matched, False

            if matched.status == "REJECTED":
                # Only revive if high-tier clear observation arrives
                if is_high_tier and q_view >= self.config.hyp_confirm_quality:
                    matched.status = "CONFIRMED"
                    matched.weight = 0.0
                    matched.confirm_step = int(step)
                    matched.centroid_3d = c3.copy()
                    matched.positive_views += 1
                    matched.positive_sectors.add(sec)
                    return matched, True
                return matched, False

            # Status == "SUSPECTED"
            distinct_view = (
                matched.last_pos_cam_xy is None
                or float(np.linalg.norm(cxy - matched.last_pos_cam_xy)) >= self.config.hyp_view_sep_m
                or sec not in matched.positive_sectors
                or (int(step) - matched.first_step) >= 2
            )
            if distinct_view:
                n = matched.positive_views
                matched.centroid_3d = (matched.centroid_3d * n + c3) / float(n + 1)
                matched.positive_views = n + 1
                matched.positive_sectors.add(sec)
                matched.last_pos_cam_xy = cxy.copy()

            # Promote SUSPECTED -> CONFIRMED:
            #  (a) high-tier clear view, OR
            #  (b) >=2 consistent views (with high-tier OR distinct sector + clear quality)
            can_confirm = (
                (is_high_tier and q_view >= self.config.hyp_confirm_quality)
                or (
                    is_high_tier
                    and matched.positive_views >= self.config.hyp_min_pos_views
                )
                or (
                    matched.positive_views >= self.config.hyp_min_pos_views
                    and len(matched.positive_sectors) >= 2
                    and matched.max_pos_quality >= self.config.hyp_confirm_quality
                )
            )
            if can_confirm:
                matched.status = "CONFIRMED"
                matched.weight = 0.0
                matched.confirm_step = int(step)
                if matched.was_initially_suspected:
                    self.verify_recovery_count += 1
                return matched, True
            return matched, False

        # New hypothesis
        sec_vec = np.zeros(self.config.n_sectors, dtype=np.float32)
        sec_vec[sec] = float(q_view)
        if is_high_tier and q_view >= self.config.hyp_confirm_quality:
            hyp = TargetHypothesis(
                hyp_id=self._next_id,
                centroid_3d=c3.copy(),
                status="CONFIRMED",
                first_step=int(step),
                last_pos_step=int(step),
                sector_best_q=sec_vec,
                positive_views=1,
                positive_sectors={sec},
                max_conf=float(conf),
                max_pos_quality=float(q_view),
                weight=0.0,
                was_initially_suspected=False,
                confirm_step=int(step),
                last_pos_cam_xy=cxy.copy(),
                source=source,
            )
            self._next_id += 1
            self.hypotheses.append(hyp)
            self.immediate_confirm_count += 1
            return hyp, True

        hyp = TargetHypothesis(
            hyp_id=self._next_id,
            centroid_3d=c3.copy(),
            status="SUSPECTED",
            first_step=int(step),
            last_pos_step=int(step),
            sector_best_q=sec_vec,
            positive_views=1,
            positive_sectors={sec},
            max_conf=float(conf),
            max_pos_quality=float(q_view),
            weight=1.0,
            was_initially_suspected=True,
            last_pos_cam_xy=cxy.copy(),
            source=source,
        )
        self._next_id += 1
        self.hypotheses.append(hyp)
        return hyp, False

    def update_negative_observations(
        self,
        cam_xy: Sequence[float],
        cam_yaw: float,
        step: int,
        occupied: np.ndarray,
        ppm: float,
        origin: int,
    ) -> int:
        """Update SUSPECTED hypotheses clearly viewed without matching detection."""
        cxy = np.asarray(cam_xy, dtype=float).reshape(2)
        rejected_now = 0
        for h in self.hypotheses:
            if h.status != "SUSPECTED" or h.last_pos_step == int(step):
                continue
            q_now = predict_single_view_quality(
                h.centroid_3d[:2], cxy, cam_yaw, self.config.sensor, occupied=occupied, ppm=ppm, origin=origin
            )
            if q_now < self.config.hyp_confirm_quality:
                continue
            sec = azimuth_sector(h.centroid_3d[:2], cxy, self.config.n_sectors)
            h.sector_best_q[sec] = max(float(h.sector_best_q[sec]), q_now)
            distinct_neg = (
                h.last_neg_cam_xy is None
                or float(np.linalg.norm(cxy - h.last_neg_cam_xy)) >= self.config.hyp_view_sep_m
                or sec not in h.negative_sectors
                or (int(step) - h.last_neg_step) >= 2
            )
            if distinct_neg:
                h.negative_views += 1
                h.negative_sectors.add(sec)
                h.last_neg_cam_xy = cxy.copy()
                h.last_neg_step = int(step)
            if h.negative_views >= self.config.hyp_min_neg_views or len(h.negative_sectors) >= 2:
                h.status = "REJECTED"
                h.weight = 0.0
                h.reject_step = int(step)
                self.false_clue_reject_count += 1
                rejected_now += 1
        return rejected_now

    def evaluate_verify_gain(
        self,
        cam_xy: Sequence[float],
        cam_yaw: float,
        occupied: Optional[np.ndarray] = None,
        ppm: float = 20.0,
        origin: int = 500,
    ) -> float:
        """Compute G_verify(v) = sum_{h in H_sus} W_h * max(0, Q_hat(h|v) - Q_best(h, k(h,v)))."""
        total = 0.0
        for h in self.hypotheses:
            if h.status != "SUSPECTED" or h.weight <= 0.0:
                continue
            q_hat = predict_single_view_quality(
                h.centroid_3d[:2], cam_xy, cam_yaw, self.config.sensor, occupied=occupied, ppm=ppm, origin=origin
            )
            if q_hat <= 0.0:
                continue
            k = azimuth_sector(h.centroid_3d[:2], cam_xy, self.config.n_sectors)
            dq = max(0.0, q_hat - float(h.sector_best_q[k]))
            total += float(h.weight) * dq
        return float(total)


def evaluate_search_marginal_raycast(
    pose_xy: Sequence[float],
    yaw: float,
    occupied: np.ndarray,
    explored: np.ndarray,
    q_best: np.ndarray,
    val_2d: Optional[np.ndarray],
    ppm: float,
    origin: int,
    config: SearchVerifyConfig,
    sn_remain: Optional[np.ndarray] = None,
) -> Tuple[float, int, int]:
    """2D raycast computing scalar marginal search gain G_search(v) or M-SN gain.

    For M-D1 / M-D2:
        dQ_search(q | v) = max(0, Q_hat(q | v) - Q_best(q))
        G_search(v) = sum_{q in O_t(v)} kappa_w(q) * (alpha_0 + alpha_1 * V_sem(q)) * dQ_search(q | v) * dA
    For M-SN (simplified SpatialNav-style):
        G_sn(v) = sum_{q in O_t(v)} kappa_w(q) * R_t(q) * Q_hat(q | v) * dA
    """
    sp = config.sensor
    size = int(occupied.shape[0])
    rx, ry = float(pose_xy[0]), float(pose_xy[1])
    ch, sh = math.cos(float(yaw)), math.sin(float(yaw))
    n_rays = max(5, int(config.n_rays))
    angles = float(yaw) + np.linspace(-sp.half_fov_rad, sp.half_fov_rad, n_rays)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    step_m = float(config.ray_step_m)
    n_steps = int(math.floor(sp.max_range_m / step_m))
    cell_area = (1.0 / float(ppm)) ** 2
    inv_ell = 1.0 / max(float(config.decay_length_m), 1e-6)
    w_unk = float(config.unknown_boundary_weight)
    is_sn = config.is_spatialnav_style
    use_sem = config.use_semantics and val_2d is not None and not is_sn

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
                break
            if not explored[gi, gj]:
                if r_m >= sp.min_range_m:
                    flat = gi * size + gj
                    prev = seen_unk.get(flat)
                    if prev is None or r_m < prev[0]:
                        seen_unk[flat] = (r_m, last_v)
                break
            if use_sem:
                vh = float(val_2d[gi, gj])
                if vh > 0.0:
                    last_v = vh
            if r_m >= sp.min_range_m:
                flat = gi * size + gj
                if flat not in seen_known or r_m < seen_known[flat]:
                    seen_known[flat] = r_m

    gain = 0.0
    inv_sr2 = 1.0 / max(sp.sigma_r_m, 1e-6) ** 2
    inv_sa2 = 1.0 / max(sp.sigma_a_m, 1e-6) ** 2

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
        q_hat = np.exp(-0.5 * (y_cam * y_cam) * inv_sr2 - 0.5 * ((x_cam - sp.optimal_range_m) ** 2) * inv_sa2)
        kappa = np.exp(-dists * inv_ell)

        if is_sn:
            r_vals = sn_remain[gi, gj].astype(np.float64) if sn_remain is not None else np.ones_like(q_hat)
            gain += float(np.sum(kappa * r_vals * q_hat) * cell_area)
        else:
            dq = np.maximum(0.0, q_hat - q_best[gi, gj].astype(np.float64))
            if use_sem:
                w_sem = config.alpha_0 + config.alpha_1 * np.maximum(val_2d[gi, gj].astype(np.float64), 0.0)
            else:
                w_sem = config.alpha_0
            gain += float(np.sum(kappa * w_sem * dq) * cell_area)

    if seen_unk:
        flats_u = np.fromiter(seen_unk.keys(), dtype=np.int64, count=len(seen_unk))
        dists_u = np.array([v[0] for v in seen_unk.values()], dtype=np.float64)
        v_adj = np.maximum(np.array([v[1] for v in seen_unk.values()], dtype=np.float64), 0.0)
        gi_u = flats_u // size
        gj_u = flats_u % size
        wx_u = (gi_u - origin) / ppm
        wy_u = (origin - gj_u) / ppm
        dx_u = wx_u - rx
        dy_u = wy_u - ry
        x_cam_u = dx_u * ch + dy_u * sh
        y_cam_u = -dx_u * sh + dy_u * ch
        q_hat_u = np.exp(
            -0.5 * (y_cam_u * y_cam_u) * inv_sr2 - 0.5 * ((x_cam_u - sp.optimal_range_m) ** 2) * inv_sa2
        )
        kappa_u = np.exp(-dists_u * inv_ell)
        if is_sn:
            gain += float(np.sum(kappa_u * q_hat_u) * w_unk * cell_area)
        else:
            w_sem_u = (config.alpha_0 + config.alpha_1 * v_adj) if use_sem else config.alpha_0
            gain += float(np.sum(kappa_u * w_sem_u * q_hat_u) * w_unk * cell_area)

    return float(gain), len(seen_known), len(seen_unk)


class SearchVerifyNBVPlanner:
    """Unified planner for M-SN (spatialnav_style), M-D1 (marginal_search), M-D2 (search_verify_full)."""

    def __init__(
        self,
        config: SearchVerifyConfig,
        map_size: int = 1000,
        ppm: float = 20.0,
    ) -> None:
        self.config = config
        self.map_size = int(map_size)
        self.ppm = float(ppm)
        self.spatial_map = SpatialBeliefMap(size=self.map_size, ppm=self.ppm, sensor=config.sensor)
        self._astar_cfg = AStarLookaheadConfig(
            forward_step=config.forward_step_m,
            turn_angle_deg=config.turn_angle_deg,
            turn_threshold_deg=config.align_hysteresis_deg,
            robot_radius_m=config.robot_radius_m,
        )
        self._astar_nav = AStarLookaheadNavigator(self._astar_cfg)
        self.hyp_mgr = HypothesisManager(config)
        self.reset()

    def reset(self) -> None:
        self.spatial_map.reset()
        self._astar_nav.reset()
        self.hyp_mgr.reset()

        # M-SN scalar observation score S_t(q) in [1, C_max]
        self._sn_score = np.ones((self.map_size, self.map_size), dtype=np.float32)

        # Fallback-only historical waypoints
        self.historical_waypoints: List[HistoricalWaypoint] = []
        self._last_hist_step: int = -1
        self._hist_align_active: bool = False
        self._hist_align_yaw: float = 0.0
        self._hist_align_budget: int = 0

        # Active global target & Fix-4 hysteresis / stability state
        self._active_goal_xy: Optional[np.ndarray] = None
        self._active_probe_xy: Optional[np.ndarray] = None
        self._active_yaw: float = 0.0
        self._active_kind: str = "frontier"
        self._active_set_step: int = -999
        self._active_path_accum_m: float = 0.0
        self._prev_robot_xy: Optional[np.ndarray] = None
        self._hold_start_xy: Optional[np.ndarray] = None
        self._hold_start_step: int = 0
        self._suppressed: List[Tuple[np.ndarray, int]] = []
        self._recent_goals: deque = deque(maxlen=4)

        # Local active re-observation / verification state (<= 6 steps)
        self._local_active: bool = False
        self._local_kind: str = "local_reobs"
        self._local_target_xy: Optional[np.ndarray] = None
        self._local_target_yaw: float = 0.0
        self._local_queue: deque = deque()
        self._local_budget_remaining: int = 0
        self._last_local_end_step: int = -999
        self._local_pose_cooldowns: List[Tuple[np.ndarray, int]] = []

        # Shadow VLFM read-only audit
        self._shadow_vlfm_last_value: float = float("-inf")
        self._shadow_vlfm_last_frontier: Optional[np.ndarray] = None

        # Telemetry & P0 Audit counters
        self.explore_steps: int = 0
        self.rank_diff_steps: int = 0
        self.effective_goal_change_steps: int = 0
        self.effective_change_on_rank_diff: int = 0
        self.hist_waypoint_selected_count: int = 0
        self.hist_waypoint_steps: int = 0
        self.reobs_trigger_count: int = 0
        self.verify_trigger_count: int = 0
        self.reobs_steps_executed: int = 0
        self.persistence_breaks: int = 0
        self.stall_breaks: int = 0
        self.global_switches: int = 0
        self.ping_pong_switches: int = 0
        self.abandoned_path_m: float = 0.0
        self._comp_g_search: List[float] = []
        self._comp_g_verify: List[float] = []
        self._comp_cost: List[float] = []
        self._comp_score: List[float] = []
        self.last_decision: Dict[str, Any] = {}

    @property
    def sn_remain(self) -> np.ndarray:
        """M-SN remaining exploration need R_t(q) = (C_max - S_t(q)) / (C_max - 1)."""
        return np.clip((self.config.sn_c_max - self._sn_score) / max(self.config.sn_c_max - 1.0, 1e-6), 0.0, 1.0)

    def set_discovered_suppression(self, centers_xy: Sequence[Sequence[float]], radius_m: float = 1.0) -> None:
        # Fix 3: Intentional no-op on spatial map! Instance-level suppression NEVER zeroes Q_best(q).
        return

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
        occ = np.asarray(getattr(obstacle_map, "_map"), dtype=bool)
        exp = np.asarray(getattr(obstacle_map, "explored_area"), dtype=bool)
        origin_arr = getattr(obstacle_map, "_episode_pixel_origin", None)
        origin = int(np.ravel(origin_arr)[0]) if origin_arr is not None else occ.shape[0] // 2

        if occ.shape != self._sn_score.shape:
            self._sn_score = np.ones(occ.shape, dtype=np.float32)

        c_view = self.spatial_map.update(
            robot_xy=robot_xy,
            heading=heading,
            occupied=occ,
            explored=exp,
            sensor_params=sensor_params,
            origin=origin,
        )

        # Update M-SN scalar count/score S_t(q) in [1, C_max]
        if self.config.is_spatialnav_style:
            self._update_sn_score(robot_xy, heading, occ, exp, origin, sensor_params)

        # Fallback-only historical waypoint recording (Appendix A.4)
        if step is not None and not target_detected:
            self._maybe_add_historical_waypoint(
                np.asarray(robot_xy, float).reshape(2), float(heading), int(step), c_view, obstacle_map
            )
        return c_view

    def _update_sn_score(
        self,
        robot_xy: Sequence[float],
        heading: float,
        occupied: np.ndarray,
        explored: np.ndarray,
        origin: int,
        sensor_params: Optional[SensorFOVParams] = None,
    ) -> None:
        sp = sensor_params or self.config.sensor
        rx, ry = float(robot_xy[0]), float(robot_xy[1])
        ch, sh = math.cos(float(heading)), math.sin(float(heading))
        start_rc = self.spatial_map.xy_to_rc((rx, ry))
        rad = int(math.ceil(sp.max_range_m * self.ppm)) + 1
        size = occupied.shape[0]
        r0, r1 = max(0, start_rc[0] - rad), min(size, start_rc[0] + rad + 1)
        c0, c1 = max(0, start_rc[1] - rad), min(size, start_rc[1] + rad + 1)
        if r0 >= r1 or c0 >= c1:
            return
        rr, cc = np.mgrid[r0:r1, c0:c1]
        wx = (rr - origin) / self.ppm
        wy = (origin - cc) / self.ppm
        dx = wx - rx
        dy = wy - ry
        x_cam = dx * ch + dy * sh
        y_cam = -dx * sh + dy * ch
        dist = np.hypot(dx, dy)
        angle = np.abs(np.arctan2(y_cam, np.maximum(x_cam, 1e-9)))
        in_sec = (x_cam > 0.0) & (dist >= sp.min_range_m) & (dist <= sp.max_range_m) & (angle <= sp.half_fov_rad)
        if not np.any(in_sec):
            return
        cr, cc_in = rr[in_sec], cc[in_sec]
        vis = batched_bresenham_visible(occupied, explored, start_rc, np.stack([cr, cc_in], axis=1))
        if not np.any(vis):
            return
        vr, vc = cr[vis], cc_in[vis]
        vx, vy = x_cam[in_sec][vis], y_cam[in_sec][vis]
        q_val = np.exp(
            -0.5 * (vy / max(sp.sigma_r_m, 1e-6)) ** 2
            - 0.5 * ((vx - sp.optimal_range_m) / max(sp.sigma_a_m, 1e-6)) ** 2
        ).astype(np.float32)
        # Diminishing returns: increment proportional to remaining headroom
        cur = self._sn_score[vr, vc]
        headroom = np.maximum(0.0, self.config.sn_c_max - cur) / max(self.config.sn_c_max - 1.0, 1e-6)
        self._sn_score[vr, vc] = np.minimum(self.config.sn_c_max, cur + q_val * (0.5 + 0.5 * headroom))

    def _maybe_add_historical_waypoint(
        self, robot_xy: np.ndarray, heading: float, step: int, c_view: float, obstacle_map: Any
    ) -> bool:
        dt = float(step - self._last_hist_step) if self._last_hist_step >= 0 else float(step + 1)
        if float(c_view) * (dt / max(dt + self.config.hist_t_scale, 1e-6)) < self.config.hist_tau:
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
            HistoricalWaypoint(pose_xy=robot_xy.copy(), yaw=float(disc_yaw), step_added=int(step), c_view=float(c_view))
        )
        self._last_hist_step = int(step)
        if len(self.historical_waypoints) > self.config.hist_max_waypoints:
            self.historical_waypoints.pop(0)
        return True

    def observe_clues_and_negatives(
        self,
        cam_xy: Sequence[float],
        cam_yaw: float,
        step: int,
        obstacle_map: Any,
        accepted_clouds: Sequence[Tuple[np.ndarray, float]],
        weak_centroids: Sequence[Tuple[np.ndarray, float, str]] = (),
    ) -> List[Tuple[np.ndarray, float]]:
        """M-D2 two-tier clue ingestion + negative-view update.

        Returns list of ``(confirmed_centroid_3d, conf)`` newly confirmed on this step
        to register into MultiTargetSearchWrapper.
        """
        if not self.config.use_verify:
            return []
        occ = np.asarray(getattr(obstacle_map, "_map"), dtype=bool)
        origin_arr = getattr(obstacle_map, "_episode_pixel_origin", None)
        origin = int(np.ravel(origin_arr)[0]) if origin_arr is not None else occ.shape[0] // 2
        newly_confirmed: List[Tuple[np.ndarray, float]] = []

        for cloud, conf in accepted_clouds:
            arr = np.asarray(cloud, dtype=float)
            if arr.ndim == 2 and len(arr) > 0 and arr.shape[1] >= 3:
                pts = arr[:, :3]
                pts = pts[np.all(np.isfinite(pts), axis=1)]
                if len(pts) > 0:
                    c3 = np.median(pts, axis=0)
                    hyp, is_conf = self.hyp_mgr.ingest_clue(
                        c3, float(conf), cam_xy, cam_yaw, int(step),
                        is_high_tier=True, occupied=occ, ppm=self.ppm, origin=origin, source="rgb"
                    )
                    if is_conf:
                        newly_confirmed.append((hyp.centroid_3d.copy(), float(hyp.max_conf)))

        for c3, conf, src in weak_centroids:
            hyp, is_conf = self.hyp_mgr.ingest_clue(
                c3, float(conf), cam_xy, cam_yaw, int(step),
                is_high_tier=False, occupied=occ, ppm=self.ppm, origin=origin, source=src
            )
            if is_conf:
                newly_confirmed.append((hyp.centroid_3d.copy(), float(hyp.max_conf)))

        self.hyp_mgr.update_negative_observations(cam_xy, cam_yaw, int(step), occ, self.ppm, origin)
        return newly_confirmed

    def _is_suppressed(self, xy: np.ndarray, step: int) -> bool:
        self._suppressed = [(p, e) for (p, e) in self._suppressed if e > step]
        return any(float(np.linalg.norm(xy - p)) <= self.config.suppress_radius_m for p, _ in self._suppressed)

    def _suppress(self, xy: np.ndarray, step: int) -> None:
        self._suppressed.append((xy.copy(), int(step) + self.config.suppress_cooldown_steps))

    def _is_local_pose_cooled(self, xy: np.ndarray, step: int) -> bool:
        self._local_pose_cooldowns = [(p, e) for (p, e) in self._local_pose_cooldowns if e > step]
        return any(
            float(np.linalg.norm(xy - p)) <= self.config.local_pose_cooldown_radius_m
            for p, _ in self._local_pose_cooldowns
        )

    def _shadow_vlfm_frontier(self, frontiers: np.ndarray, value_map: Any) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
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
        persisted_pt, persisted_val = top1_pt, top1_val
        if self._shadow_vlfm_last_frontier is not None:
            dists = np.linalg.norm(frontiers - self._shadow_vlfm_last_frontier[None, :], axis=1)
            ni = int(np.argmin(dists))
            if dists[ni] < 1.0 and not (top1_val + 0.01 > self._shadow_vlfm_last_value):
                persisted_pt = np.asarray(frontiers[ni], dtype=float).reshape(2)
                im = int(np.argmin(np.linalg.norm(sorted_pts - persisted_pt[None, :], axis=1)))
                persisted_val = float(sorted_vals[im])
        self._shadow_vlfm_last_frontier = persisted_pt.copy()
        self._shadow_vlfm_last_value = float(persisted_val)
        return top1_pt, persisted_pt

    def _score_viewpoint(
        self,
        pose_xy: np.ndarray,
        yaw: float,
        cost_term: float,
        occupied: np.ndarray,
        explored: np.ndarray,
        q_best: np.ndarray,
        val_2d: Optional[np.ndarray],
        ppm: float,
        origin: int,
        sn_rem: Optional[np.ndarray],
    ) -> Tuple[float, float, float, int, int]:
        g_search, n_k, n_u = evaluate_search_marginal_raycast(
            pose_xy, yaw, occupied, explored, q_best, val_2d, ppm, origin, self.config, sn_remain=sn_rem
        )
        g_verify = (
            self.hyp_mgr.evaluate_verify_gain(pose_xy, yaw, occupied=occupied, ppm=ppm, origin=origin)
            if self.config.use_verify
            else 0.0
        )
        score = g_search + self.config.lambda_v * g_verify - cost_term
        return float(score), float(g_search), float(g_verify), n_k, n_u

    def _sample_discrete_local_candidates(
        self,
        robot_xy: np.ndarray,
        heading: float,
        safe_grid: SafeGrid,
        occupied: np.ndarray,
        explored: np.ndarray,
        q_best: np.ndarray,
        val_2d: Optional[np.ndarray],
        sn_rem: Optional[np.ndarray],
    ) -> List[ViewpointCandidate]:
        """Sample discrete terminal poses reachable in <= 6 Habitat actions."""
        max_k = int(self.config.local_max_actions)
        fwd = float(self.config.forward_step_m)
        dtheta = math.radians(self.config.turn_angle_deg)
        ppm, origin = safe_grid.ppm, safe_grid.origin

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
                    if acts and acts[-1] == TURN_RIGHT:
                        continue
                    nxy, nh = xy, _wrap_angle(h + dtheta)
                else:
                    if acts and acts[-1] == TURN_LEFT:
                        continue
                    nxy, nh = xy, _wrap_angle(h - dtheta)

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
        if len(terminal_states) > 28:
            idxs = np.linspace(0, len(terminal_states) - 1, 28, dtype=int)
            eval_states = [terminal_states[int(i)] for i in idxs]
        else:
            eval_states = terminal_states

        cands: List[ViewpointCandidate] = []
        for p_xy, yaw, acts in eval_states:
            cost_term = float(len(acts)) * self.config.lambda_local_action
            score, g_s, g_v, n_k, n_u = self._score_viewpoint(
                p_xy, yaw, cost_term, occupied, explored, q_best, val_2d, ppm, origin, sn_rem
            )
            cands.append(
                ViewpointCandidate(
                    kind="local_verify" if (self.config.use_verify and g_v >= self.config.local_verify_min_gain) else "local_reobs",
                    pose_xy=p_xy.copy(),
                    yaw=float(yaw),
                    goal_xy=p_xy.copy(),
                    cost_m=float(len(acts)),
                    j_tar=g_v,  # store G_verify here
                    j_unc=g_s,  # store G_search here
                    score=score,
                    actions=acts,
                    n_known_cells=n_k,
                    n_unknown_hits=n_u,
                )
            )
        cands.sort(key=lambda c: c.score, reverse=True)
        return cands

    def _step_local_exec(
        self, robot_xy: np.ndarray, heading: float, safe_grid: SafeGrid, step: int
    ) -> Optional[Tuple[int, Dict[str, Any]]]:
        if not self._local_active:
            return None
        if self._local_budget_remaining <= 0:
            self._local_active = False
            self._last_local_end_step = int(step)
            return None

        next_act: Optional[int] = None
        reason = f"{self._local_kind}_queue"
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
                    self._local_queue.clear()
                    turn_act, _ = self._astar_nav.align_heading(self._local_target_yaw, current_yaw=heading)
                    if turn_act is not None:
                        next_act = int(turn_act)
                        reason = f"{self._local_kind}_align_fallback"
            else:
                next_act = cand_act
        else:
            turn_act, _ = self._astar_nav.align_heading(self._local_target_yaw, current_yaw=heading)
            if turn_act is not None:
                next_act = int(turn_act)
                reason = f"{self._local_kind}_align"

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
            "decision": f"{self._local_kind}_exec",
            "reason": reason,
            "action": int(next_act),
            "budget_remaining": int(self._local_budget_remaining),
            "target_xy": np.round(self._local_target_xy, 3).tolist() if self._local_target_xy is not None else None,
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
        self.explore_steps += 1
        rxy = np.asarray(robot_xy, dtype=float).reshape(2)
        h = float(heading)
        if self._prev_robot_xy is not None and self._active_goal_xy is not None:
            self._active_path_accum_m += float(np.linalg.norm(rxy - self._prev_robot_xy))
        self._prev_robot_xy = rxy.copy()

        frs = np.asarray(frontiers, dtype=float).reshape(-1, 2)
        occupied = np.asarray(getattr(obstacle_map, "_map"), dtype=bool)
        explored = np.asarray(getattr(obstacle_map, "explored_area"), dtype=bool)
        safe_grid = build_safe_grid(obstacle_map, self._astar_cfg)
        ppm, origin = safe_grid.ppm, safe_grid.origin
        q_best = self.spatial_map.b_sp  # historical best quality Q_t^best(q) in [0, 1]
        val_2d = self._extract_value_2d(value_map)
        sn_rem = self.sn_remain if self.config.is_spatialnav_style else None

        vlfm_top1, vlfm_persisted = self._shadow_vlfm_frontier(frs, value_map)

        # 0) Fallback historical arrival heading alignment
        if self._hist_align_active:
            if self._hist_align_budget > 0:
                turn_act, _ = self._astar_nav.align_heading(self._hist_align_yaw, current_yaw=h)
                if turn_act is not None:
                    self._hist_align_budget -= 1
                    self.hist_waypoint_steps += 1
                    self.rank_diff_steps += 1
                    self.effective_goal_change_steps += 1
                    self.effective_change_on_rank_diff += 1
                    info = {"step": int(step), "mode": self.config.exploration_mode, "decision": "hist_fallback_align", "action": int(turn_act)}
                    self.last_decision = info
                    return "local_reobs", int(turn_act), None, info
            self._hist_align_active = False

        if (
            self._active_kind == "historical"
            and self._active_goal_xy is not None
            and float(np.linalg.norm(rxy - self._active_goal_xy)) <= self.config.arrival_tol_m
        ):
            arrived_xy = self._active_goal_xy.copy()
            target_yaw = float(self._active_yaw)
            self._suppress(arrived_xy, step)
            self.historical_waypoints = [
                hw for hw in self.historical_waypoints if float(np.linalg.norm(hw.pose_xy - arrived_xy)) > 0.75
            ]
            self._active_goal_xy = None
            self._active_probe_xy = None
            self._active_path_accum_m = 0.0
            turn_act, _ = self._astar_nav.align_heading(target_yaw, current_yaw=h)
            if turn_act is not None:
                self._hist_align_active = True
                self._hist_align_yaw = target_yaw
                self._hist_align_budget = 5
                self.hist_waypoint_steps += 1
                self.rank_diff_steps += 1
                self.effective_goal_change_steps += 1
                self.effective_change_on_rank_diff += 1
                info = {"step": int(step), "mode": self.config.exploration_mode, "decision": "hist_fallback_align", "action": int(turn_act)}
                self.last_decision = info
                return "local_reobs", int(turn_act), None, info

        # 1) Continue active local re-obs / verification (strictly <= 6 steps)
        if self._local_active:
            res = self._step_local_exec(rxy, h, safe_grid, step)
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

        # 3) Global frontier probes (and M-D2 verification approach poses for distant suspected hypotheses)
        raw_probes = generate_frontier_probes(frs, rxy, occupied, explored, safe_grid, reachable, self.config)
        probe_cells = [safe_grid.xy_to_cell(p_xy) for (p_xy, _, _, _) in raw_probes]

        # In M-D2, also add safe observation poses around any suspected hypothesis > 3.5m away (so global search can verify distant clues!)
        verify_global_probes: List[Tuple[np.ndarray, float, np.ndarray]] = []
        if self.config.use_verify:
            for hyp in self.hyp_mgr.suspected():
                hxy = hyp.centroid_3d[:2]
                # Sample up to 2 safe poses at ~1.6m around hyp in unobserved sectors
                for sec_i in range(self.config.n_sectors):
                    if float(hyp.sector_best_q[sec_i]) >= self.config.hyp_confirm_quality:
                        continue
                    ang = -math.pi + (sec_i + 0.5) * (2.0 * math.pi / self.config.n_sectors)
                    cand_xy = hxy + 1.6 * np.array([math.cos(ang), math.sin(ang)], dtype=float)
                    cc = safe_grid.xy_to_cell(cand_xy)
                    if not (safe_grid.is_safe_cell(*cc) and reachable[cc]):
                        continue
                    h_rc = safe_grid.xy_to_cell(hxy)
                    if not ray_clear_of_obstacles(occupied, cc, h_rc):
                        continue
                    aim_yaw = snap_yaw_discrete(math.atan2(hxy[1] - cand_xy[1], hxy[0] - cand_xy[0]))
                    verify_global_probes.append((cand_xy, aim_yaw, cand_xy.copy()))
                    probe_cells.append(cc)
                    if len(verify_global_probes) >= 4:
                        break

        costs_map = multi_target_astar_costs_m(safe_grid, start_cell, probe_cells)

        frontier_cands: List[ViewpointCandidate] = []
        for p_xy, yaw, f_xy, f_idx in raw_probes:
            if self._is_suppressed(f_xy, step):
                continue
            pcell = safe_grid.xy_to_cell(p_xy)
            c_m = costs_map.get(pcell)
            if c_m is None:
                continue
            score, g_s, g_v, n_k, n_u = self._score_viewpoint(
                p_xy, yaw, self.config.lambda_cost * c_m, occupied, explored, q_best, val_2d, ppm, origin, sn_rem
            )
            self._comp_g_search.append(g_s)
            self._comp_g_verify.append(self.config.lambda_v * g_v)
            self._comp_cost.append(self.config.lambda_cost * c_m)
            self._comp_score.append(score)
            frontier_cands.append(
                ViewpointCandidate(
                    kind="frontier",
                    pose_xy=p_xy,
                    yaw=yaw,
                    goal_xy=f_xy,
                    cost_m=c_m,
                    j_tar=g_v,
                    j_unc=g_s,
                    score=score,
                    n_known_cells=n_k,
                    n_unknown_hits=n_u,
                    frontier_idx=f_idx,
                )
            )

        for p_xy, yaw, g_xy in verify_global_probes:
            if self._is_suppressed(g_xy, step):
                continue
            pcell = safe_grid.xy_to_cell(p_xy)
            c_m = costs_map.get(pcell)
            if c_m is None:
                continue
            score, g_s, g_v, n_k, n_u = self._score_viewpoint(
                p_xy, yaw, self.config.lambda_cost * c_m, occupied, explored, q_best, val_2d, ppm, origin, sn_rem
            )
            if g_v <= 0.05:
                continue
            frontier_cands.append(
                ViewpointCandidate(
                    kind="verify_global",
                    pose_xy=p_xy,
                    yaw=yaw,
                    goal_xy=g_xy,
                    cost_m=c_m,
                    j_tar=g_v,
                    j_unc=g_s,
                    score=score,
                    n_known_cells=n_k,
                    n_unknown_hits=n_u,
                )
            )

        global_cands: List[ViewpointCandidate] = list(frontier_cands)

        # Historical waypoints strictly fallback-only when NO valid frontier probes exist
        if len(frontier_cands) == 0 and self.historical_waypoints:
            h_cells = []
            h_entries = []
            for hw in self.historical_waypoints:
                if float(np.linalg.norm(hw.pose_xy - rxy)) < self.config.hist_min_dist_from_robot_m:
                    continue
                if self._is_suppressed(hw.pose_xy, step):
                    continue
                hc = safe_grid.xy_to_cell(hw.pose_xy)
                if safe_grid.is_safe_cell(*hc) and reachable[hc]:
                    h_cells.append(hc)
                    h_entries.append((hw.pose_xy, hw.yaw))
            if h_cells:
                h_costs = multi_target_astar_costs_m(safe_grid, start_cell, h_cells)
                for h_xy, h_yaw in h_entries:
                    c_m = h_costs.get(safe_grid.xy_to_cell(h_xy))
                    if c_m is None:
                        continue
                    score, g_s, g_v, n_k, n_u = self._score_viewpoint(
                        h_xy, h_yaw, self.config.lambda_cost * c_m, occupied, explored, q_best, val_2d, ppm, origin, sn_rem
                    )
                    global_cands.append(
                        ViewpointCandidate(
                            kind="historical",
                            pose_xy=h_xy.copy(),
                            yaw=float(h_yaw),
                            goal_xy=h_xy.copy(),
                            cost_m=c_m,
                            j_tar=g_v,
                            j_unc=g_s,
                            score=score,
                            n_known_cells=n_k,
                            n_unknown_hits=n_u,
                        )
                    )

        global_cands.sort(key=lambda c: c.score, reverse=True)
        if not global_cands:
            if len(frs) == 0:
                info = {"step": int(step), "mode": self.config.exploration_mode, "decision": "no_candidates_stop"}
                self.last_decision = info
                return "stop", 0, None, info
            dists = np.linalg.norm(frs - rxy[None, :], axis=1)
            bi = int(np.argmin(dists))
            fb_xy = frs[bi].copy()
            global_cands.append(
                ViewpointCandidate(
                    kind="frontier",
                    pose_xy=fb_xy,
                    yaw=snap_yaw_discrete(math.atan2(fb_xy[1] - rxy[1], fb_xy[0] - rxy[0])),
                    goal_xy=fb_xy,
                    cost_m=float(dists[bi]),
                    score=0.0,
                    frontier_idx=bi,
                )
            )

        best_global = global_cands[0]

        # 4) Bounded <= 6-step Local Active Verification (M-D2 priority) OR Local Re-observation (M-SN/M-D1/M-D2)
        has_near_sus = self.config.use_verify and any(
            float(np.linalg.norm(hyp.centroid_3d[:2] - rxy)) <= self.config.hyp_local_verify_radius_m
            for hyp in self.hyp_mgr.suspected()
        )
        cd_needed = self.config.local_verify_cooldown_steps if has_near_sus else self.config.local_cooldown_steps
        can_try_local = (
            step >= self.config.local_min_step
            and (step - self._last_local_end_step) >= cd_needed
            and (has_near_sus or not self._is_local_pose_cooled(rxy, step))
        )

        best_local: Optional[ViewpointCandidate] = None
        if can_try_local:
            local_cands = self._sample_discrete_local_candidates(
                rxy, h, safe_grid, occupied, explored, q_best, val_2d, sn_rem
            )
            if local_cands:
                top_loc = local_cands[0]
                if has_near_sus and top_loc.j_tar >= self.config.local_verify_min_gain and len(top_loc.actions) > 0:
                    best_local = top_loc
                elif not has_near_sus and len(top_loc.actions) > 0:
                    min_g = self.config.local_sn_min_gain if self.config.is_spatialnav_style else self.config.local_search_min_gain
                    if (
                        top_loc.j_unc >= min_g
                        and top_loc.score >= self.config.local_rel_score_ratio * max(0.0, best_global.score)
                    ):
                        best_local = top_loc

        if best_local is not None:
            is_verify = best_local.kind == "local_verify"
            self.reobs_trigger_count += 1
            if is_verify:
                self.verify_trigger_count += 1
            self.persistence_breaks += 1
            if not is_verify:
                self._local_pose_cooldowns.append((rxy.copy(), int(step) + self.config.local_pose_cooldown_steps))
            self._local_active = True
            self._local_kind = best_local.kind
            self._local_target_xy = best_local.pose_xy.copy()
            self._local_target_yaw = float(best_local.yaw)
            self._local_queue = deque(best_local.actions[: self.config.local_max_actions])
            self._local_budget_remaining = min(self.config.local_max_actions, len(self._local_queue))
            res = self._step_local_exec(rxy, h, safe_grid, step)
            if res is not None:
                act, info = res
                info["decision"] = f"{best_local.kind}_start"
                info["score"] = round(best_local.score, 4)
                info["g_search"] = round(best_local.j_unc, 4)
                info["g_verify"] = round(best_local.j_tar, 4)
                info["plan_len"] = len(best_local.actions)
                self.rank_diff_steps += 1
                self.effective_goal_change_steps += 1
                self.effective_change_on_rank_diff += 1
                self.last_decision = info
                return "local_reobs", act, None, info

        # 5) Fix 4: Explicit Score-Margin Switching Hysteresis J(v_new) - J(v_curr) > delta_switch
        chosen = best_global
        reason = "best_overall"
        abandoned_now = False

        if self._active_goal_xy is not None:
            ref_pt = self._active_probe_xy if self._active_probe_xy is not None else self._active_goal_xy
            dist_to_active = float(np.linalg.norm(rxy - ref_pt))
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
                self.stall_breaks += 1
                self.persistence_breaks += 1
                reason = "stall_switch"
                abandoned_now = True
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
                    rem_gain = matched_active.j_unc + self.config.lambda_v * matched_active.j_tar
                    cooled = (step - self._active_set_step) >= self.config.switch_cooldown_steps
                    if rem_gain < self.config.min_hold_gain:
                        self.persistence_breaks += 1
                        reason = "low_gain_switch"
                    elif cooled and (best_global.score - matched_active.score) > self.config.delta_switch:
                        self.persistence_breaks += 1
                        reason = "hysteresis_margin_switch"
                        abandoned_now = True
                    else:
                        chosen = matched_active
                        reason = "hold_hysteresis"

        switched_goal = (
            self._active_goal_xy is None
            or float(np.linalg.norm(chosen.goal_xy - self._active_goal_xy)) > 0.75
        )
        if switched_goal:
            if self._active_goal_xy is not None:
                self.global_switches += 1
                if abandoned_now:
                    self.abandoned_path_m += self._active_path_accum_m
                # Ping-pong check: switching back within 1.0m of a goal from 1-2 switches ago (A->B->A)
                if any(float(np.linalg.norm(chosen.goal_xy - prev_g)) <= 1.0 for prev_g in list(self._recent_goals)[-2:]):
                    self.ping_pong_switches += 1
                self._recent_goals.append(self._active_goal_xy.copy())
            self._active_goal_xy = chosen.goal_xy.copy()
            self._active_probe_xy = chosen.pose_xy.copy()
            self._active_yaw = float(chosen.yaw)
            self._active_kind = chosen.kind
            self._active_set_step = int(step)
            self._active_path_accum_m = 0.0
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

        nav_goal_xy = chosen.pose_xy if chosen.kind in ("historical", "verify_global") else chosen.goal_xy
        info = {
            "step": int(step),
            "mode": self.config.exploration_mode,
            "decision": f"global_{chosen.kind}",
            "reason": reason,
            "chosen_kind": chosen.kind,
            "chosen_goal_xy": np.round(nav_goal_xy, 3).tolist(),
            "chosen_score": round(chosen.score, 4),
            "chosen_g_search": round(chosen.j_unc, 4),
            "chosen_g_verify": round(chosen.j_tar, 4),
            "chosen_cost_m": round(chosen.cost_m, 3),
            "n_suspected": len(self.hyp_mgr.suspected()),
        }
        self.last_decision = info

        if self.config.global_nav_backend == "astar_lookahead":
            nav_res = self._astar_nav.act(
                rxy, h, nav_goal_xy, obstacle_map, step, stop=False, allow_fallback=True, safe_grid=safe_grid
            )
            return "global_astar", int(nav_res.action), nav_goal_xy, info

        return "global_pointnav", None, nav_goal_xy, info

    def summary_stats(self) -> Dict[str, Any]:
        def _ms(arr: List[float]) -> Dict[str, float]:
            if not arr:
                return {"mean": 0.0, "std": 0.0, "n": 0}
            a = np.asarray(arr, dtype=np.float64)
            return {"mean": round(float(np.mean(a)), 5), "std": round(float(np.std(a)), 5), "n": int(len(a))}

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
            "verify_trigger_count": int(self.verify_trigger_count),
            "reobs_steps_executed": int(self.reobs_steps_executed),
            "reobs_mean_steps_per_trigger": round(
                self.reobs_steps_executed / max(1, self.reobs_trigger_count), 3
            )
            if self.reobs_trigger_count > 0
            else 0.0,
            "verify_recovery_count": int(self.hyp_mgr.verify_recovery_count),
            "false_clue_reject_count": int(self.hyp_mgr.false_clue_reject_count),
            "immediate_confirm_count": int(self.hyp_mgr.immediate_confirm_count),
            "global_switches": int(self.global_switches),
            "switches_per_100_steps": round(100.0 * self.global_switches / max(1, self.explore_steps), 3),
            "ping_pong_switches": int(self.ping_pong_switches),
            "abandoned_path_m": round(float(self.abandoned_path_m), 3),
            "persistence_breaks": int(self.persistence_breaks),
            "stall_breaks": int(self.stall_breaks),
            "score_components": {
                "g_search": _ms(self._comp_g_search),
                "weighted_g_verify": _ms(self._comp_g_verify),
                "weighted_cost": _ms(self._comp_cost),
                "total_score": _ms(self._comp_score),
                "alpha_0": float(self.config.alpha_0),
                "alpha_1": float(self.config.alpha_1),
                "lambda_v": float(self.config.lambda_v),
                "lambda_cost": float(self.config.lambda_cost),
                "delta_switch": float(self.config.delta_switch),
            },
        }
