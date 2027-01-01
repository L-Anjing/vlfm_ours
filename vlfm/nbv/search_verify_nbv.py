"""Search-Verify Decoupled NBV (M-SN, D1-Clean, D2-Clean) — pure 2D BEV Python/NumPy.

Implements the clean Stage-1 Multi-Target Search-Verify architecture:
  - Subsystem A: Unified Global Goal Lifecycle & Stall Escape
      * Single source of truth for goal matching, arrival, suppression, and stall thresholds
      * Stable Frontier identity (probes score viewpoints; never overwrite arrival anchor with receding probe)
      * Stall fallback strictly excludes suppressed frontiers and runs bounded local escape scan
      * Stashes and resumes active global frontier across bounded local maneuvers (with one-shot PointNav reset)
  - Subsystem B: Unified VerificationManager & Real Parallax
      * Immediate early termination of local action queue on hypothesis resolution or physical collision (<0.05 m)
      * Temporary local obstacle marking on unmapped collision cells + unified pose/cluster cooldowns
      * Continuous viewpoint correlation kernel rho(v_new, V_h) (translation + target-centered azimuth Gaussian,
        sigma_phi = 30 deg) with novelty discounting D_i(h) for BOTH positive and negative evidence
      * Strict non-overlapping local_verify (<=3.0 m & <=6 actions) vs remote_verify routing + >=0.55 m clearance
  - Subsystem C: Clean disjoint counters & final-state hypothesis table export for offline GT evaluation.

Modes:
  - "spatialnav_style"   (M-SN): Simplified SpatialNav-style scalar count/diminishing-return baseline
  - "marginal_search"    (D1-Clean): Scalar marginal G_search - lambda_c * C + <=6-step local re-obs +
                                     unified goal lifecycle; VerificationManager disabled.
  - "search_verify_full" (D2-Clean): D1-Clean + decoupled G_verify + unified VerificationManager +
                                     continuous parallax discounting + local/remote verify routing.
"""
from collections import deque
from .branch_semantic import FRESH_SEMANTIC_MODES, select_fresh_semantic_frontier
from .semantic_gain import METHODS, calibration, weights, physical_order, physical_gain, uniform_score, relative_gate
from dataclasses import asdict, dataclass, field
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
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
from vlfm.nbv.target_visibility import (
    estimate_target_footprint_cells,
    predict_target_view_quality,
    ray_target_aware_visible,
)
from vlfm.nbv.trajectory_search import (
    construct_rejoin_trajectory,
    estimate_action_cost,
    evaluate_counterfactual_gain,
    evaluate_instance_gain,
    evaluate_spatial_gain,
    evaluate_trajectory_gain,
    predict_action_trajectory,
    select_rejoin_state,
)

SEARCH_VERIFY_MODES = (
    "spatialnav_style",
    "marginal_search",
    "search_verify_full",
)


@dataclass(frozen=True)
class GoalLifecycleConfig:
    """Single source of truth for global goal matching, arrival, hysteresis, and stall."""
    goal_match_radius_m: float = 0.85
    frontier_arrival_tol_m: float = 0.65
    pose_arrival_tol_m: float = 0.45
    delta_switch: float = 0.15
    min_hold_gain: float = 0.12
    switch_cooldown_steps: int = 4
    max_hold_steps_without_progress: int = 22
    stall_net_disp_m: float = 0.25
    suppress_cooldown_steps: int = 40
    suppress_radius_m: float = 0.75
    escape_scan_steps: int = 4


@dataclass
class ActiveGoalState:
    goal_id: int
    kind: str  # "frontier" | "remote_verify" | "historical"
    anchor_xy: np.ndarray  # stable frontier coordinate or pose coordinate
    probe_xy: np.ndarray  # scored viewpoint coordinate
    yaw: float
    set_step: int
    hold_start_xy: np.ndarray
    hold_start_step: int
    hyp_id: Optional[int] = None
    initial_geo_deficit: float = 0.0


@dataclass(frozen=True)
class SearchVerifyConfig(RefBeliefLiteConfig):
    exploration_mode: str = "search_verify_full"

    # Search & verification weights
    alpha_0: float = 0.50
    alpha_1: float = 3.75
    lambda_v: float = 0.55
    lambda_cost: float = 0.025
    lambda_local_action: float = 0.035

    # M-SN simplified SpatialNav-style parameter
    sn_c_max: float = 5.0

    # Subsystem B: Continuous parallax verification & unified VerificationManager (M-D2)
    n_sectors: int = 6  # kept for backward-compat telemetry
    hyp_assoc_radius_m: float = 1.0
    hyp_confirm_quality: float = 0.55
    hyp_pos_confirm_evidence: float = 0.90  # cumulative novelty-discounted positive evidence
    hyp_neg_reject_evidence: float = 1.05  # cumulative novelty-discounted negative evidence
    parallax_sigma_phi_deg: float = 30.0  # target-centered azimuth Gaussian std
    parallax_sigma_pos_m: float = 1.0  # camera translation correlation std
    hyp_local_verify_radius_m: float = 3.0  # strict non-overlapping boundary: <=3.0m local, >3.0m remote
    max_verify_attempts: int = 2
    verify_cluster_radius_m: float = 2.0
    verify_cluster_max_triggers: int = 2
    verify_cluster_cooldown_steps: int = 30
    verify_min_clearance_m: float = 0.55
    weak_coco_low_conf: float = 0.45
    weak_non_coco_low_conf: float = 0.25

    # Local re-observation / verification budgets & cooldowns
    local_max_actions: int = 6
    local_cooldown_steps: int = 18
    local_verify_cooldown_steps: int = 10
    local_pose_cooldown_steps: int = 35
    local_pose_cooldown_radius_m: float = 1.4
    local_min_step: int = 16
    local_search_min_gain: float = 0.28
    local_verify_min_gain: float = 0.18
    local_sn_min_gain: float = 0.30
    local_rel_score_ratio: float = 0.65
    collision_disp_thresh_m: float = 0.05
    temp_block_ttl_steps: int = 60

    # Subsystem A: Unified goal lifecycle (single source of truth)
    lifecycle: GoalLifecycleConfig = field(default_factory=GoalLifecycleConfig)

    # Convenience mirrors (synced with lifecycle)
    delta_switch: float = 0.15
    min_hold_gain: float = 0.12
    switch_cooldown_steps: int = 4
    arrival_tol_m: float = 0.65
    max_hold_steps_without_progress: int = 22
    stall_net_disp_m: float = 0.25
    suppress_cooldown_steps: int = 40
    suppress_radius_m: float = 0.75

    # Phase 1 & Phase 2 research ablation switches (all default to exact Phase 0 frozen behavior)
    variant_name: str = ""
    semantic_mode: str = ""
    use_target_aware_visibility: bool = False        # D2-VisFix, F1-F3
    spatial_gain_mode: str = "legacy_boundary_10x"   # "legacy_boundary_10x" | "expected_area" (E0-E3, F1-F3)
    ell_unknown_m: float = 1.2                       # E0 expected unknown visibility penetration depth (m)
    use_discrete_action_cost: bool = False           # E1-E3, F1-F3
    lambda_cost_per_action: float = 0.008            # E1-E3, F1-F3 shared cost weight per discrete action
    use_trajectory_gain: bool = False                # E2-E3, F1-F3
    global_prefix_max_actions: int = 10              # E2-E3 bounded near-term prefix actions for global routes
    use_counterfactual_decision: bool = False        # E3, F3 progress-aligned counterfactual local-vs-global
    rejoin_arc_length_m: float = 2.5                 # E3, F3 physical arc length to rejoin state s_rejoin
    counterfactual_tol: float = 1e-4                 # E3, F3 minimum net Delta_J acceptance threshold
    episode_budget_steps: int = 500
    passive_instance_memory: bool = False            # F1 passive multi-view instance memory (zero nav impact)
    verify_gain_mode: str = "legacy_novelty"         # "legacy_novelty" | "quality_marginal" (F2, F3)
    unified_counterfactual_verify: bool = False      # F3 joint pi_0 vs pi_s vs pi_v without verify preemption
    fresh_semantic_mode: str = ""                    # "" | "tiebreak" | "ranking" | "bounded_bonus" (Fresh Global Selection only)
    fresh_sem_radius_m: float = 0.5
    fresh_sem_tiebreak_delta: float = 0.08
    fresh_sem_bonus_beta: float = 0.25

    def __post_init__(self) -> None:
        if self.exploration_mode not in SEARCH_VERIFY_MODES:
            raise ValueError(f"Unsupported search-verify mode: {self.exploration_mode}")
        if self.global_nav_backend not in ("pointnav", "astar_lookahead"):
            raise ValueError(f"Unsupported global_nav_backend: {self.global_nav_backend}")
        if not (1 <= self.local_max_actions <= 6):
            raise ValueError("local_max_actions must be in [1, 6]")
        if self.sn_c_max <= 1.0:
            raise ValueError("sn_c_max must be > 1.0")
        if self.spatial_gain_mode not in ("legacy_boundary_10x", "expected_area"):
            raise ValueError(f"Unsupported spatial_gain_mode: {self.spatial_gain_mode}")
        if self.verify_gain_mode not in ("legacy_novelty", "quality_marginal"):
            raise ValueError(f"Unsupported verify_gain_mode: {self.verify_gain_mode}")
        if self.fresh_semantic_mode not in FRESH_SEMANTIC_MODES:
            raise ValueError(f"Unsupported fresh_semantic_mode: {self.fresh_semantic_mode}")

    @classmethod
    def from_variant(cls, variant: str, global_nav: str = "pointnav", **overrides: Any) -> "SearchVerifyConfig":
        """Construct an explicit, reproducible ablation config for Phase 1 & Phase 2."""
        v = variant.strip().lower()
        presets: Dict[str, Dict[str, Any]] = {
            "d2_visfix": dict(
                exploration_mode="search_verify_full",
                use_target_aware_visibility=True,
            ),
            "e0_off": dict(
                exploration_mode="marginal_search",
                spatial_gain_mode="expected_area",
                local_min_step=999999,
            ),
            "e0_on": dict(
                exploration_mode="marginal_search",
                spatial_gain_mode="expected_area",
            ),
            "expected_area_nosem": dict(
                exploration_mode="marginal_search",
                spatial_gain_mode="expected_area",
                alpha_0=0.50,
                alpha_1=0.0,
            ),
            "expected_area_uniform": dict(
                exploration_mode="marginal_search",
                spatial_gain_mode="expected_area",
                alpha_0=1.00,
                alpha_1=0.0,
            ),
            "fresh_sem_tiebreak": dict(
                exploration_mode="marginal_search",
                spatial_gain_mode="expected_area",
                alpha_0=1.00,
                alpha_1=0.0,
                fresh_semantic_mode="tiebreak",
            ),
            "fresh_sem_ranking": dict(
                exploration_mode="marginal_search",
                spatial_gain_mode="expected_area",
                alpha_0=1.00,
                alpha_1=0.0,
                fresh_semantic_mode="ranking",
            ),
            "fresh_sem_bounded_bonus": dict(
                exploration_mode="marginal_search",
                spatial_gain_mode="expected_area",
                alpha_0=1.00,
                alpha_1=0.0,
                fresh_semantic_mode="bounded_bonus",
            ),
            "e1": dict(
                exploration_mode="marginal_search",
                spatial_gain_mode="expected_area",
                use_discrete_action_cost=True,
            ),
            "e2": dict(
                exploration_mode="marginal_search",
                spatial_gain_mode="expected_area",
                use_discrete_action_cost=True,
                use_trajectory_gain=True,
            ),
            "e3": dict(
                exploration_mode="marginal_search",
                spatial_gain_mode="expected_area",
                use_discrete_action_cost=True,
                use_trajectory_gain=True,
                use_counterfactual_decision=True,
            ),
            "f1": dict(
                exploration_mode="marginal_search",
                spatial_gain_mode="expected_area",
                use_discrete_action_cost=True,
                use_trajectory_gain=True,
                use_counterfactual_decision=True,
                use_target_aware_visibility=True,
                passive_instance_memory=True,
            ),
            "f2": dict(
                exploration_mode="search_verify_full",
                spatial_gain_mode="expected_area",
                use_discrete_action_cost=True,
                use_trajectory_gain=True,
                use_counterfactual_decision=True,
                use_target_aware_visibility=True,
                verify_gain_mode="quality_marginal",
            ),
            "f3": dict(
                exploration_mode="search_verify_full",
                spatial_gain_mode="expected_area",
                use_discrete_action_cost=True,
                use_trajectory_gain=True,
                use_counterfactual_decision=True,
                use_target_aware_visibility=True,
                verify_gain_mode="quality_marginal",
                unified_counterfactual_verify=True,
            ),
        }
        if v in ("random_reobs", "geometry_only_reobs", "binary_coverage_reobs", "multiplicative_reobs"):
            presets[v] = presets["expected_area_uniform"].copy()
        if v in METHODS:
            presets[v] = dict(exploration_mode="marginal_search", spatial_gain_mode="expected_area",
                              semantic_mode=METHODS[v][1])
        if v not in presets:
            raise ValueError(f"Unknown VLFM_SV_VARIANT '{variant}'. Valid: {sorted(presets.keys())}")
        kw: Dict[str, Any] = dict(presets[v], global_nav_backend=global_nav, variant_name=v)
        kw.update(overrides)
        return cls(**kw)

    @classmethod
    def from_env(cls) -> "SearchVerifyConfig":
        global_nav = os.environ.get("VLFM_NBV_GLOBAL_NAV", "pointnav").strip().lower()
        env_overrides: Dict[str, Any] = {}
        for env_k, field_k in [
            ("VLFM_SV_ALPHA_0", "alpha_0"),
            ("VLFM_SV_ALPHA_1", "alpha_1"),
            ("VLFM_SV_LAMBDA_V", "lambda_v"),
            ("VLFM_SV_LAMBDA_COST", "lambda_cost"),
            ("VLFM_SV_DELTA_SWITCH", "delta_switch"),
            ("VLFM_SV_ELL_UNKNOWN", "ell_unknown_m"),
            ("VLFM_SV_LAMBDA_ACT", "lambda_cost_per_action"),
        ]:
            if os.environ.get(env_k):
                env_overrides[field_k] = float(os.environ[env_k])
        if "delta_switch" in env_overrides:
            env_overrides["lifecycle"] = GoalLifecycleConfig(delta_switch=float(env_overrides["delta_switch"]))
        if os.environ.get("VLFM_SV_DISABLE_LOCAL_REOBS", "0").strip().lower() in ("1", "true", "yes", "on"):
            env_overrides["local_min_step"] = 999999
        if os.environ.get("VLFM_SV_F1_DISABLE_CF", "0").strip().lower() in ("1", "true", "yes", "on"):
            env_overrides["use_counterfactual_decision"] = False

        variant = os.environ.get("VLFM_SV_VARIANT", "").strip().lower()
        if variant:
            return cls.from_variant(variant, global_nav=global_nav, **env_overrides)

        mode = os.environ.get("VLFM_EXPLORATION_MODE", "search_verify_full").strip().lower()
        kwargs: Dict[str, Any] = dict(exploration_mode=mode, global_nav_backend=global_nav)
        kwargs.update(env_overrides)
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
        return self.exploration_mode == "search_verify_full" and not self.passive_instance_memory

    @property
    def track_instance_memory(self) -> bool:
        """True in D2/F2/F3 (active verification) AND F1 (passive instance memory)."""
        return self.exploration_mode == "search_verify_full" or self.passive_instance_memory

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
        return True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def azimuth_angle(hyp_xy: Sequence[float], cam_xy: Sequence[float]) -> float:
    """Target-centered viewing azimuth phi in [-pi, pi] from hypothesis toward camera."""
    return float(math.atan2(float(cam_xy[1]) - float(hyp_xy[1]), float(cam_xy[0]) - float(hyp_xy[0])))


def azimuth_sector(hyp_xy: Sequence[float], cam_xy: Sequence[float], n_sectors: int = 6) -> int:
    """Discrete sector helper retained for telemetry compatibility."""
    psi = azimuth_angle(hyp_xy, cam_xy)
    norm = (psi + math.pi) / (2.0 * math.pi)
    return int(math.floor(norm * n_sectors)) % n_sectors


def viewpoint_correlation(
    cam_xy: Sequence[float],
    phi: float,
    prior_views: Sequence[Tuple[np.ndarray, float]],
    sigma_phi_rad: float,
    sigma_pos_m: float,
) -> float:
    """Continuous viewpoint correlation rho(v_new, V_h) in [0, 1].

    Combines target-centered azimuth Gaussian K(phi_v, phi_i) = exp(-d_ang^2 / (2*sigma_phi^2))
    with camera translation baseline exp(-||p_v - p_i||^2 / (2*sigma_pos^2)).
    Stationary consecutive views yield rho = 1.0 (zero novelty discount D = 0.0).
    """
    if not prior_views:
        return 0.0
    p = np.asarray(cam_xy, dtype=float).reshape(2)
    inv_2s_phi = 0.5 / max(sigma_phi_rad, 1e-6) ** 2
    inv_2s_pos = 0.5 / max(sigma_pos_m, 1e-6) ** 2
    max_rho = 0.0
    for p_prev, phi_prev in prior_views:
        d_ang = _wrap_angle(phi - phi_prev)
        d_pos2 = float(np.sum((p - p_prev) ** 2))
        rho = math.exp(-d_ang * d_ang * inv_2s_phi) * math.exp(-d_pos2 * inv_2s_pos)
        if rho > max_rho:
            max_rho = rho
    return float(max(0.0, min(1.0, max_rho)))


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


def compute_clearance_map_m(occupied: np.ndarray, ppm: float) -> np.ndarray:
    """Euclidean distance (meters) from every cell to nearest occupied cell."""
    free_u8 = (~np.asarray(occupied, dtype=bool)).astype(np.uint8)
    if not np.any(occupied):
        return np.full(occupied.shape, 99.0, dtype=np.float32)
    dist_px = cv2.distanceTransform(free_u8, cv2.DIST_L2, 5)
    return (dist_px / max(float(ppm), 1e-6)).astype(np.float32)


@dataclass
class TargetHypothesis:
    hyp_id: int
    centroid_3d: np.ndarray
    status: str  # "SUSPECTED" | "CONFIRMED" | "REJECTED"
    first_step: int
    last_pos_step: int
    pos_views: List[Tuple[np.ndarray, float]] = field(default_factory=list)
    neg_views: List[Tuple[np.ndarray, float]] = field(default_factory=list)
    pos_qualities: List[float] = field(default_factory=list)
    neg_qualities: List[float] = field(default_factory=list)
    cloud_xy: Optional[np.ndarray] = None
    pos_evidence: float = 0.0
    neg_evidence: float = 0.0
    positive_views: int = 1
    negative_views: int = 0
    max_conf: float = 0.0
    max_pos_quality: float = 0.0
    weight: float = 1.0
    was_initially_suspected: bool = True
    confirm_step: Optional[int] = None
    reject_step: Optional[int] = None
    verify_attempts: int = 0
    last_verify_step: int = -999
    source: str = "rgb"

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
            "pos_evidence": round(float(self.pos_evidence), 4),
            "neg_evidence": round(float(self.neg_evidence), 4),
            "max_conf": round(float(self.max_conf), 4),
            "max_pos_quality": round(float(self.max_pos_quality), 4),
            "was_initially_suspected": bool(self.was_initially_suspected),
            "verify_attempts": int(self.verify_attempts),
            "weight": float(self.weight),
            "source": self.source,
        }


class VerificationManager:
    """Unified two-tier hypothesis lifecycle, continuous parallax evidence, and verify routing."""

    def __init__(self, config: SearchVerifyConfig) -> None:
        self.config = config
        self._sigma_phi_rad = math.radians(float(config.parallax_sigma_phi_deg))
        self._sigma_pos_m = float(config.parallax_sigma_pos_m)
        self.reset()

    def reset(self) -> None:
        self.hypotheses: List[TargetHypothesis] = []
        self._next_id: int = 0
        self.immediate_confirm_count: int = 0
        # Unified cluster anti-starvation tracker: list of (zone_xy, count, cooldown_until_step)
        self._cluster_log: List[Tuple[np.ndarray, int, int]] = []

    def suspected(self) -> List[TargetHypothesis]:
        return [h for h in self.hypotheses if h.status == "SUSPECTED" and h.weight > 0.0]

    def confirmed(self) -> List[TargetHypothesis]:
        return [h for h in self.hypotheses if h.status == "CONFIRMED"]

    def eligible_suspected(self, step: int) -> List[TargetHypothesis]:
        """Suspected hypotheses eligible for active verification (attempts < cap & cluster not cooled)."""
        out = []
        for h in self.suspected():
            if h.verify_attempts >= self.config.max_verify_attempts:
                continue
            if self.is_cluster_cooled(h.centroid_3d[:2], step):
                continue
            out.append(h)
        return out

    def get_hypothesis(self, hyp_id: Optional[int]) -> Optional[TargetHypothesis]:
        if hyp_id is None:
            return None
        for h in self.hypotheses:
            if h.hyp_id == hyp_id:
                return h
        return None

    def is_cluster_cooled(self, xy: Sequence[float], step: int) -> bool:
        p = np.asarray(xy, dtype=float).reshape(2)
        self._cluster_log = [(z, c, exp) for (z, c, exp) in self._cluster_log if exp > step]
        for z, c, _ in self._cluster_log:
            if float(np.linalg.norm(p - z)) <= self.config.verify_cluster_radius_m and c >= self.config.verify_cluster_max_triggers:
                return True
        return False

    def record_verify_attempt(self, hyp_id: Optional[int], step: int) -> None:
        h = self.get_hypothesis(hyp_id)
        if h is None:
            return
        h.verify_attempts += 1
        h.last_verify_step = int(step)
        hxy = h.centroid_3d[:2].copy()
        self._cluster_log = [(z, c, exp) for (z, c, exp) in self._cluster_log if exp > step]
        for idx, (z, c, _exp) in enumerate(self._cluster_log):
            if float(np.linalg.norm(hxy - z)) <= self.config.verify_cluster_radius_m:
                self._cluster_log[idx] = (z, c + 1, int(step) + self.config.verify_cluster_cooldown_steps)
                return
        self._cluster_log.append((hxy, 1, int(step) + self.config.verify_cluster_cooldown_steps))

    @property
    def verify_recovery_count(self) -> int:
        """Clean final-state count: started SUSPECTED and currently CONFIRMED."""
        return sum(1 for h in self.hypotheses if h.status == "CONFIRMED" and h.was_initially_suspected)

    @property
    def false_clue_reject_count(self) -> int:
        """Clean final-state count: currently REJECTED (reactivated hypotheses NEVER retain a count)."""
        return sum(1 for h in self.hypotheses if h.status == "REJECTED")

    def export_final_hypotheses(self) -> List[Dict[str, Any]]:
        return [h.to_dict() for h in self.hypotheses]

    def _find_match(self, centroid_3d: np.ndarray) -> Optional[TargetHypothesis]:
        best_h: Optional[TargetHypothesis] = None
        best_d = float("inf")
        for h in self.hypotheses:
            d = float(np.linalg.norm(centroid_3d - h.centroid_3d))
            if d <= self.config.hyp_assoc_radius_m and d < best_d:
                best_d = d
                best_h = h
        return best_h

    def _predict_view_q(
        self,
        target_xy: Sequence[float],
        cam_xy: Sequence[float],
        cam_yaw: float,
        occupied: Optional[np.ndarray],
        ppm: float,
        origin: int,
        cloud_xy: Optional[np.ndarray] = None,
    ) -> float:
        if self.config.use_target_aware_visibility:
            return predict_target_view_quality(
                target_xy,
                cam_xy,
                cam_yaw,
                self.config.sensor,
                occupied=occupied,
                ppm=ppm,
                origin=origin,
                cloud_points_xy=cloud_xy,
            )
        return predict_single_view_quality(
            target_xy, cam_xy, cam_yaw, self.config.sensor, occupied=occupied, ppm=ppm, origin=origin
        )

    @staticmethod
    def _merge_cloud_xy(existing: Optional[np.ndarray], new_pts: Optional[np.ndarray], max_pts: int = 32) -> Optional[np.ndarray]:
        if new_pts is None or len(new_pts) == 0:
            return existing
        arr = np.asarray(new_pts, dtype=float).reshape(-1, 2)
        if existing is not None and len(existing) > 0:
            arr = np.vstack([existing, arr])
        if len(arr) > max_pts:
            idx = np.linspace(0, len(arr) - 1, max_pts, dtype=int)
            arr = arr[idx]
        return arr.copy()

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
        cloud_points_xy: Optional[np.ndarray] = None,
    ) -> Tuple[TargetHypothesis, bool]:
        """Ingest a target clue using continuous parallax novelty discounting (no time shortcuts)."""
        c3 = np.asarray(centroid_3d, dtype=float).reshape(3)
        cxy = np.asarray(cam_xy, dtype=float).reshape(2)
        matched = self._find_match(c3)
        eff_cloud = self._merge_cloud_xy(matched.cloud_xy if matched is not None else None, cloud_points_xy)
        q_view = self._predict_view_q(c3[:2], cxy, cam_yaw, occupied, ppm, origin, cloud_xy=eff_cloud)
        if q_view <= 0.0:
            dist = float(np.linalg.norm(c3[:2] - cxy))
            q_view = max(0.05, min(0.45, math.exp(-0.5 * ((dist - self.config.sensor.optimal_range_m) / 1.5) ** 2)))

        if matched is not None:
            matched.cloud_xy = eff_cloud
            phi = azimuth_angle(matched.centroid_3d[:2], cxy)
            matched.max_conf = max(matched.max_conf, float(conf))
            matched.max_pos_quality = max(matched.max_pos_quality, q_view)
            matched.last_pos_step = int(step)

            if matched.status == "CONFIRMED":
                rho = viewpoint_correlation(cxy, phi, matched.pos_views, self._sigma_phi_rad, self._sigma_pos_m)
                d_nov = 1.0 - rho
                if d_nov > 0.05:
                    n = matched.positive_views
                    matched.centroid_3d = (matched.centroid_3d * n + c3) / float(n + 1)
                    matched.positive_views = n + 1
                    matched.pos_views.append((cxy.copy(), phi))
                    matched.pos_qualities.append(float(q_view))
                matched.weight = 0.0
                return matched, False

            if matched.status == "REJECTED":
                # Reactivate on strong high-quality evidence (cleanly clears reject_step)
                if is_high_tier and q_view >= self.config.hyp_confirm_quality:
                    matched.status = "CONFIRMED"
                    matched.weight = 0.0
                    matched.reject_step = None
                    matched.confirm_step = int(step)
                    matched.centroid_3d = c3.copy()
                    matched.pos_views.append((cxy.copy(), phi))
                    matched.pos_qualities.append(float(q_view))
                    matched.positive_views += 1
                    matched.pos_evidence += q_view
                    return matched, True
                return matched, False

            # Status == "SUSPECTED": apply continuous parallax novelty discount D_i(h) = 1 - max_j rho(v_i, v_j)
            rho = viewpoint_correlation(cxy, phi, matched.pos_views, self._sigma_phi_rad, self._sigma_pos_m)
            d_nov = max(0.0, 1.0 - rho)
            if d_nov > 1e-4:
                matched.pos_evidence += q_view * d_nov
            if d_nov >= 0.15:
                n = matched.positive_views
                matched.centroid_3d = (matched.centroid_3d * n + c3) / float(n + 1)
                matched.positive_views = n + 1
                matched.pos_views.append((cxy.copy(), phi))
                matched.pos_qualities.append(float(q_view))

            # Strict promotion: either high-tier clear view, OR real-parallax accumulated evidence
            # with high-tier or clear quality (stationary frames have d_nov == 0 and CANNOT promote)
            can_confirm = (
                (is_high_tier and q_view >= self.config.hyp_confirm_quality)
                or (
                    matched.pos_evidence >= self.config.hyp_pos_confirm_evidence
                    and (is_high_tier or matched.max_pos_quality >= self.config.hyp_confirm_quality)
                )
            )
            if can_confirm:
                matched.status = "CONFIRMED"
                matched.weight = 0.0
                matched.confirm_step = int(step)
                return matched, True
            return matched, False

        # New hypothesis
        phi0 = azimuth_angle(c3[:2], cxy)
        if is_high_tier and q_view >= self.config.hyp_confirm_quality:
            hyp = TargetHypothesis(
                hyp_id=self._next_id,
                centroid_3d=c3.copy(),
                status="CONFIRMED",
                first_step=int(step),
                last_pos_step=int(step),
                pos_views=[(cxy.copy(), phi0)],
                pos_qualities=[float(q_view)],
                cloud_xy=eff_cloud,
                pos_evidence=float(q_view),
                positive_views=1,
                max_conf=float(conf),
                max_pos_quality=float(q_view),
                weight=0.0,
                was_initially_suspected=False,
                confirm_step=int(step),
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
            pos_views=[(cxy.copy(), phi0)],
            pos_qualities=[float(q_view)],
            cloud_xy=eff_cloud,
            pos_evidence=float(q_view),
            positive_views=1,
            max_conf=float(conf),
            max_pos_quality=float(q_view),
            weight=1.0,
            was_initially_suspected=True,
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
        """Novelty-discounted negative exclusion: E_h^- += Q_i(h) * D_i(h) * I[NO_DET]."""
        cxy = np.asarray(cam_xy, dtype=float).reshape(2)
        rejected_now = 0
        for h in self.hypotheses:
            if h.status != "SUSPECTED" or h.last_pos_step == int(step):
                continue
            q_now = self._predict_view_q(
                h.centroid_3d[:2], cxy, cam_yaw, occupied, ppm, origin, cloud_xy=h.cloud_xy
            )
            if q_now < self.config.hyp_confirm_quality:
                continue
            phi = azimuth_angle(h.centroid_3d[:2], cxy)
            rho = viewpoint_correlation(cxy, phi, h.neg_views, self._sigma_phi_rad, self._sigma_pos_m)
            d_nov = max(0.0, 1.0 - rho)
            if d_nov > 1e-4:
                h.neg_evidence += q_now * d_nov
            if d_nov >= 0.15 or not h.neg_views:
                h.negative_views += 1
                h.neg_views.append((cxy.copy(), phi))
                h.neg_qualities.append(float(q_now))
            if h.neg_evidence >= self.config.hyp_neg_reject_evidence:
                h.status = "REJECTED"
                h.weight = 0.0
                h.reject_step = int(step)
                rejected_now += 1
        return rejected_now

    def evaluate_verify_gain(
        self,
        cam_xy: Sequence[float],
        cam_yaw: float,
        occupied: Optional[np.ndarray] = None,
        ppm: float = 20.0,
        origin: int = 500,
        step: Optional[int] = None,
        allowed_hyp_ids: Optional[Set[int]] = None,
    ) -> Tuple[float, Optional[int]]:
        """Compute G_verify(v): legacy Q_pred*(1-max_rho) or F2 quality_marginal max(0, Q_pred - max_i Q_i*rho)."""
        cxy = np.asarray(cam_xy, dtype=float).reshape(2)
        total = 0.0
        best_hyp_id: Optional[int] = None
        best_contrib = 0.0
        pool = self.eligible_suspected(step) if step is not None else self.suspected()
        quality_marginal = self.config.verify_gain_mode == "quality_marginal"
        inv_2s_phi = 0.5 / max(self._sigma_phi_rad, 1e-6) ** 2
        inv_2s_pos = 0.5 / max(self._sigma_pos_m, 1e-6) ** 2

        for h in pool:
            if allowed_hyp_ids is not None and h.hyp_id not in allowed_hyp_ids:
                continue
            q_hat = self._predict_view_q(
                h.centroid_3d[:2], cxy, cam_yaw, occupied, ppm, origin, cloud_xy=h.cloud_xy
            )
            if q_hat <= 0.0:
                continue
            phi = azimuth_angle(h.centroid_3d[:2], cxy)
            all_views = h.pos_views + h.neg_views
            if quality_marginal:
                all_qs = list(h.pos_qualities) + list(h.neg_qualities)
                if len(all_qs) < len(all_views):
                    all_qs.extend([float(h.max_pos_quality)] * (len(all_views) - len(all_qs)))
                max_eff_prior = 0.0
                for (p_prev, phi_prev), q_prev in zip(all_views, all_qs):
                    d_ang = _wrap_angle(phi - phi_prev)
                    d_pos2 = float(np.sum((cxy - p_prev) ** 2))
                    rho_i = math.exp(-d_ang * d_ang * inv_2s_phi) * math.exp(-d_pos2 * inv_2s_pos)
                    eff = float(q_prev) * rho_i
                    if eff > max_eff_prior:
                        max_eff_prior = eff
                contrib = float(h.weight) * max(0.0, q_hat - max_eff_prior)
            else:
                rho = viewpoint_correlation(cxy, phi, all_views, self._sigma_phi_rad, self._sigma_pos_m)
                d_nov = max(0.0, 1.0 - rho)
                contrib = float(h.weight) * q_hat * d_nov
            if contrib <= 0.0:
                continue
            total += contrib
            if contrib > best_contrib:
                best_contrib = contrib
                best_hyp_id = h.hyp_id
        return float(total), best_hyp_id

    def split_local_vs_remote_hypotheses(
        self, robot_xy: np.ndarray, step: int
    ) -> Tuple[Set[int], List[TargetHypothesis]]:
        """Strict non-overlapping partition: <=3.0m -> local_verify, >3.0m -> remote_verify."""
        local_ids: Set[int] = set()
        remote_hyps: List[TargetHypothesis] = []
        for h in self.eligible_suspected(step):
            d = float(np.linalg.norm(h.centroid_3d[:2] - robot_xy))
            if d <= self.config.hyp_local_verify_radius_m:
                local_ids.add(h.hyp_id)
            else:
                remote_hyps.append(h)
        return local_ids, remote_hyps

    def generate_remote_verify_probes(
        self,
        remote_hyps: Sequence[TargetHypothesis],
        occupied: np.ndarray,
        safe_grid: SafeGrid,
        reachable: np.ndarray,
        clearance_m: np.ndarray,
    ) -> List[Tuple[np.ndarray, float, np.ndarray, int]]:
        """Sample safe remote_verify poses (>=0.55m clearance) strictly for >3.0m hypotheses."""
        probes: List[Tuple[np.ndarray, float, np.ndarray, int]] = []
        min_clr = float(self.config.verify_min_clearance_m)
        for hyp in remote_hyps:
            hxy = hyp.centroid_3d[:2]
            all_views = hyp.pos_views + hyp.neg_views
            taken = 0
            for sec_i in range(self.config.n_sectors):
                ang = -math.pi + (sec_i + 0.5) * (2.0 * math.pi / self.config.n_sectors)
                cand_xy = hxy + 1.6 * np.array([math.cos(ang), math.sin(ang)], dtype=float)
                cc = safe_grid.xy_to_cell(cand_xy)
                if not (safe_grid.is_safe_cell(*cc) and reachable[cc]):
                    continue
                if float(clearance_m[cc]) < min_clr:
                    continue
                rho = viewpoint_correlation(cand_xy, ang, all_views, self._sigma_phi_rad, self._sigma_pos_m)
                if (1.0 - rho) < 0.25:
                    continue
                h_rc = safe_grid.xy_to_cell(hxy)
                if self.config.use_target_aware_visibility:
                    owned = estimate_target_footprint_cells(
                        hxy, occupied, safe_grid.ppm, safe_grid.origin, cloud_points_xy=hyp.cloud_xy
                    )
                    vis_ok, _ = ray_target_aware_visible(occupied, cc, h_rc, target_owned_cells=owned)
                    if not vis_ok:
                        continue
                elif not ray_clear_of_obstacles(occupied, cc, h_rc):
                    continue
                aim_yaw = snap_yaw_discrete(math.atan2(hxy[1] - cand_xy[1], hxy[0] - cand_xy[0]))
                probes.append((cand_xy, aim_yaw, cand_xy.copy(), hyp.hyp_id))
                taken += 1
                if taken >= 2 or len(probes) >= 4:
                    break
            if len(probes) >= 4:
                break
        return probes


# Backward-compatible alias for tests/imports
HypothesisManager = VerificationManager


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
    """2D raycast computing scalar marginal search gain G_search(v) or M-SN gain."""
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
    """Unified planner for M-SN (spatialnav_style), D1-Clean (marginal_search), D2-Clean (search_verify_full)."""

    def __init__(
        self,
        config: SearchVerifyConfig,
        map_size: int = 1000,
        ppm: float = 20.0,
    ) -> None:
        self.config = config
        self.lc = GoalLifecycleConfig(
            goal_match_radius_m=config.lifecycle.goal_match_radius_m,
            frontier_arrival_tol_m=config.arrival_tol_m if config.arrival_tol_m != 0.65 else config.lifecycle.frontier_arrival_tol_m,
            pose_arrival_tol_m=config.lifecycle.pose_arrival_tol_m,
            delta_switch=config.delta_switch if config.delta_switch != 0.15 else config.lifecycle.delta_switch,
            min_hold_gain=config.min_hold_gain if config.min_hold_gain != 0.12 else config.lifecycle.min_hold_gain,
            switch_cooldown_steps=config.switch_cooldown_steps if config.switch_cooldown_steps != 4 else config.lifecycle.switch_cooldown_steps,
            max_hold_steps_without_progress=config.max_hold_steps_without_progress if config.max_hold_steps_without_progress != 22 else config.lifecycle.max_hold_steps_without_progress,
            stall_net_disp_m=config.stall_net_disp_m if config.stall_net_disp_m != 0.25 else config.lifecycle.stall_net_disp_m,
            suppress_cooldown_steps=config.suppress_cooldown_steps if config.suppress_cooldown_steps != 40 else config.lifecycle.suppress_cooldown_steps,
            suppress_radius_m=config.suppress_radius_m if config.suppress_radius_m != 0.75 else config.lifecycle.suppress_radius_m,
            escape_scan_steps=config.lifecycle.escape_scan_steps,
        )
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
        self.verify_mgr = VerificationManager(config)
        self.hyp_mgr = self.verify_mgr  # backward-compatible attribute alias
        self.reset()

    def reset(self) -> None:
        self.spatial_map.reset()
        if getattr(self, "representation", None) is not None:
            self.representation.reset()
        if self.config.variant_name in ("random_reobs", "geometry_only_reobs", "binary_coverage_reobs", "multiplicative_reobs"):
            self.selection_rng = np.random.default_rng(int(os.getenv("LOCAL_SELECTION_SEED", "100")))
        self._astar_nav.reset()
        self.verify_mgr.reset()

        self._sn_score = np.ones((self.map_size, self.map_size), dtype=np.float32)

        # Fallback-only historical waypoints
        self.historical_waypoints: List[HistoricalWaypoint] = []
        self._last_hist_step: int = -1
        self._hist_align_active: bool = False
        self._hist_align_yaw: float = 0.0
        self._hist_align_budget: int = 0

        # Subsystem A: Unified active global goal & stash-resume state
        self._next_goal_id: int = 1
        self._active_goal: Optional[ActiveGoalState] = None
        self._stashed_goal: Optional[ActiveGoalState] = None
        self._need_pointnav_reset: bool = False
        self._prev_robot_xy: Optional[np.ndarray] = None
        self._suppressed: List[Tuple[np.ndarray, int]] = []
        self._recent_goals: deque = deque(maxlen=4)
        self._escape_scan_remaining: int = 0

        # Subsystem B: Local re-observation / verification state & collision memory
        self._local_active: bool = False
        self._local_kind: str = "local_reobs"
        self._local_target_xy: Optional[np.ndarray] = None
        self._local_target_yaw: float = 0.0
        self._local_target_hyp_id: Optional[int] = None
        self._local_queue: deque = deque()
        self._local_budget_remaining: int = 0
        self._local_last_cmd_act: Optional[int] = None
        self._local_last_cmd_xy: Optional[np.ndarray] = None
        self._local_last_cmd_yaw: float = 0.0
        self._last_local_end_step: int = -999
        self._local_pose_cooldowns: List[Tuple[np.ndarray, int]] = []
        # Temporary blocked local obstacle cells: list of (world_xy, expire_step)
        self._temp_blocked_pts: List[Tuple[np.ndarray, int]] = []

        # Shadow VLFM read-only audit
        self._shadow_vlfm_last_value: float = float("-inf")
        self._shadow_vlfm_last_frontier: Optional[np.ndarray] = None

        # Disjoint online telemetry counters
        self.explore_steps: int = 0
        self.rank_diff_steps: int = 0
        self.effective_goal_change_steps: int = 0
        self.effective_change_on_rank_diff: int = 0
        self.hist_waypoint_selected_count: int = 0
        self.hist_waypoint_steps: int = 0
        self.search_reobs_trigger_count: int = 0
        self.verify_trigger_count: int = 0
        self.search_reobs_steps_executed: int = 0
        self.verify_steps_executed: int = 0
        self.remote_verify_steps: int = 0
        self.persistence_breaks: int = 0
        self.stall_breaks: int = 0
        self.global_switches: int = 0
        self.ping_pong_switches: int = 0
        self.abandoned_path_m: float = 0.0
        self._active_path_accum_m: float = 0.0
        self._comp_g_search: List[float] = []
        self._comp_g_verify: List[float] = []
        self._comp_cost: List[float] = []
        self._comp_score: List[float] = []
        self.last_decision: Dict[str, Any] = {}

    @property
    def reobs_trigger_count(self) -> int:
        return int(self.search_reobs_trigger_count)

    @property
    def reobs_steps_executed(self) -> int:
        return int(self.search_reobs_steps_executed)

    @property
    def _active_goal_xy(self) -> Optional[np.ndarray]:
        return self._active_goal.anchor_xy if self._active_goal is not None else None

    @property
    def sn_remain(self) -> np.ndarray:
        return np.clip((self.config.sn_c_max - self._sn_score) / max(self.config.sn_c_max - 1.0, 1e-6), 0.0, 1.0)

    def set_discovered_suppression(self, centers_xy: Sequence[Sequence[float]], radius_m: float = 1.0) -> None:
        return  # Instance-level suppression NEVER zeroes Q_best(q).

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

    def _apply_temp_blocked_to_safe_grid(self, safe_grid: SafeGrid, step: int) -> None:
        self._temp_blocked_pts = [(p, exp) for (p, exp) in self._temp_blocked_pts if exp > step]
        rad = max(2, int(round(0.20 * safe_grid.ppm)))
        for p, _ in self._temp_blocked_pts:
            ci, cj = safe_grid.xy_to_cell(p)
            r0, r1 = max(0, ci - rad), min(safe_grid.size, ci + rad + 1)
            c0, c1 = max(0, cj - rad), min(safe_grid.size, cj + rad + 1)
            if r0 < r1 and c0 < c1:
                safe_grid.safe[r0:r1, c0:c1] = False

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

        if self.config.semantic_mode:
            before = self.spatial_map.b_sp.sum(dtype=float)
        c_view = self.spatial_map.update(
            robot_xy=robot_xy,
            heading=heading,
            occupied=occ,
            explored=exp,
            sensor_params=sensor_params,
            origin=origin,
        )

        if getattr(self, "representation", None) is not None:
            self.representation.observe(self.spatial_map, step)
        if self.config.semantic_mode:
            self.observation_gain = float(self.spatial_map.b_sp.sum(dtype=float) - before) / self.spatial_map.ppm**2
        if self.config.is_spatialnav_style:
            self._update_sn_score(robot_xy, heading, occ, exp, origin, sensor_params)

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
        """Two-tier clue ingestion + negative-view update (active in D2/F2/F3 and passive in F1)."""
        if not self.config.track_instance_memory:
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
                    hyp, is_conf = self.verify_mgr.ingest_clue(
                        c3, float(conf), cam_xy, cam_yaw, int(step),
                        is_high_tier=True, occupied=occ, ppm=self.ppm, origin=origin,
                        source="rgb", cloud_points_xy=pts[:, :2],
                    )
                    if is_conf:
                        newly_confirmed.append((hyp.centroid_3d.copy(), float(hyp.max_conf)))

        for c3, conf, src in weak_centroids:
            hyp, is_conf = self.verify_mgr.ingest_clue(
                c3, float(conf), cam_xy, cam_yaw, int(step),
                is_high_tier=False, occupied=occ, ppm=self.ppm, origin=origin, source=src
            )
            if is_conf:
                newly_confirmed.append((hyp.centroid_3d.copy(), float(hyp.max_conf)))

        self.verify_mgr.update_negative_observations(cam_xy, cam_yaw, int(step), occ, self.ppm, origin)

        # Subsystem B: Immediate early termination of local_verify queue if target hyp resolved
        if self.config.use_verify and self._local_active and self._local_kind == "local_verify":
            h_tgt = self.verify_mgr.get_hypothesis(self._local_target_hyp_id)
            if h_tgt is None or h_tgt.status != "SUSPECTED":
                self._finish_local_maneuver(int(step))

        return newly_confirmed

    def _is_suppressed(self, xy: np.ndarray, step: int) -> bool:
        self._suppressed = [(p, e) for (p, e) in self._suppressed if e > step]
        return any(float(np.linalg.norm(xy - p)) <= self.lc.suppress_radius_m for p, _ in self._suppressed)

    def _suppress(self, xy: np.ndarray, step: int) -> None:
        self._suppressed.append((xy.copy(), int(step) + self.lc.suppress_cooldown_steps))

    def _is_local_pose_cooled(self, xy: np.ndarray, step: int) -> bool:
        self._local_pose_cooldowns = [(p, e) for (p, e) in self._local_pose_cooldowns if e > step]
        return any(
            float(np.linalg.norm(xy - p)) <= self.config.local_pose_cooldown_radius_m
            for p, _ in self._local_pose_cooldowns
        )

    def _finish_local_maneuver(self, step: int) -> None:
        self._local_active = False
        self._local_queue.clear()
        self._local_budget_remaining = 0
        self._local_target_hyp_id = None
        self._local_last_cmd_act = None
        self._local_last_cmd_xy = None
        self._last_local_end_step = int(step)
        self._need_pointnav_reset = True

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
        step: Optional[int] = None,
        allowed_hyp_ids: Optional[Set[int]] = None,
        local: bool = False,
        residual_mode: str = "positive",
    ) -> Tuple[float, float, float, int, int, Optional[int]]:
        if self.config.spatial_gain_mode == "expected_area" and not self.config.is_spatialnav_style:
            mode = self.config.semantic_mode
            uniform = bool(mode and (local != (mode == "local_legacy")))
            diag = {} if mode else None
            matched = getattr(self, "pointnav_control", "") == "expected_area_matched_binary050"
            rep = getattr(self, "representation", None)
            decay = self.config.decay_length_m
            if rep is not None:
                residual_mode = rep.mode
                if rep.arm == "expected_area_residual_no_distance_decay":
                    decay = math.inf
            mask = getattr(self, "_fork_mask", None) if local else None
            g_search, _gk, _gu, n_k, n_u = evaluate_spatial_gain(
                pose_xy,
                yaw,
                occupied,
                explored,
                q_best,
                val_2d,
                ppm,
                origin,
                self.config.sensor,
                alpha_0=1. if uniform else self.config.alpha_0,
                alpha_1=self.config.alpha_1,
                use_semantics=self.config.use_semantics and not uniform and mode != "obs_only_attenuation",
                diagnostics=diag,
                weights_2d=self._weights if mode and not local else None,
                support_2d=self._support if mode else None,
                neutral_legacy=mode == "neutral_legacy",
                decay_length_m=decay,
                n_rays=self.config.n_rays,
                ray_step_m=self.config.ray_step_m,
                ell_unknown_m=self.config.ell_unknown_m,
                residual_mode="matched_binary050" if matched else residual_mode,
                excluded_cells=mask[0] if mask is not None and mask[1] <= step < mask[1]+35 else None,
            )
            if matched:
                self._candidate_gains[int(local)].append([_gk, _gu, g_search, g_search-cost_term])
            if mode:
                diag["score"] = diag["uniform"] - cost_term
                self._gains[local].append(diag)
        else:
            g_search, n_k, n_u = evaluate_search_marginal_raycast(
                pose_xy, yaw, occupied, explored, q_best, val_2d, ppm, origin, self.config, sn_remain=sn_rem
            )
        if self.config.use_verify and (allowed_hyp_ids is None or len(allowed_hyp_ids) > 0):
            g_verify, best_hid = self.verify_mgr.evaluate_verify_gain(
                pose_xy, yaw, occupied=occupied, ppm=ppm, origin=origin, step=step, allowed_hyp_ids=allowed_hyp_ids
            )
        else:
            g_verify, best_hid = 0.0, None
        score = g_search + self.config.lambda_v * g_verify - cost_term
        return float(score), float(g_search), float(g_verify), n_k, n_u, best_hid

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
        clearance_m: np.ndarray,
        step: int,
        local_hyp_ids: Set[int],
    ) -> List[Tuple[ViewpointCandidate, Optional[int]]]:
        """Sample discrete terminal poses reachable in <= 6 Habitat actions."""
        max_k = int(self.config.local_max_actions)
        fwd = float(self.config.forward_step_m)
        dtheta = math.radians(self.config.turn_angle_deg)
        ppm, origin = safe_grid.ppm, safe_grid.origin
        min_ver_clr = float(self.config.verify_min_clearance_m)

        start_xy = np.asarray(robot_xy, dtype=float).reshape(2)
        start_h = float(heading)
        q: deque = deque([(start_xy, start_h, (), ())])
        visited: Dict[Tuple[int, int, int], int] = {
            (
                int(round(start_xy[0] / 0.12)),
                int(round(start_xy[1] / 0.12)),
                int(round(_wrap_angle(start_h) / dtheta)) % 12,
            ): 0
        }
        terminal_states: List[Tuple[np.ndarray, float, List[int], List[Tuple[np.ndarray, float]]]] = []
        while q:
            xy, h, acts, pseq = q.popleft()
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
                npseq = pseq + ((nxy.copy(), float(nh)),)
                terminal_states.append((nxy, nh, list(nacts), list(npseq)))
                if nd < max_k and len(terminal_states) < 120:
                    q.append((nxy, nh, nacts, npseq))

        if not terminal_states:
            return []
        if len(terminal_states) > 28:
            idxs = np.linspace(0, len(terminal_states) - 1, 28, dtype=int)
            eval_states = [terminal_states[int(i)] for i in idxs]
        else:
            eval_states = terminal_states

        cands: List[Tuple[ViewpointCandidate, Optional[int]]] = []
        use_act_cost = bool(self.config.use_discrete_action_cost)
        use_traj_g = bool(self.config.use_trajectory_gain)
        elig_hyps = self.verify_mgr.eligible_suspected(step) if (self.config.use_verify and len(local_hyp_ids) > 0) else []
        for p_xy, yaw, acts, pseq in eval_states:
            cost_w = self.config.lambda_cost_per_action if use_act_cost else self.config.lambda_local_action
            cost_term = float(len(acts)) * cost_w
            if use_traj_g and not self.config.is_spatialnav_style:
                g_s, _, _ = evaluate_trajectory_gain(
                    pseq,
                    occupied,
                    explored,
                    q_best,
                    val_2d,
                    ppm,
                    origin,
                    self.config.sensor,
                    alpha_0=self.config.alpha_0,
                    alpha_1=self.config.alpha_1,
                    use_semantics=self.config.use_semantics,
                    decay_length_m=self.config.decay_length_m,
                    n_rays=self.config.n_rays,
                    ray_step_m=self.config.ray_step_m,
                    ell_unknown_m=self.config.ell_unknown_m,
                )
                if elig_hyps:
                    g_v, best_hid = evaluate_instance_gain(
                        pseq,
                        elig_hyps,
                        self.config.sensor,
                        occupied,
                        ppm,
                        origin,
                        sigma_phi_rad=self.verify_mgr._sigma_phi_rad,
                        sigma_pos_m=self.verify_mgr._sigma_pos_m,
                        allowed_hyp_ids=local_hyp_ids,
                        use_target_aware_vis=self.config.use_target_aware_visibility,
                    )
                else:
                    g_v, best_hid = 0.0, None
                score = g_s + self.config.lambda_v * g_v - cost_term
                n_k, n_u = 0, 0
            else:
                score, g_s, g_v, n_k, n_u, best_hid = self._score_viewpoint(
                    p_xy, yaw, cost_term, occupied, explored, q_best, val_2d, ppm, origin, sn_rem,
                    step=step, allowed_hyp_ids=local_hyp_ids, local=True,
                )
            pcell = safe_grid.xy_to_cell(p_xy)
            has_ver_clr = (
                clearance_m.size > 0
                and safe_grid.in_bounds(*pcell)
                and float(clearance_m[pcell]) >= min_ver_clr
            )
            is_ver = bool(
                self.config.use_verify
                and len(local_hyp_ids) > 0
                and best_hid is not None
                and g_v >= self.config.local_verify_min_gain
                and has_ver_clr
            )
            if not is_ver and not self.config.unified_counterfactual_verify:
                # Strict non-overlapping in legacy/F2 mode: do not let verify gain leak into local_reobs score
                score = g_s - cost_term
                g_v = 0.0
                best_hid = None
            vc = ViewpointCandidate(
                kind="local_verify" if is_ver else "local_reobs",
                pose_xy=p_xy.copy(),
                yaw=float(yaw),
                goal_xy=p_xy.copy(),
                cost_m=float(len(acts)),
                j_tar=g_v,
                j_unc=g_s,
                score=score,
                actions=acts,
                n_known_cells=n_k,
                n_unknown_hits=n_u,
            )
            if self.config.semantic_mode:
                self._physical_fields(vc, self._gains[True][-1])
            setattr(vc, "poses_seq", pseq)
            cands.append((vc, best_hid))
        cands.sort(key=lambda item: item[0].score, reverse=True)
        return cands

    def _step_local_exec(
        self, robot_xy: np.ndarray, heading: float, safe_grid: SafeGrid, step: int
    ) -> Optional[Tuple[int, Dict[str, Any]]]:
        if not self._local_active:
            return None

        # Subsystem B: Abort immediately on physical collision (<0.05 m displacement after MOVE_FORWARD)
        if (
            self._local_last_cmd_act == MOVE_FORWARD
            and self._local_last_cmd_xy is not None
            and float(np.linalg.norm(robot_xy - self._local_last_cmd_xy)) < self.config.collision_disp_thresh_m
        ):
            blocked_xy = self._local_last_cmd_xy + self.config.forward_step_m * np.array(
                [math.cos(self._local_last_cmd_yaw), math.sin(self._local_last_cmd_yaw)], dtype=float
            )
            self._temp_blocked_pts.append((blocked_xy, int(step) + self.config.temp_block_ttl_steps))
            self._local_pose_cooldowns.append((robot_xy.copy(), int(step) + self.config.local_pose_cooldown_steps))
            self._finish_local_maneuver(step)
            return None

        # Subsystem B: Abort immediately if local_verify target hypothesis is already resolved
        if self._local_kind == "local_verify":
            h_tgt = self.verify_mgr.get_hypothesis(self._local_target_hyp_id)
            if h_tgt is None or h_tgt.status != "SUSPECTED":
                self._finish_local_maneuver(step)
                return None

        if self._local_budget_remaining <= 0:
            self._finish_local_maneuver(step)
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
                    # Blocked mid-maneuver on safe_grid: abort cleanly instead of blind turning at wrong pose
                    self._finish_local_maneuver(step)
                    return None
            else:
                next_act = cand_act
        else:
            turn_act, _ = self._astar_nav.align_heading(self._local_target_yaw, current_yaw=heading)
            if turn_act is not None:
                next_act = int(turn_act)
                reason = f"{self._local_kind}_align"

        if next_act is None:
            self._finish_local_maneuver(step)
            return None

        self._local_budget_remaining -= 1
        self._local_last_cmd_act = int(next_act)
        self._local_last_cmd_xy = robot_xy.copy()
        self._local_last_cmd_yaw = float(heading)
        if self._local_kind == "local_verify":
            self.verify_steps_executed += 1
        else:
            self.search_reobs_steps_executed += 1

        if self._local_budget_remaining <= 0:
            self._finish_local_maneuver(step)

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

    @staticmethod
    def _physical_fields(cand, diag):
        cand.physical_gain = diag["uniform"]
        cand.physical_score = diag["score"]

    def _semantic_summary(self):
        return {scope: dict(n=len(rows), **{
            key: sum(d[key] for d in rows)
            for key in ("uniform","weighted","unknown","inherited","unsupported","cells")})
                for scope, rows in zip(("global","local"), self._gains)}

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
        arm = getattr(self, "pointnav_control", "")
        if arm:
            from vlfm.nbv.pointnav_controls import history, prioritize
            self.control_log = {}
            if arm == "expected_area_matched_binary050":
                self._candidate_gains = [[], []]
        shadow = None
        if (arm == "expected_area_active_goal_reference" and not self._local_active
                and not self._escape_scan_remaining and step >= self.config.local_min_step
                and step - self._last_local_end_step >= self.config.local_cooldown_steps):
            import copy
            shadow = copy.deepcopy(self)
            shadow.pointnav_control = ""
            shadow._sample_discrete_local_candidates = lambda *a, **kw: []
            shadow.alternative_score = None
        self.explore_steps += 1
        rxy = np.asarray(robot_xy, dtype=float).reshape(2)
        h = float(heading)
        if self._prev_robot_xy is not None and self._active_goal is not None:
            self._active_path_accum_m += float(np.linalg.norm(rxy - self._prev_robot_xy))
        self._prev_robot_xy = rxy.copy()

        frs = np.asarray(frontiers, dtype=float).reshape(-1, 2)
        occupied = np.asarray(getattr(obstacle_map, "_map"), dtype=bool)
        explored = np.asarray(getattr(obstacle_map, "explored_area"), dtype=bool)
        safe_grid = build_safe_grid(obstacle_map, self._astar_cfg)
        self._apply_temp_blocked_to_safe_grid(safe_grid, step)
        ppm, origin = safe_grid.ppm, safe_grid.origin
        q_best = self.spatial_map.b_sp
        if arm == "expected_area_binary050_full":
            q_best = history(q_best)
        if getattr(self, "representation", None) is not None:
            q_best = self.representation.history(q_best)
        mode = self.config.semantic_mode
        val_2d = None if mode == "obs_only_attenuation" else self._extract_value_2d(value_map)
        if mode:
            self._gains = ([], [])
            self._support = value_map._map
            self._weights = None
            if mode not in ("legacy", "local_legacy"):
                params = calibration()
                ref = params["categories"][policy._target_object] if mode in ("centered_relevance","target_attenuation") else None
                self._weights = weights(mode, self._support, val_2d, ref, params["beta_obs"])
        sn_rem = self.sn_remain if self.config.is_spatialnav_style else None
        clearance_m = compute_clearance_map_m(occupied, ppm) if self.config.use_verify else np.empty((0, 0), dtype=np.float32)

        vlfm_top1, vlfm_persisted = self._shadow_vlfm_frontier(frs, None if mode == "obs_only_attenuation" else value_map)

        # 0) Bounded local escape scan (when all frontiers are suppressed/unreachable)
        if self._escape_scan_remaining > 0:
            self._escape_scan_remaining -= 1
            self._need_pointnav_reset = True
            info = {
                "step": int(step),
                "mode": self.config.exploration_mode,
                "decision": "escape_scan",
                "reason": "all_frontiers_suppressed_escape",
                "action": int(TURN_LEFT),
                "remaining": int(self._escape_scan_remaining),
            }
            self.last_decision = info
            return "local_reobs", int(TURN_LEFT), None, info

        # 0b) Fallback historical arrival heading alignment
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
            self._need_pointnav_reset = True

        if (
            self._active_goal is not None
            and self._active_goal.kind == "historical"
            and float(np.linalg.norm(rxy - self._active_goal.anchor_xy)) <= self.lc.pose_arrival_tol_m
        ):
            arrived_xy = self._active_goal.anchor_xy.copy()
            target_yaw = float(self._active_goal.yaw)
            self._suppress(arrived_xy, step)
            self.historical_waypoints = [
                hw for hw in self.historical_waypoints if float(np.linalg.norm(hw.pose_xy - arrived_xy)) > 0.75
            ]
            self._active_goal = None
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

        # 1) Continue active local re-obs / verification (strictly <= 6 steps, with early termination)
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

        # 3) Partition suspected hypotheses strictly: <=3.0m -> local_verify, >3.0m -> remote_verify
        local_hyp_ids: Set[int] = set()
        remote_hyps: List[TargetHypothesis] = []
        if self.config.use_verify:
            local_hyp_ids, remote_hyps = self.verify_mgr.split_local_vs_remote_hypotheses(rxy, step)

        # Global frontier probes + remote_verify probes
        raw_probes = generate_frontier_probes(frs, rxy, occupied, explored, safe_grid, reachable, self.config)
        probe_cells = [safe_grid.xy_to_cell(p_xy) for (p_xy, _, _, _) in raw_probes]

        remote_verify_probes: List[Tuple[np.ndarray, float, np.ndarray, int]] = []
        if self.config.use_verify and remote_hyps:
            remote_verify_probes = self.verify_mgr.generate_remote_verify_probes(
                remote_hyps, occupied, safe_grid, reachable, clearance_m
            )
            for p_xy, _, _, _ in remote_verify_probes:
                probe_cells.append(safe_grid.xy_to_cell(p_xy))

        costs_map = multi_target_astar_costs_m(safe_grid, start_cell, probe_cells)
        remote_hyp_ids = {h_r.hyp_id for h_r in remote_hyps}

        frontier_cands: List[Tuple[ViewpointCandidate, Optional[int]]] = []
        use_act_cost = bool(self.config.use_discrete_action_cost)
        for p_xy, yaw, f_xy, f_idx in raw_probes:
            if self._is_suppressed(f_xy, step):
                continue
            pcell = safe_grid.xy_to_cell(p_xy)
            c_m = costs_map.get(pcell)
            if c_m is None:
                continue
            if use_act_cost:
                c_act = estimate_action_cost(
                    rxy, h, p_xy, safe_grid, astar_dist_m=c_m, target_yaw=yaw,
                    forward_step_m=self.config.forward_step_m,
                    turn_angle_deg=self.config.turn_angle_deg,
                    turn_tol_deg=self.config.align_hysteresis_deg,
                )
                cost_term = self.config.lambda_cost_per_action * float(c_act)
                stored_cost = float(c_act)
            else:
                cost_term = self.config.lambda_cost * c_m
                stored_cost = float(c_m)
            score, g_s, g_v, n_k, n_u, _ = self._score_viewpoint(
                p_xy, yaw, cost_term, occupied, explored, q_best, val_2d, ppm, origin, sn_rem,
                step=step, allowed_hyp_ids=remote_hyp_ids if self.config.use_verify else set(),
            )
            self._comp_g_search.append(g_s)
            self._comp_g_verify.append(self.config.lambda_v * g_v)
            self._comp_cost.append(cost_term)
            self._comp_score.append(score)
            frontier_cands.append((
                ViewpointCandidate(
                    kind="frontier",
                    pose_xy=p_xy,
                    yaw=yaw,
                    goal_xy=f_xy,
                    cost_m=stored_cost,
                    j_tar=g_v,
                    j_unc=g_s,
                    score=score,
                    n_known_cells=n_k,
                    n_unknown_hits=n_u,
                    frontier_idx=f_idx,
                ),
                None,
            ))

        for p_xy, yaw, g_xy, hid in remote_verify_probes:
            if self._is_suppressed(g_xy, step):
                continue
            pcell = safe_grid.xy_to_cell(p_xy)
            c_m = costs_map.get(pcell)
            if c_m is None:
                continue
            if use_act_cost:
                c_act = estimate_action_cost(
                    rxy, h, p_xy, safe_grid, astar_dist_m=c_m, target_yaw=yaw,
                    forward_step_m=self.config.forward_step_m,
                    turn_angle_deg=self.config.turn_angle_deg,
                    turn_tol_deg=self.config.align_hysteresis_deg,
                )
                cost_term = self.config.lambda_cost_per_action * float(c_act)
                stored_cost = float(c_act)
            else:
                cost_term = self.config.lambda_cost * c_m
                stored_cost = float(c_m)
            score, g_s, g_v, n_k, n_u, _ = self._score_viewpoint(
                p_xy, yaw, cost_term, occupied, explored, q_best, val_2d, ppm, origin, sn_rem,
                step=step, allowed_hyp_ids={hid},
            )
            if g_v <= 0.05:
                continue
            frontier_cands.append((
                ViewpointCandidate(
                    kind="remote_verify",
                    pose_xy=p_xy,
                    yaw=yaw,
                    goal_xy=g_xy,
                    cost_m=stored_cost,
                    j_tar=g_v,
                    j_unc=g_s,
                    score=score,
                    n_known_cells=n_k,
                    n_unknown_hits=n_u,
                ),
                hid,
            ))

        # E2: Trajectory-conditioned prefix + non-overlapping terminal gain re-scoring for top-K global candidates
        if self.config.use_trajectory_gain and frontier_cands and not self.config.is_spatialnav_style:
            frontier_cands.sort(key=lambda item: item[0].score, reverse=True)
            k_rerank = min(6, len(frontier_cands))
            elig_remote = remote_hyps if self.config.use_verify else []
            for idx_k in range(k_rerank):
                cand, hid = frontier_cands[idx_k]
                nav_pt = cand.pose_xy if cand.kind == "remote_verify" else cand.goal_xy
                prefix = predict_action_trajectory(
                    rxy, h, nav_pt, safe_grid,
                    forward_step_m=self.config.forward_step_m,
                    turn_angle_deg=self.config.turn_angle_deg,
                    turn_tol_deg=self.config.align_hysteresis_deg,
                    max_actions=self.config.global_prefix_max_actions,
                )
                if prefix.feasible and prefix.poses:
                    g_s_traj, _, _ = evaluate_trajectory_gain(
                        prefix.poses, occupied, explored, q_best, val_2d, ppm, origin, self.config.sensor,
                        alpha_0=self.config.alpha_0, alpha_1=self.config.alpha_1,
                        use_semantics=self.config.use_semantics, decay_length_m=self.config.decay_length_m,
                        n_rays=self.config.n_rays, ray_step_m=self.config.ray_step_m,
                        ell_unknown_m=self.config.ell_unknown_m,
                        terminal_pose=(cand.pose_xy, cand.yaw),
                        subsample_stride=2,
                    )
                    cand.j_unc = g_s_traj
                    if self.config.use_verify and elig_remote:
                        allow_ids = {hid} if hid is not None else remote_hyp_ids
                        g_v_traj, _ = evaluate_instance_gain(
                            list(prefix.poses[::2]) + [(cand.pose_xy, cand.yaw)],
                            elig_remote, self.config.sensor, occupied, ppm, origin,
                            sigma_phi_rad=self.verify_mgr._sigma_phi_rad,
                            sigma_pos_m=self.verify_mgr._sigma_pos_m,
                            allowed_hyp_ids=allow_ids,
                            use_target_aware_vis=self.config.use_target_aware_visibility,
                        )
                        cand.j_tar = g_v_traj
                    c_term = (self.config.lambda_cost_per_action * cand.cost_m) if use_act_cost else (self.config.lambda_cost * cand.cost_m)
                    cand.score = float(cand.j_unc + self.config.lambda_v * cand.j_tar - c_term)

        global_cands: List[Tuple[ViewpointCandidate, Optional[int]]] = list(frontier_cands)

        # Fallback-only historical waypoints when NO valid frontier/remote_verify probes exist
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
                    score, g_s, g_v, n_k, n_u, _ = self._score_viewpoint(
                        h_xy, h_yaw, self.config.lambda_cost * c_m, occupied, explored, q_best, val_2d, ppm, origin, sn_rem,
                        step=step, allowed_hyp_ids=set(),
                    )
                    global_cands.append((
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
                        ),
                        None,
                    ))

        if mode:
            assert len(self._gains[False]) == len(global_cands)
            for (cand, _), diag in zip(global_cands, self._gains[False]):
                self._physical_fields(cand, diag)
            physical_pool = physical_order(global_cands)
        if arm:
            self.control_log = prioritize(global_cands, arm)
            if arm == "expected_area_matched_binary050":
                self.control_log["gains"] = self._candidate_gains
        if not arm or "fallback" in self.control_log:
            global_cands.sort(key=lambda item: item[0].score, reverse=True)

        # Subsystem A: Stall-safe emergency fallback — NEVER pick a suppressed frontier!
        if not global_cands:
            unsuppressed_frs = [
                (i, frs[i]) for i in range(len(frs)) if not self._is_suppressed(frs[i], step)
            ]
            if unsuppressed_frs:
                best_i, fb_xy = min(unsuppressed_frs, key=lambda pair: float(np.linalg.norm(pair[1] - rxy)))
                global_cands.append((
                    ViewpointCandidate(
                        kind="frontier",
                        pose_xy=fb_xy.copy(),
                        yaw=snap_yaw_discrete(math.atan2(fb_xy[1] - rxy[1], fb_xy[0] - rxy[0])),
                        goal_xy=fb_xy.copy(),
                        cost_m=float(np.linalg.norm(fb_xy - rxy)),
                        score=0.0,
                        frontier_idx=best_i,
                    ),
                    None,
                ))
            else:
                # All frontiers suppressed or empty -> bounded escape scan & reset stall state
                self._active_goal = None
                self._stashed_goal = None
                self._active_path_accum_m = 0.0
                self._need_pointnav_reset = True
                if len(frs) == 0:
                    info = {"step": int(step), "mode": self.config.exploration_mode, "decision": "no_candidates_stop"}
                    self.last_decision = info
                    return "stop", 0, None, info
                self._escape_scan_remaining = max(0, self.lc.escape_scan_steps - 1)
                info = {
                    "step": int(step),
                    "mode": self.config.exploration_mode,
                    "decision": "escape_scan",
                    "reason": "all_frontiers_suppressed_escape",
                    "action": int(TURN_LEFT),
                    "remaining": int(self._escape_scan_remaining),
                }
                self.last_decision = info
                return "local_reobs", int(TURN_LEFT), None, info

        best_global, best_global_hid = global_cands[0]
        gate_reference = self.control_log.get("best", best_global.score) if arm else best_global.score
        matching_pool = (physical_pool or global_cands) if mode else global_cands
        shadow_best = matching_pool[0][0]
        shadow_goal = shadow_best.goal_xy
        shadow_local = False

        # 4) Bounded <= 6-step Local Verification (M-D2, <=3.0m) OR Local Re-observation
        has_local_sus = self.config.use_verify and len(local_hyp_ids) > 0
        cd_needed = self.config.local_verify_cooldown_steps if has_local_sus else self.config.local_cooldown_steps
        # Subsystem B: NO cooldown exemption for has_local_sus — both respect pose cooldowns!
        can_try_local = (
            step >= self.config.local_min_step
            and (step - self._last_local_end_step) >= cd_needed
            and not self._is_local_pose_cooled(rxy, step)
        )

        best_local: Optional[ViewpointCandidate] = None
        best_local_hid: Optional[int] = None
        cf_diag_meta: Dict[str, Any] = {}
        if can_try_local:
            local_cands = self._sample_discrete_local_candidates(
                rxy, h, safe_grid, occupied, explored, q_best, val_2d, sn_rem, clearance_m, step, local_hyp_ids
            )
            if local_cands and self.config.use_counterfactual_decision:
                # E3 / F3: Progress-aligned counterfactual comparison (pi_alt vs pi_0 to s_rejoin)
                ref_goal_xy = (
                    self._active_goal.anchor_xy
                    if (self._active_goal is not None and self._active_goal.kind == "frontier")
                    else best_global.goal_xy
                )
                rem_budget = max(1, int(self.config.episode_budget_steps) - int(step))
                rj_sel = select_rejoin_state(
                    rxy, ref_goal_xy, safe_grid, rejoin_arc_length_m=self.config.rejoin_arc_length_m
                )
                if rj_sel is not None:
                    rejoin_xy, rejoin_yaw, ref_astar_path = rj_sel
                    pi_0 = predict_action_trajectory(
                        rxy, h, rejoin_xy, safe_grid,
                        target_yaw=rejoin_yaw,
                        forward_step_m=self.config.forward_step_m,
                        turn_angle_deg=self.config.turn_angle_deg,
                        turn_tol_deg=self.config.align_hysteresis_deg,
                        max_actions=min(30, rem_budget),
                        astar_path_xy=ref_astar_path,
                    )
                    if pi_0.feasible:
                        # Subsample diagnostic A* reference path for visualization
                        p_sub = ref_astar_path[:: max(1, len(ref_astar_path) // 20)]
                        cf_diag_meta["diag_astar_path_xy"] = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in p_sub[:24]]
                        cf_diag_meta["rejoin_xy"] = [round(float(rejoin_xy[0]), 3), round(float(rejoin_xy[1]), 3)]

                        use_joint_verify = bool(self.config.unified_counterfactual_verify and self.config.use_verify)
                        elig_hyps_cf = self.verify_mgr.eligible_suspected(step) if use_joint_verify else None

                        best_cf_res = None
                        best_cf_pair = None
                        for cand_l, hid_l in local_cands[:8]:
                            if not cand_l.actions:
                                continue
                            # In F2 (non-unified), keep local_verify separate; in F3, compete jointly!
                            if not use_joint_verify and cand_l.kind == "local_verify":
                                continue
                            pseq_l = getattr(cand_l, "poses_seq", [])
                            if not pseq_l:
                                continue
                            pi_alt = construct_rejoin_trajectory(
                                pseq_l, cand_l.actions, rejoin_xy, rejoin_yaw, safe_grid,
                                remaining_budget=rem_budget,
                                forward_step_m=self.config.forward_step_m,
                                turn_angle_deg=self.config.turn_angle_deg,
                                turn_tol_deg=self.config.align_hysteresis_deg,
                            )
                            if not pi_alt.feasible:
                                continue
                            cf_res = evaluate_counterfactual_gain(
                                pi_0, pi_alt, occupied, explored, q_best, val_2d, ppm, origin, self.config.sensor,
                                lambda_cost_per_action=self.config.lambda_cost_per_action,
                                lambda_v=self.config.lambda_v if use_joint_verify else 0.0,
                                alpha_0=self.config.alpha_0, alpha_1=self.config.alpha_1,
                                use_semantics=self.config.use_semantics,
                                decay_length_m=self.config.decay_length_m,
                                n_rays=self.config.n_rays, ray_step_m=self.config.ray_step_m,
                                ell_unknown_m=self.config.ell_unknown_m,
                                hypotheses=elig_hyps_cf,
                                allowed_hyp_ids=local_hyp_ids if use_joint_verify else None,
                                sigma_phi_rad=self.verify_mgr._sigma_phi_rad,
                                sigma_pos_m=self.verify_mgr._sigma_pos_m,
                                use_target_aware_vis=self.config.use_target_aware_visibility,
                            )
                            if cf_res.feasible and (best_cf_res is None or cf_res.delta_j > best_cf_res.delta_j):
                                best_cf_res = cf_res
                                best_cf_pair = (cand_l, hid_l)

                        if best_cf_res is not None and best_cf_pair is not None:
                            cf_diag_meta["cf_delta_j"] = round(best_cf_res.delta_j, 4)
                            cf_diag_meta["cf_delta_gs"] = round(best_cf_res.delta_gs, 4)
                            cf_diag_meta["cf_delta_gv"] = round(best_cf_res.delta_gv, 4)
                            cf_diag_meta["cf_delta_cost"] = int(best_cf_res.delta_cost)
                            cf_diag_meta["cf_gs_ref"] = round(best_cf_res.gs_ref, 4)
                            cf_diag_meta["cf_accepted"] = bool(best_cf_res.delta_j > self.config.counterfactual_tol)
                            if best_cf_res.delta_j > self.config.counterfactual_tol:
                                best_local, best_local_hid = best_cf_pair
                                if best_cf_res.alt_traj is not None and best_cf_res.alt_traj.poses:
                                    cf_diag_meta["local_cf_path_xy"] = [
                                        [round(float(p[0][0]), 3), round(float(p[0][1]), 3)]
                                        for p in best_cf_res.alt_traj.poses[:20]
                                    ]
                # F2 (non-unified): allow local_verify candidate if present and counterfactual spatial didn't trigger
                if best_local is None and self.config.use_verify and not self.config.unified_counterfactual_verify:
                    top_loc, top_hid = local_cands[0]
                    if top_loc.kind == "local_verify" and len(top_loc.actions) > 0:
                        best_local, best_local_hid = top_loc, top_hid
            elif local_cands:
                top_loc, top_hid = local_cands[0]
                if top_loc.kind == "local_verify" and len(top_loc.actions) > 0:
                    best_local, best_local_hid = top_loc, top_hid
                elif top_loc.kind == "local_reobs" and not has_local_sus and len(top_loc.actions) > 0:
                    min_g = self.config.local_sn_min_gain if self.config.is_spatialnav_style else self.config.local_search_min_gain
                    if shadow is not None:
                        _, _, _, alt_info = shadow.select_and_act(None, robot_xy, heading, frontiers,
                                                                  obstacle_map, value_map, step)
                        fallback = shadow.alternative_score is None or "fallback" in self.control_log
                        if not fallback:
                            gate_reference = shadow.alternative_score
                        self.control_log.update(reference_fallback=fallback, reason=alt_info.get("reason"))
                    if arm:
                        self.control_log.update(reference=float(gate_reference), raw=float(top_loc.j_unc),
                                                net=float(top_loc.score))
                    if (
                        top_loc.j_unc >= min_g
                        and (relative_gate(top_loc.score, matching_pool, self.config.local_rel_score_ratio)
                             if mode else top_loc.score >= self.config.local_rel_score_ratio * max(0.0, gate_reference))
                    ):
                        best_local, best_local_hid = top_loc, None

        if mode:
            sem_info = self._semantic_summary()
            sem_info.update(ranking_changed=bool(best_global is not shadow_best),
                            anchor_changed=bool(not np.allclose(best_global.goal_xy, shadow_goal)),
                            uniform_max=uniform_score(shadow_best))
            if can_try_local and local_cands:
                physical_local = physical_order(local_cands)[0][0]
                shadow_local = bool(physical_local.actions and physical_gain(physical_local) >= self.config.local_search_min_gain
                                    and relative_gate(uniform_score(physical_local), matching_pool, self.config.local_rel_score_ratio))
            sem_info["local_trigger_changed"] = shadow_local != (best_local is not None)
        inspection = getattr(self, "inspection", None)
        if inspection is not None and can_try_local and best_local is None:
            best_local = inspection.propose(
                step, rxy, h, explored, occupied, local_cands, global_cands, self.lc.min_hold_gain)
        if best_local is not None and self.config.variant_name in (
            "random_reobs",
            "geometry_only_reobs",
            "binary_coverage_reobs",
            "multiplicative_reobs",
        ):
            from .local_selection import select_after_trigger
            best_local, selection_log = select_after_trigger(
                self, local_cands, best_global.score, occupied, explored, q_best, ppm, origin)
            cf_diag_meta["matched_selection"] = selection_log
        intercept = getattr(self, "_fork_intercept", None)
        if intercept is not None:
            best_local = intercept(self, best_local, global_cands, best_global, step, robot_xy, heading,
                                   occupied, explored, q_best, gate_reference, can_try_local)
        if best_local is not None:
            is_verify = best_local.kind == "local_verify"
            if is_verify:
                self.verify_trigger_count += 1
                self.verify_mgr.record_verify_attempt(best_local_hid, step)
            else:
                self.search_reobs_trigger_count += 1
            self.persistence_breaks += 1
            # Always record pose cooldown (both local_reobs and local_verify)
            self._local_pose_cooldowns.append((rxy.copy(), int(step) + self.config.local_pose_cooldown_steps))
            # Subsystem A: Stash active global frontier before launching local maneuver
            if self._active_goal is not None and self._active_goal.kind == "frontier":
                self._stashed_goal = ActiveGoalState(
                    goal_id=self._active_goal.goal_id,
                    kind=self._active_goal.kind,
                    anchor_xy=self._active_goal.anchor_xy.copy(),
                    probe_xy=self._active_goal.probe_xy.copy(),
                    yaw=self._active_goal.yaw,
                    set_step=self._active_goal.set_step,
                    hold_start_xy=rxy.copy(),
                    hold_start_step=int(step),
                )
            self._local_active = True
            self._local_kind = best_local.kind
            self._local_target_xy = best_local.pose_xy.copy()
            self._local_target_yaw = float(best_local.yaw)
            self._local_target_hyp_id = best_local_hid
            self._local_queue = deque(best_local.actions[: self.config.local_max_actions])
            self._local_budget_remaining = min(self.config.local_max_actions, len(self._local_queue))
            self._local_last_cmd_act = None
            self._local_last_cmd_xy = None
            res = self._step_local_exec(rxy, h, safe_grid, step)
            if res is not None:
                act, info = res
                info["decision"] = f"{best_local.kind}_start"
                info["score"] = round(best_local.score, 4)
                info["g_search"] = round(best_local.j_unc, 4)
                info["g_verify"] = round(best_local.j_tar, 4)
                info["plan_len"] = len(best_local.actions)
                if mode:
                    info["semantic"] = sem_info
                if cf_diag_meta:
                    info.update(cf_diag_meta)
                self.rank_diff_steps += 1
                self.effective_goal_change_steps += 1
                self.effective_change_on_rank_diff += 1
                self.last_decision = info
                return "local_reobs", act, None, info

        # 5) Subsystem A: Preserve & Resume stashed global frontier after local maneuver
        chosen = best_global
        chosen_hid = best_global_hid
        reason = "best_overall"
        commit_switch = self._active_goal is None
        abandoned_now = False

        if self._stashed_goal is not None:
            stashed = self._stashed_goal
            self._stashed_goal = None
            matched_stash: Optional[Tuple[ViewpointCandidate, Optional[int]]] = None
            best_d = float("inf")
            for cand, hid in matching_pool:
                if cand.kind != "frontier":
                    continue
                d = float(np.linalg.norm(cand.goal_xy - stashed.anchor_xy))
                if d <= self.lc.goal_match_radius_m and d < best_d:
                    best_d = d
                    matched_stash = (cand, hid)
            if matched_stash is not None:
                rem_g = physical_gain(matched_stash[0]) + self.config.lambda_v * matched_stash[0].j_tar
                if rem_g >= self.lc.min_hold_gain:
                    chosen, chosen_hid = matched_stash
                    reason = "resume_stashed_goal"
                    commit_switch = False
                    self._active_goal = ActiveGoalState(
                        goal_id=stashed.goal_id,
                        kind="frontier",
                        anchor_xy=stashed.anchor_xy.copy(),
                        probe_xy=chosen.pose_xy.copy(),
                        yaw=float(chosen.yaw),
                        set_step=stashed.set_step,
                        hold_start_xy=rxy.copy(),
                        hold_start_step=int(step),
                        initial_geo_deficit=stashed.initial_geo_deficit,
                    )

        # 6) Unified Global Goal Lifecycle (single source of truth thresholds)
        if reason != "resume_stashed_goal" and self._active_goal is not None:
            ag = self._active_goal
            # Arrival strictly against stable anchor_xy (NEVER receding probe_xy!)
            arr_tol = self.lc.frontier_arrival_tol_m if ag.kind == "frontier" else self.lc.pose_arrival_tol_m
            dist_to_anchor = float(np.linalg.norm(rxy - ag.anchor_xy))
            stalled = (
                (step - ag.hold_start_step) >= self.lc.max_hold_steps_without_progress
                and float(np.linalg.norm(rxy - ag.hold_start_xy)) < self.lc.stall_net_disp_m
            )
            if dist_to_anchor <= arr_tol:
                self._suppress(ag.anchor_xy, step)
                self.persistence_breaks += 1
                reason = "arrived_switch"
                commit_switch = True
            elif stalled:
                self._suppress(ag.anchor_xy, step)
                self.stall_breaks += 1
                self.persistence_breaks += 1
                reason = "stall_switch"
                commit_switch = True
                abandoned_now = True
            else:
                # Match closest candidate within unified goal_match_radius_m (0.85 m)
                matched_pair: Optional[Tuple[ViewpointCandidate, Optional[int]]] = None
                best_d = float("inf")
                for cand, hid in matching_pool:
                    if cand.kind != ag.kind:
                        continue
                    d = float(np.linalg.norm(cand.goal_xy - ag.anchor_xy))
                    if d <= self.lc.goal_match_radius_m and d < best_d:
                        best_d = d
                        matched_pair = (cand, hid)

                if matched_pair is None:
                    self.persistence_breaks += 1
                    reason = "active_vanished_switch"
                    commit_switch = True
                else:
                    matched_cand, matched_hid = matched_pair
                    rem_gain = physical_gain(matched_cand) + self.config.lambda_v * matched_cand.j_tar
                    cooled = (step - ag.set_step) >= self.lc.switch_cooldown_steps
                    if mode and rem_gain >= self.lc.min_hold_gain and not (
                            cooled and uniform_score(shadow_best) - uniform_score(matched_cand) > self.lc.delta_switch):
                        shadow_goal = ag.anchor_xy
                    if rem_gain < self.lc.min_hold_gain:
                        self.persistence_breaks += 1
                        reason = "low_gain_switch"
                        commit_switch = True
                    elif cooled and (best_global.score - matched_cand.score) > (self.lc.delta_switch + ag.initial_geo_deficit):
                        self.persistence_breaks += 1
                        reason = "hysteresis_margin_switch"
                        commit_switch = True
                        abandoned_now = True
                    else:
                        chosen, chosen_hid = matched_cand, matched_hid
                        reason = "hold_hysteresis"
                        commit_switch = False

        if inspection is not None and inspection.pending is not None:
            replacement = inspection.compare(policy, step, rxy, h, chosen, global_cands, self.lc.min_hold_gain)
            if replacement is not None:
                chosen, chosen_hid = replacement
                commit_switch = True
                reason = "entrance_defer"

        fresh_sem_diag: Optional[Dict[str, Any]] = None
        if commit_switch:
            if self.config.fresh_semantic_mode and chosen.kind == "frontier":
                excl_xy = (
                    self._active_goal.anchor_xy
                    if (
                        self._active_goal is not None
                        and reason in ("arrived_switch", "stall_switch", "low_gain_switch", "hysteresis_margin_switch")
                    )
                    else None
                )
                (chosen, chosen_hid), fresh_sem_diag = select_fresh_semantic_frontier(
                    global_cands,
                    value_map,
                    self.config.fresh_semantic_mode,
                    radius_m=self.config.fresh_sem_radius_m,
                    tiebreak_delta=self.config.fresh_sem_tiebreak_delta,
                    bonus_beta=self.config.fresh_sem_bonus_beta,
                    min_gain=self.lc.min_hold_gain,
                    exclude_anchor_xy=excl_xy,
                    exclude_radius_m=self.lc.goal_match_radius_m,
                )
            if self._active_goal is not None:
                self.global_switches += 1
                if abandoned_now:
                    self.abandoned_path_m += self._active_path_accum_m
                if any(
                    float(np.linalg.norm(chosen.goal_xy - prev_g)) <= self.lc.goal_match_radius_m
                    for prev_g in list(self._recent_goals)[-2:]
                ):
                    self.ping_pong_switches += 1
                self._recent_goals.append(self._active_goal.anchor_xy.copy())
            if chosen.kind == "remote_verify":
                self.verify_mgr.record_verify_attempt(chosen_hid, step)
            self._active_goal = ActiveGoalState(
                goal_id=self._next_goal_id,
                kind=chosen.kind,
                anchor_xy=chosen.pose_xy.copy() if chosen.kind in ("historical", "remote_verify") else chosen.goal_xy.copy(),
                probe_xy=chosen.pose_xy.copy(),
                yaw=float(chosen.yaw),
                set_step=int(step),
                hold_start_xy=rxy.copy(),
                hold_start_step=int(step),
                hyp_id=chosen_hid,
                initial_geo_deficit=max(0.0, float(best_global.score) - float(chosen.score)) if fresh_sem_diag is not None else 0.0,
            )
            self._next_goal_id += 1
            self._active_path_accum_m = 0.0
            if chosen.kind == "historical":
                self.hist_waypoint_selected_count += 1
        elif self._active_goal is not None:
            # Update stall anchor only when robot actually makes >= stall_net_disp_m progress
            if float(np.linalg.norm(rxy - self._active_goal.hold_start_xy)) >= self.lc.stall_net_disp_m:
                self._active_goal.hold_start_xy = rxy.copy()
                self._active_goal.hold_start_step = int(step)

        if chosen.kind == "historical":
            self.hist_waypoint_steps += 1
        elif chosen.kind == "remote_verify":
            self.remote_verify_steps += 1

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

        # Navigate strictly toward stable anchor_xy (eliminates >0.10m jitter PointNav resets on held frontiers)
        nav_goal_xy = self._active_goal.anchor_xy.copy() if self._active_goal is not None else chosen.goal_xy.copy()
        if hasattr(self, "alternative_score"):
            self.alternative_score = chosen.score
        reset_pn = bool(self._need_pointnav_reset)
        self._need_pointnav_reset = False

        info = {
            "step": int(step),
            "mode": self.config.exploration_mode,
            "decision": f"global_{chosen.kind}",
            "reason": reason,
            "chosen_kind": chosen.kind,
            "goal_id": int(self._active_goal.goal_id) if self._active_goal is not None else -1,
            "chosen_goal_xy": np.round(nav_goal_xy, 3).tolist(),
            "chosen_score": round(chosen.score, 4),
            "chosen_g_search": round(chosen.j_unc, 4),
            "chosen_g_verify": round(chosen.j_tar, 4),
            "chosen_cost_m": round(chosen.cost_m, 3),
            "n_suspected": len(self.verify_mgr.suspected()),
            "reset_pointnav": reset_pn,
        }
        if mode:
            if reason == "resume_stashed_goal":
                shadow_goal = nav_goal_xy
            sem_info.update(uniform_goal=None if shadow_local else np.round(shadow_goal, 4).tolist(),
                            goal_changed=None if shadow_local else bool(not np.allclose(nav_goal_xy, shadow_goal)))
            info["semantic"] = sem_info
        if fresh_sem_diag is not None:
            info["fresh_sem"] = fresh_sem_diag
        if cf_diag_meta:
            info.update(cf_diag_meta)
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
            "reobs_trigger_count": int(self.search_reobs_trigger_count),
            "verify_trigger_count": int(self.verify_trigger_count),
            "reobs_steps_executed": int(self.search_reobs_steps_executed),
            "verify_steps_executed": int(self.verify_steps_executed),
            "remote_verify_steps": int(self.remote_verify_steps),
            "reobs_mean_steps_per_trigger": round(
                self.search_reobs_steps_executed / max(1, self.search_reobs_trigger_count), 3
            )
            if self.search_reobs_trigger_count > 0
            else 0.0,
            "verify_mean_steps_per_trigger": round(
                self.verify_steps_executed / max(1, self.verify_trigger_count), 3
            )
            if self.verify_trigger_count > 0
            else 0.0,
            "verify_recovery_count": int(self.verify_mgr.verify_recovery_count),
            "false_clue_reject_count": int(self.verify_mgr.false_clue_reject_count),
            "immediate_confirm_count": int(self.verify_mgr.immediate_confirm_count),
            "final_hypotheses": self.verify_mgr.export_final_hypotheses(),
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
                "delta_switch": float(self.lc.delta_switch),
            },
        }
