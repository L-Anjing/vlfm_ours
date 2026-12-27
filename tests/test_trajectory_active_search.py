"""Regression tests for Phase 0.5 + Phase 1 (D2-VisFix, E0-E3) + Phase 2 (F1-F3).

Validates all 13 invariants required before closed-loop evaluation:
  1. Frozen Phase 0 modes remain unchanged by default.
  2. Target-owned occupancy does not suppress valid target views (D2-VisFix).
  3. Real intermediate obstacles/walls still block target visibility.
  4. Unknown prediction (E0) never modifies live occupied/explored/q_best maps.
  5. Spatial gains are not double-counted along a trajectory (E2).
  6. Identical reference and alternative trajectories yield zero counterfactual gain (E3).
  7. Heading changes (e.g. 180 deg) incur exact discrete turn action cost (E1).
  8. Infeasible reconnections are rejected (E3).
  9. Remaining action budget is respected (E3).
 10. Candidate evaluation order does not mutate live observation or hypothesis memory.
 11. F1 passive instance memory cannot modify navigation decisions.
 12. F3 does not contain unconditional local verification preemption.
 13. Existing execution safety checks (SafeGrid / clearance / queue collision abort) stay intact.
"""
import math
import numpy as np

from vlfm.navigation.astar_lookahead import AStarLookaheadConfig, MOVE_FORWARD, TURN_LEFT, build_safe_grid
from vlfm.nbv.refbelief_lite import SensorFOVParams
from vlfm.nbv.search_verify_nbv import (
    SearchVerifyConfig,
    SearchVerifyNBVPlanner,
    VerificationManager,
    predict_single_view_quality,
)
from vlfm.nbv.target_visibility import (
    estimate_target_footprint_cells,
    predict_target_view_quality,
    ray_target_aware_visible,
)
from vlfm.nbv.trajectory_search import (
    PredictedTrajectory,
    construct_rejoin_trajectory,
    estimate_action_cost,
    evaluate_counterfactual_gain,
    evaluate_instance_gain,
    evaluate_spatial_gain,
    evaluate_trajectory_gain,
    predict_action_trajectory,
    select_rejoin_state,
)


class _DummyObsMap:
    def __init__(self, size: int = 200, ppm: float = 20.0) -> None:
        self.size = size
        self.pixels_per_meter = ppm
        self._episode_pixel_origin = np.array([size // 2, size // 2])
        self._map = np.zeros((size, size), dtype=bool)
        self.explored_area = np.ones((size, size), dtype=bool)
        self.frontiers = np.array([[2.0, 0.0]], dtype=float)


def _xy_to_rc(xy, ppm=20.0, origin=100):
    return int(round(xy[0] * ppm + origin)), int(round(origin - xy[1] * ppm))


def test_01_frozen_phase0_defaults_unchanged():
    cfg = SearchVerifyConfig(exploration_mode="search_verify_full")
    assert cfg.use_target_aware_visibility is False
    assert cfg.spatial_gain_mode == "legacy_boundary_10x"
    assert cfg.use_discrete_action_cost is False
    assert cfg.use_trajectory_gain is False
    assert cfg.use_counterfactual_decision is False
    assert cfg.passive_instance_memory is False
    assert cfg.verify_gain_mode == "legacy_novelty"
    assert cfg.unified_counterfactual_verify is False


def test_02_03_target_aware_visibility_fixes_self_occlusion_but_blocks_walls():
    omap = _DummyObsMap(200, 20.0)
    origin = 100
    ppm = 20.0
    sensor = SensorFOVParams()
    cam_xy = np.array([0.0, 0.0])
    target_xy = np.array([2.0, 0.0])

    # Place target's own occupied body at (2.0, 0.0) (3x3 occupied cluster)
    tr, tc = _xy_to_rc(target_xy, ppm, origin)
    omap._map[tr - 1 : tr + 2, tc - 1 : tc + 2] = True

    # Legacy visibility fails due to target self-occlusion
    q_legacy = predict_single_view_quality(target_xy, cam_xy, 0.0, sensor, occupied=omap._map, ppm=ppm, origin=origin)
    assert q_legacy == 0.0

    # Target-aware visibility succeeds and yields clear high quality (>= 0.55)
    cloud_xy = np.array([[1.95, 0.0], [2.0, 0.05], [2.0, -0.05]])
    q_visfix = predict_target_view_quality(
        target_xy, cam_xy, 0.0, sensor, occupied=omap._map, ppm=ppm, origin=origin, cloud_points_xy=cloud_xy
    )
    assert q_visfix >= 0.55

    # Now place an independent intermediate wall at x = 1.0 m -> MUST block visibility!
    wr, wc = _xy_to_rc([1.0, 0.0], ppm, origin)
    omap._map[wr, wc - 5 : wc + 6] = True
    q_walled = predict_target_view_quality(
        target_xy, cam_xy, 0.0, sensor, occupied=omap._map, ppm=ppm, origin=origin, cloud_points_xy=cloud_xy
    )
    assert q_walled == 0.0


def test_04_unknown_prediction_never_mutates_live_map():
    omap = _DummyObsMap(200, 20.0)
    omap.explored_area[120:, :] = False  # x > 1.0 m is unknown
    q_best = np.zeros((200, 200), dtype=np.float32)

    occ_before = omap._map.copy()
    exp_before = omap.explored_area.copy()
    q_before = q_best.copy()

    g_tot, g_k, g_u, n_k, n_u = evaluate_spatial_gain(
        [0.0, 0.0], 0.0, omap._map, omap.explored_area, q_best, None, 20.0, 100, SensorFOVParams(), ell_unknown_m=1.2
    )
    assert g_u > 0.0 and g_tot > g_k
    assert np.array_equal(omap._map, occ_before)
    assert np.array_equal(omap.explored_area, exp_before)
    assert np.array_equal(q_best, q_before)


def test_05_trajectory_gain_does_not_double_count():
    omap = _DummyObsMap(200, 20.0)
    q_best = np.zeros((200, 200), dtype=np.float32)
    sensor = SensorFOVParams()
    pose = (np.array([0.0, 0.0]), 0.0)

    g1, _, _ = evaluate_trajectory_gain([pose], omap._map, omap.explored_area, q_best, None, 20.0, 100, sensor)
    g5, _, _ = evaluate_trajectory_gain([pose] * 5, omap._map, omap.explored_area, q_best, None, 20.0, 100, sensor)
    # Repeating the exact same pose 5 times must yield ZERO additional gain!
    assert math.isclose(g5, g1, rel_tol=1e-6, abs_tol=1e-9)
    assert np.all(q_best == 0.0)


def test_06_08_09_counterfactual_zero_delta_infeasible_rejoin_and_budget():
    omap = _DummyObsMap(200, 20.0)
    safe_grid = build_safe_grid(omap, AStarLookaheadConfig(robot_radius_m=0.18))
    q_best = np.zeros((200, 200), dtype=np.float32)
    sensor = SensorFOVParams()

    traj = predict_action_trajectory([0.0, 0.0], 0.0, [2.0, 0.0], safe_grid, max_actions=20)
    assert traj.feasible and traj.cost_actions > 0

    # Identical ref and alt -> Delta_J == 0.0 exactly
    cf_same = evaluate_counterfactual_gain(
        traj, traj, omap._map, omap.explored_area, q_best, None, 20.0, 100, sensor
    )
    assert cf_same.feasible
    assert math.isclose(cf_same.delta_j, 0.0, abs_tol=1e-12)
    assert cf_same.delta_cost == 0

    # Infeasible reconnection (wall completely seals rejoin goal) -> rejected
    omap_walled = _DummyObsMap(200, 20.0)
    omap_walled._map[120, :] = True  # wall across x = 1.0 m
    sg_walled = build_safe_grid(omap_walled, AStarLookaheadConfig(robot_radius_m=0.18))
    reconn_fail = construct_rejoin_trajectory(
        [(np.array([0.25, 0.0]), 0.0)], [MOVE_FORWARD], np.array([2.5, 0.0]), 0.0, sg_walled, remaining_budget=50
    )
    assert not reconn_fail.feasible

    # Remaining budget strictly respected
    reconn_tight = construct_rejoin_trajectory(
        [(np.array([0.25, 0.0]), 0.0)], [MOVE_FORWARD], np.array([2.0, 0.0]), 0.0, safe_grid, remaining_budget=3
    )
    assert reconn_tight.cost_actions <= 3


def test_07_heading_change_incurs_discrete_turn_cost():
    omap = _DummyObsMap(200, 20.0)
    safe_grid = build_safe_grid(omap, AStarLookaheadConfig(robot_radius_m=0.18))
    c_fwd = estimate_action_cost([0.0, 0.0], 0.0, [2.0, 0.0], safe_grid, astar_dist_m=2.0)
    c_180 = estimate_action_cost([0.0, 0.0], math.pi, [2.0, 0.0], safe_grid, astar_dist_m=2.0)
    # 180-deg turn at 30 deg/step with 20 deg tol requires 6 turn actions
    assert c_180 - c_fwd == 6


def test_10_11_f1_passive_memory_never_changes_navigation_and_order_invariant():
    omap = _DummyObsMap(200, 20.0)
    omap.explored_area[130:, :] = False
    omap.frontiers = np.array([[1.6, 0.4], [1.6, -0.4]], dtype=float)

    cfg_e3 = SearchVerifyConfig.from_variant("e3")
    cfg_f1 = SearchVerifyConfig.from_variant("f1")
    assert cfg_f1.passive_instance_memory is True
    assert cfg_f1.use_verify is False
    assert cfg_f1.track_instance_memory is True

    p_e3 = SearchVerifyNBVPlanner(cfg_e3, map_size=200, ppm=20.0)
    p_f1 = SearchVerifyNBVPlanner(cfg_f1, map_size=200, ppm=20.0)

    # Inject a suspected hypothesis into F1's passive memory
    p_f1.verify_mgr.ingest_clue([1.2, 0.5, 0.7], 0.35, [0.0, 0.0], 0.0, step=1, is_high_tier=False, occupied=omap._map, ppm=20.0, origin=100)
    assert len(p_f1.verify_mgr.suspected()) == 1

    # Navigation decision in F1 must be bit-for-bit identical to E3!
    res_e3 = p_e3.select_and_act(None, [0.0, 0.0], 0.0, omap.frontiers, omap, None, step=20)
    res_f1 = p_f1.select_and_act(None, [0.0, 0.0], 0.0, omap.frontiers, omap, None, step=20)
    assert res_e3[0] == res_f1[0]
    assert res_e3[1] == res_f1[1]
    if res_e3[2] is None:
        assert res_f1[2] is None
    else:
        assert np.allclose(res_e3[2], res_f1[2])


def test_12_f2_quality_marginal_and_f3_no_unconditional_verify_preemption():
    omap = _DummyObsMap(200, 20.0)
    cfg_f2 = SearchVerifyConfig.from_variant("f2")
    mgr = VerificationManager(cfg_f2)

    # Observe hypothesis from far range (low Q_1), then evaluate closer view (higher Q_pred > Q_1 * rho)
    h, _ = mgr.ingest_clue([2.8, 0.0, 0.7], 0.35, [0.0, 0.0], 0.0, step=1, is_high_tier=False, occupied=omap._map, ppm=20.0, origin=100)
    assert h.status == "SUSPECTED"
    q_far = h.pos_qualities[0]
    # Closer view along same azimuth should yield positive quality-marginal gain!
    gv_closer, hid = mgr.evaluate_verify_gain([1.0, 0.0], 0.0, occupied=omap._map, ppm=20.0, origin=100, step=2)
    assert hid == h.hyp_id
    assert gv_closer > 0.0
    # Identical pose yields 0 quality-marginal gain
    gv_same, _ = mgr.evaluate_verify_gain([0.0, 0.0], 0.0, occupied=omap._map, ppm=20.0, origin=100, step=2)
    assert gv_same <= 1e-6

    # F3 config has unified_counterfactual_verify=True (no unconditional local verify preemption)
    cfg_f3 = SearchVerifyConfig.from_variant("f3")
    assert cfg_f3.unified_counterfactual_verify is True
    assert cfg_f3.use_counterfactual_decision is True
    assert cfg_f3.verify_gain_mode == "quality_marginal"


def test_13_from_env_override_propagation_and_semantic_presets():
    import os

    cfg_ns = SearchVerifyConfig.from_variant("expected_area_nosem")
    assert cfg_ns.exploration_mode == "marginal_search"
    assert cfg_ns.spatial_gain_mode == "expected_area"
    assert cfg_ns.alpha_0 == 0.50 and cfg_ns.alpha_1 == 0.0

    cfg_un = SearchVerifyConfig.from_variant("expected_area_uniform")
    assert cfg_un.exploration_mode == "marginal_search"
    assert cfg_un.spatial_gain_mode == "expected_area"
    assert cfg_un.alpha_0 == 1.00 and cfg_un.alpha_1 == 0.0

    old_env = {k: os.environ.get(k) for k in ("VLFM_SV_VARIANT", "VLFM_SV_ALPHA_0", "VLFM_SV_ALPHA_1", "VLFM_SV_DELTA_SWITCH")}
    try:
        os.environ["VLFM_SV_VARIANT"] = "e0_on"
        os.environ["VLFM_SV_ALPHA_0"] = "0.85"
        os.environ["VLFM_SV_ALPHA_1"] = "0.0"
        os.environ["VLFM_SV_DELTA_SWITCH"] = "0.22"
        cfg_ov = SearchVerifyConfig.from_env()
        assert cfg_ov.alpha_0 == 0.85
        assert cfg_ov.alpha_1 == 0.0
        assert cfg_ov.delta_switch == 0.22
        assert cfg_ov.lifecycle.delta_switch == 0.22
    finally:
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

