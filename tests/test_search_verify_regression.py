"""Permanent regression test suite for Search-Verify Subsystems A, B, and C."""
import math
import numpy as np

from vlfm.nbv.search_verify_nbv import (
    ActiveGoalState,
    GoalLifecycleConfig,
    SearchVerifyConfig,
    SearchVerifyNBVPlanner,
    VerificationManager,
)
from vlfm.navigation.astar_lookahead import MOVE_FORWARD, TURN_LEFT, build_safe_grid
from scripts.eval.eval_multitarget_unified import (
    compute_final_state_verify_metrics,
    compute_offline_step_metrics,
)


class _DummyObstacleMap:
    def __init__(self, size: int = 200, ppm: float = 20.0):
        self.size = size
        self.pixels_per_meter = ppm
        self._episode_pixel_origin = np.array([size // 2, size // 2])
        self._map = np.zeros((size, size), dtype=bool)
        self.explored_area = np.zeros((size, size), dtype=bool)
        self._navigable_map = np.ones((size, size), dtype=bool)
        # Explored 6m x 6m room centered at origin
        c = size // 2
        self.explored_area[c - 60 : c + 60, c - 60 : c + 60] = True


def test_1_no_early_arrival_suppression_on_probe_and_no_receding_probe_deadlock():
    """Arrival is checked strictly against stable frontier anchor_xy, never receding probe_xy."""
    cfg = SearchVerifyConfig(exploration_mode="marginal_search")
    planner = SearchVerifyNBVPlanner(cfg, map_size=200, ppm=20.0)
    omap = _DummyObstacleMap()
    # Frontier at (3.0, 0.0), probe at (1.5, 0.0), robot steps to (1.5, 0.0) (distance 0.0 to probe, 1.5m to frontier)
    f_xy = np.array([3.0, 0.0])
    planner._active_goal = ActiveGoalState(
        goal_id=1,
        kind="frontier",
        anchor_xy=f_xy.copy(),
        probe_xy=np.array([1.5, 0.0]),
        yaw=0.0,
        set_step=10,
        hold_start_xy=np.array([0.0, 0.0]),
        hold_start_step=10,
    )
    frontiers = np.array([[3.0, 0.0]])
    mode, act, goal_xy, info = planner.select_and_act(None, [1.5, 0.0], 0.0, frontiers, omap, None, step=15)
    assert info["reason"] != "arrived_switch", "Stepping on temporary probe must NOT prematurely arrive/suppress frontier"
    assert not planner._is_suppressed(f_xy, 15)


def test_2_unified_threshold_consistency():
    """Single GoalLifecycleConfig drives matching, switching, arrival, and stall."""
    lc = GoalLifecycleConfig(goal_match_radius_m=0.85, frontier_arrival_tol_m=0.65, delta_switch=0.15)
    cfg = SearchVerifyConfig(exploration_mode="marginal_search", lifecycle=lc)
    planner = SearchVerifyNBVPlanner(cfg, map_size=200, ppm=20.0)
    assert planner.lc.goal_match_radius_m == 0.85
    assert planner.lc.frontier_arrival_tol_m == 0.65
    assert planner.lc.delta_switch == 0.15


def test_3_stall_fallback_excludes_suppressed_and_runs_escape_scan():
    """When all frontiers are suppressed, emergency fallback must NOT re-select them."""
    cfg = SearchVerifyConfig(exploration_mode="marginal_search")
    planner = SearchVerifyNBVPlanner(cfg, map_size=200, ppm=20.0)
    omap = _DummyObstacleMap()
    f_xy = np.array([2.5, 0.0])
    planner._suppress(f_xy, step=20)
    planner._active_goal = ActiveGoalState(
        goal_id=1, kind="frontier", anchor_xy=f_xy.copy(), probe_xy=np.array([1.2, 0.0]),
        yaw=0.0, set_step=5, hold_start_xy=np.array([0.0, 0.0]), hold_start_step=5,
    )
    mode, act, goal_xy, info = planner.select_and_act(None, [0.0, 0.0], 0.0, np.array([[2.5, 0.0]]), omap, None, step=21)
    assert mode == "local_reobs"
    assert info["decision"] == "escape_scan"
    assert act == TURN_LEFT
    assert planner._active_goal is None


def test_4_global_goal_stashed_and_resumed_after_local_reobs():
    """Active frontier is stashed before local_reobs and resumed directly with reset_pointnav=True."""
    cfg = SearchVerifyConfig(exploration_mode="marginal_search")
    planner = SearchVerifyNBVPlanner(cfg, map_size=200, ppm=20.0)
    omap = _DummyObstacleMap()
    f_xy = np.array([2.8, 0.0])
    planner._stashed_goal = ActiveGoalState(
        goal_id=7, kind="frontier", anchor_xy=f_xy.copy(), probe_xy=np.array([1.4, 0.0]),
        yaw=0.0, set_step=20, hold_start_xy=np.array([0.0, 0.0]), hold_start_step=20,
    )
    planner._need_pointnav_reset = True
    planner._last_local_end_step = 29
    mode, act, goal_xy, info = planner.select_and_act(None, [0.2, 0.1], 0.0, np.array([[2.8, 0.0]]), omap, None, step=30)
    assert info["reason"] == "resume_stashed_goal"
    assert info["goal_id"] == 7
    assert info["reset_pointnav"] is True
    assert np.allclose(goal_xy, f_xy)


def test_5_local_verify_aborts_on_confirmation_or_collision():
    """Local verify queue aborts immediately on hypothesis resolution OR physical collision (<0.05m)."""
    cfg = SearchVerifyConfig(exploration_mode="search_verify_full")
    planner = SearchVerifyNBVPlanner(cfg, map_size=200, ppm=20.0)
    omap = _DummyObstacleMap()
    safe_grid = build_safe_grid(omap, planner._astar_cfg)

    # Case A: Collision abort (<0.05m displacement after MOVE_FORWARD)
    hyp, _ = planner.verify_mgr.ingest_clue([2.0, 0.0, 0.5], 0.35, [0.0, 0.0], 0.0, step=10, is_high_tier=False)
    planner._local_active = True
    planner._local_kind = "local_verify"
    planner._local_target_hyp_id = hyp.hyp_id
    planner._local_budget_remaining = 4
    planner._local_queue.extend([MOVE_FORWARD, TURN_LEFT, MOVE_FORWARD])
    planner._local_last_cmd_act = MOVE_FORWARD
    planner._local_last_cmd_xy = np.array([0.0, 0.0])
    planner._local_last_cmd_yaw = 0.0

    res = planner._step_local_exec(np.array([0.01, 0.0]), 0.0, safe_grid, step=11)
    assert res is None, "Must abort local_verify immediately when MOVE_FORWARD moved <0.05m"
    assert not planner._local_active
    assert len(planner._temp_blocked_pts) == 1

    # Case B: Hypothesis resolved abort
    hyp.status = "CONFIRMED"
    planner._local_active = True
    planner._local_kind = "local_verify"
    planner._local_target_hyp_id = hyp.hyp_id
    planner._local_budget_remaining = 4
    planner._local_queue.extend([TURN_LEFT, MOVE_FORWARD])
    res2 = planner._step_local_exec(np.array([0.0, 0.0]), 0.0, safe_grid, step=12)
    assert res2 is None, "Must abort local_verify immediately when hypothesis is CONFIRMED"
    assert not planner._local_active


def test_6_stationary_robot_cannot_confirm_low_q_or_reject_suspected():
    """Stationary consecutive frames (0 translation, 0 parallax) yield D=0 and never confirm or reject."""
    cfg = SearchVerifyConfig(exploration_mode="search_verify_full")
    mgr = VerificationManager(cfg)
    occ = np.zeros((200, 200), dtype=bool)

    # Low-Q distant detection at 3.8m (q_view < 0.55)
    h, conf0 = mgr.ingest_clue([3.8, 0.0, 0.5], 0.85, [0.0, 0.0], 0.0, step=10, is_high_tier=True, occupied=occ, origin=100)
    assert not conf0 and h.status == "SUSPECTED"
    for st in range(11, 25):
        h, conf_st = mgr.ingest_clue([3.8, 0.0, 0.5], 0.85, [0.0, 0.0], 0.0, step=st, is_high_tier=True, occupied=occ, origin=100)
        assert not conf_st and h.status == "SUSPECTED", "Stationary frames must NEVER confirm low-Q hypothesis"

    # Stationary negative observations at 1.75m (q_now ~ 1.0) must NEVER reject on repeated frames from same pose
    h2, _ = mgr.ingest_clue([1.75, 0.0, 0.5], 0.35, [0.0, 0.0], 0.0, step=30, is_high_tier=False, occupied=occ, origin=100)
    assert h2.status == "SUSPECTED"
    for st in range(31, 45):
        mgr.update_negative_observations([0.0, 0.0], 0.0, step=st, occupied=occ, ppm=20.0, origin=100)
    assert h2.status == "SUSPECTED", "Stationary negative views must NEVER reject SUSPECTED hypothesis"

    # Moving laterally to a new viewing angle (real parallax) DOES reject
    mgr.update_negative_observations([1.75, -1.75], math.pi / 2.0, step=50, occupied=occ, ppm=20.0, origin=100)
    assert h2.status == "REJECTED"


def test_7_reactivated_target_has_zero_dirty_fcrej():
    """A hypothesis rejected then reactivated/confirmed must NOT retain a False-Clue Reject count."""
    cfg = SearchVerifyConfig(exploration_mode="search_verify_full")
    mgr = VerificationManager(cfg)
    occ = np.zeros((200, 200), dtype=bool)
    h, _ = mgr.ingest_clue([1.75, 0.0, 0.5], 0.35, [0.0, 0.0], 0.0, step=10, is_high_tier=False, occupied=occ, origin=100)
    # Two distinct clear negative views -> REJECTED
    mgr.update_negative_observations([0.0, 0.0], 0.0, step=12, occupied=occ, ppm=20.0, origin=100)
    mgr.update_negative_observations([1.75, -1.75], math.pi / 2.0, step=15, occupied=occ, ppm=20.0, origin=100)
    assert h.status == "REJECTED"
    assert mgr.false_clue_reject_count == 1

    # Strong high-quality detection reactivates -> CONFIRMED
    h, is_conf = mgr.ingest_clue([1.75, 0.0, 0.5], 0.92, [0.0, 0.0], 0.0, step=20, is_high_tier=True, occupied=occ, origin=100)
    assert is_conf and h.status == "CONFIRMED"
    assert mgr.false_clue_reject_count == 0, "Reactivated target must NOT retain dirty FCRej count"

    gt = [{"object_id": 1, "center_episodic": [1.75, 0.0, 0.5], "aabb_sizes_3d": [0.5, 0.5, 0.5]}]
    vr, fcr = compute_final_state_verify_metrics(mgr.export_final_hypotheses(), gt)
    assert vr == 1 and fcr == 0


def test_8_non_overlapping_local_vs_remote_verify_routing_and_unified_cooldown():
    """<=3.0m routes strictly to local_verify; >3.0m routes strictly to remote_verify; max_verify_attempts enforced."""
    cfg = SearchVerifyConfig(exploration_mode="search_verify_full", hyp_local_verify_radius_m=3.0, max_verify_attempts=2)
    mgr = VerificationManager(cfg)
    h_near, _ = mgr.ingest_clue([2.0, 0.0, 0.5], 0.35, [0.0, 0.0], 0.0, step=5, is_high_tier=False)
    h_far, _ = mgr.ingest_clue([5.0, 0.0, 0.5], 0.35, [0.0, 0.0], 0.0, step=5, is_high_tier=False)

    local_ids, remote_hyps = mgr.split_local_vs_remote_hypotheses(np.array([0.0, 0.0]), step=6)
    assert h_near.hyp_id in local_ids and h_far.hyp_id not in local_ids
    assert [h.hyp_id for h in remote_hyps] == [h_far.hyp_id]

    mgr.record_verify_attempt(h_near.hyp_id, step=6)
    mgr.record_verify_attempt(h_near.hyp_id, step=15)
    local_ids2, _ = mgr.split_local_vs_remote_hypotheses(np.array([0.0, 0.0]), step=20)
    assert h_near.hyp_id not in local_ids2, "Hypothesis must stop triggering active verify after max_verify_attempts"


def test_9_unified_offline_metrics_consistency():
    """Unified offline evaluator computes abandoned strict vs low_gain and action-normalized collisions."""
    steps = [
        {"step": 0, "pose_xy": [0.0, 0.0], "action": 1, "mode": "explore", "nbv_decision": {"decision": "global_frontier", "reason": "best_overall", "chosen_goal_xy": [5.0, 0.0]}},
        {"step": 1, "pose_xy": [0.25, 0.0], "action": 1, "mode": "explore", "nbv_decision": {"decision": "global_frontier", "reason": "hold_hysteresis", "chosen_goal_xy": [5.0, 0.0]}},
        {"step": 2, "pose_xy": [0.25, 0.0], "action": 1, "mode": "explore", "nbv_decision": {"decision": "global_frontier", "reason": "low_gain_switch", "chosen_goal_xy": [0.0, 5.0]}},
        {"step": 3, "pose_xy": [0.25, 0.25], "action": 1, "mode": "explore", "nbv_decision": {"decision": "global_frontier", "reason": "stall_switch", "chosen_goal_xy": [-5.0, 0.0]}},
    ]
    m = compute_offline_step_metrics(steps)
    assert m["global_switches"] == 2
    assert abs(m["abandoned_strict_m"] - 0.25) < 1e-3
    assert abs(m["abandoned_incl_lowgain_m"] - 0.50) < 1e-3
    assert m["phase_fwd"]["search"] == 3
    assert m["phase_coll"]["search"] == 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"[PASS] {name}")
    print("ALL 9 REGRESSION TESTS PASSED!")
