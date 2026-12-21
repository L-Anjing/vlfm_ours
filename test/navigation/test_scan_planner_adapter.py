"""Unit tests for the N2 SCAN-Planner navigation backend adapter."""
import math
import unittest

import numpy as np
from scipy.spatial import cKDTree

from vlfm.navigation.astar_lookahead import (
    MOVE_FORWARD,
    TURN_LEFT,
    TURN_RIGHT,
    _wrap_angle,
)
from vlfm.navigation.scan_planner_adapter import (
    ScanPlannerConfig,
    ScanPlannerNavigator,
    decide_lookahead_action,
    depth_to_world_cloud,
    evaluate_uniform_bspline,
    habitat_pose_to_ros,
    next_local_subgoal,
    project_local_horizon,
    ros_pose_to_habitat,
    sample_bspline_trajectory,
)


def straight_bspline(robot_xy, goal_xy, n_ctrl=8, interval=0.2):
    """Synthetic SCAN-style uniform cubic B-spline control points/knots."""
    r = np.asarray(robot_xy, float).reshape(2)
    g = np.asarray(goal_xy, float).reshape(2)
    delta = g - r
    if np.linalg.norm(delta) < 0.3:
        delta = np.array([0.6, 0.0])
    pts = []
    for i in range(n_ctrl):
        t = i / float(n_ctrl - 1)
        p = r + t * delta
        pts.append([float(p[0]), float(p[1]), 0.44])
    knots = [float((i - 3) * interval) for i in range(n_ctrl + 4)]
    return pts, knots


class FakeScanWorker:
    """In-process fake implementing the synchronous worker step protocol."""

    def __init__(self):
        self.requests = []
        self.closed = False
        self.seq = 0
        self.traj = None

    def step(self, req):
        self.requests.append(req)
        if self.closed:
            raise RuntimeError("closed")
        request_replan = bool(req.get("request_replan"))
        goal = req.get("goal")
        planned = False
        new_traj = False
        plan_timeout = False
        if request_replan and goal is not None:
            self.seq += 1
            pts, knots = straight_bspline(req["pose"][:2], goal)
            self.traj = dict(traj_seq=self.seq, traj_id=self.seq, order=3,
                             knots=knots, pos_pts=pts, start_time=0.0)
            planned = True
            new_traj = True
        payload = (self.traj if self.traj is not None else
                   dict(traj_seq=0, traj_id=-1, order=3, knots=[], pos_pts=[],
                        start_time=0.0))
        resp = {
            "ok": True, "error": None, "ack_timeout": False,
            "plan_timeout": plan_timeout, "planned": planned,
            "new_traj_this_step": new_traj,
            "plan_requested": request_replan, "cloud_empty": False,
            "map_ms": 0.5, "plan_ms": 1.0 if request_replan else 0.0,
            "step_ms": 1.5, "sim_time": 10.0 + self.seq,
        }
        resp.update(payload)
        return resp

    def close(self):
        self.closed = True


class TestCoordinateConversion(unittest.TestCase):
    def test_habitat_ros_round_trip(self):
        cases = [
            ([0.0, 0.0], 0.0),
            ([1.25, -3.75], 0.5),
            ([-2.1, 4.4], -2.25),
            ([10.0, 2.0], 3.5),  # wrapped heading
        ]
        for xy, yaw in cases:
            ros = habitat_pose_to_ros(xy, yaw, camera_height=0.88, body_height=0.44)
            back = ros_pose_to_habitat(ros["body_xyz"], ros["yaw"])
            self.assertAlmostEqual(back["robot_xy"][0], xy[0], places=9)
            self.assertAlmostEqual(back["robot_xy"][1], xy[1], places=9)
            self.assertAlmostEqual(back["z"], 0.44, places=9)
            self.assertAlmostEqual(back["heading"], _wrap_angle(yaw), places=9)
            self.assertEqual(ros["sensor_xyz"][2], 0.88)
            # Quaternion rotates local +x onto heading direction in ENU.
            qx, qy, qz, qw = ros["quaternion"]
            x = 1.0 - 2.0 * (qy * qy + qz * qz)
            y = 2.0 * (qx * qy + qz * qw)
            self.assertAlmostEqual(x, math.cos(ros["yaw"]), places=9)
            self.assertAlmostEqual(y, math.sin(ros["yaw"]), places=9)

    def test_depth_backprojection_matches_camera_transform(self):
        h, w = 48, 64
        fx = fy = 40.0
        min_d, max_d = 0.5, 5.0
        depth_m = 1.0
        raw = np.full((h, w), (depth_m - min_d) / (max_d - min_d), dtype=np.float32)
        xyz = np.array([1.2, -0.7, 0.88])
        yaw = 0.6
        tf = np.array([
            [math.cos(yaw), -math.sin(yaw), 0, xyz[0]],
            [math.sin(yaw), math.cos(yaw), 0, xyz[1]],
            [0, 0, 1, xyz[2]],
            [0, 0, 0, 1],
        ], float)
        stride = 4
        cloud = depth_to_world_cloud(raw, tf, min_d, max_d, fx, fy,
                                     stride=stride, min_z=0.05, max_z=3.0,
                                     local_radius_m=10.0, robot_xy=xyz[:2])
        # Expected points for the same strided pixels using VLFM's formula.
        v_idx = np.arange(0, h, stride)
        u_idx = np.arange(0, w, stride)
        vv, uu = np.meshgrid(v_idx, u_idx, indexing="ij")
        z = np.full(vv.shape, depth_m)
        xc = (uu - w // 2) * z / fx
        yc = (vv - h // 2) * z / fy
        cam = np.stack((z, -xc, -yc), axis=-1).reshape(-1, 3)
        expected = cam @ tf[:3, :3].T + tf[:3, 3]
        expected = expected[(expected[:, 2] >= 0.05) & (expected[:, 2] <= 3.0)]
        self.assertEqual(len(cloud), len(expected))
        dist, _ = cKDTree(expected).query(cloud)
        self.assertLess(float(dist.max()), 1e-4)

    def test_depth_cloud_filters_floor_and_local_range(self):
        # Camera at z=0.88 looking horizontally; lower pixels can hit below floor
        # and points beyond local radius must be dropped.
        h, w = 48, 64
        fx = fy = 20.0
        raw = np.full((h, w), (4.0 - 0.5) / 4.5, dtype=np.float32)
        tf = np.eye(4)
        tf[2, 3] = 0.88
        cloud = depth_to_world_cloud(raw, tf, 0.5, 5.0, fx, fy,
                                     stride=2, min_z=0.05, max_z=2.5,
                                     local_radius_m=2.5, robot_xy=[0, 0])
        self.assertTrue(np.all(cloud[:, 2] >= 0.05 - 1e-6))
        self.assertTrue(np.all(cloud[:, 2] <= 2.5 + 1e-6))
        self.assertTrue(np.all(np.linalg.norm(cloud[:, :2], axis=1) <= 2.5 + 1e-5))


class TestLocalHorizonSubgoal(unittest.TestCase):
    def test_projection_and_progressive_advance(self):
        cfg = ScanPlannerConfig()
        robot = np.array([0.0, 0.0])
        raw_goal = np.array([12.0, 0.0])
        sub = project_local_horizon(robot, raw_goal, cfg.local_horizon_m)
        self.assertAlmostEqual(float(np.linalg.norm(sub - robot)),
                               cfg.local_horizon_m, places=6)
        self.assertTrue(np.allclose(sub, [2.5, 0.0]))

        # Near goal returns raw goal.
        near = project_local_horizon(np.array([11.0, 0.0]), raw_goal,
                                     cfg.local_horizon_m)
        self.assertTrue(np.allclose(near, raw_goal))

        active = None
        robot = np.array([0.0, 0.0])
        subgoals = []
        replans = 0
        for _ in range(80):
            sub, changed, is_local = next_local_subgoal(
                robot, raw_goal, active, cfg.local_horizon_m,
                cfg.subgoal_advance_radius_m, cfg.goal_switch_threshold_m)
            active = sub
            if changed:
                replans += 1
                subgoals.append(sub.copy())
            # Advance like a forward-stepping robot toward the subgoal.
            direction = sub - robot
            d = float(np.linalg.norm(direction))
            if d <= 1e-6:
                break
            robot = robot + min(cfg.forward_step, d) * direction / d
            if np.linalg.norm(robot - raw_goal) <= 0.30:
                break
        self.assertGreaterEqual(replans, 3)
        self.assertTrue(np.allclose(subgoals[0], [2.5, 0.0]))
        self.assertTrue(np.allclose(active, raw_goal))
        self.assertLessEqual(float(np.linalg.norm(robot - raw_goal)), 0.30)
        # Ensure all subgoals stay on the line and move forward monotonically.
        xs = [float(p[0]) for p in subgoals]
        self.assertEqual(xs, sorted(xs))

    def test_held_subgoal_while_far(self):
        active = np.array([2.5, 0.0])
        sub, changed, is_local = next_local_subgoal(
            np.array([0.25, 0.0]), np.array([12.0, 0.0]), active,
            2.5, 0.5, 0.5)
        self.assertTrue(np.allclose(sub, active))
        self.assertFalse(changed)
        self.assertTrue(is_local)

    def test_navigator_uses_local_horizon_goal(self):
        fake_box = {}

        def factory(_nav):
            w = FakeScanWorker()
            fake_box["worker"] = w
            return w

        nav = ScanPlannerNavigator(ScanPlannerConfig(), worker_factory=factory)
        res = nav.act([0.0, 0.0], 0.0, [10.0, 0.0], step=0, stop=False,
                      raw_depth=None)
        w = fake_box["worker"]
        self.assertTrue(len(w.requests) == 1)
        self.assertTrue(np.allclose(w.requests[0]["goal"], [2.5, 0.0]))
        self.assertIn("local_horizon", res.telemetry["approach_kind"])
        self.assertAlmostEqual(res.telemetry["goal_distance_m"], 10.0, places=6)
        # Advance close to the local subgoal: re-project 2.5 m ahead from the
        # current robot pose (2.1 + 2.5 = 4.6 m) and request a replan.
        res2 = nav.act([2.1, 0.0], 0.0, [10.0, 0.0], step=1, stop=False,
                       raw_depth=None)
        self.assertTrue(np.allclose(w.requests[-1]["goal"], [4.6, 0.0]))
        self.assertEqual(res2.telemetry["replan_reason"], "subgoal_advance")
        nav.close()


class TestTurnDirectionMemory(unittest.TestCase):
    def test_threshold_hysteresis_30deg_step(self):
        cfg = ScanPlannerConfig()
        # Within 20 deg: forward (hysteresis > half 30 deg step = 15 deg).
        action, status, used = decide_lookahead_action(math.radians(12.0), True, cfg, None)
        self.assertEqual(action, MOVE_FORWARD)
        action, _, _ = decide_lookahead_action(math.radians(19.0), True, cfg, None)
        self.assertEqual(action, MOVE_FORWARD)
        # Beyond 20 deg: turn in sign direction.
        action, _, _ = decide_lookahead_action(math.radians(25.0), True, cfg, None)
        self.assertEqual(action, TURN_LEFT)
        action, _, _ = decide_lookahead_action(math.radians(-25.0), True, cfg, None)
        self.assertEqual(action, TURN_RIGHT)
        # Forward safety overrides only when aligned.
        action, status, _ = decide_lookahead_action(math.radians(5.0), False, cfg, None)
        self.assertIsNone(action)
        self.assertEqual(status, "forward_blocked")
        action, _, _ = decide_lookahead_action(math.radians(30.0), False, cfg, TURN_LEFT)
        self.assertEqual(action, TURN_LEFT)

    def test_cross_replan_critical_zone_memory_prevents_lrl(self):
        cfg = ScanPlannerConfig()
        memory = None
        actions = []
        # Sequence of lookahead errors across replans around +/-180 deg.
        # Without memory the raw signs would alternate L-R-L-R.
        deltas_deg = [170.0, -176.0, 174.0, -172.0, 178.0]
        used_flags = []
        for d in deltas_deg:
            action, status, used = decide_lookahead_action(
                math.radians(d), True, cfg, memory)
            used_flags.append(used)
            self.assertEqual(action, TURN_LEFT)
            if action in (TURN_LEFT, TURN_RIGHT):
                memory = action
            actions.append(action)
        self.assertTrue(any(used_flags))
        # No L-R-L / R-L-R alternation.
        for a, b, c in zip(actions, actions[1:], actions[2:]):
            self.assertFalse(a != b and b != c and a == c)
        # Subsequent aligned small errors go forward.
        action, _, _ = decide_lookahead_action(math.radians(10.0), True, cfg, memory)
        self.assertEqual(action, MOVE_FORWARD)

        # Opposite critical sign with right-turn memory continues right.
        memory_r = TURN_RIGHT
        seq = []
        for d in [-170.0, 176.0, -174.0, 172.0]:
            action, _, _ = decide_lookahead_action(
                math.radians(d), True, cfg, memory_r)
            self.assertEqual(action, TURN_RIGHT)
            memory_r = action
            seq.append(action)
        self.assertEqual(set(seq), {TURN_RIGHT})

    def test_turn_memory_persists_across_replans_in_navigator(self):
        cfg = ScanPlannerConfig()
        fake_box = {}

        def factory(_nav):
            w = FakeScanWorker()
            fake_box["worker"] = w
            return w

        nav = ScanPlannerNavigator(cfg, worker_factory=factory)
        res = nav.act([0.0, 0.0], 0.0, [2.0, 0.0], step=0, stop=False,
                      raw_depth=None)
        self.assertEqual(res.action, MOVE_FORWARD)
        # Force a lookahead angle near +pi then a replan to -pi; memory must
        # keep the same turn direction.
        nav.turn_memory_dir = TURN_LEFT
        a1, _, used1 = decide_lookahead_action(
            math.radians(175.0), True, cfg, nav.turn_memory_dir)
        self.assertEqual(a1, TURN_LEFT)
        nav.turn_memory_dir = a1
        a2, _, used2 = decide_lookahead_action(
            math.radians(-175.0), True, cfg, nav.turn_memory_dir)
        self.assertEqual(a2, TURN_LEFT)
        self.assertTrue(used2)
        self.assertEqual(nav.turn_memory_dir, TURN_LEFT)
        nav.close()


class TestEpisodeResetAndBackendContract(unittest.TestCase):
    def test_reset_clears_state_and_recreates_worker(self):
        created = []

        def factory(_nav):
            w = FakeScanWorker()
            created.append(w)
            return w

        nav = ScanPlannerNavigator(ScanPlannerConfig(), worker_factory=factory)
        nav.act([0.0, 0.0], 0.0, [2.0, 0.0], step=0, stop=False, raw_depth=None)
        self.assertEqual(len(created), 1)
        w = created[0]
        self.assertFalse(w.closed)
        # Pollute all per-episode state.
        nav.trajectory_pts = np.zeros((5, 2))
        nav.active_goal = np.array([1.0, 2.0])
        nav.active_subgoal = np.array([1.0, 2.0])
        nav.progress = 1.2
        nav.blacklist_goal([1.0, 2.0], 3, "test")
        nav._add_collision_points([0.5, 0.0])
        nav.turn_memory_dir = TURN_LEFT
        nav.window.append(dict(step=0))
        nav.action_window.append(TURN_LEFT)
        nav.arrival_count = 4
        nav.replan_count = 9
        nav.scan_timeout_count = 2
        nav.reset()
        self.assertTrue(w.closed)
        self.assertIsNone(nav._worker)
        self.assertIsNone(nav.trajectory_pts)
        self.assertIsNone(nav.active_goal)
        self.assertIsNone(nav.active_subgoal)
        self.assertEqual(nav.progress, 0.0)
        self.assertEqual(len(nav.blacklist), 0)
        self.assertEqual(len(nav.temporary_collision_points), 0)
        self.assertIsNone(nav.turn_memory_dir)
        self.assertEqual(len(nav.window), 0)
        self.assertEqual(len(nav.action_window), 0)
        self.assertEqual(nav.arrival_count, 0)
        self.assertEqual(nav.replan_count, 0)
        self.assertEqual(nav.scan_timeout_count, 0)
        self.assertEqual(nav.scan_step_ms_n, 0)
        # New episode creates a fresh worker only when used again.
        self.assertEqual(len(created), 1)
        nav.act([0.0, 0.0], 0.0, [2.0, 0.0], step=0, stop=False, raw_depth=None)
        self.assertEqual(len(created), 2)
        self.assertFalse(created[1].closed)
        nav.close()
        self.assertTrue(created[1].closed)

    def test_self_motion_collision_injects_points_and_replans(self):
        created = []

        def factory(_nav):
            w = FakeScanWorker()
            created.append(w)
            return w

        nav = ScanPlannerNavigator(ScanPlannerConfig(), worker_factory=factory)
        r0 = nav.act([0.0, 0.0], 0.0, [2.0, 0.0], step=0, stop=False,
                     raw_depth=None)
        self.assertEqual(r0.action, MOVE_FORWARD)
        self.assertEqual(len(nav.temporary_collision_points), 0)
        # Robot did not move after MOVE_FORWARD -> actual collision feedback.
        r1 = nav.act([0.0, 0.0], 0.0, [2.0, 0.0], step=1, stop=False,
                     raw_depth=None)
        w = created[0]
        self.assertEqual(nav.actual_collision_count, 1)
        self.assertGreater(len(nav.temporary_collision_points), 0)
        self.assertEqual(nav.temporary_collision_points[-1].shape[1], 3)
        self.assertTrue(w.requests[-1]["request_replan"])
        self.assertTrue(np.linalg.norm(w.requests[-1]["cloud"]) > 0)
        self.assertIn("actual_collision", nav.replan_reasons)
        self.assertTrue(nav._last_telemetry["self_collision_now"])
        self.assertEqual(nav._last_telemetry["legacy_fallback"], False)
        nav.close()

    def test_geometric_scan_recovery_turns_without_planning(self):
        created = []

        def factory(_nav):
            w = FakeScanWorker()
            created.append(w)
            return w

        nav = ScanPlannerNavigator(ScanPlannerConfig(), worker_factory=factory)
        nav.arm_geometric_scan()
        self.assertTrue(nav.geometric_scan_active())
        self.assertEqual(nav.geometric_scan_cycles, 1)
        turns = 0
        steps = nav.config.geometric_scan_turn_steps
        for i in range(steps):
            res = nav.act([0.0, 0.0], 0.0, [2.0, 0.0], step=i, stop=False,
                          raw_depth=None, geometric_recovery_only=True)
            self.assertEqual(res.action, TURN_LEFT)
            self.assertEqual(res.status, "geometric_scan")
            turns += 1
        self.assertTrue(nav.geometric_scan_active())  # escape phase armed
        self.assertEqual(turns, steps)
        self.assertEqual(nav.geometric_scan_turns, steps)
        escape_steps = nav.config.geometric_escape_steps
        for j in range(escape_steps):
            res = nav.act([0.0, 0.0], 0.0, [2.0, 0.0], step=steps + j,
                          stop=False, raw_depth=None, geometric_recovery_only=True)
            self.assertIn(res.action, (MOVE_FORWARD, TURN_LEFT, TURN_RIGHT))
            self.assertTrue(res.status.startswith("geometric_escape_"))
        self.assertFalse(nav.geometric_scan_active())
        self.assertEqual(nav.geometric_escape_turns, escape_steps)
        w = created[0]
        self.assertTrue(all(not r["request_replan"] and r.get("goal") is None
                            for r in w.requests))
        self.assertEqual(nav.scan_plan_calls, 0)
        nav.close()

    def test_all_blacklisted_unfreezes_earliest_without_legacy(self):
        nav = ScanPlannerNavigator(ScanPlannerConfig(), worker_factory=lambda _n: FakeScanWorker())
        nav.blacklist_goal([0.0, 0.0], 0, "a", cooldown=50)
        nav.blacklist_goal([1.0, 0.0], 2, "b", cooldown=10)
        frontiers = np.array([[0.0, 0.0], [1.0, 0.0]])
        usable = nav.filter_frontiers(frontiers, 3)
        self.assertEqual(len(usable), 0)
        entry = nav.unfreeze_earliest(3)
        self.assertIsNotNone(entry)
        # Entry with smallest expiry (goal 1 at step 2+10=12) is released first.
        self.assertTrue(np.allclose(entry["xy"], [1.0, 0.0]))
        usable = nav.filter_frontiers(frontiers, 3)
        self.assertEqual(len(usable), 1)
        self.assertTrue(np.allclose(usable[0], [1.0, 0.0]))
        self.assertEqual(nav.blacklist_unfreeze_count, 1)
        self.assertEqual(nav.summary_fields()["legacy_fallback_steps"], 0)
        nav.close()

    def test_bspline_sampling_and_duration(self):
        pts, knots = straight_bspline([0.0, 0.0], [2.0, 0.0])
        poly, duration = sample_bspline_trajectory(pts, knots, 3)
        self.assertGreater(len(poly), 2)
        self.assertGreater(duration, 0.0)
        self.assertTrue(np.isfinite(poly).all())
        # Sampling moves monotonically +x along the synthetic line.
        self.assertGreater(poly[-1, 0], poly[0, 0])
        q0 = evaluate_uniform_bspline(pts, knots, 3, 0.0)
        self.assertIsNotNone(q0)
        self.assertAlmostEqual(float(q0[2]), 0.44, places=6)


if __name__ == "__main__":
    unittest.main()
