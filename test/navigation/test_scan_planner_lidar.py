"""Unit tests for the N2-L (LiDAR-input) SCAN-Planner branch."""
import unittest

import numpy as np

from vlfm.navigation.astar_lookahead import MOVE_FORWARD
from vlfm.navigation.scan_planner_adapter import (
    ScanPlannerConfig,
    ScanPlannerNavigator,
    make_lidar_scan_config,
)


def straight_bspline(robot_xy, goal_xy, n_ctrl=8, interval=0.2):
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


class FakeLidarWorker:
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
            "plan_timeout": False, "planned": planned,
            "new_traj_this_step": new_traj,
            "plan_requested": request_replan, "cloud_empty": False,
            "map_ms": 0.5, "plan_ms": 1.0 if request_replan else 0.0,
            "step_ms": 1.5, "sim_time": 10.0 + self.seq,
        }
        resp.update(payload)
        return resp

    def close(self):
        self.closed = True


class TestScanPlannerLidarConfig(unittest.TestCase):
    def test_default_remains_rgbd_and_lidar_config_explicit(self):
        default = ScanPlannerConfig()
        self.assertEqual(default.cloud_source, "rgbd")
        self.assertAlmostEqual(default.camera_height_m, 0.88)
        lidar = make_lidar_scan_config(robot_radius_m=0.18)
        self.assertEqual(lidar.cloud_source, "lidar")
        self.assertAlmostEqual(lidar.robot_radius_m, 0.18)
        self.assertAlmostEqual(lidar.camera_height_m, 0.65)
        self.assertAlmostEqual(lidar.lidar_sensor_height_m, 0.65)
        self.assertAlmostEqual(lidar.lidar_local_radius_m, 5.0)
        self.assertEqual(lidar.to_dict()["cloud_source"], "lidar")

    def test_invalid_configuration_rejected(self):
        with self.assertRaises(ValueError):
            ScanPlannerConfig(cloud_source="radar")
        with self.assertRaises(ValueError):
            ScanPlannerConfig(cloud_source="lidar", camera_height_m=0.88,
                              lidar_sensor_height_m=0.65)
        with self.assertRaises(ValueError):
            make_lidar_scan_config(lidar_stride=0)
        with self.assertRaises(ValueError):
            make_lidar_scan_config(lidar_local_radius_m=0.0)


class TestScanPlannerLidarCloud(unittest.TestCase):
    def _nav(self, **cfg_kwargs):
        box = {}

        def factory(_nav):
            w = FakeLidarWorker()
            box["worker"] = w
            return w

        nav = ScanPlannerNavigator(
            make_lidar_scan_config(robot_radius_m=0.18, **cfg_kwargs),
            worker_factory=factory)
        return nav, box

    def test_lidar_cloud_keeps_low_obstacles_and_filters(self):
        nav, box = self._nav()
        # World-frame LiDAR points:
        #  - low obstacle points at z=0.08/0.20/0.40 within local radius 5 m
        #  - floor (z=0.01) removed, high (z=3.0) removed, far (x=6) removed
        #  - NaN removed
        pts = np.array([
            [2.0, 0.0, 0.08],   # low obstacle (chair leg/base level)
            [2.0, 0.2, 0.20],   # low obstacle
            [2.2, -0.3, 0.40],  # mid-low obstacle
            [1.0, 0.0, 0.01],   # floor -> removed
            [1.5, 0.0, 3.00],   # above max_z -> removed
            [6.0, 0.0, 0.30],   # outside local radius -> removed
            [np.nan, 0.0, 0.30],
        ], dtype=np.float64)
        res = nav.act([0.0, 0.0], 0.0, [2.0, 0.0], step=0, stop=False,
                      raw_depth=None, lidar_points=pts)
        w = box["worker"]
        self.assertEqual(len(w.requests), 1)
        cloud = np.asarray(w.requests[0]["cloud"], dtype=float)
        self.assertGreaterEqual(len(cloud), 3)
        # Low points must survive into the SCAN cloud.
        for target in ([2.0, 0.0, 0.08], [2.0, 0.2, 0.20], [2.2, -0.3, 0.40]):
            d = np.min(np.linalg.norm(cloud - np.asarray(target), axis=1))
            self.assertLess(d, 1e-5)
        self.assertTrue(np.all(cloud[:, 2] >= 0.05 - 1e-6))
        self.assertTrue(np.all(cloud[:, 2] <= 2.5 + 1e-6))
        self.assertFalse(np.any(np.isnan(cloud)))
        self.assertTrue(np.all(cloud[:, 0] <= 5.0 + 1e-6))
        self.assertEqual(res.telemetry["backend"], "scan_planner_lidar")
        self.assertEqual(res.telemetry["cloud_source"], "lidar")
        self.assertEqual(res.telemetry["legacy_fallback"], False)
        self.assertGreaterEqual(res.telemetry["cloud_low_points"], 3)
        self.assertIn(res.action, (MOVE_FORWARD, 2, 3, 0))
        nav.close()

    def test_lidar_missing_points_is_error_no_rgbd_fallback(self):
        nav, box = self._nav()
        with self.assertRaises(RuntimeError):
            nav.act([0.0, 0.0], 0.0, [2.0, 0.0], step=0, stop=False,
                    raw_depth=np.full((8, 8), 0.5), lidar_points=None)
        # No silent fallback / no worker call happened.
        self.assertNotIn("worker", box)
        nav.close()

    def test_lidar_stride_and_max_points(self):
        nav, _ = self._nav(lidar_stride=2, lidar_max_points=7)
        pts = np.zeros((1000, 3), dtype=np.float64)
        pts[:, 0] = 1.0 + np.linspace(0.0, 1.0, 1000)
        pts[:, 1] = 0.5
        pts[:, 2] = 0.2
        cloud = nav._lidar_cloud(pts, np.array([0.0, 0.0]))
        self.assertLessEqual(len(cloud), 7)
        self.assertGreater(len(cloud), 0)
        self.assertEqual(cloud.dtype, np.float32)
        nav.close()

    def test_lidar_observe_and_geometric_recovery_use_lidar(self):
        nav, box = self._nav()
        pts = np.array([[1.0, 0.0, 0.10], [1.2, 0.1, 0.45]], dtype=np.float64)
        nav.observe_from_observation(
            raw_depth=None, tf_camera_to_episodic=None, min_depth=0.5,
            max_depth=5.0, fx=300.0, fy=300.0, robot_xy=[0.0, 0.0],
            heading=0.0, camera_height=0.65, step=0, lidar_points=pts)
        self.assertEqual(len(box["worker"].requests), 1)
        cloud0 = np.asarray(box["worker"].requests[0]["cloud"], dtype=float)
        self.assertEqual(len(cloud0), 2)
        nav.arm_geometric_scan()
        res = nav.act([0.0, 0.0], 0.0, [2.0, 0.0], step=1, stop=False,
                      raw_depth=None, lidar_points=pts, geometric_recovery_only=True)
        self.assertEqual(res.status, "geometric_scan")
        self.assertEqual(res.telemetry["cloud_source"], "lidar")
        self.assertEqual(res.telemetry["backend"], "scan_planner_lidar")
        self.assertEqual(len(box["worker"].requests), 2)
        nav.close()

    def test_lidar_self_collision_injects_points_into_lidar_cloud(self):
        nav, box = self._nav()
        # Side points keep the first forward step safe; action should be forward.
        pts0 = np.array([[0.0, 1.0, 0.20], [-1.0, 0.5, 0.10]], dtype=np.float64)
        r0 = nav.act([0.0, 0.0], 0.0, [2.0, 0.0], step=0, stop=False,
                     raw_depth=None, lidar_points=pts0)
        self.assertEqual(r0.action, MOVE_FORWARD)
        n0 = len(np.asarray(box["worker"].requests[-1]["cloud"]))
        # Robot did not move after MOVE_FORWARD -> self-motion collision feedback.
        r1 = nav.act([0.0, 0.0], 0.0, [2.0, 0.0], step=1, stop=False,
                     raw_depth=None, lidar_points=pts0)
        self.assertTrue(nav._last_telemetry["self_collision_now"])
        self.assertEqual(nav.actual_collision_count, 1)
        self.assertGreater(len(nav.temporary_collision_points), 0)
        cloud1 = np.asarray(box["worker"].requests[-1]["cloud"], dtype=float)
        self.assertGreater(len(cloud1), n0)
        self.assertTrue(box["worker"].requests[-1]["request_replan"])
        self.assertIn("actual_collision", nav.replan_reasons)
        self.assertEqual(nav._last_telemetry["cloud_source"], "lidar")
        self.assertGreater(nav._last_telemetry["cloud_low_points"], 0)
        self.assertEqual(nav._last_telemetry["legacy_fallback"], False)
        nav.close()


if __name__ == "__main__":
    unittest.main()
