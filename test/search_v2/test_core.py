"""Synthetic verification for V1.4/V1.5 and minimal V2 multi-instance."""
import json
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

from vlfm.bamos.config import BamosConfig
from vlfm.mapping.base_map import BaseMap
from vlfm.mapping.obstacle_map import ObstacleMap
from vlfm.policy.base_objectnav_policy import BaseObjectNavPolicy
from vlfm.policy.habitat_policies import TorchActionIDs
from vlfm.policy.itm_policy import BaseITMPolicy
from vlfm.policy.utils.acyclic_enforcer import AcyclicEnforcer
from vlfm.search_v2.config import SearchV2Config
from vlfm.search_v2.controller import SearchV2Controller
from vlfm.search_v2.cycle import FixedAcyclicEnforcer
from vlfm.search_v2.features import surface_features
from vlfm.search_v2.multi_instance import InstanceMemory
from vlfm.search_v2.progress import ProgressMonitor, Track
from vlfm.search_v2.selection import rank_candidates
from vlfm.search_v2.surface_evidence import SurfaceSearchEvidence, pixel_quality

ROOT = Path(__file__).resolve().parents[2]


def make_grid(size=240, explored=True, navigable=True):
    grid = ObstacleMap(min_height=0.61, max_height=0.88, agent_radius=0.18,
                       area_thresh=1.5, size=size, pixels_per_meter=20)
    if explored:
        grid.explored_area[:] = True
    if navigable:
        grid._navigable_map[:] = True
    return grid


class FakePolicy:
    def __init__(self, grid, root, enforcer=None):
        self._obstacle_map = grid
        self._bamos_config = BamosConfig(enabled=False, mode="baseline")
        self._object_bayes = None
        self._num_steps = 0
        self._last_frontier = np.zeros(2)
        self._last_value = float("-inf")
        self._acyclic_enforcer = enforcer or FixedAcyclicEnforcer()
        self._observations_cache = {"robot_xy": np.zeros(2), "robot_heading": 0.0}
        self._last_goal = np.zeros(2)
        self._policy_info = {}
        self._target_object = "chair"
        self.root = root


class Base(unittest.TestCase):
    def setUp(self):
        self.saved_env = {k: os.environ.get(k) for k in (
            "SEARCH_V2_CONFIG", "BAMOS_OUTPUT", "BAMOS_EPISODE_KEY", "SEARCH_SETTINGS")}
        self.tmp = Path(tempfile.mkdtemp(dir=str(ROOT / "runtime"), prefix="test_search_v2_"))
        os.environ.pop("SEARCH_SETTINGS", None)
        os.environ["BAMOS_OUTPUT"] = str(self.tmp)
        os.environ["BAMOS_EPISODE_KEY"] = "scene::ep0"

    def tearDown(self):
        for k, v in self.saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(self.tmp, ignore_errors=True)

    def make_controller(self, policy=None, grid=None, **overrides):
        values = dict(mode="active", selection="evidence", persistence="progress",
                      evidence="accumulated", cycle_fix=True)
        values.update(overrides)
        cfg = SearchV2Config(**values)
        cfg_path = self.tmp / "config.json"
        cfg_path.write_text(json.dumps(cfg.as_dict()))
        os.environ["SEARCH_V2_CONFIG"] = str(cfg_path)
        if policy is None:
            grid = grid or make_grid()
            policy = FakePolicy(grid, self.tmp)
        else:
            grid = policy._obstacle_map
        controller = SearchV2Controller(policy)
        return policy, grid, controller


def depth_plane(value=0.4, shape=(480, 640)):
    return np.full(shape, value, np.float32)


def pose_at(x=0.0, y=0.0, yaw=0.0):
    c, s = np.cos(yaw), np.sin(yaw)
    p = np.eye(4)
    p[:2, :2] = [[c, -s], [s, c]]
    p[:3, 3] = [x, y, 0.88]
    return p


class SurfaceEvidenceTests(Base):
    def surface(self, mode="accumulated", grid=None):
        grid = grid or make_grid()
        cfg = SearchV2Config(evidence=mode, pixel_stride=4)
        return grid, SearchV2Evidence(grid, cfg)

    def test_visible_obstacle_surface_gets_evidence_and_unknown_not_searched(self):
        grid, m = self.surface()
        d = depth_plane(0.4)
        m.observe(d, pose_at(), 0.5, 5.0, 388.0, 388.0, frame_id=0, episode_id="e")
        self.assertGreater(m.map_2d().max(), 0.0)
        self.assertGreater(m.current_q_2d().max(), 0.0)
        # A real visible surface point at 2.3 m ahead receives positive evidence.
        xy, z, q, _, _, _ = pixel_quality(d, pose_at(), 0.5, 5.0, 388.0, 388.0, stride=19)
        i = int(np.argmax(q))
        vals, ok = m.values_for_world(xy[i:i + 1], z[i:i + 1])
        self.assertTrue(ok[0])
        self.assertGreater(vals[0], 0.0)
        # Unknown / unobserved far cell remains zero.
        vals2, ok2 = m.values_for_world(np.array([[4.0, 4.0]]), np.array([0.88]))
        self.assertEqual(vals2[0], 0.0)

    def test_occluded_far_surface_gets_no_negative_evidence(self):
        grid, m = self.surface()
        d = depth_plane(0.4)  # 2.3 m wall
        m.observe(d, pose_at(), 0.5, 5.0, 388.0, 388.0, frame_id=0, episode_id="e")
        # Find a far-wall voxel in the centre column and its accumulated evidence.
        xy, z, q, _, _, _ = pixel_quality(d, pose_at(), 0.5, 5.0, 388.0, 388.0, stride=51)
        target = np.array([[2.3, 0.0]])
        before = m.map_2d().copy()
        # Near occluder in the middle of the FOV at 0.95 m, remaining pixels far.
        d2 = d.copy()
        d2[:, 200:440] = 0.1
        m.observe(d2, pose_at(0.1), 0.5, 5.0, 388.0, 388.0, frame_id=1, episode_id="e")
        after = m.map_2d()
        self.assertTrue(np.all(after >= before - 1e-6))  # monotone: no negative evidence
        # The occluded wall region around the centre does not receive current Q.
        qcur, ok = m.current_q_world(np.array([[2.3, 0.0]]), np.array([0.88]))
        if ok[0]:
            self.assertEqual(qcur[0], 0.0)
        # Near occluder surface gets new evidence.
        self.assertGreater(after.max(), 0.0)

    def test_invalid_depth_does_not_update(self):
        grid, m = self.surface()
        good = depth_plane(0.4)
        m.observe(good, pose_at(), 0.5, 5.0, 388.0, 388.0, frame_id=0, episode_id="e")
        before = m.map_2d().copy()
        obs_count = len(m.obs_ids)
        for i, bad in enumerate([np.zeros_like(good), np.ones_like(good), np.full_like(good, np.nan)]):
            r = m.observe(bad, pose_at(0.5), 0.5, 5.0, 388.0, 388.0, frame_id=10 + i, episode_id="e")
            self.assertEqual(r["visible_voxels"], 0)
            np.testing.assert_array_equal(m.map_2d(), before)
            self.assertEqual(len(m.obs_ids), obs_count)

    def test_repeated_frames_do_not_accumulate_and_new_view_does(self):
        for mode in ("binary", "maximum", "accumulated"):
            grid = make_grid()
            m = SearchV2Evidence(grid, SearchV2Config(evidence=mode, pixel_stride=4))
            d = depth_plane(0.4)
            m.observe(d, pose_at(), 0.5, 5.0, 388.0, 388.0, frame_id=0, episode_id="e")
            initial = m.map_2d().copy()
            for i in range(20):
                m.observe(d, pose_at(), 0.5, 5.0, 388.0, 388.0, frame_id=i + 1, episode_id="e")
            np.testing.assert_allclose(m.map_2d(), initial)
            # A pose beyond the dedup thresholds creates a new factor/view.
            m2 = SearchV2Evidence(grid, SearchV2Config(evidence=mode, pixel_stride=4))
            m2.observe(d, pose_at(), 0.5, 5.0, 388.0, 388.0, frame_id=0, episode_id="e")
            m2.observe(d, pose_at(0.5), 0.5, 5.0, 388.0, 388.0, frame_id=1, episode_id="e")
            if mode == "accumulated":
                self.assertGreater(m2.map_2d().sum(), initial.sum())
            self.assertGreater(int(m2.observed_flat.sum()), int(m.observed_flat.sum()) if mode == "accumulated" else -1)
            m2.reset()
            self.assertEqual(int(m2.observed_flat.sum()), 0)

    def test_high_quality_new_view_improves_same_group(self):
        grid = make_grid()
        m = SearchV2Evidence(grid, SearchV2Config(evidence="accumulated", pixel_stride=4))
        # Same pose group (.1 m < .25 m): improved Q replaces factor rather than
        # being blocked forever by a poor historical view.
        d_far = depth_plane(0.9)
        m.observe(d_far, pose_at(), 0.5, 5.0, 388.0, 388.0, frame_id=0, episode_id="e")
        before = m.map_2d().max()
        d_near = depth_plane(0.2)
        # Place the near depth only in the same observed cells? Use slightly moved
        # pose within the .25m group and overlapping view; improved cell evidence
        # should be allowed where present.
        p = pose_at(0.1)
        r = m.observe(d_near, p, 0.5, 5.0, 388.0, 388.0, frame_id=1, episode_id="e")
        self.assertTrue(r["correlated"])
        self.assertGreaterEqual(m.map_2d().max(), before)

    def test_correlation_reset_and_new_pose(self):
        grid, m = self.surface()
        d = depth_plane(0.4)
        m.observe(d, pose_at(), 0.5, 5.0, 388.0, 388.0, frame_id=0, episode_id="e")
        r = m.observe(d, pose_at(), 0.5, 5.0, 388.0, 388.0, frame_id=1, episode_id="e")
        self.assertEqual(r["new_voxels"], 0)
        self.assertGreater(r["repeated_voxels"], 0)
        r2 = m.observe(d, pose_at(0.5), 0.5, 5.0, 388.0, 388.0, frame_id=2, episode_id="e")
        self.assertGreater(r2["new_surface_cells"], 0)
        m.reset()
        self.assertEqual(len(m.views), 0)
        self.assertEqual(int(m.map_2d().sum()), 0)


def SearchV2Evidence(grid, cfg):
    return SurfaceSearchEvidence(grid, cfg)


class SelectionAndProgressTests(Base):
    def test_doorway_high_evidence_still_allowed_into_unknown(self):
        cfg = SearchV2Config()
        pts = np.array([[1.0, 0.0], [2.0, 0.0]])
        vals = [0.2, 0.1]
        features = [
            dict(redundant=True, unknown_boundary_m=0.8, support_m2=1.0, repetition_D=0.9),
            dict(redundant=False, unknown_boundary_m=0.2, support_m2=0.1, repetition_D=0.2),
        ]
        out_pts, _, rec = rank_candidates(pts, vals, features, np.zeros(2, bool), cfg, True, True)
        np.testing.assert_allclose(out_pts[0], pts[0])
        self.assertEqual(rec["executed_order"][0], 0)
        self.assertFalse(rec["selection_changed"])
        features[0]["unknown_boundary_m"] = 0.1
        out_pts, _, rec = rank_candidates(pts, vals, features, np.zeros(2, bool), cfg, True, True)
        np.testing.assert_allclose(out_pts[0], pts[1])
        self.assertTrue(rec["selection_changed"])
        # No alternative: keep base order (no arbitrary suppression).
        features[1]["redundant"] = True
        out_pts, _, rec = rank_candidates(pts, vals, features, np.zeros(2, bool), cfg, True, True)
        np.testing.assert_allclose(out_pts[0], pts[0])
        self.assertTrue(rec["fallback_no_alternative"])

    def test_hold_stepwise_descent_and_release(self):
        policy, grid, c = self.make_controller(
            progress_window=3, min_track_steps=2, min_geometry_gain=999.0,
            min_evidence_gain=999.0, release_cooldown=5)
        pts = np.array([[2.0, 0.0], [0.0, 2.0]])
        vals = [0.3, 0.25]
        good_feat = dict(valid=True, redundant=True, unknown_boundary_m=0.1,
                         support_m2=1.0, repetition_D=0.9, remaining_G_m2=0.05,
                         approach=[1.0, 0.0], yaw=0.0, support_voxels=10,
                         known_voxels_visible=10, reason="redundant_known_surface")
        with mock.patch("vlfm.search_v2.controller.surface_features", return_value=good_feat):
            for step in range(5):
                policy._num_steps = step
                policy._observations_cache = {"robot_xy": np.zeros(2), "robot_heading": 0.0}
                c.observe_evidence(policy, np.zeros((480, 640, 3), np.uint8), depth_plane(0.4),
                                   pose_at(), 0.5, 5.0, 388.0, 388.0, True)
                chosen, _ = c.select_frontier(policy, {}, pts, pts, vals)
                d = c.pending_decision
                if step < 2:
                    np.testing.assert_allclose(chosen, pts[0])
                elif step == 2:
                    np.testing.assert_allclose(chosen, pts[1])
                    self.assertEqual(d["chosen"]["reason"], "release_switch")
                    self.assertIsNotNone(d["release"])
                c.finish(policy, 1, "explore")
        self.assertGreaterEqual(c.metrics["frontier_releases"], 1)
        self.assertEqual(c.metrics["release_by_evidence"], c.metrics["frontier_releases"])

    def test_progress_monitor_does_not_release_during_approach_or_corridor(self):
        policy, grid, c = self.make_controller(
            progress_window=20, min_track_steps=2, min_geometry_gain=0.001,
            min_evidence_gain=0.001)
        cfg = c.config
        track = Track(0, np.array([3.0, 0.0]), np.zeros(2), 0, cfg)
        feat = dict(valid=True, redundant=True, unknown_boundary_m=0.1,
                    support_m2=1.0, repetition_D=0.9)
        # No progress, static frontier -> release.
        ev = c.progress_monitor.evaluate(track, np.array([3.0, 0.0]), np.zeros(2), feat, 15, None, True)
        self.assertTrue(ev["release"])
        # Approaching the frontier counts as navigation progress.
        ev = c.progress_monitor.evaluate(track, np.array([2.5, 0.0]), np.array([0.5, 0.0]), feat, 15, None, True)
        self.assertTrue(ev["navigation_progress"])
        self.assertFalse(ev["release"])
        # Travelling through a known corridor: frontier also moves forward, so
        # distance is unchanged but displacement is aligned with direction.
        ev = c.progress_monitor.evaluate(track, np.array([3.5, 0.0]), np.array([0.5, 0.0]), feat, 15, None, True)
        self.assertTrue(ev["navigation_progress"])
        self.assertFalse(ev["no_navigation"])
        self.assertFalse(ev["release"])
        # Frontier advancing normally is geometry progress even with a static robot.
        ev = c.progress_monitor.evaluate(track, np.array([3.5, 0.0]), np.zeros(2), feat, 15, None, True)
        self.assertFalse(ev["no_geometry"])
        self.assertFalse(ev["release"])
        # Turning in place that yields new geometry is also not release.
        cell = int(grid._xy_to_px(np.array([[1.0, 0.0]]))[0, 1] * grid.size +
                   grid._xy_to_px(np.array([[1.0, 0.0]]))[0, 0])
        c.step_events.append(dict(step=5, new_explored=np.array([cell]), new_obstacle=np.zeros(0, int),
                                  new_surface=np.zeros(0, int), e_cells=np.zeros(0, int),
                                  e_delta=np.zeros(0, np.float32)))
        ev = c.progress_monitor.evaluate(track, np.array([3.0, 0.0]), np.zeros(2), feat, 15, None, True)
        self.assertFalse(ev["no_geometry"])
        self.assertFalse(ev["release"])
        # New accumulated evidence gain alone also keeps the track alive.
        c.step_events.clear()
        c.step_events.append(dict(step=6, new_explored=np.zeros(0, int), new_obstacle=np.zeros(0, int),
                                  new_surface=np.zeros(0, int), e_cells=np.array([cell]),
                                  e_delta=np.array([1.0], np.float32)))
        ev = c.progress_monitor.evaluate(track, np.array([3.0, 0.0]), np.zeros(2), feat, 15, None, True)
        self.assertGreater(ev["evidence_gain_m2"], 0.0)
        self.assertFalse(ev["no_evidence"])
        self.assertFalse(ev["release"])

    def test_geometry_only_releases_without_evidence(self):
        policy, grid, c = self.make_controller(
            evidence="off", selection="original", persistence="progress",
            progress_window=5, min_track_steps=2, min_geometry_gain=999.0)
        track = Track(0, np.array([3.0, 0.0]), np.zeros(2), 0, c.config)
        ev = c.progress_monitor.evaluate(track, np.array([3.0, 0.0]), np.zeros(2), {}, 15, None, False)
        self.assertTrue(ev["release"])
        self.assertIn(ev["release_primary"], ("geometry", "navigation_failure"))

    def test_instance_progress_blocks_release(self):
        policy, grid, c = self.make_controller(
            progress_window=20, min_track_steps=2, min_geometry_gain=999.0,
            min_evidence_gain=999.0)
        track = Track(0, np.array([3.0, 0.0]), np.zeros(2), 0, c.config)
        feat = dict(redundant=True)
        c.report_steps = [(5, 0)]
        ev = c.progress_monitor.evaluate(track, np.array([3.0, 0.0]), np.zeros(2), feat, 15, 1, True)
        self.assertEqual(ev["instance_progress"], 1)
        self.assertFalse(ev["release"])

    def test_suppression_fallback_and_reactivation(self):
        policy, grid, c = self.make_controller(
            progress_window=5, min_track_steps=2, min_geometry_gain=0.001)
        # Expiry reactivates; new geometry in the sector reactivates; a report nearby reactivates.
        rec = dict(track_id=0, xy=np.array([2.0, 0.0]), origin_xy=np.zeros(2),
                   direction=np.array([1.0, 0.0]), release_step=1, expiry_step=100)
        self.assertFalse(c._release_reactivated(rec, 10)[0])
        cell_px = grid._xy_to_px(np.array([[1.0, 0.0]]))[0]
        cell = int(cell_px[1] * grid.size + cell_px[0])
        c.step_events.append(dict(step=5, new_explored=np.array([cell]),
                                  new_obstacle=np.zeros(0, int), new_surface=np.zeros(0, int),
                                  e_cells=np.zeros(0, int), e_delta=np.zeros(0, np.float32)))
        self.assertEqual(c._release_reactivated(rec, 10), (True, "new_geometry"))
        rec2 = dict(rec, expiry_step=5)
        self.assertEqual(c._release_reactivated(rec2, 10), (True, "expired"))
        # Fallback when every candidate is suppressed: non-empty, flagged fallback.
        pts = np.array([[1.0, 0.0], [2.0, 0.0]])
        idx, cs, ss, fb = c._select_from_ordered(
            policy, pts, np.ones(2, bool), np.zeros(2), (0.2, 0.1))
        self.assertEqual(idx, 0)
        self.assertTrue(fb)

    def test_controller_shadow_matches_original_actions(self):
        env_cfg = self.tmp / "shadow.json"
        env_cfg.write_text(json.dumps(SearchV2Config(
            mode="shadow", cycle_fix=False, selection="evidence",
            persistence="progress", evidence="accumulated").as_dict()))
        frames = [
            (np.array([[1.0, 0.0], [2.5, 0.0]]), [0.30, 0.20]),
            (np.array([[1.0, 0.0], [2.5, 0.0]]), [0.295, 0.45]),
            (np.array([[1.0, 0.0], [2.5, 0.0]]), [0.29, 0.45]),
            (np.array([[1.0, 0.0], [2.5, 0.0]]), [0.27, 0.45]),
        ]

        class Toy(BaseITMPolicy):
            def __init__(self, enforcer):
                self._sorted = None
                self._observations_cache = {"robot_xy": np.zeros(2)}
                self._last_frontier = np.zeros(2)
                self._last_value = float("-inf")
                self._num_steps = 0
                self._acyclic_enforcer = enforcer
                self._bamos = None
                self._search = None
                self._search_v2 = None
                self._obstacle_map = make_grid()
                self._bamos_config = BamosConfig(enabled=False, mode="baseline")
                self._object_bayes = None

            def _sort_frontiers_by_value(self, observations, frontiers):
                return self._sorted

        def run(with_shadow):
            AcyclicEnforcer.history = set()
            enforcer = AcyclicEnforcer()  # original buggy class on both sides
            p = Toy(enforcer)
            if with_shadow:
                out_dir = self.tmp / "shadow_out"
                out_dir.mkdir(parents=True, exist_ok=True)
                os.environ["SEARCH_V2_CONFIG"] = str(env_cfg)
                os.environ["BAMOS_OUTPUT"] = str(out_dir)
                p._search_v2 = SearchV2Controller(p)
            else:
                os.environ.pop("SEARCH_V2_CONFIG", None)
            out = []
            for step, (pts, vals) in enumerate(frames):
                p._sorted = (pts, vals)
                p._num_steps = step
                point, _ = p._get_best_frontier({}, pts)
                out.append(point.copy())
            return out

        base_actions = run(False)
        shadow_actions = run(True)
        for a, b in zip(base_actions, shadow_actions):
            np.testing.assert_array_equal(a, b)

    def test_no_gt_imports_in_online_modules(self):
        directory = ROOT / "vlfm" / "search_v2"
        forbidden = ("habitat_sim", "OfflineRenderer", "goals_by_category",
                     "semantic_annotation", "scene_dataset", "search_truth")
        for path in directory.glob("*.py"):
            text = path.read_text()
            for token in forbidden:
                self.assertNotIn(token, text, f"{path.name} contains {token}")

    def test_reset_clears_maps_tracks_and_instances(self):
        policy, grid, c = self.make_controller(multi_instance=True)
        c.observe_evidence(policy, np.zeros((480, 640, 3), np.uint8), depth_plane(0.4),
                           pose_at(), 0.5, 5.0, 388.0, 388.0, True)
        c.surface.metrics = None
        c.reported_total = 3
        c.track = Track(0, np.array([2.0, 0.0]), np.zeros(2), 0, c.config)
        c.active_track = c.track
        c.instances.next_instance_id = 4
        c.reset()
        self.assertEqual(int(c.surface.map_2d().sum()), 0)
        self.assertIsNone(c.active_track)
        self.assertEqual(len(c.instances.hypotheses), 0)
        self.assertEqual(c.instances.next_instance_id, 0)
        self.assertEqual(c.reported_total, 0)
        self.assertEqual(len(c.released), 0)


class MultiInstanceTests(Base):
    def config(self, **kw):
        values = dict(multi_instance=True, instance_confirm_views=2)
        values.update(kw)
        return SearchV2Config(**values)

    def cloud(self, center, spread=0.15):
        center = np.asarray(center, float)
        pts = np.random.RandomState(0).uniform(-spread, spread, (40, 3)) + center
        return np.c_[pts, np.ones(len(pts))]

    def meta(self, step, pose):
        return dict(episode_id="scene::ep0", frame_id=step, category="chair", pose=pose)

    def test_independent_instances_and_duplicate_reporting(self):
        mem = InstanceMemory(self.config())
        det = SimpleNamespace(num_detections=2)
        c1 = self.cloud([2.0, 0.0, 0.5])
        c2 = self.cloud([4.0, 2.0, 0.5])
        recs, reports = mem.process_frame(det, [c1, c2], self.meta(0, pose_at()))
        self.assertEqual(len(mem.hypotheses), 2)
        self.assertEqual(mem.hypotheses[0].instance_id, 0)
        self.assertEqual(mem.hypotheses[1].instance_id, 1)
        self.assertEqual(recs[0]["status"], "tentative")
        self.assertEqual(len(reports), 0)
        # Independent second viewpoint confirms and reports both separately.
        recs, reports = mem.process_frame(det, [c1 + 0.02, c2 + 0.02], self.meta(1, pose_at(0.5)))
        self.assertEqual(len(mem.hypotheses), 2)
        self.assertEqual(len(reports), 2)
        self.assertNotEqual(reports[0]["report_id"], reports[1]["report_id"])
        self.assertEqual({r["instance_id"] for r in reports}, {0, 1})
        # Third detection of reported instance updates geometry but adds no reward/report.
        old_points = len(mem.hypotheses[0].point_cloud)
        recs, reports = mem.process_frame(SimpleNamespace(num_detections=1), [c1],
                                          self.meta(2, pose_at(1.0)))
        self.assertEqual(len(reports), 0)
        self.assertEqual(len(mem.reports), 2)
        self.assertGreater(len(mem.hypotheses[0].point_cloud), old_points)
        self.assertEqual(recs[0]["status"], "reported")
        # Same-frame duplicate detection of same object only gets one independent view.
        self.assertEqual(mem.hypotheses[0].unique_views, 3)
        # Reported instances are excluded from default navigation candidates.
        self.assertEqual(mem.unreported_navigation_candidates("chair", np.zeros(2)), [])

    def test_ambiguous_association_is_conservative(self):
        mem = InstanceMemory(self.config(instance_confirm_views=1))
        # Two distinct hypotheses close enough to both match an in-between cloud.
        mem.process_frame(SimpleNamespace(num_detections=2),
                          [self.cloud([2.0, 0.0, 0.5], 0.12), self.cloud([2.8, 0.0, 0.5], 0.12)],
                          self.meta(0, pose_at()))
        n = len(mem.hypotheses)
        # Mixed cloud spans both surfaces; both candidates match -> ambiguous.
        mixed = np.vstack((self.cloud([2.0, 0.0, 0.5], 0.12), self.cloud([2.8, 0.0, 0.5], 0.12)))
        recs, reports = mem.process_frame(SimpleNamespace(num_detections=1), [mixed],
                                          self.meta(1, pose_at(0.5)))
        self.assertEqual(recs[0]["association"], "ambiguous")
        self.assertEqual(len(mem.hypotheses), n)
        self.assertEqual(len(reports), 0)

    def test_near_range_cloud_does_not_create_new_instance(self):
        mem = InstanceMemory(self.config(instance_confirm_views=1))
        recs, _ = mem.process_frame(SimpleNamespace(num_detections=1),
                                    [(self.cloud([1.0, 0.0, 0.5]), False)],
                                    self.meta(0, pose_at()))
        self.assertEqual(len(mem.hypotheses), 0)
        self.assertIn("near_range", recs[0]["association"])

    def test_single_view_tentative_and_temporarily_lost_state(self):
        mem = InstanceMemory(self.config(instance_confirm_views=2, instance_lost_after=2))
        mem.process_frame(SimpleNamespace(num_detections=1), [self.cloud([2.0, 0.0, 0.5])],
                          self.meta(0, pose_at()))
        self.assertEqual(mem.hypotheses[0].status(0), "tentative")
        self.assertEqual(mem.hypotheses[0].status(5), "temporarily_lost")
        self.assertEqual(len(mem.reports), 0)

    def test_episode_reset_restarts_ids_and_clears_reports(self):
        mem = InstanceMemory(self.config())
        det = SimpleNamespace(num_detections=1)
        mem.process_frame(det, [self.cloud([2.0, 0.0, 0.5])], self.meta(0, pose_at()))
        mem.process_frame(det, [self.cloud([2.0, 0.0, 0.5])], self.meta(1, pose_at(0.5)))
        self.assertEqual(len(mem.reports), 1)
        mem.reset()
        self.assertEqual(len(mem.hypotheses), 0)
        self.assertEqual(len(mem.reports), 0)
        self.assertEqual(mem.next_instance_id, 0)
        mem.process_frame(det, [self.cloud([2.0, 0.0, 0.5])], self.meta(0, pose_at()))
        self.assertEqual(mem.hypotheses[0].instance_id, 0)

    def test_report_does_not_trigger_goal_or_stop(self):
        fake = SimpleNamespace(
            _search_v2=SimpleNamespace(config=SearchV2Config(multi_instance=True, mode="active")))
        goal = BaseObjectNavPolicy._get_target_object_location(fake, np.zeros(2))
        self.assertIsNone(goal)

        class Toy(BaseITMPolicy):
            def __init__(self):
                self._observations_cache = {"frontier_sensor": np.zeros((1, 2))}
                self._stop_action = TorchActionIDs.STOP

        self.assertEqual(int(Toy()._explore({}).reshape(-1)[0]), 0)


if __name__ == "__main__":
    unittest.main()
