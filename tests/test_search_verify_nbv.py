"""Unit tests for P0 Search-Verify Decoupled NBV (M-SN, M-D1, M-D2)."""
import math
import unittest
from types import SimpleNamespace

import numpy as np

from vlfm.nbv.search_verify_nbv import (
    HypothesisManager,
    SearchVerifyConfig,
    SearchVerifyNBVPlanner,
    azimuth_sector,
    evaluate_search_marginal_raycast,
)


def _make_mock_maps(size: int = 240, ppm: float = 20.0):
    origin = size // 2
    occupied = np.zeros((size, size), dtype=bool)
    explored = np.zeros((size, size), dtype=bool)
    value_map = np.zeros((size, size, 1), dtype=np.float32)
    obs_map = SimpleNamespace(
        _map=occupied,
        explored_area=explored,
        _navigable_map=None,
        pixels_per_meter=ppm,
        size=size,
        _episode_pixel_origin=np.array([origin, origin]),
    )
    val_map = SimpleNamespace(
        _value_map=value_map,
        pixels_per_meter=ppm,
        _episode_pixel_origin=np.array([origin, origin]),
        sort_waypoints=lambda pts, r: (pts, np.zeros(len(pts), dtype=np.float32)),
    )
    return obs_map, val_map


class TestSearchVerifyNBV(unittest.TestCase):
    def test_no_spatial_erasure_of_neighbor_target(self) -> None:
        """Confirming target A sets W_A = 0 without touching Q_best(q) at occluded neighbor B 0.6m away."""
        size, ppm = 240, 20.0
        origin = size // 2
        obs_map, val_map = _make_mock_maps(size=size, ppm=ppm)
        obs_map.explored_area[origin - 80 : origin + 80, origin - 80 : origin + 80] = True

        # Place small occluder between robot at (0, 0) and neighbor B at (1.8, 0.6)
        # while target A at (1.8, 0.0) is in clear view (distance A <-> B = 0.6m < 1.0m!)
        occ_r = origin + int(round(1.2 * ppm))
        occ_c = origin - int(round(0.45 * ppm))
        obs_map._map[occ_r - 2 : occ_r + 3, occ_c - 3 : occ_c + 4] = True

        cfg = SearchVerifyConfig(exploration_mode="search_verify_full")
        planner = SearchVerifyNBVPlanner(cfg, map_size=size, ppm=ppm)

        # Observe from (0, 0) facing +x (yaw=0): A is seen clearly, B behind small occluder stays Q_best=0
        planner.update_from_observation([0.0, 0.0], 0.0, obs_map, target_detected=False, step=1)
        rc_b = planner.spatial_map.xy_to_rc((1.8, 0.6))
        q_b_before = float(planner.spatial_map.b_sp[rc_b])
        self.assertAlmostEqual(q_b_before, 0.0, places=5)

        # Confirm target A at (1.8, 0.0, 0.5) via high-tier clear observation
        cloud_a = np.array([[1.8, 0.0, 0.5], [1.82, 0.02, 0.5]], dtype=float)
        confirmed = planner.observe_clues_and_negatives(
            [0.0, 0.0], 0.0, step=1, obstacle_map=obs_map, accepted_clouds=[(cloud_a, 0.92)]
        )
        self.assertEqual(len(confirmed), 1)
        self.assertEqual(planner.hyp_mgr.confirmed()[0].weight, 0.0)

        # Instance-level suppression call must NOT zero/overwrite Q_best(q) around A!
        planner.set_discovered_suppression([[1.8, 0.0]], radius_m=1.0)
        q_b_after = float(planner.spatial_map.b_sp[rc_b])
        self.assertAlmostEqual(q_b_after, q_b_before, places=6)

        # Viewing neighbor B from a side angle (1.8, 2.2) facing -y (-pi/2) still yields strong positive G_search!
        g_s, _, _ = evaluate_search_marginal_raycast(
            [1.8, 2.2], -math.pi / 2.0, obs_map._map, obs_map.explored_area,
            planner.spatial_map.b_sp, val_map._value_map[:, :, 0], ppm, origin, cfg
        )
        self.assertGreater(g_s, 0.1)

    def test_no_multiplicative_suppression_of_suspected_clue(self) -> None:
        """Suspected hypothesis h inside a clearly observed cell (Q_best = 0.98) still produces
        strong positive G_verify from an unobserved sector k', outranking an empty corridor."""
        size, ppm = 240, 20.0
        origin = size // 2
        obs_map, val_map = _make_mock_maps(size=size, ppm=ppm)
        obs_map.explored_area[origin - 80 : origin + 80, origin - 80 : origin + 80] = True

        cfg = SearchVerifyConfig(exploration_mode="search_verify_full", lambda_v=1.0)
        planner = SearchVerifyNBVPlanner(cfg, map_size=size, ppm=ppm)

        # Mark the entire room around h=(1.8, 0.0) as already clearly observed in space map (Q_best = 0.98)
        planner.spatial_map._b_sp[:, :] = 0.98

        # Spawn SUSPECTED hypothesis h at (1.8, 0.0, 0.5) seen initially from (-0.2, 0.0) (sector west, angle=pi)
        hyp, is_conf = planner.hyp_mgr.ingest_clue(
            [1.8, 0.0, 0.5], conf=0.55, cam_xy=[-0.2, 0.0], cam_yaw=0.0, step=10,
            is_high_tier=False, occupied=obs_map._map, ppm=ppm, origin=origin, source="weak_rgb"
        )
        self.assertFalse(is_conf)
        self.assertEqual(hyp.status, "SUSPECTED")
        self.assertEqual(hyp.weight, 1.0)

        # View h from a NEW azimuth sector k' (from South (1.8, -1.75) facing +y = pi/2)
        score_verify, g_s_v, g_v_v, _, _, _ = planner._score_viewpoint(
            np.array([1.8, -1.75]), math.pi / 2.0, cost_term=0.0,
            occupied=obs_map._map, explored=obs_map.explored_area,
            q_best=planner.spatial_map.b_sp, val_2d=val_map._value_map[:, :, 0],
            ppm=ppm, origin=origin, sn_rem=None
        )
        # View empty cleared corridor facing away (-pi/2)
        score_empty, g_s_e, g_v_e, _, _, _ = planner._score_viewpoint(
            np.array([1.8, -1.75]), -math.pi / 2.0, cost_term=0.0,
            occupied=obs_map._map, explored=obs_map.explored_area,
            q_best=planner.spatial_map.b_sp, val_2d=val_map._value_map[:, :, 0],
            ppm=ppm, origin=origin, sn_rem=None
        )
        self.assertGreater(g_v_v, 0.85)
        self.assertAlmostEqual(g_v_e, 0.0, places=6)
        self.assertGreater(score_verify, score_empty + 0.8)

    def test_parallax_vs_in_place_rotation(self) -> None:
        """Rotating yaw in place keeps same sector k (dQ_verify ~ 0), whereas moving laterally
        into a new 60-deg azimuth sector yields strong positive dQ_verify."""
        cfg = SearchVerifyConfig(exploration_mode="search_verify_full", n_sectors=6)
        mgr = HypothesisManager(cfg)

        # Hypothesis at (1.75, 0.0) initially observed cleanly from (0.0, 0.0) facing 0.0
        hyp, _ = mgr.ingest_clue(
            [1.75, 0.0, 0.5], conf=0.50, cam_xy=[0.0, 0.0], cam_yaw=0.0, step=5,
            is_high_tier=False, occupied=None
        )
        self.assertEqual(hyp.status, "SUSPECTED")
        sec0 = azimuth_sector([1.75, 0.0], [0.0, 0.0], n_sectors=6)
        self.assertAlmostEqual(float(hyp.pos_evidence), 1.0, places=5)

        # Rotating in place at (0.0, 0.0) to any yaw stays at same pose/azimuth -> G_verify == 0.0!
        for yaw_deg in (-30, -15, 0, 15, 30):
            gv_inplace, _ = mgr.evaluate_verify_gain([0.0, 0.0], math.radians(yaw_deg))
            self.assertAlmostEqual(gv_inplace, 0.0, places=6)

        # Moving laterally into a distinct azimuth (+90 deg: cam at (1.75, 1.75) facing -pi/2)
        cam_lat = [1.75, 1.75]
        sec_lat = azimuth_sector([1.75, 0.0], cam_lat, n_sectors=6)
        self.assertNotEqual(sec_lat, sec0)
        gv_parallax, _ = mgr.evaluate_verify_gain(cam_lat, -math.pi / 2.0)
        self.assertGreater(gv_parallax, 0.9)

        # Also verify false-clue rejection after 2 clear negative observations
        occ = np.zeros((240, 240), dtype=bool)
        mgr.update_negative_observations([1.75, 1.75], -math.pi / 2.0, step=10, occupied=occ, ppm=20.0, origin=120)
        self.assertEqual(hyp.status, "SUSPECTED")
        mgr.update_negative_observations([1.75, -1.75], math.pi / 2.0, step=14, occupied=occ, ppm=20.0, origin=120)
        self.assertEqual(hyp.status, "REJECTED")
        self.assertEqual(hyp.weight, 0.0)
        self.assertEqual(mgr.false_clue_reject_count, 1)
        gv_after, _ = mgr.evaluate_verify_gain([3.5, 0.0], math.pi)
        self.assertAlmostEqual(gv_after, 0.0, places=6)

    def test_hysteresis_stability_suppresses_small_fluctuations(self) -> None:
        """Small score fluctuations below delta_switch do not switch active global target."""
        size, ppm = 240, 20.0
        origin = size // 2
        obs_map, val_map = _make_mock_maps(size=size, ppm=ppm)
        # Explored cross corridor: North frontier at (3.5, 0.0), South frontier at (-3.5, 0.0)
        obs_map.explored_area[origin - 70 : origin + 70, origin - 25 : origin + 25] = True

        # Slightly favor North initially (V = 0.25 vs 0.22)
        val_map._value_map[origin + 10 : origin + 70, origin - 25 : origin + 25, 0] = 0.25
        val_map._value_map[origin - 70 : origin - 10, origin - 25 : origin + 25, 0] = 0.22

        cfg = SearchVerifyConfig(
            exploration_mode="marginal_search",
            delta_switch=0.25,
            switch_cooldown_steps=0,
            local_min_step=999,
        )
        planner = SearchVerifyNBVPlanner(cfg, map_size=size, ppm=ppm)
        frontiers = np.array([[3.5, 0.0], [-3.5, 0.0]], dtype=float)

        # Step 1: picks North frontier (3.5, 0.0)
        _, _, goal1, info1 = planner.select_and_act(None, [0.0, 0.0], 0.0, frontiers, obs_map, val_map, step=1)
        self.assertGreater(float(goal1[0]), 0.0)
        self.assertEqual(planner.global_switches, 0)

        # Step 2: small semantic bump on South (0.22 -> 0.27, diff < delta_switch) -> MUST hold North!
        val_map._value_map[origin - 70 : origin - 10, origin - 25 : origin + 25, 0] = 0.27
        _, _, goal2, info2 = planner.select_and_act(None, [0.0, 0.0], 0.0, frontiers, obs_map, val_map, step=2)
        self.assertGreater(float(goal2[0]), 0.0)
        self.assertEqual(info2["reason"], "hold_hysteresis")
        self.assertEqual(planner.global_switches, 0)

        # Step 3: huge semantic jump on South (0.27 -> 0.95, diff >> delta_switch) -> switches cleanly!
        val_map._value_map[origin - 70 : origin - 10, origin - 25 : origin + 25, 0] = 0.95
        _, _, goal3, info3 = planner.select_and_act(None, [0.0, 0.0], 0.0, frontiers, obs_map, val_map, step=3)
        self.assertLess(float(goal3[0]), 0.0)
        self.assertEqual(info3["reason"], "hysteresis_margin_switch")
        self.assertEqual(planner.global_switches, 1)


if __name__ == "__main__":
    unittest.main()
