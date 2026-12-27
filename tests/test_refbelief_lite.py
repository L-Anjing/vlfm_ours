"""Unit tests for Stage-1 Geo-NBV vs RefBelief-Lite planning skeleton."""
import math
import unittest
from types import SimpleNamespace

import numpy as np

from vlfm.navigation.astar_lookahead import (
    AStarLookaheadConfig,
    AStarLookaheadNavigator,
    MOVE_FORWARD,
    TURN_LEFT,
    TURN_RIGHT,
    _connected_labels,
    _wrap_angle,
    build_safe_grid_from_arrays,
)
from vlfm.nbv.multitarget import (
    MultiTargetSearchWrapper,
    evaluate_multitarget_episode,
)
from vlfm.nbv.refbelief_lite import (
    HistoricalWaypoint,
    RefBeliefLiteConfig,
    RefBeliefLitePlanner,
    SensorFOVParams,
    SpatialBeliefMap,
    compute_single_astar_cost_m,
    evaluate_viewpoint_raycast,
    generate_frontier_probes,
    multi_target_astar_costs_m,
    ray_clear_of_obstacles,
)


def _make_mock_maps(size: int = 200, ppm: float = 20.0):
    origin = size // 2
    occupied = np.zeros((size, size), dtype=bool)
    explored = np.zeros((size, size), dtype=bool)
    value_map = np.zeros((size, size, 1), dtype=np.float32)

    def xy_to_rc(x: float, y: float):
        return int(round(x * ppm + origin)), int(round(origin - y * ppm))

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
        sort_waypoints=lambda pts, r: (pts, np.zeros(len(pts), dtype=np.float32)),
    )
    return obs_map, val_map, xy_to_rc


class TestRefBeliefLite(unittest.TestCase):
    def test_depth_ray_occlusion_blocks_b_sp_update(self) -> None:
        """Occupied wall blocks B_sp update: cells behind wall keep U_sp == 1.0."""
        size, ppm = 200, 20.0
        origin = size // 2
        occupied = np.zeros((size, size), dtype=bool)
        explored = np.zeros((size, size), dtype=bool)

        # Open explored square [-4, 4] x [-4, 4]
        r_lo, r_hi = origin - 80, origin + 81
        c_lo, c_hi = origin - 80, origin + 81
        explored[r_lo:r_hi, c_lo:c_hi] = True

        # Place vertical solid wall at x = 1.5m (row = origin + 30) across y in [-2, 2]
        wall_r = origin + int(round(1.5 * ppm))
        occupied[wall_r : wall_r + 2, origin - 40 : origin + 41] = True

        smap = SpatialBeliefMap(size=size, ppm=ppm, sensor=SensorFOVParams())
        c_view = smap.update(
            robot_xy=[0.0, 0.0],
            heading=0.0,  # facing +x
            occupied=occupied,
            explored=explored,
        )
        self.assertGreater(c_view, 0.0)
        self.assertLess(c_view, 1.0)

        # Cell in front of wall at (1.0m, 0.0m): visible -> B_sp > 0, U_sp < 1.0
        front_rc = smap.xy_to_rc((1.0, 0.0))
        self.assertGreater(float(smap.b_sp[front_rc]), 0.5)
        self.assertLess(float(smap.u_sp[front_rc]), 0.5)

        # Cell behind wall at (2.2m, 0.0m): occluded -> B_sp == 0, U_sp == 1.0
        behind_rc = smap.xy_to_rc((2.2, 0.0))
        self.assertAlmostEqual(float(smap.b_sp[behind_rc]), 0.0, places=6)
        self.assertAlmostEqual(float(smap.u_sp[behind_rc]), 1.0, places=6)

        # Cell behind camera at (-1.5m, 0.0m): outside FOV -> U_sp == 1.0
        rear_rc = smap.xy_to_rc((-1.5, 0.0))
        self.assertAlmostEqual(float(smap.u_sp[rear_rc]), 1.0, places=6)

        # Verify decoupled SensorFOVParams (e.g., narrow thermal FOV 30 deg, max 2.0m)
        smap_th = SpatialBeliefMap(size=size, ppm=ppm)
        thermal_params = SensorFOVParams(fov_deg=30.0, min_range_m=0.5, max_range_m=2.0)
        smap_th.update([0.0, 0.0], 0.0, occupied, explored, sensor_params=thermal_params)
        # Off-axis point at 30 deg (inside 79 deg RGB-D, outside 30 deg thermal) stays U_sp == 1.0
        off_rc = smap_th.xy_to_rc((1.0, 0.6))  # atan2(0.6, 1.0) = 31 deg > 15 deg half-FOV
        self.assertAlmostEqual(float(smap_th.u_sp[off_rc]), 1.0, places=6)
        self.assertLess(float(smap.u_sp[off_rc]), 1.0)

    def test_frontier_probes_connected_safe_and_no_wall_cutting(self) -> None:
        """All frontier_probes fall in robot's 4-connected safe space with clear LOS."""
        size, ppm = 200, 20.0
        origin = size // 2
        occupied = np.zeros((size, size), dtype=bool)
        explored = np.zeros((size, size), dtype=bool)

        # Room A (connected to robot at 0,0): x in [-1.5, 3.0], y in [-2.0, 2.0]
        explored[origin - 30 : origin + 60, origin - 40 : origin + 40] = True
        # Solid dividing wall along y = 2.0m (col = origin - 40)
        occupied[origin - 30 : origin + 60, origin - 42 : origin - 39] = True
        # Disconnected Room B beyond the wall: x in [0.0, 3.0], y in [2.4, 4.0]
        explored[origin : origin + 60, origin - 80 : origin - 48] = True

        # Frontier 0 at (3.0, 0.0) on Room A's unknown boundary (reachable)
        # Frontier 1 at (1.5, 3.8) inside disconnected Room B (unreachable!)
        frontiers = np.array([[3.0, 0.0], [1.5, 3.8]], dtype=float)
        cfg = RefBeliefLiteConfig(exploration_mode="geo_nbv")
        astar_cfg = AStarLookaheadConfig(robot_radius_m=cfg.robot_radius_m)
        safe_grid = build_safe_grid_from_arrays(occupied, explored, ppm=ppm, origin=origin, config=astar_cfg)
        start_cell = safe_grid.xy_to_cell([0.0, 0.0])
        labels = _connected_labels(safe_grid)
        reachable = labels == labels[start_cell]

        probes = generate_frontier_probes(
            frontiers, np.array([0.0, 0.0]), occupied, explored, safe_grid, reachable, cfg
        )
        self.assertGreater(len(probes), 0)
        for p_xy, yaw, f_xy, f_idx in probes:
            # Never sample from disconnected Room B
            self.assertEqual(f_idx, 0)
            p_rc = safe_grid.xy_to_cell(p_xy)
            self.assertTrue(safe_grid.is_safe_cell(*p_rc))
            self.assertTrue(bool(reachable[p_rc]))
            # Clear obstacle-free LOS from probe to frontier (no wall cutting)
            f_rc = safe_grid.xy_to_cell(f_xy)
            self.assertTrue(ray_clear_of_obstacles(occupied, p_rc, f_rc))
            # Check distance lies inside probe band
            d = float(np.linalg.norm(p_xy - f_xy))
            self.assertGreaterEqual(d, cfg.probe_fallback_min_m - 0.1)
            self.assertLessEqual(d, cfg.probe_fallback_max_m + 0.1)

        # Also verify multi_target_astar_costs_m matches single astar_grid_path exactly
        probe_cells = [safe_grid.xy_to_cell(p[0]) for p in probes]
        batch_costs = multi_target_astar_costs_m(safe_grid, start_cell, probe_cells)
        for cell in probe_cells:
            single_c = compute_single_astar_cost_m(safe_grid, start_cell, cell)
            self.assertIsNotNone(single_c)
            self.assertAlmostEqual(batch_costs[cell], float(single_c), places=6)

    def test_g2_semantic_prefers_high_semantic_over_empty_low_semantic_unlike_g1(self) -> None:
        """G2 (refbelief_unified) prefers high-semantic zone over larger low-semantic open space,
        whereas G1 (geo_nbv) prefers the larger open space."""
        size, ppm = 240, 20.0
        obs_map, val_map, xy_to_rc = _make_mock_maps(size=size, ppm=ppm)
        origin = size // 2

        # Open explored world [-4.5, 4.5] x [-4.5, 4.5]
        obs_map.explored_area[origin - 90 : origin + 90, origin - 90 : origin + 90] = True

        # North (+x) region: slightly smaller (back wall at x = 2.4m), HIGH semantic V = 0.45
        wall_north_r = origin + int(round(2.4 * ppm))
        obs_map._map[wall_north_r : wall_north_r + 2, origin - 40 : origin + 40] = True
        r0, r1 = origin + int(round(0.6 * ppm)), wall_north_r
        c0, c1 = origin - int(round(1.5 * ppm)), origin + int(round(1.5 * ppm))
        val_map._value_map[r0:r1, c0:c1, 0] = 0.45

        # South (-x) region: larger fully open space out to -4.5m, LOW semantic V = 0.02
        r0s, r1s = origin - int(round(3.5 * ppm)), origin - int(round(0.6 * ppm))
        val_map._value_map[r0s:r1s, c0:c1, 0] = 0.02

        u_sp = np.ones((size, size), dtype=np.float32)
        val_2d = val_map._value_map[:, :, 0]

        cfg_g1 = RefBeliefLiteConfig(exploration_mode="geo_nbv")
        cfg_g2 = RefBeliefLiteConfig(exploration_mode="refbelief_unified")

        # Evaluate identical pose facing North (yaw=0) vs facing South (yaw=pi)
        _, j_unc_n_g1, _, _ = evaluate_viewpoint_raycast(
            [0.0, 0.0], 0.0, obs_map._map, obs_map.explored_area, u_sp, None, ppm, origin, cfg_g1
        )
        _, j_unc_s_g1, _, _ = evaluate_viewpoint_raycast(
            [0.0, 0.0], math.pi, obs_map._map, obs_map.explored_area, u_sp, None, ppm, origin, cfg_g1
        )
        # G1 prefers the larger open South empty space
        self.assertGreater(j_unc_s_g1, j_unc_n_g1)

        j_tar_n, j_unc_n, _, _ = evaluate_viewpoint_raycast(
            [0.0, 0.0], 0.0, obs_map._map, obs_map.explored_area, u_sp, val_2d, ppm, origin, cfg_g2
        )
        j_tar_s, j_unc_s, _, _ = evaluate_viewpoint_raycast(
            [0.0, 0.0], math.pi, obs_map._map, obs_map.explored_area, u_sp, val_2d, ppm, origin, cfg_g2
        )
        score_n_g2 = cfg_g2.alpha_tar * j_tar_n + cfg_g2.lambda_unc * j_unc_n
        score_s_g2 = cfg_g2.alpha_tar * j_tar_s + cfg_g2.lambda_unc * j_unc_s
        # G2 strongly prefers the high-semantic North region!
        self.assertGreater(score_n_g2, score_s_g2)

        # Also verify G2 historical waypoint insertion via Appendix A.4 formula
        planner_g2 = RefBeliefLitePlanner(cfg_g2, map_size=size, ppm=ppm)
        c_view = planner_g2.update_from_observation([0.0, 0.0], 0.0, obs_map, target_detected=False, step=20)
        self.assertGreater(c_view, 0.5)
        self.assertEqual(len(planner_g2.historical_waypoints), 1)

    def test_g3_reobs_budget_strict_le6_and_align_heading_no_oscillation(self) -> None:
        """G3 local re-obs executes <= 6 discrete steps without budget reset, and
        align_heading converges monotonically with zero L-R oscillation under 30-deg steps."""
        # 1) Exhaustive test of align_heading across all initial/target angles
        nav = AStarLookaheadNavigator(
            AStarLookaheadConfig(turn_angle_deg=30.0, turn_threshold_deg=20.0)
        )
        step_rad = math.radians(30.0)
        for init_deg in range(-180, 180, 7):
            for tgt_deg in range(-180, 180, 13):
                yaw = math.radians(init_deg)
                tgt = math.radians(tgt_deg)
                turns = []
                for _ in range(10):
                    act, delta = nav.align_heading(tgt, current_yaw=yaw)
                    if act is None:
                        self.assertLessEqual(abs(math.degrees(delta)), 20.0 + 1e-6)
                        break
                    self.assertIn(act, (TURN_LEFT, TURN_RIGHT))
                    turns.append(act)
                    yaw = _wrap_angle(yaw + (step_rad if act == TURN_LEFT else -step_rad))
                else:
                    self.fail(f"align_heading did not converge: init={init_deg}, tgt={tgt_deg}")
                # Strict no L-R-L oscillation: every turn in sequence must have identical direction
                self.assertLessEqual(len(turns), 6)
                if turns:
                    self.assertEqual(len(set(turns)), 1, f"Oscillated turns: {turns}")

        # 2) G3 local re-observation trigger & strict <= 6 step budget enforcement
        size, ppm = 240, 20.0
        obs_map, val_map, _ = _make_mock_maps(size=size, ppm=ppm)
        origin = size // 2
        obs_map.explored_area[origin - 80 : origin + 80, origin - 80 : origin + 80] = True

        # Place high-semantic unobserved zone to the robot's LEFT (+y, around x=0.5, y=1.5)
        r0, r1 = origin - 10, origin + 35
        c0, c1 = origin - 50, origin - 12  # y in [0.6, 2.5]
        val_map._value_map[r0:r1, c0:c1, 0] = 0.48

        cfg_g3 = RefBeliefLiteConfig(exploration_mode="refbelief_full", local_min_step=0)
        planner = RefBeliefLitePlanner(cfg_g3, map_size=size, ppm=ppm)
        # Robot starts facing -y (away from semantic zone), so +y stays U_sp = 1.0
        planner.update_from_observation([0.0, 0.0], -math.pi / 2.0, obs_map, target_detected=False, step=1)

        # Distant frontier far away so local re-obs beats global frontier
        frontiers = np.array([[3.8, -3.5]], dtype=float)
        rxy = np.array([0.0, 0.0], dtype=float)
        heading = -math.pi / 2.0

        reobs_actions = []
        for t in range(2, 15):
            exec_mode, act, goal_xy, info = planner.select_and_act(
                None, rxy, heading, frontiers, obs_map, val_map, step=t
            )
            if exec_mode == "local_reobs":
                self.assertIn(act, (MOVE_FORWARD, TURN_LEFT, TURN_RIGHT))
                reobs_actions.append(act)
                # Simulate unexpected mid-maneuver obstacle in front to test non-resetting budget
                if len(reobs_actions) == 2:
                    fwd_xy = rxy + 0.25 * np.array([math.cos(heading), math.sin(heading)])
                    fr, fc = planner.spatial_map.xy_to_rc(fwd_xy)
                    obs_map._map[fr - 2 : fr + 3, fc - 2 : fc + 3] = True
                # Apply discrete Habitat motion
                if act == TURN_LEFT:
                    heading = _wrap_angle(heading + step_rad)
                elif act == TURN_RIGHT:
                    heading = _wrap_angle(heading - step_rad)
                elif act == MOVE_FORWARD:
                    rxy = rxy + 0.25 * np.array([math.cos(heading), math.sin(heading)])
            else:
                if reobs_actions:
                    break

        self.assertEqual(planner.reobs_trigger_count, 1)
        self.assertGreater(len(reobs_actions), 0)
        self.assertLessEqual(len(reobs_actions), 6)
        self.assertEqual(planner.reobs_steps_executed, len(reobs_actions))

    def test_historical_waypoints_never_selected_while_frontiers_exist_in_2x2_modes(self) -> None:
        """In G2c/G3c/G4c, historical waypoints are never picked while valid frontier probes
        exist, and act strictly as a fallback with align_heading when no frontiers remain."""
        size, ppm = 240, 20.0
        obs_map, val_map, _ = _make_mock_maps(size=size, ppm=ppm)
        origin = size // 2
        # Explored corridor [-4.0, 4.0] x [-3.0, 3.0]
        obs_map.explored_area[origin - 80 : origin + 80, origin - 60 : origin + 60] = True
        # Give huge semantic value right around the historical waypoint at (-2.0, 0.0)
        val_map._value_map[origin - 75 : origin - 10, origin - 30 : origin + 30, 0] = 0.90

        frontiers = np.array([[3.9, 0.0]], dtype=float)
        for mode in ("sem_nbv", "geo_nbv_reobs", "sem_nbv_reobs"):
            cfg = RefBeliefLiteConfig(exploration_mode=mode, local_min_step=999)
            planner = RefBeliefLitePlanner(cfg, map_size=size, ppm=ppm)
            # Pre-populate a very attractive historical waypoint close to robot
            planner.historical_waypoints.append(
                HistoricalWaypoint(
                    pose_xy=np.array([-2.0, 0.0], dtype=float),
                    yaw=math.pi,
                    step_added=0,
                    c_view=0.9,
                )
            )
            exec_mode, _, goal_xy, info = planner.select_and_act(
                None, [0.0, 0.0], 0.0, frontiers, obs_map, val_map, step=30
            )
            self.assertEqual(planner.hist_waypoint_selected_count, 0, f"Mode {mode} picked hist despite valid frontier")
            self.assertEqual(info.get("chosen_kind"), "frontier")

        # Now verify fallback works when NO frontiers remain AND executes align_heading on arrival
        cfg_fb = RefBeliefLiteConfig(exploration_mode="sem_nbv", local_min_step=999)
        planner_fb = RefBeliefLitePlanner(cfg_fb, map_size=size, ppm=ppm)
        planner_fb.historical_waypoints.append(
            HistoricalWaypoint(
                pose_xy=np.array([-2.0, 0.0], dtype=float),
                yaw=math.pi,
                step_added=0,
                c_view=0.9,
            )
        )
        exec_mode, _, goal_xy, info = planner_fb.select_and_act(
            None, [0.0, 0.0], 0.0, np.empty((0, 2)), obs_map, val_map, step=30
        )
        self.assertEqual(info.get("chosen_kind"), "historical")
        self.assertEqual(planner_fb.hist_waypoint_selected_count, 1)
        # Simulate arriving at (-2.0, 0.0) facing 0.0 (needs align_heading toward pi)
        exec_mode2, act2, _, info2 = planner_fb.select_and_act(
            None, [-2.0, 0.0], 0.0, np.empty((0, 2)), obs_map, val_map, step=31
        )
        self.assertEqual(exec_mode2, "local_reobs")
        self.assertEqual(info2.get("decision"), "hist_fallback_align")
        self.assertIn(act2, (TURN_LEFT, TURN_RIGHT))

    def test_g3c_triggers_local_reobs_from_u_sp_without_accessing_valuemap(self) -> None:
        """G3c (geo_nbv_reobs) triggers bounded <=6 local re-obs purely from U_sp
        without ever reading ValueMap._value_map."""
        size, ppm = 240, 20.0
        obs_map, _, _ = _make_mock_maps(size=size, ppm=ppm)
        origin = size // 2
        obs_map.explored_area[origin - 80 : origin + 80, origin - 80 : origin + 80] = True

        class _PoisonValueMap:
            @property
            def _value_map(self):
                raise AssertionError("G3c must NEVER access ValueMap._value_map!")

            def sort_waypoints(self, pts, r):
                return pts, np.zeros(len(pts), dtype=np.float32)

        cfg = RefBeliefLiteConfig(exploration_mode="geo_nbv_reobs", local_min_step=0)
        planner = RefBeliefLitePlanner(cfg, map_size=size, ppm=ppm)
        # Observe facing -y, leaving +y and +x at U_sp = 1.0
        planner.update_from_observation([0.0, 0.0], -math.pi / 2.0, obs_map, target_detected=False, step=1)

        frontiers = np.array([[3.9, -3.5]], dtype=float)
        rxy = np.array([0.0, 0.0], dtype=float)
        heading = -math.pi / 2.0
        poison_vm = _PoisonValueMap()

        reobs_acts = []
        for t in range(2, 12):
            exec_mode, act, _, info = planner.select_and_act(
                None, rxy, heading, frontiers, obs_map, poison_vm, step=t
            )
            if exec_mode == "local_reobs":
                reobs_acts.append(act)
                if act == TURN_LEFT:
                    heading = _wrap_angle(heading + math.radians(30.0))
                elif act == TURN_RIGHT:
                    heading = _wrap_angle(heading - math.radians(30.0))
                elif act == MOVE_FORWARD:
                    rxy = rxy + 0.25 * np.array([math.cos(heading), math.sin(heading)])
            elif reobs_acts:
                break

        self.assertEqual(planner.reobs_trigger_count, 1)
        self.assertGreater(len(reobs_acts), 0)
        self.assertLessEqual(len(reobs_acts), 6)

    def test_multitarget_evaluator_1to1_mt_auc_fp_and_suppression(self) -> None:
        """Verify 1-to-1 GT matching (no double-counting), analytical MT-AUC, FP counting,
        online 1.0m deduplication, and post-discovery suppression."""
        # 1) Online deduplication & post-discovery suppression
        mt = MultiTargetSearchWrapper(merge_radius_m=1.0, suppress_radius_m=1.0, budget_steps=500)
        c1 = np.array([[1.0, 0.0, 0.5], [1.1, 0.0, 0.5]], dtype=float)
        c1_dup = np.array([[1.4, 0.2, 0.5], [1.4, 0.2, 0.5]], dtype=float)  # 0.45m away -> merge!
        c2 = np.array([[4.0, 0.0, 0.5], [4.0, 0.1, 0.5]], dtype=float)  # 3.0m away -> new!

        id1, is_new1 = mt.register_accepted_cloud(c1, step=50, conf=0.85)
        id1b, is_new1b = mt.register_accepted_cloud(c1_dup, step=60, conf=0.90)
        id2, is_new2 = mt.register_accepted_cloud(c2, step=200, conf=0.82)
        self.assertTrue(is_new1)
        self.assertFalse(is_new1b)
        self.assertEqual(id1, id1b)
        self.assertTrue(is_new2)
        self.assertEqual(len(mt.instances), 2)

        # Post-discovery suppression zeroes U_sp, zeroes ValueMap, and filters frontiers within 1.0m
        size, ppm = 200, 20.0
        obs_map, val_map, xy_to_rc = _make_mock_maps(size=size, ppm=ppm)
        val_map._value_map[:, :, 0] = 0.50
        val_map.pixels_per_meter = ppm
        val_map._episode_pixel_origin = np.array([size // 2, size // 2])
        smap = SpatialBeliefMap(size=size, ppm=ppm)
        mt.apply_post_discovery_suppression(spatial_map=smap, value_map=val_map)
        rc_found = smap.xy_to_rc(mt.instances[0].centroid_3d[:2])
        self.assertAlmostEqual(float(smap.u_sp[rc_found]), 0.0, places=6)
        self.assertAlmostEqual(float(val_map._value_map[rc_found[0], rc_found[1], 0]), 0.0, places=6)
        # Far cell stays unsuppressed
        rc_far = smap.xy_to_rc((-3.0, -3.0))
        self.assertAlmostEqual(float(smap.u_sp[rc_far]), 1.0, places=6)
        self.assertAlmostEqual(float(val_map._value_map[rc_far[0], rc_far[1], 0]), 0.50, places=6)
        # Frontier filter removes frontiers within 1.0m of registered target
        frs = np.array([[1.2, 0.1], [-3.0, -3.0]], dtype=float)
        kept = mt.filter_frontiers(frs)
        self.assertEqual(len(kept), 1)
        self.assertAlmostEqual(float(kept[0, 0]), -3.0, places=4)

        # 2) Offline strict 1-to-1 GT matching & exact analytical MT-AUC
        # 2 GT instances at (1,0,0.5) and (5,0,0.5)
        gt = [
            {"object_id": 10, "center_3d": [1.0, 0.0, 0.5], "aabb_sizes_3d": [0.4, 0.4, 0.4]},
            {"object_id": 20, "center_3d": [5.0, 0.0, 0.5], "aabb_sizes_3d": [0.4, 0.4, 0.4]},
        ]
        # Registered:
        #  - reg 0 at step 100 matching GT 10 (dist 0.0m) -> TP #1
        #  - reg 1 at step 120 ALSO near GT 10 (dist 0.3m) -> MUST NOT double-count TP -> FP #1!
        #  - reg 2 at step 300 matching GT 20 (dist 0.1m) -> TP #2
        #  - reg 3 at step 400 far away (9, 9, 0.5) -> FP #2!
        reg = [
            {"instance_id": 0, "centroid_3d": [1.0, 0.0, 0.5], "discovery_step": 100, "discovery_path_m": 10.0},
            {"instance_id": 1, "centroid_3d": [1.3, 0.0, 0.5], "discovery_step": 120, "discovery_path_m": 12.0},
            {"instance_id": 2, "centroid_3d": [5.1, 0.0, 0.5], "discovery_step": 300, "discovery_path_m": 30.0},
            {"instance_id": 3, "centroid_3d": [9.0, 9.0, 0.5], "discovery_step": 400, "discovery_path_m": 40.0},
        ]
        res = evaluate_multitarget_episode(
            registered_instances=reg,
            gt_instances=gt,
            match_radius_m=1.0,
            budget_steps=500,
            total_steps=500,
            total_path_m=50.0,
        )
        self.assertEqual(res["n_gt"], 2)
        self.assertEqual(res["n_tp"], 2)
        self.assertEqual(res["n_fp"], 2)
        # Analytical MT-AUC:
        #   GT 10 discovered at step 100 -> covered for 400/500 steps
        #   GT 20 discovered at step 300 -> covered for 200/500 steps
        #   Mean over 2 GT = (400 + 200) / (2 * 500) = 0.6000
        self.assertAlmostEqual(res["mt_auc"], 0.6000, places=5)
        self.assertAlmostEqual(res["recall_100"], 0.0, places=5)  # step 100 is > index 99
        self.assertAlmostEqual(res["recall_250"], 0.5, places=5)
        self.assertAlmostEqual(res["recall_500"], 1.0, places=5)
        self.assertAlmostEqual(res["precision"], 0.5, places=5)
        self.assertAlmostEqual(res["f1"], 2 * 0.5 * 1.0 / 1.5, places=5)
        self.assertEqual(res["ttfd"], 100)
        self.assertAlmostEqual(res["steps_per_tp"], 250.0, places=3)
        self.assertAlmostEqual(res["meters_per_tp"], 25.0, places=3)


if __name__ == "__main__":
    unittest.main()
