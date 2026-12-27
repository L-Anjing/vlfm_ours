"""Unit tests for the default-off 2D A* + lookahead navigation backend."""
import math
from types import SimpleNamespace
import unittest

import numpy as np

from vlfm.navigation.astar_lookahead import (
    AStarLookaheadConfig,
    AStarLookaheadNavigator,
    LookaheadTracker,
    MOVE_FORWARD,
    SafeGrid,
    TURN_LEFT,
    TURN_RIGHT,
    astar_grid_path,
    build_safe_grid_from_arrays,
    plan_path,
    segment_clear_xy,
    simplify_grid_path,
)


def make_grid(size=160, safe=None, ppm=20.0):
    if safe is None:
        safe = np.ones((size, size), dtype=bool)
    return SafeGrid(safe=np.asarray(safe, bool), ppm=ppm, origin=size // 2,
                    size=size, agent_radius_m=0.18)


class TestAStarGeometry(unittest.TestCase):
    def test_no_diagonal_corner_cutting(self):
        # Start and goal touch diagonally but both orthogonal cells between them
        # are blocked: the A* path must detour instead of cutting the corner.
        size = 40
        safe = np.ones((size, size), dtype=bool)
        origin = size // 2
        safe[10 + origin, 9 + origin] = False
        safe[9 + origin, 10 + origin] = False
        grid = make_grid(size, safe)
        start = (9 + origin, 9 + origin)
        goal = (10 + origin, 10 + origin)
        cells = astar_grid_path(grid, start, goal)
        self.assertIsNotNone(cells)
        self.assertEqual(cells[0], start)
        self.assertEqual(cells[-1], goal)
        self.assertGreater(len(cells), 2)
        for a, b in zip(cells, cells[1:]):
            di, dj = b[0] - a[0], b[1] - a[1]
            self.assertLessEqual(abs(di), 1)
            self.assertLessEqual(abs(dj), 1)
            if di != 0 and dj != 0:
                self.assertTrue(grid.is_safe_cell(a[0] + di, a[1]))
                self.assertTrue(grid.is_safe_cell(a[0], a[1] + dj))
            self.assertTrue(grid.is_safe_cell(*b))
        simple = simplify_grid_path(grid, cells)
        for a, b in zip(simple, simple[1:]):
            self.assertTrue(segment_clear_xy(grid.cell_to_xy(a), grid.cell_to_xy(b), grid))
        self.assertFalse(segment_clear_xy(grid.cell_to_xy(start), grid.cell_to_xy(goal), grid))

    def test_u_and_l_shaped_obstacles_are_avoided(self):
        # U-shape wall enclosing the goal; path must route through the top opening.
        size = 100
        origin = size // 2
        safe = np.ones((size, size), dtype=bool)
        # Arrays: axis0 = x pixel, axis1 = flipped-y pixel.
        i_left, i_right = origin + 10, origin + 30       # x = 0.5, 1.5
        j_top, j_bottom = origin - 20, origin + 20       # y = +1.0, -1.0
        safe[i_left, j_top:j_bottom + 1] = False
        safe[i_right, j_top:j_bottom + 1] = False
        safe[i_left:i_right + 1, j_bottom] = False
        grid = make_grid(size, safe)
        start_xy = np.array([-1.5, 0.0])
        goal_xy = np.array([1.0, 0.0])  # inside U
        plan = plan_path(start_xy, goal_xy, grid)
        self.assertTrue(plan.reachable, plan.reason)
        direct = float(np.linalg.norm(goal_xy - start_xy))
        self.assertGreater(plan.length, direct + 0.5)
        for a, b in zip(plan.path_xy, plan.path_xy[1:]):
            self.assertTrue(segment_clear_xy(a, b, grid))
        for p in plan.path_xy:
            self.assertTrue(grid.is_safe_xy(p))
        # L-shaped wall: path must turn around the end of the wall.
        safe_l = np.ones((size, size), dtype=bool)
        safe_l[origin, origin - 30:origin + 25] = False
        safe_l[origin:origin + 25, origin + 25] = False
        grid_l = make_grid(size, safe_l)
        plan_l = plan_path(np.array([-1.5, 0.5]), np.array([1.5, 0.5]), grid_l)
        self.assertTrue(plan_l.reachable, plan_l.reason)
        direct_l = float(np.linalg.norm(np.array([1.5, 0.5]) - np.array([-1.5, 0.5])))
        self.assertGreater(plan_l.length, direct_l + 0.1)
        for a, b in zip(plan_l.path_xy, plan_l.path_xy[1:]):
            self.assertTrue(segment_clear_xy(a, b, grid_l))

    def test_build_safe_grid_unknown_and_radius_inflation(self):
        size = 80
        origin = size // 2
        occupied = np.zeros((size, size), bool)
        explored = np.ones((size, size), bool)
        occupied[origin, origin] = True
        explored[:10, :] = False
        safe = build_safe_grid_from_arrays(occupied, explored, ppm=20,
                                           origin=origin, agent_radius_m=0.18)
        self.assertFalse(safe.safe[origin, origin])
        # Radius inflation blocks nearby cells.
        self.assertFalse(safe.safe[origin + 1, origin])
        self.assertFalse(safe.safe[origin, origin + 1])
        # Unknown region is never safe even without obstacle.
        self.assertFalse(safe.is_safe_xy(safe.cell_to_xy((0, origin))))
        # Snap start 1-2 cells from the inflated boundary.
        i, j = origin + 6, origin + 6
        xy = safe.cell_to_xy((i, j))
        snap, moved = safe.snap_start_cell(xy, 2)
        self.assertIsNotNone(snap)
        self.assertTrue(safe.is_safe_cell(*snap))


class TestApproachPoint(unittest.TestCase):
    def setUp(self):
        self.size = 120
        self.origin = self.size // 2
        self.cfg = AStarLookaheadConfig()
        safe = np.ones((self.size, self.size), bool)
        # Vertical wall x=0 splits the map into left/right disconnected components.
        safe[self.origin, :] = False
        self.grid = make_grid(self.size, safe)
        self.start = np.array([-1.5, 0.0])  # safe left component

    def test_frontier_on_obstacle_or_other_component_snaps_to_reachable_approach(self):
        raw_goal_on_wall = np.array([0.0, 0.0])  # blocked cell
        plan = plan_path(self.start, raw_goal_on_wall, self.grid, self.cfg)
        self.assertTrue(plan.reachable, plan.reason)
        self.assertEqual(plan.approach_kind, "approach_snapped")
        self.assertTrue(self.grid.is_safe_xy(plan.approach_xy))
        self.assertLessEqual(np.linalg.norm(plan.approach_xy - raw_goal_on_wall), 1.0 + 1e-6)
        self.assertAlmostEqual(plan.approach_xy[0], -0.05, places=5)
        self.assertTrue(all(p[0] < 0.0 for p in plan.path_xy))
        # Goal cell in another component but within approach radius of the wall.
        raw_goal_other = np.array([0.5, 0.0])
        plan2 = plan_path(self.start, raw_goal_other, self.grid, self.cfg)
        self.assertTrue(plan2.reachable, plan2.reason)
        self.assertTrue(self.grid.is_safe_xy(plan2.approach_xy))
        self.assertLessEqual(np.linalg.norm(plan2.approach_xy - raw_goal_other), 1.0 + 1e-6)
        self.assertTrue(plan2.approach_xy[0] < 0.0)

    def test_no_reachable_cell_near_goal_returns_unreachable(self):
        raw_goal_far_wall = np.array([2.0, 0.0])
        plan = plan_path(self.start, raw_goal_far_wall, self.grid, self.cfg)
        self.assertFalse(plan.reachable)
        self.assertFalse(plan.path_xy.tolist())
        self.assertIn("no_reachable_safe_cell_near_goal", plan.reason)


class TestLookaheadHysteresis(unittest.TestCase):
    def test_30deg_hysteresis_does_not_alternate_at_12_18_deg(self):
        cfg = AStarLookaheadConfig(turn_angle_deg=30.0, turn_threshold_deg=20.0)
        tracker = LookaheadTracker(cfg)
        tracker.set_path(np.array([[0.0, 0.0], [3.0, 0.0]]))
        robot = np.array([0.0, 0.0])
        # Errors +12, -18, +12 degrees are all inside the 20-degree deadband:
        # all three decisions must be MOVE_FORWARD rather than L-R-L turns.
        errors = [math.radians(12.0), math.radians(-18.0), math.radians(12.0)]
        actions = []
        for delta in errors:
            heading = -delta  # target lookahead is along +x (angle 0)
            out = tracker.decide(robot, heading, forward_safe=True)
            actions.append(out["action"])
        self.assertEqual(actions, [MOVE_FORWARD] * 3)
        # Turn threshold must exceed half of the 30-degree turn step.
        with self.assertRaises(ValueError):
            AStarLookaheadConfig(turn_angle_deg=30.0, turn_threshold_deg=15.0)
        # Outside deadband: turn once, then next decision after a 30-degree
        # turn is inside deadband -> forward, no L/R limit cycle.
        out = tracker.decide(robot, math.radians(25.0), forward_safe=True)  # delta=-25
        self.assertEqual(out["action"], TURN_RIGHT)
        out2 = tracker.decide(robot, math.radians(25.0 - 30.0), forward_safe=True)
        self.assertEqual(out2["action"], MOVE_FORWARD)

    def test_forward_blocked_returns_replan_signal(self):
        cfg = AStarLookaheadConfig()
        tracker = LookaheadTracker(cfg)
        tracker.set_path(np.array([[0.0, 0.0], [2.0, 0.0]]))
        out = tracker.decide(np.array([0.0, 0.0]), 0.0, forward_safe=False)
        self.assertIsNone(out["action"])
        self.assertTrue(out["forward_blocked"])


class TestNavigatorReplanAndBlacklist(unittest.TestCase):
    def test_new_obstacle_triggers_replan_around(self):
        size = 160
        origin = size // 2
        safe = np.ones((size, size), bool)
        grid = make_grid(size, safe)
        nav = AStarLookaheadNavigator()
        start = np.array([-1.5, 0.0])  # cell (50, 80)
        goal = np.array([1.5, 0.0])    # cell (110, 80)
        r = nav.act(start, 0.0, goal, None, step=0, safe_grid=grid)
        self.assertEqual(r.action, MOVE_FORWARD)
        self.assertFalse(r.replanned)
        self.assertIsNotNone(nav.plan)
        first_path = nav.plan.path_xy.copy()
        # Robot moves 0.25 m forward; then a new wall appears ahead leaving a
        # detour gap at the far side.
        robot = start + np.array([0.25, 0.0])
        grid2 = make_grid(size, safe)
        wall_i = origin + 20  # x = +1.0
        grid2.safe[wall_i, origin - 70:origin + 40] = False  # gap at high j side
        # Ensure the gap is outside the straight line but within the map.
        r2 = nav.act(robot, 0.0, goal, None, step=1, safe_grid=grid2)
        self.assertTrue(r2.replanned or r2.replan_reason is not None)
        self.assertGreater(nav.replan_count, 0)
        self.assertIsNotNone(nav.plan)
        self.assertTrue(nav.plan.reachable)
        # New path must avoid every newly blocked cell and actually detour.
        changed = (first_path.shape != nav.plan.path_xy.shape or
                   not np.allclose(first_path, nav.plan.path_xy, atol=1e-6))
        self.assertTrue(changed)
        self.assertFalse(grid2.is_safe_cell(wall_i, origin))
        for a, b in zip(nav.plan.path_xy, nav.plan.path_xy[1:]):
            self.assertTrue(segment_clear_xy(a, b, grid2))

    def test_complete_blockage_returns_unreachable_and_temporary_blacklist(self):
        size = 160
        origin = size // 2
        safe = np.ones((size, size), bool)
        # Complete vertical wall; goal is beyond the wall farther than the
        # local approach radius, so no reachable approach point exists.
        safe[origin + 10, :] = False  # x = +0.5 all j
        grid = make_grid(size, safe)
        nav = AStarLookaheadNavigator()
        r = nav.act(np.array([-1.5, 0.0]), 0.0, np.array([1.5, 0.0]), None,
                    step=0, safe_grid=grid)
        self.assertTrue(r.needs_new_goal)
        self.assertTrue(r.blacklisted_goal)
        self.assertEqual(r.status, "unreachable")
        self.assertGreaterEqual(nav.blacklist_count, 1)
        self.assertGreaterEqual(nav.unreachable_count, 1)
        # Upper candidate filtering skips this frontier while cooldown active.
        frontiers = np.array([[1.5, 0.0], [1.0, 2.0]])
        kept = nav.filter_frontiers(frontiers, step=1)
        self.assertEqual(len(kept), 1)
        self.assertTrue(np.allclose(kept[0], [1.0, 2.0]))
        # After cooldown expires the frontier is not permanently blacklisted.
        kept_later = nav.filter_frontiers(frontiers,
                                          step=nav.blacklist[0]["expiry_step"] + 1)
        self.assertEqual(len(kept_later), 2)


if __name__ == "__main__":
    unittest.main()
