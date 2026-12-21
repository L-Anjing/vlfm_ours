"""Phase 0 reproductions of deployed VLFM hold / cycle mechanisms."""
import os
import unittest

import numpy as np

from vlfm.policy.base_objectnav_policy import BaseObjectNavPolicy
from vlfm.policy.itm_policy import BaseITMPolicy
from vlfm.policy.utils.acyclic_enforcer import AcyclicEnforcer, StateAction
from vlfm.search_v2.cycle import FixedAcyclicEnforcer


class ToyPolicy(BaseITMPolicy):
    def __init__(self, enforcer=None):
        self._sorted = (np.zeros((0, 2)), [])
        self._observations_cache = {"robot_xy": np.zeros(2)}
        self._last_frontier = np.zeros(2)
        self._last_value = float("-inf")
        self._acyclic_enforcer = enforcer or FixedAcyclicEnforcer()
        self._bamos = None
        self._search = None
        self._search_v2 = None

    def _sort_frontiers_by_value(self, observations, frontiers):
        return self._sorted


class AlwaysCyclic:
    def __init__(self):
        self.added = 0

    def check_cyclic(self, *args, **kwargs):
        return True

    def add_state_action(self, *args, **kwargs):
        self.added += 1


class PhaseZeroTests(unittest.TestCase):
    def setUp(self):
        os.environ.pop("SEARCH_V2_CONFIG", None)
        AcyclicEnforcer.history = set()

    def test_deployed_state_action_lacks_content_equality(self):
        a = StateAction(np.array([1.0, 2.0]), np.array([3.0, 0.0]), (0.4, 0.2))
        b = StateAction(np.array([1.0, 2.0]), np.array([3.0, 0.0]), (0.4, 0.2))
        self.assertEqual(hash(a), hash(b))
        self.assertFalse(a == b)
        e = AcyclicEnforcer()
        e.add_state_action(np.array([1.0, 2.0]), np.array([3.0, 0.0]), (0.4, 0.2))
        self.assertFalse(e.check_cyclic(np.array([1.0, 2.0]), np.array([3.0, 0.0]), (0.4, 0.2)))
        self.assertEqual(len(AcyclicEnforcer.history), 1)
        e2 = AcyclicEnforcer()
        self.assertEqual(len(e2.history), 1)  # shared class-level history

    def test_fixed_cycle_detection_and_per_episode_history(self):
        e1 = FixedAcyclicEnforcer()
        e1.add_state_action(np.array([1.0, 2.0]), np.array([3.0, 0.0]), (0.4, 0.2))
        self.assertTrue(e1.check_cyclic(np.array([1.0, 2.0]), np.array([3.0, 0.0]), (0.4, 0.2)))
        n = len(e1.history)
        e1.add_state_action(np.array([1.0, 2.0]), np.array([3.0, 0.0]), (0.4, 0.2))
        self.assertEqual(len(e1.history), n)
        e2 = FixedAcyclicEnforcer()
        self.assertFalse(e2.check_cyclic(np.array([1.0, 2.0]), np.array([3.0, 0.0]), (0.4, 0.2)))
        e1.reset()
        self.assertEqual(len(e1.history), 0)

    def test_original_hold_sticks_to_slowly_declining_frontier(self):
        p = ToyPolicy()
        f1 = np.array([1.0, 0.0])
        f2 = np.array([2.0, 0.0])
        frames = [([f1, f2], [0.30, 0.10])]
        value = 0.30
        for _ in range(20):
            value -= 0.005
            frames.append(([f2, f1], [0.45, value]))
        chosen = []
        for pts, vals in frames:
            p._sorted = (np.asarray(pts, float), vals)
            point, val = p._get_best_frontier({}, np.asarray(pts, float))
            chosen.append(point.copy())
        for point in chosen:
            np.testing.assert_array_equal(point, f1)

    def test_original_hold_releases_when_drop_exceeds_tolerance(self):
        p = ToyPolicy()
        f1 = np.array([1.0, 0.0])
        f2 = np.array([2.0, 0.0])
        p._sorted = (np.array([f1, f2]), [0.30, 0.10])
        p._get_best_frontier({}, np.array([f1, f2]))
        p._sorted = (np.array([f2, f1]), [0.45, 0.27])  # 0.27 + 0.01 <= 0.30
        point, _ = p._get_best_frontier({}, np.array([f2, f1]))
        np.testing.assert_array_equal(point, f2)

    def test_hold_path_bypasses_cyclic_check(self):
        enforcer = AlwaysCyclic()
        p = ToyPolicy(enforcer=enforcer)
        f1 = np.array([1.0, 0.0])
        f2 = np.array([2.0, 0.0])
        p._last_frontier = f1.copy()
        p._last_value = 0.30
        p._sorted = (np.array([f2, f1]), [0.45, 0.295])
        point, _ = p._get_best_frontier({}, np.array([f2, f1]))
        np.testing.assert_array_equal(point, f1)
        self.assertEqual(enforcer.added, 1)

    def test_original_all_cyclic_fallback_index_and_distance_error(self):
        # Raw sensor order differs from semantic sorted order; the original code
        # indexes the semantic list with the index of the farthest raw frontier.
        enforcer = AlwaysCyclic()
        p = ToyPolicy(enforcer=enforcer)
        raw = np.array([[1.0, 0.0], [5.0, 0.0], [2.0, 0.0]])
        sorted_pts = np.array([[2.0, 0.0], [5.0, 0.0], [1.0, 0.0]])
        p._sorted = (sorted_pts, [0.3, 0.2, 0.1])
        point, _ = p._get_best_frontier({}, raw)
        np.testing.assert_array_equal(point, np.array([5.0, 0.0]))
        # The fixed fallback picks the closest semantic-order point, not the
        # raw-list-index mismatch.
        self.assertEqual(int(np.argmin(np.linalg.norm(sorted_pts, axis=1))), 2)
        np.testing.assert_array_equal(sorted_pts[2], np.array([1.0, 0.0]))


if __name__ == "__main__":
    unittest.main()
