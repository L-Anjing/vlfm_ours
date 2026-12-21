"""Replay the deployed policy act/_update_object_map path with injected I/O.

This is an integration replay, not a Habitat simulation or neural-model test.
"""
import importlib.util
from pathlib import Path
import unittest
import sys
from unittest.mock import patch
import numpy as np
import torch
from vlfm.policy.base_objectnav_policy import BaseObjectNavPolicy
from vlfm.bamos.config import BamosConfig
from vlfm.vlm.detections import ObjectDetections

spec = importlib.util.spec_from_file_location(
    'original_vlfm_base',
    Path(__file__).resolve().parents[2] / 'results/phase0_baseline/original_policy/base_objectnav_policy.py')
original = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = original
if Path(spec.origin).is_file():
    spec.loader.exec_module(original)
else:
    from zipfile import ZipFile
    root = Path(__file__).resolve().parents[2]
    with ZipFile(root / 'archives/phase0.zip') as archive:
        source = archive.read(Path(spec.origin).relative_to(root).as_posix())
    exec(compile(source, spec.origin, 'exec'), original.__dict__)


class ObjectMap:

    def reset(self):
        pass

    def has_object(self, category):
        return False

    def update_explored(self, *a):
        pass


def policy(base, config):

    class ReplayPolicy(base):

        def __init__(self):
            self._bamos_config = config
            self._bamos = None
            self._pointnav_policy = type('Nav', (), {'reset': lambda self: None})()
            self._object_map = ObjectMap()
            self._compute_frontiers = False
            self._visualize = False
            self._did_reset = False
            self._observations_cache = {}
            self._policy_info = {}
            self._use_vqa = False

        def _cache_observations(self, observations):
            if self._observations_cache: return
            pose = np.eye(4)
            pose[2, 3] = .8
            pose[0, 3] = self._num_steps * .3
            self._observations_cache = {
                'object_map_rgbd': [(np.zeros((20, 20, 3), np.uint8), np.full((20, 20), .5), pose, 0, 10, 10, 10)],
                'robot_xy': pose[:2, 3].copy(),
                'robot_heading': 0.,
                'frontier_sensor': np.array([[1., 0], [2, 0]])
            }

        def _get_object_detections(self, img):
            return ObjectDetections(torch.empty((0, 4)), torch.empty(0), [], img, fmt='xyxy')

        def _initialize(self):
            self._done_initializing = self._num_steps >= 11
            return torch.tensor([[2]])

        def _explore(self, observations):
            return torch.tensor([[1 if self._num_steps % 3 else 3]])

    return ReplayPolicy()


class IntegrationTests(unittest.TestCase):

    def sequence(self, p):
        return [p.act({'objectgoal': 'chair'}, None, None, torch.tensor([[i != 0]]))[0].item() for i in range(32)]

    def test_shadow_and_disabled_action_equivalence(self):
        raw = self.sequence(policy(original.BaseObjectNavPolicy, BamosConfig(enabled=False, mode='baseline')))
        for config in [
                BamosConfig(enabled=False, mode='baseline'),
                BamosConfig(enabled=False, mode='shadow'),
                BamosConfig(enabled=False, mode='active'),
                BamosConfig(belief_resolution=2)
        ]:
            p = policy(BaseObjectNavPolicy, config)
            self.assertEqual(raw, self.sequence(p))
            if config.enabled:
                self.assertEqual(len(p._bamos.events), 32)
                self.assertEqual(p._bamos.counts['updates'], 32)
                self.assertAlmostEqual(p._bamos.belief.probabilities.sum(), 1.)
                p._reset()
                self.assertEqual(p._bamos.counts['updates'], 0)
            else:
                self.assertIsNone(p._bamos)

    def test_service_failure_never_negative(self):
        p = policy(BaseObjectNavPolicy, BamosConfig(belief_resolution=2))
        p.act({'objectgoal': 'chair'}, None, None, torch.tensor([[False]]))
        old = p._bamos.belief.probabilities.copy()
        with patch.object(p, '_get_object_detections', side_effect=RuntimeError('service failed')):
            with self.assertRaises(RuntimeError):
                p.act({'objectgoal': 'chair'}, None, None, torch.tensor([[True]]))
        np.testing.assert_array_equal(old, p._bamos.belief.probabilities)
        self.assertEqual(p._bamos.events[-1]['status'], 'INVALID_OBSERVATION')

    def test_base_map_coordinate_alignment(self):
        from vlfm.mapping.base_map import BaseMap
        from vlfm.bamos.visibility import map_indices
        m = BaseMap()
        xy = np.array([[0., 0], [2., 1.], [-3., -4.]])
        px, ok = map_indices(xy, m)
        self.assertTrue(ok.all())
        np.testing.assert_allclose(m._px_to_xy(px), xy)
        np.testing.assert_array_equal(px, [[500, 500], [480, 540], [580, 440]])


class FrontierPostprocessTests(unittest.TestCase):

    def fake_policy(self, mode='active', lam=.3):
        from vlfm.policy.itm_policy import ITMPolicyV2
        from vlfm.bamos.controller import BamosController
        p = ITMPolicyV2.__new__(ITMPolicyV2)
        p._bamos = BamosController(
            BamosConfig(mode=mode, information_gain_enabled=True, fusion_lambda=lam, belief_resolution=2))
        p._observations_cache = {
            'robot_xy': np.zeros(2),
            'robot_heading': 0.,
            'frontier_sensor': np.array([[2., 0], [2., 1], [2., -1]])
        }
        p._camera_fov = np.pi / 2
        p._max_depth = 5.
        p._num_steps = 20
        p._last_frontier = np.zeros(2)
        p._last_value = float('-inf')
        p._value_map = type('Value', (), {
            'sort_waypoints': lambda self, *a: (np.array([[2., 0], [2., 1], [2., -1]]), [.5, .49, .1])
        })()
        p._acyclic_enforcer = type('Cycle', (), {
            'check_cyclic': lambda self, *a: False,
            'add_state_action': lambda self, *a: None
        })()
        return p

    def scorer(self, *args):
        from vlfm.bamos.frontier_scorer import joint_ranking
        values = [.5, .49, .1]
        order, joint, reason = joint_ranking(values, [0, 1, 0], args[-1].fusion_lambda)
        rows = [{'information_gain': g} for g in [0., 1., 0.]]
        return rows, order, joint, reason

    def test_active_sort_retains_raw_semantics_and_hysteresis(self):
        p = self.fake_policy()
        with patch('vlfm.bamos.frontier_scorer.score_frontiers', side_effect=self.scorer):
            point, value = p._get_best_frontier({}, p._observations_cache['frontier_sensor'])
            np.testing.assert_array_equal(point, [2, 1])
            self.assertEqual(value, .49)
            self.assertEqual(p._last_value, .49)
            self.assertEqual(p._bamos.selection_changes, 1)
            p._last_frontier = np.array([2., 0])
            p._last_value = .5
            point, value = p._get_best_frontier({}, p._observations_cache['frontier_sensor'])
            np.testing.assert_array_equal(point, [2, 0])
            self.assertEqual(value, .5)

    def test_shadow_and_lambda_zero_keep_original_selection(self):
        for mode, lam in [('shadow', .3), ('active', 0)]:
            p = self.fake_policy(mode, lam)
            with patch('vlfm.bamos.frontier_scorer.score_frontiers', side_effect=self.scorer):
                point, value = p._get_best_frontier({}, p._observations_cache['frontier_sensor'])
            np.testing.assert_array_equal(point, [2, 0])
            self.assertEqual(value, .5)
            self.assertEqual(p._bamos.selection_changes, 0)


class VisualizationTests(unittest.TestCase):

    def test_heatmap_matches_original_renderer_vertical_flip(self):
        import cv2
        from vlfm.mapping.obstacle_map import ObstacleMap
        from vlfm.bamos.controller import BamosController
        m = ObstacleMap(.61, .88, .18)
        c = BamosController(BamosConfig(), m)
        idx = int(np.argmin(np.linalg.norm(c.belief.xy - [2.25, 1.25], axis=1)))
        c.belief.log_probability[:] = -np.inf
        c.belief.log_probability[idx] = 0
        px = m._xy_to_px(c.belief.xy[idx:idx + 1])[0]
        im = c.images()['target_belief']
        color = cv2.cvtColor(cv2.applyColorMap(np.array([[255]], np.uint8), cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)[0,
                                                                                                                      0]
        np.testing.assert_array_equal(im[m.size - 1 - px[1], px[0]], color)


if __name__ == '__main__': unittest.main()
