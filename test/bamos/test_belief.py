import unittest
import numpy as np
from vlfm.bamos.target_belief import TargetBelief
from vlfm.bamos.detection_model import negative_likelihood, positive_likelihood
from vlfm.bamos.observation_adapter import make_observation, Status, ObservationDeduplicator, should_drop
from vlfm.bamos.visibility import actual_visibility
from vlfm.bamos.controller import BamosController
from vlfm.bamos.config import BamosConfig


def observation(depth=None, detected=False, **kwargs):
    values = dict(episode_id='scene::1',
                  frame_id=0,
                  rgb=np.zeros((20, 20, 3), np.uint8),
                  depth=np.full((20, 20), 0.5) if depth is None else depth,
                  pose=np.eye(4),
                  fx=10.,
                  fy=10.,
                  min_depth=0.,
                  max_depth=10.,
                  category='chair',
                  confidence=[],
                  boxes=[],
                  masks=[])
    values['pose'][2, 3] = 0.8
    values.update(kwargs)
    return make_observation(detected=detected, **values)


class BeliefTests(unittest.TestCase):

    def test_miss_strength_and_hidden_odds(self):
        post = []
        for pd in (.2, .5, .8):
            b = TargetBelief(1, 2, 3)
            v = np.zeros(len(b.prior))
            v[0] = 1
            before = b.probabilities.copy()
            b.update(negative_likelihood(v, pd, .01))
            post.append(b.probabilities[0])
            self.assertAlmostEqual(b.probabilities.sum(), 1.)
            self.assertAlmostEqual(before[1] / before[-1], b.probabilities[1] / b.probabilities[-1])
        self.assertGreater(post[0], post[1])
        self.assertGreater(post[1], post[2])

    def test_expand_preserves_posterior(self):
        b = TargetBelief(1, 2, 3)
        v = np.ones(len(b.prior))
        v[0] = .3
        b.update(v)
        old = dict(zip(map(tuple, b.keys), b.probabilities[:-1]))
        exterior = b.unknown_mass
        b.expand(4)
        for key, mass in zip(b.keys, b.probabilities[:-1]):
            if tuple(key) in old: self.assertAlmostEqual(old[tuple(key)], mass)
        self.assertGreater(b.unknown_mass, 0)
        self.assertLess(b.unknown_mass, exterior)
        self.assertAlmostEqual(b.probabilities.sum(), 1.)

    def test_visibility_fov_occlusion_invalid(self):
        obs = observation()
        xy = np.array([[2, 0], [6, 0], [-1, 0], [1, 5]])
        np.testing.assert_array_equal(actual_visibility(xy, obs, .8), [1, 0, 0, 0])
        for value in (0., 1., float('nan')):
            obs = observation(np.full((20, 20), value))
            self.assertFalse(actual_visibility(xy, obs, .8).any())
            self.assertEqual(obs.status, Status.INVALID_OBSERVATION)

    def test_invalid_and_reset(self):
        c = BamosController(BamosConfig(belief_resolution=2))
        old = c.belief.probabilities.copy()
        c.observe(observation(detector_ok=False))
        np.testing.assert_array_equal(old, c.belief.probabilities)
        c.observe(observation(frame_id=1))
        self.assertEqual(c.counts['updates'], 1)
        c.reset()
        np.testing.assert_allclose(c.belief.probabilities, old)
        self.assertEqual(c.counts['updates'], 0)
        self.assertFalse(c.dedup.frames)

    def test_duplicate_and_correlated(self):
        d = ObservationDeduplicator()
        self.assertTrue(d.accept(observation())[0])
        self.assertEqual(d.accept(observation())[1], 'duplicate_frame')
        self.assertEqual(d.accept(observation(frame_id=1))[1], 'correlated_pose')
        self.assertTrue(
            d.accept(
                observation(episode_id='other',
                            frame_id=1,
                            pose=np.diag([1, 1, 1, 1]) +
                            np.array([[0, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])))[0])

    def test_positive_spatial_update_not_confidence(self):
        xy = np.array([[2., 0], [8., 0]])
        l = positive_likelihood(xy, [[2, 0, 0]], np.ones(3), 100, 0.5, 0.5, 0.01)
        self.assertGreater(l[0], l[1])
        self.assertEqual(l[1], l[2])

    def test_inconsistent_observation_preserves_belief(self):
        b = TargetBelief(1, 2)
        old = b.probabilities.copy()
        self.assertFalse(b.update(np.zeros(len(b.prior)))['updated'])
        np.testing.assert_array_equal(old, b.probabilities)

    def test_stateless_corruption(self):
        a = [should_drop('ep', i, 0, 100, .4) for i in range(1000)]
        self.assertEqual(a, [should_drop('ep', i, 0, 100, .4) for i in range(1000)])
        self.assertTrue(.35 < np.mean(a) < .45)
        self.assertFalse(should_drop('ep', 1, 0, 1, 0))
        self.assertTrue(should_drop('ep', 1, 0, 1, 1))


if __name__ == '__main__': unittest.main()
