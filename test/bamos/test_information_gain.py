import importlib.util
from pathlib import Path
import unittest
import numpy as np
import torch
from vlfm.bamos.information_gain import information_gain, binary_entropy
from vlfm.bamos.frontier_scorer import joint_ranking, normalize
from vlfm.bamos.visibility import predicted_visibility


class InformationTests(unittest.TestCase):

    def test_entropy_endpoints_and_perfect_information(self):
        np.testing.assert_array_equal(binary_entropy([0, 1]), [0, 0])
        ig, p = information_gain([.5, .5], [[0, 1], [.3, .3]])
        self.assertAlmostEqual(ig[0], np.log(2))
        self.assertAlmostEqual(ig[1], 0.)
        np.testing.assert_allclose(p, [.5, .3])

    def test_exact_match_official_utility(self):
        spec = importlib.util.spec_from_file_location(
            'official_utility',
            Path(__file__).resolve().parents[2] / 'references/BAMOS/src/bamos/planning/utility.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        rng = np.random.default_rng(5)
        pi = rng.dirichlet(np.ones(31))
        r = rng.uniform(size=(7, 31))
        ours, p = information_gain(pi, r)
        expected, ep = module.ig_loc(torch.tensor(pi), torch.tensor(r))
        np.testing.assert_allclose(ours, expected.numpy(), atol=1e-14)
        np.testing.assert_allclose(p, ep.numpy(), atol=1e-14)

    def test_exterior_mass_participates(self):
        ig, _ = information_gain([.01, .99], [[1., 0.]])
        self.assertAlmostEqual(ig[0], float(binary_entropy(.01)))

    def test_joint_and_fallbacks(self):
        order, s, reason = joint_ranking([.5, .49], [0, .4], .3)
        # Semantic difference still dominates at lambda=.3 after min-max.
        self.assertEqual(order.tolist(), [0, 1])
        self.assertEqual(reason, 'joint')
        order, s, _ = joint_ranking([.5, .49, .1], [0, 1, 0], .3)
        self.assertEqual(order[0], 1)
        for g, lam, why in [([1, 0], 0, 'lambda_zero'), ([0, 0], .3, 'ig_constant'),
                            ([float('nan'), 0], .3, 'ig_unavailable')]:
            o, _, r = joint_ranking([.5, .4], g, lam)
            np.testing.assert_array_equal(o, [0, 1])
            self.assertEqual(r, why)
        np.testing.assert_array_equal(normalize([2, 2]), [0, 0])

    def test_prediction_blocks_occluder_and_unknown(self):
        from vlfm.mapping.obstacle_map import ObstacleMap
        m = ObstacleMap(min_height=.61, max_height=.88, agent_radius=.18, size=100, pixels_per_meter=10)
        m.explored_area[:] = True
        m._navigable_map[:] = True
        xy = np.array([[1., 0], [2., 0], [-1., 0]])
        self.assertTrue(predicted_visibility(xy, [0, 0], 0, m, np.pi / 2, 4)[0])
        px = m._xy_to_px(np.array([[.5, 0]]))[0]
        m._map[px[1], px[0]] = True
        self.assertFalse(predicted_visibility(xy, [0, 0], 0, m, np.pi / 2, 4).any())
        m._map[:] = False
        end = m._xy_to_px(np.array([[1., 0]]))[0]
        m._map[end[1], end[0]] = True
        self.assertTrue(predicted_visibility(xy[:1], [0, 0], 0, m, np.pi / 2, 4)[0])
        m._map[:] = False
        m.explored_area[:] = False
        self.assertFalse(predicted_visibility(xy, [0, 0], 0, m, np.pi / 2, 4).any())


if __name__ == '__main__': unittest.main()
