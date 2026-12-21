import os
import unittest
from unittest.mock import patch
import numpy as np
from vlfm.bamos.bayesian_object_map import BayesianObjectMap
from vlfm.bamos.object_hypothesis import ObjectBayesConfig, ObjectHypothesis
from test_object_map import cloud, observation


class GeometryOnlyTest(unittest.TestCase):
    def test_validity_cache_and_switching(self):
        with patch.dict(os.environ):
            os.environ.pop('BAMOS_OUTPUT', None)
            maps = [BayesianObjectMap(ObjectBayesConfig(mode='bayes_active',
                    negative_updates=False, geometry_only=g)) for g in (False, True)]
            a,b=cloud(y=-.6),cloud(y=.6)
            sequence = [(observation(0,detected=True,ok=False),[a]),
                        (observation(1,detected=True),[(a,False)]),
                        (observation(2,detected=True),[a,a,b]),
                        (observation(2,detected=True),[a]),
                        (observation(3,detected=True),[a]),
                        (observation(4,.4,detected=True),[a]),
                        (observation(5,.8,detected=True),[None]),
                        (observation(6,1.,depth=np.full((60,80),.1)),[]),
                        (observation(7,2.2,detected=True),[(a,False)])]
            sequence += [(observation(i,-.3*i),[]) for i in range(8,14)]
            for i,(obs,clouds) in enumerate(sequence):
                for m in maps:
                    m.observe(obs,clouds)
                    m.decide('chair',np.array([0.,-.6 if i<6 else .6]),None,obs.frame_id,'case')
                x,y=maps
                self.assertEqual(len(y.hypotheses),0 if i<2 else 2)
                self.assertEqual(x.selected_id,y.selected_id)
                self.assertEqual(x.decisions[-1]['actual_goal'],y.decisions[-1]['actual_goal'])
                for h,k in zip(x.hypotheses,y.hypotheses):
                    self.assertEqual(h.status,k.status)
                    self.assertEqual(h.positive_observation_count,k.positive_observation_count)
                    np.testing.assert_array_equal(h.point_cloud,k.point_cloud)
                    self.assertAlmostEqual(k.existence_probability,.3)
            self.assertEqual(y.selected_id,1)
            self.assertGreater(x.hypotheses[0].existence_probability,x.hypotheses[1].existence_probability)
            self.assertTrue(all(e['belief_after'] is None for e in y.events))

    def test_geometry_does_not_call_bayes(self):
        config=ObjectBayesConfig(mode='bayes_active',negative_updates=False,geometry_only=True)
        h=ObjectHypothesis(0,'chair',cloud(),-8)
        with patch.object(ObjectHypothesis,'update',side_effect=AssertionError):
            h.apply_evidence(True,.2,.0125,config)
        self.assertEqual((h.status,h.existence_log_odds),('accepted',-8))

    def test_constant_positive_ratio(self):
        config=ObjectBayesConfig(mode='bayes_active',negative_updates=False)
        for v in np.arange(32,129)/128:
            h=ObjectHypothesis(0,'chair',cloud(),np.log(.3/.7))
            h.apply_evidence(True,.8*v,.05*v,config)
            self.assertAlmostEqual(h.existence_probability,48/55)
            self.assertEqual(h.status,'accepted')
