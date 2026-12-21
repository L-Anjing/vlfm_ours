import os
from dataclasses import replace
import unittest
from unittest.mock import patch
import numpy as np
from vlfm.bamos.bayesian_object_map import BayesianObjectMap
from vlfm.bamos.object_hypothesis import ObjectBayesConfig
from vlfm.bamos.observation_adapter import make_observation


def cloud(x=3.,y=0.):
    yy,zz=np.meshgrid(np.linspace(y-.12,y+.12,12),np.linspace(.68,.92,12))
    return np.c_[np.full(yy.size,x),yy.ravel(),zz.ravel(),np.ones(yy.size)]


def observation(frame=0,x=0.,depth=None,detected=False,ok=True,yaw=0.):
    pose=np.eye(4);pose[:3,3]=[x,0,.8]
    pose[:2,:2]=[[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]]
    return make_observation(episode_id='case',frame_id=frame,rgb=np.zeros((60,80,3),np.uint8),
        depth=np.full((60,80),.5) if depth is None else depth,pose=pose,fx=40,fy=40,
        min_depth=0,max_depth=10,category='chair',detected=detected,detector_ok=ok,
        confidence=[],boxes=[],masks=[])


class ObjectMapTests(unittest.TestCase):
    def setUp(self):
        self.env=patch.dict(os.environ,{},clear=False);self.env.start()
        os.environ.pop('BAMOS_OUTPUT',None)
        self.addCleanup(self.env.stop)
        self.m=BayesianObjectMap(ObjectBayesConfig(mode='bayes_active'))

    def positive(self,frame=0,x=0.,c=None):
        self.m.observe(observation(frame,x,detected=True),[cloud() if c is None else c])
        return self.m.hypotheses[0]

    def test_first_positive_once_and_repeat_frame(self):
        h=self.positive();expected=.8*.3/(.8*.3+.05*.7)
        self.assertAlmostEqual(h.existence_probability,expected)
        self.assertEqual(h.positive_observation_count,1)
        self.positive()
        self.assertAlmostEqual(h.existence_probability,expected)
        self.assertEqual(h.status,'accepted')

    def test_positive_increases_associated_same_object(self):
        h=self.positive();before=h.existence_probability
        self.positive(1,.3)
        self.assertEqual(len(self.m.hypotheses),1)
        self.assertGreater(h.existence_probability,before)

    def test_high_pd_negatives_reject_and_reactivate(self):
        h=self.positive()
        for i in range(1,4):self.m.observe(observation(i,x=-.3*i),[])
        self.assertEqual(h.status,'rejected')
        self.assertIsNone(self.m.get_best_object('chair',np.zeros(2)))
        self.assertEqual(len(self.m.hypotheses),1)
        for i in range(4,8):self.positive(i,x=-.3*i)
        self.assertEqual(h.status,'accepted')
        self.assertEqual(len(self.m.hypotheses),1)

    def test_low_pd_negative_weaker(self):
        h=self.positive();original=h.existence_log_odds
        h.update(False,.2,.05,self.m.config);low=original-h.existence_log_odds
        h.existence_log_odds=original
        h.update(False,.8,.05,self.m.config)
        self.assertGreater(original-h.existence_log_odds,low)

    def test_occluded_outside_invalid_hold(self):
        h=self.positive();before=h.existence_probability
        cases=[observation(1,.3,depth=np.full((60,80),.1)),observation(2,.6,yaw=np.pi),
               observation(3,.9,ok=False),observation(4,1.2,depth=np.zeros((60,80)))]
        for obs in cases:
            self.m.observe(obs,[])
            self.assertEqual(h.existence_probability,before)
        self.assertEqual(h.negative_observation_count,0)

    def test_duplicate_detection_and_pose(self):
        self.m.observe(observation(detected=True),[cloud(),cloud()])
        h=self.m.hypotheses[0]
        self.assertEqual(len(self.m.hypotheses),1)
        self.assertEqual(h.positive_observation_count,1)
        self.m.observe(observation(1,detected=True),[cloud()])
        self.assertEqual(h.positive_observation_count,1)
        self.assertEqual(self.m.events[-1]['update_reason'],'correlated_pose')

    def test_distinct_instances_and_ambiguity(self):
        self.m.observe(observation(detected=True),[cloud(y=-.6),cloud(y=.6)])
        self.assertEqual(len(self.m.hypotheses),2)
        before=[h.existence_probability for h in self.m.hypotheses]
        self.m.observe(observation(1,.3),[None])
        self.assertEqual([h.existence_probability for h in self.m.hypotheses],before)
        from vlfm.bamos.object_association import match_cloud
        # Geometrically ambiguous duplicate hypotheses are not assigned arbitrarily.
        h=self.m.hypotheses[0]
        self.assertEqual(match_cloud(h.point_cloud,[h,h],'chair',self.m.config)[1],'ambiguous')

    def test_per_instance_cache_does_not_reuse_rejected_goal(self):
        self.positive(c=cloud(y=-.6));self.positive(1,.3,c=cloud(y=.6))
        a,b=self.m.hypotheses
        first=self.m.get_best_object('chair',np.array([0.,-.6]))
        a.status='rejected';a.existence_log_odds=-5
        second=self.m.decide('chair',np.array([0.,-.6]),first,2,'case')
        self.assertTrue(self.m.decisions[-1]['goal_revoked'])
        self.assertEqual(self.m.decisions[-1]['decision'],'switched')
        self.assertGreater(np.linalg.norm(first-second),.5)
        self.assertEqual(self.m.selected_id,b.hypothesis_id)

    def test_reset(self):
        self.positive();self.m.reset()
        self.assertEqual(self.m.hypotheses,[]);self.assertEqual(self.m.frames,set())
        self.assertIsNone(self.m.selected_id)

    def test_policy_cache_cannot_override_rejection_and_explores(self):
        from vlfm.policy.base_objectnav_policy import BaseObjectNavPolicy
        from types import SimpleNamespace
        h=self.positive();h.status='rejected'
        p=BaseObjectNavPolicy.__new__(BaseObjectNavPolicy)
        p._object_bayes=self.m;p._target_object='chair';p._num_steps=3
        p._object_map=SimpleNamespace(has_object=lambda c:True,get_best_object=lambda c,p:np.array([9.,9.]))
        self.assertIsNone(p._get_target_object_location(np.zeros(2)))
        self.m.config=replace(self.m.config,mode='bayes_shadow')
        np.testing.assert_array_equal(p._get_target_object_location(np.zeros(2)),[9.,9.])
        p._object_bayes=None
        np.testing.assert_array_equal(p._get_target_object_location(np.zeros(2)),[9.,9.])

    def test_true_existence_is_not_normalized_across_instances(self):
        self.m.observe(observation(detected=True),[cloud(y=-.6),cloud(y=.6)])
        self.assertGreater(sum(h.existence_probability for h in self.m.hypotheses),1)


class PolicyFlowTests(unittest.TestCase):
    def test_shadow_sequence_and_active_revoke_to_exploration(self):
        import sys
        from pathlib import Path
        import torch
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'bamos'))
        from test_policy_integration import policy,IntegrationTests
        from vlfm.policy.base_objectnav_policy import BaseObjectNavPolicy
        from vlfm.bamos.config import BamosConfig
        baseline=policy(BaseObjectNavPolicy,BamosConfig(enabled=False,mode='baseline'))
        shadow=policy(BaseObjectNavPolicy,BamosConfig(enabled=False,mode='baseline'))
        shadow._object_bayes=BayesianObjectMap(ObjectBayesConfig(mode='bayes_shadow'))
        compare=IntegrationTests()
        self.assertEqual(compare.sequence(baseline),compare.sequence(shadow))
        active=policy(BaseObjectNavPolicy,BamosConfig(enabled=False,mode='baseline'))
        active._object_bayes=BayesianObjectMap(ObjectBayesConfig(mode='bayes_active'))
        active.act({'objectgoal':'chair'},None,None,torch.tensor([[False]]))
        active._object_bayes.observe(observation(100,detected=True),[cloud()])
        h=active._object_bayes.hypotheses[0]
        active._done_initializing=True
        active._pointnav=lambda *a,**k:torch.tensor([[7]])
        action=active.act({'objectgoal':'chair'},None,None,torch.tensor([[True]]))[0].item()
        self.assertEqual(action,7)
        h.status='rejected';h.existence_log_odds=-8
        action=active.act({'objectgoal':'chair'},None,None,torch.tensor([[True]]))[0].item()
        self.assertNotEqual(action,7)
        self.assertEqual(active._object_bayes.decisions[-1]['decision'],'revoked')
        active._reset()
        self.assertEqual(active._object_bayes.hypotheses,[])

class InputValidationTests(unittest.TestCase):
    def test_tiny_image_invalid_instead_of_negative(self):
        from vlfm.bamos.observation_adapter import Status
        obs=make_observation(episode_id='tiny',frame_id=0,rgb=np.zeros((1,1,3)),depth=np.ones((1,1))*.5,
            pose=np.eye(4),fx=1,fy=1,min_depth=0,max_depth=10,category='chair',detected=False,
            confidence=[],boxes=[],masks=[])
        self.assertEqual(obs.status,Status.INVALID_OBSERVATION)

if __name__=='__main__':unittest.main()

class NearRangePipelineTests(unittest.TestCase):
    def test_known_near_positive_updates_without_new_geometry_or_new_hypothesis(self):
        import torch
        from unittest.mock import patch
        from vlfm.mapping.object_point_cloud_map import ObjectPointCloudMap
        from vlfm.policy.base_objectnav_policy import BaseObjectNavPolicy
        from vlfm.vlm.detections import ObjectDetections
        from types import SimpleNamespace
        m=BayesianObjectMap(ObjectBayesConfig(mode='bayes_active'))
        m.observe(observation(0,detected=True),[cloud()])
        h=m.hypotheses[0];before=h.existence_probability;geometry=h.point_cloud.copy()
        p=BaseObjectNavPolicy.__new__(BaseObjectNavPolicy)
        p._object_bayes=m;p._bamos=None;p._target_object='chair';p._num_steps=1;p._use_vqa=False
        p._object_map=ObjectPointCloudMap(0);p._object_map.reset()
        obs=observation(1,2.2,detected=True)
        p._observations_cache={'object_map_rgbd':[(obs.rgb,obs.depth,obs.pose,0,10,40,40)],'bamos_raw_depth':obs.depth}
        p._get_object_detections=lambda rgb:ObjectDetections(torch.tensor([[.4,.4,.6,.6]]),torch.tensor([.99]),['chair'],rgb,fmt='xyxy')
        p._mobile_sam=SimpleNamespace(segment_bbox=lambda *a:np.ones((60,80),np.uint8))
        local=cloud()[:,:3]-obs.pose[:3,3]
        with patch.object(p._object_map,'_extract_object_cloud',return_value=local):
            p._update_object_map(obs.rgb,obs.depth,obs.pose,0,10,40,40)
        self.assertFalse(p._object_map.has_object('chair'))
        self.assertGreater(h.existence_probability,before)
        self.assertEqual(h.positive_observation_count,2)
        np.testing.assert_array_equal(h.point_cloud,geometry)
        self.assertEqual(m.events[-1]['association_result'],'matched_near_geometry_retained')
        empty=BayesianObjectMap(ObjectBayesConfig(mode='bayes_active'))
        empty.observe(obs,[(cloud(),False)])
        self.assertEqual(empty.hypotheses,[])
