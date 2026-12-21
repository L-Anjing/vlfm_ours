import unittest,inspect
import numpy as np
from types import SimpleNamespace
from vlfm.navigation.discrete import *
from vlfm.navigation import discrete as backend
C=Params(.25,30,.18,.88,False,79)
class Planner(unittest.TestCase):
    def setUp(self):
        n=240
        self.m=SimpleNamespace(size=n,pixels_per_meter=20,explored_area=np.ones((n,n),bool),_map=np.zeros((n,n),bool),_navigable_map=np.ones((n,n),bool))
        self.s=np.zeros(3)
    def search(self,x=2.,y=0.,full=False,c=C):
        return plan(self.m,c,self.s,[x,y],full)
    def test_straight(self):self.assertEqual(self.search()['actions'],[1]*7)
    def test_30(self):self.assertEqual(self.search(np.sqrt(3),1.)['actions'],[2]+[1]*7)
    def test_90(self):self.assertEqual(self.search(0,2.)['actions'][:3],[2]*3)
    def test_180(self):self.assertEqual(self.search(-2.)['turn_count'],6)
    def test_real(self):
        self.s[2]=.13
        self.assertEqual(self.search(2*np.cos(.13),2*np.sin(.13))['actions'],[1]*7)
    def test_corridor(self):
        self.m._map[:,[113,127]]=True
        self.assertTrue(self.search()['actions'])
    def test_L(self):
        self.m._map[:146,95]=True
        self.assertGreater(self.search(2,2)['turn_count'],0)
    def test_U(self):
        self.m._map[135,105:136]=1;self.m._map[115:135,[105,135]]=1
        z=self.search()
        self.assertIsNone(z['failure_reason']);self.assertGreater(z['path_length_m'],3)
    def test_narrow(self):
        self.m._map[136]=1;self.m._map[136,118:123]=0
        self.assertEqual(self.search()['failure_reason'],'NO_PATH')
    def test_wall(self):
        self.m._map[150]=True
        self.assertIsNotNone(self.search(full=True)['failure_reason'])
    def test_island(self):
        self.m.explored_area[140:145]=False
        self.assertEqual(self.search()['failure_reason'],'NO_PATH')
    def test_unknown(self):
        self.m.explored_area[140:]=False
        self.assertEqual(self.search()['failure_reason'],'INVALID_GOAL')
    def test_approach(self):
        self.m.explored_area[159:]=False
        self.assertIsNone(self.search(full=True)['failure_reason'])
    def nav(self):
        n=Discrete(C,True);n.begin(self.m,self.s,12);self.assertEqual(n.command(self.m,self.s,[2,0]),1)
        self.s[0]+=.25;n.begin(self.m,self.s,13);return n
    def test_drift(self):
        n=self.nav();n.command(self.m,self.s,[2,.08]);self.assertEqual(n.calls,1)
    def test_keep(self):
        n=self.nav();n.command(self.m,self.s,[2,0]);self.assertEqual(n.calls,1)
    def test_replan(self):
        n=self.nav();self.m._map[140,120]=True;n.begin(self.m,self.s,13)
        n.command(self.m,self.s,[2,0]);self.assertEqual(n.replans,1)
    def test_segment(self):
        x=self.m.explored_area;x[122,120]=False
        self.assertFalse(segment(x,self.s,[.25,0]))
    def test_corner(self):
        x=self.m.explored_area;x[121,120]=False
        self.assertFalse(segment(x,self.s,[.25,-.25]))
    def test_continuous(self):
        self.s[2]=np.pi/6;z=self.search(4.33,2.5)
        np.testing.assert_allclose(z['predicted'][-1][:2],np.array([np.sqrt(3),1])*len(z['actions'])/8)
    def test_right(self):self.assertAlmostEqual(advance(self.s,3,C)[2],-np.pi/6)
    def test_stall(self):
        n=Discrete(C,True);n.anchor=np.array([2,0]);n.start=0
        for t in range(15):n.begin(self.m,self.s,t)
        self.assertIsNone(n.command(self.m,self.s,[2,0]))
    def test_complete(self):
        n=self.nav();n.gain=1;self.assertIsNone(n.command(self.m,self.s,[2.3,0]))
    def test_reset(self):
        n=self.nav();n.reset();self.assertFalse(n.history or n.bans or n.plan)
    def test_gt(self):self.assertNotIn('pathfinder',inspect.getsource(backend).lower())
    def test_no_fallback(self):self.assertNotIn('pointnav',inspect.getsource(backend).lower())
    def test_determinism(self):self.assertEqual(self.search(2,3)['actions'],self.search(2,3)['actions'])
    def test_limit(self):
        import dataclasses
        self.assertEqual(self.search(c=dataclasses.replace(C,limit=1))['failure_reason'],'EXPANSION_LIMIT')
    def test_start(self):
        self.m._map[120,120]=True
        self.assertEqual(self.search()['failure_reason'],'INVALID_START')
    def test_ban(self):
        n=self.nav();f=np.array([2.,0]);n.finish(self.m,f,'test')
        self.assertFalse(len(n.allowed([f])));n.begin(self.m,self.s,100);self.assertTrue(len(n.allowed([f])))

class Resolver(unittest.TestCase):
    def setUp(self):
        self.m=SimpleNamespace(size=150,pixels_per_meter=20,explored_area=np.ones((150,150),bool),_map=np.zeros((150,150),bool),_navigable_map=np.ones((150,150),bool))
        self.p=ObjectApproach(C,True)
        self.s=np.zeros(3);self.f=np.array([2.,0]);self.cloud=np.array([[2.,0,.77]])
    def call(self):return self.p.navigate(self.m,self.s,self.f,self.cloud,.9,0)
    def test_occupied_center(self):
        self.m._map[115,75]=1
        self.assertEqual(self.call()[0],1)
        d=np.linalg.norm(self.p.plan['predicted'][-1][:2]-self.f)
        self.assertGreater(d,.18);self.assertLess(d,.9)
    def test_no_through_wall(self):
        self.m._map[105]=1
        self.assertEqual(self.call(),(0,'NO_VISIBLE_APPROACH'))
    def test_stop(self):
        self.s[0]=1.2;self.assertEqual(self.call(),(0,'mission_stop'))
    def test_missing_support(self):
        self.cloud[:,1]=1;self.assertEqual(self.call(),(0,'NO_LOCAL_CLOUD'))
