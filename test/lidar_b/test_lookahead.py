import unittest,types
import numpy as np
from vlfm.lidar_b.lookahead import *
from vlfm.lidar_b.online import retry,alternatives,no_frontier
from vlfm.search_v2.controller import SearchV2Controller as Ctrl
from vlfm.mapping.base_map import BaseMap
from vlfm.search_v2.surface_evidence import SurfaceSearchEvidence
from vlfm.search_v2.config import SearchV2Config

def feat(g,acc=0.,sup=1.):
    return dict(gain=g,local=g,support=sup,local_support=sup,eligible=True,cam=dict(eligible=True,acc=acc),binary=1.,acc=acc,xy=[0,0])
def decide(g,v,a,b):
    return rank(g,v,[a,b],[2,1])['choice']
class Ranking(unittest.TestCase):
    def test_near(self):self.assertEqual(decide('D',[.3,.295],feat(0),feat(2)),1)
    def test_far(self):self.assertEqual(decide('D',[.3,.25],feat(0),feat(20)),0)
    def test_bounded(self):self.assertTrue(0<=bonus(1e7)<C.epsilon)
    def test_invalid(self):self.assertEqual(decide('E',[.3,.299],feat(None),feat(20)),0)
    def test_sentinel(self):self.assertEqual(decide('E',[-1,-1],feat(0),feat(10)),0)
    def test_fallback(self):self.assertEqual(decide('I',[.9,.1],feat(None),feat(None)),1)
    def test_comp(self):self.assertEqual(decide('D',[.3,.298],feat(0,sup=.25),feat(10)),0)
    def test_binary(self):
        a,b=feat(1,.4),feat(1,.9)
        b['eligible']=False
        self.assertEqual(decide('G',[.31,.30],a,b),1)
        self.assertEqual(decide('H',[.31,.30],a,b),0)
    def test_memory_only(self):
        self.assertEqual(decide('F',[.31,.3],feat(None,.94),feat(0)),1)
    def test_entrance(self):
        a=feat(1,.95);a['eligible']=False
        self.assertEqual(decide('H',[.31,.30],a,feat(1)),0)
    def test_raw(self):
        x=np.array([.1,.098]);y=x.copy();rank('H',x,[feat(1),feat(3)],[1,2]);np.testing.assert_equal(x,y)
    def test_hold(self):
        p=types.SimpleNamespace(_last_frontier=[1,1],_last_value=.30)
        self.assertEqual(Ctrl._hold_index(p,np.array([[3,1],[1,1]]),[.8,.295],[0,0]),1)
    def test_local_stop(self):
        pts=np.array([[1,2],[1,2.1],[3,1]])
        a,h=retry(lambda *a,**kw:np.array(2),pts,0,[0,1,2],min)
        self.assertEqual(h,[0,2]);self.assertEqual(a,2)
    def test_bounded_retry(self):
        a,h=retry(lambda *a,**kw:np.array(0),np.array([[i,0] for i in range(10)]),0,list(range(10)),min)
        self.assertIsNone(a);self.assertEqual(len(h),3)
    def test_transit(self):
        p=np.array([[1,2]]);self.assertFalse(alternatives(p,p));self.assertEqual(alternatives(p,[]),[0])
    def test_edge(self):
        self.assertEqual(no_frontier(BaseMap(),np.array([25.,0]),np.array([.4]),4),'map_edge')
class Maps(unittest.TestCase):
    def setUp(self):
        self.c=Plane();self.l=Plane()
        self.s=SurfaceSearchEvidence(BaseMap(),SearchV2Config())
        self.f=np.zeros(2)
        self.c.state.reshape(2048,2048)[960:1025,950:1100]=1
    def test_normal(self):
        x,d,q=direction(self.c,self.f,np.array([0,3]))
        self.assertGreater(d[0],.99)
    def test_independent(self):
        state=self.c.state.copy()
        self.l.add([0,0,.65],[[1,2,.65]],[1],0)
        self.assertFalse(self.s.eacc.any());np.testing.assert_equal(state,self.c.state)
    def test_wall(self):
        x=self.l.state.reshape(2048,2048);x[:]=1;x[1026,:]=2
        r=local(self.l,self.c,self.f,self.f,[1,0]);self.assertLess(r['local'],.31);self.assertGreater(r['forward'],10)
    def test_unseen(self):
        z=candidate(self.c,self.l,self.s,self.f,self.f)
        self.assertIsNone(z['gain']);self.assertFalse(z['valid'])
    def test_closed(self):
        self.l.add([0,0,.65],[[.05,0,.65],[0,.05,.65],[0,-.05,.65]],[1,1,1],0)
        z=candidate(self.c,self.l,self.s,self.f,self.f)
        self.assertTrue(z['valid']);self.assertEqual(z['gain'],0)
    def test_coords(self):
        p=np.array([1024*2048+1024,1044*2048+1004])
        np.testing.assert_allclose(center(p),[[0,0],[1,1]]);np.testing.assert_equal(projected(p)[0],[500500,520480])
    def test_observed(self):
        p=np.array([1044*2048+1024]);k=520500+3000000
        self.s.observed_flat[k]=True;self.s.eacc[k]=.4
        v=memory(p,self.f,[1,0],self.s)
        self.assertGreater(v['remaining_acc'],v['remaining_binary'])
        self.s.eacc[k]=1
        self.assertEqual(memory(p,self.f,[1,0],self.s)['remaining_acc'],0)
    def test_reset(self):
        self.c.reset();self.assertFalse(self.c.state.any())
    def test_shadow(self):
        r=np.random.get_state()
        pts=np.array([[0,0],[1,1]]);prev=pts.copy()
        candidate(self.c,self.l,self.s,pts[0],self.f)
        np.testing.assert_equal(np.random.get_state()[1],r[1]);np.testing.assert_equal(pts,prev)
