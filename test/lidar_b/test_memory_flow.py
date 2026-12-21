"""An entirely observed wall should pass through the complete revisit gate."""
import unittest
import numpy as np
from vlfm.lidar_b.lookahead import Plane,inspect,rank,projected,tf
from vlfm.mapping.base_map import BaseMap
from vlfm.search_v2.surface_evidence import SurfaceSearchEvidence
from vlfm.search_v2.config import SearchV2Config

class MemoryFlow(unittest.TestCase):
    def test_wall_revisit_then_new_opening(self):
        c,l=Plane(),Plane()
        s=SurfaceSearchEvidence(BaseMap(),SearchV2Config())
        pts=np.column_stack([np.full(1001,2.),np.linspace(-2,2,1001),np.full(1001,.65)])
        for m in (c,l):
            m.add([0.,0.,.65],pts,np.ones(len(pts)),0)
        ids,ok=projected(c.cast(tf(),2).bev)
        k=ids[ok]+3000000
        s.observed_flat[k]=True
        site=np.array([0.,0.]);d=np.array([1.,0.])
        prior=[np.r_[site,d]]
        def choice(E,group,history):
            s.eacc[k]=E
            w=inspect(l,c,s,site,d,history,True)
            features=[w,dict(w,eligible=False)]
            return rank(group,[.30,.295],features,[1.,2.])
        self.assertEqual(choice(.9,'H',prior)['choice'],1)
        self.assertEqual(choice(.9,'H',[])['choice'],0)
        self.assertEqual(choice(.25,'H',prior)['choice'],0)
        self.assertEqual(choice(.25,'G',prior)['choice'],1)
        c.reset()
        self.assertEqual(choice(.9,'H',prior)['choice'],0)
