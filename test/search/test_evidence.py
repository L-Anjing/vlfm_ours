from dataclasses import replace
from pathlib import Path
import io,zipfile,unittest
import numpy as np
from vlfm.mapping.base_map import BaseMap
from vlfm.mapping.value_map import ValueMap
from vlfm.search.evidence import SearchEvidence,Settings
from vlfm.bamos.observation_adapter import make_observation


def observation(frame=0,**kw):
    data=dict(episode_id='e',frame_id=frame,rgb=np.zeros((60,80,3),np.uint8),depth=np.full((60,80),.9),
              pose=np.eye(4),min_depth=.5,max_depth=5.,fx=40,fy=40,category='bed',confidence=[],boxes=[],masks=[])
    data.update(kw)
    return make_observation(**data)


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.grid=BaseMap(size=240)
        self.grid.explored_area=np.ones((240,240),bool)
        self.m=SearchEvidence(self.grid,Settings())

    def test_geometry(self):
        self.m.observe(observation())
        q=self.m.current
        self.assertGreater(q[140,120],q[160,120])
        self.assertGreater(q[160,120],q[160,85])
        self.assertEqual(q[100,120]+q[140,80],0)
        np.testing.assert_array_equal(self.grid._xy_to_px(np.array([[2.,1.]])),[[100,160]])
        self.assertGreater(q[160,100],0)

    def test_wall_and_invalid(self):
        d=np.full((60,80),.9);d[30,40]=.25
        self.m.observe(observation(depth=d))
        self.assertEqual(self.m.current[160,120],0)
        self.assertGreater(self.m.current[140,120],0)
        for i,v in enumerate([0,1,np.nan]):
            d[30,40]=v
            self.m.observe(observation(i+1,depth=d))
            self.assertEqual(self.m.current[140,120],0)

    def test_detector_and_unknown(self):
        self.m.observe(observation(detector_ok=False))
        self.assertFalse(self.m.observed_mask.any())
        self.grid.explored_area[140,120]=False
        self.m.observe(observation(1))
        self.assertFalse(self.m.observed_mask[140,120])
        self.assertTrue(self.m.observed_mask[141,120])
        self.m.observe(observation(2,detected=True))
        self.assertGreater(self.m.current.sum(),0)

    def test_correlation_and_reset(self):
        for kind in ('binary','maximum','accumulated'):
            m=SearchEvidence(self.grid,Settings(evidence=kind))
            m.observe(observation())
            initial=m.search_evidence.copy()
            for i in range(100):m.observe(observation(i))
            np.testing.assert_array_equal(m.search_evidence,initial)
            p=np.eye(4);p[0,3]=.1
            m.observe(observation(101,pose=p))
            self.assertEqual(m.observation_count[160,120],1)
            self.assertAlmostEqual(m.accumulated[160,120],m.current[160,120],places=6)
            p[0,3]=.5
            m.observe(observation(102,pose=p))
            self.assertEqual(m.observation_count[160,120],2)
            self.assertGreater(m.accumulated[160,120],m.best_observation_quality[160,120])
            self.assertTrue(np.all((m.remaining_search>=0)&(m.remaining_search<=1)))
            m.reset()
            self.assertFalse(m.observed_mask.any() or m.views)

    def test_archived_habitat(self):
        root=Path(__file__).resolve().parents[2]
        with zipfile.ZipFile(root/'archives/object_v2.zip') as z:
            names=[n for n in z.namelist() if 'normal/object_v2_active/object_snapshots/' in n]
            self.assertTrue(names)
            grid=BaseMap();grid.explored_area=np.ones(grid._map.shape,bool)
            m=SearchEvidence(grid,Settings())
            vm=ValueMap(value_channels=1)
            before=vm._value_map.copy()
            for i,n in enumerate(names):
                data=np.load(io.BytesIO(z.read(n)))
                fx=320/np.tan(np.deg2rad(79/2))
                m.observe(observation(i,depth=data['depth'],rgb=data['rgb'],pose=data['pose'],fx=fx,fy=fx))
            self.assertTrue(m.observed_mask.any())
            np.testing.assert_array_equal(before,vm._value_map)
            print('Real RGB-D projection only, frames/cells:',len(names),m.observed_mask.sum())
