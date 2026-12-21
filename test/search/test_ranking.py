from types import SimpleNamespace
import numpy as np
import unittest
from test_evidence import observation
from vlfm.mapping.base_map import BaseMap
from vlfm.mapping.value_map import ValueMap
from vlfm.search.ranking import suppressed, predict, rank
from vlfm.search.evidence import Settings, SearchEvidence


class RankingTests(unittest.TestCase):
    def test_support(self):
        vm=ValueMap(value_channels=1,size=240)
        vm._value_map[100:140,100:140]=.15
        before=vm._value_map.copy()
        points=np.array([[0.,0.],[3.,3.]])
        evidence=np.zeros((240,240))
        self.assertTrue(np.allclose(suppressed(vm,points,evidence),vm.sort_waypoints(points,.5)[1]))
        evidence[:,110:123]=1
        self.assertEqual(suppressed(vm,points,evidence).tolist(),[0,-1])
        np.testing.assert_array_equal(vm._value_map,before)

    def test_prediction(self):
        grid=BaseMap(size=240)
        grid.explored_area=np.ones((240,240),bool);grid.explored_area[170:]=False
        grid._navigable_map=grid.explored_area.copy()
        m=SearchEvidence(grid,Settings())
        m.obs=observation()
        def gain():return predict(m,np.array([2.5,0.]),np.zeros(2),m.known(),m.search_evidence)
        p=gain()
        self.assertGreater(p['boundary'],0)
        self.assertGreater(p['gain'],0)
        grid._map[155,:]=1
        self.assertEqual(gain()['boundary'],0)
        self.assertEqual(gain()['gain'],0)
        grid._map.fill(0);m.accumulated.fill(1)
        self.assertEqual(gain()['gain'],0)
        self.assertGreater(gain()['boundary'],0)

    def test_hold(self):
        grid=BaseMap(size=240);vm=ValueMap(value_channels=1,size=240)
        m=SearchEvidence(grid,Settings(scoring='suppress'))
        vm._value_map.fill(.15)
        points=np.array([[1.,0.],[-1.,0.]])
        m.accumulated[120:]=1
        policy=SimpleNamespace(_value_map=vm,_observations_cache={'robot_xy':np.zeros(2)},
            _last_frontier=points[0],_last_value=.15)
        ordered,values,r=rank(policy,points,points,[.15,.15],m)
        self.assertTrue(r['top_changed'])
        self.assertEqual(r['original'],r['proposal'])
        self.assertTrue(all(r['held']))
