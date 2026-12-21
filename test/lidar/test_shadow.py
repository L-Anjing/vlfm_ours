import unittest
from vlfm.lidar.geometry import *
from vlfm.lidar.prediction import *
from vlfm.mapping.base_map import BaseMap
from vlfm.search_v2.surface_evidence import SurfaceSearchEvidence
from vlfm.search_v2.config import SearchV2Config

class GeometricChecks(unittest.TestCase):
    def setUp(self):
        self.s=Sensor();self.c=Grid();self.l=Grid();self.p=tf()
    def test_axes(self):
        np.testing.assert_allclose(H@np.eye(3)[:,0],[0,0,-1])
        np.testing.assert_allclose(tf(yaw=np.pi/2)[:3,0],[0,1,0],atol=1e-9)
    def test_fov(self):
        f,v,u,d,r=self.s.pattern(1)
        self.assertEqual(set(f),set(range(5)))
        a=np.sort(np.arctan2(d[:,1],d[:,0]))
        self.assertLess(np.diff(np.r_[a,a[0]+2*np.pi]).max(),np.deg2rad(1))
        self.assertEqual(len(np.unique((f*384+v)*384+u)),len(f))
    def test_elevation(self):
        el=np.rad2deg(np.arcsin(self.s.pattern(2)[3][:,2]))
        self.assertTrue(-7<=el.min()<-6.9 and 51.9<el.max()<=52)
    def test_radial(self):
        f,v,u,d,k=self.s.pattern(0)
        r=self.s.measure(np.ones((5,384,384)),0)
        np.testing.assert_allclose(r,k,rtol=1e-6)
        np.testing.assert_allclose((r[:,None]*d*self.s.rot[f,:,0]).sum(1),1,rtol=1e-6)
    def test_blind(self):
        for z in (np.nan,0,.01,41):
            self.assertTrue(np.isnan(self.s.measure(np.full((5,384,384),z),1)).all())
    def test_range_cut(self):
        r=np.full(len(self.s.pattern(0)[0]),30)
        o,p,h=self.s.rays(r,0,self.p)
        self.assertFalse(h.any());np.testing.assert_allclose(np.linalg.norm(p-o,axis=1),20)
    def test_independent(self):
        np.random.seed(11);state=np.random.get_state()
        Sensor(Config(noise=.01)).measure(np.ones((5,384,384)),0)
        np.testing.assert_equal(np.random.get_state(),state)
    def test_extrinsic(self):
        b=tf(1.,2.,0.,np.pi/3)
        r=np.ones(len(self.s.pattern(0)[0]))
        p=self.s.points(r,0,'lidar')
        np.testing.assert_allclose(transform(b@self.s.extrinsic,p),self.s.points(r,0,'episodic',b))
        self.assertEqual((b@T_CAMERA)[2,3],.88)
        self.assertAlmostEqual(VFOV,63.453,places=3)
    def test_filter(self):
        _,ends,v=self.l.update([0,0,.65],[[1.,0.,0.],[2.,0.,2.],[3.,0.,.6]],[1,1,1],1)
        np.testing.assert_equal(ends>=0,[False,False,True])
        self.assertEqual(len(set(v)),3)
    def test_occlusion(self):
        self.l.update([0,0,.65],[[2,0,.65]],[1],0)
        a=flat2(np.array([[1,0],[2,0],[2.2,0]]))
        c,t=self.l.cells(a,2)
        np.testing.assert_equal(c[:,0],[0,1,0])
        np.testing.assert_equal(t,[0,0,-1])
        self.assertNotIn(a[-1],self.l.cast(self.p,2).bev)
    def test_reset(self):
        v=self.l.update([0,0,.65],[[1,1,.65]],[True],1)[2]
        self.l.reset()
        self.assertFalse(self.l.cells(v,3)[0].any())
    def test_height(self):
        _,_,v=self.l.update([0,0,.65],[[1,1,.15],[1,1,1.5]],[1,1],1)
        self.assertEqual(len(set(v)),2)
        self.assertEqual(len(set(flat2(center(v)))),1)
    def test_bounds(self):
        self.l.update([51,0,.65],[[60,0,.65]],[1],1)
        with self.assertRaises(ValueError):self.l.cells(np.array([-1]),3)
        with self.assertRaises(ValueError):self.l.update([0,0,.65],[[np.inf,0,0]],[True],1)
    def test_no_camera_write(self):
        e=SurfaceSearchEvidence(BaseMap(),SearchV2Config())
        v=self.l.update([0,0,.65],[[1,0,.65]],[1],0)[2]
        self.assertFalse(e.eacc.any())
        self.assertFalse(self.c.cells(v,3)[0].any())
    def test_pure_queries(self):
        _,_,v=self.l.update([0,0,.88],[[1,0,.88]],[1],1)
        before=self.l.cells(v,3)[0]
        for k in METHODS:forecast(self.c,self.l,self.p,k)
        np.testing.assert_equal(self.l.cells(v,3)[0],before)
    def test_unknown_gap(self):
        self.l.update([1,0,.88],[[2,0,.88]],[1],1)
        for dim in [2,3]:
            a=self.l.cast(self.p,dim)
            self.assertEqual(a.support,0)
            self.assertEqual(len(a.bev),0)
    def test_future_isolation(self):
        before=forecast(self.c,self.l,self.p,'D')
        self.l.observe(np.ones((120,160)),self.p,5)
        self.assertFalse(len(before.surf))
        self.assertTrue(len(forecast(self.c,self.l,self.p,'D').surf))
    def test_repeated(self):
        v,_=self.l.observe(np.full((120,160),2.),self.p,0)
        ev=np.zeros(8000000,'f')
        a=combine([v],[self.p],ev,0,3)
        b=combine([v,v],[self.p,self.p],ev,0,3)
        self.assertAlmostEqual(a.score,b.score)
        np.testing.assert_equal(a.surface,b.surface)
    def test_rotation(self):
        left=action_poses(self.p)[1]
        a,_=self.l.observe(np.full((120,160),2.),self.p,0)
        b,_=self.l.observe(np.full((120,160),2.),left,1)
        self.assertGreater(len(np.setdiff1d(b.bev,a.bev)),0)
    def test_dual_source(self):
        self.c.observe(np.ones((120,160)),self.p,1)
        self.assertEqual(len(forecast(self.c,self.l,self.p,'D').surf),0)
        self.assertGreater(len(forecast(self.c,self.l,self.p,'E').surf),0)
if __name__=='__main__':unittest.main()
