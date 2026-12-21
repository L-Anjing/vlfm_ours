import unittest
import numpy as np
from analyze import auc,meaningful,boot
from masks import effect,mask_control
class Diagnostics(unittest.TestCase):
    def test_visibility(self):
        case=dict(pix=400,distance=4,angle=30,valid=.5)
        self.assertTrue(meaningful(case))
        self.assertFalse(meaningful(case,2))
        self.assertFalse(meaningful(dict(case,valid=.49)))
    def test_masks(self):
        mask=np.zeros((480,640),bool);mask[20:45,30:60]=True
        m=mask_control(mask,mask,np.random.default_rng(2))
        self.assertFalse((m&mask).any())
        self.assertEqual(mask.sum(),m.sum())
    def test_fusion(self):
        a=np.array([[.1,0],[.2,.5],[.3,1.]])
        np.testing.assert_allclose(effect([a],-.1),[.15])
        self.assertEqual(effect([np.zeros((5,2))],0),[-1])
    def test_ranking(self):
        self.assertEqual(auc([0,1,0,1],[1,1,1,1]),.5)
        self.assertEqual(auc([0,1,0,1],[0,1,0,1]),1)
        self.assertIsNone(auc([1,1],[0,1]))
    def test_cluster(self):
        self.assertEqual(boot(['x','x'],[0,1]),(None,None))
if __name__=='__main__':unittest.main()
