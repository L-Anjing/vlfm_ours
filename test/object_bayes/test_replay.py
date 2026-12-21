import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
import cv2
import numpy as np
from vlfm.bamos.object_replay import frame

class ReplayTests(unittest.TestCase):
 def test_read_only_frame_and_mp4_roundtrip(self):
  class Map:
   size=100
   _map=np.zeros((100,100),bool)
   explored_area=np.ones((100,100),bool)
   def _xy_to_px(self,xy):return (np.asarray(xy)*2+50).astype(int)
  rgb=np.full((480,640,3),128,np.uint8)
  p=SimpleNamespace(_obstacle_map=Map(),_value_map=SimpleNamespace(_value_map=np.ones((100,100,1))),
                    _last_goal=np.zeros(2),_objectnav_mode='explore',_object_bayes=None)
  rng=np.random.get_state();picture=frame(p,rgb,[np.zeros(2),np.ones(2)],0)
  self.assertEqual(picture.shape,(720,1280,3));np.testing.assert_array_equal(rgb,128)
  np.testing.assert_array_equal(np.random.get_state()[1],rng[1]);self.assertEqual(np.random.get_state()[2:],rng[2:])
  with tempfile.TemporaryDirectory() as d:
   path=Path(d)/'replay.mp4'
   writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),10,(1280,720))
   self.assertTrue(writer.isOpened())
   writer.write(picture);writer.write(picture);writer.release()
   reader=cv2.VideoCapture(str(path));self.assertEqual(int(reader.get(cv2.CAP_PROP_FRAME_COUNT)),2)
   ok,_=reader.read();reader.release();self.assertTrue(ok)
