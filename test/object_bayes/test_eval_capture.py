from pathlib import Path
from types import SimpleNamespace
import tempfile
import json
import unittest
import numpy as np
from vlfm.bamos.object_eval_capture import DetectionEvaluationCapture

class CaptureTests(unittest.TestCase):
 def test_read_only_sampling_and_repeat_safe(self):
  with tempfile.TemporaryDirectory() as directory:
   c=DetectionEvaluationCapture(directory)
   rgb=np.full((20,20,3),127,np.uint8);mask=np.ones((20,20),np.uint8)
   cloud=np.c_[np.ones(200)*3,np.zeros(200),np.ones(200),np.ones(200)]
   saved=cloud.copy();rng=np.random.get_state()
   c.begin('episode',0,(rgb,np.full((20,20),.5),np.eye(4),0,10,10,10),'chair')
   c.mask(rgb,[0,0,20,20],mask);c.cloud(cloud)
   p=SimpleNamespace(_object_bayes=None,_objectnav_mode='navigate',_target_object='chair',
      _object_map=SimpleNamespace(has_object=lambda c:True,get_target_cloud=lambda c:cloud.copy()))
   c.finish(p,np.array([3.,0.]),.1)
   c.finish(p,np.array([3.,0.]),.1)
   np.testing.assert_array_equal(cloud,saved);np.testing.assert_array_equal(rgb,127)
   np.testing.assert_array_equal(np.random.get_state()[1],rng[1]);self.assertEqual(np.random.get_state()[2:],rng[2:])
   rows=[json.loads(l) for l in (Path(directory)/'detection_reports_eval.jsonl').open()]
   self.assertEqual(len(rows),2);self.assertEqual(len(rows[0]['detections'][0]['mask_pixels']),96)
