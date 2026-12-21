import os
import unittest
from unittest.mock import patch
import numpy as np
import torch
from vlfm.vlm.detections import ObjectDetections
from vlfm.bamos.object_error_injection import candidate,append_detection

class InjectionTests(unittest.TestCase):
 def test_only_existing_nontarget_box_in_window(self):
  raw=ObjectDetections(torch.tensor([[.1,.2,.5,.8],[.4,.2,.6,.8]]),torch.tensor([.99,.98]),['chair','bed'],np.zeros((10,10,3)),fmt='xyxy')
  with patch.dict(os.environ,{'OBJECT_ERROR_CONDITION':'false_positive','OBJECT_FP_START':'12','OBJECT_FP_END':'17'}):
   self.assertIsNone(candidate(raw,['bed'],.8,11))
   item=candidate(raw,['bed'],.8,12)
   np.testing.assert_array_equal(item[0],raw.boxes[0:1])
   self.assertEqual(item[2],'chair')
   self.assertIsNone(candidate(raw,['bed'],.8,17))
   with patch.dict(os.environ,{},clear=True):
    result=append_detection(raw,item,'bed',12)
   np.testing.assert_array_equal(result.boxes[-1],raw.boxes[0])
   self.assertEqual(result.phrases[-1],'bed')
   self.assertEqual(raw.phrases,['chair','bed'])
 def test_normal_never_injects(self):
  with patch.dict(os.environ,{'OBJECT_ERROR_CONDITION':'normal'}):
   self.assertIsNone(candidate(None,['bed'],.8,12))
