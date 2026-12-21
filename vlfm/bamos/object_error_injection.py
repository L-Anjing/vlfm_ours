"""Evaluation corruption of existing detector boxes only; never invent geometry.

Source-class labels are written ONLY to an evaluation log. The policy/backend
receive exactly the same relabelled detections in every algorithm mode.
"""
import json
import os
from pathlib import Path
import torch
from vlfm.vlm.detections import ObjectDetections


def candidate(raw, targets, threshold, frame):
    condition = os.environ.get('OBJECT_ERROR_CONDITION', 'normal')
    if condition not in ('normal', 'false_positive', 'false_negative', 'mixed_error', 'persistent_false_positive'):
        raise ValueError('unknown error condition')
    if condition not in ('false_positive', 'mixed_error', 'persistent_false_positive'): return None
    start = int(os.environ.get('OBJECT_FP_START', '12'))
    end = int(os.environ.get('OBJECT_FP_END', '17'))
    if frame < start or (condition != 'persistent_false_positive' and frame >= end): return None
    indices = [i for i,p in enumerate(raw.phrases) if p not in targets and float(raw.logits[i]) >= threshold]
    if not indices: return None
    # Deterministic source selection from already executed detector output.
    i = sorted(indices, key=lambda j:(raw.phrases[j], raw.boxes[j].tolist()))[0]
    return raw.boxes[i:i+1].clone(), raw.logits[i:i+1].clone(), raw.phrases[i]


def append_detection(detections, injected, target, frame, seed=100, miss_rate=0.):
    if injected is None: return detections
    boxes, logits, source = injected
    result = ObjectDetections(torch.cat([detections.boxes.reshape(-1,4),boxes]),
        torch.cat([detections.logits,logits]), detections.phrases+[target], detections.image_source, fmt='xyxy')
    directory = os.environ.get('BAMOS_OUTPUT')
    if directory:
        from .observation_adapter import should_drop
        retained = not should_drop(os.environ.get('BAMOS_EPISODE_KEY', 'unknown'), frame,
                                   detections.num_detections, seed, miss_rate)
        with (Path(directory)/'error_injection_eval.jsonl').open('a') as f:
            f.write(json.dumps(dict(episode_id=os.environ.get('BAMOS_EPISODE_KEY'),frame_id=frame,
                source_detector_class=source,reported_class=target,box=boxes.tolist(),
                condition=os.environ.get('OBJECT_ERROR_CONDITION'),
                retained_after_extra_miss=retained,
                ground_truth_verified=False))+'\n')
    return result
