"""Opt-in real observation accumulators for the Uniform ExpectedArea planner."""
import hashlib
import math
import random
import time
from functools import lru_cache
from pathlib import Path
import numpy as np
from vlfm.utils.geometry_utils import get_point_cloud, transform_points

MAX_PRODUCT = "expected_area_max_multiplicative_full"
CUMULATIVE = "expected_area_cumulative_multiplicative"
SESM = "expected_area_sesm_memory"
NO_DECAY = "expected_area_residual_no_distance_decay"
CONTROLS = (MAX_PRODUCT, CUMULATIVE, SESM, NO_DECAY)
WEIGHTS = Path("weights/mobile_sam/mobile_sam.pt")


def confidence(distance, theta, fov=math.radians(79)):
    return np.exp(-.5 * distance) * np.cos(np.pi * np.abs(theta) / fov)**2


def accumulate(old, q):
    return old + (1. - old) * q


def spatial_update(s, n, gamma, conf):
    freq = .2 * np.log1p(1. / (1. + n))
    seg = .5 * gamma * conf * s
    return np.minimum(5., s + seg + freq), n + 1, freq, seg


@lru_cache(maxsize=1)
def generator():
    import torch
    from mobile_sam import SamAutomaticMaskGenerator, sam_model_registry
    model = sam_model_registry["vit_t"](checkpoint=str(WEIGHTS))
    return SamAutomaticMaskGenerator(model.to("cuda").eval())


def automatic(rgb):
    # Isolate model construction and inference from registration subsampling and PointNav.
    import torch
    py, npstate = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(), torch.inference_mode():
            masks = generator().generate(np.ascontiguousarray(rgb).copy())
    finally:
        random.setstate(py)
        np.random.set_state(npstate)
    return masks


def project(masks, depth, tf, near, far, fx, fy, size, ppm, origin):
    # Per-pixel maximum followed by per-cell maximum is the max over all masks covering the cell.
    depth = np.asarray(depth).squeeze()
    pixels = np.zeros(depth.shape, np.float32)
    for entry in masks:
        mask = np.asarray(entry["segmentation"], bool)
        assert mask.shape == depth.shape
        count = np.count_nonzero(mask)
        assert count == entry["area"]
        np.maximum(pixels, count / depth.size, out=pixels, where=mask)
    valid = (pixels > 0) & np.isfinite(depth) & (depth > 0) & (depth < 1)
    xyz = get_point_cloud(depth * (far - near) + near, valid, fx, fy)
    world = transform_points(tf, xyz)
    rc = np.rint(world[:, :2] * [ppm, -ppm] + origin).astype(int)
    ok = ((rc >= 0) & (rc < size)).all(axis=1)
    gamma = np.zeros((size, size), np.float32)
    np.maximum.at(gamma, tuple(rc[ok].T), pixels[valid][ok])
    return gamma


class Representation:
    def __init__(self, arm, size):
        assert arm in CONTROLS
        self.arm = arm
        self.mode = "positive" if arm == NO_DECAY else "multiplicative"
        self.size = size
        self.reset()

    def reset(self):
        shape = (self.size, self.size)
        self.used = np.zeros(shape, np.float64) if self.arm in (CUMULATIVE, SESM) else None
        if self.arm == SESM:
            self.n = np.zeros(shape, np.int32)
            self.s = np.ones(shape)
        self.frame = None
        self.step = -1
        self.log = {}

    def history(self, maximum):
        return maximum if self.used is None else self.used

    def observe(self, spatial, step):
        assert self.step + 1 == step and spatial.size == self.size
        self.step = step
        i, j, q, forward, lateral = spatial.visible
        self.log = dict(step=step, visible=len(q))
        if self.arm == CUMULATIVE:
            self.used[i,j] = accumulate(self.used[i,j], q.astype(float))
            assert np.all(self.used[i,j] + 1e-12 >= spatial.b_sp[i,j])
        if self.arm != SESM:
            return
        rgb, depth, tf, near, far, fx, fy = self.frame
        assert rgb.shape[:2] == depth.shape[:2] and rgb.shape[2] == 3
        self.frame = None
        start = time.perf_counter()
        masks = automatic(rgb)
        seconds = time.perf_counter() - start
        gamma = project(masks, depth, tf, near, far, fx, fy, self.size, spatial.ppm, spatial.origin)
        g = gamma[i,j]
        conf = confidence(np.hypot(forward,lateral), np.arctan2(lateral,forward))
        s, n, freq, seg = spatial_update(self.s[i,j], self.n[i,j], g, conf)
        self.s[i,j], self.n[i,j] = s,n
        self.used[i,j] = (s-1.) / 4.
        self.log.update(masks=len(masks), projected=int(np.count_nonzero(gamma)), supported=int(np.count_nonzero(g)),
                        histogram=np.histogram(g,bins=np.linspace(0,1,101))[0].tolist(),
                        gamma_sum=float(g.sum(dtype=float)), frequency=float(freq.sum()), segmentation=float(seg.sum()),
                        clipped=int((s==5).sum()), seconds=seconds, frame_sha256=hashlib.sha256(rgb.tobytes()).hexdigest())
