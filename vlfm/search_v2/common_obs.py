"""Independent public observation-footprint recorder (evaluation only).

Uses only raw RGB-D depth and poses, never the policy's obstacle/value/search
maps.  Used to compare repeated search across all experiment groups with the
same metric.  Writes compact per-step geometry footprint counts.
"""
import base64
import json
from pathlib import Path

import numpy as np


class CommonObservationTracker:
    def __init__(self, output, size=1000, ppm=20, stride=4):
        self.output = Path(output)
        self.size = int(size)
        self.ppm = float(ppm)
        self.stride = int(stride)
        self.origin = self.size // 2
        self.current_episode = None
        self.seen = np.zeros((self.size, self.size), bool)
        self.prev_xy = None

    def reset_episode(self, episode):
        self.current_episode = episode
        self.seen.fill(False)
        self.prev_xy = None

    def _cells(self, raw_depth, pose, near, far, fx, fy):
        depth = np.asarray(raw_depth)
        if depth.ndim == 3:
            depth = depth[..., 0]
        h, w = depth.shape
        rr = np.arange(self.stride // 2, h, self.stride)
        cc = np.arange(self.stride // 2, w, self.stride)
        rgrid, cgrid = np.meshgrid(rr, cc, indexing="ij")
        raw = depth[rgrid, cgrid]
        ok = np.isfinite(raw) & (raw > 0) & (raw < 1)
        if not ok.any():
            return np.zeros(0, np.int64), float(np.mean(np.isfinite(depth) & (depth > 0) & (depth < 1)))
        raw = raw[ok].astype(np.float64)
        rgrid, cgrid = rgrid[ok], cgrid[ok]
        dep = near + raw * (far - near)
        ok2 = dep <= far
        dep, rgrid, cgrid = dep[ok2], rgrid[ok2], cgrid[ok2]
        if not len(dep):
            return np.zeros(0, np.int64), float(np.mean(np.isfinite(depth) & (depth > 0) & (depth < 1)))
        cx, cy = w // 2, h // 2
        cam_x = dep
        cam_y = -(cgrid - cx) * dep / fx
        cam_z = -(rgrid - cy) * dep / fy
        pose = np.asarray(pose, float)
        world = np.stack((cam_x, cam_y, cam_z), axis=1) @ pose[:3, :3].T + pose[:3, 3]
        # Same BEV indexing convention as BaseMap._xy_to_px, computed independently.
        col = self.size - (np.rint(world[:, 1] * self.ppm).astype(np.int64) + self.origin)
        row = np.rint(world[:, 0] * self.ppm).astype(np.int64) + self.origin
        inside = (col >= 0) & (col < self.size) & (row >= 0) & (row < self.size)
        if not inside.any():
            return np.zeros(0, np.int64), float(np.mean(np.isfinite(depth) & (depth > 0) & (depth < 1)))
        cells = row[inside] * self.size + col[inside]
        return np.unique(cells), float(np.mean(np.isfinite(depth) & (depth > 0) & (depth < 1)))

    def observe(self, episode_id, step, raw_depth, pose, near, far, fx, fy, xy, rgb=None):
        if episode_id != self.current_episode:
            self.reset_episode(episode_id)
        cells, valid_frac = self._cells(raw_depth, pose, float(near), float(far), float(fx), float(fy))
        xy = np.asarray(xy, float)
        pose = np.asarray(pose, float)
        yaw = float(np.arctan2(pose[1, 0], pose[0, 0])) if pose.shape == (4, 4) else 0.0
        if self.prev_xy is None:
            path_inc = 0.0
        else:
            path_inc = float(np.linalg.norm(xy - self.prev_xy))
        self.prev_xy = xy.copy()
        rgb_samples = None
        if rgb is not None:
            sample = np.asarray(rgb)[20::60, 20::80, :3].astype(np.uint8)
            # 8x8 samples per frame for offline RGB replay validation only.
            rgb_samples = base64.b64encode(sample.tobytes()).decode("ascii")
        if len(cells):
            flat_seen = self.seen.reshape(-1)
            already = flat_seen[cells].copy()
            flat_seen[cells] = True
            new_cells = int((~already).sum())
            repeated = int(already.sum())
        else:
            new_cells = repeated = 0
        row = dict(
            episode_id=episode_id, step=int(step),
            pose=[float(xy[0]), float(xy[1]), yaw],
            rgb_samples=rgb_samples,
            new_cells=new_cells, repeated_cells=repeated,
            footprint_cells=int(len(cells)),
            footprint_area_m2=float(len(cells) / (self.ppm ** 2)),
            total_seen_cells=int(self.seen.sum()),
            path_increment_m=path_inc,
            depth_valid_fraction=valid_frac)
        with (self.output / "common_observation.jsonl").open("a") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
        return row
