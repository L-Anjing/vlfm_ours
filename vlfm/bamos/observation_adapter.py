from dataclasses import dataclass
from enum import Enum
import hashlib
import numpy as np


class Status(str, Enum):
    VALID_DETECTION = 'VALID_DETECTION'
    VALID_NO_DETECTION = 'VALID_NO_DETECTION'
    INVALID_OBSERVATION = 'INVALID_OBSERVATION'


@dataclass
class Observation:
    episode_id: str
    frame_id: int
    rgb: np.ndarray
    depth: np.ndarray
    pose: np.ndarray
    fx: float
    fy: float
    min_depth: float
    max_depth: float
    category: str
    status: Status
    confidence: list
    boxes: list
    masks: list
    reason: str = ''

    @property
    def valid_depth(self):
        return np.isfinite(self.depth) & (self.depth > 0) & (self.depth < 1)

    @property
    def yaw(self):
        return float(np.arctan2(self.pose[1, 0], self.pose[0, 0]))

    def centroids(self):
        result = []
        for mask in self.masks:
            v, u = np.where((mask > 0) & self.valid_depth)
            if len(u) < 3: continue
            d = self.depth[v, u] * (self.max_depth - self.min_depth) + self.min_depth
            cloud = np.stack(
                (d, -(u - self.depth.shape[1] // 2) * d / self.fx, -(v - self.depth.shape[0] // 2) * d / self.fy),
                axis=1)
            world = cloud @ self.pose[:3, :3].T + self.pose[:3, 3]
            result.append(world.mean(axis=0))
        return result


def make_observation(*, detector_ok=True, detected=False, **kwargs):
    obs = Observation(status=Status.VALID_DETECTION if detected else Status.VALID_NO_DETECTION, **kwargs)
    if not detector_ok or obs.rgb.ndim != 3 or obs.rgb.shape[2] != 3 or obs.depth.ndim != 2 or min(obs.depth.shape) < 3 or obs.rgb.shape[:2] != obs.depth.shape or not np.isfinite(
            obs.rgb).all() or not obs.valid_depth.any() or obs.pose.shape != (4, 4) or not np.isfinite(
                obs.pose).all() or not np.isfinite([
                    obs.fx, obs.fy, obs.min_depth, obs.max_depth
                ]).all() or obs.fx <= 0 or obs.fy <= 0 or obs.max_depth <= obs.min_depth:
        obs.status = Status.INVALID_OBSERVATION
        obs.reason = 'detector_or_rgbd_or_geometry_invalid'
    return obs


class ObservationDeduplicator:

    def __init__(self, distance=0.25, angle=np.pi / 12, enabled=True):
        self.distance, self.angle, self.enabled = distance, angle, enabled
        self.frames = set()
        self.poses = []

    def accept(self, obs):
        key = (obs.episode_id, obs.frame_id)
        if key in self.frames: return False, 'duplicate_frame'
        self.frames.add(key)
        if obs.status == Status.INVALID_OBSERVATION: return False, obs.reason or 'invalid_observation'
        if self.enabled:
            for xy, yaw in self.poses:
                dyaw = abs(np.arctan2(np.sin(obs.yaw - yaw), np.cos(obs.yaw - yaw)))
                if np.linalg.norm(obs.pose[:2, 3] - xy) < self.distance and dyaw < self.angle:
                    return False, 'correlated_pose'
        self.poses.append((obs.pose[:2, 3].copy(), obs.yaw))
        return True, 'new_view'


def should_drop(episode_id, frame_id, index, seed, rate):
    """Stateless corruption shared across variants; never consumes policy RNG."""
    if not 0 <= rate <= 1: raise ValueError('miss injection rate')
    key = f'{seed}|{episode_id}|{frame_id}|{index}'.encode()
    value = int.from_bytes(hashlib.sha256(key).digest()[:8], 'big') / 2**64
    return value < rate
