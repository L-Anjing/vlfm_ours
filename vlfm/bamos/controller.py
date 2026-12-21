"""Shadow belief observer. No action, detector, or navigation network calls."""
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
from .config import BamosConfig
from .detection_model import negative_likelihood, positive_likelihood
from .observation_adapter import ObservationDeduplicator, Status
from .target_belief import TargetBelief
from .visibility import actual_visibility


class BamosController:

    def __init__(self, config=None, obstacle_map=None):
        self.config = config or BamosConfig.from_env()
        self.map = obstacle_map
        extent = obstacle_map.size / obstacle_map.pixels_per_meter / 2 if obstacle_map is not None else 25.
        self.belief = TargetBelief(self.config.belief_resolution, extent, self.config.prior_sigma)
        self.reset()

    def reset(self):
        self.belief.reset()
        self.dedup = ObservationDeduplicator(self.config.dedup_distance, self.config.dedup_angle,
                                             self.config.observation_deduplication)
        self.visibility = np.zeros(len(self.belief.xy), bool)
        self.trajectory = []
        self.events = []
        self.last_rank = None
        self.counts = {'valid': 0, 'invalid': 0, 'repeated': 0, 'updates': 0}
        self.episode_id = 'unassigned'
        self.ranking_count = 0
        self.selection_changes = 0
        self.ig_values = []
        self.decision_latencies = []

    def _write(self, filename, record):
        destination = os.environ.get('BAMOS_OUTPUT')
        if destination:
            p = Path(destination)
            p.mkdir(parents=True, exist_ok=True)
            with (p / filename).open('a') as f:
                f.write(json.dumps(record, allow_nan=False) + '\n')

    def observe(self, obs):
        start = time.perf_counter()
        self.episode_id = obs.episode_id
        accepted, reason = self.dedup.accept(obs)
        visible = np.zeros(len(self.belief.xy), bool)
        if obs.status != Status.INVALID_OBSERVATION:
            self.counts['valid'] += 1
            visible = actual_visibility(self.belief.xy, obs, self.config.target_height)
        else:
            self.counts['invalid'] += 1
        self.visibility = visible
        if reason in ('duplicate_frame', 'correlated_pose'): self.counts['repeated'] += 1
        result = {'updated': False, 'reason': reason}
        centroids = obs.centroids() if obs.status == Status.VALID_DETECTION else []
        if accepted:
            visibility = np.r_[visible, 0.]
            if obs.status == Status.VALID_NO_DETECTION:
                likelihood = negative_likelihood(visibility, self.config.detection_probability,
                                                 self.config.false_positive_probability)
                result = self.belief.update(likelihood)
            elif centroids:
                likelihood = positive_likelihood(self.belief.xy, centroids, visibility,
                                                 (self.belief.bounds[1] - self.belief.bounds[0])**2 *
                                                 self.belief.resolution**2, self.config.positive_sigma,
                                                 self.config.detection_probability,
                                                 self.config.false_positive_probability)
                result = self.belief.update(likelihood)
                result['spatial_model'] = 'simplified_2d_gaussian_mixture'
            else:
                result = {'updated': False, 'reason': 'positive_without_valid_mask_centroid'}
        self.counts['updates'] += int(result['updated'])
        self.trajectory.append(obs.pose[:2, 3].copy())
        record = {
            'episode_id': obs.episode_id,
            'frame_id': obs.frame_id,
            'category': obs.category,
            'status': obs.status.value,
            'acceptance_reason': reason,
            **result, 'camera_pose': obs.pose.tolist(),
            'intrinsics': {
                'fx': obs.fx,
                'fy': obs.fy,
                'width': obs.depth.shape[1] if obs.depth.ndim > 1 else 0,
                'height': obs.depth.shape[0] if obs.depth.ndim else 0
            },
            'confidence': obs.confidence,
            'boxes': obs.boxes,
            'mask_areas': [int(m.sum()) for m in obs.masks],
            'centroids': [c.tolist() for c in centroids],
            'valid_depth_pixels': int(obs.valid_depth.sum()),
            'visible_cells': int(visible.sum()),
            'exterior_mass': self.belief.unknown_mass,
            'normalization': float(self.belief.probabilities.sum()),
            'latency_s': time.perf_counter() - start
        }
        self.events.append(record)
        self._write('observations.jsonl', record)
        if obs.status != Status.INVALID_OBSERVATION and (obs.frame_id % self.config.snapshot_interval == 0
                                                         or obs.status == Status.VALID_DETECTION):
            self.snapshot(obs)
        return record

    def rank(self, policy, frontiers, values):
        from .frontier_scorer import score_frontiers, preview_selection
        start = time.perf_counter()
        rows, order, score, reason = score_frontiers(self.belief, frontiers, values,
                                                     policy._observations_cache['robot_xy'],
                                                     policy._observations_cache['robot_heading'], self.map,
                                                     policy._camera_fov, policy._max_depth, self.config)
        cycle_values = tuple(values[:2])
        original_selected = preview_selection(policy, frontiers, values, cycle_values)
        joint_points = frontiers[order]
        joint_values = np.asarray(values)[order].tolist()
        joint_selected = preview_selection(policy, joint_points, joint_values, cycle_values)

        def point(x):
            return None if x is None else np.asarray(x).tolist()

        self.last_rank = {
            'episode_id': self.episode_id,
            'frame_id': policy._num_steps,
            'mode': self.config.mode,
            'fallback_reason': reason,
            'candidates': rows,
            'original_selected_frontier': point(original_selected),
            'joint_selected_frontier': point(joint_selected),
            'original_top_frontier': point(frontiers[0] if len(frontiers) else None),
            'joint_top_frontier': point(joint_points[0] if len(joint_points) else None),
            'semantic_top_two': list(cycle_values),
            'latency_s': time.perf_counter() - start
        }
        self.ranking_count += 1
        self.ig_values.extend(row['information_gain'] for row in rows)
        self.decision_latencies.append(self.last_rank['latency_s'])
        if self.config.mode == 'active' and self.config.fusion_lambda > 0 and reason == 'joint':
            return joint_points, joint_values
        return frontiers, values

    def selected(self, point):
        if self.last_rank is None: return
        self.last_rank['actual_selected_frontier'] = np.asarray(point).tolist()
        self.last_rank['selection_changed_from_original'] = not np.allclose(
            point, self.last_rank['original_selected_frontier'])
        self.selection_changes += int(self.last_rank['selection_changed_from_original'])
        self._write('rankings.jsonl', self.last_rank)

    def snapshot(self, obs):
        destination = os.environ.get('BAMOS_OUTPUT')
        if not destination: return
        prefix = hashlib.sha256(obs.episode_id.encode()).hexdigest()[:12] + f'_{obs.frame_id:04d}'
        p = Path(destination) / 'maps'
        p.mkdir(parents=True, exist_ok=True)
        arrays = dict(xy=self.belief.xy,
                      probability=self.belief.probabilities,
                      actual_visibility=self.visibility,
                      pose=obs.pose,
                      trajectory=np.array(self.trajectory),
                      rgb=obs.rgb,
                      depth=obs.depth,
                      resolution=self.belief.resolution,
                      episode_id=obs.episode_id,
                      frame_id=obs.frame_id)
        if getattr(self, 'semantic_map', None) is not None:
            arrays['original_value'] = self.semantic_map._value_map
        if self.map is not None:
            arrays.update(occupancy=self.map._map,
                          explored=self.map.explored_area,
                          pixels_per_meter=self.map.pixels_per_meter)
        np.savez_compressed(p / (prefix + '.npz'), **arrays)

    def images(self):
        """Render exactly in BaseMap pixel coordinates, no independent origin guess."""
        import cv2
        if self.map is None: return {}
        images = {}
        px = self.map._xy_to_px(self.belief.xy)
        ok = (px >= 0).all(axis=1) & (px < self.map.size).all(axis=1)
        probabilities = self.belief.probabilities[:-1]
        intensity = np.clip(probabilities / max(probabilities.max(), 1e-20) * 255, 0, 255).astype('uint8')
        for name, values in [('target_belief', intensity),
                             ('actual_visibility', self.visibility.astype('uint8') * 255)]:
            gray = np.zeros((self.map.size, self.map.size), np.uint8)
            gray[px[ok, 1], px[ok, 0]] = values[ok]
            # Fill the coarse lattice without altering physical coordinates.
            k = max(1, int(round(self.belief.resolution * self.map.pixels_per_meter)))
            gray = cv2.dilate(gray, np.ones((k, k), np.uint8))
            img = np.flipud(cv2.applyColorMap(gray, cv2.COLORMAP_VIRIDIS)).copy()
            if self.trajectory:
                from vlfm.mapping.traj_visualizer import TrajectoryVisualizer
                visualizer = TrajectoryVisualizer(self.map._episode_pixel_origin, self.map.pixels_per_meter)
                pose = np.asarray(self.events[-1]['camera_pose'])
                yaw = float(np.arctan2(pose[1, 0], pose[0, 0]))
                visualizer.draw_trajectory(img, self.trajectory, yaw)
            images[name] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return images
