"""Read-only evaluation telemetry around the deployed VLFM execution path."""
import importlib
import json
import os
from pathlib import Path
import runpy
import time

import numpy as np
import torch

# Spawned Habitat workers import this entry module too: install read-only evaluation
# distance telemetry there, while keeping experiment execution under the main guard.
from vlfm.bamos.evaluation import install_distance_telemetry

install_distance_telemetry()

if __name__ == '__main__':
    ROOT = Path(__file__).resolve().parents[1]
    OUT = Path(os.environ['BAMOS_OUTPUT']).resolve()
    OUT.relative_to(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    modules = [
        'vlfm', 'vlfm.policy.base_objectnav_policy', 'vlfm.policy.itm_policy', 'vlfm.mapping.obstacle_map',
        'vlfm.mapping.value_map', 'vlfm.run'
    ]
    paths = {name: importlib.util.find_spec(name).origin for name in modules}
    for path in paths.values():
        Path(path).resolve().relative_to(ROOT)
    (OUT / 'imports.json').write_text(json.dumps(paths, indent=2))
    from vlfm.policy.base_objectnav_policy import BaseObjectNavPolicy
    from vlfm.utils import episode_stats_logger
    from habitat import VectorEnv

    from dataclasses import asdict
    import sys
    from vlfm.bamos.config import BamosConfig
    from vlfm.bamos.object_hypothesis import ObjectBayesConfig
    from vlfm.search_v2.config import SearchV2Config
    search_v2_config = SearchV2Config.from_env()
    (OUT / 'run_metadata.json').write_text(
        json.dumps(
            {
                'python': sys.executable,
                'python_version': sys.version,
                'torch': torch.__version__,
                'cuda_build': torch.version.cuda,
                'bamos': asdict(BamosConfig.from_env()),
                'object_map_revision': 'known_near_v2' if os.environ.get('OBJECT_BAYES_MODE') else None,
                'object_bayes': asdict(ObjectBayesConfig.from_env()),
                'error_condition': os.environ.get('OBJECT_ERROR_CONDITION', 'normal'),
                'false_positive_window': [int(os.environ.get('OBJECT_FP_START', '12')),
                                          int(os.environ.get('OBJECT_FP_END', '17'))],
                'argv': sys.argv,
                'resource_root': str(ROOT / 'data/scene_datasets'),
                'pointnav_weights': str((ROOT / 'weights/vlfm/pointnav_weights.pth').resolve()),
                'policy': 'HabitatITMPolicyV2',
                'search_v2': None if search_v2_config is None else search_v2_config.as_dict(),
                'search_v2_group': os.environ.get('SEARCH_V2_GROUP'),
                'gpu_visible': os.environ.get('CUDA_VISIBLE_DEVICES'),
                'model_ports': {
                    k: os.environ.get(k)
                    for k in ['GROUNDING_DINO_PORT', 'BLIP2ITM_PORT', 'SAM_PORT', 'YOLOV7_PORT']
                }
            },
            indent=2))
    state = {}
    from vlfm.search_v2.common_obs import CommonObservationTracker
    common_tracker = CommonObservationTracker(OUT)
    evaluation_capture = None
    if 'OBJECT_BAYES_MODE' in os.environ:
        from vlfm.bamos.object_eval_capture import DetectionEvaluationCapture
        from vlfm.vlm.sam import MobileSAMClient
        from vlfm.mapping.object_point_cloud_map import ObjectPointCloudMap
        evaluation_capture = DetectionEvaluationCapture(OUT)
        original_segment = MobileSAMClient.segment_bbox
        original_cloud_update = ObjectPointCloudMap.update_map

        def segment(self, image, bbox):
            mask = original_segment(self, image, bbox)
            evaluation_capture.mask(image, bbox, mask)
            return mask

        def cloud_update(self, *args, **kwargs):
            cloud = original_cloud_update(self, *args, **kwargs)
            evaluation_capture.cloud(cloud if cloud is not None else self.last_observation_cloud)
            return cloud

        MobileSAMClient.segment_bbox = segment
        ObjectPointCloudMap.update_map = cloud_update
    original_current = VectorEnv.current_episodes

    def current(self):
        episodes = original_current(self)
        if episodes:
            state.setdefault('episode_started_at', time.perf_counter())
            e = episodes[0]
            os.environ['BAMOS_EPISODE_KEY'] = str(e.scene_id) + '::' + str(e.episode_id)
            state['identity'] = {
                'scene_id': e.scene_id,
                'episode_id': e.episode_id,
                'target_category': getattr(e, 'object_category', None)
            }
        return episodes

    VectorEnv.current_episodes = current
    from vlfm.policy.habitat_policies import HabitatMixin
    original_habitat_act = HabitatMixin.act

    def habitat_act(self, *args, **kwargs):
        start = time.perf_counter()
        result = original_habitat_act(self, *args, **kwargs)
        state.setdefault('full_latencies', []).append(time.perf_counter() - start)
        if evaluation_capture is not None and evaluation_capture.key is not None:
            evaluation_capture.finish(self, state.get('actual_target_goal'), state['full_latencies'][-1])
        # Recording is outside policy latency and never enables Habitat's
        # visualization path (which otherwise consumes annotation RNG).
        selected = os.environ.get('OBJECT_VIDEO_EPISODES', '').split(',')
        video_id = str(state.get('identity', {}).get('episode_id', 'unknown'))
        if (OUT / 'RECORD_VIDEO').exists() or video_id in selected:
            import cv2
            from vlfm.bamos.object_replay import frame
            if 'video_writer' not in state:
                folder = OUT / 'video'
                folder.mkdir(exist_ok=True)
                name = str(state.get('identity', {}).get('episode_id', 'unknown'))
                writer = cv2.VideoWriter(str(folder / f'episode_{name}.mp4'),
                                         cv2.VideoWriter_fourcc(*'mp4v'), 10, (1280,720))
                if not writer.isOpened(): raise RuntimeError('MP4 encoder unavailable')
                state['video_writer'] = writer
            observation = kwargs.get('observations', args[0] if args else None)
            rgb = observation['rgb'][0].cpu().numpy()
            state['video_writer'].write(frame(self, rgb, state.get('trajectory', []), self._num_steps-1))
        v2_selected = os.environ.get('SEARCH_V2_VIDEO_EPISODES', '')
        v2_ids = set(x.strip() for x in v2_selected.split(',') if x.strip())
        v2_id = str(state.get('identity', {}).get('episode_id', 'unknown'))
        if v2_ids and ('all' in v2_ids or v2_id in v2_ids):
            import cv2
            from vlfm.search_v2.visualize import render_frame
            if state.get('v2_video_episode') != v2_id:
                if 'v2_video_writer' in state:
                    state['v2_video_writer'].release()
                folder = OUT / 'video'
                folder.mkdir(exist_ok=True)
                scene = str(state.get('identity', {}).get('scene_id', ''))
                scene_name = Path(scene).name.replace('.basis.glb', '')
                writer = cv2.VideoWriter(str(folder / f'episode_{scene_name}_{v2_id}.mp4'),
                                         cv2.VideoWriter_fourcc(*'mp4v'), 8, (1280, 640))
                if not writer.isOpened():
                    raise RuntimeError('MP4 encoder unavailable')
                state['v2_video_writer'] = writer
                state['v2_video_episode'] = v2_id
            observation = kwargs.get('observations', args[0] if args else None)
            rgb = observation['rgb'][0].cpu().numpy()
            try:
                action_val = int(result.actions.reshape(-1)[0].item())
            except Exception:
                action_val = None
            state['v2_video_writer'].write(render_frame(
                self, rgb, self._num_steps - 1, action=action_val,
                evaluation_capture=evaluation_capture,
                trajectory=state.get('trajectory', [])))
        return result

    HabitatMixin.act = habitat_act
    original_act = BaseObjectNavPolicy.act

    def act(self, *args, **kwargs):
        actual_file = OUT / 'actual_imports.json'
        if not actual_file.exists():
            actual = {name: sys.modules[name].__file__ for name in modules if name in sys.modules}
            actual['evaluation_entry'] = sys.modules['__main__'].__file__
            import inspect
            frame = inspect.currentframe()
            while frame is not None:
                if Path(frame.f_code.co_filename).resolve() == ROOT / 'vlfm/run.py':
                    actual['vlfm.run_executing_file'] = frame.f_code.co_filename
                    break
                frame = frame.f_back
            if 'vlfm.run_executing_file' not in actual:
                raise RuntimeError('VLFM run entry was not found in the actual execution stack')
            for path in actual.values():
                Path(path).resolve().relative_to(ROOT)
            actual_file.write_text(json.dumps(actual, indent=2))
        start = time.perf_counter()
        result = original_act(self, *args, **kwargs)
        counts = state.setdefault('action_mode_counts', {})
        mode = getattr(self, '_objectnav_mode', 'unknown')
        counts[mode] = counts.get(mode, 0) + 1
        state['stop_called'] = bool(self._called_stop)
        state['target_category'] = self._target_object
        goal_now = np.asarray(self._last_goal, float).copy()
        prev_goal = state.get('prev_eval_goal')
        if prev_goal is not None and (not np.array_equal(goal_now, prev_goal)) and \
                float(np.linalg.norm(goal_now - prev_goal)) > 0.1:
            state['pointnav_reset_count_eval'] = state.get('pointnav_reset_count_eval', 0) + 1
        state['prev_eval_goal'] = goal_now
        if getattr(self, '_search_v2', None) is not None:
            state['search_v2_metrics'] = dict(self._search_v2.metrics)
            state['reported_total'] = int(self._search_v2.reported_total)
            state['search_v2_mode'] = self._search_v2.config.mode
        if getattr(self, '_bamos', None) is not None:
            state['bamos_counts'] = dict(self._bamos.counts)
        # GPS info is a string in deployed VLFM; capture actual episodic GPS via _pointnav/cache hook instead.
        state.setdefault('actions', []).append(int(result[0].detach().cpu().reshape(-1)[0]))
        state.setdefault('latencies', []).append(time.perf_counter() - start)
        free, total = torch.cuda.mem_get_info()
        state['gpu_memory_peak_mib'] = max(state.get('gpu_memory_peak_mib', 0), (total - free) / 2**20)
        return result

    BaseObjectNavPolicy.act = act
    original_cache_pre = BaseObjectNavPolicy._pre_step

    def pre(self, *args, **kwargs):
        original_cache_pre(self, *args, **kwargs)
        if evaluation_capture is not None:
            evaluation_capture.begin(os.environ.get('BAMOS_EPISODE_KEY', 'unassigned'), self._num_steps,
                                      self._observations_cache['object_map_rgbd'][0], self._target_object)
        xy = self._observations_cache['robot_xy'].copy()
        ep_key = os.environ.get('BAMOS_EPISODE_KEY', 'unassigned')
        obs_key = (ep_key, int(self._num_steps))
        if state.get('common_obs_key') != obs_key:
            state['common_obs_key'] = obs_key
            try:
                rgb, depth, pose, near, far, fx, fy = self._observations_cache['object_map_rgbd'][0]
                raw_depth = self._observations_cache.get('bamos_raw_depth', depth)
                common_tracker.observe(ep_key, self._num_steps, raw_depth, pose, near, far, fx, fy, xy, rgb=rgb)
            except Exception as exc:  # telemetry must never alter policy behavior
                state.setdefault('common_obs_errors', []).append(repr(exc))
        points = state.setdefault('trajectory', [])
        if points: state['path_length'] = state.get('path_length', 0.) + float(np.linalg.norm(xy - points[-1]))
        if not points or not np.array_equal(points[-1], xy): points.append(xy)

    BaseObjectNavPolicy._pre_step = pre
    original_goal = BaseObjectNavPolicy._get_target_object_location

    def target_goal(self, *args, **kwargs):
        goal = original_goal(self, *args, **kwargs)
        state['actual_target_goal'] = goal
        before = state.get('previous_goal_available', False)
        available = goal is not None
        counts = state.setdefault('goal_availability_counts', {'accepted': 0, 'revoked': 0, 'retained': 0})
        if available and not before: counts['accepted'] += 1
        elif before and not available: counts['revoked'] += 1
        elif before and available: counts['retained'] += 1
        state['previous_goal_available'] = available
        with (OUT / 'goal_trace_eval.jsonl').open('a') as f:
            f.write(json.dumps({'episode_id': os.environ.get('BAMOS_EPISODE_KEY'),
                'frame_id': self._num_steps, 'actual_goal': goal.tolist() if available else None})+'\n')
        return goal

    BaseObjectNavPolicy._get_target_object_location = target_goal
    original_detect = BaseObjectNavPolicy._get_object_detections

    def detect(self, *args, **kwargs):
        d = original_detect(self, *args, **kwargs)
        # Same observation-quality telemetry in all variants, including baseline;
        # this observer does not maintain beliefs or make any model request.
        from vlfm.bamos.observation_adapter import ObservationDeduplicator, make_observation, Status
        if 'evaluation_dedup' not in state:
            config = BamosConfig.from_env()
            state['evaluation_dedup'] = ObservationDeduplicator(config.dedup_distance, config.dedup_angle,
                                                                config.observation_deduplication)
            state['evaluation_observation_counts'] = {'valid': 0, 'invalid': 0, 'repeated': 0, 'positive': 0}
        rgb, depth, pose, near, far, fx, fy = self._observations_cache['object_map_rgbd'][0]
        depth = self._observations_cache.get('bamos_raw_depth', depth)
        obs = make_observation(episode_id=os.environ.get('BAMOS_EPISODE_KEY', 'unassigned'),
                               frame_id=self._num_steps,
                               rgb=rgb,
                               depth=depth,
                               pose=pose,
                               fx=fx,
                               fy=fy,
                               min_depth=near,
                               max_depth=far,
                               category=self._target_object,
                               detected=bool(d.num_detections),
                               confidence=[],
                               boxes=[],
                               masks=[])
        _, reason = state['evaluation_dedup'].accept(obs)
        counts = state['evaluation_observation_counts']
        counts['invalid' if obs.status == Status.INVALID_OBSERVATION else 'valid'] += 1
        counts['positive'] += int(obs.status == Status.VALID_DETECTION)
        counts['repeated'] += int(reason in ('correlated_pose', 'duplicate_frame'))
        if d.num_detections and state.get('first_detection_step') is None:
            state['first_detection_step'] = self._num_steps
        return d

    BaseObjectNavPolicy._get_object_detections = detect
    original_log = episode_stats_logger.log_episode_stats

    def log(episode_id, scene_id, infos):
        if 'video_writer' in state:
            state['video_writer'].release()
        if 'v2_video_writer' in state:
            state['v2_video_writer'].release()
        record = dict(state.get('identity', {}))
        record.update(search_v2_metrics=state.get('search_v2_metrics'),
                      reported_instances=state.get('reported_total'),
                      search_v2_mode=state.get('search_v2_mode'),
                      pointnav_reset_count_eval=state.get('pointnav_reset_count_eval', 0),
                      common_obs_errors=state.get('common_obs_errors'))
        record.update(episode_id=episode_id,
                      scene_id=scene_id,
                      target_category=state.get('target_category'),
                      bamos_counts=state.get('bamos_counts'),
                      evaluation_observation_counts=state.get('evaluation_observation_counts'),
                      seed=int(os.environ.get('BAMOS_SEED', '100')),
                      mode=os.environ.get('BAMOS_MODE', 'baseline'),
                      success=float(infos['success']),
                      spl=float(infos['spl']),
                      path_length=float(infos.get('bamos_eval_distance_traveled', state.get('path_length', 0.))),
                      horizontal_gps_path_length=state.get('path_length', 0.),
                      path_length_source='Habitat SPL accumulated distance'
                      if 'bamos_eval_distance_traveled' in infos else 'horizontal GPS samples',
                      episode_steps=len(state.get('actions', [])),
                      first_target_detection_step=state.get('first_detection_step'),
                      first_true_detection_step=None,
                      gpu_memory_peak_mib=state.get('gpu_memory_peak_mib'),
                      mean_action_latency_s=float(np.mean(state.get('latencies', [0]))),
                      mean_full_policy_latency_s=float(np.mean(state.get('full_latencies', [0]))),
                      episode_policy_time_s=float(sum(state.get('full_latencies', []))),
                      episode_time_s=time.perf_counter()-state.get('episode_started_at', time.perf_counter()),
                      action_mode_counts=state.get('action_mode_counts'),
                      stop_called=state.get('stop_called'),
                      goal_availability_counts=state.get('goal_availability_counts'),
                      actions=state.get('actions', []))
        with (OUT / 'episodes.jsonl').open('a') as f:
            f.write(json.dumps(record) + '\n')
        with (OUT / 'trajectories.jsonl').open('a') as f:
            f.write(
                json.dumps({
                    'episode_id': episode_id,
                    'scene_id': scene_id,
                    'xy': [p.tolist() for p in state.get('trajectory', [])]
                }) + '\n')
        state.clear()
        return original_log(episode_id, scene_id, infos)

    episode_stats_logger.log_episode_stats = log
    if __name__ == '__main__':
        runpy.run_module('vlfm.run', run_name='__main__')
        (OUT / 'COMPLETED.json').write_text(json.dumps({'status': 'completed'}))
