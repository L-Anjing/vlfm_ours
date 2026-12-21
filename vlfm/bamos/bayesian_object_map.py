"""Object-level BAMOS-inspired perception memory. No action/planning/model calls."""
import json
import os
from pathlib import Path
import time
import numpy as np
from .object_hypothesis import ObjectHypothesis, ObjectBayesConfig
from .object_association import match_cloud
from .object_observation_model import visible_points, observation_likelihood
from .observation_adapter import Status, ObservationDeduplicator


class BayesianObjectMap:
    def __init__(self, config=None):
        self.config = config or ObjectBayesConfig()
        self.reset()

    def reset(self):
        self.hypotheses = []
        self.next_id = 0
        self.selected_id = None
        self.events = []
        self.decisions = []
        self.frames = set()

    def write(self, filename, record):
        directory = os.environ.get('BAMOS_OUTPUT')
        if directory:
            root = Path(directory).resolve()
            root.relative_to(Path(__file__).resolve().parents[2])
            with (root / filename).open('a') as f: f.write(json.dumps(record, allow_nan=False) + '\n')

    def observe(self, obs, clouds, uncertain=False):
        start = time.perf_counter()
        key = (obs.episode_id, obs.frame_id)
        duplicate = key in self.frames
        self.frames.add(key)
        assigned, ambiguous = {}, set()
        invalid = obs.status == Status.INVALID_OBSERVATION
        if not invalid and not duplicate:
            for cloud in clouds:
                appendable = True
                if isinstance(cloud, tuple):
                    cloud, appendable = cloud
                if cloud is None or len(cloud) < 3: uncertain = True; continue
                cloud = np.asarray(cloud)
                if cloud.ndim != 2 or cloud.shape[1] != 4 or not np.isfinite(cloud).all():
                    uncertain = True; continue
                cloud = cloud[visible_points(cloud, obs)]
                if len(cloud) < 3: uncertain = True; continue
                h, association, ids = match_cloud(cloud, self.hypotheses, obs.category, self.config)
                if association == 'ambiguous': ambiguous.update(ids); uncertain = True; continue
                if h is None:
                    if not appendable:
                        uncertain = True
                        continue  # Never initialize a new near-range hypothesis.
                    from vlfm.mapping.object_point_cloud_map import ObjectPointCloudMap
                    h = ObjectHypothesis(self.next_id, obs.category, cloud.copy(),
                        float(np.log(self.config.prior / (1-self.config.prior))),
                        dedup=ObservationDeduplicator(self.config.dedup_distance, self.config.dedup_angle),
                        position_map=ObjectPointCloudMap(erosion_size=0))
                    self.next_id += 1
                    self.hypotheses.append(h)
                if h.hypothesis_id in assigned: continue  # same-frame overlaps count once
                # Preserve append/nearest-point geometry; bound storage deterministically.
                if association != 'new' and appendable:
                    h.point_cloud = np.concatenate([h.point_cloud, cloud])
                    if len(h.point_cloud) > 20000:
                        h.point_cloud = h.point_cloud[np.linspace(0,len(h.point_cloud)-1,20000).astype(int)]
                assigned[h.hypothesis_id] = association if appendable else 'matched_near_geometry_retained'
        for h in self.hypotheses:
            if h.category != obs.category: continue
            before = after = None if self.config.geometry_only else h.existence_probability
            old_status = h.status
            vis, pd, pf = (0., 0., 0.) if invalid else observation_likelihood(h.point_cloud, obs, self.config)
            kind, reason = 'UNOBSERVABLE', 'insufficient_visibility'
            association = assigned.get(h.hypothesis_id, 'unmatched')
            if invalid or duplicate or h.hypothesis_id in ambiguous:
                kind, reason = 'INVALID', 'invalid_observation' if invalid else 'duplicate_frame' if duplicate else 'ambiguous_association'
            elif h.hypothesis_id in assigned:
                kind, reason = 'POSITIVE', association
            elif uncertain:
                kind, reason = 'INVALID', 'unresolved_detection_geometry'
            elif vis >= self.config.min_visibility and pd > pf:
                kind, reason = 'NEGATIVE', 'visible_without_association'
            updated = False
            if kind in ('POSITIVE', 'NEGATIVE'):
                if vis < self.config.min_visibility or pd <= pf:
                    kind, reason = 'UNOBSERVABLE', 'insufficient_visibility'
                elif kind == 'NEGATIVE' and not self.config.negative_updates:
                    reason = 'negative_updates_disabled'
                else:
                    accepted, reason = h.dedup.accept(obs)
                    if accepted:
                        before, after = h.apply_evidence(kind == 'POSITIVE', pd, pf, self.config)
                        h.last_observation_pose = obs.pose.copy()
                        h.last_observation_frame = obs.frame_id
                        updated = True
            record = dict(episode_id=obs.episode_id, frame_id=obs.frame_id,
                hypothesis_id=h.hypothesis_id, category=h.category, camera_pose=obs.pose.tolist(),
                target_position=h.position_mean.tolist(), position_uncertainty=h.position_uncertainty,
                observation_type=kind, visibility=vis, PD=pd, PF=pf, belief_before=before,
                belief_after=after, association_result=association, update_reason=reason, updated=updated,
                status_before=old_status, status=h.status, goal_before=self.selected_id,
                goal_after=self.selected_id, decision='observation_only')
            self.events.append(record)
            self.write('object_observations.jsonl', record)
        self.last_latency = time.perf_counter()-start
        directory = os.environ.get('BAMOS_OUTPUT')
        if (directory and not invalid and not duplicate and self.hypotheses
                and obs.frame_id % 25 == 0 and len(list((Path(directory) / 'object_snapshots').glob('*.npz'))) < 3):
            import hashlib
            root = Path(directory) / 'object_snapshots'
            root.mkdir(exist_ok=True)
            tag = hashlib.sha256(obs.episode_id.encode()).hexdigest()[:12]
            arrays = dict(rgb=obs.rgb, depth=obs.depth, pose=obs.pose, episode_id=obs.episode_id,
                          frame_id=obs.frame_id)
            arrays.update({f'cloud_{h.hypothesis_id}': h.point_cloud for h in self.hypotheses})
            np.savez_compressed(root / f'{tag}_{obs.frame_id:04d}.npz', **arrays)

    def has_accepted_object(self, category):
        return any(h.category == category and h.status == 'accepted' and len(h.point_cloud) for h in self.hypotheses)

    def get_best_object(self, category, position):
        candidates = [h for h in self.hypotheses if h.category == category and h.status == 'accepted' and len(h.point_cloud)]
        if not candidates: self.selected_id = None; return None
        # Same original tag-1 preference and nearest-point rule across accepted clouds.
        reliable = any(np.any(h.point_cloud[:, -1] == 1) for h in candidates)
        choices = []
        for h in candidates:
            cloud = h.point_cloud
            if reliable: cloud = cloud[cloud[:, -1] == 1]
            if not len(cloud): continue
            h.position_map.clouds = {category: cloud}
            nearest = h.position_map._get_closest_point(cloud, position)
            choices.append((np.linalg.norm(nearest[:len(position)]-position), h))
        h = min(choices, key=lambda item:item[0])[1]
        # Cache belongs to instance; a previous rejected instance cannot hold goal.
        self.selected_id = h.hypothesis_id
        return h.position_map.get_best_object(category, position).copy()

    def decide(self, category, position, original_goal, obs_frame, episode_id):
        before = self.selected_id
        revoked = before is not None and any(h.hypothesis_id == before and h.status != 'accepted'
                                             for h in self.hypotheses)
        goal = self.get_best_object(category, position)
        after = self.selected_id
        decision = 'retained' if after == before and after is not None else 'accepted' if before is None and after is not None else 'revoked' if before is not None and after is None else 'switched' if before != after else 'explore'
        record = dict(episode_id=episode_id, frame_id=obs_frame, goal_before=before, goal_after=after,
            decision=decision, goal_revoked=revoked,
            original_goal=None if original_goal is None else original_goal.tolist(),
            probabilistic_goal=None if goal is None else goal.tolist(), mode=self.config.mode,
            actual_goal=None if (goal if self.config.mode=='bayes_active' else original_goal) is None else
                (goal if self.config.mode=='bayes_active' else original_goal).tolist(),
            belief_update_latency_s=getattr(self,'last_latency',0.),
            hypotheses=[dict(id=h.hypothesis_id,position=h.position_mean.tolist(),p=None if self.config.geometry_only else h.existence_probability,
                             status=h.status,positive=h.positive_observation_count,negative=h.negative_observation_count)
                        for h in self.hypotheses])
        self.decisions.append(record)
        self.write('object_goals.jsonl', record)
        return goal
