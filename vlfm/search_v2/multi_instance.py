"""Minimal multi-instance memory with independent 3D surface association.

No GT, category-specific instance string matching, or global detections
normalization is used online.  Hypotheses are independent, geometry is shared
across views of the same instance, and a confirmed instance is reported once
without terminating the Habitat episode.
"""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from vlfm.bamos.observation_adapter import ObservationDeduplicator, Status


def _sample(points, n=128):
    points = np.asarray(points, float)
    if len(points) <= n:
        return points[:, :3]
    idx = np.linspace(0, len(points) - 1, n).astype(int)
    return points[idx, :3]


class InstanceHypothesis:
    def __init__(self, instance_id, category, cloud, step, config, pose):
        self.instance_id = int(instance_id)
        self.category = category
        self.point_cloud = np.asarray(cloud, float)[:, :3].copy()
        self.first_seen_step = int(step)
        self.last_seen_step = int(step)
        self.reported = False
        self.report_id = None
        self.report_step = None
        self.positive_observations = 0
        self.unique_views = 0
        self.ever_confirmed = False
        self.lost = False
        self.config = config
        self.dedup = ObservationDeduplicator(
            config.view_translation, config.view_rotation, enabled=True)

    @property
    def position_mean(self):
        return self.point_cloud.mean(axis=0)

    @property
    def position_median(self):
        return np.median(self.point_cloud, axis=0)

    def status(self, step=None):
        if self.reported:
            return "reported"
        if step is not None and int(step) - self.last_seen_step > self.config.instance_lost_after:
            return "temporarily_lost"
        if self.ever_confirmed:
            return "confirmed"
        return "tentative"

    def append_cloud(self, cloud):
        cloud = np.asarray(cloud, float)[:, :3]
        combined = np.concatenate((self.point_cloud, cloud), axis=0)
        if len(combined) > self.config.instance_max_points:
            idx = np.linspace(0, len(combined) - 1, self.config.instance_max_points).astype(int)
            combined = combined[idx]
        self.point_cloud = combined

    def positive_update(self, meta):
        self.positive_observations += 1
        self.last_seen_step = int(meta["frame_id"])
        self.lost = False
        obs = SimpleNamespace(
            episode_id=meta["episode_id"], frame_id=int(meta["frame_id"]),
            pose=np.asarray(meta["pose"], float),
            yaw=float(np.arctan2(meta["pose"][1, 0], meta["pose"][0, 0])),
            status=Status.VALID_DETECTION)
        accepted, _ = self.dedup.accept(obs)
        if accepted:
            self.unique_views += 1
        if self.unique_views >= int(self.config.instance_confirm_views):
            if not self.ever_confirmed:
                self.ever_confirmed = True
            if not self.reported:
                return True  # newly confirmed -> caller creates report
        return False


class InstanceMemory:
    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        self.hypotheses = []
        self.next_instance_id = 0
        self.next_report_id = 0
        self.reports = []
        self.frame_records = []
        self.observations = []

    def _write(self, filename, record):
        directory = os.environ.get("BAMOS_OUTPUT")
        if not directory:
            return
        root = Path(directory).resolve()
        root.relative_to(Path(__file__).resolve().parents[2])
        root.mkdir(parents=True, exist_ok=True)
        with (root / filename).open("a") as f:
            f.write(json.dumps(record, allow_nan=False) + "\n")

    def _match(self, cloud_xyz, category):
        a = _sample(cloud_xyz)
        if not len(a):
            return None, "empty", []
        candidates = []
        for h in self.hypotheses:
            if h.category != category or not len(h.point_cloud):
                continue
            b = _sample(h.point_cloud)
            cen = float(np.linalg.norm(a.mean(0) - b.mean(0)))
            if cen > float(self.config.instance_association_distance):
                continue
            dist = np.linalg.norm(a[:, None] - b[None, :], axis=2)
            r = float(self.config.instance_overlap_distance)
            overlap = max(float((dist.min(0) < r).mean()),
                          float((dist.min(1) < r).mean()))
            if overlap >= float(self.config.instance_min_overlap):
                candidates.append(dict(h=h, overlap=overlap, centroid=cen))
        if not candidates:
            return None, "new", []
        candidates.sort(key=lambda c: (-c["overlap"], c["centroid"]))
        if len(candidates) == 1:
            return candidates[0]["h"], "matched", []
        best, second = candidates[0], candidates[1]
        margin = float(self.config.instance_ambiguous_margin)
        if (best["overlap"] >= second["overlap"] + margin and
                best["centroid"] <= 0.75 * max(second["centroid"], 1e-6)):
            return best["h"], "matched", []
        return None, "ambiguous", [c["h"].instance_id for c in candidates]

    def process_frame(self, detections, clouds, meta):
        """Associate all detections in one frame independently.

        clouds[i] is either an Nx4 world cloud, or (cloud, appendable_bool).
        Returns per-detection online records and new report events.
        """
        self.frame_records = []
        new_reports = []
        n = int(detections.num_detections) if detections is not None else 0
        clouds = list(clouds) if clouds is not None else []
        for i in range(n):
            entry = clouds[i] if i < len(clouds) else None
            appendable = True
            if isinstance(entry, tuple):
                entry, appendable = entry
            rec = dict(detection_index=i, instance_id=None, association="no_geometry",
                       report_id=None, status=None, appended=False)
            cloud = None
            if entry is not None:
                arr = np.asarray(entry)
                if arr.ndim == 2 and arr.shape[0] >= 3 and arr.shape[1] >= 3 and np.isfinite(arr[:, :3]).all():
                    cloud = arr[:, :3]
            if cloud is None:
                self.frame_records.append(rec)
                continue
            category = meta["category"]
            h, association, ambiguous_ids = self._match(cloud, category)
            rec["association"] = association
            if association == "ambiguous":
                rec["ambiguous_ids"] = ambiguous_ids
                self.observations.append(dict(episode_id=meta["episode_id"],
                                               frame_id=int(meta["frame_id"]),
                                               detection_index=i, association="ambiguous",
                                               ambiguous_ids=ambiguous_ids))
                self.frame_records.append(rec)
                continue
            is_new = False
            if h is None:
                if association == "new" and appendable:
                    h = InstanceHypothesis(self.next_instance_id, category, cloud,
                                           meta["frame_id"], self.config, meta["pose"])
                    self.next_instance_id += 1
                    self.hypotheses.append(h)
                    is_new = True
                else:
                    rec["association"] = "new_near_range_retained_only" if not appendable else association
                    self.frame_records.append(rec)
                    continue
            if not is_new and appendable:
                h.append_cloud(cloud)
                rec["appended"] = True
            newly_confirmed = h.positive_update(meta)
            rec.update(instance_id=h.instance_id,
                       status=h.status(meta["frame_id"]),
                       report_id=None)
            if newly_confirmed:
                h.reported = True
                h.report_id = self.next_report_id
                self.next_report_id += 1
                h.report_step = int(meta["frame_id"])
                report = dict(
                    episode_id=meta["episode_id"], frame_id=int(meta["frame_id"]),
                    step=int(meta["frame_id"]), report_id=h.report_id,
                    instance_id=h.instance_id, category=h.category,
                    position_mean=h.position_mean.tolist(),
                    position_median=h.position_median.tolist(),
                    first_seen_step=h.first_seen_step,
                    positive_views=h.unique_views,
                    positive_observations=h.positive_observations,
                    detection_index=i,
                    status="reported")
                self.reports.append(report)
                new_reports.append(report)
                self._write("instance_reports.jsonl", report)
                rec["report_id"] = h.report_id
                rec["status"] = "reported"
            self.observations.append(dict(
                episode_id=meta["episode_id"], frame_id=int(meta["frame_id"]),
                detection_index=i, instance_id=h.instance_id,
                association="new" if is_new else association,
                status=rec["status"], positive_views=h.unique_views,
                report_id=rec["report_id"],
                position_mean=h.position_mean.tolist()))
            self.frame_records.append(rec)
        return self.frame_records, new_reports

    def status_summary(self, step=None):
        return [dict(instance_id=h.instance_id, category=h.category,
                     status=h.status(step), reported=h.reported,
                     report_id=h.report_id, lost=h.lost or
                     (step is not None and int(step) - h.last_seen_step > self.config.instance_lost_after),
                     positive_views=h.unique_views,
                     position_mean=h.position_mean.tolist())
                for h in self.hypotheses]

    def unreported_navigation_candidates(self, category, position, stop_radius=0.9):
        """Reported instances are never returned as default navigation goals."""
        out = []
        position = np.asarray(position, float)
        for h in self.hypotheses:
            if h.category != category or h.reported or not len(h.point_cloud):
                continue
            d = np.linalg.norm(h.point_cloud[:, :2] - position[:2], axis=1)
            i = int(np.argmin(d))
            out.append((float(d[i]), h.instance_id, h.point_cloud[i, :2].copy()))
        out.sort(key=lambda x: (x[0], x[1]))
        return out
