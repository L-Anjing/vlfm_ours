#!/usr/bin/env python3
"""Offline diagnosis of historical V1.3 target-surface Q=0 from the frozen archive.

Uses only archived logs and offline GT semantic rendering at recorded poses.
No online policy module imports this file.  It replays the deployed 2D evidence
projection and attributes zero target-surface Q to concrete causes.
"""
import gzip
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from vlfm.bamos.observation_adapter import Status
from vlfm.mapping.obstacle_map import ObstacleMap
from vlfm.search.evidence import SearchEvidence, Settings, quality
from search_truth import checked_render, pose_at
from verify_object_bayes_semantics import OfflineRenderer, episode_for

ARCHIVE = ROOT / "runtime/search_v13_archive/runtime/search/normal/A"
FIXTURE = ROOT / "results/fixtures/hm3d_24.json.gz"
OUT = ROOT / "runtime/search_v2/analysis"


def load_frames(d):
    import struct, zlib
    rows = [json.loads(x) for x in (d / "search.jsonl").open()]
    labels = [json.loads(x) for x in (d / "verified.jsonl").open()]
    bins = []
    with (d / "eval.bin").open("rb") as f:
        for _ in rows:
            r, c, h, w, n = struct.unpack("<4HI", f.read(12))
            blob = np.frombuffer(zlib.decompress(f.read(n)), np.uint8)
            bins.append((blob[:192].reshape(8, 8, 3), blob[192:].reshape(2, h, w), r, c))
    assert len(rows) == len(labels) == len(bins)
    return rows, labels, bins


def classify_zero(grid, obs_params, raw, pose, xy, q_archived):
    """Return detailed cause for one target BEV sample whose archived Q is zero."""
    w = obs_params["width"]
    h = obs_params["height"]
    fx, fy = obs_params["fx"], obs_params["fy"]
    near, far = obs_params["near"], obs_params["far"]
    far_eff = far * 0.95
    pose = np.asarray(pose, float)
    cam = (np.asarray(xy, float) - pose[:2, 3]) @ pose[:2, :2]
    f, l = float(cam[0]), float(cam[1])
    dist = float(np.hypot(f, l))
    if f <= near:
        return "B_projection_reject_behind_or_near", {}
    if dist >= far_eff:
        return "B_projection_reject_range", {}
    u = int(np.rint(w // 2 - fx * l / max(f, 1e-9)))
    if not (1 <= u < w - 1):
        return "B_projection_reject_column_outside_fov", {}
    rows = np.rint(np.linspace(0.35, 0.65, 7) * (h - 1)).astype(int)
    zvals = raw[rows][:, u - 1:u + 2]
    zvalid = np.where(np.isfinite(zvals) & (zvals > 0) & (zvals < 1), zvals, 0.0)
    z = float(zvalid.min(axis=0).min())
    if z <= 0:
        return "C_no_valid_depth_in_central_band", {}
    limit = near + z * (far - near)
    if f > limit + 1e-6:
        return "D_nearer_return_in_central_band_column", dict(limit_m=limit, f_m=f)
    qcalc = float(quality(dist, np.arctan2(l, f), np.arctan(w / (2 * fx)), near, far_eff))
    if qcalc <= 0:
        return "E_zero_quality_edge", dict(qcalc=qcalc)
    return "F_mismatch_projected_positive", dict(qcalc=qcalc, q_archived=q_archived)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fixture = json.loads(gzip.decompress(FIXTURE.read_bytes()))
    config = yaml.safe_load((ARCHIVE / "hydra/.hydra/config.yaml").read_text())
    sensor = config["habitat"]["simulator"]["agents"]["main_agent"]["sim_sensors"]["rgb_sensor"]
    depth_sensor = config["habitat"]["simulator"]["agents"]["main_agent"]["sim_sensors"]["depth_sensor"]
    camera_height = float(sensor["position"][1])
    hfov = float(sensor["hfov"])
    near = float(depth_sensor["min_depth"])
    far = float(depth_sensor["max_depth"])
    w, h = int(sensor["width"]), int(sensor["height"])
    fx = w / (2 * np.tan(np.deg2rad(hfov / 2)))
    fy = fx
    obs_params = dict(width=w, height=h, fx=fx, fy=fy, near=near, far=far)
    policy_cfg = config["habitat_baselines"]["rl"]["policy"]
    rows, labels, bins = load_frames(ARCHIVE)
    renderer = OfflineRenderer(config)
    from depth_camera_filtering import filter_depth
    grid = None
    m13 = None
    current_ep = None
    episode_data = None
    verified = []
    causes = {}
    frame_dominant = {}
    hit_rows = []
    replay_errors = []
    bad_aligned = 0
    total_frames = 0
    visible_frames = 0
    visible_q0_frames = 0
    aligned_visible = 0
    try:
        for row, label, (rgb8, patch, r0, c0) in zip(rows, labels, bins):
            total_frames += 1
            key = row["episode"]
            if key != current_ep:
                if episode_data is not None:
                    verified.append(episode_data)
                current_ep = key
                ep = episode_for(key, fixture)
                ids = [int(g["object_id"]) for g in
                       fixture["goals_by_category"][Path(ep["scene_id"]).name + "_" + ep["object_category"]]]
                grid = ObstacleMap(
                    min_height=float(policy_cfg.get("min_obstacle_height", 0.61)),
                    max_height=float(policy_cfg.get("max_obstacle_height", 0.88)),
                    agent_radius=float(policy_cfg.get("agent_radius", 0.18)),
                    area_thresh=float(policy_cfg.get("obstacle_map_area_threshold", 1.5)),
                    hole_area_thresh=int(policy_cfg.get("hole_area_thresh", 100000)))
                m13 = SearchEvidence(grid, Settings())
                episode_data = dict(episode=key, scene=ep["scene_id"], category=ep["object_category"],
                                    visible_frames=0, visible_q0_frames=0, hit_frames=0,
                                    hit_q0_frames=0, bad_pose_frames=0, visible_q0_aligned=0,
                                    frame_causes={})
            pose = pose_at(row, camera_height)
            obs, aligned, recovered = checked_render(renderer, ep, pose, rgb8)
            if not aligned:
                bad_aligned += 1
                episode_data["bad_pose_frames"] += 1
            # Replay deployed obstacle map and V1.3 evidence at this recorded pose.
            dmetric = np.asarray(obs["depth_eval"], float)
            raw = np.clip((dmetric - near) / (far - near), 0.0, 1.0).astype(np.float32)
            raw[(~np.isfinite(dmetric)) | (dmetric <= 0) | (dmetric >= far)] = 1.0
            filtered = filter_depth(raw.reshape(h, w), blur_type=None)
            grid.update_map(filtered, pose, near, far, fx, fy, np.deg2rad(hfov))
            obs13 = SimpleNamespace(episode_id=key, frame_id=int(row["step"]),
                                    depth=raw, pose=pose,
                                    min_depth=near, max_depth=far, fx=fx, fy=fy,
                                    status=Status.VALID_NO_DETECTION, reason="",
                                    yaw=float(row["pose"][2]))
            m13.observe(obs13)
            replay_patch = m13.current[r0:r0 + patch.shape[1], c0:c0 + patch.shape[2]]
            if replay_patch.shape == patch[0].shape:
                diff = np.abs(replay_patch - patch[0].astype(np.float32) / 255.0)
                replay_errors.append(float(diff.mean()))
            else:
                replay_errors.append(1.0)
            if not label.get("visible"):
                continue
            visible_frames += 1
            episode_data["visible_frames"] += 1
            q_label = label.get("q")
            if q_label is not None and float(q_label) <= 1e-9:
                visible_q0_frames += 1
                episode_data["visible_q0_frames"] += 1
            if not aligned:
                continue
            aligned_visible += 1
            if q_label is not None and float(q_label) <= 1e-9:
                episode_data["visible_q0_aligned"] += 1
            # Target surface pixels -> BEV sample cells, same stride as evaluation.
            sem = np.asarray(obs["semantic_eval"]).astype(np.int64)
            v, u = np.nonzero(np.isin(sem, ids))
            if len(u) < 25:
                continue
            step = max(1, len(u) // 300)
            u = u[::step]
            v = v[::step]
            d = dmetric[v, u]
            ok = np.isfinite(d) & (d > 0)
            if not ok.any():
                continue
            u, v, d = u[ok], v[ok], d[ok]
            lcam = -(u - w // 2) * d / fx
            xy = np.stack([d, lcam], axis=1) @ pose[:2, :2].T + pose[:2, 3]
            rr = np.rint(xy[:, 1] * 20).astype(int)
            cc = np.rint(xy[:, 0] * 20).astype(int)
            full_row = 500 + np.rint(xy[:, 0] * 20).astype(int)
            full_col = 500 - np.rint(xy[:, 1] * 20).astype(int)
            prow = full_row - r0
            pcol = full_col - c0
            in_patch = (prow >= 0) & (prow < patch.shape[1]) & (pcol >= 0) & (pcol < patch.shape[2])
            sample_causes = []
            rows_in_band = np.rint(np.linspace(0.35, 0.65, 7) * (h - 1)).astype(int)
            in_band_target = np.mean(np.isin(v, rows_in_band))
            for j in range(len(xy)):
                if not in_patch[j]:
                    cause = "G_outside_logged_patch"
                else:
                    qcell = float(patch[0, prow[j], pcol[j]]) / 255.0
                    if qcell > 0:
                        cause = "Q_positive"
                    else:
                        fr, fc = int(full_row[j]), int(full_col[j])
                        known = ((0 <= fr < grid.size and 0 <= fc < grid.size) and
                                 bool(grid.explored_area[fr, fc] or grid._map[fr, fc]))
                        if not known:
                            cause = "A_cell_not_in_known_map"
                        else:
                            cause, extra = classify_zero(grid, obs_params, raw, pose, xy[j], qcell)
                sample_causes.append(cause)
                if cause != "Q_positive":
                    causes[cause] = causes.get(cause, 0) + 1
            neg = [c for c in sample_causes if c != "Q_positive"]
            if neg:
                frame_cause = max(set(neg), key=neg.count)
                frame_dominant[frame_cause] = frame_dominant.get(frame_cause, 0) + 1
                episode_data["frame_causes"][frame_cause] = episode_data["frame_causes"].get(frame_cause, 0) + 1
            else:
                frame_dominant["Q_positive"] = frame_dominant.get("Q_positive", 0) + 1
            if label.get("hit"):
                hit_q0 = bool(float(q_label or 0.0) <= 1e-9)
                episode_data["hit_frames"] += 1
                episode_data["hit_q0_frames"] += int(hit_q0)
                hit_rows.append(dict(
                    episode=key, category=ep["object_category"], step=int(row["step"]),
                    q=float(q_label or 0.0), hit_q0=hit_q0,
                    in_band_target_fraction=float(in_band_target),
                    causes={k: int(sum(c == k for c in sample_causes))
                            for k in sorted(set(sample_causes))}))
        if episode_data is not None:
            verified.append(episode_data)
    finally:
        renderer.close()
    total_causes = sum(causes.values())
    summary = dict(
        archive=str(ARCHIVE.relative_to(ROOT)),
        episodes=len(verified),
        total_frames=total_frames, aligned_false_frames=bad_aligned,
        visible_frames=visible_frames, visible_q0_frames=visible_q0_frames,
        aligned_visible_frames=aligned_visible,
        hit_frames=sum(x["hit_frames"] for x in verified),
        hit_q0_frames=sum(x["hit_q0_frames"] for x in verified),
        replay_q_mae_mean=float(np.mean(replay_errors)) if replay_errors else None,
        replay_q_mae_p95=float(np.percentile(replay_errors, 95)) if replay_errors else None,
        zero_q_causes_pixel_samples=causes,
        zero_q_causes_pixel_share={k: v / max(total_causes, 1) for k, v in causes.items()},
        zero_q_dominant_frame_causes=frame_dominant,
        per_episode=verified,
        hit_frames_detail=hit_rows,
        note="Offline archived-pose diagnosis; rendering/floor alignment mismatch is recorded; no truth was used online.",
    )
    (OUT / "historical_q_diagnosis.json").write_text(json.dumps(summary, indent=2))
    with (OUT / "historical_q_frames.jsonl").open("w") as f:
        for x in hit_rows:
            f.write(json.dumps(x) + "\n")
    print(json.dumps({k: summary[k] for k in (
        "episodes", "total_frames", "aligned_false_frames", "visible_frames",
        "visible_q0_frames", "hit_frames", "hit_q0_frames", "replay_q_mae_mean",
        "zero_q_causes_pixel_samples", "zero_q_dominant_frame_causes")}, indent=2))


if __name__ == "__main__":
    main()
