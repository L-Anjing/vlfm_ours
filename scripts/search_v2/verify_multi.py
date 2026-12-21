#!/usr/bin/env python3
"""Offline GT evaluation for minimal V2 multi-instance runs.

Only reads recorded runs and semantic annotations; no online module imports this
file.  Reachability denominators are per episode/start from the frozen manifest.
"""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/search_v2"))
from offline_verify import (OfflineRenderer, checked_render_report, episode_for,
                            annotation_ids, SingleFrame, verify_report)
from common_metrics import episode_common_metrics
from eval_io import load_jsonl, load_episode_records  # noqa: E402


def iou(box, boxes):
    if not len(boxes):
        return np.zeros(0)
    b = np.asarray(boxes, float)
    a = np.asarray(box, float)
    inter = np.maximum(0, np.minimum(a[2:], b[:, 2:]) - np.maximum(a[:2], b[:, :2])).prod(1)
    area = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    other = np.maximum(0, b[:, 2:] - b[:, :2]).prod(1)
    return inter / np.maximum(area + other - inter, 1e-10)


def semantic_boxes(sem, ids):
    boxes, idlist = [], []
    for sid in ids:
        ys, xs = np.nonzero(sem == sid)
        if len(xs) < 25:
            continue
        boxes.append([int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)])
        idlist.append(int(sid))
    return boxes, idlist


def match_detection(obs, det, target_ids, fx, fy):
    """Return outcome, matched_instance_id, localization_error_xyz."""
    sem = np.asarray(obs["semantic_eval"]).astype(np.int64)
    rgb = np.asarray(obs["rgb_eval"], float)[..., :3]
    depth = np.asarray(obs["depth_eval"], float)
    uv = np.asarray(det.get("mask_pixels", []), int).reshape(-1, 2)
    expected = np.asarray(det.get("rgb_samples", []), float).reshape(-1, 3)
    if not len(uv) or len(uv) != len(expected):
        return "unknown", None, None, "no_mask"
    diff = np.abs(rgb[uv[:, 1], uv[:, 0]] - expected)
    if not (diff.mean() <= 6.0 and (diff.max(axis=1) <= 12).mean() >= 0.75):
        return "unknown", None, None, "rgb_sample_mismatch"
    ids = sem[uv[:, 1], uv[:, 0]]
    valid_ids = ids[ids > 0]
    matched = None
    reason = "mask_majority"
    if len(valid_ids):
        vals, counts = np.unique(valid_ids, return_counts=True)
        i = int(np.argmax(counts))
        top, frac = int(vals[i]), float(counts[i] / len(uv))
        if frac >= 0.5:
            if top in target_ids:
                matched = top
            else:
                return "false", None, None, f"mask_majority_non_target_{top}"
    if matched is None:
        # Fallback to bbox IoU against rendered GT instance boxes.
        all_boxes, all_ids = semantic_boxes(sem, np.unique(sem))
        if len(all_boxes):
            target_boxes = [b for b, sid in zip(all_boxes, all_ids) if sid in target_ids]
            target_ids_list = [sid for sid in all_ids if sid in target_ids]
            scores = iou(det["box"], target_boxes) if target_boxes else np.zeros(0)
            if len(scores) and float(scores.max()) >= 0.5:
                matched = int(target_ids_list[int(scores.argmax())])
                reason = "bbox_iou"
            else:
                scores_all = iou(det["box"], all_boxes)
                if len(scores_all) and float(scores_all.max()) >= 0.5:
                    return "false", None, None, f"bbox_iou_non_target_{all_ids[int(scores_all.argmax())]}"
        if matched is None:
            return "unknown", None, None, "no_semantic_majority_or_bbox"
    # Localization error to nearest visible GT surface point of the matched instance.
    ys, xs = np.nonzero(sem == matched)
    loc = None
    if len(xs):
        take = np.linspace(0, len(xs) - 1, min(300, len(xs))).astype(int)
        xs, ys = xs[take], ys[take]
        d = depth[ys, xs]
        ok = np.isfinite(d) & (d > 0)
        if ok.any():
            xs, ys, d = xs[ok], ys[ok], d[ok]
            cx, cy = det.get("width", 640) // 2, det.get("height", 480) // 2
            cam = np.stack([d, -(xs - 640 // 2) * d / fx, -(ys - 480 // 2) * d / fy], axis=1)
            pose = np.asarray(obs.get("camera_pose", np.eye(4)), float) \
                if "camera_pose" in obs else None
            # The rendered pose is supplied separately by caller via report meta.
            loc = (cam, xs, ys)
    return "true", matched, loc, reason


def verify_run(run_dir, stage, group, fixture, manifest, renderer, force=False):
    cached = ROOT / "runtime/search_v2/multi_verified" / stage / f"{group}.json"
    if cached.exists() and not force:
        return json.loads(cached.read_text())
    episodes = load_episode_records(run_dir)
    reports = load_jsonl(run_dir / "instance_reports.jsonl") if (run_dir / "instance_reports.jsonl").exists() else []
    det_frames = {}
    docs = load_jsonl(run_dir / "detection_reports_eval.jsonl") if (run_dir / "detection_reports_eval.jsonl").exists() else []
    for doc in docs:
        det_frames[(doc["episode_id"], int(doc["frame_id"]))] = doc
    common = defaultdict(list)
    if (run_dir / "common_observation.jsonl").exists():
        for row in load_jsonl(run_dir / "common_observation.jsonl"):
            common[row["episode_id"]].append(row)
    manifest_by_key = {}
    for item in manifest["episodes"]:
        # fixture episode key is scene::episode_id
        ep = fixture["episodes"][item["fixture_index"]]
        manifest_by_key[(ep["scene_id"], str(ep["episode_id"]))] = item
    verified_reports = []
    per_episode = []
    by_episode_reports = defaultdict(list)
    for rep in reports:
        by_episode_reports[rep["episode_id"]].append(rep)
    all_keys = set(by_episode_reports) | set(common) | set(k[0] for k in det_frames)
    shard_spec = json.loads((run_dir / "shard_spec.json").read_text()) if (run_dir / "shard_spec.json").exists() else None
    frame_cache = {}
    for idx, ep_record in enumerate(episodes):
        scene = ep_record.get("scene_id")
        ep_id = str(ep_record.get("episode_id"))
        # locate manifest item and fixture episode
        item = None
        if shard_spec is not None:
            item = manifest["episodes"][int(shard_spec["task_indices"][idx])]
        if item is None:
            for (ms, me), candidate in manifest_by_key.items():
                if Path(ms).name == Path(scene or "").name and me == ep_id:
                    item = candidate
                    break
        if item is None:
            # fall back by fixture index order matching episodes order
            item = manifest["episodes"][idx] if idx < len(manifest["episodes"]) else None
        if item is None:
            continue
        ep = fixture["episodes"][item["fixture_index"]]
        fixture_key = f"{ep['scene_id']}::{ep['episode_id']}"
        # Log keys use the exact episode identity seen by the environment.
        ep_key = f"{scene}::{ep_id}"
        if ep_key not in all_keys:
            suffix = "::" + ep_id
            base = Path(scene or "").name
            matches = [k for k in all_keys if k.endswith(suffix) and Path(k.split("::")[0]).name == base]
            if matches:
                ep_key = sorted(matches)[0]
        target_ids = {int(g["object_id"]) for g in
                      fixture["goals_by_category"][Path(ep["scene_id"]).name + "_chair"]}
        reachable = set(int(x) for x in item["reachable_target_ids"])
        ep_reports = by_episode_reports.get(ep_key, [])
        verified = []
        seen_true_ids = set()
        discovery = {}
        duplicate_events = 0
        true_steps = []
        last_frame_key = None
        last_obs = None
        for rep in sorted(ep_reports, key=lambda r: (int(r["step"]), int(r["report_id"]))):
            rec = dict(report_id=int(rep["report_id"]), instance_id=int(rep["instance_id"]),
                       step=int(rep["step"]), frame_id=int(rep["frame_id"]),
                       position_mean=rep["position_mean"], outcome="unknown",
                       gt_instance_id=None, reason="missing_frame", localization_error=None)
            key = (ep_key, int(rep["frame_id"]))
            # The detection frame key in capture uses BAMOS_EPISODE_KEY = scene::episode_id.
            doc = det_frames.get((ep_key, int(rep["frame_id"])))
            if doc is None:
                # Try original report keys
                doc = det_frames.get((rep["episode_id"], int(rep["frame_id"])))
            if doc is not None:
                if last_frame_key != key or last_obs is None or last_obs[0] != doc["camera_pose"]:
                    obs, aligned, recovered = checked_render_report(renderer, ep, doc)
                    last_frame_key = key
                    last_obs = (doc["camera_pose"], obs, aligned, recovered)
                else:
                    obs, aligned, recovered = last_obs[1], last_obs[2], last_obs[3]
                if not aligned:
                    rec["reason"] = "rgb_replay_mismatch"
                else:
                    dets = doc.get("detections", [])
                    det = None
                    for d in dets:
                        if int(d.get("detection_index", -1)) == int(rep.get("detection_index", -1)):
                            det = d
                            break
                    if det is None:
                        for d in dets:
                            if d.get("report_id") == rep["report_id"]:
                                det = d
                                break
                    if det is None:
                        rec["reason"] = "detection_record_missing"
                    else:
                        outcome, gt_id, loc, reason = match_detection(
                            obs, det, target_ids, float(doc["fx"]), float(doc["fy"]))
                        rec.update(outcome=outcome, gt_instance_id=gt_id, reason=reason)
                        if outcome == "true":
                            # compute localization error using rendered depth + camera pose
                            sem = np.asarray(obs["semantic_eval"]).astype(np.int64)
                            depth = np.asarray(obs["depth_eval"], float)
                            ys, xs = np.nonzero(sem == gt_id)
                            if len(xs):
                                take = np.linspace(0, len(xs) - 1, min(300, len(xs))).astype(int)
                                xs, ys = xs[take], ys[take]
                                d = depth[ys, xs]
                                ok = np.isfinite(d) & (d > 0)
                                if ok.any():
                                    xs, ys, d = xs[ok], ys[ok], d[ok]
                                    fx, fy = float(doc["fx"]), float(doc["fy"])
                                    w, h = int(doc["width"]), int(doc["height"])
                                    pose = np.asarray(doc["camera_pose"], float)
                                    cam = np.stack([d, -(xs - w // 2) * d / fx,
                                                    -(ys - h // 2) * d / fy], axis=1)
                                    world = cam @ pose[:3, :3].T + pose[:3, 3]
                                    pos = np.asarray(rep["position_mean"], float)
                                    err = np.linalg.norm(world - pos[None, :], axis=1)
                                    rec["localization_error"] = float(err.min())
                            rec["reachable"] = bool(gt_id in reachable)
                            if gt_id in seen_true_ids:
                                rec["duplicate"] = True
                                duplicate_events += 1
                            else:
                                rec["duplicate"] = False
                                seen_true_ids.add(gt_id)
                                discovery[gt_id] = int(rep["step"])
                                true_steps.append(int(rep["step"]))
            verified.append(rec)
        # metrics
        outcome_counts = defaultdict(int)
        for rec in verified:
            outcome_counts[rec["outcome"]] += 1
        true_rep = [r for r in verified if r["outcome"] == "true"]
        true_ids = set(r["gt_instance_id"] for r in true_rep)
        true_reach_ids = {gid for gid in true_ids if gid in reachable}
        verifiable = outcome_counts["true"] + outcome_counts["false"]
        steps = int(ep_record.get("episode_steps", len(common.get(ep_key, []))))
        path_length = float(ep_record.get("path_length", 0.0) or 0.0)
        cm = episode_common_metrics(common.get(ep_key, []), true_steps, budget=500)
        # fallback common rows may be keyed by record's env key too
        budget = 500
        disc_steps = sorted(discovery.get(gid) for gid in true_reach_ids)
        counts_at = {t: sum(1 for s in disc_steps if s < t) for t in (100, 200, 300, 400, 500)}
        reach_n = len(reachable)
        auc = None
        if reach_n:
            # N(t) at each integer step; carry forward after early termination naturally
            curve = np.zeros(budget + 1)
            for t in range(1, budget + 1):
                curve[t] = sum(1 for s in disc_steps if s < t)
            auc = float(curve.sum() / (budget * reach_n))
        loc_errors = [r["localization_error"] for r in true_rep
                      if r["localization_error"] is not None and np.isfinite(r["localization_error"])]
        per_episode.append(dict(
            episode_id=fixture_key, record_key=ep_key, scene=Path(ep["scene_id"]).name,
            scene_name=item["scene_name"],
            split=item["split"], target_category="chair",
            fixture_index=item["fixture_index"],
            reachable_instances=reach_n,
            unique_true_discoveries=len(true_reach_ids),
            instance_recall=(len(true_reach_ids) / reach_n) if reach_n else None,
            unique_true_all=len(true_ids),
            reports_total=len(verified),
            true_reports=outcome_counts["true"], false_reports=outcome_counts["false"],
            unknown_reports=outcome_counts["unknown"], verifiable_reports=verifiable,
            report_precision=(outcome_counts["true"] / verifiable) if verifiable else None,
            duplicate_report_events=duplicate_events,
            duplicate_report_rate=(duplicate_events / max(len(true_rep), 1)),
            localization_error_mean_m=float(np.mean(loc_errors)) if loc_errors else None,
            localization_error_median_m=float(np.median(loc_errors)) if loc_errors else None,
            discoveries_at_100=counts_at[100], discoveries_at_200=counts_at[200],
            discoveries_at_300=counts_at[300], discoveries_at_400=counts_at[400],
            discoveries_at_500=counts_at[500],
            discovery_auc=auc,
            discovery_steps=[int(s) for s in disc_steps],
            discovery_step_1=disc_steps[0] if len(disc_steps) > 0 else None,
            discovery_step_2=disc_steps[1] if len(disc_steps) > 1 else None,
            discovery_step_3=disc_steps[2] if len(disc_steps) > 2 else None,
            discoveries_per_meter=(len(true_reach_ids) / path_length) if path_length > 1e-6 else None,
            discoveries_per_100_steps=(100.0 * len(true_reach_ids) / steps) if steps else None,
            **{("common_" + k): v for k, v in cm.items()},
            redundant_search_distance_m=cm["redundant_search_distance_m"],
            repeated_observation_fraction=cm["repeated_observation_fraction"],
            steps=steps, path_length_m=path_length,
            success=ep_record.get("success"), spl=ep_record.get("spl"),
            verified_reports=verified))
    # aggregate
    def agg(key):
        vals = [r[key] for r in per_episode if r.get(key) is not None]
        return float(np.mean(vals)) if vals else None
    summary = dict(stage=stage, group=group, episodes=len(per_episode),
                   mean_reachable=agg("reachable_instances"),
                   mean_unique_discoveries=agg("unique_true_discoveries"),
                   mean_instance_recall=agg("instance_recall"),
                   mean_report_precision=agg("report_precision"),
                   mean_duplicate_rate=agg("duplicate_report_rate"),
                   mean_discovery_auc=agg("discovery_auc"),
                   mean_discoveries_per_meter=agg("discoveries_per_meter"),
                   mean_discoveries_per_100_steps=agg("discoveries_per_100_steps"),
                   mean_redundant_search_distance_m=agg("redundant_search_distance_m"),
                   mean_repeated_observation_fraction=agg("repeated_observation_fraction"),
                   mean_path_length_m=agg("path_length_m"),
                   mean_steps=agg("steps"),
                   total_true_reports=sum(r["true_reports"] for r in per_episode),
                   total_false_reports=sum(r["false_reports"] for r in per_episode),
                   total_unknown_reports=sum(r["unknown_reports"] for r in per_episode),
                   total_duplicate_events=sum(r["duplicate_report_events"] for r in per_episode),
                   total_reports=sum(r["reports_total"] for r in per_episode),
                   mean_discoveries_at_100=agg("discoveries_at_100"),
                   mean_discoveries_at_200=agg("discoveries_at_200"),
                   mean_discoveries_at_300=agg("discoveries_at_300"),
                   mean_discoveries_at_500=agg("discoveries_at_500"),
                   n_episodes_with_1st=sum(r["discovery_step_1"] is not None for r in per_episode),
                   n_episodes_with_2nd=sum(r["discovery_step_2"] is not None for r in per_episode),
                   n_episodes_with_3rd=sum(r["discovery_step_3"] is not None for r in per_episode),
                   mean_time_first=agg("discovery_step_1"),
                   mean_time_second=agg("discovery_step_2"),
                   mean_time_third=agg("discovery_step_3"),
                   per_episode=per_episode)
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_text(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", default=["multi_main"])
    ap.add_argument("--groups", nargs="+")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    import gzip
    fixture = json.loads(gzip.decompress((ROOT / "results/search_v2/hm3d_multi.json.gz").read_bytes()))
    manifest = json.loads((ROOT / "results/search_v2/multi_manifest.json").read_text())
    for stage in args.stages:
        root = ROOT / "runtime/search_v2" / stage
        if not root.exists():
            continue
        config = yaml.safe_load((next(d for d in sorted(root.iterdir()) if (d / 'hydra/.hydra/config.yaml').exists())
                                 / 'hydra/.hydra/config.yaml').read_text())
        renderer = OfflineRenderer(config)
        try:
            for d in sorted(root.iterdir()):
                if not (d / "COMPLETED.json").exists():
                    continue
                if args.groups and d.name.split("_s")[0] not in args.groups:
                    continue
                print("VERIFY_MULTI", stage, d.name, flush=True)
                out = verify_run(d, stage, d.name, fixture, manifest, renderer, force=args.force)
                print({k: out[k] for k in ("episodes", "mean_unique_discoveries", "mean_instance_recall",
                                           "mean_report_precision", "mean_discovery_auc",
                                           "mean_redundant_search_distance_m")})
        finally:
            renderer.close()


if __name__ == "__main__":
    main()
