#!/usr/bin/env python3
"""Offline surface-aware Q/E quality analysis along recorded trajectories.

Replays the surface observation model on RGB-D rendered at recorded poses
(validated by RGB samples) and evaluates target-surface Q/E using GT semantics
only offline.  For original baseline trajectories this is a counterfactual
surface-evidence representation along the same poses; for V2 methods it tracks
the same online representation.
"""
import argparse
import base64
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/search_v2"))
from vlfm.mapping.base_map import BaseMap
from vlfm.search_v2.config import SearchV2Config
from vlfm.search_v2.surface_evidence import SurfaceSearchEvidence, quality_from_geometry
from search_truth import checked_render
from offline_verify import OfflineRenderer
from eval_io import load_jsonl

FIXTURES = {
    "normal": ROOT / "results/fixtures/hm3d_24.json.gz",
    "holdout": ROOT / "results/search/hm3d_holdout.json.gz",
    "smoke": ROOT / "results/fixtures/hm3d_24.json.gz",
    "miss0.2": ROOT / "results/fixtures/hm3d_24.json.gz",
    "miss0.4": ROOT / "results/fixtures/hm3d_24.json.gz",
}
TERMS = {
    "q": ([0.0, 1e-9, 0.1, 0.25, 0.5], [1e-9, 0.1, 0.25, 0.5, 1.0001]),
    "distance_m": ([0, 1, 2, 3, 4], [1, 2, 3, 4, 5.2]),
    "angle_deg": ([0, 13, 26], [13, 26, 40]),
    "e_before": ([0.0, 0.01, 0.2, 0.5, 0.8], [0.01, 0.2, 0.5, 0.8, 1.0001]),
    "visible_fraction": ([0, 0.001, 0.003, 0.01], [0.001, 0.003, 0.01, 1.0]),
}


def pose_matrix(row, height):
    x, y, yaw = row["pose"]
    c, s = np.cos(yaw), np.sin(yaw)
    p = np.eye(4)
    p[:2, :2] = [[c, -s], [s, c]]
    p[:3, 3] = [x, y, height]
    return p


def find_episode(fixture, scene, ep_id, idx):
    for ep in fixture["episodes"]:
        if Path(ep["scene_id"]).name == Path(scene or "").name and str(ep["episode_id"]) == str(ep_id):
            return ep
    return fixture["episodes"][idx]


def surface_config_for(group):
    mapping = {
        "A": "accumulated", "G": "accumulated", "F": "accumulated", "E": "accumulated",
        "D": "binary", "C": "off", "B": "off",
        "M4": "accumulated", "M2": "binary", "M1": "off", "M0": "off",
    }
    mode = mapping.get(group, "accumulated")
    if mode == "off":
        mode = "accumulated"  # evaluation representation remains defined for geometry-only baselines
    return SearchV2Config(evidence=mode, pixel_stride=3)


def evaluate_episode(renderer, ep, rows, frame_labels, surface_cfg, sensor, target_ids, first_hit):
    hfov = float(sensor["hfov"])
    w, h = int(sensor["width"]), int(sensor["height"])
    fy = 320 / np.tan(np.deg2rad(39.5)) if False else w / (2 * np.tan(np.deg2rad(hfov / 2)))
    fx = fy
    near, far = 0.5, 5.0
    camera_height = float(sensor["position"][1])
    grid = BaseMap(size=1000, pixels_per_meter=20)
    surface = SurfaceSearchEvidence(grid, surface_cfg)
    labels = {int(f["frame_id"]): f for f in frame_labels}
    details = []
    for row in sorted(rows, key=lambda r: int(r["step"])):
        step = int(row["step"])
        rgb_b64 = row.get("rgb_samples")
        if not rgb_b64:
            continue
        rgb8 = np.frombuffer(base64.b64decode(rgb_b64), np.uint8).reshape(8, 8, 3)
        pose = pose_matrix(row, camera_height)
        obs, aligned, recovered = checked_render(renderer, ep, pose, rgb8)
        if not aligned:
            continue
        depth_metric = np.asarray(obs["depth_eval"], float)
        raw = np.clip((depth_metric - near) / (far - near), 0.0, 1.0).astype(np.float32)
        raw[(~np.isfinite(depth_metric)) | (depth_metric <= 0) | (depth_metric >= far)] = 1.0
        sem = np.asarray(obs["semantic_eval"]).astype(np.int64)
        v, u = np.nonzero(np.isin(sem, list(target_ids)))
        visible = len(u) >= 25
        stats = None
        if visible:
            take = np.linspace(0, len(u) - 1, min(200, len(u))).astype(int)
            uu, vv = u[take], v[take]
            d = depth_metric[vv, uu]
            ok = np.isfinite(d) & (d > near) & (d < far)
            if ok.any():
                uu, vv, d = uu[ok], vv[ok], d[ok]
                cam = np.stack([d, -(uu - w // 2) * d / fx, -(vv - h // 2) * d / fy], axis=1)
                world = cam @ pose[:3, :3].T + pose[:3, 3]
                q_vals = quality_from_geometry(cam, near, far, fx, fy, w // 2, h // 2,
                                               far_fraction=surface_cfg.far_fraction)
                e_before, _ = surface.values_for_world(world[:, :2], world[:, 2])
                dist = np.linalg.norm(cam, axis=1)
                angle = np.degrees(np.abs(np.arctan2(cam[:, 1], cam[:, 0])))
                q_mean = float(q_vals.mean()) if len(q_vals) else 0.0
                stats = dict(
                    step=step, q_mean=q_mean, q_zero_fraction=float(np.mean(q_vals <= 1e-9)),
                    e_before_mean=float(e_before.mean()), e_after_mean=None,
                    distance_m=float(np.median(dist)), angle_deg=float(np.median(angle)),
                    visible_fraction=float(len(u) / float(w * h)),
                    target_pixels=int(len(u)), q=q_vals, e_before=e_before)
        surface.observe(raw, pose, near, far, fx, fy, detector_ok=True,
                        frame_id=step, episode_id=str(row.get("episode_id")))
        if stats is not None:
            # Lookup E after this observation update at same target world points.
            # Recompute world from sampled geometry stored above.
            # (stored q/e arrays; recompute world cheaply from same pixels)
            uu2 = None
            # recompute deterministically
            take = np.linspace(0, len(u) - 1, min(200, len(u))).astype(int)
            uu, vv = u[take], v[take]
            d = depth_metric[vv, uu]
            ok = np.isfinite(d) & (d > near) & (d < far)
            if ok.any():
                uu, vv, d = uu[ok], vv[ok], d[ok]
                cam = np.stack([d, -(uu - w // 2) * d / fx, -(vv - h // 2) * d / fy], axis=1)
                world = cam @ pose[:3, :3].T + pose[:3, 3]
                e_after, _ = surface.values_for_world(world[:, :2], world[:, 2])
                stats["e_after_mean"] = float(e_after.mean())
                stats["e_after"] = e_after
            else:
                stats["e_after_mean"] = 0.0
                stats["e_after"] = np.zeros(0)
            lab = labels.get(step, {})
            stats.update(hit=bool(lab.get("hit", False)),
                         unknown=bool(lab.get("unknown", False)),
                         aligned=bool(lab.get("aligned", True)))
        details.append(stats)
    return details


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="normal")
    ap.add_argument("--groups", nargs="+", default=["A", "G"])
    ap.add_argument("--out", default=str(ROOT / "runtime/search_v2/analysis"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fixture = json.loads(gzip.decompress(FIXTURES[args.stage].read_bytes()))
    sensor_cfg = None
    rows_all = []
    summary = {}
    renderer = None
    for group in args.groups:
        run_dir = ROOT / "runtime/search_v2" / args.stage / group
        verified_path = ROOT / "runtime/search_v2/single_verified" / args.stage / f"{group}.json"
        if not (run_dir / "COMPLETED.json").exists() or not verified_path.exists():
            print("SKIP", group, "missing run/verification")
            continue
        verified = json.loads(verified_path.read_text())
        per_ep_verified = {}
        for v in verified["per_episode"]:
            if v.get("record_key"):
                per_ep_verified[v["record_key"]] = v
            per_ep_verified[v["episode_id"]] = v
        common = defaultdict(list)
        for row in load_jsonl(run_dir / "common_observation.jsonl"):
            common[row["episode_id"]].append(row)
        episodes = load_jsonl(run_dir / "episodes.jsonl")
        config = yaml.safe_load((run_dir / "hydra/.hydra/config.yaml").read_text())
        if renderer is None:
            renderer = OfflineRenderer(config)
        sensor = config["habitat"]["simulator"]["agents"]["main_agent"]["sim_sensors"]["rgb_sensor"]
        cfg = surface_config_for(group)
        bins = {term: [dict(frames=0, hits=0, unknown=0, zero_q=0) for _ in lo_list]
                for term, (lo_list, _) in TERMS.items()}
        group_details = []
        first_hit_stats = []
        for idx, er in enumerate(episodes):
            ep = find_episode(fixture, er.get("scene_id"), er.get("episode_id"), idx)
            suffix = "::" + str(ep["episode_id"])
            base = Path(ep["scene_id"]).name
            matches = [k for k in common if k.endswith(suffix) and Path(k.split("::")[0]).name == base]
            if not matches:
                continue
            actual_key = sorted(matches)[0]
            ver = per_ep_verified.get(actual_key)
            if ver is None:
                fixture_key = f"{ep['scene_id']}::{ep['episode_id']}"
                ver = per_ep_verified.get(fixture_key)
            if ver is None:
                continue
            target_ids = {int(g["object_id"]) for g in
                          fixture["goals_by_category"][Path(ep["scene_id"]).name + "_" + ep["object_category"]]}
            details = evaluate_episode(renderer, ep, common[actual_key], ver.get("frame_labels", []),
                                       cfg, sensor, target_ids, ver.get("first_verified_detection_step"))
            first_hit_step = ver.get("first_verified_detection_step")
            first_stats = next((d for d in details if d and d["step"] == first_hit_step), None)
            for d in details:
                if not d:
                    continue
                row = dict(group=group, episode=actual_key, target=ep["object_category"], **{
                    k: d[k] for k in ("step", "q_mean", "q_zero_fraction", "e_before_mean",
                                      "e_after_mean", "distance_m", "angle_deg", "visible_fraction",
                                      "target_pixels", "hit", "unknown")})
                group_details.append(row)
                if d.get("unknown"):
                    # unknown verifier labels excluded from rate denominators
                    values = {
                        "q": d["q_mean"], "distance_m": d["distance_m"],
                        "angle_deg": d["angle_deg"], "e_before": d["e_before_mean"],
                        "visible_fraction": d["visible_fraction"]}
                    for term, (lo_list, hi_list) in TERMS.items():
                        val = values[term]
                        for bi, (lo, hi) in enumerate(zip(lo_list, hi_list)):
                            if lo <= val < hi:
                                bins[term][bi]["unknown"] += 1
                                break
                    continue
                values = {"q": d["q_mean"], "distance_m": d["distance_m"],
                          "angle_deg": d["angle_deg"], "e_before": d["e_before_mean"],
                          "visible_fraction": d["visible_fraction"]}
                for term, (lo_list, hi_list) in TERMS.items():
                    val = values[term]
                    for bi, (lo, hi) in enumerate(zip(lo_list, hi_list)):
                        if lo <= val < hi:
                            bins[term][bi]["frames"] += 1
                            bins[term][bi]["hits"] += int(bool(d["hit"]))
                            bins[term][bi]["zero_q"] += int(d["q_mean"] <= 1e-9)
                            break
            if first_stats is not None:
                first_hit_stats.append(dict(
                    episode=actual_key, target=ep["object_category"],
                    first_hit_step=first_hit_step, q_mean=first_stats["q_mean"],
                    q_zero=bool(first_stats["q_mean"] <= 1e-9),
                    e_before=first_stats["e_before_mean"],
                    e_after=first_stats["e_after_mean"],
                    distance_m=first_stats["distance_m"], angle_deg=first_stats["angle_deg"]))
        # summarize bins and first-hit quality
        for term, data in bins.items():
            lo_list, hi_list = TERMS[term]
            for bi, (lo, hi) in enumerate(zip(lo_list, hi_list)):
                d = data[bi]
                hit_rate = (d["hits"] / d["frames"]) if d["frames"] else None
                rows_all.append(dict(
                    stage=args.stage, group=group, term=term, bin_low=lo, bin_high=hi,
                    frames=d["frames"], hits=d["hits"], hit_rate=hit_rate,
                    unknown_frames=d["unknown"], zero_q_frames=d["zero_q"]))
        summary[group] = dict(
            episodes=len(first_hit_stats),
            verified_first_hit_frames=len(first_hit_stats),
            first_hit_q_zero_count=sum(1 for s in first_hit_stats if s["q_zero"]),
            first_hit_q_mean=float(np.mean([s["q_mean"] for s in first_hit_stats])) if first_hit_stats else None,
            first_hit_e_before_mean=float(np.mean([s["e_before"] for s in first_hit_stats])) if first_hit_stats else None,
            first_hit_e_before_low_fraction=float(np.mean([s["e_before"] < 0.2 for s in first_hit_stats])) if first_hit_stats else None,
            first_hit_distance_mean=float(np.mean([s["distance_m"] for s in first_hit_stats])) if first_hit_stats else None,
            first_hit_angle_mean=float(np.mean([s["angle_deg"] for s in first_hit_stats])) if first_hit_stats else None,
            first_hit_q_zero_episodes=[s["episode"] for s in first_hit_stats if s["q_zero"]],
            first_hit_details=first_hit_stats,
            per_frame_count=len(group_details))
        with (out / f"evidence_quality_{group}_frames.jsonl").open("w") as f:
            for r in group_details:
                f.write(json.dumps(r) + "\n")
        print("EVIDENCE_QUALITY", args.stage, group, json.dumps({k: summary[group][k] for k in (
            "verified_first_hit_frames", "first_hit_q_zero_count", "first_hit_q_mean",
            "first_hit_e_before_mean", "first_hit_e_before_low_fraction")}), flush=True)
    if renderer is not None:
        renderer.close()
    (out / "evidence_quality_summary.json").write_text(json.dumps(summary, indent=2))
    with (out / "evidence_quality_raw.csv").open("w", newline="") as f:
        if rows_all:
            w = csv.DictWriter(f, fieldnames=list(rows_all[0].keys()))
            w.writeheader()
            w.writerows(rows_all)


if __name__ == "__main__":
    main()
