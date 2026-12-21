#!/usr/bin/env python3
"""Offline GT verification + common metrics for single-goal search_v2 runs."""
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
from offline_verify import OfflineRenderer, verify_detection_reports, episode_for
from common_metrics import episode_common_metrics
from eval_io import load_jsonl, load_episode_records

FIXTURES = {
    "normal": ROOT / "results/fixtures/hm3d_24.json.gz",
    "miss0.2": ROOT / "results/fixtures/hm3d_24.json.gz",
    "miss0.4": ROOT / "results/fixtures/hm3d_24.json.gz",
    "holdout": ROOT / "results/search/hm3d_holdout.json.gz",
    "smoke": ROOT / "results/fixtures/hm3d_24.json.gz",
}


def close(a, b, tol=1e-6):
    return a is not None and b is not None and np.allclose(a, b, atol=tol)


def frontier_episode_metrics(rows):
    decisions = [r["decision"] for r in rows if r.get("decision")]
    out = dict(frontier_decisions=len(decisions), frontier_switches=0, frontier_holds=0,
               frontier_releases=0, release_by_geometry=0, release_by_evidence=0,
               release_by_navigation_failure=0, frontier_revisit_count=0,
               frontier_revisit_distance=0.0, frontier_reactivation_count=0,
               pointnav_reset_count=0, pointnav_reset_steps=0,
               cyclic_suppression_count=0, suppressed_skip_count=0,
               top_rank_change_count=0, actual_choice_change_count=0,
               changes_lost_by_hold=0, changes_lost_by_cycle=0,
               evidence_independent_choice_count=0, valid_search_evidence_gain=0.0,
               geometry_increment_m2=0.0, new_surface_observation=0,
               improved_surface_observation=0, repeated_surface_observation=0,
               evidence_state=dict())
    released_records = []
    prev_chosen = None
    for r in rows:
        if not r.get("decision"):
            continue
        d = r["decision"]
        chosen = d.get("chosen") or {}
        sel = d.get("selection") or {}
        reason = chosen.get("reason")
        out["frontier_switches"] += int(bool(chosen.get("switched")))
        if reason in ("hold_continued", "progress_continued") or chosen.get("hold_used"):
            out["frontier_holds"] += 1
        rel = d.get("release")
        if rel:
            out["frontier_releases"] += 1
            p = rel.get("reason") or "geometry"
            key = "release_by_" + p
            if key in out:
                out[key] += 1
            released_records.append(dict(
                track_id=rel["track_id"], xy=rel["xy"], step=rel["release_step"],
                distance=float(r.get("distance_m", 0.0)), revisited=False))
        if sel.get("selection_changed"):
            out["top_rank_change_count"] += 1
        orig = d.get("original_sort_choice") or {}
        if orig.get("xy") is not None and not close(chosen.get("xy"), orig.get("xy")):
            out["actual_choice_change_count"] += 1
        hp = d.get("hold_preview") or {}
        if (sel.get("selection_changed") and hp.get("held") and hp.get("index") not in (None, 0)
                and close(chosen.get("xy"), hp.get("xy"))):
            out["changes_lost_by_hold"] += 1
        if (sel.get("selection_changed") and chosen.get("cyclic_skipped", 0) > 0 and
                chosen.get("index_ordered") != 0):
            out["changes_lost_by_cycle"] += 1
        out["cyclic_suppression_count"] += int(chosen.get("cyclic_skipped", 0))
        out["suppressed_skip_count"] += int(chosen.get("suppressed_skipped", 0))
        out["frontier_reactivation_count"] += len(d.get("reactivations") or [])
        # Revisit: newly choosing a direction that was released earlier.
        if chosen.get("xy") is not None and not (prev_chosen is not None and
                                                 np.linalg.norm(np.asarray(chosen["xy"]) - prev_chosen) < 1e-6):
            for rec in released_records:
                if rec["revisited"]:
                    continue
                if np.linalg.norm(np.asarray(chosen["xy"], float) - np.asarray(rec["xy"], float)) <= 0.75:
                    rec["revisited"] = True
                    out["frontier_revisit_count"] += 1
                    out["frontier_revisit_distance"] += max(0.0, float(r.get("distance_m", 0.0)) - rec["distance"])
                    break
        if chosen.get("xy") is not None:
            prev_chosen = np.asarray(chosen["xy"], float)
        # Evidence-independent choice diagnostic: evidence-based selection
        # changed the top, but an explicit non-E rule (base top / unknown-only)
        # yields the same final choice.
        if sel.get("selection_changed") and not close(chosen.get("xy"), d.get("base_top_xy")):
            cf = sel.get("local_counterfactual") or {}
            unknown_top = None
            if cf.get("top_unknown_boundary_only") is not None and cf["top_unknown_boundary_only"] < len(sel.get("candidate_xy", [])):
                unknown_top = sel["candidate_xy"][cf["top_unknown_boundary_only"]]
            base_top = d.get("base_top_xy")
            if close(chosen.get("xy"), base_top) or close(chosen.get("xy"), unknown_top):
                out["evidence_independent_choice_count"] += 1
    if rows:
        out["pointnav_reset_count"] = int(rows[-1].get("pointnav_reset_count", 0))
        # cumulative reset count only; reconstruct reset steps count from booleans
        out["pointnav_reset_steps"] = int(sum(bool(r.get("pointnav_reset_now")) for r in rows))
    for r in rows:
        out["geometry_increment_m2"] += float(r.get("new_explored_area_m2", 0.0)) + float(r.get("new_surface_area_m2", 0.0))
        out["valid_search_evidence_gain"] += float(r.get("evidence_delta_2d_m2", 0.0))
        out["new_surface_observation"] += int(r.get("new_surface_voxels", 0))
        out["improved_surface_observation"] += int(r.get("improved_surface_voxels", 0))
        out["repeated_surface_observation"] += int(r.get("repeated_surface_voxels", 0))
    return out


def verify_run(run_dir, stage, group, fixture, renderer, force=False):
    cached = ROOT / "runtime/search_v2/single_verified" / stage / f"{group}.json"
    if cached.exists() and not force:
        return json.loads(cached.read_text())
    episodes = load_episode_records(run_dir)
    shard_spec = json.loads((run_dir / "shard_spec.json").read_text()) if (run_dir / "shard_spec.json").exists() else None
    lookup_fixture = fixture
    if shard_spec is not None:
        lookup_fixture = json.loads(gzip.decompress((ROOT / shard_spec["shard_fixture"]).read_bytes()))
    verify_rows = verify_detection_reports(run_dir, lookup_fixture, renderer)
    by_ep = defaultdict(list)
    for row in verify_rows:
        by_ep[row["episode_id"]].append(row)
    common = defaultdict(list)
    if (run_dir / "common_observation.jsonl").exists():
        for row in load_jsonl(run_dir / "common_observation.jsonl"):
            common[row["episode_id"]].append(row)
    sv2 = defaultdict(list)
    if (run_dir / "search_v2.jsonl").exists():
        for row in load_jsonl(run_dir / "search_v2.jsonl"):
            sv2[row["episode_id"]].append(row)
    out_eps = []
    all_keys = set(by_ep) | set(common) | set(sv2)
    for idx, ep_rec in enumerate(episodes):
        scene = ep_rec.get("scene_id")
        ep_id = str(ep_rec.get("episode_id"))
        if shard_spec is not None:
            fixture_ep = fixture["episodes"][int(shard_spec["task_indices"][idx])]
        else:
            fixture_ep = None
            for ep in fixture["episodes"]:
                if Path(ep["scene_id"]).name == Path(scene or "").name and str(ep["episode_id"]) == ep_id:
                    fixture_ep = ep
                    break
            if fixture_ep is None:
                fixture_ep = fixture["episodes"][idx]
        fixture_key = f"{fixture_ep['scene_id']}::{fixture_ep['episode_id']}"
        # Episode keys in logs use the exact scene/episode identity seen by the
        # policy environment, which equals the episode record fields.
        ep_key = f"{scene}::{ep_id}"
        if ep_key not in all_keys:
            suffix = "::" + ep_id
            base = Path(scene or "").name
            matches = [k for k in all_keys
                       if k.endswith(suffix) and Path(k.split("::")[0]).name == base]
            if matches:
                ep_key = sorted(matches)[0]
        rows = sorted(by_ep.get(ep_key, []), key=lambda r: r["frame_id"])
        hit_steps = sorted(r["frame_id"] for r in rows if r.get("hit"))
        first_hit = hit_steps[0] if hit_steps else None
        unknown_before = any((not r["aligned"]) or r.get("unknown") for r in rows
                             if first_hit is not None and r["frame_id"] < first_hit)
        first_certain = first_hit if (first_hit is not None and not unknown_before) else None
        frame_range = next((r.get("target_range_m") for r in rows if r["frame_id"] == first_hit), None)
        counts = defaultdict(int)
        for r in rows:
            for d in r.get("detections", []):
                counts[d.get("detector_label", "UNKNOWN")] += 1
        cm = episode_common_metrics(common.get(ep_key, []), hit_steps, budget=500)
        fm = frontier_episode_metrics(sv2.get(ep_key, []))
        out_eps.append(dict(
            stage=stage, group=group, episode_id=fixture_key, record_key=ep_key,
            scene=Path(fixture_ep["scene_id"]).name, target=ep_rec.get("target_category"),
            seed=ep_rec.get("seed"), success=int(float(ep_rec.get("success", 0) or 0)),
            spl=float(ep_rec.get("spl", 0.0) or 0.0),
            steps=int(ep_rec.get("episode_steps", 0)),
            path_length_m=float(ep_rec.get("path_length", 0.0) or 0.0),
            actions_stop=int(bool(ep_rec.get("actions")) and int(ep_rec["actions"][-1]) == 0),
            false_stop=int(bool(ep_rec.get("actions")) and int(ep_rec["actions"][-1]) == 0 and
                           not int(float(ep_rec.get("success", 0) or 0))),
            first_verified_detection_step=first_hit,
            first_certain_verified_step=first_certain,
            first_verified_detection_range_m=frame_range,
            hit_steps=hit_steps,
            frame_labels=[dict(frame_id=int(r["frame_id"]), aligned=bool(r["aligned"]),
                               hit=bool(r.get("hit")), unknown=bool(r.get("unknown")))
                          for r in rows],
            verified_true_detections=counts["TRUE"],
            verified_false_detections=counts["FALSE"],
            verified_unknown_detections=counts["UNKNOWN"],
            unaligned_detection_frames=sum(1 for r in rows if not r["aligned"]),
            **fm,
            **{("common_" + k): v for k, v in cm.items()},
            pointnav_reset_count_eval=(int(ep_rec.get("pointnav_reset_count_eval", 0) or 0)
                                       if "pointnav_reset_count_eval" in ep_rec else None),
            redundant_search_distance_m=cm["redundant_search_distance_m"],
            repeated_observation_fraction=cm["repeated_observation_fraction"]))
    def agg(k):
        vals = [r[k] for r in out_eps if r.get(k) is not None]
        return float(np.mean(vals)) if vals else None
    summary = dict(stage=stage, group=group, n=len(out_eps),
                   sr=agg("success"), spl=agg("spl"), steps=agg("steps"),
                   path_m=agg("path_length_m"),
                   first_verified_mean=agg("first_verified_detection_step"),
                   first_certain_mean=agg("first_certain_verified_step"),
                   first_verified_count=sum(r["first_verified_detection_step"] is not None for r in out_eps),
                   first_certain_count=sum(r["first_certain_verified_step"] is not None for r in out_eps),
                   first_range_m=agg("first_verified_detection_range_m"),
                   repeated_observation_fraction=agg("repeated_observation_fraction"),
                   redundant_search_distance_m=agg("redundant_search_distance_m"),
                   common_path_length_m=agg("common_common_path_length_m"),
                   frontier_decisions=sum(r["frontier_decisions"] for r in out_eps),
                   frontier_switches=sum(r["frontier_switches"] for r in out_eps),
                   frontier_holds=sum(r["frontier_holds"] for r in out_eps),
                   frontier_releases=sum(r["frontier_releases"] for r in out_eps),
                   release_by_geometry=sum(r["release_by_geometry"] for r in out_eps),
                   release_by_evidence=sum(r["release_by_evidence"] for r in out_eps),
                   release_by_navigation_failure=sum(r["release_by_navigation_failure"] for r in out_eps),
                   frontier_revisit_count=sum(r["frontier_revisit_count"] for r in out_eps),
                   frontier_revisit_distance=sum(r["frontier_revisit_distance"] for r in out_eps),
                   frontier_reactivation_count=sum(r["frontier_reactivation_count"] for r in out_eps),
                   pointnav_reset_count=sum(r["pointnav_reset_count"] for r in out_eps),
                   pointnav_reset_count_eval=sum(r["pointnav_reset_count_eval"] or 0 for r in out_eps),
                   cyclic_suppression_count=sum(r["cyclic_suppression_count"] for r in out_eps),
                   top_rank_change_count=sum(r["top_rank_change_count"] for r in out_eps),
                   actual_choice_change_count=sum(r["actual_choice_change_count"] for r in out_eps),
                   changes_lost_by_hold=sum(r["changes_lost_by_hold"] for r in out_eps),
                   changes_lost_by_cycle=sum(r["changes_lost_by_cycle"] for r in out_eps),
                   evidence_independent_choice_count=sum(r["evidence_independent_choice_count"] for r in out_eps),
                   valid_search_evidence_gain=float(np.mean([r["valid_search_evidence_gain"] for r in out_eps])) if out_eps else None,
                   geometry_increment_m2=float(np.mean([r["geometry_increment_m2"] for r in out_eps])) if out_eps else None,
                   new_surface_observation=sum(r["new_surface_observation"] for r in out_eps),
                   improved_surface_observation=sum(r["improved_surface_observation"] for r in out_eps),
                   repeated_surface_observation=sum(r["repeated_surface_observation"] for r in out_eps),
                   per_episode=out_eps)
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_text(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", default=["normal"])
    ap.add_argument("--groups", nargs="+")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    for stage in args.stages:
        root = ROOT / "runtime/search_v2" / stage
        if not root.exists():
            continue
        fixture = json.loads(gzip.decompress(FIXTURES[stage].read_bytes()))
        dirs = [d for d in sorted(root.iterdir()) if (d / "COMPLETED.json").exists()]
        cfg_dirs = [d for d in dirs if (d / "hydra/.hydra/config.yaml").exists()]
        if not cfg_dirs:
            continue
        config = yaml.safe_load((cfg_dirs[0] / "hydra/.hydra/config.yaml").read_text())
        renderer = OfflineRenderer(config)
        try:
            for d in dirs:
                if args.groups and d.name.split("_s")[0] not in args.groups:
                    continue
                print("VERIFY_SINGLE", stage, d.name, flush=True)
                out = verify_run(d, stage, d.name, fixture, renderer, force=args.force)
                print({k: out[k] for k in ("n", "sr", "spl", "first_verified_count",
                                           "repeated_observation_fraction",
                                           "redundant_search_distance_m")})
        finally:
            renderer.close()


if __name__ == "__main__":
    main()
