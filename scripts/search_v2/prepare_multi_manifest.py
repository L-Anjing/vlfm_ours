#!/usr/bin/env python3
"""Freeze deterministic minimal multi-instance (chair) tasks offline.

Reachability is evaluated per start pose with the HM3D navmesh and official
view_points.  No online module imports this file or its GT fields.
"""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data/datasets/objectnav/hm3d/v1/val/content"
OUT = ROOT / "results/search_v2"
REACH_LIMIT = 40.0  # geodesic metres from start to a navigable view point


def scene_shard_goals():
    result = {}
    shared = None
    for p in sorted(BASE.glob("*.json.gz")):
        data = json.loads(gzip.decompress(p.read_bytes()))
        if shared is None:
            shared = {k: v for k, v in data.items() if k not in ("episodes", "goals_by_category")}
        for e in data["episodes"]:
            scene = e["scene_id"]
            if not (ROOT / "data/scene_datasets" / scene).exists():
                continue
            entry = result.setdefault(scene, dict(shard=p.name, data=data, episodes=[]))
            entry["episodes"].append(e)
    return result, shared


def main():
    if (OUT / "hm3d_multi.json.gz").exists() or (OUT / "multi_manifest.json").exists():
        raise SystemExit("Refusing to replace frozen search_v2 multi-instance manifest")
    import habitat_sim
    scenes, shared = scene_shard_goals()
    goal_counts = {}
    for scene, entry in scenes.items():
        key = Path(scene).name + "_chair"
        goals = entry["data"]["goals_by_category"].get(key, [])
        if goals:
            goal_counts[scene] = len(goals)
    ranked = sorted(goal_counts, key=lambda s: (-goal_counts[s], s))
    chosen_scenes = ranked[:10]
    main_scenes, holdout_scenes = chosen_scenes[:8], chosen_scenes[8:10]
    (OUT).mkdir(parents=True, exist_ok=True)
    episodes, manifest, goals_by_category = [], [], {}
    selected_by_scene = {}
    for scene in chosen_scenes:
        entry = scenes[scene]
        data = entry["data"]
        key = Path(scene).name + "_chair"
        goals = data["goals_by_category"][key]
        goals_by_category[key] = goals
        sim_cfg = habitat_sim.SimulatorConfiguration()
        sim_cfg.scene_id = str((ROOT / "data/scene_datasets" / scene).resolve())
        sim_cfg.scene_dataset_config_file = str(
            (ROOT / "data/scene_datasets/hm3d/hm3d_annotated_basis.scene_dataset_config.json").resolve())
        sim_cfg.gpu_device_id = 0
        sim_cfg.enable_physics = False
        agent_cfg = habitat_sim.agent.AgentConfiguration()
        sim = habitat_sim.Simulator(habitat_sim.Configuration(sim_cfg, [agent_cfg]))
        try:
            pf = sim.pathfinder
            if not pf.is_loaded:
                raise RuntimeError(f"navmesh not loaded: {scene}")
            # Precompute navigable view points per goal.
            goal_vps = []
            for g in goals:
                vps = []
                for vp in g.get("view_points", []):
                    pos = np.asarray(vp["agent_state"]["position"], dtype=np.float32)
                    if pf.is_navigable(pos):
                        vps.append((float(vp.get("iou", 0.0)), pos))
                vps.sort(key=lambda x: -x[0])
                goal_vps.append((int(g["object_id"]), vps))
            starts = []
            seen_xy = set()
            for e in entry["episodes"]:
                sp = e["start_position"]
                key_xy = (round(sp[0], 2), round(sp[2], 2))
                if key_xy in seen_xy:
                    continue
                seen_xy.add(key_xy)
                starts.append((e, key_xy))
            picked = []
            for e, key_xy in starts:
                if len(picked) >= 3:
                    break
                sp = np.asarray(e["start_position"], dtype=np.float32)
                if not pf.is_navigable(sp):
                    snapped = pf.snap_point(sp)
                    if not np.all(np.isfinite(snapped)):
                        continue
                    sp = snapped
                if any(np.linalg.norm(sp[[0, 2]] - np.asarray(p["start_position"], float)[[0, 2]]) < 1.5
                       for p in picked):
                    continue
                reachable = []
                for oid, vps in goal_vps:
                    ok = False
                    for _, vp in vps:
                        path = habitat_sim.ShortestPath()
                        path.requested_start = sp
                        path.requested_end = vp
                        found = pf.find_path(path)
                        d = float(path.geodesic_distance) if found else float("inf")
                        if np.isfinite(d) and d <= REACH_LIMIT:
                            ok = True
                            break
                    if ok:
                        reachable.append(oid)
                if len(reachable) >= 2:
                    picked.append(dict(source_episode=e, start_position=[float(v) for v in sp],
                                       start_rotation=[float(v) for v in e["start_rotation"]],
                                       reachable=reachable))
        finally:
            sim.close()
        selected_by_scene[scene] = picked
        for item in picked:
            e = item["source_episode"]
            ep = dict(
                episode_id=str(len(episodes)), scene_id=scene,
                scene_dataset_config=e.get("scene_dataset_config"),
                additional_obj_config_paths=e.get("additional_obj_config_paths", []),
                start_position=item["start_position"],
                start_rotation=item["start_rotation"],
                info={}, goals=[], start_room=None, shortest_paths=None,
                object_category="chair")
            episodes.append(ep)
            manifest.append(dict(
                fixture_index=len(episodes) - 1,
                scene=scene, scene_name=Path(scene).name.replace(".basis.glb", ""),
                start_position=ep["start_position"], start_rotation=ep["start_rotation"],
                target_category="chair",
                reachable_target_ids=sorted(item["reachable"]),
                reachable_count=len(item["reachable"]),
                scene_chair_goal_count=len(goals),
                split="main" if scene in main_scenes else "holdout"))
        print(scene, len(goals), "goals ->", len(picked), "starts",
              [len(x["reachable"]) for x in picked], flush=True)
    result = dict(shared)
    result.update(episodes=episodes, goals_by_category=goals_by_category,
                  content_scenes_path="{data_path}/no_external_content/{scene}.json.gz")
    blob = gzip.compress(json.dumps(result).encode(), mtime=0)
    (OUT / "hm3d_multi.json.gz").write_bytes(blob)
    spec = dict(
        name="search_v2_multi_instance_chair",
        category="chair", budget=500, seed=100,
        reachability_rule=f"at least one navigable official view_point with finite geodesic distance <= {REACH_LIMIT} m from episode start",
        selection="10 highest-chair-count HM3D val scenes; 8 main scenes x up to 3 deterministic starts; 2 held-out scenes x up to 3 starts; starts at least 1.5 m apart; no policy outcomes used",
        main_scenes=main_scenes, holdout_scenes=holdout_scenes,
        episodes=manifest,
        fixture_sha256=hashlib.sha256(blob).hexdigest(),
        fixture="results/search_v2/hm3d_multi.json.gz")
    (OUT / "multi_manifest.json").write_text(json.dumps(spec, indent=2))
    print("frozen", len(episodes), "tasks", len(main_scenes), "main scenes", len(holdout_scenes), "holdout scenes")
    print("main tasks", sum(x["split"] == "main" for x in manifest),
          "holdout tasks", sum(x["split"] == "holdout" for x in manifest),
          "mean reachable", float(np.mean([x["reachable_count"] for x in manifest])))


if __name__ == "__main__":
    main()
