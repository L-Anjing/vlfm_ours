#!/usr/bin/env python3
"""One real Habitat episode with a frozen exploration policy and selected nav backend.

Default backend is the untouched PointNav path.  astar_lookahead switches only
the navigation backend; Frontier generation and selection are unchanged.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts/nav_backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts/nav_backend"))
TMP = ROOT / "runtime/nav_backend"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, required=True)
    ap.add_argument("--backend", choices=["pointnav", "astar_lookahead", "scan_planner",
                                          "scan_planner_lidar"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--video-out", default=None)
    ap.add_argument("--fixture", default=str(ROOT / "results/fixtures/hm3d_24.json.gz"))
    ap.add_argument("--base-config", default=str(TMP / "base_config.yaml"))
    ap.add_argument("--fps", type=int, default=8)
    args = ap.parse_args()

    out = Path(args.out).resolve()
    out.relative_to(ROOT)
    if (out / "episode.json").exists():
        raise SystemExit(f"Refusing to overwrite completed run {out}")
    out.mkdir(parents=True, exist_ok=True)
    base_config = Path(args.base_config).resolve()

    # Explicit switch: policy config field + env fallback; all other switches off.
    os.environ["VLFM_NAV_BACKEND"] = args.backend
    os.environ.pop("SEARCH_V2_CONFIG", None)
    os.environ.pop("SEARCH_SETTINGS", None)
    os.environ.pop("OBJECT_BAYES_MODE", None)
    os.environ["BAMOS_MODE"] = "baseline"
    os.environ["BAMOS_MISS_RATE"] = "0"
    os.environ["OBJECT_ERROR_CONDITION"] = "normal"
    os.environ["BAMOS_SEED"] = "100"
    os.environ["BAMOS_OUTPUT"] = str(out)
    for key, default in (("GROUNDING_DINO_PORT", "12181"), ("BLIP2ITM_PORT", "12182"),
                         ("SAM_PORT", "12183"), ("YOLOV7_PORT", "12184")):
        os.environ.setdefault(key, default)

    import numpy as np
    import torch
    import cv2
    from omegaconf import OmegaConf
    from habitat.config.default import patch_config
    from habitat_baselines.common.tensor_dict import TensorDict
    import vlfm.run  # noqa: register habitat configs
    import habitat
    from vlfm.policy.habitat_policies import HabitatITMPolicyV2
    from vlfm.policy.base_objectnav_policy import BaseObjectNavPolicy
    from vlfm.bamos.object_eval_capture import DetectionEvaluationCapture
    from vlfm.search_v2.common_obs import CommonObservationTracker
    from vlfm.vlm.sam import MobileSAMClient
    from vlfm.mapping.object_point_cloud_map import ObjectPointCloudMap
    from render import render_panel

    torch.set_num_threads(1)
    cv2.setNumThreads(1)

    # N2-L (LiDAR input) branch: add the read-only MID-360-like simulated
    # LiDAR depth views from vlfm.lidar.sensor to the Habitat sim rig.  Only
    # the scan_planner_lidar backend activates this; N0/N1/N2 unchanged.
    lidar_sensor = None
    lidar_tf = None
    if args.backend == "scan_planner_lidar":
        from vlfm.lidar.sensor import Sensor as _LidarSensor, tf as _lidar_tf
        from habitat.sims.habitat_simulator.habitat_simulator import HabitatSim
        lidar_sensor = _LidarSensor()
        lidar_tf = _lidar_tf
        _orig_create_sim_config = HabitatSim.create_sim_config

        def _lidar_rig(self, suite, _orig=_orig_create_sim_config,
                       _sensor=lidar_sensor):
            sim_cfg = _orig(self, suite)
            agent = sim_cfg.agents[0]
            agent.sensor_specifications = (
                list(agent.sensor_specifications) + _sensor.specs())
            return sim_cfg

        HabitatSim.create_sim_config = _lidar_rig

    fixture = json.loads(__import__("gzip").decompress(Path(args.fixture).read_bytes()))
    ep_fixture = fixture["episodes"][args.task]

    cfg = OmegaConf.load(base_config)
    cfg.habitat.dataset.data_path = str(Path(args.fixture).resolve())
    cfg.habitat.dataset.split = "val"
    cfg.habitat.environment.max_episode_steps = int(args.max_steps)
    cfg.habitat_baselines.eval.video_option = []
    cfg.habitat_baselines.rl.policy.nav_backend = args.backend
    try:
        cfg.habitat.simulator.agents.main_agent.sim_sensors.pop("semantic_sensor", None)
    except Exception:
        pass
    cfg = patch_config(cfg)

    random.seed(100)
    np.random.seed(100)
    torch.manual_seed(100)
    env = habitat.Env(cfg)
    env.seed(100)
    episode = next(
        ep for ep in env.episodes
        if Path(ep.scene_id).name == Path(ep_fixture["scene_id"]).name
        and str(ep.episode_id) == str(ep_fixture["episode_id"]))
    env.current_episode = episode
    ep_key = f"{episode.scene_id}::{episode.episode_id}"
    os.environ["BAMOS_EPISODE_KEY"] = ep_key

    # Evaluation-only telemetry hooks (identical for both backends; no GT online).
    capture = DetectionEvaluationCapture(out)
    common = CommonObservationTracker(out)
    original_pre = BaseObjectNavPolicy._pre_step

    def pre_hook(self, observations, masks):
        original_pre(self, observations, masks)
        key = os.environ.get("BAMOS_EPISODE_KEY", "unassigned")
        step = int(self._num_steps)
        if getattr(self, "_nav_cap_key", None) != (key, step):
            self._nav_cap_key = (key, step)
            rgb, depth, pose, near, far, fx, fy = self._observations_cache["object_map_rgbd"][0]
            capture.begin(key, step, (rgb, depth, pose, near, far, fx, fy),
                          self._target_object)
            common.observe(key, step,
                           self._observations_cache.get("bamos_raw_depth", depth),
                           pose, near, far, fx, fy,
                           self._observations_cache["robot_xy"], rgb=rgb)

    BaseObjectNavPolicy._pre_step = pre_hook
    original_segment = MobileSAMClient.segment_bbox

    def segment_hook(self, image, bbox):
        mask = original_segment(self, image, bbox)
        capture.mask(image, bbox, mask)
        return mask

    MobileSAMClient.segment_bbox = segment_hook
    original_cloud = ObjectPointCloudMap.update_map

    def cloud_hook(self, *a, **kw):
        cloud = original_cloud(self, *a, **kw)
        capture.cloud(cloud if cloud is not None else self.last_observation_cloud)
        return cloud

    ObjectPointCloudMap.update_map = cloud_hook

    obs = env.reset()
    policy = HabitatITMPolicyV2.from_config(cfg)
    policy.eval()
    if getattr(policy, "_nav_backend_name", "pointnav") != args.backend:
        raise RuntimeError(f"backend switch failed: {policy._nav_backend_name} != {args.backend}")

    video_writer = None
    if args.video_out:
        vp = Path(args.video_out).resolve()
        vp.parent.mkdir(parents=True, exist_ok=True)
        if vp.exists():
            raise SystemExit(f"Refusing to overwrite video {vp}")
        video_writer = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"mp4v"),
                                       float(args.fps), (800, 480))
        if not video_writer.isOpened():
            raise RuntimeError("MP4 encoder unavailable")

    def robot_from_obs(o):
        gps = np.asarray(o["gps"]).reshape(-1)
        xy = np.array([float(gps[0]), -float(gps[1])], float)
        heading = float(np.asarray(o["compass"]).reshape(-1)[0])
        return xy, heading

    trajectory = []
    positions = []
    records = []
    actions = []
    collisions = []
    modes = []
    timings = []
    lidar_times = []
    xy, heading = robot_from_obs(obs)
    positions.append(xy.copy())
    trajectory.append(xy.copy())
    tele_path = out / "telemetry.jsonl"
    start_time = time.time()
    with tele_path.open("w") as tele_f:
        for t in range(int(args.max_steps)):
            if video_writer is not None:
                if not trajectory or not np.allclose(trajectory[-1], xy):
                    trajectory.append(xy.copy())
            rgb_obs = np.asarray(obs["rgb"]).copy()
            inp = TensorDict({
                k: torch.as_tensor(np.array(obs[k]), device="cuda").unsqueeze(0)
                for k in ("rgb", "depth", "objectgoal", "gps", "compass", "heading")
            })
            masks = torch.tensor([[t > 0]], dtype=torch.bool, device="cuda")
            lidar_ms = 0.0
            if lidar_sensor is not None:
                lidar_t0 = time.perf_counter()
                try:
                    sim_obs = env.sim._prev_sim_obs
                    depths = np.stack([sim_obs["mid_" + str(k)] for k in range(5)])
                except Exception as exc:
                    raise RuntimeError(
                        f"LiDAR simulated depth views unavailable at step {t}: {exc}")
                ranges = lidar_sensor.measure(depths, t)
                base = lidar_tf(x=float(xy[0]), y=float(xy[1]), z=0.0,
                                yaw=float(heading))
                lidar_pts = lidar_sensor.points(
                    ranges, t, coordinate="world", base=base)
                policy.set_lidar_points(lidar_pts)
                lidar_ms = time.perf_counter() - lidar_t0
                lidar_times.append(lidar_ms)
            t0 = time.perf_counter()
            result = policy.act(inp, None, None, masks)
            latency = time.perf_counter() - t0
            action = int(result.actions.reshape(-1)[0].item())
            mode = getattr(policy, "_objectnav_mode", "unknown")
            tele = dict(getattr(policy, "_last_nav_telemetry", None) or {})
            frontiers = np.asarray(getattr(policy, "_last_frontiers", np.zeros((0, 2))),
                                   float).reshape(-1, 2)
            capture.finish(policy, (policy._last_goal if mode == "navigate" else None), latency)
            obs = env.step(action)
            collided = bool(env.sim.previous_step_collided) if action == 1 else False
            next_xy, _ = robot_from_obs(obs)
            positions.append(next_xy.copy())
            action_name = {0: "STOP", 1: "MOVE_FORWARD", 2: "TURN_LEFT",
                           3: "TURN_RIGHT"}.get(action, "UNKNOWN")
            rec = dict(
                step=t, backend=args.backend, mode=mode, action=action,
                action_name=action_name, collision=collided,
                pose=[float(xy[0]), float(xy[1])],
                heading=float(heading), next_pose=[float(next_xy[0]), float(next_xy[1])],
                step_displacement_m=float(np.linalg.norm(next_xy - xy)),
                frontiers=frontiers.tolist() if mode == "explore" else [],
                nav=tele,
                latency_s=latency,
                lidar_ms=lidar_ms,
                episode_over=bool(env.episode_over),
            )
            tele_f.write(json.dumps(rec, allow_nan=False) + "\n")
            records.append(rec)
            actions.append(action)
            collisions.append(collided)
            modes.append(mode)
            timings.append(latency)
            if args.backend.startswith("scan_planner"):
                print(
                    "SCAN_STEP step={} mode={} action={} scan_step_ms={:.2f} "
                    "map_ms={:.2f} plan_ms={:.2f} traj_pts={} timeout={} "
                    "unreachable={} plan_count={} replan_count={} "
                    "cloud_source={} low_pts={} lidar_ms={:.2f}".format(
                        t, mode, action_name,
                        float(tele.get("scan_step_ms", 0.0)),
                        float(tele.get("scan_map_ms", 0.0)),
                        float(tele.get("scan_plan_ms", 0.0)),
                        int(tele.get("trajectory_points", 0)),
                        bool(tele.get("scan_plan_timeout", False) or tele.get("scan_ack_timeout", False)),
                        int(tele.get("scan_unreachable_count", 0)),
                        int(tele.get("plan_count", 0)),
                        int(tele.get("replan_count", 0)),
                        tele.get("cloud_source",
                                 "lidar" if args.backend == "scan_planner_lidar" else "rgbd"),
                        int(tele.get("cloud_low_points", 0)),
                        lidar_ms * 1000.0),
                    flush=True)
            if video_writer is not None:
                view_tele = dict(tele)
                view_tele.setdefault("action", action)
                view_tele.setdefault("action_name", action_name)
                if args.backend == "pointnav":
                    backend_label = "N0 PointNav"
                elif args.backend == "astar_lookahead":
                    backend_label = "N1 A* Lookahead"
                elif args.backend == "scan_planner_lidar":
                    backend_label = "N2-L SCAN-LiDAR"
                else:
                    backend_label = "N2 SCAN-Planner"
                frame = render_panel(
                    rgb_obs, policy._obstacle_map, view_tele,
                    frontiers if mode == "explore" else [], trajectory,
                    xy, heading, backend_label,
                    t, mode, collided)
                video_writer.write(frame)
            xy, heading = next_xy, float(np.asarray(obs["compass"]).reshape(-1)[0])
            if env.episode_over:
                break
    if video_writer is not None:
        video_writer.release()
    metrics = env.get_metrics()
    env.close()

    path_length = float(sum(float(np.linalg.norm(positions[k + 1] - positions[k]))
                            for k in range(len(positions) - 1)))
    nav_backend_obj = getattr(policy, "_nav_backend_obj", None)
    nav_summary = None
    if nav_backend_obj is not None and args.backend.startswith("scan_planner"):
        nav_summary = dict(nav_backend_obj.summary_fields())
        # Per-Habitat-step latency means from recorded telemetry (a single
        # policy step may try multiple frontier candidates internally).
        step_tele = [r["nav"] for r in records
                     if isinstance(r.get("nav"), dict) and "scan_step_ms" in r["nav"]]
        if step_tele:
            nav_summary["mean_scan_step_ms_all_backend_calls"] = float(
                nav_summary.get("mean_scan_step_ms", 0.0))
            nav_summary["mean_scan_worker_step_ms_all_backend_calls"] = float(
                nav_summary.get("mean_scan_worker_step_ms", 0.0))
            nav_summary["mean_scan_step_ms"] = float(np.mean([
                float(t.get("scan_step_ms", 0.0)) for t in step_tele]))
            nav_summary["mean_scan_worker_step_ms"] = float(np.mean([
                float(t.get("scan_worker_step_ms", 0.0)) for t in step_tele]))
            nav_summary["mean_scan_map_ms"] = float(np.mean([
                float(t.get("scan_map_ms", 0.0)) for t in step_tele]))
            plan_vals = [float(t.get("scan_plan_ms", 0.0)) for t in step_tele
                         if t.get("scan_plan_requested")]
            nav_summary["mean_scan_plan_ms_requested_steps"] = (
                float(np.mean(plan_vals)) if plan_vals else 0.0)
            nav_summary["scan_step_samples"] = int(len(step_tele))
            nav_summary["max_scan_step_ms"] = float(np.max([
                float(t.get("scan_step_ms", 0.0)) for t in step_tele]))
        if lidar_times:
            nav_summary["mean_lidar_ms"] = float(np.mean(lidar_times)) * 1000.0
        if args.backend.startswith("scan_planner"):
            print(
                "SCAN_STATS task={} backend={} mean_scan_step_ms={:.2f} "
                "mean_worker_step_ms={:.2f} mean_map_ms={:.2f} "
                "mean_plan_ms={:.2f} mean_lidar_ms={:.2f} "
                "cloud_source={} plan_calls={} plan_timeouts={} "
                "scan_unreachable={} timeouts={} legacy_fallback_steps=0 "
                "trajectory_points_last={} geometric_recovery={}".format(
                    args.task, args.backend,
                    float(nav_summary.get("mean_scan_step_ms", 0.0)),
                    float(nav_summary.get("mean_scan_worker_step_ms", 0.0)),
                    float(nav_summary.get("mean_scan_map_ms", 0.0)),
                    float(nav_summary.get("mean_scan_plan_ms", 0.0)),
                    float(nav_summary.get("mean_lidar_ms", 0.0)),
                    nav_summary.get("cloud_source", "rgbd"),
                    int(nav_summary.get("scan_plan_calls", 0)),
                    int(nav_summary.get("scan_plan_timeout_count", 0)),
                    int(nav_summary.get("scan_unreachable_count", 0)),
                    int(nav_summary.get("scan_timeout_count", 0)),
                    int(tele.get("trajectory_points", 0)) if records else 0,
                    int(nav_summary.get("geometric_recovery_count", 0))),
                flush=True)
        try:
            nav_backend_obj.close()
        except Exception:
            pass
    elif nav_backend_obj is not None:
        nav_summary = dict(
            plan_count=int(nav_backend_obj.plan_count),
            replan_count=int(nav_backend_obj.replan_count),
            replan_reasons=dict(nav_backend_obj.replan_reasons),
            plan_reasons=dict(nav_backend_obj.plan_reasons),
            blacklist_count=int(nav_backend_obj.blacklist_count),
            blacklist_events=nav_backend_obj.blacklist_events,
            arrival_count=int(nav_backend_obj.arrival_count),
            oscillation_events=int(nav_backend_obj.oscillation_events),
            stall_events=int(nav_backend_obj.stall_events),
            unreachable_count=int(nav_backend_obj.unreachable_count),
            goal_switches=int(nav_backend_obj.goal_switches),
            forward_blocked_count=int(nav_backend_obj.forward_blocked_count),
            actual_collision_count=int(getattr(nav_backend_obj, "actual_collision_count", 0)),
            escape_events=int(getattr(nav_backend_obj, "escape_events", 0)),
            config=nav_backend_obj.config.to_dict(),
        )
    episode_rec = dict(
        task=int(args.task), backend=args.backend, episode_id=ep_key,
        scene_id=episode.scene_id,
        scene_name=Path(episode.scene_id).name.replace(".basis.glb", ""),
        target_category=ep_fixture.get("object_category"),
        success=float(metrics.get("success", 0.0)),
        spl=float(metrics.get("spl", 0.0)),
        steps=len(actions),
        path_length_m=path_length,
        actions=actions,
        collisions=collisions,
        collision_count=int(sum(collisions)),
        modes=modes,
        initialization_steps=int(sum(1 for m in modes if m == "initialize")),
        explore_steps=int(sum(1 for m in modes if m == "explore")),
        navigate_steps=int(sum(1 for m in modes if m == "navigate")),
        stop_called=bool(getattr(policy, "_called_stop", False)),
        actions_sha256=hashlib.sha256(bytes(actions)).hexdigest(),
        trajectory=[[float(p[0]), float(p[1])] for p in positions],
        seconds=float(time.time() - start_time),
        peak_rss_mib=float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0),
        mean_policy_latency_s=float(np.mean(timings)) if timings else 0.0,
        mean_lidar_ms=float(np.mean(lidar_times)) * 1000.0 if lidar_times else 0.0,
        video=str(Path(args.video_out).resolve().relative_to(ROOT)) if args.video_out else None,
        telemetry_file=str(tele_path.relative_to(ROOT)),
        nav_summary=nav_summary,
        config_hash=hashlib.sha256(base_config.read_bytes()).hexdigest(),
    )
    (out / "episode.json").write_text(json.dumps(episode_rec, indent=2))
    with (out / "episodes.jsonl").open("w") as f:
        f.write(json.dumps(episode_rec) + "\n")
    print("DONE_NAV", args.task, args.backend, episode_rec["steps"],
          episode_rec["success"], episode_rec["spl"],
          episode_rec["collision_count"], flush=True)


if __name__ == "__main__":
    main()
