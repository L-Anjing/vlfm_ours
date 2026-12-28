#!/usr/bin/env python3
"""Paired evaluation runner for NBV MVP (vlfm / geom_nbv / sem_det_nbv).

Logs exact per-step traces compatible with scripts/vlfm_diagnostic/gt_observability.py
so GT-verified Discovery AUC and recovery of missed episodes (e.g. Ep 9, Ep 13)
are measured identically across all arms without feeding GT into any online policy.
"""
import argparse
import hashlib
import json
import os
import runpy
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vlfm.nbv.modes import PUBLIC_EXPLORATION_MODES


def _install_distance_telemetry() -> None:
    """No-op hook retained for backward compatibility with path-length logging."""
    return


_install_distance_telemetry()


def _actions_hash(actions: List[int]) -> str:
    return hashlib.sha256(json.dumps(actions).encode("utf-8")).hexdigest()


def _det_subsample_3d(pts: np.ndarray, max_n: int = 64) -> List[List[float]]:
    if pts is None or len(pts) == 0:
        return []
    n = len(pts)
    sel = pts[:, :3] if n <= max_n else pts[np.linspace(0, n - 1, max_n, dtype=int), :3]
    return np.round(sel.astype(np.float64), 4).tolist()


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--nbv-output", required=True)
    parser.add_argument(
        "--exploration-mode",
        default="vlfm",
        choices=list(PUBLIC_EXPLORATION_MODES),
    )
    parser.add_argument("--global-nav", default="pointnav", choices=["pointnav", "astar_lookahead"])
    parser.add_argument("--sv-variant", default="", help="Optional SearchVerify ablation preset (d2_visfix, e0_off, e0_on, e1, e2, e3, f1, f2, f3)")
    parser.add_argument("--multitarget-no-stop", action="store_true", default=False)
    parser.add_argument("--save-debug", action="store_true", default=False, help="Save per-step debug traces")
    parser.add_argument("--no-post-eval", action="store_true", default=False, help="Opt out of automatic post-eval")
    parser.add_argument("--no-videos", action="store_true", default=False, help="Opt out of automatic Best/Worst MP4s")
    parser.add_argument("--entrance-inspection", default="")
    args, hydra_args = parser.parse_known_args()
    if args.entrance_inspection:
        import gzip
        assert args.sv_variant == "expected_area_uniform" and args.multitarget_no_stop
        from vlfm.nbv.entrance_inspection import EntranceInspection
        fixture_path = next(x.split("=",1)[1] for x in hydra_args if x.startswith("habitat.dataset.data_path="))
        with gzip.open(fixture_path, "rt") as handle:
            trial_episodes = json.load(handle)["episodes"]

    # Keep all unrelated research extensions OFF
    os.environ["BAMOS_MODE"] = "baseline"
    os.environ["BAMOS_MISS_RATE"] = "0.0"
    os.environ.pop("BAMOS_CONFIG", None)
    os.environ.pop("OBJECT_BAYES_MODE", None)
    os.environ.pop("OBJECT_BAYES_CONFIG", None)
    os.environ.pop("OBJECT_ERROR_CONDITION", None)
    os.environ.pop("SEARCH_SETTINGS", None)
    os.environ.pop("SEARCH_V2_CONFIG", None)
    os.environ.pop("SEARCH_V2_GROUP", None)
    os.environ["VLFM_NAV_BACKEND"] = "pointnav"
    os.environ["VLFM_EXPLORATION_MODE"] = args.exploration_mode
    os.environ["VLFM_NBV_GLOBAL_NAV"] = args.global_nav
    if args.sv_variant:
        os.environ["VLFM_SV_VARIANT"] = args.sv_variant
    else:
        os.environ.pop("VLFM_SV_VARIANT", None)
    if args.multitarget_no_stop:
        os.environ["VLFM_MULTITARGET_NO_STOP"] = "1"
    else:
        os.environ.pop("VLFM_MULTITARGET_NO_STOP", None)

    out_dir = Path(args.nbv_output).resolve()
    out_dir.relative_to(ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)
    ep_root = out_dir / "episodes"
    ep_root.mkdir(parents=True, exist_ok=True)

    from habitat import VectorEnv
    from vlfm.mapping.object_point_cloud_map import ObjectPointCloudMap, too_offset
    from vlfm.policy.base_objectnav_policy import BaseObjectNavPolicy
    from vlfm.policy.habitat_policies import HabitatMixin
    from vlfm.utils import episode_stats_logger
    from vlfm.vlm.sam import MobileSAMClient
    from vlfm.vlm.yolov7 import YOLOv7Client

    state: Dict[str, Any] = {"ep_counter": 0}

    def _reset_state() -> None:
        state["actions"] = []
        state["steps_buf"] = []
        state["cur_step"] = {}
        state["ep_start_time"] = time.perf_counter()
        state["identity"] = {}
        state["stop_step"] = None
        state["stop_called"] = False
        state["target_category"] = None
        state["last_policy_ref"] = None

    _reset_state()

    orig_current = VectorEnv.current_episodes

    def hook_current(self):
        eps = orig_current(self)
        if eps:
            e = eps[0]
            state["identity"] = {
                "scene_id": str(e.scene_id),
                "episode_id": str(e.episode_id),
                "dataset_category": str(getattr(e, "object_category", "")),
            }
        return eps

    VectorEnv.current_episodes = hook_current

    orig_pre = BaseObjectNavPolicy._pre_step

    def hook_pre(self, observations, masks):
        already = len(self._observations_cache) > 0
        orig_pre(self, observations, masks)
        if not already and self._num_steps == 0 and args.entrance_inspection:
            self._nbv_planner.inspection = EntranceInspection(args.entrance_inspection, state["ep_counter"])
        if not already and self._num_steps == 0 and args.sv_variant in ("random_reobs", "geometry_only_reobs"):
            self._nbv_planner.selection_rng = np.random.default_rng(
                [int(os.getenv("LOCAL_SELECTION_SEED", "100")), int(state["ep_counter"])])
        if not already:
            xy = np.asarray(self._observations_cache["robot_xy"], float)
            heading = float(self._observations_cache["robot_heading"])
            obs_rgb = self._observations_cache["object_map_rgbd"][0][0]
            rgb_fp = obs_rgb[30::60, 40::80, :3].astype(np.uint8).tolist()
            state["cur_step"] = {
                "step": int(self._num_steps),
                "pose_xy": [round(float(xy[0]), 5), round(float(xy[1]), 5)],
                "heading": round(heading, 6),
                "rgb_fp": rgb_fp,
                "raw_detections": [],
                "filtered_detections": [],
                "sam_cloud_events": [],
            }

    BaseObjectNavPolicy._pre_step = hook_pre

    orig_yolo = YOLOv7Client.predict

    def hook_yolo(self, image):
        dets = orig_yolo(self, image)
        raw = [
            {"box_norm": [round(float(v), 5) for v in b], "conf": round(float(sc), 5), "phrase": str(ph)}
            for b, sc, ph in zip(dets.boxes.tolist(), dets.logits.tolist(), dets.phrases)
        ]
        state["cur_step"].setdefault("raw_detections", []).append({"detector": "yolov7", "items": raw})
        return dets

    YOLOv7Client.predict = hook_yolo

    orig_get_dets = BaseObjectNavPolicy._get_object_detections

    def hook_get_dets(self, img):
        dets = orig_get_dets(self, img)
        state["cur_step"]["filtered_detections"] = [
            {"box_norm": [round(float(v), 5) for v in b], "conf": round(float(sc), 5), "phrase": str(ph)}
            for b, sc, ph in zip(dets.boxes.tolist(), dets.logits.tolist(), dets.phrases)
        ]
        return dets

    BaseObjectNavPolicy._get_object_detections = hook_get_dets

    orig_sam = MobileSAMClient.segment_bbox

    def hook_sam(self, image, bbox):
        mask = orig_sam(self, image, bbox)
        ys, xs = np.nonzero(mask > 0)
        state["cur_step"].setdefault("_pending_sam", []).append({
            "bbox_px": [round(float(v), 2) for v in bbox],
            "mask_area_px": int(len(xs)),
            "too_offset": bool(too_offset(mask)) if len(xs) else False,
        })
        return mask

    MobileSAMClient.segment_bbox = hook_sam

    orig_obj_upd = ObjectPointCloudMap.update_map

    def hook_obj_upd(self, object_name, depth_img, object_mask, tf_camera_to_episodic, min_depth, max_depth, fx, fy):
        cloud = orig_obj_upd(self, object_name, depth_img, object_mask, tf_camera_to_episodic, min_depth, max_depth, fx, fy)
        obs_cloud = self.last_observation_cloud
        sam_info = state["cur_step"].get("_pending_sam", []).pop(0) if state["cur_step"].get("_pending_sam") else {}
        ev: Dict[str, Any] = dict(sam_info)
        ev["accepted"] = cloud is not None
        if obs_cloud is None or len(obs_cloud) == 0:
            ev["reject_reason"] = "empty_dbscan_or_eroded_cloud"
            ev["cloud_centroid"] = None
            ev["cloud_min_dist"] = None
            ev["cloud_has_tag1"] = False
            ev["cloud_sample_3d"] = []
        else:
            cam_pos = tf_camera_to_episodic[:3, 3]
            min_d = float(np.linalg.norm(obs_cloud[:, :3] - cam_pos, axis=1).min())
            ev["reject_reason"] = "too_close_lt_1m" if cloud is None else None
            ev["cloud_min_dist"] = round(min_d, 4)
            ev["cloud_centroid"] = np.round(obs_cloud[:, :3].mean(axis=0), 4).tolist()
            ev["cloud_has_tag1"] = bool(np.any(obs_cloud[:, -1] == 1.0))
            ev["cloud_sample_3d"] = _det_subsample_3d(obs_cloud, 64)
        state["cur_step"].setdefault("sam_cloud_events", []).append(ev)
        return cloud

    ObjectPointCloudMap.update_map = hook_obj_upd

    orig_get_target = BaseObjectNavPolicy._get_target_object_location

    def hook_get_target(self, position):
        goal = orig_get_target(self, position)
        state["cur_step"]["target_goal"] = np.round(goal[:2], 4).tolist() if goal is not None else None
        return goal

    BaseObjectNavPolicy._get_target_object_location = hook_get_target

    orig_hab_act = HabitatMixin.act

    def hook_hab_act(self, *a, **kw):
        res = orig_hab_act(self, *a, **kw)
        act_int = int(res.actions.detach().cpu().reshape(-1)[0].item())
        state["actions"].append(act_int)
        state["target_category"] = getattr(self, "_target_object", None)
        state["stop_called"] = bool(getattr(self, "_called_stop", False))
        if act_int == 0 and state["stop_step"] is None:
            state["stop_step"] = len(state["actions"]) - 1
        state["last_policy_ref"] = self

        rec = state["cur_step"]
        rec["action"] = act_int
        rec["mode"] = getattr(self, "_objectnav_mode", "unknown")
        nbv = getattr(self, "_nbv_planner", None)
        if nbv is not None:
            if getattr(getattr(nbv, "config", None), "semantic_mode", ""):
                rec["physical_observation_gain"] = getattr(nbv, "observation_gain", None)
                sem = (nbv.last_decision or {}).get("semantic")
                if sem and sem["global"]["n"] and not state.get("semantic_logged"):
                    print("[live decision]", rec["step"], act_int, json.dumps(sem), flush=True)
                    state["semantic_logged"] = True
            if args.sv_variant in ("random_reobs", "geometry_only_reobs"):
                mem = nbv.spatial_map
                rec["observed_m2"] = np.count_nonzero(mem.b_sp) / mem.ppm**2
                rec["quality_m2"] = float(mem.b_sp.sum(dtype=float)) / mem.ppm**2
                if (nbv.last_decision or {}).get("matched_selection") and not state.get("trigger_logged"):
                    print("Matched trigger", rec["step"], nbv.last_decision, flush=True)
                    state["trigger_logged"] = True
            if args.entrance_inspection:
                rec["inspection"] = nbv.inspection.log.pop(rec["step"], None)
            rec["nbv_decision"] = dict(nbv.last_decision) if nbv.last_decision else None
        mt = getattr(self, "_multitarget", None)
        if mt is not None:
            rec["mt_n_registered"] = len(mt.instances)
        state["steps_buf"].append(rec)
        state["cur_step"] = {}
        return res

    HabitatMixin.act = hook_hab_act

    orig_log = episode_stats_logger.log_episode_stats

    def hook_log(episode_id, scene_id, infos):
        ep_idx = state["ep_counter"]
        state["ep_counter"] += 1
        actions = list(state["actions"])
        elapsed = time.perf_counter() - state["ep_start_time"]

        ep_dir = ep_root / f"ep_{ep_idx:03d}"
        ep_dir.mkdir(parents=True, exist_ok=True)
        with (ep_dir / "steps.jsonl").open("w") as f:
            for rec in state["steps_buf"]:
                f.write(json.dumps(rec) + "\n")

        pol = state.get("last_policy_ref")
        nbv = getattr(pol, "_nbv_planner", None) if pol is not None else None
        nbv_stats = nbv.summary_stats() if nbv is not None else {
            "exploration_mode": "vlfm",
            "global_nav_backend": "pointnav",
            "reobs_trigger_count": 0,
            "reobs_steps_executed": 0,
            "persistence_breaks": 0,
            "stall_breaks": 0,
        }
        mt = getattr(pol, "_multitarget", None) if pol is not None else None
        mt_stats = mt.summary_dict() if mt is not None else {}
        shadow_mt = getattr(pol, "_shadow_multitarget", None) if pol is not None else None
        shadow_insts = [i.to_dict() for i in shadow_mt.instances] if shadow_mt is not None else []
        summary = {
            "ep_idx": ep_idx,
            "episode_id": str(episode_id),
            "scene_id": str(scene_id),
            "dataset_category": state["identity"].get("dataset_category", ""),
            "target_category": state.get("target_category", ""),
            "exploration_mode": args.exploration_mode,
            "sv_variant": args.sv_variant or os.environ.get("VLFM_SV_VARIANT", ""),
            "success": float(infos.get("success", 0.0)),
            "spl": float(infos.get("spl", 0.0)),
            "path_length": float(infos.get("bamos_eval_distance_traveled", 0.0)),
            "steps": len(actions),
            "stop_called": bool(state.get("stop_called", False)),
            "stop_step": state.get("stop_step"),
            "action_hash": _actions_hash(actions),
            "actions": actions,
            "elapsed_s": round(elapsed, 3),
            "shadow_registered_instances": shadow_insts,
            **nbv_stats,
            **mt_stats,
        }
        if args.entrance_inspection:
            # Habitat renumbers subsets. Restore the original key only for offline matching.
            source = trial_episodes[ep_idx]
            assert str(episode_id) == str(ep_idx)
            assert Path(scene_id).name == Path(source["scene_id"]).name
            name = source["object_category"]
            assert {"tv_monitor": "tv", "sofa": "couch", "plant": "potted plant"}.get(name, name) == state["target_category"]
            summary.update(episode_id=str(source["episode_id"]), inspection=args.entrance_inspection)
        with (out_dir / "episodes_summary.jsonl").open("a") as f:
            f.write(json.dumps(summary) + "\n")
        _reset_state()
        return orig_log(episode_id, scene_id, infos)

    episode_stats_logger.log_episode_stats = hook_log

    sys.argv = ["vlfm.run"] + hydra_args
    runpy.run_module("vlfm.run", run_name="__main__")
    (out_dir / "COMPLETED.json").write_text(
        json.dumps({"status": "completed", "mode": args.exploration_mode, "episodes": state["ep_counter"]})
    )
    if not args.no_post_eval and args.multitarget_no_stop:
        from scripts.eval.post_eval_method import run_post_eval
        try:
            run_post_eval(out_dir, render_videos=not args.no_videos)
        except Exception as exc:
            print(f"[POST-EVAL WARNING] Post-evaluation failed for {out_dir}: {exc}")


if __name__ == "__main__":
    main()
