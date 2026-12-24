# Copyright (c) 2023 Boston Dynamics AI Institute LLC. All rights reserved.

import os
from dataclasses import dataclass, fields
from typing import Any, Dict, List, Tuple, Union

import cv2
import numpy as np
import torch
from hydra.core.config_store import ConfigStore
from torch import Tensor

from vlfm.mapping.object_point_cloud_map import ObjectPointCloudMap
from vlfm.mapping.obstacle_map import ObstacleMap
from vlfm.obs_transformers.utils import image_resize
from vlfm.policy.utils.pointnav_policy import WrappedPointNavResNetPolicy
from vlfm.utils.geometry_utils import get_fov, rho_theta
from vlfm.vlm.blip2 import BLIP2Client
from vlfm.vlm.coco_classes import COCO_CLASSES
from vlfm.vlm.grounding_dino import GroundingDINOClient, ObjectDetections
from vlfm.vlm.sam import MobileSAMClient
from vlfm.vlm.yolov7 import YOLOv7Client

try:
    from habitat_baselines.common.tensor_dict import TensorDict

    from vlfm.policy.base_policy import BasePolicy
except Exception:

    class BasePolicy:  # type: ignore
        pass


class BaseObjectNavPolicy(BasePolicy):
    _target_object: str = ""
    _policy_info: Dict[str, Any] = {}
    _object_masks: Union[np.ndarray, Any] = None  # set by ._update_object_map()
    _stop_action: Union[Tensor, Any] = None  # MUST BE SET BY SUBCLASS
    _observations_cache: Dict[str, Any] = {}
    _non_coco_caption = ""
    _load_yolo: bool = True

    def __init__(
        self,
        pointnav_policy_path: str,
        depth_image_shape: Tuple[int, int],
        pointnav_stop_radius: float,
        object_map_erosion_size: float,
        visualize: bool = True,
        compute_frontiers: bool = True,
        min_obstacle_height: float = 0.15,
        max_obstacle_height: float = 0.88,
        agent_radius: float = 0.18,
        obstacle_map_area_threshold: float = 1.5,
        hole_area_thresh: int = 100000,
        use_vqa: bool = False,
        vqa_prompt: str = "Is this ",
        coco_threshold: float = 0.8,
        non_coco_threshold: float = 0.4,
        nav_backend: Union[str, None] = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self._object_detector = GroundingDINOClient(port=int(os.environ.get("GROUNDING_DINO_PORT", "12181")))
        self._coco_object_detector = YOLOv7Client(port=int(os.environ.get("YOLOV7_PORT", "12184")))
        self._mobile_sam = MobileSAMClient(port=int(os.environ.get("SAM_PORT", "12183")))
        self._use_vqa = use_vqa
        if use_vqa:
            self._vqa = BLIP2Client(port=int(os.environ.get("BLIP2_PORT", "12185")))
        self._pointnav_policy = WrappedPointNavResNetPolicy(pointnav_policy_path)
        self._object_map: ObjectPointCloudMap = ObjectPointCloudMap(erosion_size=object_map_erosion_size)
        self._depth_image_shape = tuple(depth_image_shape)
        self._pointnav_stop_radius = pointnav_stop_radius
        self._visualize = visualize
        self._vqa_prompt = vqa_prompt
        self._coco_threshold = coco_threshold
        self._non_coco_threshold = non_coco_threshold
        self._agent_radius = float(agent_radius)
        nav_backend_name = str(
            nav_backend if nav_backend is not None
            else os.environ.get("VLFM_NAV_BACKEND", "pointnav")
        )
        if nav_backend_name not in ("pointnav", "astar_lookahead", "scan_planner",
                                    "scan_planner_lidar"):
            raise ValueError(f"Unsupported nav_backend: {nav_backend_name}")
        if nav_backend_name in ("astar_lookahead", "scan_planner",
                                "scan_planner_lidar") and not compute_frontiers:
            raise ValueError(
                f"{nav_backend_name} requires the RGB-D ObstacleMap (compute_frontiers=True)")
        self._nav_backend_name = nav_backend_name
        self._nav_backend_obj = None
        self._nav_lidar_points = None
        if nav_backend_name == "astar_lookahead":
            from vlfm.navigation.astar_lookahead import (
                AStarLookaheadConfig,
                AStarLookaheadNavigator,
            )
            self._nav_backend_obj = AStarLookaheadNavigator(
                AStarLookaheadConfig(robot_radius_m=float(agent_radius)))
        elif nav_backend_name == "scan_planner":
            from vlfm.navigation.scan_planner_adapter import (
                ScanPlannerConfig,
                ScanPlannerNavigator,
            )
            self._nav_backend_obj = ScanPlannerNavigator(
                ScanPlannerConfig(robot_radius_m=float(agent_radius)))
        elif nav_backend_name == "scan_planner_lidar":
            from vlfm.navigation.scan_planner_adapter import (
                ScanPlannerNavigator,
                make_lidar_scan_config,
            )
            self._nav_backend_obj = ScanPlannerNavigator(
                make_lidar_scan_config(robot_radius_m=float(agent_radius)))
        self._nav_allow_goal_fallback = False
        self._nav_legacy_fallback = False
        self._nav_legacy_fallback_total = 0
        self._last_nav_result = None
        self._last_nav_telemetry = None
        self._pointnav_reset_total = 0
        self._nav_goal_changes = 0

        # Process-local configuration: no shared editable-install changes.
        from vlfm.bamos.config import BamosConfig
        self._bamos_config = BamosConfig.from_env()
        self._bamos = None
        from vlfm.bamos.object_hypothesis import ObjectBayesConfig
        self._object_bayes_config = ObjectBayesConfig.from_env()
        self._object_bayes = None
        if self._object_bayes_config.mode != "baseline":
            if self._bamos_config.enabled and self._bamos_config.mode != "baseline":
                raise ValueError("Object Bayes requires old belief/IG disabled")
            from vlfm.bamos.bayesian_object_map import BayesianObjectMap
            self._object_bayes = BayesianObjectMap(self._object_bayes_config)
        self._num_steps = 0
        self._did_reset = False
        self._last_goal = np.zeros(2)
        self._done_initializing = False
        self._called_stop = False
        self._compute_frontiers = compute_frontiers
        if compute_frontiers:
            self._obstacle_map = ObstacleMap(
                min_height=min_obstacle_height,
                max_height=max_obstacle_height,
                area_thresh=obstacle_map_area_threshold,
                agent_radius=agent_radius,
                hole_area_thresh=hole_area_thresh,
            )

        self._search = None
        if os.environ.get("SEARCH_SETTINGS"):
            from vlfm.search.controller import SearchController
            self._search = SearchController(self)
        self._search_v2 = None
        from vlfm.nbv.multitarget import MultiTargetSearchWrapper
        self._multitarget = MultiTargetSearchWrapper.from_env()

    def _reset(self) -> None:
        if getattr(self, "_search", None) is not None:
            self._search.reset()
        if getattr(self, "_search_v2", None) is not None:
            self._search_v2.reset()
        if getattr(self, "_multitarget", None) is not None:
            self._multitarget.reset()
        if getattr(self, "_object_bayes", None) is not None:
            self._object_bayes.reset()
        if getattr(self, "_bamos", None) is not None:
            self._bamos.reset()
        self._target_object = ""
        self._pointnav_policy.reset()
        if getattr(self, "_nav_backend_obj", None) is not None:
            self._nav_backend_obj.reset()
        self._last_nav_result = None
        self._last_nav_telemetry = None
        self._pointnav_reset_total = 0
        self._nav_goal_changes = 0
        self._nav_legacy_fallback = False
        self._nav_legacy_fallback_total = 0
        self._object_map.reset()
        self._last_goal = np.zeros(2)
        self._num_steps = 0
        self._done_initializing = False
        self._called_stop = False
        self._last_nav_result = None
        self._last_nav_telemetry = None
        self._pointnav_reset_total = 0
        self._nav_goal_changes = 0
        if self._compute_frontiers:
            self._obstacle_map.reset()
        self._did_reset = True

    def act(
        self,
        observations: Dict,
        rnn_hidden_states: Any,
        prev_actions: Any,
        masks: Tensor,
        deterministic: bool = False,
    ) -> Any:
        """
        Starts the episode by 'initializing' and allowing robot to get its bearings
        (e.g., spinning in place to get a good view of the scene).
        Then, explores the scene until it finds the target object.
        Once the target object is found, it navigates to the object.
        """
        self._pre_step(observations, masks)

        if self._bamos_config.enabled and self._bamos_config.mode != "baseline" and self._bamos is None:
            from vlfm.bamos.controller import BamosController
            self._bamos = BamosController(self._bamos_config, getattr(self, "_obstacle_map", None))
        if self._bamos is not None:
            self._bamos.semantic_map = getattr(self, "_value_map", None)
        object_map_rgbd = self._observations_cache["object_map_rgbd"]
        detections = [
            self._update_object_map(rgb, depth, tf, min_depth, max_depth, fx, fy)
            for (rgb, depth, tf, min_depth, max_depth, fx, fy) in object_map_rgbd
        ]
        robot_xy = self._observations_cache["robot_xy"]
        if getattr(self, "_multitarget", None) is not None:
            self._multitarget.update_odometry(robot_xy)
        goal = self._get_target_object_location(robot_xy)

        if not self._done_initializing:  # Initialize
            mode = "initialize"
            if (getattr(self, "_nav_backend_name", "pointnav") in
                    ("scan_planner", "scan_planner_lidar") and
                    getattr(self, "_nav_backend_obj", None) is not None):
                self._scan_observe_current()
            pointnav_action = self._initialize()
        elif goal is None:  # Haven't found target object yet
            mode = "explore"
            pointnav_action = self._explore(observations)
        else:
            mode = "navigate"
            pointnav_action = self._pointnav(goal[:2], stop=True)

        self._objectnav_mode = mode  # Read-only evaluation telemetry.
        action_numpy = pointnav_action.detach().cpu().numpy()[0]
        if len(action_numpy) == 1:
            action_numpy = action_numpy[0]
        print(f"Step: {self._num_steps} | Mode: {mode} | Action: {action_numpy}")
        if getattr(self, "_search", None) is not None:
            self._search.finish(self, int(pointnav_action.reshape(-1)[0].item()), mode)
        if getattr(self, "_search_v2", None) is not None:
            self._search_v2.finish(self, int(pointnav_action.reshape(-1)[0].item()), mode)
        self._policy_info.update(self._get_policy_info(detections[0]))
        self._num_steps += 1

        self._observations_cache = {}
        self._did_reset = False
        # One-step LiDAR input: the harness supplies fresh world points before
        # each act(); clearing here prevents accidental stale reuse.
        if getattr(self, "_nav_lidar_points", None) is not None:
            self._nav_lidar_points = None

        return pointnav_action, rnn_hidden_states

    def _pre_step(self, observations: "TensorDict", masks: Tensor) -> None:
        assert masks.shape[1] == 1, "Currently only supporting one env at a time"
        if not self._did_reset and masks[0] == 0:
            self._reset()
            self._target_object = observations["objectgoal"]
        try:
            self._cache_observations(observations)
        except IndexError as e:
            print(e)
            print("Reached edge of map, stopping.")
            raise StopIteration
        self._policy_info = {}

    def _initialize(self) -> Tensor:
        raise NotImplementedError

    def _explore(self, observations: "TensorDict") -> Tensor:
        raise NotImplementedError

    def _get_target_object_location(self, position: np.ndarray) -> Union[None, np.ndarray]:
        if getattr(self, "_multitarget", None) is not None:
            # Multi-target No-STOP protocol: detections are registered online without
            # entering the single-object 0.1m approach / early STOP loop.
            return None
        v2 = getattr(self, "_search_v2", None)
        if (v2 is not None and v2.config.multi_instance and
                v2.config.mode == "active"):
            # Minimal V2 multi-instance search: instance reports are separate from
            # mission STOP; exploration remains active after reports.
            return None
        backend = getattr(self, "_object_bayes", None)
        if backend is not None:
            original_goal = (self._object_map.get_best_object(self._target_object, position)
                             if self._object_map.has_object(self._target_object) else None)
            goal = backend.decide(self._target_object, position, original_goal, self._num_steps,
                                  os.environ.get("BAMOS_EPISODE_KEY", "unassigned"))
            return goal if backend.config.mode == "bayes_active" else original_goal
        if self._object_map.has_object(self._target_object):
            return self._object_map.get_best_object(self._target_object, position)
        else:
            return None

    def _get_policy_info(self, detections: ObjectDetections) -> Dict[str, Any]:
        if self._object_map.has_object(self._target_object):
            target_point_cloud = self._object_map.get_target_cloud(self._target_object)
        else:
            target_point_cloud = np.array([])
        policy_info = {
            "target_object": self._target_object.split("|")[0],
            "gps": str(self._observations_cache["robot_xy"] * np.array([1, -1])),
            "yaw": np.rad2deg(self._observations_cache["robot_heading"]),
            "target_detected": self._object_map.has_object(self._target_object),
            "target_point_cloud": target_point_cloud,
            "nav_goal": self._last_goal,
            "stop_called": self._called_stop,
            # don't render these on egocentric images when making videos:
            "render_below_images": [
                "target_object",
            ],
        }

        if getattr(self, "_object_bayes", None) is not None:
            backend = self._object_bayes
            policy_info["object_bayes"] = "; ".join(
                (f"#{h.hypothesis_id} geometry {h.status}" if backend.config.geometry_only else
                 f"#{h.hypothesis_id} {h.existence_probability:.3f} {h.status}")
                for h in backend.hypotheses)
            policy_info["render_below_images"].append("object_bayes")

        if not self._visualize:
            return policy_info

        annotated_depth = self._observations_cache["object_map_rgbd"][0][1] * 255
        annotated_depth = cv2.cvtColor(annotated_depth.astype(np.uint8), cv2.COLOR_GRAY2RGB)
        if self._object_masks.sum() > 0:
            # If self._object_masks isn't all zero, get the object segmentations and
            # draw them on the rgb and depth images
            contours, _ = cv2.findContours(self._object_masks, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            annotated_rgb = cv2.drawContours(detections.annotated_frame, contours, -1, (255, 0, 0), 2)
            annotated_depth = cv2.drawContours(annotated_depth, contours, -1, (255, 0, 0), 2)
        else:
            annotated_rgb = self._observations_cache["object_map_rgbd"][0][0]
        policy_info["annotated_rgb"] = annotated_rgb
        policy_info["annotated_depth"] = annotated_depth

        if getattr(self, "_object_bayes", None) is not None:
            # Label actual measured 3D hypotheses on the original RGB renderer.
            _, _, pose, _, _, fx, fy = self._observations_cache["object_map_rgbd"][0]
            annotated_rgb = annotated_rgb.copy()
            for h in self._object_bayes.hypotheses:
                p = (h.position_mean - pose[:3, 3]) @ pose[:3, :3]
                if p[0] <= 0: continue
                u = int(-p[1]*fx/p[0] + annotated_rgb.shape[1]//2)
                v = int(-p[2]*fy/p[0] + annotated_rgb.shape[0]//2)
                if 0 <= u < annotated_rgb.shape[1] and 0 <= v < annotated_rgb.shape[0]:
                    label = "geometry" if self._object_bayes.config.geometry_only else f"{h.existence_probability:.2f}"
                    cv2.putText(annotated_rgb, f"#{h.hypothesis_id} {label} {h.status}",
                                (u,v), cv2.FONT_HERSHEY_SIMPLEX, .45, (255,200,0), 1)
            policy_info["annotated_rgb"] = annotated_rgb

        if self._compute_frontiers:
            policy_info["obstacle_map"] = cv2.cvtColor(self._obstacle_map.visualize(), cv2.COLOR_BGR2RGB)

        if self._bamos is not None:
            policy_info.update(self._bamos.images())
        if "DEBUG_INFO" in os.environ:
            policy_info["render_below_images"].append("debug")
            policy_info["debug"] = "debug: " + os.environ["DEBUG_INFO"]

        return policy_info

    def _get_object_detections(self, img: np.ndarray) -> ObjectDetections:
        self._last_weak_detections: List[Tuple[List[float], float, str]] = []
        target_classes = self._target_object.split("|")
        has_coco = any(c in COCO_CLASSES for c in target_classes) and self._load_yolo
        has_non_coco = any(c not in COCO_CLASSES for c in target_classes)

        detections = (
            self._coco_object_detector.predict(img)
            if has_coco
            else self._object_detector.predict(img, caption=self._non_coco_caption)
        )
        # Optional evaluation corruption uses only the detector output already
        # available in this call. No extra model, mask or privileged GT request.
        from vlfm.bamos.object_error_injection import candidate, append_detection
        injected = candidate(detections, target_classes,
                             self._coco_threshold if has_coco else self._non_coco_threshold,
                             self._num_steps)
        detections.filter_by_class(target_classes)
        det_conf_threshold = self._coco_threshold if has_coco else self._non_coco_threshold
        # Pluggable weak/borderline clue capture (used ONLY when Search-Verify M-D2 is enabled)
        nbv_ref = getattr(self, "_nbv_planner", None)
        if nbv_ref is not None and getattr(getattr(nbv_ref, "config", None), "use_verify", False):
            low_c = (
                float(nbv_ref.config.weak_coco_low_conf)
                if has_coco
                else float(nbv_ref.config.weak_non_coco_low_conf)
            )
            for bx, sc, ph in zip(detections.boxes.tolist(), detections.logits.tolist(), detections.phrases):
                if low_c <= float(sc) < float(det_conf_threshold):
                    self._last_weak_detections.append(([float(v) for v in bx], float(sc), str(ph)))
        detections.filter_by_conf(det_conf_threshold)

        if has_coco and has_non_coco and detections.num_detections == 0:
            # Retry with non-coco object detector
            detections = self._object_detector.predict(img, caption=self._non_coco_caption)
            detections.filter_by_class(target_classes)
            detections.filter_by_conf(self._non_coco_threshold)

        # Apply the same stateless corruption before both VLFM and BAMOS consume
        # the result, including baseline runs. It never consumes navigation RNG.
        detections = append_detection(detections, injected, target_classes[0], self._num_steps,
                                      self._bamos_config.random_seed, self._bamos_config.miss_injection_rate)
        if self._bamos_config.miss_injection_rate > 0:
            from vlfm.bamos.observation_adapter import should_drop
            keep = [not should_drop(os.environ.get("BAMOS_EPISODE_KEY", "unknown"),
                        self._num_steps, i, self._bamos_config.random_seed,
                        self._bamos_config.miss_injection_rate) for i in range(detections.num_detections)]
            detections._filter(torch.tensor(keep, dtype=torch.bool))
        return detections

    @staticmethod
    def _action_to_int(action: Any) -> int:
        try:
            return int(action.detach().cpu().reshape(-1)[0].item())
        except Exception:
            return int(np.asarray(action).reshape(-1)[0])

    def _record_pointnav_telemetry(self, goal: np.ndarray, action: Any, rho: float,
                                   theta: float, stop: bool, stop_triggered: bool,
                                   reset_now: bool) -> None:
        action_int = self._action_to_int(action)
        self._last_nav_result = None
        legacy = bool(getattr(self, "_nav_legacy_fallback", False))
        self._last_nav_telemetry = dict(
            backend=("pointnav_legacy_fallback" if legacy else "pointnav"),
            legacy_fallback=legacy,
            step=int(self._num_steps),
            raw_goal_xy=[float(goal[0]), float(goal[1])],
            active_goal_xy=[float(goal[0]), float(goal[1])],
            approach_xy=[float(goal[0]), float(goal[1])],
            approach_kind="pointnav_goal",
            path_xy=[],
            path_length_m=0.0,
            snapped_start=False,
            progress_m=None,
            lookahead_xy=None,
            delta_theta_deg=float(np.degrees(theta)),
            action=int(action_int),
            action_name={0: "STOP", 1: "MOVE_FORWARD", 2: "TURN_LEFT",
                         3: "TURN_RIGHT"}.get(action_int, "UNKNOWN"),
            status="pointnav_stop" if stop_triggered else "pointnav",
            arrived=bool(stop_triggered),
            needs_new_goal=False,
            blacklisted_goal=False,
            replanned=False,
            replan_reason=None,
            replan_count=0,
            plan_count=0,
            blacklist_count=0,
            arrival_count=0,
            oscillation_events=0,
            stall_events=0,
            unreachable_count=0,
            goal_switches=int(getattr(self, "_nav_goal_changes", 0)),
            forward_blocked_count=0,
            turn_alternations_window=0,
            lrl_windows_window=0,
            window_len=0,
            net_displacement_window_m=None,
            arc_progress_window_m=None,
            turn_threshold_deg=None,
            lookahead_m=None,
            stop_requested=bool(stop),
            stop_radius=float(self._pointnav_stop_radius),
            rho=float(rho),
            theta=float(theta),
            goal_distance_m=float(rho),
            pointnav_reset_count=int(getattr(self, "_pointnav_reset_total", 0)),
            pointnav_reset_now=bool(reset_now),
        )

    def _pointnav_astar(self, goal: np.ndarray, stop: bool = False) -> Tensor:
        goal = np.asarray(goal, dtype=float).reshape(2)
        robot_xy = np.asarray(self._observations_cache["robot_xy"], dtype=float)
        heading = float(self._observations_cache["robot_heading"])
        if not np.array_equal(goal, self._last_goal):
            if np.linalg.norm(goal - self._last_goal) > 1e-9:
                self._nav_goal_changes = getattr(self, "_nav_goal_changes", 0) + 1
            self._last_goal = goal.copy()
        rho, theta = rho_theta(robot_xy, heading, goal)
        self._policy_info["rho_theta"] = np.array([rho, theta])
        if rho < self._pointnav_stop_radius and stop:
            self._called_stop = True
            action = self._stop_action
            action_int = self._action_to_int(action)
            self._last_nav_result = None
            self._last_nav_telemetry = dict(
                backend="astar_lookahead", legacy_fallback=False,
                step=int(self._num_steps),
                raw_goal_xy=goal.tolist(), active_goal_xy=goal.tolist(),
                approach_xy=goal.tolist(), approach_kind="mission_stop_radius",
                path_xy=[], path_length_m=0.0, snapped_start=False,
                progress_m=None, lookahead_xy=None,
                delta_theta_deg=float(np.degrees(theta)),
                action=int(action_int),
                action_name={0: "STOP", 1: "MOVE_FORWARD", 2: "TURN_LEFT",
                             3: "TURN_RIGHT"}.get(action_int, "UNKNOWN"),
                status="mission_stop", arrived=True, needs_new_goal=False,
                blacklisted_goal=False, replanned=False, replan_reason=None,
                replan_count=int(self._nav_backend_obj.replan_count),
                plan_count=int(self._nav_backend_obj.plan_count),
                blacklist_count=int(self._nav_backend_obj.blacklist_count),
                arrival_count=int(self._nav_backend_obj.arrival_count),
                oscillation_events=int(self._nav_backend_obj.oscillation_events),
                stall_events=int(self._nav_backend_obj.stall_events),
                unreachable_count=int(self._nav_backend_obj.unreachable_count),
                goal_switches=int(self._nav_backend_obj.goal_switches),
                forward_blocked_count=int(self._nav_backend_obj.forward_blocked_count),
                turn_alternations_window=0, lrl_windows_window=0, window_len=0,
                net_displacement_window_m=None, arc_progress_window_m=None,
                turn_threshold_deg=float(self._nav_backend_obj.config.turn_threshold_deg),
                lookahead_m=float(self._nav_backend_obj.config.lookahead_m),
                stop_requested=True, stop_radius=float(self._pointnav_stop_radius),
                rho=float(rho), theta=float(theta), goal_distance_m=float(rho),
                pointnav_reset_count=0, pointnav_reset_now=False,
            )
            return action
        result = self._nav_backend_obj.act(
            robot_xy, heading, goal, self._obstacle_map,
            step=int(self._num_steps), stop=bool(stop),
            allow_fallback=bool(stop or getattr(self, "_nav_allow_goal_fallback", False)),
            stop_radius=float(self._pointnav_stop_radius))
        self._last_nav_result = result
        self._last_nav_telemetry = dict(result.telemetry)
        self._last_nav_telemetry.setdefault("legacy_fallback", False)
        self._last_nav_telemetry["stop_requested"] = bool(stop)
        action = torch.tensor([[int(result.action)]], dtype=torch.long)
        return action

    def _pointnav(self, goal: np.ndarray, stop: bool = False) -> Tensor:
        """
        Calculates rho and theta from the robot's current position to the goal using the
        gps and heading sensors within the observations and the given goal, then uses
        it to determine the next action to take using the pre-trained pointnav policy.

        Args:
            goal (np.ndarray): The goal to navigate to as (x, y), where x and y are in
                meters.
            stop (bool): Whether to stop if we are close enough to the goal.

        """
        if getattr(self, "_nav_backend_name", "pointnav") in (
                "scan_planner", "scan_planner_lidar"):
            return self._pointnav_scan(goal, stop)
        if getattr(self, "_nav_backend_name", "pointnav") == "astar_lookahead":
            if getattr(self, "_nav_legacy_fallback", False):
                return self._pointnav_legacy(goal, stop)
            return self._pointnav_astar(goal, stop)
        return self._pointnav_legacy(goal, stop)

    def _scan_observation_args(self):
        obs = self._observations_cache["object_map_rgbd"][0]
        # (rgb, filtered_depth, tf, min_depth, max_depth, fx, fy)
        raw_depth = self._observations_cache.get("bamos_raw_depth", obs[1])
        return dict(
            raw_depth=raw_depth,
            tf_camera_to_episodic=obs[2],
            min_depth=float(obs[3]),
            max_depth=float(obs[4]),
            fx=float(obs[5]),
            fy=float(obs[6]),
            robot_xy=np.asarray(self._observations_cache["robot_xy"], dtype=float),
            heading=float(self._observations_cache["robot_heading"]),
            camera_height=float(getattr(self, "_camera_height", 0.88)),
            lidar_points=getattr(self, "_nav_lidar_points", None),
        )

    def set_lidar_points(self, points: Any) -> None:
        """Provide the current world-frame LiDAR point cloud for N2-L."""
        if points is None:
            self._nav_lidar_points = None
            return
        pts = np.asarray(points, dtype=np.float32)
        self._nav_lidar_points = pts.reshape(-1, 3).copy() if pts.size else pts.reshape(0, 3)

    def _scan_observe_current(self) -> None:
        backend = getattr(self, "_nav_backend_obj", None)
        if backend is None:
            return
        try:
            args = self._scan_observation_args()
            backend.observe_from_observation(
                raw_depth=args["raw_depth"],
                tf_camera_to_episodic=args["tf_camera_to_episodic"],
                min_depth=args["min_depth"],
                max_depth=args["max_depth"],
                fx=args["fx"],
                fy=args["fy"],
                robot_xy=args["robot_xy"],
                heading=args["heading"],
                camera_height=args["camera_height"],
                step=int(self._num_steps),
                lidar_points=args.get("lidar_points"),
            )
        except Exception as exc:
            print(f"SCAN observation sync failed: {exc}")

    def _scan_geometric_recovery(self) -> Tensor:
        """Pure-geometric in-place scan when all frontiers are in cooldown."""
        backend = self._nav_backend_obj
        args = self._scan_observation_args()
        goal = np.asarray(self._last_goal, dtype=float).reshape(2)
        result = backend.act(
            args["robot_xy"], args["heading"], goal, self._obstacle_map,
            step=int(self._num_steps), stop=False, allow_fallback=False,
            stop_radius=float(self._pointnav_stop_radius),
            raw_depth=args["raw_depth"],
            tf_camera_to_episodic=args["tf_camera_to_episodic"],
            min_depth=args["min_depth"], max_depth=args["max_depth"],
            fx=args["fx"], fy=args["fy"],
            camera_height=args["camera_height"],
            lidar_points=args.get("lidar_points"),
            geometric_recovery_only=True)
        self._last_nav_result = result
        self._last_nav_telemetry = dict(result.telemetry)
        self._last_nav_telemetry.setdefault("legacy_fallback", False)
        self._last_nav_telemetry["stop_requested"] = False
        return torch.tensor([[int(result.action)]], dtype=torch.long)

    def _pointnav_scan(self, goal: np.ndarray, stop: bool = False) -> Tensor:
        goal = np.asarray(goal, dtype=float).reshape(2)
        robot_xy = np.asarray(self._observations_cache["robot_xy"], dtype=float)
        heading = float(self._observations_cache["robot_heading"])
        if not np.array_equal(goal, self._last_goal):
            if np.linalg.norm(goal - self._last_goal) > 1e-9:
                self._nav_goal_changes = getattr(self, "_nav_goal_changes", 0) + 1
            self._last_goal = goal.copy()
        rho, theta = rho_theta(robot_xy, heading, goal)
        self._policy_info["rho_theta"] = np.array([rho, theta])
        if rho < self._pointnav_stop_radius and stop:
            self._called_stop = True
            action = self._stop_action
            action_int = self._action_to_int(action)
            self._last_nav_result = None
            backend = self._nav_backend_obj
            summary = backend.summary_fields() if hasattr(backend, "summary_fields") else {}
            self._last_nav_telemetry = dict(
                backend=getattr(self, "_nav_backend_name", "scan_planner"),
                legacy_fallback=False,
                step=int(self._num_steps),
                raw_goal_xy=goal.tolist(), active_goal_xy=goal.tolist(),
                approach_xy=goal.tolist(), approach_kind="mission_stop_radius",
                path_xy=[], path_length_m=0.0, snapped_start=False,
                progress_m=None, lookahead_xy=None,
                delta_theta_deg=float(np.degrees(theta)),
                action=int(action_int),
                action_name={0: "STOP", 1: "MOVE_FORWARD", 2: "TURN_LEFT",
                             3: "TURN_RIGHT"}.get(action_int, "UNKNOWN"),
                status="mission_stop", arrived=True, needs_new_goal=False,
                blacklisted_goal=False, replanned=False, replan_reason=None,
                turn_alternations_window=0, lrl_windows_window=0, window_len=0,
                net_displacement_window_m=None, arc_progress_window_m=None,
                stop_requested=True, stop_radius=float(self._pointnav_stop_radius),
                rho=float(rho), theta=float(theta), goal_distance_m=float(rho),
                pointnav_reset_count=0, pointnav_reset_now=False,
                scan_step_ms=0.0, scan_worker_step_ms=0.0, scan_map_ms=0.0,
                scan_plan_ms=0.0, trajectory_points=0,
                **summary,
            )
            return action
        args = self._scan_observation_args()
        result = self._nav_backend_obj.act(
            args["robot_xy"], args["heading"], goal, self._obstacle_map,
            step=int(self._num_steps), stop=bool(stop),
            allow_fallback=False,
            stop_radius=float(self._pointnav_stop_radius),
            raw_depth=args["raw_depth"],
            tf_camera_to_episodic=args["tf_camera_to_episodic"],
            min_depth=args["min_depth"], max_depth=args["max_depth"],
            fx=args["fx"], fy=args["fy"],
            camera_height=args["camera_height"],
            lidar_points=args.get("lidar_points"))
        self._last_nav_result = result
        self._last_nav_telemetry = dict(result.telemetry)
        self._last_nav_telemetry.setdefault("legacy_fallback", False)
        self._last_nav_telemetry["stop_requested"] = bool(stop)
        action = torch.tensor([[int(result.action)]], dtype=torch.long)
        return action

    def _pointnav_legacy(self, goal: np.ndarray, stop: bool = False) -> Tensor:
        if getattr(self, "_nav_legacy_fallback", False):
            self._nav_legacy_fallback_total = getattr(self, "_nav_legacy_fallback_total", 0) + 1
        masks = torch.tensor([self._num_steps != 0], dtype=torch.bool, device="cuda")
        reset_now = False
        if not np.array_equal(goal, self._last_goal):
            if np.linalg.norm(goal - self._last_goal) > 0.1:
                self._pointnav_policy.reset()
                masks = torch.zeros_like(masks)
                reset_now = True
                self._pointnav_reset_total = getattr(self, "_pointnav_reset_total", 0) + 1
            self._last_goal = goal
        robot_xy = self._observations_cache["robot_xy"]
        heading = self._observations_cache["robot_heading"]
        rho, theta = rho_theta(robot_xy, heading, goal)
        rho_theta_tensor = torch.tensor([[rho, theta]], device="cuda", dtype=torch.float32)
        obs_pointnav = {
            "depth": image_resize(
                self._observations_cache["nav_depth"],
                (self._depth_image_shape[0], self._depth_image_shape[1]),
                channels_last=True,
                interpolation_mode="area",
            ),
            "pointgoal_with_gps_compass": rho_theta_tensor,
        }
        self._policy_info["rho_theta"] = np.array([rho, theta])
        if rho < self._pointnav_stop_radius and stop:
            self._called_stop = True
            self._record_pointnav_telemetry(goal, self._stop_action, rho, theta,
                                            stop, True, reset_now)
            return self._stop_action
        action = self._pointnav_policy.act(obs_pointnav, masks, deterministic=True)
        self._record_pointnav_telemetry(goal, action, rho, theta, stop, False, reset_now)
        return action

    def _update_object_map(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        tf_camera_to_episodic: np.ndarray,
        min_depth: float,
        max_depth: float,
        fx: float,
        fy: float,
    ) -> ObjectDetections:
        """
        Updates the object map with the given rgb and depth images, and the given
        transformation matrix from the camera to the episodic coordinate frame.

        Args:
            rgb (np.ndarray): The rgb image to use for updating the object map. Used for
                object detection and Mobile SAM segmentation to extract better object
                point clouds.
            depth (np.ndarray): The depth image to use for updating the object map. It
                is normalized to the range [0, 1] and has a shape of (height, width).
            tf_camera_to_episodic (np.ndarray): The transformation matrix from the
                camera to the episodic coordinate frame.
            min_depth (float): The minimum depth value (in meters) of the depth image.
            max_depth (float): The maximum depth value (in meters) of the depth image.
            fx (float): The focal length of the camera in the x direction.
            fy (float): The focal length of the camera in the y direction.

        Returns:
            ObjectDetections: The object detections from the object detector.
        """
        # Preserve original error behavior; a failed service never becomes a miss.
        raw_depth_v2 = self._observations_cache.get("bamos_raw_depth", depth)
        try:
            detections = self._get_object_detections(rgb)
        except (Exception, SystemExit):
            if getattr(self, "_search", None) is not None:
                self._search.observe(self, rgb, tf_camera_to_episodic, min_depth, max_depth, fx, fy, False, False)
            if getattr(self, "_search_v2", None) is not None:
                self._search_v2.observe_evidence(self, rgb, raw_depth_v2, tf_camera_to_episodic,
                                                 min_depth, max_depth, fx, fy, detector_ok=False)
            if getattr(self, "_object_bayes", None) is not None:
                self._observe_object_bayes(rgb, depth, tf_camera_to_episodic, min_depth,
                                           max_depth, fx, fy, [], detector_ok=False)
            if self._bamos is not None:
                self._observe_bamos(rgb, depth, tf_camera_to_episodic, min_depth, max_depth, fx, fy,
                                    None, [], detector_ok=False)
            raise
        if getattr(self, "_search", None) is not None:
            self._search.observe(self, rgb, tf_camera_to_episodic, min_depth, max_depth, fx, fy,
                                 bool(detections.num_detections))
        if getattr(self, "_search_v2", None) is not None:
            self._search_v2.observe_evidence(self, rgb, raw_depth_v2, tf_camera_to_episodic,
                                             min_depth, max_depth, fx, fy, detector_ok=True)
        if getattr(self, "_nbv_planner", None) is not None and getattr(self, "_compute_frontiers", False):
            self._nbv_planner.update_from_observation(
                self._observations_cache["robot_xy"],
                self._observations_cache["robot_heading"],
                self._obstacle_map,
                target_detected=bool(detections.num_detections > 0),
                step=int(self._num_steps),
            )
            nbv_cfg = getattr(self._nbv_planner, "config", None)
            if (
                getattr(self, "_multitarget", None) is not None
                and not getattr(nbv_cfg, "disable_spatial_zeroing", False)
            ):
                self._multitarget.apply_post_discovery_suppression(
                    spatial_map=getattr(self._nbv_planner, "spatial_map", None),
                    nbv_planner=self._nbv_planner,
                )
        sv_accepted_clouds: List[Tuple[np.ndarray, float]] = []
        bamos_masks = []
        object_bayes_clouds = []
        search_v2_clouds = []
        height, width = rgb.shape[:2]
        self._object_masks = np.zeros((height, width), dtype=np.uint8)
        if np.array_equal(depth, np.ones_like(depth)) and detections.num_detections > 0:
            depth = self._infer_depth(rgb, min_depth, max_depth)
            obs = list(self._observations_cache["object_map_rgbd"][0])
            obs[1] = depth
            self._observations_cache["object_map_rgbd"][0] = tuple(obs)
        for idx in range(len(detections.logits)):
            bbox_denorm = detections.boxes[idx] * np.array([width, height, width, height])
            try:
                object_mask = self._mobile_sam.segment_bbox(rgb, bbox_denorm.tolist())
            except (Exception, SystemExit):
                if getattr(self, "_object_bayes", None) is not None:
                    self._observe_object_bayes(rgb, depth, tf_camera_to_episodic, min_depth,
                                               max_depth, fx, fy, [], detector_ok=False)
                raise

            # If we are using vqa, then use the BLIP2 model to visually confirm whether
            # the contours are actually correct.

            if self._use_vqa:
                contours, _ = cv2.findContours(object_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
                annotated_rgb = cv2.drawContours(rgb.copy(), contours, -1, (255, 0, 0), 2)
                question = f"Question: {self._vqa_prompt}"
                if not detections.phrases[idx].endswith("ing"):
                    question += "a "
                question += detections.phrases[idx] + "? Answer:"
                answer = self._vqa.ask(annotated_rgb, question)
                if not answer.lower().startswith("yes"):
                    continue

            bamos_masks.append(object_mask.copy())
            self._object_masks[object_mask > 0] = 1
            cloud = self._object_map.update_map(
                self._target_object,
                depth,
                object_mask,
                tf_camera_to_episodic,
                min_depth,
                max_depth,
                fx,
                fy,
            )
            if cloud is not None and getattr(self, "_multitarget", None) is not None:
                nbv = getattr(self, "_nbv_planner", None)
                nbv_cfg = getattr(nbv, "config", None) if nbv is not None else None
                if nbv is not None and getattr(nbv_cfg, "use_verify", False):
                    sv_accepted_clouds.append((cloud, float(detections.logits[idx])))
                else:
                    self._multitarget.register_accepted_cloud(
                        cloud,
                        step=int(self._num_steps),
                        conf=float(detections.logits[idx]),
                    )
                    if not getattr(nbv_cfg, "disable_spatial_zeroing", False):
                        self._multitarget.apply_post_discovery_suppression(
                            spatial_map=getattr(nbv, "spatial_map", None) if nbv is not None else None,
                            value_map=getattr(self, "_value_map", None) if nbv is None else None,
                            nbv_planner=nbv,
                        )
            if cloud is None and getattr(self, "_object_bayes", None) is not None:
                observed = self._object_map.last_observation_cloud
                object_bayes_clouds.append((observed, False) if observed is not None else None)
            else:
                object_bayes_clouds.append(cloud)
            if getattr(self, "_search_v2", None) is not None:
                if cloud is None:
                    observed = self._object_map.last_observation_cloud
                    search_v2_clouds.append((observed, False) if observed is not None else None)
                else:
                    search_v2_clouds.append(cloud)

        if getattr(self, "_search_v2", None) is not None:
            self._search_v2.observe_detections(
                self, detections, search_v2_clouds, bamos_masks,
                uncertain=len(bamos_masks) != detections.num_detections)

        # M-D2 two-tier clue ingestion + negative-view lifecycle update
        nbv_sv = getattr(self, "_nbv_planner", None)
        if (
            nbv_sv is not None
            and getattr(getattr(nbv_sv, "config", None), "use_verify", False)
            and getattr(self, "_compute_frontiers", False)
        ):
            weak_3d: List[Tuple[np.ndarray, float, str]] = []
            d_img = depth.squeeze(-1) if depth.ndim == 3 else depth
            h_img, w_img = d_img.shape[:2]
            for bx, sc, _ph in getattr(self, "_last_weak_detections", []):
                x0 = max(0, min(w_img - 1, int(round(bx[0] * w_img))))
                y0 = max(0, min(h_img - 1, int(round(bx[1] * h_img))))
                x1 = max(x0 + 1, min(w_img, int(round(bx[2] * w_img))))
                y1 = max(y0 + 1, min(h_img, int(round(bx[3] * h_img))))
                # Inner 50% crop for robust median depth without extra MobileSAM call
                mx, my = int(0.25 * (x1 - x0)), int(0.25 * (y1 - y0))
                crop = d_img[y0 + my : max(y0 + my + 1, y1 - my), x0 + mx : max(x0 + mx + 1, x1 - mx)]
                valid = crop[(crop > 0.01) & (crop < 0.98)]
                if valid.size == 0:
                    continue
                z_m = float(np.median(valid)) * (max_depth - min_depth) + min_depth
                if z_m < 0.8 or z_m > max_depth * 0.95:
                    continue
                u_c = 0.5 * (x0 + x1)
                v_c = 0.5 * (y0 + y1)
                # VLFM camera frame: +x forward, +y left, +z up
                x_loc = z_m
                y_loc = -(u_c - 0.5 * w_img) * z_m / max(fx, 1e-6)
                z_loc = -(v_c - 0.5 * h_img) * z_m / max(fy, 1e-6)
                pt_ep = (tf_camera_to_episodic @ np.array([x_loc, y_loc, z_loc, 1.0], dtype=float))[:3]
                if np.all(np.isfinite(pt_ep)):
                    weak_3d.append((pt_ep, float(sc), "weak_rgb"))
            newly_conf = nbv_sv.observe_clues_and_negatives(
                self._observations_cache["robot_xy"],
                self._observations_cache["robot_heading"],
                int(self._num_steps),
                self._obstacle_map,
                accepted_clouds=sv_accepted_clouds,
                weak_centroids=weak_3d,
            )
            if getattr(self, "_multitarget", None) is not None:
                for c3, cf in newly_conf:
                    self._multitarget.register_accepted_cloud(
                        np.asarray(c3, dtype=float).reshape(1, 3),
                        step=int(self._num_steps),
                        conf=float(cf),
                    )

        cone_fov = get_fov(fx, depth.shape[1])
        self._object_map.update_explored(tf_camera_to_episodic, max_depth, cone_fov)

        if getattr(self, "_object_bayes", None) is not None:
            self._observe_object_bayes(rgb, self._observations_cache.get("bamos_raw_depth", depth),
                                       tf_camera_to_episodic, min_depth, max_depth, fx, fy,
                                       object_bayes_clouds,
                                       uncertain=len(bamos_masks) != detections.num_detections)

        if self._bamos is not None:
            # Habitat adapter provides raw depth, before depth filtering/hole filling.
            bamos_depth = self._observations_cache.get("bamos_raw_depth", depth)
            self._observe_bamos(rgb, bamos_depth, tf_camera_to_episodic, min_depth, max_depth,
                                fx, fy, detections, bamos_masks)
        return detections

    def _observe_object_bayes(self, rgb, depth, pose, near, far, fx, fy, clouds,
                              detector_ok=True, uncertain=False):
        from vlfm.bamos.observation_adapter import make_observation
        obs = make_observation(episode_id=os.environ.get("BAMOS_EPISODE_KEY", "unassigned"),
            frame_id=self._num_steps, rgb=rgb, depth=depth, pose=pose, fx=fx, fy=fy,
            min_depth=near, max_depth=far, category=self._target_object, detected=bool(clouds),
            detector_ok=detector_ok, confidence=[], boxes=[], masks=[])
        self._object_bayes.observe(obs, clouds, uncertain=uncertain)

    def _observe_bamos(self, rgb, depth, pose, min_depth, max_depth, fx, fy,
                       detections, masks, detector_ok=True):
        from vlfm.bamos.observation_adapter import make_observation
        obs = make_observation(
            episode_id=os.environ.get("BAMOS_EPISODE_KEY", "unassigned"),
            frame_id=self._num_steps, rgb=rgb, depth=depth, pose=pose, fx=fx, fy=fy,
            min_depth=min_depth, max_depth=max_depth, category=self._target_object,
            detected=bool(detections is not None and detections.num_detections),
            detector_ok=detector_ok,
            confidence=detections.logits.tolist() if detections is not None else [],
            boxes=detections.boxes.tolist() if detections is not None else [], masks=masks)
        self._bamos.observe(obs)

    def _cache_observations(self, observations: "TensorDict") -> None:
        """Extracts the rgb, depth, and camera transform from the observations.

        Args:
            observations ("TensorDict"): The observations from the current timestep.
        """
        raise NotImplementedError

    def _infer_depth(self, rgb: np.ndarray, min_depth: float, max_depth: float) -> np.ndarray:
        """Infers the depth image from the rgb image.

        Args:
            rgb (np.ndarray): The rgb image to infer the depth from.

        Returns:
            np.ndarray: The inferred depth image.
        """
        raise NotImplementedError


@dataclass
class VLFMConfig:
    name: str = "HabitatITMPolicy"
    text_prompt: str = "Seems like there is a target_object ahead."
    pointnav_policy_path: str = "weights/vlfm/pointnav_weights.pth"
    depth_image_shape: Tuple[int, int] = (224, 224)
    pointnav_stop_radius: float = 0.9
    use_max_confidence: bool = False
    object_map_erosion_size: int = 5
    exploration_thresh: float = 0.0
    obstacle_map_area_threshold: float = 1.5  # in square meters
    min_obstacle_height: float = 0.61
    max_obstacle_height: float = 0.88
    hole_area_thresh: int = 100000
    use_vqa: bool = False
    vqa_prompt: str = "Is this "
    coco_threshold: float = 0.8
    non_coco_threshold: float = 0.4
    agent_radius: float = 0.18
    nav_backend: str = "pointnav"

    @classmethod  # type: ignore
    @property
    def kwaarg_names(cls) -> List[str]:
        # This returns all the fields listed above, except the name field
        return [f.name for f in fields(VLFMConfig) if f.name != "name"]


cs = ConfigStore.instance()
cs.store(group="policy", name="vlfm_config_base", node=VLFMConfig())
