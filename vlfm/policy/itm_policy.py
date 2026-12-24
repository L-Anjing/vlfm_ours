# Copyright (c) 2023 Boston Dynamics AI Institute LLC. All rights reserved.

import os
from typing import Any, Dict, List, Tuple, Union

import cv2
import numpy as np
import torch
from torch import Tensor

from vlfm.mapping.frontier_map import FrontierMap
from vlfm.mapping.value_map import ValueMap
from vlfm.nbv import create_exploration_planner
from vlfm.policy.base_objectnav_policy import BaseObjectNavPolicy
from vlfm.policy.utils.acyclic_enforcer import AcyclicEnforcer
from vlfm.search_v2.config import SearchV2Config
from vlfm.search_v2.controller import SearchV2Controller
from vlfm.search_v2.cycle import FixedAcyclicEnforcer
from vlfm.utils.geometry_utils import closest_point_within_threshold
from vlfm.vlm.blip2itm import BLIP2ITMClient
from vlfm.vlm.detections import ObjectDetections

try:
    from habitat_baselines.common.tensor_dict import TensorDict
except Exception:
    pass

PROMPT_SEPARATOR = "|"


class BaseITMPolicy(BaseObjectNavPolicy):
    _target_object_color: Tuple[int, int, int] = (0, 255, 0)
    _selected__frontier_color: Tuple[int, int, int] = (0, 255, 255)
    _frontier_color: Tuple[int, int, int] = (0, 0, 255)
    _circle_marker_thickness: int = 2
    _circle_marker_radius: int = 5
    _last_value: float = float("-inf")
    _last_frontier: np.ndarray = np.zeros(2)

    @staticmethod
    def _vis_reduce_fn(i: np.ndarray) -> np.ndarray:
        return np.max(i, axis=-1)

    def __init__(
        self,
        text_prompt: str,
        use_max_confidence: bool = True,
        sync_explored_areas: bool = False,
        *args: Any,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        self._itm = BLIP2ITMClient(port=int(os.environ.get("BLIP2ITM_PORT", "12182")))
        self._text_prompt = text_prompt
        self._value_map: ValueMap = ValueMap(
            value_channels=len(text_prompt.split(PROMPT_SEPARATOR)),
            use_max_confidence=use_max_confidence,
            obstacle_map=self._obstacle_map if sync_explored_areas else None,
        )
        self._search_v2_config = SearchV2Config.from_env()
        self._search_v2 = None
        if self._search_v2_config is not None:
            if self._search_v2_config.cycle_fix:
                self._acyclic_enforcer = FixedAcyclicEnforcer()
            else:
                self._acyclic_enforcer = AcyclicEnforcer()
            self._search_v2 = SearchV2Controller(self)
        else:
            self._acyclic_enforcer = AcyclicEnforcer()
        self._nbv_planner, self._exploration_mode = create_exploration_planner(
            map_size=self._obstacle_map.size if getattr(self, "_compute_frontiers", False) else 1000,
            ppm=self._obstacle_map.pixels_per_meter if getattr(self, "_compute_frontiers", False) else 20.0,
        )

    def _reset(self) -> None:
        super()._reset()
        self._value_map.reset()
        if self._search_v2_config is not None and self._search_v2_config.cycle_fix:
            self._acyclic_enforcer = FixedAcyclicEnforcer()
        else:
            self._acyclic_enforcer = AcyclicEnforcer()
        self._last_value = float("-inf")
        self._last_frontier = np.zeros(2)
        if getattr(self, "_search_v2", None) is not None:
            self._search_v2.reset()
        if getattr(self, "_nbv_planner", None) is not None:
            self._nbv_planner.reset()

    def _explore(self, observations: Union[Dict[str, Tensor], "TensorDict"]) -> Tensor:
        frontiers = self._observations_cache["frontier_sensor"]
        self._last_frontiers = np.asarray(frontiers, float).reshape(-1, 2).copy()
        mt = getattr(self, "_multitarget", None)
        no_frontiers = np.array_equal(frontiers, np.zeros((1, 2))) or len(frontiers) == 0
        if no_frontiers:
            nbv = getattr(self, "_nbv_planner", None)
            has_hist_fb = (
                mt is not None
                and nbv is not None
                and bool(getattr(nbv, "historical_waypoints", None))
            )
            if not has_hist_fb:
                print("No frontiers found during exploration, stopping.")
                return self._stop_action
            frontiers = np.empty((0, 2), dtype=float)
        elif mt is not None and getattr(self, "_nbv_planner", None) is None:
            # M-G0 post-discovery suppression: zero ValueMap & filter frontiers within 1.0m
            mt.apply_post_discovery_suppression(value_map=self._value_map)
            for c_xy in mt.suppressed_centers_xy():
                if float(np.linalg.norm(self._last_frontier - c_xy)) <= mt.suppress_radius_m:
                    self._last_value = float("-inf")
                    break
            frontiers = mt.filter_frontiers(frontiers)
        if getattr(self, "_nbv_planner", None) is not None:
            exec_mode, direct_act, goal_xy, nbv_info = self._nbv_planner.select_and_act(
                self,
                self._observations_cache["robot_xy"],
                self._observations_cache["robot_heading"],
                frontiers,
                self._obstacle_map,
                self._value_map,
                int(self._num_steps),
            )
            os.environ["DEBUG_INFO"] = (
                f"NBV({self._exploration_mode}): {nbv_info.get('decision', '')}"
            )
            if exec_mode == "stop":
                return self._stop_action
            if exec_mode in ("local_reobs", "global_astar") and direct_act is not None:
                return torch.tensor([[int(direct_act)]], dtype=torch.long)
            if goal_xy is not None:
                self._last_frontier = goal_xy
                action = self._pointnav(goal_xy, stop=False)
                if int(action.detach().cpu().reshape(-1)[0].item()) == 0:
                    return torch.tensor([[2]], dtype=torch.long)
                return action
        if getattr(self, "_nav_backend_name", "pointnav") in (
                "scan_planner", "scan_planner_lidar"):
            # N2: strict pure backend.  Temporary blacklist/arrival cooldown
            # only excludes candidates.  If every candidate is cooling down:
            #  - run a controlled in-place 360-degree turn scan to gather new
            #    RGB-D observations for SCAN's 3D occupancy map (pure geometry);
            #  - then release the entry with the shortest remaining cooldown
            #    and try one candidate.  Never call legacy PointNav.
            backend = self._nav_backend_obj
            max_attempts = 6
            last_action = None
            for _attempt in range(max_attempts):
                usable = backend.filter_frontiers(frontiers, int(self._num_steps))
                unfroze_attempt = False
                if len(usable) == 0:
                    if backend.geometric_scan_active():
                        return self._scan_geometric_recovery()
                    removed = backend.unfreeze_earliest(int(self._num_steps))
                    if removed is None:
                        backend.arm_geometric_scan()
                        return self._scan_geometric_recovery()
                    usable = backend.filter_frontiers(frontiers, int(self._num_steps))
                    if len(usable) == 0:
                        backend.arm_geometric_scan()
                        return self._scan_geometric_recovery()
                    unfroze_attempt = True
                else:
                    backend.cancel_geometric_scan()
                best_frontier, best_value = self._get_best_frontier(observations, usable)
                os.environ["DEBUG_INFO"] = f"Best value: {best_value*100:.2f}%"
                print(f"Best value: {best_value*100:.2f}%")
                pointnav_action = self._pointnav(best_frontier, stop=False)
                last_action = pointnav_action
                nav_result = getattr(self, "_last_nav_result", None)
                if nav_result is None or not nav_result.needs_new_goal:
                    return pointnav_action
                if unfroze_attempt:
                    # A single unfrozen candidate still failed; switch to a
                    # controlled turn scan before the next timeout attempt.
                    backend.arm_geometric_scan()
                    return pointnav_action
            return last_action if last_action is not None else self._stop_action
        if getattr(self, "_nav_backend_name", "pointnav") != "astar_lookahead":
            best_frontier, best_value = self._get_best_frontier(observations, frontiers)
            os.environ["DEBUG_INFO"] = f"Best value: {best_value*100:.2f}%"
            print(f"Best value: {best_value*100:.2f}%")
            pointnav_action = self._pointnav(best_frontier, stop=False)
            if mt is not None and int(pointnav_action.detach().cpu().reshape(-1)[0].item()) == 0:
                return torch.tensor([[2]], dtype=torch.long)

            return pointnav_action
        # A* lookahead feedback: only temporarily exclude unreachable/reached
        # frontiers (blacklist/arrival cooldown) and reselect next candidate.
        # Frontier generation, value map, ranking and hold semantics are unchanged.
        backend = self._nav_backend_obj
        max_attempts = 6
        last_action = None
        for attempt in range(max_attempts):
            usable = backend.filter_frontiers(frontiers, int(self._num_steps))
            if len(usable) == 0:
                # All frontiers temporarily suppressed: fall back to the original
                # PointNav controller for this step (no permanent blacklist).
                best_frontier, best_value = self._get_best_frontier(observations, frontiers)
                os.environ["DEBUG_INFO"] = f"Best value: {best_value*100:.2f}%"
                print(f"Best value: {best_value*100:.2f}% (legacy PointNav fallback)")
                self._nav_legacy_fallback = True
                try:
                    return self._pointnav(best_frontier, stop=False)
                finally:
                    self._nav_legacy_fallback = False
            best_frontier, best_value = self._get_best_frontier(observations, usable)
            os.environ["DEBUG_INFO"] = f"Best value: {best_value*100:.2f}%"
            print(f"Best value: {best_value*100:.2f}%")
            self._nav_allow_goal_fallback = False
            pointnav_action = self._pointnav(best_frontier, stop=False)
            last_action = pointnav_action
            nav_result = getattr(self, "_last_nav_result", None)
            if nav_result is None or not nav_result.needs_new_goal:
                return pointnav_action
        return last_action if last_action is not None else self._stop_action

    def _get_best_frontier(
        self,
        observations: Union[Dict[str, Tensor], "TensorDict"],
        frontiers: np.ndarray,
    ) -> Tuple[np.ndarray, float]:
        """Returns the best frontier and its value based on self._value_map.

        Args:
            observations (Union[Dict[str, Tensor], "TensorDict"]): The observations from
                the environment.
            frontiers (np.ndarray): The frontiers to choose from, array of 2D points.

        Returns:
            Tuple[np.ndarray, float]: The best frontier and its value.
        """
        # The points and values will be sorted in descending order
        sorted_pts, sorted_values = self._sort_frontiers_by_value(observations, frontiers)
        robot_xy = self._observations_cache["robot_xy"]
        if getattr(self, "_search_v2", None) is not None:
            best_frontier, best_value = self._search_v2.select_frontier(
                self, observations, frontiers, sorted_pts, sorted_values)
            os.environ["DEBUG_INFO"] = f"Best value: {best_value*100:.2f}%"
            return best_frontier, best_value
        search = getattr(self, "_search", None)
        search = getattr(self, "_search", None)
        if search is not None:
            sorted_pts, sorted_values = search.sort(self, frontiers, sorted_pts, sorted_values)
        best_frontier_idx = None
        top_two_values = search.signature if search is not None else tuple(sorted_values[:2])
        if self._bamos is not None and self._bamos.config.information_gain_enabled and self._bamos.last_rank is not None:
            # Preserve original semantic scale for cycle state signatures.
            top_two_values = tuple(self._bamos.last_rank["semantic_top_two"])

        os.environ["DEBUG_INFO"] = ""
        # If there is a last point pursued, then we consider sticking to pursuing it
        # if it is still in the list of frontiers and its current value is not much
        # worse than self._last_value.
        if not np.array_equal(self._last_frontier, np.zeros(2)):
            curr_index = None

            for idx, p in enumerate(sorted_pts):
                if np.array_equal(p, self._last_frontier):
                    # Last point is still in the list of frontiers
                    curr_index = idx
                    break

            if curr_index is None:
                closest_index = closest_point_within_threshold(sorted_pts, self._last_frontier, threshold=0.5)

                if closest_index != -1:
                    # There is a point close to the last point pursued
                    curr_index = closest_index

            if curr_index is not None:
                curr_value = sorted_values[curr_index]
                if curr_value + 0.01 > self._last_value:
                    # The last point pursued is still in the list of frontiers and its
                    # value is not much worse than self._last_value
                    print("Sticking to last point.")
                    os.environ["DEBUG_INFO"] += "Sticking to last point. "
                    best_frontier_idx = curr_index

        # If there is no last point pursued, then just take the best point, given that
        # it is not cyclic.
        if best_frontier_idx is None:
            for idx, frontier in enumerate(sorted_pts):
                cyclic = self._acyclic_enforcer.check_cyclic(robot_xy, frontier, top_two_values)
                if cyclic:
                    print("Suppressed cyclic frontier.")
                    continue
                best_frontier_idx = idx
                break

        if best_frontier_idx is None:
            print("All frontiers are cyclic. Just choosing the closest one.")
            os.environ["DEBUG_INFO"] += "All frontiers are cyclic. "
            best_frontier_idx = max(
                range(len(frontiers)),
                key=lambda i: np.linalg.norm(frontiers[i] - robot_xy),
            )

        best_frontier = sorted_pts[best_frontier_idx]
        best_value = sorted_values[best_frontier_idx]
        self._acyclic_enforcer.add_state_action(robot_xy, best_frontier, top_two_values)
        self._last_value = best_value
        self._last_frontier = best_frontier
        os.environ["DEBUG_INFO"] += f" Best value: {best_value*100:.2f}%"

        if self._bamos is not None and self._bamos.config.information_gain_enabled:
            self._bamos.selected(best_frontier)
        if search is not None:
            search.selected(best_frontier)
        return best_frontier, best_value

    def _get_policy_info(self, detections: ObjectDetections) -> Dict[str, Any]:
        policy_info = super()._get_policy_info(detections)

        if not self._visualize:
            return policy_info

        markers = []

        # Draw frontiers on to the cost map
        frontiers = self._observations_cache["frontier_sensor"]
        for frontier in frontiers:
            marker_kwargs = {
                "radius": self._circle_marker_radius,
                "thickness": self._circle_marker_thickness,
                "color": self._frontier_color,
            }
            markers.append((frontier[:2], marker_kwargs))

        if not np.array_equal(self._last_goal, np.zeros(2)):
            # Draw the pointnav goal on to the cost map
            if any(np.array_equal(self._last_goal, frontier) for frontier in frontiers):
                color = self._selected__frontier_color
            else:
                color = self._target_object_color
            marker_kwargs = {
                "radius": self._circle_marker_radius,
                "thickness": self._circle_marker_thickness,
                "color": color,
            }
            markers.append((self._last_goal, marker_kwargs))
        policy_info["value_map"] = cv2.cvtColor(
            self._value_map.visualize(markers, reduce_fn=self._vis_reduce_fn),
            cv2.COLOR_BGR2RGB,
        )

        return policy_info

    def _update_value_map(self) -> None:
        all_rgb = [i[0] for i in self._observations_cache["value_map_rgbd"]]
        cosines = [
            [
                self._itm.cosine(
                    rgb,
                    p.replace("target_object", self._target_object.replace("|", "/")),
                )
                for p in self._text_prompt.split(PROMPT_SEPARATOR)
            ]
            for rgb in all_rgb
        ]
        for cosine, (rgb, depth, tf, min_depth, max_depth, fov) in zip(
            cosines, self._observations_cache["value_map_rgbd"]
        ):
            self._value_map.update_map(np.array(cosine), depth, tf, min_depth, max_depth, fov)

        self._value_map.update_agent_traj(
            self._observations_cache["robot_xy"],
            self._observations_cache["robot_heading"],
        )

    def _sort_frontiers_by_value(
        self, observations: "TensorDict", frontiers: np.ndarray
    ) -> Tuple[np.ndarray, List[float]]:
        raise NotImplementedError


class ITMPolicy(BaseITMPolicy):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._frontier_map: FrontierMap = FrontierMap()

    def act(
        self,
        observations: Dict,
        rnn_hidden_states: Any,
        prev_actions: Any,
        masks: Tensor,
        deterministic: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        self._pre_step(observations, masks)
        if self._visualize:
            self._update_value_map()
        return super().act(observations, rnn_hidden_states, prev_actions, masks, deterministic)

    def _reset(self) -> None:
        super()._reset()
        self._frontier_map.reset()

    def _sort_frontiers_by_value(
        self, observations: "TensorDict", frontiers: np.ndarray
    ) -> Tuple[np.ndarray, List[float]]:
        rgb = self._observations_cache["object_map_rgbd"][0][0]
        text = self._text_prompt.replace("target_object", self._target_object)
        self._frontier_map.update(frontiers, rgb, text)  # type: ignore
        return self._frontier_map.sort_waypoints()


class ITMPolicyV2(BaseITMPolicy):
    def act(
        self,
        observations: Dict,
        rnn_hidden_states: Any,
        prev_actions: Any,
        masks: Tensor,
        deterministic: bool = False,
    ) -> Any:
        self._pre_step(observations, masks)
        self._update_value_map()
        return super().act(observations, rnn_hidden_states, prev_actions, masks, deterministic)

    def _sort_frontiers_by_value(
        self, observations: "TensorDict", frontiers: np.ndarray
    ) -> Tuple[np.ndarray, List[float]]:
        sorted_frontiers, sorted_values = self._value_map.sort_waypoints(frontiers, 0.5)
        if self._bamos is not None and self._bamos.config.information_gain_enabled:
            return self._bamos.rank(self, sorted_frontiers, sorted_values)
        return sorted_frontiers, sorted_values


class ITMPolicyV3(ITMPolicyV2):
    def __init__(self, exploration_thresh: float, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._exploration_thresh = exploration_thresh

        def visualize_value_map(arr: np.ndarray) -> np.ndarray:
            # Get the values in the first channel
            first_channel = arr[:, :, 0]
            # Get the max values across the two channels
            max_values = np.max(arr, axis=2)
            # Create a boolean mask where the first channel is above the threshold
            mask = first_channel > exploration_thresh
            # Use the mask to select from the first channel or max values
            result = np.where(mask, first_channel, max_values)

            return result

        self._vis_reduce_fn = visualize_value_map  # type: ignore

    def _sort_frontiers_by_value(
        self, observations: "TensorDict", frontiers: np.ndarray
    ) -> Tuple[np.ndarray, List[float]]:
        sorted_frontiers, sorted_values = self._value_map.sort_waypoints(frontiers, 0.5, reduce_fn=self._reduce_values)

        return sorted_frontiers, sorted_values

    def _reduce_values(self, values: List[Tuple[float, float]]) -> List[float]:
        """
        Reduce the values to a single value per frontier

        Args:
            values: A list of tuples of the form (target_value, exploration_value). If
                the highest target_value of all the value tuples is below the threshold,
                then we return the second element (exploration_value) of each tuple.
                Otherwise, we return the first element (target_value) of each tuple.

        Returns:
            A list of values, one per frontier.
        """
        target_values = [v[0] for v in values]
        max_target_value = max(target_values)

        if max_target_value < self._exploration_thresh:
            explore_values = [v[1] for v in values]
            return explore_values
        else:
            return [v[0] for v in values]
