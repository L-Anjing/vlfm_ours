"""Run N3-B2 (Discrete Action-Space Planner + Explore Resolver + Local Horizon)."""
from dataclasses import replace
import json
import sys

import numpy as np
import torch

from navdata_b2 import *  # noqa: F401,F403
from navdata_b2 import B2_BASE, low_surface, read, rows
from vlfm.navigation.discrete import Params
from vlfm.navigation.discrete_b2 import (
    DiscreteB2, ObjectApproachB2, EXPLORE_COOLDOWN,
    PLANNER_SAFETY_MARGIN_M,
)
import live
from vlfm.policy.habitat_policies import HabitatITMPolicyV2 as Policy


def install(policy_obj):
    c = policy_obj._config if hasattr(policy_obj, "_config") else None
    # params are loaded from the frozen Habitat config in main()
    raise RuntimeError


def install_policy(policy_obj, params):
    nav = DiscreteB2(params, full=True, legacy=False)
    obj = ObjectApproachB2(params, full=True, legacy=False)
    policy_obj._discrete = nav
    policy_obj._b2_object = obj

    original_reset = policy_obj._reset

    def reset_wrapper(*args, **kwargs):
        nav.reset()
        obj.reset()
        policy_obj._called_stop = False
        return original_reset(*args, **kwargs)

    policy_obj._reset = reset_wrapper
    original_get = policy_obj._get_target_object_location

    def get_goal(position):
        goal = original_get(position)
        if goal is not None and obj.is_target_suppressed(
                np.asarray(goal, float), int(policy_obj._num_steps)):
            return None
        return goal

    policy_obj._get_target_object_location = get_goal

    def navigate_controller(goal, stop=False):
        if not stop:
            # N3-B2 has no silent legacy controller fallback path.
            raise AssertionError("unexpected non-Navigate controller call")
        cache = policy_obj._observations_cache
        s = np.r_[cache["robot_xy"], cache["robot_heading"]]
        cloud = policy_obj._object_map.get_target_cloud(policy_obj._target_object)
        _seen, _surf = footprint(cache["bamos_raw_depth"], s)
        low_surf = low_surface(cache["bamos_raw_depth"], s)
        act, status = obj.navigate(
            policy_obj._obstacle_map, s, goal, cloud,
            policy_obj._pointnav_stop_radius, policy_obj._num_steps,
            surface=low_surf)
        policy_obj._last_goal = np.asarray(goal, float).copy()
        policy_obj._called_stop = bool(status == "mission_stop")
        tele = obj.telemetry(goal, act)
        tele.update(
            status=status,
            stop_requested=True,
            stop_reference=np.asarray(goal, float).tolist(),
            cloud_size=int(len(cloud)),
            stop_radius=float(policy_obj._pointnav_stop_radius),
            stop_kind=("mission_stop" if status == "mission_stop" else
                       ("target_abandoned_explore"
                        if status == "target_abandoned_explore" else None)),
            target_abandoned=bool(status == "target_abandoned_explore"),
        )
        policy_obj._last_nav_telemetry = tele
        return torch.tensor([[int(act)]], dtype=torch.long)

    policy_obj._pointnav = navigate_controller

    def explore(observations):
        t = policy_obj._num_steps
        cache = policy_obj._observations_cache
        pts = np.array(cache["frontier_sensor"], float).reshape(-1, 2)
        policy_obj._last_frontiers = pts.copy()
        s = np.r_[cache["robot_xy"], cache["robot_heading"]]
        seen, surf = footprint(cache["bamos_raw_depth"], s)

        def rank(options):
            frontier, _ = policy_obj._get_best_frontier(observations, options)
            return frontier

        low_surf = low_surface(cache["bamos_raw_depth"], s)
        act, f_sel = nav.explore_action(
            policy_obj._obstacle_map, s, t, pts, rank,
            np.union1d(seen, surf), surface=low_surf)
        tele = nav.telemetry(f_sel, act)
        if len(pts) == 0:
            tele["status"] = "no_frontiers_fallback"
        policy_obj._last_nav_telemetry = tele
        if f_sel is not None:
            policy_obj._last_goal = np.asarray(f_sel, float).copy()
        return torch.tensor([[int(act)]], dtype=torch.long)

    policy_obj._explore = explore


def main():
    g, i, stage = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    if g != "N3_B2":
        raise SystemExit("runner_b2 only supports N3_B2")
    p = path(g, i) if stage == "formal" else B2_BASE / stage / f"{g}_{i}"
    if p.exists():
        raise FileExistsError(p)
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else 500
    original = Policy.from_config
    holder = []

    def factory(cfg):
        obj = original(cfg)
        params = replace(Params.load(cfg), cooldown=EXPLORE_COOLDOWN)
        install_policy(obj, params)
        holder.append((obj, params))
        return obj

    Policy.from_config = staticmethod(factory)
    sys.argv = ["live.py", "--backend", "pointnav", "--task", str(i),
                "--out", str(p), "--max-steps", str(limit)]
    live.main()
    obj, params = holder[0]
    nav = obj._discrete
    nv = obj._b2_object
    events = list(nav.events) + list(nv.events)
    (p / "planner.json").write_text(json.dumps(dict(
        method=g, plans=int(nav.calls + nv.calls),
        replans=int(nav.replans + nv.replans),
        unfreeze=int(nav.unfreeze + nv.unfreeze),
        explore_fallback_steps=int(nav.explore_fallback_steps),
        collision_blocks=len(nav.dynamic_blocks),
        target_abandons=int(nv.abandoned_count),
        local_horizon_steps=int(nv.local_horizon_steps),
        planner_safety_margin_m=float(PLANNER_SAFETY_MARGIN_M),
        events=events, params=params.to_dict())))
    ep_path = p / "episode.json"
    episode = read(ep_path)
    episode["nav_summary"] = dict(
        plan_count=int(nav.calls + nv.calls),
        replan_count=int(nav.replans + nv.replans),
        blacklist_count=int(sum(1 for e in events if e.get("event") == "release")),
        blacklist_unfreeze_count=int(sum(1 for e in events if e.get("event") == "unfreeze")),
        arrival_count=int(sum(1 for e in events if e.get("event") == "release"
                           and e.get("reason") == "arrived")),
        explore_fallback_steps=int(nav.explore_fallback_steps),
        collision_blocks=int(len(nav.dynamic_blocks)),
        target_abandons=int(nv.abandoned_count),
        local_horizon_steps=int(nv.local_horizon_steps),
        planner_safety_margin_m=float(PLANNER_SAFETY_MARGIN_M),
        legacy_fallback_steps=0,
        config=params.to_dict(),
    )
    ep_path.write_text(json.dumps(episode, indent=2))
    (p / "complete").write_text(g)


if __name__ == "__main__":
    main()
