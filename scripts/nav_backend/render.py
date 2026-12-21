"""BEV + RGB visualization for navigation backend ablation (real closed-loop frames)."""
import cv2
import numpy as np

from vlfm.navigation.astar_lookahead import build_safe_grid


def _w2p(xy, robot_xy, half=6.0, panel=400):
    px = (float(xy[0]) - float(robot_xy[0]) + half) / (2.0 * half) * (panel - 1)
    py = (float(robot_xy[1]) + half - float(xy[1])) / (2.0 * half) * (panel - 1)
    return int(round(px)), int(round(py))


def _in_panel(px, py, panel=400):
    return 0 <= px < panel and 0 <= py < panel


def render_panel(
    rgb,
    obstacle_map,
    telemetry,
    frontiers,
    trajectory,
    robot_xy,
    heading,
    backend,
    step,
    mode,
    collision,
    width=800,
    height=480,
):
    panel_size = 400
    half_world = 6.0
    canvas = np.full((height, width, 3), (28, 30, 36), dtype=np.uint8)
    bev = np.full((panel_size, panel_size, 3), (26, 28, 34), dtype=np.uint8)
    om = obstacle_map
    size = om._map.shape[0]
    ppm = float(om.pixels_per_meter)
    origin = int(np.ravel(om._episode_pixel_origin)[0])
    xs = robot_xy[0] + np.linspace(-half_world, half_world, panel_size)
    ys = robot_xy[1] + np.linspace(half_world, -half_world, panel_size)
    gx, gy = np.meshgrid(xs, ys)
    ci = np.rint(gx * ppm + origin).astype(np.int64)
    cj = np.rint(origin - gy * ppm).astype(np.int64)
    inside = (ci >= 0) & (ci < size) & (cj >= 0) & (cj < size)
    ii = np.clip(ci, 0, size - 1)
    jj = np.clip(cj, 0, size - 1)
    occupied = np.asarray(om._map, bool)[ii, jj]
    explored = np.asarray(om.explored_area, bool)[ii, jj]
    try:
        safe = build_safe_grid(om).safe[ii, jj]
    except Exception:
        safe = np.zeros_like(explored)
    bev[inside & explored] = (178, 184, 190)
    bev[inside & explored & safe] = (190, 222, 196)
    bev[inside & occupied] = (28, 28, 32)

    # World-anchored overlays (BGR colors).
    if frontiers is not None:
        for p in np.asarray(frontiers, float).reshape(-1, 2):
            x, y = _w2p(p, robot_xy, half_world, panel_size)
            if _in_panel(x, y, panel_size):
                cv2.circle(bev, (x, y), 4, (255, 170, 40), 1, cv2.LINE_AA)  # blue-ish frontiers
    traj = [p for p in (trajectory or []) if p is not None]
    for a, b in zip(traj[:-1], traj[1:]):
        pa = _w2p(a, robot_xy, half_world, panel_size)
        pb = _w2p(b, robot_xy, half_world, panel_size)
        if _in_panel(*pa, panel_size) or _in_panel(*pb, panel_size):
            cv2.line(bev, pa, pb, (220, 220, 60), 1, cv2.LINE_AA)
    tele = telemetry or {}
    raw_goal = tele.get("raw_goal_xy")
    approach = tele.get("approach_xy")
    path = tele.get("path_xy") or []
    look = tele.get("lookahead_xy")
    if raw_goal is not None:
        p = _w2p(raw_goal, robot_xy, half_world, panel_size)
        if _in_panel(*p, panel_size):
            cv2.circle(bev, p, 8, (220, 40, 220), 2, cv2.LINE_AA)  # magenta raw frontier
    if approach is not None:
        p = _w2p(approach, robot_xy, half_world, panel_size)
        if _in_panel(*p, panel_size):
            cv2.drawMarker(bev, p, (0, 150, 255), cv2.MARKER_TILTED_CROSS, 12, 2)
    if len(path) >= 2:
        pts = np.array([_w2p(p, robot_xy, half_world, panel_size) for p in path], np.int32)
        cv2.polylines(bev, [pts], False, (80, 220, 80), 2, cv2.LINE_AA)
    if look is not None:
        p = _w2p(look, robot_xy, half_world, panel_size)
        if _in_panel(*p, panel_size):
            cv2.circle(bev, p, 7, (0, 230, 255), 2, cv2.LINE_AA)  # yellow lookahead
    # Robot + heading arrow
    rp = _w2p(robot_xy, robot_xy, half_world, panel_size)
    rp = (panel_size // 2, panel_size // 2) if not _in_panel(*rp, panel_size) else rp
    hx = int(round(rp[0] + 16 * np.cos(heading)))
    hy = int(round(rp[1] - 16 * np.sin(heading)))
    cv2.circle(bev, rp, 5, (50, 50, 235), -1, cv2.LINE_AA)
    cv2.line(bev, rp, (hx, hy), (50, 50, 235), 2, cv2.LINE_AA)
    cv2.putText(bev, "6m x 6m BEV | x right, y up", (8, 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA)
    canvas[0:panel_size, 0:panel_size] = bev

    # RGB thumbnail on the right.
    rgb_arr = np.asarray(rgb)
    if rgb_arr.ndim == 3 and rgb_arr.shape[2] >= 3:
        bgr = cv2.cvtColor(rgb_arr[..., :3].astype(np.uint8), cv2.COLOR_RGB2BGR)
        bgr = cv2.resize(bgr, (320, 240), interpolation=cv2.INTER_AREA)
        canvas[8:248, 440:760] = bgr
    action_name = tele.get("action_name")
    if action_name is None:
        action_name = {0: "STOP", 1: "MOVE_FORWARD", 2: "TURN_LEFT",
                       3: "TURN_RIGHT"}.get(int(tele.get("action", -1)), "N/A")
    is_pointnav = ("PointNav" in str(backend)) or (tele.get("backend") == "pointnav")
    is_scan = (("SCAN" in str(backend)) or
               (tele.get("backend") in ("scan_planner", "scan_planner_lidar")))
    is_scan_lidar = is_scan and (
        tele.get("cloud_source") == "lidar" or "LiDAR" in str(backend))
    if is_pointnav:
        short_backend = "N0 PointNav"
    elif is_scan_lidar:
        short_backend = "N2-L SCAN-LiDAR"
    elif is_scan:
        short_backend = "N2 SCAN-Planner"
    else:
        short_backend = "N1 A* Lookahead"
    lines = [
        f"{short_backend} | t={step} | {mode} | {action_name}",
    ]
    if raw_goal is not None:
        target_label = "local" if is_scan else "approach"
        lines.append("goal ({:.2f},{:.2f})  {} ({})".format(
            raw_goal[0], raw_goal[1], target_label,
            "N/A" if approach is None else "{:.2f},{:.2f}".format(approach[0], approach[1])))
    if tele.get("progress_m") is not None:
        lines.append("progress {:.2f} / {:.2f} m | dtheta {:.1f} deg".format(
            float(tele.get("progress_m", 0.0)), float(tele.get("path_length_m", 0.0)),
            float(tele.get("delta_theta_deg") or 0.0)))
    if is_pointnav:
        lines.append("PointNav resets {} | goal {:.2f},{:.2f}".format(
            int(tele.get("pointnav_reset_count", 0)),
            float(raw_goal[0]) if raw_goal is not None else 0.0,
            float(raw_goal[1]) if raw_goal is not None else 0.0))
    elif is_scan:
        lines.append("SCAN plan {} replan {} blacklist {} arrivals {}".format(
            int(tele.get("plan_count", 0)), int(tele.get("replan_count", 0)),
            int(tele.get("blacklist_count", 0)), int(tele.get("arrival_count", 0))))
        lines.append("ms/step {:.1f} plan_ms {:.1f} traj_pts {} low_pts {}".format(
            float(tele.get("scan_step_ms", 0.0)),
            float(tele.get("scan_plan_ms", 0.0)),
            int(tele.get("trajectory_points", 0)),
            int(tele.get("cloud_low_points", 0))))
        lines.append("timeout {} unreachable {} osc {} stall {}".format(
            int(tele.get("scan_timeout_count", 0)),
            int(tele.get("scan_unreachable_count", 0)),
            int(tele.get("oscillation_events", 0)),
            int(tele.get("stall_events", 0))))
        if tele.get("replanned"):
            lines.append("REPLAN: {}".format(tele.get("replan_reason")))
        if tele.get("self_collision_now") or tele.get("actual_collision_count", 0):
            lines.append("COLLISION: self-motion pts {}".format(
                int(tele.get("actual_collision_count", 0))))
        if tele.get("arrived"):
            lines.append("ARRIVED at goal")
        if tele.get("blacklisted_goal"):
            lines.append("BLACKLISTED frontier (cooldown)")
    else:
        lines.append("A* plan {} replan {} blacklist {} arrivals {}".format(
            int(tele.get("plan_count", 0)), int(tele.get("replan_count", 0)),
            int(tele.get("blacklist_count", 0)), int(tele.get("arrival_count", 0))))
        lines.append("oscillation {} stall {} unreachable {}".format(
            int(tele.get("oscillation_events", 0)), int(tele.get("stall_events", 0)),
            int(tele.get("unreachable_count", 0))))
        if tele.get("replanned"):
            lines.append("REPLAN: {}".format(tele.get("replan_reason")))
        if tele.get("arrived"):
            lines.append("ARRIVED at approach point")
        if tele.get("blacklisted_goal"):
            lines.append("BLACKLISTED frontier (cooldown)")
    if collision:
        lines.append("COLLISION on this forward step")
    y0 = 262
    for i, line in enumerate(lines[:8]):
        cv2.putText(canvas, line[:56], (406, y0 + i * 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (238, 238, 238), 1, cv2.LINE_AA)
    # Bottom legend bar.
    cv2.rectangle(canvas, (0, 400), (width, height), (18, 20, 26), -1)
    path_label = "SCAN B-spline" if is_scan else "path"
    if is_scan:
        legend = ("frontier=blue raw=magenta local=orange spline=green "
                  "look=yellow robot=red traj=cyan")
        legend_scale = 0.42
    else:
        legend = ("frontiers=blue  goal=magenta  approach=orange  path=green  "
                  "lookahead=yellow  robot=red  traj=cyan")
        legend_scale = 0.44
    cv2.putText(canvas, legend, (10, 424), cv2.FONT_HERSHEY_SIMPLEX, legend_scale,
                (225, 225, 225), 1, cv2.LINE_AA)
    status = tele.get("status", "initialize" if not tele else "ok")
    flags = []
    if tele.get("replanned"):
        flags.append("REPLAN:" + str(tele.get("replan_reason")))
    if tele.get("arrived"):
        flags.append("ARRIVED")
    if tele.get("blacklisted_goal"):
        flags.append("BLACKLIST")
    if collision:
        flags.append("COLLISION")
    if is_scan and tele.get("self_collision_now"):
        flags.append("SELF-COLLISION->3D")
    if is_scan and (tele.get("oscillation_events", 0) or tele.get("stall_events", 0)):
        flags.append("OSC/STALL")
    cv2.putText(canvas, f"status={status}  " + "  ".join(flags), (10, 452),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 220, 120), 1, cv2.LINE_AA)
    if is_scan_lidar:
        foot = ("real closed-loop record; N2-L online uses current LiDAR 3D points only "
                "(no GT/LiDAR BEV)")
    elif is_scan:
        foot = ("real closed-loop record; N2 online uses RGB-D 3D points only "
                "(no GT/LiDAR)")
    else:
        foot = ("real closed-loop record; online policy uses RGB-D ObstacleMap only "
                "(no GT/LiDAR)")
    cv2.putText(canvas, foot[:110], (10, 472), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                (180, 180, 180), 1, cv2.LINE_AA)
    return canvas
