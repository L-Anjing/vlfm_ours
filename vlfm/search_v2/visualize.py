"""Real-run synchronized visualization frame (RGB + maps + online telemetry).

Rendered from live policy state after each environment step; no GT is read and
no policy decision is affected.
"""

import os

import cv2
import numpy as np


def _map_view(array, grid, robot_xy, colormap=None, peak=None, out_size=(320, 240), half=240):
    """Crop a 2D array around the robot (flipud display) and resize."""
    size = grid.size
    half = int(min(half, size // 2))
    px = grid._xy_to_px(np.asarray(robot_xy, float)[None, :])[0]
    col, row = int(px[0]), int(px[1])
    r0 = int(np.clip(row - half, 0, size - 2 * half))
    c0 = int(np.clip(col - half, 0, size - 2 * half))
    crop = np.asarray(array)[r0 : r0 + 2 * half, c0 : c0 + 2 * half]
    if crop.ndim == 2:
        if colormap is not None:
            a = crop.astype(np.float32)
            p = float(peak) if peak is not None else float(np.max(a))
            if p <= 1e-9:
                norm = np.zeros_like(a, np.uint8)
            else:
                norm = np.clip(a / p * 255.0, 0, 255).astype(np.uint8)
            view = cv2.applyColorMap(norm, colormap)
        else:
            view = cv2.cvtColor(np.clip(crop, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    else:
        view = np.asarray(crop, np.uint8).copy()
    view = np.flipud(view)
    view = cv2.resize(view, out_size, interpolation=cv2.INTER_NEAREST)
    return view, (r0, c0, half, out_size)


def _pt_fn(geom, grid):
    r0, c0, half, (ow, oh) = geom
    size = grid.size
    scale_x = ow / float(2 * half)
    scale_y = oh / float(2 * half)

    def fn(xy):
        px = grid._xy_to_px(np.asarray(xy, float).reshape(-1, 2))
        col = px[:, 0]
        row = px[:, 1]
        x = (col - c0) * scale_x
        y = ((r0 + 2 * half - 1) - row) * scale_y
        return x, y

    return fn


def _draw_markers(tile, geom, grid, controller, policy, trajectory, heavy=True):
    fn = _pt_fn(geom, grid)
    # trajectory
    if trajectory is not None and len(trajectory) > 1:
        x, y = fn(np.asarray(trajectory, float))
        pts = np.stack((x, y), axis=1).astype(np.int32)
        cv2.polylines(tile, [pts], False, (238, 216, 70), 2, cv2.LINE_AA)
    frontiers = getattr(controller, "last_frontiers", None) if controller is not None else None
    if frontiers is None or len(frontiers) == 0:
        frontiers = getattr(policy, "_last_frontiers", np.zeros((0, 2)))
    if frontiers is not None and len(frontiers):
        x, y = fn(frontiers)
        for xx, yy in zip(x, y):
            if 0 <= xx < tile.shape[1] and 0 <= yy < tile.shape[0]:
                cv2.circle(tile, (int(round(xx)), int(round(yy))), 4 if heavy else 3, (190, 190, 190), 1, cv2.LINE_AA)
    # suppressed / released directions
    if controller is not None:
        for rec in list(getattr(controller, "released", [])):
            x, y = fn(rec["xy"])
            if 0 <= x[0] < tile.shape[1] and 0 <= y[0] < tile.shape[0]:
                cx, cy = int(round(x[0])), int(round(y[0]))
                cv2.drawMarker(tile, (cx, cy), (50, 70, 255), cv2.MARKER_TILTED_CROSS, 12, 2, cv2.LINE_AA)
    # chosen frontier and robot
    goal = getattr(policy, "_last_goal", np.zeros(2))
    if not np.array_equal(np.asarray(goal, float), np.zeros(2)):
        x, y = fn(np.asarray(goal, float)[None, :])
        if 0 <= x[0] < tile.shape[1] and 0 <= y[0] < tile.shape[0]:
            cv2.circle(tile, (int(round(x[0])), int(round(y[0]))), 8, (60, 245, 130), 2, cv2.LINE_AA)
    robot_xy = policy._observations_cache.get("robot_xy", None) if hasattr(policy, "_observations_cache") else None
    if robot_xy is None and controller is not None and len(controller.path):
        robot_xy = np.asarray(controller.path[-1], float)
    if robot_xy is not None:
        x, y = fn(np.asarray(robot_xy, float)[None, :])
        if 0 <= x[0] < tile.shape[1] and 0 <= y[0] < tile.shape[0]:
            cv2.circle(tile, (int(round(x[0])), int(round(y[0]))), 5, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(tile, (int(round(x[0])), int(round(y[0]))), 6, (0, 0, 0), 1, cv2.LINE_AA)
    # instance positions
    instances = getattr(controller, "instances", None) if controller is not None else None
    if instances is not None:
        for h in instances.hypotheses:
            x, y = fn(h.position_mean[:2][None, :])
            if not (0 <= x[0] < tile.shape[1] and 0 <= y[0] < tile.shape[0]):
                continue
            cx, cy = int(round(x[0])), int(round(y[0]))
            color = (255, 220, 40) if h.reported else (40, 220, 255)
            cv2.circle(tile, (cx, cy), 7, color, 2, cv2.LINE_AA)
            cv2.putText(
                tile,
                f"#{h.instance_id}" + ("R" if h.reported else ""),
                (cx + 6, cy - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                color,
                1,
                cv2.LINE_AA,
            )
    return tile


def _label(tile, text):
    cv2.rectangle(tile, (0, 0), (tile.shape[1], 17), (20, 24, 32), -1)
    cv2.putText(tile, text, (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (238, 244, 255), 1, cv2.LINE_AA)


def _tile_from_array(
    array, grid, robot_xy, title, colormap=None, peak=None, controller=None, policy=None, trajectory=None
):
    base, geom = _map_view(array, grid, robot_xy, colormap=colormap, peak=peak)
    if controller is not None or policy is not None:
        _draw_markers(base, geom, grid, controller, policy, trajectory)
    _label(base, title)
    return base


def render_frame(policy, rgb, step, action=None, evaluation_capture=None, trajectory=None):
    """Return a 1280x640 BGR frame using only current online state."""
    canvas = np.full((640, 1280, 3), (16, 22, 33), np.uint8)
    if rgb is not None:
        img = np.asarray(rgb)
        if img.shape[:2] != (480, 640):
            img = cv2.resize(img, (640, 480))
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        left = cv2.cvtColor(img[..., :3], cv2.COLOR_RGB2BGR)
        # Current detections (evaluation capture stores this frame's boxes).
        if evaluation_capture is not None and evaluation_capture.reports:
            controller = getattr(policy, "_search_v2", None)
            records = getattr(controller, "frame_records", []) if controller is not None else []
            for i, rep in enumerate(evaluation_capture.reports):
                box = rep.get("box")
                if box is None:
                    continue
                x1, y1, x2, y2 = [int(round(float(v))) for v in box[:4]]
                color = (60, 245, 130)
                label = f"D{i}"
                if i < len(records):
                    rec = records[i]
                    if rec.get("report_id") is not None:
                        color = (255, 220, 40)
                    if rec.get("instance_id") is not None:
                        label = f"#{rec['instance_id']}" + ("R" if rec.get("report_id") is not None else "")
                cv2.rectangle(left, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    left, label, (x1 + 2, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA
                )
        canvas[0:480, 0:640] = left
    grid = policy._obstacle_map
    controller = getattr(policy, "_search_v2", None)
    row = dict(getattr(controller, "last_finished_row", {}) or {}) if controller is not None else {}
    robot_xy = None
    if controller is not None and len(controller.path):
        robot_xy = np.asarray(controller.path[-1], float)
    elif trajectory is not None and len(trajectory):
        robot_xy = np.asarray(trajectory[-1], float)
    if robot_xy is None:
        robot_xy = np.zeros(2)
    size = grid.size
    # Obstacle base.
    occ = grid._map.astype(bool)
    known = grid.explored_area.astype(bool)
    obst = np.full((size, size, 3), (55, 55, 55), np.uint8)
    obst[known] = (205, 222, 200)
    obst[occ] = (0, 0, 0)
    semantic = np.max(policy._value_map._value_map, axis=-1) if hasattr(policy, "_value_map") else np.zeros((size, size))
    semantic_peak = max(float(np.max(semantic)), 1e-8)
    if controller is not None:
        surface = controller.surface
        evidence = surface.map_2d()
        qcur = surface.current_q_2d()
    else:
        evidence = np.zeros((size, size), np.float32)
        qcur = np.zeros((size, size), np.float32)
    t1 = _tile_from_array(
        obst,
        grid,
        robot_xy,
        "Obstacle map | cyan path | gray frontiers | green current | red X released | cyan # instance",
        None,
        None,
        controller,
        policy,
        trajectory if trajectory is not None else (controller.path if controller else None),
    )
    t2 = _tile_from_array(
        semantic,
        grid,
        robot_xy,
        "Original VLFM semantic value map",
        cv2.COLORMAP_INFERNO,
        semantic_peak,
        controller,
        policy,
        trajectory if trajectory is not None else (controller.path if controller else None),
    )
    t3 = _tile_from_array(
        evidence,
        grid,
        robot_xy,
        "Surface-aware search evidence E",
        cv2.COLORMAP_VIRIDIS,
        1.0,
        controller,
        policy,
        trajectory if trajectory is not None else (controller.path if controller else None),
    )
    t4 = _tile_from_array(
        qcur,
        grid,
        robot_xy,
        "Current surface Q",
        cv2.COLORMAP_MAGMA,
        1.0,
        controller,
        policy,
        trajectory if trajectory is not None else (controller.path if controller else None),
    )
    canvas[0:240, 640:960] = t1
    canvas[0:240, 960:1280] = t2
    canvas[240:480, 640:960] = t3
    canvas[240:480, 960:1280] = t4
    # Bottom telemetry panel.
    panel = canvas[480:640]
    panel[:] = (22, 29, 43)
    mode = row.get("mode", getattr(policy, "_objectnav_mode", "unknown"))
    category = getattr(policy, "_target_object", "") or ""
    action_val = action if action is not None else row.get("action")
    group = os.environ.get("SEARCH_V2_GROUP", "")
    if controller is not None:
        ev_mode = row.get("evidence_mode", controller.config.evidence)
        reported = row.get("reported_total", 0) if controller.instances is not None else None
        decision = row.get("decision") or {}
        chosen = decision.get("chosen") or {}
        features = decision.get("features") or []
        idx = chosen.get("index_ordered")
        feat = features[idx] if (idx is not None and 0 <= idx < len(features)) else {}
        progress = decision.get("progress") or {}
        release = decision.get("release")
        reason = chosen.get("reason", "-")
        if release is not None:
            decision_tag = "RELEASE"
        elif reason in ("hold_continued", "progress_continued"):
            decision_tag = "HOLD"
        elif chosen.get("switched"):
            decision_tag = "SWITCH"
        else:
            decision_tag = "SELECT"
        sem_score = chosen.get("value")
        d_val = feat.get("repetition_D")
        e_val = (1.0 - d_val) if isinstance(d_val, (int, float)) else None
        d_text = f"{d_val:.3f}" if d_val is not None else "UNKNOWN"
        e_text = f"{e_val:.3f}" if e_val is not None else "UNKNOWN"
        geom_prog = progress.get("geometry_gain_m2", row.get("new_explored_area_m2", 0.0))
        ev_prog = progress.get("evidence_gain_m2", row.get("evidence_delta_2d_m2", 0.0))
        reason_detail = feat.get("reason", "")
        if isinstance(release, dict):
            reason_detail = f"release:{release.get('reason','')} " + reason_detail
        sem_text = f"{float(sem_score):.3f}" if isinstance(sem_score, (int, float)) else "N/A"
        lines = [
            (
                f"{group} | step {step} | {mode} | action {action_val} | {category} | reported"
                f" {reported if reported is not None else 'N/A'}"
            ),
            (
                f"semantic {sem_text} | D {d_text} | remaining E {e_text} | dGeom {float(geom_prog or 0):.3f} m2 | dEv"
                f" {float(ev_prog or 0):.3f}"
            ),
            (
                f"{decision_tag} ({reason}) | {reason_detail} | track #{chosen.get('track_id','-')} | suppressed"
                f" {len(controller.released)} | resets {row.get('pointnav_reset_count', 0)}"
            ),
            "Real closed-loop record; online policy uses no GT. Q/E are uncalibrated observation-opportunity proxies.",
        ]
    else:
        object_map = getattr(policy, "_object_map", None)
        detected = object_map.has_object(category) if object_map is not None and category else "N/A"
        lines = [
            (
                f"{group}  |  step {step}  |  mode {mode}  |  action {action_val}  |  category {category}  |  original"
                " VLFM"
            ),
            f"Target detected (online memory): {detected}  |  real closed-loop record",
            "Original obstacle/semantic maps unchanged; no search evidence map in this group.",
            "Online policy uses no GT.",
        ]
    for i, line in enumerate(lines):
        cv2.putText(panel, line, (12, 26 + i * 32), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (236, 244, 255), 1, cv2.LINE_AA)
    return canvas
