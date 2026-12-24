"""Progress monitoring for an actively tracked frontier direction.

Progress features use only the public map/depth/pose history and optional
surface search evidence.  Necessary corridor transit counts as navigation
progress; turning in place that reveals new geometry/evidence is progress too.
Release is never permanent and requires sustained lack of progress plus
sufficient repetition evidence (for evidence-enabled variants).
"""
import math
import numpy as np


class Track:
    def __init__(self, track_id, frontier_xy, robot_xy, step, config):
        self.track_id = int(track_id)
        self.created_step = int(step)
        frontier_xy = np.asarray(frontier_xy, float)
        robot_xy = np.asarray(robot_xy, float)
        d = frontier_xy - robot_xy
        norm = float(np.linalg.norm(d))
        self.initial_direction = d / norm if norm > 1e-8 else np.array([1.0, 0.0])
        self.direction = self.initial_direction.copy()
        self.last_frontier = frontier_xy.copy()
        self.history = [(int(step), robot_xy.copy(), frontier_xy.copy(), norm)]
        self.uncertain = False
        self.release_causes = []

    def snapshot(self, step, frontier_xy, robot_xy):
        frontier_xy = np.asarray(frontier_xy, float)
        robot_xy = np.asarray(robot_xy, float)
        d = frontier_xy - robot_xy
        norm = float(np.linalg.norm(d))
        if norm > 1e-8:
            new_dir = d / norm
            # moderate smoothing resists waypoint jitter while keeping direction local
            self.direction = 0.7 * self.direction + 0.3 * new_dir
            n = float(np.linalg.norm(self.direction))
            if n > 1e-8:
                self.direction = self.direction / n
        self.last_frontier = frontier_xy.copy()
        self.history.append((int(step), robot_xy.copy(), frontier_xy.copy(), norm))
        if len(self.history) > 200:
            self.history = self.history[-200:]


class ProgressMonitor:
    def __init__(self, controller):
        self.c = controller

    @staticmethod
    def _sector_values(cells, values, origin, direction, radius, half_angle, ctrl):
        if cells is None or len(cells) == 0:
            return 0.0
        cells = np.asarray(cells, np.int64)
        x = ctrl.cell_x[cells]
        y = ctrl.cell_y[cells]
        dx = x - origin[0]
        dy = y - origin[1]
        dist2 = dx * dx + dy * dy
        ux, uy = float(direction[0]), float(direction[1])
        dot = dx * ux + dy * uy
        cross = dx * uy - dy * ux
        # half_angle is <= 45 degrees in all default configs; tan is safe.
        angle_ok = (dot > 0) & (np.abs(cross) <= math.tan(half_angle) * dot + 1e-9)
        mask = (dist2 <= radius * radius) & angle_ok
        if not mask.any():
            return 0.0
        vals = values if values is not None else np.ones(len(cells), np.float64)
        return float(np.asarray(vals, np.float64)[mask].sum())

    def evaluate(self, track, current_point, robot_xy, features, step, instances_reported,
                 surface_enabled):
        cfg = self.c.config
        grid = self.c.policy._obstacle_map
        origin = np.asarray(robot_xy, float)
        current_point = np.asarray(current_point, float)
        dvec = current_point - origin
        dnorm = float(np.linalg.norm(dvec))
        direction = dvec / dnorm if dnorm > 1e-8 else track.direction
        half = float(cfg.sector_half_angle)
        radius = float(cfg.sector_radius)
        cell_area = 1.0 / (float(grid.pixels_per_meter) ** 2)
        lo = max(int(track.created_step), int(step) - int(cfg.progress_window))
        events = [e for e in self.c.step_events if lo < int(e["step"]) <= int(step)]
        window_steps = max(0, int(step) - lo)
        geom_explored = 0.0
        geom_surface = 0.0
        boundary_advance = 0.0
        evidence_gain = 0.0
        for e in events:
            if len(e["new_explored"]):
                geom_explored += self._sector_values(
                    e["new_explored"], None, origin, direction, radius, half, self.c) * cell_area
            if len(e["new_surface"]):
                geom_surface += (
                    self._sector_values(e["new_surface"], None, origin, direction, radius, half, self.c) * cell_area
                )
            if len(e["e_cells"]):
                evidence_gain += (
                    self._sector_values(e["e_cells"], e["e_delta"], origin, direction, radius, half, self.c) * cell_area
                )
        geometry_gain = geom_explored + geom_surface
        # Frontier boundary advance along the tracked direction.
        frontier_hist = [h for h in track.history if h[0] <= int(step)]
        ref_frontier = frontier_hist[0][2] if frontier_hist else track.last_frontier
        boundary_advance = float(np.dot(current_point - ref_frontier, direction))
        # Navigation progress from displacement and distance reduction.
        ref = None
        for h in track.history:
            if h[0] >= lo:
                ref = h
                break
        if ref is None:
            ref = track.history[0] if track.history else (int(step), origin.copy(), current_point.copy(), dnorm)
        robot_ref, frontier_ref, dist_ref = ref[1], ref[2], float(ref[3])
        disp = origin - robot_ref
        disp_norm = float(np.linalg.norm(disp))
        align = float(np.dot(disp, direction)) if disp_norm > 1e-9 else 0.0
        approach_delta = dist_ref - dnorm
        # Repeated/necessary corridor motion along direction counts as progress.
        nav_progress = bool(
            approach_delta >= float(cfg.approach_progress)
            or (disp_norm >= float(cfg.min_displacement) and align / max(disp_norm, 1e-9) >= 0.5)
        )
        # Instance progress (multi-instance reports inside the window).
        instance_progress = 0
        if instances_reported is not None:
            report_steps = self.c.report_steps
            instance_progress = int(sum(1 for s, _ in report_steps if lo < s <= step))
        evidence_enabled = bool(surface_enabled and cfg.evidence != "off")
        elapsed = int(step) - int(track.created_step)
        if evidence_enabled:
            repetition_sufficient = bool(features.get("redundant", False))
        else:
            # Geometry/navigation-only mode: lack of progress itself is the
            # geometric repetition criterion; no search evidence is consulted.
            repetition_sufficient = True
        no_geometry = geometry_gain < float(cfg.min_geometry_gain) and boundary_advance < float(
            cfg.boundary_advance_min
        )
        no_evidence = (not evidence_enabled) or (evidence_gain < float(cfg.min_evidence_gain))
        no_navigation = not nav_progress
        no_instance = instance_progress == 0
        no_progress = no_geometry and no_evidence and no_navigation and no_instance
        enough_time = elapsed >= int(cfg.min_track_steps) and window_steps >= min(
            int(cfg.progress_window), max(1, int(cfg.min_track_steps) - 1)
        )
        release = bool(enough_time and no_progress and repetition_sufficient)
        primary = None
        if release:
            if evidence_enabled and repetition_sufficient:
                primary = "evidence"
            elif not nav_progress and disp_norm < 0.10:
                primary = "navigation_failure"
            else:
                primary = "geometry"
        return dict(
            geometry_gain_m2=float(geometry_gain),
            geometry_explored_m2=float(geom_explored),
            geometry_surface_m2=float(geom_surface),
            boundary_advance_m=float(boundary_advance),
            evidence_gain_m2=float(evidence_gain) if evidence_enabled else 0.0,
            navigation_progress=bool(nav_progress),
            approach_delta_m=float(approach_delta),
            robot_displacement_m=float(disp_norm),
            direction_alignment=float(align / disp_norm) if disp_norm > 1e-9 else 0.0,
            instance_progress=int(instance_progress),
            no_geometry=bool(no_geometry),
            no_evidence=bool(no_evidence),
            no_navigation=bool(no_navigation),
            no_instance=bool(no_instance),
            repetition_sufficient=bool(repetition_sufficient),
            elapsed_steps=int(elapsed),
            window_steps=int(window_steps),
            release=release,
            release_primary=primary,
            track_id=int(track.track_id),
        )
