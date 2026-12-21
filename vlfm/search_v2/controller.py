"""V1.4/V1.5 controller: surface evidence, frontier selection/persistence,
progress monitoring, anti-oscillation, and minimal V2 multi-instance memory.

Only active in experiments that set SEARCH_V2_CONFIG.  In shadow mode all
diagnostics are computed but original VLFM decisions and reporting are kept.
"""
from collections import Counter, deque
import json
import os
from pathlib import Path
import time

import numpy as np

from .config import SearchV2Config
from .cycle import FixedAcyclicEnforcer
from .features import surface_features
from .multi_instance import InstanceMemory
from .progress import ProgressMonitor, Track
from .selection import rank_candidates
from .surface_evidence import SurfaceSearchEvidence


def _finite_round(x):
    if isinstance(x, dict):
        return {k: _finite_round(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite_round(v) for v in x]
    if isinstance(x, np.ndarray):
        return _finite_round(x.tolist())
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return round(v, 6) if np.isfinite(v) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


class SearchV2Controller:
    def __init__(self, policy):
        config = SearchV2Config.from_env()
        if config is None:
            raise ValueError("SearchV2Controller requires SEARCH_V2_CONFIG")
        if os.environ.get("SEARCH_SETTINGS"):
            raise ValueError("SEARCH_SETTINGS (V1.3) and SEARCH_V2_CONFIG cannot both be set")
        if getattr(policy, "_object_bayes", None) is not None or policy._bamos_config.enabled:
            raise ValueError("V2 search requires original object backend and old IG disabled")
        self.config = config
        self.policy = policy
        self.grid = policy._obstacle_map
        self.root = Path(os.environ["BAMOS_OUTPUT"]).resolve()
        self.root.relative_to(Path(__file__).resolve().parents[2])
        self.surface = SurfaceSearchEvidence(self.grid, config)
        self.instances = InstanceMemory(config) if config.multi_instance else None
        self.progress_monitor = ProgressMonitor(self)
        height, width = self.grid._map.shape
        self.height, self.width = int(height), int(width)
        self.ppm = float(self.grid.pixels_per_meter)
        self.cell_area = 1.0 / (self.ppm ** 2)
        idx = np.arange(self.height * self.width, dtype=np.int64)
        self.cell_row = idx // self.width
        self.cell_col = idx % self.width
        self.cell_x = ((self.cell_row - self.grid._episode_pixel_origin[1]) / self.ppm).astype(np.float32)
        self.cell_y = ((self.grid.size - self.cell_col - self.grid._episode_pixel_origin[0]) / self.ppm).astype(np.float32)
        self.metrics = Counter()
        self.reset()

    # -- lifecycle ---------------------------------------------------------
    def reset(self):
        self.surface.reset()
        if self.instances is not None:
            self.instances.reset()
        self.prev_explored = np.zeros((self.height, self.width), bool)
        self.prev_obstacle = np.zeros((self.height, self.width), bool)
        self.step_events = deque(maxlen=int(self.config.progress_window) + 2)
        self.active_track = None
        self.tracks = {}
        self.next_track_id = 0
        self.released = []
        self.report_steps = []
        self.reported_total = 0
        self.prev_xy = None
        self.distance = 0.0
        self.path = []
        self.prev_last_goal = np.zeros(2)
        self.pointnav_reset_count = 0
        self.pointnav_reset_steps = []
        self.frame_records = []
        self.pending_observation = None
        self.pending_decision = None
        self.last_pose = None
        self.last_observe_seconds = 0.0
        self.last_sort_seconds = 0.0
        self.step_seconds = 0.0
        self.decision_rows = []
        self.finish_calls = 0
        self.last_frontiers = np.zeros((0, 2), float)
        self.last_finished_row = {}
        self.metrics = Counter()

    def _write_jsonl(self, filename, row):
        with (self.root / filename).open("a") as f:
            f.write(json.dumps(_finite_round(row), allow_nan=False) + "\n")

    # -- observation hooks -------------------------------------------------
    def observe_evidence(self, policy, rgb, raw_depth, pose, near, far, fx, fy, detector_ok=True):
        t = time.perf_counter()
        step = int(policy._num_steps)
        episode_id = os.environ.get("BAMOS_EPISODE_KEY", "unassigned")
        self.last_pose = np.asarray(pose, float).copy()
        ev = self.surface.observe(
            raw_depth, pose, near, far, fx, fy, detector_ok=detector_ok,
            frame_id=step, episode_id=episode_id)
        explored = self.grid.explored_area.astype(bool)
        obstacle = self.grid._map.astype(bool)
        new_explored = np.flatnonzero(explored.ravel() & ~self.prev_explored.ravel()).astype(np.int64)
        new_obstacle = np.flatnonzero(obstacle.ravel() & ~self.prev_obstacle.ravel()).astype(np.int64)
        self.prev_explored = explored.copy()
        self.prev_obstacle = obstacle.copy()
        new_surface = np.asarray(ev.get("new_surface_cells_idx", np.zeros(0, np.int64)), np.int64)
        e_cells = np.asarray(ev.get("changed_cells", np.zeros(0, np.int64)), np.int64)
        e_delta = np.asarray(ev.get("changed_delta", np.zeros(0, np.float32)), np.float32)
        event = dict(step=step, new_explored=new_explored, new_obstacle=new_obstacle,
                     new_surface=new_surface, e_cells=e_cells, e_delta=e_delta)
        # Avoid duplicate step event if called twice for the same frame.
        if self.step_events and int(self.step_events[-1]["step"]) == step:
            self.step_events[-1] = event
        else:
            self.step_events.append(event)
        self.last_observe_seconds = time.perf_counter() - t
        self.step_seconds += self.last_observe_seconds
        self.pending_observation = dict(
            step=step, episode_id=episode_id,
            detector_ok=bool(detector_ok),
            observation_status=ev.get("status"),
            depth_valid_fraction=ev.get("depth_valid_fraction"),
            visible_surface_voxels=ev.get("visible_voxels", 0),
            new_surface_voxels=ev.get("new_voxels", 0),
            improved_surface_voxels=ev.get("improved_voxels", 0),
            repeated_surface_voxels=ev.get("repeated_voxels", 0),
            new_surface_area_m2=float(len(new_surface) * self.cell_area),
            new_explored_area_m2=float(len(new_explored) * self.cell_area),
            new_obstacle_area_m2=float(len(new_obstacle) * self.cell_area),
            evidence_delta_2d_m2=float(ev.get("evidence_delta", 0.0)),
            surface_new_cells=int(ev.get("new_surface_cells", 0)),
            surface_q_mean=ev.get("q_mean"),
            evidence_mode=self.config.evidence,
            evidence_enabled=bool(self.surface.enabled),
            observe_ms=self.last_observe_seconds * 1000.0)

    def observe_detections(self, policy, detections, clouds, masks, uncertain=False):
        self.frame_records = []
        if self.instances is None or self.config.mode != "active":
            return
        if detections is None:
            return
        step = int(policy._num_steps)
        meta = dict(episode_id=os.environ.get("BAMOS_EPISODE_KEY", "unassigned"),
                    frame_id=step, category=policy._target_object,
                    pose=self.last_pose if self.last_pose is not None else np.eye(4))
        records, reports = self.instances.process_frame(detections, clouds, meta)
        self.frame_records = records
        if reports:
            for r in reports:
                self.report_steps.append((int(r["step"]), int(r["report_id"])))
            self.reported_total += len(reports)
            self.metrics["instance_reports"] += len(reports)

    # -- frontier selection ------------------------------------------------
    @staticmethod
    def _hold_index(policy, points, values, robot_xy):
        last = policy._last_frontier
        if np.array_equal(last, np.zeros(2)):
            return None
        idx = None
        for i, p in enumerate(points):
            if np.array_equal(p, last):
                idx = i
                break
        if idx is None:
            d = np.linalg.norm(points - last, axis=1)
            if len(d) and float(d.min()) <= 0.5:
                idx = int(np.argmin(d))
        if idx is None:
            return None
        if float(values[idx]) + 0.01 > float(policy._last_value):
            return int(idx)
        return None

    def _all_cyclic_fallback(self, sorted_pts, raw_frontiers, robot_xy):
        if len(sorted_pts) == 0:
            return 0
        if self.config.cycle_fix:
            return int(np.argmin(np.linalg.norm(sorted_pts - robot_xy, axis=1)))
        # Preserve the original deployed indexing convention when fix is off.
        raw = np.asarray(raw_frontiers, float)
        if not len(raw):
            return 0
        i = max(range(len(raw)), key=lambda j: np.linalg.norm(raw[j] - robot_xy))
        return int(i) % len(sorted_pts)

    def _original_select(self, policy, observations, frontiers, sorted_pts, sorted_values, robot_xy):
        """Exact copy of deployed BaseITMPolicy._get_best_frontier after sorting."""
        sorted_pts = np.asarray(sorted_pts, float)
        sorted_values = list(sorted_values)
        signature = tuple(sorted_values[:2])
        best_idx = self._hold_index(policy, sorted_pts, sorted_values, robot_xy)
        held = best_idx is not None
        reason = "hold_continued" if held else None
        cyclic_skipped = 0
        if best_idx is None:
            for idx, frontier in enumerate(sorted_pts):
                if policy._acyclic_enforcer.check_cyclic(robot_xy, frontier, signature):
                    cyclic_skipped += 1
                    continue
                best_idx = idx
                reason = "selected"
                break
        fallback = False
        if best_idx is None:
            best_idx = self._all_cyclic_fallback(sorted_pts, frontiers, robot_xy)
            reason = "all_cyclic_fallback"
            fallback = True
        point = sorted_pts[best_idx]
        value = float(sorted_values[best_idx])
        policy._acyclic_enforcer.add_state_action(robot_xy, point, signature)
        policy._last_value = value
        policy._last_frontier = point.copy()
        return point, value, dict(held=bool(held), cyclic_skipped=cyclic_skipped,
                                  fallback=bool(fallback), reason=reason,
                                  signature=signature)

    def _original_sort_choice(self, policy, base_pts, base_vals, frontiers, robot_xy):
        """What original VLFM hold/cycle logic would choose on the base order."""
        pts = np.asarray(base_pts, float)
        vals = list(base_vals)
        signature = tuple(vals[:2])
        hold = self._hold_index(policy, pts, vals, robot_xy)
        if hold is not None:
            return hold, True
        for i, p in enumerate(pts):
            if not policy._acyclic_enforcer.check_cyclic(robot_xy, p, signature):
                return i, False
        return self._all_cyclic_fallback(pts, frontiers, robot_xy), False

    def _matches_release(self, rec, point, robot_xy):
        if np.linalg.norm(np.asarray(point, float) - rec["xy"]) > float(self.config.direction_assoc_distance):
            return False
        d = np.asarray(point, float) - robot_xy
        n = np.linalg.norm(d)
        if n < 1e-8:
            return np.linalg.norm(np.asarray(point, float) - rec["xy"]) <= 0.35
        d = d / n
        cosang = float(np.clip(np.dot(d, rec["direction"]), -1.0, 1.0))
        return cosang >= np.cos(self.config.direction_assoc_angle)

    def _release_reactivated(self, rec, step):
        if step >= int(rec["expiry_step"]):
            return True, "expired"
        # New geometry/surface observation in the released direction sector.
        lo = int(rec["release_step"])
        origin = rec["origin_xy"]
        direction = rec["direction"]
        geom = 0.0
        for event in self.step_events:
            if int(event["step"]) <= lo:
                continue
            if len(event["new_explored"]):
                geom += self.progress_monitor._sector_values(
                    event["new_explored"], None, origin, direction, self.config.sector_radius,
                    self.config.sector_half_angle, self) * self.cell_area
            if len(event["new_surface"]):
                geom += self.progress_monitor._sector_values(
                    event["new_surface"], None, origin, direction, self.config.sector_radius,
                    self.config.sector_half_angle, self) * self.cell_area
        if geom >= float(self.config.min_geometry_gain):
            return True, "new_geometry"
        if self.instances is not None:
            for report in self.instances.reports:
                if int(report["step"]) <= lo:
                    continue
                pos = np.asarray(report["position_mean"], float)[:2]
                if np.linalg.norm(pos - rec["xy"]) <= 2.5:
                    return True, "new_instance"
        return False, None

    def _match_track_candidate(self, track, points, robot_xy):
        if track is None or not len(points):
            return None, False
        # Spatial continuity around the last tracked frontier is primary; the
        # robot->frontier direction can legitimately rotate while turning to
        # observe or moving around a corner.  Direction is only a tie-breaker.
        dists = []
        for j, p in enumerate(points):
            d = float(np.linalg.norm(p - track.last_frontier))
            if d <= float(self.config.direction_assoc_distance):
                dists.append((d, j, p))
        if not dists:
            return None, False
        dists.sort(key=lambda x: x[0])
        best_d, best_j, best_p = dists[0]
        if len(dists) > 1:
            second_d = dists[1][0]
            if second_d - best_d < 0.15:
                # Ambiguous spatial association: prefer direction agreement,
                # otherwise keep the closest but mark the track uncertain.
                vec = best_p - robot_xy
                n = float(np.linalg.norm(vec))
                cosang = (float(np.clip(np.dot(vec / n, track.direction), -1, 1))
                          if n > 1e-8 else 1.0)
                if cosang < np.cos(self.config.direction_assoc_angle):
                    return int(best_j), True
                return int(best_j), True
        return int(best_j), False

    def _select_from_ordered(self, policy, ordered_pts, ordered_suppressed, robot_xy, signature,
                             exclude_idx=None):
        cyclic_skipped = 0
        suppressed_skipped = 0
        for j in range(len(ordered_pts)):
            if exclude_idx is not None and j == int(exclude_idx):
                continue
            if ordered_suppressed[j]:
                suppressed_skipped += 1
                continue
            if policy._acyclic_enforcer.check_cyclic(robot_xy, ordered_pts[j], signature):
                cyclic_skipped += 1
                continue
            return int(j), cyclic_skipped, suppressed_skipped, False
        # No non-suppressed, non-cyclic alternative: allow suppressed/released
        # directions again (original-policy fallback, no permanent blacklist).
        for j in range(len(ordered_pts)):
            if exclude_idx is not None and j == int(exclude_idx):
                continue
            if policy._acyclic_enforcer.check_cyclic(robot_xy, ordered_pts[j], signature):
                cyclic_skipped += 1
                continue
            return int(j), cyclic_skipped, suppressed_skipped, True
        return None, cyclic_skipped, suppressed_skipped, True

    def select_frontier(self, policy, observations, frontiers, sorted_pts, sorted_values):
        t = time.perf_counter()
        step = int(policy._num_steps)
        robot_xy = np.asarray(policy._observations_cache["robot_xy"], float)
        self.last_frontiers = np.asarray(frontiers, float).reshape(-1, 2).copy()
        sorted_pts = np.asarray(sorted_pts, float)
        sorted_values = list(sorted_values)
        if self.config.semantic_ranking:
            base_pts = sorted_pts
            base_vals = sorted_values
        else:
            raw = np.asarray(frontiers, float).reshape(-1, 2)
            dist = np.linalg.norm(raw - robot_xy, axis=1)
            order = np.argsort(dist, kind="stable")
            base_pts = raw[order]
            base_vals = [-float(dist[i]) for i in order]
        m = len(base_pts)
        signature = tuple(base_vals[:2])
        # Shadow mode must reproduce original VLFM behavior on the original order.
        if self.config.mode != "active":
            original_pts, original_vals = sorted_pts, sorted_values
            point, value, info = self._original_select(
                policy, observations, frontiers, original_pts, original_vals, robot_xy)
            if self.surface.enabled:
                feats = [surface_features(policy, self.surface, p, robot_xy, self.config)
                         for p in base_pts]
            else:
                feats = [None] * m
            _, _, sel_rec = rank_candidates(
                base_pts, base_vals, feats, np.zeros(m, bool), self.config,
                self.surface.enabled and self.config.evidence != "off", execute_active=False)
            self.pending_decision = dict(
                step=step, shadow=True, selection=sel_rec,
                chosen=dict(xy=point.tolist(), value=value,
                            reason=info["reason"], track_id=None),
                **{k: info[k] for k in ("held", "cyclic_skipped", "fallback")})
            self.selected_point = point
            self._last_selected_xy = point.copy()
            self.last_sort_seconds = time.perf_counter() - t
            self.step_seconds += self.last_sort_seconds
            return point, value
        # 1. Suppression / reactivation bookkeeping for released directions.
        suppressed_flags = np.zeros(m, bool)
        reactivation_events = []
        if self.released:
            still = []
            for rec in self.released:
                matched = [i for i, p in enumerate(base_pts) if self._matches_release(rec, p, robot_xy)]
                if not matched:
                    # Keep until expiry even if waypoint temporarily moved.
                    if step < int(rec["expiry_step"]):
                        still.append(rec)
                    continue
                reactivated, why = self._release_reactivated(rec, step)
                if reactivated:
                    reactivation_events.append(dict(track_id=rec["track_id"], reason=why,
                                                    xy=rec["xy"], step=step))
                    self.metrics["frontier_reactivation_count"] += 1
                else:
                    for i in matched:
                        suppressed_flags[i] = True
                    still.append(rec)
            self.released = still
        # 2. Features and constrained semantic ordering.
        need_features = bool(self.surface.enabled and self.config.evidence != "off" and
                             (self.config.selection == "evidence" or self.config.persistence == "progress"))
        features = ([surface_features(policy, self.surface, p, robot_xy, self.config)
                     for p in base_pts] if need_features else [None] * m)
        ordered_pts, ordered_vals, sel_rec = rank_candidates(
            base_pts, base_vals, features, suppressed_flags, self.config,
            evidence_enabled=bool(self.surface.enabled and self.config.evidence != "off"),
            execute_active=True)
        exec_order = np.asarray(sel_rec["executed_order"], int)
        ordered_features = [features[i] if features else None for i in exec_order]
        ordered_suppressed = np.asarray([suppressed_flags[i] for i in exec_order], bool) if m else np.zeros(0, bool)
        hold_idx = self._hold_index(policy, ordered_pts, ordered_vals, robot_xy)
        orig_base_idx, orig_base_held = self._original_sort_choice(
            policy, base_pts, base_vals, frontiers, robot_xy)
        orig_base_xy = base_pts[orig_base_idx].tolist() if m else None
        # 3. Persistence decision.
        progress_info = None
        release_info = None
        track_match_idx, track_uncertain = self._match_track_candidate(
            self.active_track, ordered_pts, robot_xy)
        if self.active_track is not None:
            self.active_track.uncertain = track_uncertain
        choice_idx = None
        reason = None
        released_now = False
        hold_used = False
        cyclic_skipped = 0
        suppressed_skipped = 0
        fallback = False
        if (self.config.persistence == "progress" and self.active_track is not None and
                track_match_idx is not None):
            current_point = ordered_pts[track_match_idx]
            current_feat = ordered_features[track_match_idx] if ordered_features else None
            progress_info = self.progress_monitor.evaluate(
                self.active_track, current_point, robot_xy,
                current_feat or {}, step,
                self.reported_total if self.instances is not None else None,
                surface_enabled=bool(self.surface.enabled))
            if progress_info["release"]:
                released_now = True
                rel = dict(
                    track_id=self.active_track.track_id,
                    xy=current_point.copy(),
                    origin_xy=robot_xy.copy(),
                    direction=((current_point - robot_xy) /
                               max(float(np.linalg.norm(current_point - robot_xy)), 1e-8)),
                    release_step=step,
                    expiry_step=step + int(self.config.release_cooldown),
                    reason=progress_info["release_primary"],
                    progress=progress_info,
                    frontier_index_base=int(exec_order[track_match_idx]))
                self.released.append(rel)
                self.metrics["frontier_releases"] += 1
                primary = progress_info["release_primary"] or "geometry"
                self.metrics["release_by_" + primary] += 1
                release_info = rel
                # skip released candidate and any existing suppression; select alternative
                ordered_suppressed2 = ordered_suppressed.copy()
                ordered_suppressed2[track_match_idx] = True
                choice_idx, cs, ss, fb = self._select_from_ordered(
                    policy, ordered_pts, ordered_suppressed2, robot_xy, signature,
                    exclude_idx=track_match_idx)
                cyclic_skipped += cs
                suppressed_skipped += ss
                if choice_idx is None:
                    choice_idx = self._all_cyclic_fallback(ordered_pts, frontiers, robot_xy)
                    fb = True
                    reason = "all_cyclic_fallback"
                else:
                    reason = "release_switch"
                fallback = fallback or fb
            else:
                choice_idx = track_match_idx
                hold_used = hold_idx == track_match_idx
                reason = "hold_continued" if hold_used else "progress_continued"
        if choice_idx is None and not released_now:
            if self.config.persistence == "original" and hold_idx is not None:
                choice_idx = hold_idx
                hold_used = True
                reason = "hold_continued"
            elif self.config.persistence == "progress" and hold_idx is not None and self.active_track is None:
                choice_idx = hold_idx
                hold_used = True
                reason = "hold_continued"
            else:
                choice_idx, cs, ss, fb = self._select_from_ordered(
                    policy, ordered_pts, ordered_suppressed, robot_xy, signature)
                cyclic_skipped += cs
                suppressed_skipped += ss
                fallback = fb
                if choice_idx is None:
                    choice_idx = self._all_cyclic_fallback(ordered_pts, frontiers, robot_xy)
                    fallback = True
                    reason = "all_cyclic_fallback"
                else:
                    reason = "selected_without_hold"
        if choice_idx is None:
            choice_idx = 0
            reason = "fallback_zero"
        point = np.asarray(ordered_pts[choice_idx], float)
        value = float(ordered_vals[choice_idx])
        # 4. Update track state and metrics.
        previous_track = self.active_track
        same_track = False
        if (previous_track is not None and not released_now and
                track_match_idx is not None and
                (track_match_idx == choice_idx or
                 np.linalg.norm(point - previous_track.last_frontier) <=
                 float(self.config.direction_assoc_distance))):
            previous_track.snapshot(step, point, robot_xy)
            self.active_track = previous_track
            same_track = True
        else:
            track = Track(self.next_track_id, point, robot_xy, step, self.config)
            self.next_track_id += 1
            self.tracks[track.track_id] = track
            self.active_track = track
        switch = (previous_track is not None and not same_track)
        if switch:
            self.metrics["frontier_switches"] += 1
        if hold_used or reason in ("progress_continued",):
            self.metrics["frontier_holds"] += 1
        self.metrics["frontier_decisions"] += 1
        self.metrics["cyclic_suppression_count"] += cyclic_skipped
        self.metrics["selection_suppressed_skips"] += suppressed_skipped
        if sel_rec["selection_changed"]:
            self.metrics["top_rank_change_count"] += 1
        original_choice_xy = base_pts[orig_base_idx]
        if not np.allclose(point, original_choice_xy):
            self.metrics["actual_choice_change_count"] += 1
        # Changes lost by hold/cycle diagnostics.
        proposed_top = sel_rec["proposed_order"][0] if sel_rec["proposed_order"] else 0
        if sel_rec["selection_changed"] and hold_idx is not None and \
                np.allclose(ordered_pts[choice_idx], ordered_pts[hold_idx]) and hold_idx != 0:
            self.metrics["changes_lost_by_hold"] += 1
        if sel_rec["selection_changed"] and cyclic_skipped > 0 and choice_idx != 0:
            self.metrics["changes_lost_by_cycle"] += 1
        # Apply cycle state and original policy caches.
        policy._acyclic_enforcer.add_state_action(robot_xy, point, signature)
        policy._last_value = value
        policy._last_frontier = point.copy()
        self.selected_point = point
        self._last_selected_xy = point.copy()
        self.last_sort_seconds = time.perf_counter() - t
        self.step_seconds += self.last_sort_seconds
        selected_base_idx = int(exec_order[choice_idx]) if m else None
        decision = dict(
            step=step, robot_xy=robot_xy.tolist(), shadow=False,
            semantic_ranking=bool(self.config.semantic_ranking),
            evidence_mode=self.config.evidence,
            selection_enabled=bool(self.config.selection == "evidence"),
            persistence=bool(self.config.persistence == "progress"),
            selection=sel_rec,
            ordered_xy=np.asarray(ordered_pts).round(4).tolist(),
            ordered_values=[round(float(v), 6) for v in ordered_vals],
            ordered_exec_order=exec_order.tolist(),
            features=[dict((k, (round(v, 5) if isinstance(v, (float, np.floating)) else v))
                           for k, v in (f or {}).items() if k in (
                               "valid", "support_m2", "support_voxels", "repetition_D",
                               "remaining_G_m2", "unknown_boundary_m", "redundant",
                               "reason", "approach", "yaw"))
                      for f in ordered_features],
            hold_preview=dict(index=None if hold_idx is None else int(hold_idx),
                              xy=None if hold_idx is None else ordered_pts[hold_idx].tolist(),
                              held=bool(hold_idx is not None)),
            original_sort_choice=dict(index=int(orig_base_idx), xy=orig_base_xy,
                                      held=bool(orig_base_held)),
            original_sort_signature_preserved=True,
            progress=progress_info,
            release=release_info,
            reactivations=reactivation_events,
            chosen=dict(index_ordered=int(choice_idx), index_base=selected_base_idx,
                        xy=point.tolist(), value=value, reason=reason,
                        hold_used=bool(hold_used), switched=bool(switch),
                        track_id=int(self.active_track.track_id),
                        cyclic_skipped=int(cyclic_skipped),
                        suppressed_skipped=int(suppressed_skipped),
                        fallback=bool(fallback)),
            counts=dict(self.metrics),
            selection_top_changed=bool(sel_rec["selection_changed"]),
            proposed_top_xy=(sel_rec["candidate_xy"][proposed_top]
                             if m and proposed_top < m else None),
            base_top_xy=sel_rec["candidate_xy"][0] if m else None,
        )
        self.pending_decision = decision
        self.decision_rows.append(decision)
        return point, value

    # -- step finalization -------------------------------------------------
    def finish(self, policy, action, mode):
        step = int(policy._num_steps)
        xy = np.asarray(policy._observations_cache["robot_xy"], float)
        yaw = float(policy._observations_cache["robot_heading"])
        if self.prev_xy is not None:
            self.distance += float(np.linalg.norm(xy - self.prev_xy))
        self.prev_xy = xy.copy()
        self.path.append(xy.tolist())
        last_goal = np.asarray(policy._last_goal, float)
        goal_changed = (not np.array_equal(last_goal, self.prev_last_goal) and
                        float(np.linalg.norm(last_goal - self.prev_last_goal)) > 0.1)
        if goal_changed:
            self.pointnav_reset_count += 1
            self.pointnav_reset_steps.append(step)
            self.metrics["pointnav_reset_count"] += 1
        self.prev_last_goal = last_goal.copy()
        if mode != "explore" and self.active_track is not None:
            # Do not carry a stale exploration track across goal navigation.
            self.active_track = None
        row = dict(step=step, episode_id=os.environ.get("BAMOS_EPISODE_KEY", "unassigned"),
                   pose=[float(xy[0]), float(xy[1]), yaw],
                   action=int(action), mode=mode, distance_m=self.distance,
                   ms=self.step_seconds * 1000.0,
                   last_goal=[float(last_goal[0]), float(last_goal[1])],
                   pointnav_reset_count=self.pointnav_reset_count,
                   pointnav_reset_now=bool(goal_changed),
                   reported_total=self.reported_total,
                   instance_status=(self.instances.status_summary(step)
                                    if self.instances is not None else None))
        if self.pending_observation is not None:
            row.update(self.pending_observation)
        if self.pending_decision is not None:
            row["decision"] = self.pending_decision
        if self.frame_records:
            row["instance_frame_records"] = self.frame_records
        if self.instances is not None:
            row["reported_instance_ids"] = [h.instance_id for h in self.instances.hypotheses if h.reported]
        self.last_finished_row = row
        self._write_jsonl("search_v2.jsonl", row)
        self.finish_calls += 1
        self.pending_observation = None
        self.pending_decision = None
        self.step_seconds = 0.0
