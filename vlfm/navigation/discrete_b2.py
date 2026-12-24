"""N3-B2 discrete action-space navigation fixes.

This module is an additive, isolated variant of :mod:`vlfm.navigation.discrete`.
It keeps the N3-B Explore Resolver / path-hold / productive-completion design
but repairs two failure modes observed on the frozen 12-task benchmark:

* Explore must never emit Habitat STOP.  Failed/unresolvable frontiers are
  temporarily blacklisted, the shortest remaining cooldown can be unfrozen with
  one relaxed approach-radius retry, and a geometry-only safe action is used as
  the last resort instead of STOP.
* Forward collision safety is strengthened with full-radius continuous segment
  checks, a fresh pre-execution check, and persistent self-motion collision
  blocks kept only in this planner's internal grid.

No simulator, detector, evaluator, GT, or legacy controller dependency is used.
"""
from dataclasses import replace
import math

import cv2
import numpy as np
from scipy.ndimage import label

from .discrete import (
    Params, advance, engine, idx, rc, src, segment, support, stamp, wrap,
    plan as base_plan, targets,
)
from .goal_resolver import ReachableGoalResolver


# Fixed B2 policy constants (documented in the manifest and report).
EXPLORE_COOLDOWN = 50
APPROACH_RELAX_FACTOR = 1.5
TARGET_COOLDOWN = 60
LOCAL_STALL_STEPS = 15
LOCAL_STALL_IMPROVEMENT_M = 0.05
SELF_COLLISION_DISP_M = 0.10
PARTIAL_COLLISION_SHORTFALL_M = 0.01  # non-sliding forward is 0.25 m
PLANNER_SAFETY_MARGIN_M = 0.02  # 0.18 m robot radius -> 0.20 m = 4 cells conservative disk


def validmap(m, c, dynamic_blocks=(), surface_mask=None):
    """Known RGB-D free + navigable + full circular robot-radius inflation.

    ``dynamic_blocks`` are planner-local contact points from failed forward
    motion.  They are rasterized as temporary raw obstacles for this planning
    grid only; the upstream RGB-D ObstacleMap is never modified.
    """
    seen, obs, nav = src(m)
    ppm = m.pixels_per_meter
    if surface_mask is not None and surface_mask.shape == obs.shape:
        obs = obs | surface_mask
    eff_radius = c.radius + PLANNER_SAFETY_MARGIN_M
    r_kernel = max(1, int(math.ceil(eff_radius * ppm)))
    # Conservative full robot-radius inflation: a 4-cell (0.20 m at 20 px/m)
    # octagonal kernel (9x9 square with the four corner cells trimmed).  It
    # covers the 0.18 m circular robot radius plus a 0.02 m quantisation
    # margin, is closer to a disk than a square while retaining robust
    # diagonal clearance, and every cell centre within this envelope of an
    # obstacle/unknown cell is excluded.  Unknown cells are barriers in the
    # support mask and are never returned by ``seen & nav``.
    kernel = np.ones((2 * r_kernel + 1, 2 * r_kernel + 1), dtype="B")
    kernel[0, 0] = kernel[0, -1] = kernel[-1, 0] = kernel[-1, -1] = 0
    support_mask = ((seen | ~nav) & ~obs).astype("B")
    clear = cv2.erode(support_mask, kernel, borderType=cv2.BORDER_CONSTANT,
                      borderValue=0)
    grid = np.ascontiguousarray(clear & seen & nav, dtype="B")
    # Temporary self-motion contact points are treated as internal obstacle
    # blobs (same radius kernel as the verified N1 feedback mechanism), never
    # written into the upstream ObstacleMap.
    if dynamic_blocks:
        blocked = np.zeros_like(grid)
        block_r = max(1, int(math.ceil(c.radius * ppm)))  # full robot-radius block
        for xy in dynamic_blocks:
            a, b = rc(xy, m.size, ppm)
            r = block_r
            i0, i1 = max(0, a - r), min(m.size, a + r + 1)
            j0, j1 = max(0, b - r), min(m.size, b + r + 1)
            if i0 >= i1 or j0 >= j1:
                continue
            rr, cc = np.mgrid[i0:i1, j0:j1]
            blocked[i0:i1, j0:j1] |= ((rr - a) ** 2 + (cc - b) ** 2 <= r * r)
        grid[blocked.astype(bool)] = 0
    return grid


def _ensure_continuous_start(grid, m, s):
    """Allow a valid explored/navigable raw start cell if grid discretization
    made only that cell unsafe; no surrounding space is cleared."""
    a, b = rc(s, m.size, m.pixels_per_meter)
    if not (0 <= a < m.size and 0 <= b < m.size):
        return grid
    if grid[a, b]:
        return grid
    seen, obs, nav = src(m)
    if seen[a, b] and nav[a, b] and not obs[a, b]:
        grid[a, b] = 1
    return grid


def forward_clear(m, s, c, grid):
    """Continuous 0.25 m forward capsule-centreline check against latest map.

    The safe grid already contains the full circular robot-radius inflation.
    We check the full line segment and a dense interpolation so a diagonal or
    thin obstacle cannot be skipped by only testing the endpoint cell.
    """
    nxt = advance(s, 1, c)[:2]
    p = np.asarray(s[:2], float)
    if not segment(grid, p, nxt):
        return False
    free = np.ascontiguousarray(~m._map, dtype="B")
    if not segment(free, p, nxt):
        return False
    for k in range(1, 7):
        q = p + (nxt - p) * (k / 6.0)
        a, b = rc(q, grid.shape[0], m.pixels_per_meter)
        if not (0 <= a < grid.shape[0] and 0 <= b < grid.shape[1] and grid[a, b]):
            return False
    return True


class ResolverB2(ReachableGoalResolver):
    """ReachableGoalResolver with deterministic one-shot relaxed radius."""

    def frontier(self, m, s, f, grid, full, relaxed=False):
        c = self.config
        if relaxed:
            relaxed_radius = max(c.approach * APPROACH_RELAX_FACTOR,
                                 c.approach + 0.5)
            c = replace(c, approach=float(relaxed_radius))
        if not self.legacy:
            return (*targets(m, c, s, f, grid, full), f)
        # N3-A legacy branch is not used by B2, preserved for completeness.
        from .astar_lookahead import build_safe_grid, plan_path
        z = plan_path(s[:2], f, build_safe_grid(m))
        if not z.reachable:
            return None, None, "NO_PATH", f
        return (*targets(m, c, s, z.approach_xy, grid, False), z.approach_xy)


def local_horizon_resolution(m, c, s, f, grid):
    """Closest reachable safe cell in the robot's connected free component.

    Returns a small safe goal-cell set and the associated staged target point.
    It never clears unknown/obstacle cells and never crosses a disconnected
    component.  If the start is not in the known-free grid, INVALID_START is
    returned explicitly.
    """
    n = len(grid)
    ppm = m.pixels_per_meter
    a, b = rc(s, n, ppm)
    if not (0 <= a < n and 0 <= b < n) or not grid[a, b]:
        return None, None, "INVALID_START", f
    labels = label(grid)[0]
    comp = labels == labels[a, b]
    if not comp.any():
        return None, None, "NO_PATH", f
    u, v = idx(f, n, ppm)
    rows, cols = np.nonzero(comp)
    dist2 = (rows - u) ** 2 + (cols - v) ** 2
    k = int(np.argmin(dist2))
    row, col = int(rows[k]), int(cols[k])
    world = np.array([(row - n // 2) / ppm, (n // 2 - col) / ppm], float)
    tol = float(c.tolerance)
    w = max(1, int(math.ceil(tol * ppm)))
    r0, r1 = max(0, row - w), min(n, row + w + 1)
    c0, c1 = max(0, col - w), min(n, col + w + 1)
    rr, cc = np.mgrid[r0:r1, c0:c1]
    mask = np.zeros_like(grid)
    disk_ok = ((rr - row) ** 2 + (cc - col) ** 2 <= (tol * ppm) ** 2)
    mask[r0:r1, c0:c1] = (comp[r0:r1, c0:c1] & grid[r0:r1, c0:c1] & disk_ok)
    if not mask.any():
        mask[row, col] = 1
    return mask, tol, None, world


class DiscreteB2:
    explore_mode = True

    def __init__(self, c, full=True, legacy=False):
        self.resolver = ResolverB2(c, legacy)
        self.c = c
        self.full = full
        self.reset()

    def reset(self):
        self.surface_mask = None
        self.plan = None
        self.anchor = None
        self.next = 0
        self.calls = 0
        self.replans = 0
        self.bans = []
        self.events = []
        self.serial = 0
        self.gain = 0
        self.last = None
        self.collision = False
        self.motion_blocked = False
        self.actual_self_collision = False
        self.dynamic_blocks = []
        self.attempts = []
        self.unfreeze = 0
        self.area = 0
        self.grid = None
        self.omega = np.empty(0, int)
        self.observed = set()
        self.history = []
        self.t = 0
        self.start = 0
        self.status_override = None
        self.last_finish = None
        self.selected_frontier = None
        self.action_history = []
        self.fallback_count = 0
        self.explore_fallback_steps = 0
        self.collision_events = 0
        self.self_collision_events = 0
        self.last_collision_point = None
        self.last_plan_kind = None
        self.plan_kind = None
        self.relax_failed = []

    def begin(self, m, s, t, observed=(), surface=()):
        c = self.c
        self.t = int(t)
        self.attempts = []
        self.status_override = None
        if surface is not None and len(surface):
            if self.surface_mask is None or self.surface_mask.shape != (m.size, m.size):
                self.surface_mask = np.zeros((m.size, m.size), bool)
            idxs = np.asarray(surface, dtype=np.int64).reshape(-1)
            idxs = idxs[(idxs >= 0) & (idxs < m.size * m.size)]
            self.surface_mask.flat[idxs] = True
        self.grid = validmap(m, c, self.dynamic_blocks, self.surface_mask)
        _ensure_continuous_start(self.grid, m, s)
        self.collision = False
        self.motion_blocked = False
        self.actual_self_collision = False
        if self.last is not None:
            p = self.last["pose"]
            a = self.last["action"]
            heading = self.last["heading"]
            moved = float(np.linalg.norm(s[:2] - p[:2]))
            self.actual_self_collision = bool(a == 1 and moved < SELF_COLLISION_DISP_M)
            # Required feedback: < 0.10 m displacement is an unambiguous
            # self-collision.  With non-sliding Habitat kinematics, a step that
            # is also shorter than the nominal 0.25 m by > 1 cm is a grazing
            # collision; blocking it early prevents repeated partial hits.
            shortfall = (self.actual_self_collision if c.sliding else
                         moved < max(SELF_COLLISION_DISP_M,
                                     c.step - PARTIAL_COLLISION_SHORTFALL_M))
            self.motion_blocked = bool(a == 1 and shortfall)
            self.collision = self.motion_blocked
            if self.motion_blocked:
                # Keep the contact in front of the *current* post-collision
                # pose.  Using the pre-collision pose + nominal step can put
                # the block inside the robot after a grazing/partial collision
                # and isolate its start cell; anchoring at the current pose
                # avoids that while the full robot-radius block prevents
                # repeated collisions with an unmapped low obstacle.
                contact = s[:2] + c.step * np.array(
                    [math.cos(float(s[2])), math.sin(float(s[2]))], float)
                self.dynamic_blocks.append(contact.copy())
                self.last_collision_point = contact.tolist()
                self.collision_events += 1
                self.self_collision_events += int(self.actual_self_collision)
                self.events.append(dict(
                    t=self.t, event="self_collision_block",
                    xy=contact.tolist(), moved_m=moved,
                    actual_under_10cm=self.actual_self_collision,
                    reason="self_motion_feedback"))
                # Rebuild with the newly added internal contact obstacle.
                self.grid = validmap(m, c, self.dynamic_blocks, self.surface_mask)
                _ensure_continuous_start(self.grid, m, s)
            self.last = None
        # Keep only unexpired frontier blacklists.
        self.bans = [b for b in self.bans if b[0] > self.t]
        self.area = int(m.explored_area.sum())
        self.history.append((s.copy(), self.area))
        if len(self.history) > 40:
            self.history = self.history[-40:]
        self.observed.update(set(observed).intersection(self.omega))
        self.gain = float(np.sum(m.explored_area.flat[np.fromiter(self.observed, int)])
                          / m.pixels_per_meter ** 2) if self.observed else 0.0
        keep_rf = []
        for u, f, old in self.relax_failed:
            if self.t < u and np.array_equal(stamp(m, f), old):
                keep_rf.append((u, f, old))
        self.relax_failed = keep_rf
        keep = []
        for u, f, old, why in self.bans:
            diff = stamp(m, f) - old
            if self.t >= u or diff[0] >= 100 or abs(diff[1]) >= 30:
                self.unfreeze += 1
                self.events.append(dict(t=self.t, event="unfreeze",
                                        reason="expiry" if self.t >= u else "local_change",
                                        xy=f.tolist()))
            else:
                keep.append((u, f, old, why))
        self.bans = keep

    def allowed(self, pts):
        return np.array([
            p for p in pts
            if not any(np.linalg.norm(p - b[1]) < 0.5 for b in self.bans)
        ]).reshape(-1, 2)

    def finish(self, m, f, reason):
        self.last_finish = reason
        self.events.append(dict(event="release", t=self.t, xy=f.tolist(),
                                reason=reason, local=stamp(m, f).tolist()))
        if self.full:
            cooldown = (1 if reason == "productive" else
                        15 if reason == "arrived" else self.c.cooldown)
            self.bans.append((self.t + cooldown, f.copy(), stamp(m, f), reason))
        self.plan = None
        self.anchor = None
        self.next = 0
        self.plan_kind = None

    def unfreeze_shortest(self, frontiers, t):
        """Unfreeze the candidate with the shortest remaining cooldown.

        Preference is given to bans corresponding to currently offered
        frontiers; ties break deterministically by insertion order.
        """
        if not self.bans:
            return None
        pts = np.asarray(frontiers, float).reshape(-1, 2) if len(frontiers) else np.zeros((0, 2))
        candidates = []
        for i, (u, f, old, why) in enumerate(self.bans):
            blocked_relax = any(
                t < ru and np.linalg.norm(f - rf) < 0.5
                for ru, rf, _ in self.relax_failed)
            if blocked_relax:
                continue
            if len(pts) == 0 or float(np.min(np.linalg.norm(pts - f, axis=1))) <= 0.5:
                candidates.append(i)
        if not candidates:
            return None
        i = min(candidates, key=lambda k: (self.bans[k][0] - t, k))
        u, f, old, why = self.bans.pop(i)
        self.unfreeze += 1
        self.events.append(dict(t=int(t), event="unfreeze",
                                reason="shortest_cooldown", xy=f.tolist(),
                                previous_reason=why))
        if len(pts):
            d = np.linalg.norm(pts - f, axis=1)
            k = int(np.argmin(d))
            if d[k] <= 0.5:
                return pts[k].copy()
        return f.copy()

    def _plan(self, m, s, f, relaxed=False):
        resolution = self.resolver.frontier(
            m, s, f, self.grid, self.full, relaxed=relaxed)
        result = base_plan(m, self.c, s, f, self.full, self.grid, resolution)
        self.calls += 1
        self.plan_kind = "frontier"
        return result

    def command(self, m, s, f, frozen=False, relaxed=False):
        c = self.c
        f = np.asarray(f, float)
        s = np.asarray(s, float)
        self.last_finish = None
        fresh = self.anchor is None or np.linalg.norm(f - self.anchor) > c.drift
        reason = "new_goal" if fresh else None
        if fresh:
            self.anchor = f.copy()
            self.omega = support(m, f)
            self.gain = 0
            self.observed.clear()
            self.serial += 1
            self.start = self.t
        elif self.full and not frozen and self.gain >= c.progress_area and np.linalg.norm(f - self.anchor) >= 0.25:
            self.attempts.append(dict(reason="productive", xy=f.tolist(), gain=self.gain))
            self.finish(m, f, "productive")
            return None
        elif not self.full:
            reason = "raw_refresh"
        elif self.motion_blocked:
            reason = "collision"
        elif self.plan is None:
            reason = "resume"
        else:
            expected = self.plan["predicted"][self.next]
            tail = self.plan["predicted"][self.next:]
            if np.linalg.norm(s[:2] - expected[:2]) > c.miss or abs(wrap(s[2] - expected[2])) > 0.04:
                reason = "deviation"
            elif self.plan_kind == "local_horizon":
                # Staged Explore local-horizon goal: the plan endpoint is the
                # closest reachable safe cell, not the raw frontier itself, so
                # frontier shift / line-of-sight checks do not apply.
                if self.next == len(self.plan["actions"]):
                    self.attempts.append(dict(reason="arrived", xy=f.tolist()))
                    self.finish(m, f, "arrived")
                    return None
                if not all(segment(self.grid, p, q) for p, q in
                           zip([s] + tail[1:], tail[1:])):
                    reason = "blocked"
            elif np.linalg.norm(np.array(tail[-1][:2]) - f) > self.plan["tolerance"] + c.drift:
                reason = "shift"
            elif not segment(np.ascontiguousarray(~m._map), tail[-1], f):
                reason = "lost_los"
            elif not all(segment(self.grid, p, q) for p, q in zip([s] + tail[1:], tail[1:])):
                reason = "blocked"
            elif self.next == len(self.plan["actions"]):
                self.attempts.append(dict(reason="arrived", xy=f.tolist()))
                self.finish(m, f, "arrived")
                return None
        if self.full and self.t - self.start >= 14 and len(self.history) >= 15:
            w = self.history[-15:]
            if max(np.linalg.norm(p[:2] - s[:2]) for p, n in w) < 0.10 and self.area - w[0][1] < 20:
                self.attempts.append(dict(reason="stall", xy=f.tolist()))
                self.finish(m, f, "stall")
                return None
        if reason:
            result = self._plan(m, s, f, relaxed=relaxed)
            self.replans += int(not fresh)
            self.plan = result
            self.next = 0
            self.attempts.append(dict(reason=reason, xy=f.tolist(), plan=result))
            if not result["actions"]:
                self.finish(m, f, result["failure_reason"] or "arrived")
                return None
        l = self.next
        self.next += 1
        act = int(self.plan["actions"][l])
        tail = self.plan["predicted"][l:]
        if act == 1 and not forward_clear(m, s, c, self.grid):
            # Fresh-map, continuous-pose pre-execution safety recheck failed:
            # replan once; never blindly execute the colliding forward.
            self.replans += 1
            res = self._plan(m, s, f, relaxed=relaxed)
            self.plan = res
            self.next = 0
            self.attempts.append(dict(reason="forward_blocked", xy=f.tolist(), plan=res))
            if not res["actions"]:
                self.finish(m, f, res["failure_reason"] or "blocked")
                return None
            act = int(res["actions"][0])
            if act == 1 and not forward_clear(m, s, c, self.grid):
                self.finish(m, f, "forward_blocked")
                return None
            self.next = 1
            tail = res["predicted"][0:]
        self.last = dict(pose=s.copy(), action=act, heading=float(s[2]),
                         contact=np.r_[advance(s, act, c)[:2], 0.0])
        self.action_history.append(act)
        if len(self.action_history) > 10:
            self.action_history = self.action_history[-10:]
        self.status_override = "planned"
        self.last_plan_kind = (self.plan_kind
                               if self.plan_kind in ("frontier", "local_horizon")
                               else "frontier")
        return act

    def local_horizon_command(self, m, s, t, target):
        """Staged Explore fallback: move to the closest reachable safe cell in
        the robot component toward an offered (possibly cooling) frontier.
        Uses the same discrete planner; never emits STOP and never edits the
        upstream ObstacleMap or Frontier map.
        """
        c = self.c
        target = np.asarray(target, float).reshape(2)
        s = np.asarray(s, float)
        self.selected_frontier = target.copy()
        fresh = (self.anchor is None or
                 float(np.linalg.norm(target - self.anchor)) > c.drift or
                 self.plan_kind != "local_horizon")
        if fresh:
            self.anchor = target.copy()
            self.omega = support(m, target)
            self.gain = 0
            self.observed.clear()
            self.serial += 1
            self.start = self.t
        else:
            if (self.full and self.gain >= c.progress_area and
                    float(np.linalg.norm(target - self.anchor)) >= 0.25):
                self.attempts.append(dict(reason="productive",
                                          xy=target.tolist(), gain=self.gain))
                self.finish(m, target, "productive")
                return None
        need_replan = (
            self.plan is None or self.next >= len(self.plan["actions"]) or
            self.motion_blocked or fresh)
        if not need_replan:
            expected = self.plan["predicted"][self.next]
            tail = self.plan["predicted"][self.next:]
            if (float(np.linalg.norm(s[:2] - expected[:2])) > c.miss or
                    abs(wrap(s[2] - expected[2])) > 0.04 or
                    not all(segment(self.grid, p, q) for p, q in
                            zip([s] + tail[1:], tail[1:]))):
                need_replan = True
        if need_replan:
            lh = local_horizon_resolution(m, c, s, target, self.grid)
            if lh[2] is not None:
                self.attempts.append(dict(reason="explore_local_horizon",
                                          xy=target.tolist(),
                                          kind="local_horizon",
                                          failure=lh[2]))
                return None
            res = base_plan(m, c, s, target, True, self.grid, lh)
            self.calls += 1
            self.replans += int(not fresh)
            self.attempts.append(dict(reason="explore_local_horizon",
                                      xy=target.tolist(), kind="local_horizon",
                                      plan=res))
            if not res["actions"]:
                self.finish(m, target, res["failure_reason"] or "arrived")
                return None
            self.plan = res
            self.next = 0
            self.plan_kind = "local_horizon"
        l = self.next
        self.next += 1
        act = int(self.plan["actions"][l])
        if act == 1 and not forward_clear(m, s, c, self.grid):
            self.replans += 1
            lh = local_horizon_resolution(m, c, s, target, self.grid)
            if lh[2] is not None:
                self.finish(m, target, lh[2])
                return None
            res = base_plan(m, c, s, target, True, self.grid, lh)
            self.calls += 1
            self.plan = res
            self.next = 0
            self.attempts.append(dict(reason="forward_blocked",
                                      xy=target.tolist(),
                                      kind="local_horizon", plan=res))
            if not res["actions"]:
                self.finish(m, target, res["failure_reason"] or "blocked")
                return None
            act = int(res["actions"][0])
            if act == 1 and not forward_clear(m, s, c, self.grid):
                self.finish(m, target, "forward_blocked")
                return None
            self.next = 1
        self.last = dict(pose=s.copy(), action=act, heading=float(s[2]),
                         contact=np.r_[advance(s, act, c)[:2], 0.0])
        self.action_history.append(act)
        if len(self.action_history) > 10:
            self.action_history = self.action_history[-10:]
        self.status_override = "explore_local_horizon"
        self.last_plan_kind = "local_horizon"
        return act

    def explore_action(self, m, s, t, frontiers, rank_fn, observed=(), surface=()):
        """Select one non-STOP Explore action.

        Failed / completed frontiers are handled by the existing blacklist
        path, then the shortest remaining cooldown is unfrozen with one
        relaxed-radius retry, and finally a geometry-only safe action is used.
        """
        s = np.asarray(s, float)
        self.begin(m, s, t, observed, surface)
        pts = np.asarray(frontiers, float).reshape(-1, 2)
        if len(pts) == 1 and np.allclose(pts[0], [0.0, 0.0]):
            pts = np.zeros((0, 2))
        self.selected_frontier = None
        if (self.plan_kind == "local_horizon" and self.plan is not None and
                self.anchor is not None and
                (len(pts) == 0 or
                 float(np.min(np.linalg.norm(pts - self.anchor, axis=1))) <= 0.5)):
            act = self.command(m, s, self.anchor, frozen=False)
            if act:
                self.selected_frontier = self.anchor.copy()
                return int(act), self.anchor.copy()
        if len(pts):
            options = self.allowed(pts)
            while len(options):
                f = np.asarray(rank_fn(options), float).reshape(2)
                act = self.command(m, s, f, frozen=len(options) == 1, relaxed=False)
                if act:
                    self.selected_frontier = f.copy()
                    return int(act), f.copy()
                options = options[np.linalg.norm(options - f, axis=1) > 0.5]
            # All candidates are unavailable/failed.  Unfreeze shortest
            # remaining cooldown and retry exactly once with relaxed approach.
            f_unfreeze = self.unfreeze_shortest(pts, t)
            if f_unfreeze is not None:
                act = self.command(m, s, f_unfreeze, frozen=False, relaxed=True)
                if act:
                    self.selected_frontier = f_unfreeze.copy()
                    return int(act), f_unfreeze.copy()
                self.relax_failed.append((
                    self.t + self.c.cooldown, f_unfreeze.copy(),
                    stamp(m, f_unfreeze)))
        # All offered frontiers failed direct/relaxed approach.  Move toward
        # an offered frontier through its closest reachable safe component cell
        # (Local Horizon staging goal) instead of terminating or spinning.
        if len(pts):
            order = np.argsort(np.linalg.norm(pts - s[:2], axis=1))
            tried = []
            for j in order:
                target = pts[j]
                if any(float(np.linalg.norm(target - q)) <= 0.5 for q in tried):
                    continue
                tried.append(target)
                act = self.local_horizon_command(m, s, t, target)
                if act:
                    return int(act), target.copy()
                if len(tried) >= 3:
                    break
        act = self.safe_fallback(m, s, t)
        return int(act), None

    def safe_fallback(self, m, s, t, frontiers=None):
        """Geometry-only, non-STOP fallback toward the most open safe heading."""
        c = self.c
        grid = self.grid if self.grid is not None else validmap(m, c, self.dynamic_blocks, self.surface_mask)
        best = (-1, 99)
        for j in range(12):
            h = wrap(float(s[2]) + j * math.radians(c.angle))
            q = np.array([s[0], s[1], h], float)
            score = 0
            for _ in range(8):
                if forward_clear(m, q, c, grid):
                    score += 1
                    q = advance(q, 1, c)
                else:
                    break
            if score > best[0] or (score == best[0] and j < best[1]):
                best = (score, j)
        j = best[1]
        if forward_clear(m, np.asarray(s, float), c, grid):
            want = 1
        elif 0 < j <= 6:
            want = 2
        else:
            want = 3
        hist = self.action_history[-2:]
        def makes_alternation(a):
            return (len(hist) == 2 and hist[0] != hist[1] and
                    hist[1] in (2, 3) and a == hist[0])
        if want in (2, 3) and makes_alternation(want):
            want = hist[1] if hist[1] in (2, 3) else want
        if want == 1 and not forward_clear(m, np.asarray(s, float), c, grid):
            want = 3 if hist and hist[-1] == 2 else 2
            if makes_alternation(want):
                want = hist[1] if hist[1] in (2, 3) else want
        act = int(want)
        self.plan = None
        self.anchor = None
        self.plan_kind = "fallback"
        self.status_override = ("explore_fallback_forward" if act == 1
                                else "explore_fallback_turn")
        self.fallback_count += 1
        self.explore_fallback_steps += 1
        self.last_finish = self.status_override
        self.last = dict(pose=np.asarray(s, float).copy(), action=act,
                         heading=float(s[2]),
                         contact=np.r_[advance(np.asarray(s, float), act, c)[:2], 0.0])
        self.action_history.append(act)
        if len(self.action_history) > 10:
            self.action_history = self.action_history[-10:]
        self.last_plan_kind = "fallback"
        return act

    def telemetry(self, f, act):
        ok = self.plan is not None and act > 0
        k = self.next - 1 if ok else 0
        seq = self.plan["actions"][k:] if ok else []
        tail = self.plan["predicted"][k:] if ok else []
        status = self.status_override
        if status is None:
            status = "planned" if ok else "no_executable_candidate"
        # Explore Local Horizon staging is a recovery/subgoal toward an
        # offered frontier, not a direct frontier-pursuit goal.  Keep it in a
        # separate field so Frontier Reach segments only measure direct
        # frontier attempts (matching the local-horizon_subgoal audit rule).
        explore_local = bool(self.explore_mode and
                             self.last_plan_kind == "local_horizon" and
                             f is not None)
        raw_for_tele = None if explore_local else f
        local_for_tele = f if explore_local else None
        return dict(
            backend="discrete_b2",
            raw_goal_xy=None if raw_for_tele is None else list(map(float, raw_for_tele)),
            local_horizon_goal_xy=(None if local_for_tele is None
                                   else list(map(float, local_for_tele))),
            approach_xy=tail[-1][:2] if ok else None,
            approach_kind=("local_horizon_subgoal"
                           if self.last_plan_kind == "local_horizon" else None),
            action=int(act),
            status=status,
            path_xy=[x[:2] for x in tail],
            future=tail,
            sequence=seq,
            progress_m=(self.plan["actions"][:k].count(1) * self.c.step if ok else None),
            plan_count=self.calls,
            replan_count=self.replans,
            blacklist_count=len(self.events),
            unfreeze=self.unfreeze,
            attempts=self.attempts,
            legacy_fallback=False,
            observed_m2=self.gain,
            serial=self.serial,
            remaining_actions=len(seq),
            fallback_action=bool(self.status_override and self.status_override.startswith("explore_fallback")),
            explore_fallback_steps=self.explore_fallback_steps,
            collision_points=len(self.dynamic_blocks),
            motion_blocked=bool(self.motion_blocked),
            actual_self_collision=bool(self.actual_self_collision),
            plan_kind=self.last_plan_kind,
            local_horizon=bool(self.last_plan_kind == "local_horizon"),
        )


class ObjectApproachB2(DiscreteB2):
    """Navigate-mode goal resolver + Local Horizon Approach (never STOP on failure)."""

    explore_mode = False

    def __init__(self, c, full=True, legacy=False):
        self.goal_radius = 0.9
        super().__init__(c, full=True, legacy=False)

    def reset(self):
        super().reset()
        self.plan_kind = None
        self.local_goal = None
        self.local_horizon_steps = 0
        self.suppressed = []
        self.nav_anchor = None
        self.nav_best = None
        self.nav_last_improve = 0
        self.abandoned_count = 0
        self.last_local_horizon = False

    def is_target_suppressed(self, f, t):
        f = np.asarray(f, float).reshape(2)
        self.suppressed = [z for z in self.suppressed if z[0] > int(t)]
        return any(float(np.linalg.norm(f - z[1])) <= 0.5 for z in self.suppressed)

    def suppress_target(self, f, t, cooldown=TARGET_COOLDOWN):
        self.suppressed = [z for z in self.suppressed
                           if float(np.linalg.norm(np.asarray(f, float) - z[1])) > 0.5]
        self.suppressed.append((int(t) + int(cooldown),
                                np.asarray(f, float).reshape(2).copy()))
        self.events.append(dict(t=int(t), event="target_cooldown",
                                xy=np.asarray(f, float).tolist(),
                                cooldown=int(cooldown)))

    def _object_plan(self, m, s, f, cloud, radius):
        return self.resolver.object(m, s, f, self.grid, cloud, radius)

    def _replan_navigate(self, m, s, f, cloud, radius, reason, relaxed=False):
        self.calls += 1
        self.replans += int(self.calls > 1)
        obj_res = self._object_plan(m, s, f, cloud, radius)
        kind = "object_approach"
        resolution = obj_res
        obj_failure = obj_res[2]
        if obj_res[2] is not None:
            lh = local_horizon_resolution(m, self.c, s, f, self.grid)
            if lh[2] is not None:
                self.attempts.append(dict(
                    reason=reason, xy=f.tolist(), kind="local_horizon",
                    failure=lh[2], object_failure=obj_failure))
                return False, kind, lh[2]
            kind = "local_horizon"
            resolution = lh
        plan = base_plan(m, self.c, s, f, True, self.grid, resolution)
        if not plan["actions"] and kind == "object_approach":
            lh = local_horizon_resolution(m, self.c, s, f, self.grid)
            if lh[2] is None:
                kind = "local_horizon"
                resolution = lh
                plan = base_plan(m, self.c, s, f, True, self.grid, resolution)
        self.attempts.append(dict(
            reason=reason, xy=f.tolist(), plan=plan, kind=kind,
            approach_error=obj_failure if kind == "local_horizon" else None))
        if plan["actions"]:
            self.plan = plan
            self.next = 0
            self.plan_kind = kind
            self.last_plan_kind = kind
            self.local_goal = (np.asarray(resolution[3], float).copy()
                               if kind == "local_horizon" else None)
            return True, kind, None
        failure = plan.get("failure_reason") or obj_failure or (
            "NO_VISIBLE_APPROACH" if kind == "object_approach" else "NO_PATH")
        return False, kind, failure

    def abandon_target(self, m, s, f, t, reason):
        self.suppress_target(f, t)
        self.abandoned_count += 1
        self.plan = None
        self.anchor = None
        self.plan_kind = None
        self.local_goal = None
        self.nav_anchor = None
        self.nav_best = None
        self.last_local_horizon = False
        self.events.append(dict(t=int(t), event="abandon_target",
                                xy=np.asarray(f, float).tolist(), reason=reason))
        act = self.safe_fallback(m, s, t)
        self.status_override = "target_abandoned_explore"
        self.last_plan_kind = "abandon"
        return int(act), self.status_override

    def _will_alternate(self, action):
        hist = self.action_history[-2:]
        return (len(hist) == 2 and hist[0] != hist[1] and
                hist[1] in (2, 3) and action == hist[0])

    def navigate(self, m, s, f, cloud, radius, t, surface=()):
        self.goal_radius = float(radius)
        s = np.asarray(s, float)
        f = np.asarray(f, float)
        self.begin(m, s, int(t), (), surface)
        self.last_local_horizon = False
        d0 = float(np.linalg.norm(s[:2] - f))
        if self.nav_anchor is None or float(np.linalg.norm(f - self.nav_anchor)) > 0.10:
            self.nav_anchor = f.copy()
            self.nav_best = d0
            self.nav_last_improve = int(t)
        elif self.nav_best is None or d0 < self.nav_best - LOCAL_STALL_IMPROVEMENT_M:
            self.nav_best = min(d0, self.nav_best if self.nav_best is not None else d0)
            self.nav_last_improve = int(t)

        # STOP is legal only in Navigate, within the frozen stop radius, and
        # only when the target is geometrically confirmed by a currently valid
        # visible/reachable approach set.  Otherwise never STOP.
        if d0 < radius:
            conf = self._object_plan(m, s, f, cloud, radius)
            if conf[2] is None:
                self.plan = None
                self.next = 0
                self.status_override = "mission_stop"
                self.last_plan_kind = "object_approach"
                return 0, "mission_stop"
            # Target inside radius but not confirmed: fall through to Local
            # Horizon / stall handling; NEVER emit STOP here.
            reason = "target_unconfirmed"
        else:
            reason = None
            if self.plan is None or self.next >= len(self.plan["actions"]):
                reason = ("local_arrived" if self.plan_kind == "local_horizon"
                          else "new_object")
            elif self.motion_blocked:
                reason = "collision"
            else:
                tail = self.plan["predicted"][self.next:]
                if np.linalg.norm(s[:2] - tail[0][:2]) > self.c.miss:
                    reason = "deviation"
                elif self.anchor is not None and float(np.linalg.norm(self.anchor - f)) > 0.10:
                    reason = "object_shift"
                elif self.plan_kind == "object_approach":
                    if float(np.linalg.norm(np.asarray(tail[-1][:2]) - f)) >= radius:
                        reason = "object_shift"
                    elif not all(segment(self.grid, x, y) for x, y in
                                 zip([s] + tail[1:], tail[1:])):
                        reason = "blocked"
                elif self.plan_kind == "local_horizon":
                    if not all(segment(self.grid, x, y) for x, y in
                               zip([s] + tail[1:], tail[1:])):
                        reason = "blocked"

        if reason:
            ok, kind, failure = self._replan_navigate(
                m, s, f, cloud, radius, reason)
            self.anchor = f.copy()
            if not ok:
                if int(t) - self.nav_last_improve >= LOCAL_STALL_STEPS:
                    return self.abandon_target(m, s, f, t, failure)
                act = self.safe_fallback(m, s, t)
                self.status_override = "navigate_wait_turn"
                self.last_plan_kind = "wait"
                self.last_local_horizon = True
                return int(act), self.status_override
            self.plan_kind = kind
            self.last_local_horizon = bool(kind == "local_horizon")

        if self.plan_kind == "local_horizon":
            if int(t) - self.nav_last_improve >= LOCAL_STALL_STEPS:
                return self.abandon_target(m, s, f, t, "local_horizon_stall")
            self.local_horizon_steps += 1

        act = int(self.plan["actions"][self.next])
        if act == 1 and not forward_clear(m, s, self.c, self.grid):
            ok, kind, failure = self._replan_navigate(
                m, s, f, cloud, radius, "forward_blocked")
            self.anchor = f.copy()
            if not ok:
                if int(t) - self.nav_last_improve >= LOCAL_STALL_STEPS:
                    return self.abandon_target(m, s, f, t, failure)
                act = self.safe_fallback(m, s, t)
                self.status_override = "navigate_forward_blocked_turn"
                self.last_plan_kind = "wait"
                return int(act), self.status_override
            self.plan_kind = kind
            act = int(self.plan["actions"][0])
            if act == 1 and not forward_clear(m, s, self.c, self.grid):
                if int(t) - self.nav_last_improve >= LOCAL_STALL_STEPS:
                    return self.abandon_target(m, s, f, t, "forward_blocked")
                act = self.safe_fallback(m, s, t)
                self.status_override = "navigate_forward_blocked_turn"
                self.last_plan_kind = "wait"
                return int(act), self.status_override
            self.next = 1
        else:
            self.next += 1
        self.last = dict(pose=s.copy(), action=act, heading=float(s[2]),
                         contact=np.r_[advance(s, act, self.c)[:2], 0.0])
        self.action_history.append(act)
        if len(self.action_history) > 10:
            self.action_history = self.action_history[-10:]
        if self.plan_kind == "local_horizon":
            self.status_override = "local_horizon_approach"
            self.last_local_horizon = True
        else:
            self.status_override = "object_approach"
            self.last_local_horizon = False
        self.last_plan_kind = self.plan_kind
        return act, self.status_override

    def telemetry(self, f, act):
        t = super().telemetry(f, act)
        t.update(
            backend="discrete_b2_navigate",
            local_horizon=bool(self.last_local_horizon or self.last_plan_kind == "local_horizon"),
            local_horizon_steps=self.local_horizon_steps,
            abandoned_targets=self.abandoned_count,
            suppressed_targets=[z[1].tolist() for z in self.suppressed],
            stop_kind=("mission_stop" if self.status_override == "mission_stop"
                       else ("target_abandoned_explore"
                             if self.status_override == "target_abandoned_explore" else None)),
        )
        return t
