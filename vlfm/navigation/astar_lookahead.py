"""2D A* + discrete lookahead navigation backend (default off).

This module is intentionally independent from the V2.2-B LiDAR code.  The only
online map it reads is the existing RGB-D ``ObstacleMap`` (``_map``,
``explored_area``, ``_navigable_map``).  No ground truth, no LiDAR BEV, and no
3D (x, y, theta) search are used.

Grid convention follows ``ObstacleMap``/``BaseMap``:
  * ``safe_grid.safe[i, j]`` is a known-free cell;
  * axis 0 ``i`` = round(x * ppm) + origin;
  * axis 1 ``j`` = origin - round(y * ppm);
  * cell (i, j) -> world ((i - origin) / ppm, (origin - j) / ppm).

Unknown cells are never safe.  The known-free mask is intersected with the
existing radius-inflated navigable map and obstacles are inflated with a
circular disk of ``ceil(agent_radius * ppm)`` cells.
"""
from collections import Counter, deque
from dataclasses import asdict, dataclass, field
import heapq
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.ndimage import label as nd_label

STOP = 0
MOVE_FORWARD = 1
TURN_LEFT = 2
TURN_RIGHT = 3
ACTION_NAMES = {STOP: "STOP", MOVE_FORWARD: "MOVE_FORWARD",
                TURN_LEFT: "TURN_LEFT", TURN_RIGHT: "TURN_RIGHT"}


@dataclass(frozen=True)
class AStarLookaheadConfig:
    """Fixed, physically interpretable defaults (no outcome tuning)."""
    forward_step: float = 0.25
    turn_angle_deg: float = 30.0
    robot_radius_m: float = 0.18
    lookahead_m: float = 0.80
    turn_threshold_deg: float = 20.0  # > turn_step/2 (15 deg)
    snap_start_cells: int = 2
    approach_radius_m: float = 1.0
    approach_max_radius_m: float = 1.0
    goal_switch_threshold_m: float = 0.5
    arrival_tolerance_m: float = 0.40
    replan_deviation_m: float = 0.75
    oscillation_window_steps: int = 20
    min_window_actions: int = 8
    min_arc_progress_m: float = 0.15
    min_net_displacement_m: float = 0.10
    max_turn_alternations: int = 3
    max_stall_replans: int = 1
    blacklist_cooldown_steps: int = 50
    arrival_cooldown_steps: int = 15
    blacklist_radius_m: float = 0.50
    line_sample_cells: float = 0.25
    max_astar_expansions: int = 1_000_000

    def __post_init__(self) -> None:
        if self.forward_step <= 0 or self.turn_angle_deg <= 0:
            raise ValueError("step/turn angle must be positive")
        if not 0 < self.turn_threshold_deg < self.turn_angle_deg:
            raise ValueError("turn_threshold_deg must lie between 0 and turn angle")
        if self.lookahead_m <= 0 or self.robot_radius_m < 0:
            raise ValueError("invalid geometry")
        if self.approach_radius_m <= 0 or self.arrival_tolerance_m <= 0:
            raise ValueError("invalid approach/arrival radius")
        if self.approach_max_radius_m < self.approach_radius_m:
            raise ValueError("approach_max_radius_m must be >= approach_radius_m")
        if self.max_stall_replans < 0 or self.oscillation_window_steps < 2:
            raise ValueError("invalid stall configuration")
        if self.turn_threshold_deg <= self.turn_angle_deg / 2.0 + 1e-9:
            # Hysteresis must exceed half a discrete turn step to avoid L/R limit cycles.
            raise ValueError("turn threshold must exceed half the discrete turn step")

    @property
    def turn_threshold_rad(self) -> float:
        return math.radians(self.turn_threshold_deg)

    @property
    def turn_angle_rad(self) -> float:
        return math.radians(self.turn_angle_deg)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SafeGrid:
    safe: np.ndarray
    ppm: float
    origin: int
    size: int
    agent_radius_m: float

    def __post_init__(self) -> None:
        self.safe = np.asarray(self.safe, dtype=bool)
        if self.safe.ndim != 2 or self.safe.shape[0] != self.safe.shape[1]:
            raise ValueError("safe grid must be square")
        if self.size != self.safe.shape[0]:
            self.size = int(self.safe.shape[0])

    def xy_to_cell(self, xy: Sequence[float]) -> Tuple[int, int]:
        x, y = float(xy[0]), float(xy[1])
        return (int(round(x * self.ppm + self.origin)),
                int(round(self.origin - y * self.ppm)))

    def cell_to_xy(self, cell: Tuple[int, int]) -> np.ndarray:
        i, j = int(cell[0]), int(cell[1])
        return np.array([(i - self.origin) / self.ppm,
                         (self.origin - j) / self.ppm], dtype=float)

    def in_bounds(self, i: int, j: int) -> bool:
        return 0 <= i < self.size and 0 <= j < self.size

    def is_safe_cell(self, i: int, j: int) -> bool:
        return self.in_bounds(i, j) and bool(self.safe[int(i), int(j)])

    def is_safe_xy(self, xy: Sequence[float]) -> bool:
        i, j = self.xy_to_cell(xy)
        return self.is_safe_cell(i, j)

    def snap_start_cell(self, xy: Sequence[float],
                        max_cells: int) -> Tuple[Optional[Tuple[int, int]], bool]:
        """Return a safe cell within max_cells of xy; exact cell first."""
        ci, cj = self.xy_to_cell(xy)
        if self.is_safe_cell(ci, cj):
            return (ci, cj), False
        best = None
        best_key = None
        max_cells = max(0, int(max_cells))
        for di in range(-max_cells, max_cells + 1):
            for dj in range(-max_cells, max_cells + 1):
                if di == 0 and dj == 0:
                    continue
                i, j = ci + di, cj + dj
                if not self.is_safe_cell(i, j):
                    continue
                key = (di * di + dj * dj, abs(di), abs(dj), di, dj)
                if best_key is None or key < best_key:
                    best_key = key
                    best = (i, j)
        return best, True


def _circular_kernel(radius_cells: int) -> np.ndarray:
    r = max(1, int(radius_cells))
    a, b = np.mgrid[-r:r + 1, -r:r + 1]
    return ((a * a + b * b) <= r * r).astype(np.uint8)


def build_safe_grid_from_arrays(
    occupied: np.ndarray,
    explored: np.ndarray,
    ppm: float = 20.0,
    origin: Optional[int] = None,
    agent_radius_m: Optional[float] = None,
    navigable: Optional[np.ndarray] = None,
    config: Optional[AStarLookaheadConfig] = None,
) -> SafeGrid:
    """Build known-free, radius-inflated safe grid from RGB-D map arrays."""
    occupied = np.asarray(occupied, dtype=bool)
    explored = np.asarray(explored, dtype=bool)
    if occupied.shape != explored.shape or occupied.ndim != 2:
        raise ValueError("occupied/explored arrays must be same square shape")
    size = int(occupied.shape[0])
    origin = int(size // 2 if origin is None else origin)
    radius = (config.robot_radius_m if config is not None else 0.18)
    if agent_radius_m is not None:
        radius = float(agent_radius_m)
    # Unknown cells (explored=False) are never safe.  The existing
    # _navigable_map already encodes the map's square radius inflation; the
    # circular disk below enforces the same robot radius conservatively.
    safe = explored & ~occupied
    if navigable is not None:
        navigable = np.asarray(navigable, dtype=bool)
        if navigable.shape == safe.shape:
            safe &= navigable
    r_cells = int(math.ceil(max(0.0, radius) * float(ppm))) if radius > 0 else 0
    if r_cells > 0:
        inflated = cv2.dilate(occupied.astype(np.uint8), _circular_kernel(r_cells),
                              iterations=1).astype(bool)
        safe &= ~inflated
    return SafeGrid(safe=safe, ppm=float(ppm), origin=origin, size=size,
                    agent_radius_m=float(radius))


def build_safe_grid(obstacle_map: Any,
                    config: Optional[AStarLookaheadConfig] = None,
                    agent_radius_m: Optional[float] = None) -> SafeGrid:
    """Extract known free space from the existing RGB-D ObstacleMap."""
    occupied = getattr(obstacle_map, "_map")
    explored = getattr(obstacle_map, "explored_area")
    ppm = float(getattr(obstacle_map, "pixels_per_meter", 20.0))
    origin_arr = getattr(obstacle_map, "_episode_pixel_origin", None)
    origin = (int(np.ravel(origin_arr)[0]) if origin_arr is not None
              else occupied.shape[0] // 2)
    navigable = getattr(obstacle_map, "_navigable_map", None)
    radius = (config.robot_radius_m if config is not None else None)
    if agent_radius_m is not None:
        radius = float(agent_radius_m)
    return build_safe_grid_from_arrays(
        occupied=occupied, explored=explored, ppm=ppm, origin=origin,
        agent_radius_m=radius, navigable=navigable, config=config)


def _xy_to_continuous(xy: Sequence[float], grid: SafeGrid) -> Tuple[float, float]:
    return (float(xy[0]) * grid.ppm + grid.origin,
            grid.origin - float(xy[1]) * grid.ppm)


def segment_clear_xy(p0: Sequence[float], p1: Sequence[float], grid: SafeGrid,
                     sample_step_cells: Optional[float] = None) -> bool:
    """Line-of-sight collision check against safe_grid.

    Checks sampled cells and forbids diagonal corner cutting: if consecutive
    samples change both grid indices, both shared orthogonal cells must be safe.
    """
    if sample_step_cells is None:
        sample_step_cells = AStarLookaheadConfig().line_sample_cells
    u0, v0 = _xy_to_continuous(p0, grid)
    u1, v1 = _xy_to_continuous(p1, grid)
    distance = max(abs(u1 - u0), abs(v1 - v0))
    n = max(2, int(math.ceil(distance / max(float(sample_step_cells), 1e-3))) + 1)
    prev = None
    for k in range(n + 1):
        t = k / float(n)
        u = u0 + t * (u1 - u0)
        v = v0 + t * (v1 - v0)
        cell = (int(round(u)), int(round(v)))
        if not grid.is_safe_cell(*cell):
            return False
        if prev is not None and cell != prev:
            di = cell[0] - prev[0]
            dj = cell[1] - prev[1]
            if di != 0 and dj != 0:
                if not (grid.is_safe_cell(prev[0] + di, prev[1]) and
                        grid.is_safe_cell(prev[0], prev[1] + dj)):
                    return False
        prev = cell
    return True


_NEIGHBORS = [
    (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
    (1, 1, math.sqrt(2.0)), (1, -1, math.sqrt(2.0)),
    (-1, 1, math.sqrt(2.0)), (-1, -1, math.sqrt(2.0)),
]


def _octile(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])
    return max(dx, dy) + (math.sqrt(2.0) - 1.0) * min(dx, dy)


def astar_grid_path(grid: SafeGrid, start: Tuple[int, int],
                    goal: Tuple[int, int],
                    max_expansions: int = 1_000_000) -> Optional[List[Tuple[int, int]]]:
    """8-neighbour A* with mandatory orthogonal clearance for diagonal moves."""
    start = (int(start[0]), int(start[1]))
    goal = (int(goal[0]), int(goal[1]))
    if not grid.is_safe_cell(*start) or not grid.is_safe_cell(*goal):
        return None
    if start == goal:
        return [start]
    safe = grid.safe
    heap: List[Tuple[float, float, int, Tuple[int, int]]] = []
    counter = 0
    g_score: Dict[Tuple[int, int], float] = {start: 0.0}
    parent: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {start: None}
    heapq.heappush(heap, (_octile(start, goal), 0.0, counter, start))
    closed = set()
    expansions = 0
    while heap:
        _, _, _, node = heapq.heappop(heap)
        if node in closed:
            continue
        closed.add(node)
        expansions += 1
        if expansions > max_expansions:
            return None
        if node == goal:
            path = []
            cur: Optional[Tuple[int, int]] = node
            while cur is not None:
                path.append(cur)
                cur = parent[cur]
            path.reverse()
            return path
        i, j = node
        base = g_score[node]
        for di, dj, cost in _NEIGHBORS:
            ni, nj = i + di, j + dj
            if not grid.is_safe_cell(ni, nj):
                continue
            if di != 0 and dj != 0:
                # No diagonal wall cutting: both orthogonal cells must be safe.
                if not (grid.is_safe_cell(i + di, j) and grid.is_safe_cell(i, j + dj)):
                    continue
            ng = base + cost
            nxt = (ni, nj)
            if ng + 1e-12 < g_score.get(nxt, float("inf")):
                g_score[nxt] = ng
                parent[nxt] = node
                counter += 1
                heapq.heappush(heap, (ng + _octile(nxt, goal), _octile(nxt, goal),
                                      counter, nxt))
    return None


def simplify_grid_path(grid: SafeGrid, cells: List[Tuple[int, int]],
                       config: Optional[AStarLookaheadConfig] = None) -> List[Tuple[int, int]]:
    """Greedy line-of-sight path simplification using segment_clear_xy."""
    if len(cells) <= 2:
        return list(cells)
    step = config.line_sample_cells if config is not None else 0.25
    pts_xy = [grid.cell_to_xy(c) for c in cells]
    out = [cells[0]]
    i = 0
    n = len(cells)
    while i < n - 1:
        j = n - 1
        while j > i + 1:
            if segment_clear_xy(pts_xy[i], pts_xy[j], grid, step):
                break
            j -= 1
        out.append(cells[j])
        i = j
    return out


def _connected_labels(grid: SafeGrid) -> np.ndarray:
    # Diagonal moves require both orthogonal cells, so connectivity equals 4-connectivity.
    structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
    labels, _ = nd_label(grid.safe.astype(np.uint8), structure=structure)
    return labels


def _find_approach_cell(
    raw_goal_xy: np.ndarray,
    grid: SafeGrid,
    labels: np.ndarray,
    start_cell: Tuple[int, int],
    config: AStarLookaheadConfig,
) -> Tuple[Optional[Tuple[int, int]], str]:
    start_label = int(labels[start_cell])
    if start_label == 0:
        return None, "start_not_in_safe_component"
    gi, gj = grid.xy_to_cell(raw_goal_xy)
    if grid.is_safe_cell(gi, gj) and int(labels[gi, gj]) == start_label:
        return (gi, gj), "direct"
    for search_radius_m, kind in ((config.approach_radius_m, "approach_snapped"),
                                  (config.approach_max_radius_m, "approach_far_snapped")):
        radius_cells = int(math.ceil(search_radius_m * grid.ppm))
        i0 = max(0, gi - radius_cells)
        i1 = min(grid.size - 1, gi + radius_cells)
        j0 = max(0, gj - radius_cells)
        j1 = min(grid.size - 1, gj + radius_cells)
        if i0 > i1 or j0 > j1:
            continue
        sub = labels[i0:i1 + 1, j0:j1 + 1]
        ii, jj = np.nonzero(sub == start_label)
        if len(ii) == 0:
            continue
        cells_i = i0 + ii
        cells_j = j0 + jj
        world_x = (cells_i - grid.origin) / grid.ppm
        world_y = (grid.origin - cells_j) / grid.ppm
        d2 = (world_x - raw_goal_xy[0]) ** 2 + (world_y - raw_goal_xy[1]) ** 2
        # Deterministic nearest approach; ties prefer smaller (i, j).
        order = np.lexsort((cells_j, cells_i, np.round(d2, 9)))
        k = int(order[0])
        return (int(cells_i[k]), int(cells_j[k])), kind
    return None, "no_reachable_safe_cell_near_goal"


@dataclass
class PathPlan:
    reachable: bool
    raw_goal_xy: np.ndarray
    approach_xy: Optional[np.ndarray] = None
    approach_cell: Optional[Tuple[int, int]] = None
    start_xy: Optional[np.ndarray] = None
    start_cell: Optional[Tuple[int, int]] = None
    path_xy: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), float))
    path_cells: List[Tuple[int, int]] = field(default_factory=list)
    length: float = 0.0
    reason: str = "unreachable"
    snapped_start: bool = False
    approach_kind: str = "none"

    def to_dict(self) -> Dict[str, Any]:
        return dict(
            reachable=bool(self.reachable),
            raw_goal_xy=[float(x) for x in self.raw_goal_xy],
            approach_xy=None if self.approach_xy is None else [float(x) for x in self.approach_xy],
            approach_kind=self.approach_kind,
            start_xy=None if self.start_xy is None else [float(x) for x in self.start_xy],
            snapped_start=bool(self.snapped_start),
            path_xy=self.path_xy.tolist(),
            length=float(self.length),
            reason=self.reason,
        )


def plan_path(
    robot_xy: Sequence[float],
    goal_xy: Sequence[float],
    grid: SafeGrid,
    config: Optional[AStarLookaheadConfig] = None,
    labels: Optional[np.ndarray] = None,
) -> PathPlan:
    """Plan a 2D A* path from robot to frontier/approach point on safe_grid."""
    config = config or AStarLookaheadConfig()
    robot_xy = np.asarray(robot_xy, dtype=float).reshape(2)
    goal_xy = np.asarray(goal_xy, dtype=float).reshape(2)
    start_cell, snapped = grid.snap_start_cell(robot_xy, config.snap_start_cells)
    if start_cell is None:
        return PathPlan(False, goal_xy, reason="no_safe_start_within_snap")
    if labels is None:
        labels = _connected_labels(grid)
    approach_cell, approach_kind = _find_approach_cell(
        goal_xy, grid, labels, start_cell, config)
    if approach_cell is None:
        return PathPlan(False, goal_xy, start_xy=grid.cell_to_xy(start_cell),
                        start_cell=start_cell, snapped_start=snapped,
                        reason=approach_kind)
    cells = astar_grid_path(grid, start_cell, approach_cell,
                            max_expansions=config.max_astar_expansions)
    if cells is None:
        return PathPlan(False, goal_xy, approach_xy=grid.cell_to_xy(approach_cell),
                        approach_cell=approach_cell,
                        start_xy=grid.cell_to_xy(start_cell), start_cell=start_cell,
                        snapped_start=snapped, reason="astar_no_path")
    simple = simplify_grid_path(grid, cells, config)
    path_xy = np.asarray([grid.cell_to_xy(c) for c in simple], dtype=float)
    length = float(np.sum(np.linalg.norm(np.diff(path_xy, axis=0), axis=1))) if len(path_xy) > 1 else 0.0
    return PathPlan(True, goal_xy, approach_xy=grid.cell_to_xy(approach_cell),
                    approach_cell=approach_cell,
                    start_xy=grid.cell_to_xy(start_cell), start_cell=start_cell,
                    path_xy=path_xy, path_cells=simple, length=length,
                    reason="ok", snapped_start=snapped, approach_kind=approach_kind)


def _wrap_angle(angle: float) -> float:
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


def _polyline_cumlen(path: np.ndarray) -> np.ndarray:
    if len(path) == 0:
        return np.zeros(0, float)
    if len(path) == 1:
        return np.zeros(1, float)
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    return np.r_[0.0, np.cumsum(seg)]


def _project_to_polyline(robot_xy: np.ndarray, path: np.ndarray,
                         cum: np.ndarray) -> Tuple[float, float]:
    """Return (nearest arc length s, planar distance to polyline)."""
    if len(path) == 0:
        return 0.0, float("inf")
    if len(path) == 1:
        return 0.0, float(np.linalg.norm(robot_xy - path[0]))
    best_s = 0.0
    best_d2 = float("inf")
    for k in range(len(path) - 1):
        a = path[k]
        b = path[k + 1]
        ab = b - a
        denom = float(np.dot(ab, ab))
        if denom <= 1e-12:
            t = 0.0
        else:
            t = float(np.clip(np.dot(robot_xy - a, ab) / denom, 0.0, 1.0))
        proj = a + t * ab
        d2 = float(np.sum((robot_xy - proj) ** 2))
        if d2 < best_d2 - 1e-12 or (abs(d2 - best_d2) <= 1e-12 and
                                     best_s == 0.0 and k == 0):
            best_d2 = d2
            best_s = float(cum[k] + t * (cum[k + 1] - cum[k]))
    return best_s, math.sqrt(max(best_d2, 0.0))


def _point_at_arclength(path: np.ndarray, cum: np.ndarray, s: float) -> np.ndarray:
    if len(path) == 0:
        return np.zeros(2, float)
    if len(path) == 1:
        return path[0].copy()
    total = float(cum[-1])
    s = float(np.clip(s, 0.0, total))
    idx = int(np.searchsorted(cum, s, side="right") - 1)
    idx = int(np.clip(idx, 0, len(path) - 2))
    seg = cum[idx + 1] - cum[idx]
    if seg <= 1e-12:
        return path[idx + 1].copy()
    t = (s - cum[idx]) / seg
    return path[idx] + t * (path[idx + 1] - path[idx])


class LookaheadTracker:
    """Monotonic path progress + lookahead point + discrete angle hysteresis."""

    def __init__(self, config: Optional[AStarLookaheadConfig] = None) -> None:
        self.config = config or AStarLookaheadConfig()
        self.path = np.zeros((0, 2), float)
        self.cum = np.zeros(0, float)
        self.total = 0.0
        self.progress = 0.0

    def reset(self, path: Optional[Sequence[Sequence[float]]] = None) -> None:
        if path is None:
            self.path = np.zeros((0, 2), float)
        else:
            self.path = np.asarray(path, dtype=float).reshape(-1, 2)
        self.cum = _polyline_cumlen(self.path)
        self.total = float(self.cum[-1]) if len(self.cum) else 0.0
        self.progress = 0.0

    def set_path(self, path: Sequence[Sequence[float]], preserve_progress: bool = False) -> None:
        old = self.progress if preserve_progress else 0.0
        self.path = np.asarray(path, dtype=float).reshape(-1, 2)
        self.cum = _polyline_cumlen(self.path)
        self.total = float(self.cum[-1]) if len(self.cum) else 0.0
        self.progress = float(np.clip(old, 0.0, self.total))

    def update_progress(self, robot_xy: Sequence[float]) -> Tuple[float, float]:
        s_nearest, dist = _project_to_polyline(
            np.asarray(robot_xy, float).reshape(2), self.path, self.cum)
        self.progress = max(self.progress, min(s_nearest, self.total))
        return s_nearest, dist

    def lookahead_point(self) -> np.ndarray:
        return _point_at_arclength(self.path, self.cum,
                                   self.progress + self.config.lookahead_m)

    def point_at_progress_offset(self, offset: float) -> np.ndarray:
        return _point_at_arclength(
            self.path, self.cum,
            self.progress + float(offset))

    def _safe_lookahead_point(
        self,
        robot_xy: np.ndarray,
        clear_fn: Optional[Callable[[np.ndarray, np.ndarray], bool]],
    ) -> np.ndarray:
        p = self.lookahead_point()
        if clear_fn is None or len(self.path) == 0:
            return p
        if clear_fn(robot_xy, p):
            return p
        remaining = max(0.0, self.total - self.progress)
        far_s = self.progress + min(self.config.lookahead_m, remaining)
        near_s = self.progress + min(max(self.config.forward_step, 0.25), remaining)
        # Prefer the farthest collision-free point closer to the robot when the
        # raw lookahead cuts a corner of the polyline (no wall cutting).  Include
        # explicit polyline vertices so corners are not skipped when the
        # lookahead distance lands just beyond a bend.
        candidates = [(far_s, _point_at_arclength(self.path, self.cum, far_s))]
        for idx in range(len(self.path)):
            s = float(self.cum[idx])
            if self.progress + 1e-9 < s < far_s - 1e-9:
                candidates.append((s, self.path[idx]))
        for t in np.linspace(0.0, 1.0, 9):
            s = far_s + float(t) * (near_s - far_s)
            candidates.append((float(s), _point_at_arclength(self.path, self.cum, s)))
        candidates.sort(key=lambda item: -item[0])
        for _, cand in candidates:
            if clear_fn(robot_xy, cand):
                return cand
        return p

    def angle_error(self, robot_xy: Sequence[float], heading: float,
                    clear_fn: Optional[Callable[[np.ndarray, np.ndarray], bool]] = None
                    ) -> Tuple[float, np.ndarray]:
        robot_xy = np.asarray(robot_xy, float).reshape(2)
        p = self._safe_lookahead_point(robot_xy, clear_fn)
        delta = _wrap_angle(math.atan2(p[1] - robot_xy[1], p[0] - robot_xy[0]) - heading)
        return float(delta), p

    def decide(
        self,
        robot_xy: Sequence[float],
        heading: float,
        forward_safe: Optional[bool] = None,
        forward_check: Optional[Callable[[], bool]] = None,
        clear_fn: Optional[Callable[[np.ndarray, np.ndarray], bool]] = None,
    ) -> Dict[str, Any]:
        """Choose a discrete action with angular hysteresis deadband.

        ``forward_safe`` may be a boolean or given by a callable.  If the
        lookahead error lies within the deadband and forward is blocked, action
        is None and ``forward_blocked`` is True so the caller can replan.
        ``clear_fn`` optionally makes the lookahead point collision-aware when
        the raw lookahead cuts a corner of the simplified polyline.
        """
        self.update_progress(robot_xy)
        delta, lookahead = self.angle_error(robot_xy, heading, clear_fn)
        delta_deg = math.degrees(delta)
        if abs(delta) > self.config.turn_threshold_rad:
            action = TURN_LEFT if delta > 0 else TURN_RIGHT
            return dict(action=action, delta_theta=delta, delta_theta_deg=delta_deg,
                        lookahead_xy=lookahead, forward_blocked=False,
                        progress=float(self.progress), forward_safe=None)
        if forward_safe is None and forward_check is not None:
            forward_safe = bool(forward_check())
        if forward_safe is None:
            forward_safe = True
        if forward_safe:
            action = MOVE_FORWARD
            return dict(action=action, delta_theta=delta, delta_theta_deg=delta_deg,
                        lookahead_xy=lookahead, forward_blocked=False,
                        progress=float(self.progress), forward_safe=True)
        return dict(action=None, delta_theta=delta, delta_theta_deg=delta_deg,
                    lookahead_xy=lookahead, forward_blocked=True,
                    progress=float(self.progress), forward_safe=False)


@dataclass
class NavResult:
    action: int
    status: str = "ok"
    arrived: bool = False
    needs_new_goal: bool = False
    blacklisted_goal: bool = False
    replanned: bool = False
    replan_reason: Optional[str] = None
    telemetry: Dict[str, Any] = field(default_factory=dict)


class AStarLookaheadNavigator:
    """Stateful navigation backend using only RGB-D ObstacleMap safe grid."""

    def __init__(self, config: Optional[AStarLookaheadConfig] = None) -> None:
        self.config = config or AStarLookaheadConfig()
        self.reset()

    def reset(self) -> None:
        self.active_goal: Optional[np.ndarray] = None
        self.latest_goal: Optional[np.ndarray] = None
        self.plan: Optional[PathPlan] = None
        self.tracker = LookaheadTracker(self.config)
        self.window: deque = deque(maxlen=int(self.config.oscillation_window_steps))
        self.action_window: deque = deque(maxlen=int(self.config.oscillation_window_steps))
        self.last_action: Optional[int] = None
        self.last_heading: float = 0.0
        self.blacklist: List[Dict[str, Any]] = []
        self.replan_count = 0
        self.plan_count = 0
        self.replan_reasons: Counter = Counter()
        self.plan_reasons: Counter = Counter()
        self.blacklist_count = 0
        self.blacklist_events: List[Dict[str, Any]] = []
        self.arrival_count = 0
        self.oscillation_events = 0
        self.stall_events = 0
        self.unreachable_count = 0
        self.goal_switches = 0
        self.forward_blocked_count = 0
        self.stall_replans_for_goal = 0
        self._stall_replan_progress = 0.0
        self._last_escape_action: Optional[int] = None
        self._last_escape_step: Optional[int] = None
        self._last_telemetry: Dict[str, Any] = {}
        self._motion_check: Optional[Dict[str, Any]] = None
        self._dynamic_mask: Optional[np.ndarray] = None
        self.actual_collision_count = 0
        self._escape_dir: Optional[int] = None
        self._escape_steps = 0
        self.escape_events = 0
        self._target_fallback = False
        self._active_stop = False

    def align_heading(
        self,
        target_yaw: float,
        current_yaw: Optional[float] = None,
        hysteresis_deg: Optional[float] = None,
    ) -> Tuple[Optional[int], float]:
        """Return a discrete 30-deg turn action to align heading to target_yaw.

        Uses angular hysteresis (default ``self.config.turn_threshold_deg``,
        20 deg > 15 deg half-step) so discrete 30-deg turns converge
        monotonically without L-R-L oscillation.

        Returns ``(action, delta_rad)`` where ``action`` is ``None`` once
        ``|delta_rad| <= hysteresis_rad``, else ``TURN_LEFT`` or ``TURN_RIGHT``.
        """
        yaw_now = float(self.last_heading if current_yaw is None else current_yaw)
        delta = _wrap_angle(float(target_yaw) - yaw_now)
        thresh_deg = (
            float(self.config.turn_threshold_deg)
            if hysteresis_deg is None
            else float(hysteresis_deg)
        )
        half_step = 0.5 * float(self.config.turn_angle_deg)
        if thresh_deg <= half_step:
            thresh_deg = half_step + 5.0
        if abs(delta) <= math.radians(thresh_deg):
            return None, float(delta)
        action = TURN_LEFT if delta > 0.0 else TURN_RIGHT
        return action, float(delta)

    # -- blacklist / filtering -------------------------------------------
    def _prune(self, step: int) -> None:
        # Keep expired entries in history for countable events only via counters;
        # active filtering uses expiry > step.
        if not self.blacklist:
            return
        self.blacklist = [e for e in self.blacklist if int(e["expiry_step"]) > int(step)]

    def is_blacklisted(self, xy: Sequence[float], step: int) -> bool:
        self._prune(step)
        p = np.asarray(xy, float).reshape(2)
        for e in self.blacklist:
            if np.linalg.norm(p - e["xy"]) <= self.config.blacklist_radius_m:
                return True
        return False

    def filter_frontiers(self, frontiers: np.ndarray, step: int) -> np.ndarray:
        """Remove temporarily blacklisted / arrival-cooldown goals from candidates.

        Ranking and scoring are untouched; this only supplies the candidate set.
        """
        pts = np.asarray(frontiers, float).reshape(-1, 2)
        if len(pts) == 0:
            return pts
        self._prune(int(step))
        if not self.blacklist:
            return pts.copy()
        keep = np.ones(len(pts), bool)
        for e in self.blacklist:
            keep &= np.linalg.norm(pts - e["xy"], axis=1) > self.config.blacklist_radius_m
        return pts[keep].copy()

    def blacklist_goal(self, goal_xy: Sequence[float], step: int, reason: str,
                       cooldown: Optional[int] = None, kind: str = "blacklist") -> None:
        goal = np.asarray(goal_xy, float).reshape(2).copy()
        cooldown = int(self.config.blacklist_cooldown_steps if cooldown is None else cooldown)
        self.blacklist = [e for e in self.blacklist
                          if not (e["kind"] == kind and
                                  np.linalg.norm(goal - e["xy"]) <= self.config.blacklist_radius_m)]
        entry = dict(xy=goal.copy(), step=int(step), expiry_step=int(step) + cooldown,
                     reason=reason, kind=kind, cooldown=cooldown)
        self.blacklist.append(entry)
        event = dict(step=int(step), xy=goal.tolist(), reason=reason,
                     cooldown=cooldown, kind=kind)
        self.blacklist_events.append(event)
        if kind == "blacklist":
            self.blacklist_count += 1

    # -- planning ---------------------------------------------------------
    def _plan(self, robot_xy: np.ndarray, goal_xy: np.ndarray, grid: SafeGrid,
              step: int, reason: str, is_replan: bool) -> PathPlan:
        self.plan_count += 1
        self.plan_reasons[reason] += 1
        if is_replan:
            self.replan_count += 1
            self.replan_reasons[reason] += 1
        plan = plan_path(robot_xy, goal_xy, grid, self.config)
        self.plan = plan
        self.active_goal = goal_xy.copy()
        self.latest_goal = goal_xy.copy()
        if plan.reachable:
            self.tracker.reset(plan.path_xy)
            self._stall_replan_progress = 0.0
        return plan

    def _forward_safe(self, robot_xy: np.ndarray, heading: float, grid: SafeGrid) -> bool:
        nxt = robot_xy + self.config.forward_step * np.array(
            [math.cos(heading), math.sin(heading)], float)
        if not grid.is_safe_xy(nxt):
            return False
        if grid.is_safe_xy(robot_xy):
            return segment_clear_xy(robot_xy, nxt, grid, self.config.line_sample_cells)
        cell, _ = grid.snap_start_cell(robot_xy, self.config.snap_start_cells)
        if cell is None:
            return False
        return segment_clear_xy(grid.cell_to_xy(cell), nxt, grid,
                                self.config.line_sample_cells)

    def _line_clear(self, robot_xy: np.ndarray, point: np.ndarray, grid: SafeGrid) -> bool:
        if grid.is_safe_xy(robot_xy):
            return segment_clear_xy(robot_xy, point, grid,
                                    self.config.line_sample_cells)
        cell, _ = grid.snap_start_cell(robot_xy, self.config.snap_start_cells)
        if cell is None:
            return False
        return segment_clear_xy(grid.cell_to_xy(cell), point, grid,
                                self.config.line_sample_cells)

    def _escape_turn(self, robot_xy: np.ndarray, heading: float, grid: SafeGrid,
                     step: int) -> int:
        """Pick a local turn direction when lookahead is aligned but forward is blocked."""
        local_point = self.tracker.point_at_progress_offset(
            max(self.config.forward_step, 0.30))
        local_angle = math.atan2(local_point[1] - robot_xy[1],
                                 local_point[0] - robot_xy[0])
        options = []
        for action, sign in ((TURN_LEFT, 1.0), (TURN_RIGHT, -1.0)):
            new_heading = _wrap_angle(heading + sign * self.config.turn_angle_rad)
            safe_after = self._forward_safe(robot_xy, new_heading, grid)
            angle_diff = abs(_wrap_angle(local_angle - new_heading))
            alternating_penalty = 0
            if (self._last_escape_step is not None and
                    step - int(self._last_escape_step) <= 2 and
                    self._last_escape_action is not None and
                    action != self._last_escape_action):
                alternating_penalty = 1
            options.append((0 if safe_after else 1, alternating_penalty,
                            angle_diff, action))
        options.sort()
        return int(options[0][3])

    def _apply_forward_safety_override(
        self, decision: Dict[str, Any], robot_xy: np.ndarray, heading: float,
        grid: SafeGrid,
    ) -> Dict[str, Any]:
        """Avoid turning into a blocked forward step when current forward is clear.

        In narrow corridors the desired turn may need a tighter clearance than the
        inflated safe grid.  If the angular error is at most one discrete turn step
        and forward is currently clear while the post-turn forward is blocked,
        defer the turn and move forward; the next step re-evaluates lookahead.
        """
        action = decision.get("action")
        if action not in (TURN_LEFT, TURN_RIGHT):
            return decision
        if abs(float(decision.get("delta_theta", 0.0))) > 2.0 * self.config.turn_angle_rad + 1e-9:
            return decision
        if not self._forward_safe(robot_xy, heading, grid):
            return decision
        sign = 1.0 if action == TURN_LEFT else -1.0
        turned_heading = _wrap_angle(heading + sign * self.config.turn_angle_rad)
        if self._forward_safe(robot_xy, turned_heading, grid):
            return decision
        decision = dict(decision)
        decision["action"] = MOVE_FORWARD
        decision["forward_safe"] = True
        decision["status_override"] = "safe_forward_override"
        return decision

    def _remaining_clear(self, robot_xy: np.ndarray, grid: SafeGrid) -> bool:
        if self.plan is None or len(self.plan.path_xy) == 0:
            return False
        path = self.plan.path_xy
        cum = self.tracker.cum
        if len(path) == 1:
            return grid.is_safe_xy(path[0])
        s = self.tracker.progress
        # Check from first point on/after current progress to the end.  Segment
        # containing the robot is checked from its projected point.
        for k in range(len(path) - 1):
            if cum[k + 1] <= s + 1e-9:
                continue
            p0 = path[k] if cum[k] >= s else _point_at_arclength(path, cum, s)
            p1 = path[k + 1]
            if not segment_clear_xy(p0, p1, grid, self.config.line_sample_cells):
                return False
        return True

    def _action_history_metrics(self) -> Tuple[int, int, int]:
        acts = [a for a in self.action_window if a in (TURN_LEFT, TURN_RIGHT)]
        alternations = sum(1 for a, b in zip(acts, acts[1:]) if a != b)
        # Count L-R-L/RLR windows over the exact executed action sequence.
        all_acts = list(self.action_window)
        lrl_windows = 0
        for a, b, c in zip(all_acts, all_acts[1:], all_acts[2:]):
            if (a, b, c) in ((TURN_LEFT, TURN_RIGHT, TURN_LEFT),
                             (TURN_RIGHT, TURN_LEFT, TURN_RIGHT)):
                lrl_windows += 1
        return alternations, lrl_windows, len(acts)

    def _remember_motion(self, step: int, robot_xy: np.ndarray, heading: float,
                         action: int) -> None:
        self._motion_check = dict(step=int(step), xy=np.asarray(robot_xy, float).copy(),
                                  heading=float(heading), action=int(action))

    def _apply_dynamic_blocks(self, grid: SafeGrid) -> SafeGrid:
        if self._dynamic_mask is None or self._dynamic_mask.shape != grid.safe.shape:
            if self._dynamic_mask is None and grid.safe.shape == (grid.size, grid.size):
                self._dynamic_mask = np.zeros_like(grid.safe, dtype=bool)
        if self._dynamic_mask is None or not self._dynamic_mask.any():
            return grid
        return SafeGrid(safe=grid.safe & ~self._dynamic_mask, ppm=grid.ppm,
                        origin=grid.origin, size=grid.size,
                        agent_radius_m=grid.agent_radius_m)

    def _add_dynamic_block(self, grid: SafeGrid, point_xy: np.ndarray) -> None:
        """Record a self-motion collision point as a temporary local planning obstacle.

        This uses only the robot's own failed forward motion (no GT/LiDAR) and
        affects only this navigation backend's internal planning grid; the
        RGB-D ObstacleMap and Frontier generation are untouched.
        """
        if self._dynamic_mask is None or self._dynamic_mask.shape != grid.safe.shape:
            self._dynamic_mask = np.zeros_like(grid.safe, dtype=bool)
        ci, cj = grid.xy_to_cell(point_xy)
        r = max(1, int(math.ceil(max(0.0, grid.agent_radius_m) * grid.ppm)))
        kernel = _circular_kernel(r)
        i0, i1 = ci - r, ci + r + 1
        j0, j1 = cj - r, cj + r + 1
        si0, si1 = max(0, i0), min(grid.size, i1)
        sj0, sj1 = max(0, j0), min(grid.size, j1)
        if si0 >= si1 or sj0 >= sj1:
            return
        self._dynamic_mask[si0:si1, sj0:sj1] |= kernel[si0 - i0:si1 - i0,
                                                       sj0 - j0:sj1 - j0].astype(bool)

    def _telemetry(self, **kw: Any) -> Dict[str, Any]:
        base = dict(
            backend="astar_lookahead",
            step=kw.get("step"),
            raw_goal_xy=None if self.latest_goal is None else self.latest_goal.tolist(),
            active_goal_xy=None if self.active_goal is None else self.active_goal.tolist(),
            approach_xy=(None if self.plan is None or self.plan.approach_xy is None
                         else self.plan.approach_xy.tolist()),
            approach_kind=None if self.plan is None else self.plan.approach_kind,
            path_xy=[] if self.plan is None else self.plan.path_xy.tolist(),
            path_length_m=0.0 if self.plan is None else float(self.plan.length),
            snapped_start=False if self.plan is None else bool(self.plan.snapped_start),
            progress_m=float(self.tracker.progress),
            lookahead_xy=None,
            delta_theta_deg=None,
            action=None,
            action_name=None,
            status="ok",
            arrived=False,
            needs_new_goal=False,
            blacklisted_goal=False,
            replanned=False,
            replan_reason=None,
            replan_count=int(self.replan_count),
            plan_count=int(self.plan_count),
            blacklist_count=int(self.blacklist_count),
            arrival_count=int(self.arrival_count),
            oscillation_events=int(self.oscillation_events),
            stall_events=int(self.stall_events),
            unreachable_count=int(self.unreachable_count),
            goal_switches=int(self.goal_switches),
            forward_blocked_count=int(self.forward_blocked_count),
            actual_collision_count=int(self.actual_collision_count),
            escape_events=int(self.escape_events),
            escape_turns=int(self._escape_steps),
            turn_alternations_window=0,
            lrl_windows_window=0,
            window_len=len(self.window),
            net_displacement_window_m=None,
            arc_progress_window_m=None,
            turn_threshold_deg=float(self.config.turn_threshold_deg),
            lookahead_m=float(self.config.lookahead_m),
        )
        base.update(kw)
        self._last_telemetry = base
        return base

    def _fallback_direct(self, robot_xy: np.ndarray, heading: float, goal_xy: np.ndarray,
                         grid: SafeGrid, step: int, status: str,
                         arrived: bool = False) -> NavResult:
        delta = _wrap_angle(math.atan2(goal_xy[1] - robot_xy[1],
                                       goal_xy[0] - robot_xy[0]) - heading)
        fwd = self._forward_safe(robot_xy, heading, grid)
        if abs(delta) <= self.config.turn_threshold_rad and fwd:
            action = MOVE_FORWARD
        else:
            # Prefer a turn that keeps the next forward step clear; persist the
            # same direction via escape mode until forward is safe.
            if self._escape_dir is not None:
                action = self._escape_dir
            else:
                action = TURN_LEFT if delta >= 0 else TURN_RIGHT
                left_h = _wrap_angle(heading + self.config.turn_angle_rad)
                right_h = _wrap_angle(heading - self.config.turn_angle_rad)
                left_ok = self._forward_safe(robot_xy, left_h, grid)
                right_ok = self._forward_safe(robot_xy, right_h, grid)
                if action == TURN_LEFT and not left_ok and right_ok:
                    action = TURN_RIGHT
                elif action == TURN_RIGHT and not right_ok and left_ok:
                    action = TURN_LEFT
                self._escape_dir = action
                self._escape_steps = 0
            self._escape_steps += 1
            if self._escape_steps >= 7:
                self._escape_dir = None
                self._escape_steps = 0
                if self._active_stop:
                    action = STOP
                    status = "target_stuck_stop"
        if action == MOVE_FORWARD:
            self._escape_dir = None
            self._escape_steps = 0
        tele = self._telemetry(step=step, action=action, action_name=ACTION_NAMES[action],
                               status=status, arrived=arrived,
                               delta_theta_deg=math.degrees(delta), forward_safe=fwd)
        return NavResult(action=action, status=status, arrived=arrived,
                         needs_new_goal=False, telemetry=tele)

    def _handle_unreachable(
        self, robot_xy: np.ndarray, heading: float, goal_xy: np.ndarray,
        grid: SafeGrid, step: int, reason: str, allow_fallback: bool,
        is_replan: bool,
    ) -> NavResult:
        self.unreachable_count += 1
        self.plan = None
        self.active_goal = None
        if allow_fallback:
            if self._active_stop:
                self._target_fallback = True
            return self._fallback_direct(
                robot_xy, heading, goal_xy, grid, step,
                status="unreachable_fallback", arrived=False)
        self.blacklist_goal(goal_xy, step, f"unreachable:{reason}",
                            self.config.blacklist_cooldown_steps, kind="blacklist")
        tele = self._telemetry(
            step=step, action=TURN_LEFT, action_name=ACTION_NAMES[TURN_LEFT],
            raw_goal_xy=goal_xy.tolist(), status="unreachable",
            needs_new_goal=True, blacklisted_goal=True, replanned=bool(is_replan),
            replan_reason=reason, forward_safe=False)
        return NavResult(action=TURN_LEFT, status="unreachable",
                         needs_new_goal=True, blacklisted_goal=True,
                         replanned=bool(is_replan), replan_reason=reason,
                         telemetry=tele)

    # -- public action ----------------------------------------------------
    def act(
        self,
        robot_xy: Sequence[float],
        heading: float,
        goal_xy: Sequence[float],
        obstacle_map: Any,
        step: int,
        stop: bool = False,
        allow_fallback: bool = False,
        safe_grid: Optional[SafeGrid] = None,
        stop_radius: float = 0.9,
    ) -> NavResult:
        self._stop_radius = float(stop_radius)
        result = self._act_impl(robot_xy, heading, goal_xy, obstacle_map, step,
                                stop=stop, allow_fallback=allow_fallback,
                                safe_grid=safe_grid)
        self._remember_motion(int(step), np.asarray(robot_xy, float).reshape(2),
                              float(heading), int(result.action))
        return result

    def _act_impl(
        self,
        robot_xy: Sequence[float],
        heading: float,
        goal_xy: Sequence[float],
        obstacle_map: Any,
        step: int,
        stop: bool = False,
        allow_fallback: bool = False,
        safe_grid: Optional[SafeGrid] = None,
    ) -> NavResult:
        cfg = self.config
        step = int(step)
        robot_xy = np.asarray(robot_xy, dtype=float).reshape(2)
        goal_xy = np.asarray(goal_xy, dtype=float).reshape(2)
        heading = float(heading)
        grid = safe_grid if safe_grid is not None else build_safe_grid(obstacle_map, cfg)
        grid = self._apply_dynamic_blocks(grid)
        self._active_stop = bool(stop)
        self._prune(step)
        if stop and self._target_fallback:
            return self._fallback_direct(robot_xy, heading, goal_xy, grid, step,
                                         status="target_fallback")

        # Self-motion feedback: a forward action that produced < 5 cm motion
        # indicates an actual collision (possibly with an obstacle not present in
        # the height-banded RGB-D map).  Mark that local point as a planning
        # block and replan; no simulator internals or GT are consulted.
        actual_blocked = False
        if (self._motion_check is not None and
                int(self._motion_check["step"]) == step - 1 and
                int(self._motion_check["action"]) == MOVE_FORWARD):
            moved = float(np.linalg.norm(robot_xy - self._motion_check["xy"]))
            if moved < 0.10:
                actual_blocked = True
                self.actual_collision_count += 1
                prev_xy = self._motion_check["xy"]
                prev_h = float(self._motion_check["heading"])
                contact = prev_xy + cfg.forward_step * np.array(
                    [math.cos(prev_h), math.sin(prev_h)], float)
                self._add_dynamic_block(grid, contact)
                grid = self._apply_dynamic_blocks(grid)

        prev_action = self.last_action
        replanned_this_step = False
        replan_reason = None
        status = "ok"

        # 1) New goal / first plan / switched goal beyond threshold.
        need_plan_reason = None
        if self.plan is None or self.active_goal is None:
            need_plan_reason = "initial"
            self.stall_replans_for_goal = 0
            self._stall_replan_progress = 0.0
        else:
            jump = float(np.linalg.norm(goal_xy - self.active_goal))
            if jump > cfg.goal_switch_threshold_m:
                need_plan_reason = "goal_switch"
                self.goal_switches += 1
                self.stall_replans_for_goal = 0
                self._stall_replan_progress = 0.0
        if actual_blocked:
            need_plan_reason = "actual_collision"
            self.stall_replans_for_goal = 0
            self._stall_replan_progress = 0.0
        self.latest_goal = goal_xy.copy()
        if need_plan_reason is not None:
            is_replan = need_plan_reason != "initial"
            plan = self._plan(robot_xy, goal_xy, grid, step, need_plan_reason,
                              is_replan=is_replan)
            if need_plan_reason == "initial":
                self.window.clear()
                self.action_window.clear()
            if not plan.reachable:
                return self._handle_unreachable(
                    robot_xy, heading, goal_xy, grid, step, plan.reason,
                    allow_fallback, is_replan=is_replan)
            replanned_this_step = is_replan
            replan_reason = need_plan_reason if is_replan else None
            if need_plan_reason in ("initial", "goal_switch", "actual_collision"):
                self._escape_dir = None
                self._escape_steps = 0

        # 2) Mission stop / frontier approach arrival.
        assert self.plan is not None and self.plan.approach_xy is not None
        goal_dist = float(np.linalg.norm(robot_xy - self.plan.approach_xy))
        if goal_dist <= cfg.arrival_tolerance_m:
            raw_goal_dist = float(np.linalg.norm(robot_xy - goal_xy))
            if stop and raw_goal_dist > getattr(self, "_stop_radius", 0.9) + 1e-6:
                # The local approach point was reached but the mission target
                # itself is still outside STOP radius (e.g., target beyond
                # unexplored/occupied map).  Do not emit a premature STOP;
                # continue with local collision-aware steering toward the goal.
                self.plan = None
                self.active_goal = None
                self._target_fallback = True
                return self._fallback_direct(robot_xy, heading, goal_xy, grid, step,
                                             status="target_approach_far",
                                             arrived=False)
            self.arrival_count += 1
            self.blacklist_goal(goal_xy, step, "arrived",
                                cfg.arrival_cooldown_steps, kind="arrived")
            self.plan = None
            self.active_goal = None
            if stop:
                tele = self._telemetry(step=step, action=STOP,
                                       action_name=ACTION_NAMES[STOP],
                                       status="arrived_stop", arrived=True)
                return NavResult(action=STOP, status="arrived_stop", arrived=True,
                                 telemetry=tele)
            if allow_fallback:
                return self._fallback_direct(robot_xy, heading, goal_xy, grid, step,
                                             status="arrived_no_alternative", arrived=True)
            tele = self._telemetry(step=step, action=TURN_LEFT,
                                   action_name=ACTION_NAMES[TURN_LEFT],
                                   status="arrived", arrived=True,
                                   needs_new_goal=True)
            return NavResult(action=TURN_LEFT, status="arrived", arrived=True,
                             needs_new_goal=True, telemetry=tele)

        # 2b) Persistent local escape after a blocked forward step: rotate in one
        # direction until the immediate forward cell becomes clear, then move.
        if self._escape_dir is not None:
            fwd_ok = self._forward_safe(robot_xy, heading, grid)
            if fwd_ok:
                action = MOVE_FORWARD
                status = "escape_forward"
                look = self.tracker.lookahead_point() if len(self.tracker.path) else None
                tele = self._telemetry(
                    step=step, raw_goal_xy=goal_xy.tolist(),
                    approach_xy=self.plan.approach_xy.tolist() if self.plan and self.plan.approach_xy is not None else None,
                    path_xy=self.plan.path_xy.tolist() if self.plan is not None else [],
                    path_length_m=float(self.plan.length) if self.plan is not None else 0.0,
                    progress_m=float(self.tracker.progress),
                    lookahead_xy=None if look is None else look.tolist(),
                    delta_theta_deg=None, action=action,
                    action_name=ACTION_NAMES[action], status=status,
                    arrived=False, needs_new_goal=False, blacklisted_goal=False,
                    replanned=bool(replanned_this_step), replan_reason=replan_reason,
                    escape_turns=int(self._escape_steps), forward_safe=True)
                self._escape_dir = None
                self._escape_steps = 0
                self.last_action = action
                self.action_window.append(action)
                return NavResult(action=action, status=status,
                                 replanned=bool(replanned_this_step),
                                 replan_reason=replan_reason, telemetry=tele)
            if self._escape_steps >= 6:
                # Full circle without a clear forward step: abandon escape.
                self._escape_dir = None
                self._escape_steps = 0
                if allow_fallback or stop:
                    return self._fallback_direct(robot_xy, heading, goal_xy, grid,
                                                 step, status="escape_stuck")
                self.blacklist_goal(goal_xy, step, "escape_stuck",
                                    cfg.blacklist_cooldown_steps, kind="blacklist")
                self.plan = None
                self.active_goal = None
                tele = self._telemetry(
                    step=step, action=TURN_LEFT, action_name=ACTION_NAMES[TURN_LEFT],
                    raw_goal_xy=goal_xy.tolist(), status="blacklisted",
                    needs_new_goal=True, blacklisted_goal=True, replanned=True,
                    replan_reason="escape_stuck")
                return NavResult(action=TURN_LEFT, status="blacklisted",
                                 needs_new_goal=True, blacklisted_goal=True,
                                 replanned=True, replan_reason="escape_stuck",
                                 telemetry=tele)
            action = int(self._escape_dir)
            self._escape_steps += 1
            status = "escape_turn"
            look = self.tracker.lookahead_point() if len(self.tracker.path) else None
            tele = self._telemetry(
                step=step, raw_goal_xy=goal_xy.tolist(),
                approach_xy=self.plan.approach_xy.tolist() if self.plan and self.plan.approach_xy is not None else None,
                path_xy=self.plan.path_xy.tolist() if self.plan is not None else [],
                path_length_m=float(self.plan.length) if self.plan is not None else 0.0,
                progress_m=float(self.tracker.progress),
                lookahead_xy=None if look is None else look.tolist(),
                delta_theta_deg=None, action=action,
                action_name=ACTION_NAMES[action], status=status,
                arrived=False, needs_new_goal=False, blacklisted_goal=False,
                replanned=bool(replanned_this_step), replan_reason=replan_reason,
                escape_turns=int(self._escape_steps), forward_safe=False)
            self.last_action = action
            self.action_window.append(action)
            return NavResult(action=action, status=status,
                             replanned=bool(replanned_this_step),
                             replan_reason=replan_reason, telemetry=tele)

        # 3) Progress projection and sliding-window oscillation/stall check.
        s_nearest, dist_to_path = self.tracker.update_progress(robot_xy)
        self.window.append(dict(step=step, xy=robot_xy.copy(),
                                progress=float(self.tracker.progress),
                                prev_action=prev_action))

        if self.window and self.tracker.progress - self._stall_replan_progress > 0.50:
            self.stall_replans_for_goal = 0
            self._stall_replan_progress = self.tracker.progress

        alternations, lrl_windows, n_turns = self._action_history_metrics()
        net_disp = None
        arc_gain = None
        no_progress_window = False
        if len(self.window) >= 2:
            net_disp = float(np.linalg.norm(robot_xy - self.window[0]["xy"]))
            arc_gain = float(self.window[-1]["progress"] - self.window[0]["progress"])
        if len(self.window) >= cfg.oscillation_window_steps:
            no_progress_window = (arc_gain is not None and net_disp is not None and
                                  arc_gain < cfg.min_arc_progress_m and
                                  net_disp < cfg.min_net_displacement_m)
        oscillating = (len(self.window) >= cfg.min_window_actions and
                       alternations >= cfg.max_turn_alternations)
        if oscillating or no_progress_window:
            self.stall_events += 1
            if oscillating:
                self.oscillation_events += 1
            reason = "oscillation" if oscillating else "stall"
            if self.stall_replans_for_goal < cfg.max_stall_replans:
                self.stall_replans_for_goal += 1
                plan = self._plan(robot_xy, goal_xy, grid, step,
                                  f"{reason}_replan", is_replan=True)
                self.window.clear()
                # keep action_window for continuity? reset to avoid retriggering immediately
                self.action_window.clear()
                self._stall_replan_progress = 0.0
                replanned_this_step = True
                replan_reason = f"{reason}_replan"
                if not plan.reachable:
                    return self._handle_unreachable(
                        robot_xy, heading, goal_xy, grid, step, plan.reason,
                        allow_fallback, is_replan=True)
                s_nearest, dist_to_path = self.tracker.update_progress(robot_xy)
                self.window.append(dict(step=step, xy=robot_xy.copy(),
                                        progress=float(self.tracker.progress),
                                        prev_action=prev_action))
            else:
                if allow_fallback:
                    local_point = self.tracker.point_at_progress_offset(
                        max(cfg.forward_step, 0.30)) if len(self.tracker.path) else goal_xy
                    local_angle = math.atan2(local_point[1] - robot_xy[1],
                                             local_point[0] - robot_xy[0])
                    delta_local = _wrap_angle(local_angle - heading)
                    preferred = TURN_LEFT if delta_local >= 0 else TURN_RIGHT
                    if abs(delta_local) < cfg.turn_threshold_rad:
                        left_h = _wrap_angle(heading + cfg.turn_angle_rad)
                        right_h = _wrap_angle(heading - cfg.turn_angle_rad)
                        left_ok = self._forward_safe(robot_xy, left_h, grid)
                        right_ok = self._forward_safe(robot_xy, right_h, grid)
                        if preferred == TURN_LEFT and not left_ok and right_ok:
                            preferred = TURN_RIGHT
                        elif preferred == TURN_RIGHT and not right_ok and left_ok:
                            preferred = TURN_LEFT
                    self._escape_dir = preferred
                    self._escape_steps = 0
                    self.escape_events += 1
                    self.window.clear()
                    self.action_window.clear()
                    tele = self._telemetry(
                        step=step, raw_goal_xy=goal_xy.tolist(),
                        approach_xy=self.plan.approach_xy.tolist() if self.plan and self.plan.approach_xy is not None else None,
                        path_xy=self.plan.path_xy.tolist() if self.plan is not None else [],
                        action=preferred, action_name=ACTION_NAMES[preferred],
                        status="oscillation_escape", needs_new_goal=False,
                        replanned=True, replan_reason=f"{reason}_replan",
                        turn_alternations_window=alternations,
                        lrl_windows_window=lrl_windows,
                        net_displacement_window_m=net_disp,
                        arc_progress_window_m=arc_gain)
                    self.last_action = preferred
                    self.action_window.append(preferred)
                    return NavResult(action=preferred, status="oscillation_escape",
                                     replanned=True, replan_reason=f"{reason}_replan",
                                     telemetry=tele)
                self.blacklist_goal(goal_xy, step, reason,
                                    cfg.blacklist_cooldown_steps, kind="blacklist")
                self.plan = None
                self.active_goal = None
                tele = self._telemetry(
                    step=step, action=TURN_LEFT, action_name=ACTION_NAMES[TURN_LEFT],
                    status="blacklisted", needs_new_goal=True,
                    blacklisted_goal=True, replanned=True, replan_reason=reason,
                    turn_alternations_window=alternations,
                    lrl_windows_window=lrl_windows,
                    net_displacement_window_m=net_disp,
                    arc_progress_window_m=arc_gain,
                    window_len=len(self.window))
                return NavResult(action=TURN_LEFT, status="blacklisted",
                                 needs_new_goal=True, blacklisted_goal=True,
                                 replanned=True, replan_reason=reason, telemetry=tele)

        # 4) Path validity / deviation triggers one replan only when needed.
        if not replanned_this_step:
            blocked = not self._remaining_clear(robot_xy, grid)
            deviated = dist_to_path > cfg.replan_deviation_m
            if blocked or deviated:
                reason = "path_blocked" if blocked else "deviation"
                plan = self._plan(robot_xy, goal_xy, grid, step, reason,
                                  is_replan=True)
                self.window.clear()
                self.action_window.clear()
                if not plan.reachable:
                    return self._handle_unreachable(
                        robot_xy, heading, goal_xy, grid, step, plan.reason,
                        allow_fallback, is_replan=True)
                replanned_this_step = True
                replan_reason = reason
                s_nearest, dist_to_path = self.tracker.update_progress(robot_xy)
                self.window.append(dict(step=step, xy=robot_xy.copy(),
                                        progress=float(self.tracker.progress),
                                        prev_action=prev_action))

        # 5) Lookahead direction with hysteresis, then forward collision check.
        clear_fn = lambda a, b: self._line_clear(a, b, grid)
        decision = self.tracker.decide(
            robot_xy, heading,
            forward_check=lambda: self._forward_safe(robot_xy, heading, grid),
            clear_fn=clear_fn)
        decision = self._apply_forward_safety_override(decision, robot_xy, heading, grid)
        if decision.get("status_override"):
            status = decision["status_override"]
        if decision["action"] is None and decision["forward_blocked"]:
            self.forward_blocked_count += 1
            # Replan once for a newly blocked forward step.
            plan = self._plan(robot_xy, goal_xy, grid, step, "forward_blocked",
                              is_replan=True)
            if not plan.reachable:
                return self._handle_unreachable(
                    robot_xy, heading, goal_xy, grid, step, plan.reason,
                    allow_fallback, is_replan=True)
            replanned_this_step = True
            replan_reason = "forward_blocked"
            decision = self.tracker.decide(
                robot_xy, heading,
                forward_check=lambda: self._forward_safe(robot_xy, heading, grid),
                clear_fn=clear_fn)
            decision = self._apply_forward_safety_override(decision, robot_xy, heading, grid)
            if decision.get("status_override"):
                status = decision["status_override"]
            if decision["action"] is None and decision["forward_blocked"]:
                # Replanning yielded the same valid corridor but the immediate
                # step is blocked (tight corner/offset): choose a persistent
                # local escape turn direction toward the local path tangent.
                local_point = self.tracker.point_at_progress_offset(
                    max(cfg.forward_step, 0.30)) if len(self.tracker.path) else goal_xy
                local_angle = math.atan2(local_point[1] - robot_xy[1],
                                         local_point[0] - robot_xy[0])
                delta_local = _wrap_angle(local_angle - heading)
                preferred = TURN_LEFT if delta_local >= 0 else TURN_RIGHT
                if abs(delta_local) < cfg.turn_threshold_rad:
                    left_h = _wrap_angle(heading + cfg.turn_angle_rad)
                    right_h = _wrap_angle(heading - cfg.turn_angle_rad)
                    left_ok = self._forward_safe(robot_xy, left_h, grid)
                    right_ok = self._forward_safe(robot_xy, right_h, grid)
                    if preferred == TURN_LEFT and not left_ok and right_ok:
                        preferred = TURN_RIGHT
                    elif preferred == TURN_RIGHT and not right_ok and left_ok:
                        preferred = TURN_LEFT
                self._escape_dir = preferred
                self._escape_steps = 0
                self.escape_events += 1
                action_turn = preferred
                decision["action"] = action_turn
                self._last_escape_action = action_turn
                self._last_escape_step = step
                status = "forward_blocked_turn"
            elif status == "ok":
                status = "replanned_forward"
        action = int(decision["action"])

        self.last_action = action
        self.last_heading = heading
        # Maintain exact recent action sequence for L-R-L telemetry.
        self.action_window.append(action)

        tele = self._telemetry(
            step=step,
            raw_goal_xy=goal_xy.tolist(),
            approach_xy=self.plan.approach_xy.tolist() if self.plan and self.plan.approach_xy is not None else None,
            path_xy=self.plan.path_xy.tolist() if self.plan is not None else [],
            path_length_m=float(self.plan.length) if self.plan is not None else 0.0,
            progress_m=float(self.tracker.progress),
            lookahead_xy=decision["lookahead_xy"].tolist(),
            delta_theta_deg=float(decision["delta_theta_deg"]),
            action=action,
            action_name=ACTION_NAMES[action],
            status=status,
            arrived=False,
            needs_new_goal=False,
            blacklisted_goal=False,
            replanned=bool(replanned_this_step),
            replan_reason=replan_reason,
            turn_alternations_window=alternations,
            lrl_windows_window=lrl_windows,
            window_len=len(self.window),
            net_displacement_window_m=net_disp,
            arc_progress_window_m=arc_gain,
            forward_safe=bool(decision.get("forward_safe")) if decision.get("forward_safe") is not None else None,
            deviation_m=float(dist_to_path),
            goal_distance_m=float(goal_dist),
        )
        return NavResult(action=action, status=status,
                         replanned=bool(replanned_this_step),
                         replan_reason=replan_reason, telemetry=tele)
