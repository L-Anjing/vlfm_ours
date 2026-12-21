"""N2 navigation backend: synchronous SCAN-Planner ROS 2 bridge adapter.

The VLFM policy/adapter process runs in the project Python 3.9 environment.
ROS 2 Humble Python bindings are only available to the system Python 3.10, so
this module launches a small worker process
(``scripts/nav_backend/scan_bridge_worker.py``) in an isolated ROS domain and
communicates with it synchronously over a framed binary pipe.  The worker owns
a ``scan_planner_node`` subprocess per episode (restart on reset), publishes
pose + RGB-D depth-backprojected world-frame 3D point cloud with matching
stamps (message_filters ExactTime), drives ``/clock`` for the clock-driven
planner timers, and returns ``planning/bspline`` trajectories synchronously.

Only the current RGB-D depth image is used for the SCAN 3D occupancy map.
There is no LiDAR BEV fusion, no ground truth, no change to Frontier
generation/ranking, Value Map, initialization, step budget or stop radius, and
no silent fallback to the original PointNav policy.
"""
from collections import Counter, deque
from dataclasses import asdict, dataclass, field
import atexit
import math
import os
from pathlib import Path
import pickle
import select
import shutil
import signal
import struct
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import weakref

import numpy as np
from scipy.spatial import cKDTree

from vlfm.navigation.astar_lookahead import (
    ACTION_NAMES,
    MOVE_FORWARD,
    NavResult,
    STOP,
    TURN_LEFT,
    TURN_RIGHT,
    _point_at_arclength,
    _polyline_cumlen,
    _project_to_polyline,
    _wrap_angle,
)


@dataclass(frozen=True)
class ScanPlannerConfig:
    forward_step: float = 0.25
    turn_angle_deg: float = 30.0
    turn_threshold_deg: float = 20.0  # > 30/2 hysteresis
    robot_radius_m: float = 0.18
    forward_clearance_margin_m: float = 0.06
    trajectory_clearance_margin_m: float = 0.0
    robot_height_m: float = 0.88
    body_height_m: float = 0.44
    camera_height_m: float = 0.88
    lookahead_m: float = 0.80
    local_horizon_m: float = 2.50
    subgoal_advance_radius_m: float = 0.50
    goal_switch_threshold_m: float = 0.50
    arrival_tolerance_m: float = 0.40
    replan_deviation_m: float = 0.75
    self_collision_threshold_m: float = 0.10
    oscillation_window_steps: int = 20
    min_window_actions: int = 8
    min_arc_progress_m: float = 0.15
    min_net_displacement_m: float = 0.10
    max_turn_alternations: int = 3
    max_stall_replans: int = 1
    blacklist_cooldown_steps: int = 50
    arrival_cooldown_steps: int = 15
    blacklist_radius_m: float = 0.50
    critical_zone_deg: float = 35.0  # +/-180 deg turn-direction memory zone
    geometric_scan_turn_steps: int = 12  # one full in-place 360 scan (30 deg/step)
    geometric_escape_steps: int = 12  # open-space reactive motion steps after scan
    cloud_stride: int = 4
    cloud_min_z_m: float = 0.05
    cloud_max_z_m: float = 2.50
    cloud_local_radius_m: float = 4.00
    # N2-L (LiDAR input) branch: cloud_source="lidar" consumes world-frame
    # LiDAR points instead of RGB-D depth back-projection.  Default remains
    # "rgbd" so frozen N2 behavior is unchanged.
    cloud_source: str = "rgbd"
    lidar_local_radius_m: float = 5.00
    lidar_stride: int = 1
    lidar_max_points: int = 30000
    lidar_sensor_height_m: float = 0.65
    scan_step_timeout_s: float = 6.0
    scan_ack_timeout_s: float = 1.0
    scan_plan_timeout_s: float = 0.8

    def __post_init__(self) -> None:
        if self.forward_step <= 0 or self.turn_angle_deg <= 0:
            raise ValueError("step/turn angle must be positive")
        if not 0 < self.turn_threshold_deg < self.turn_angle_deg:
            raise ValueError("turn_threshold_deg must lie between 0 and turn angle")
        if self.turn_threshold_deg <= self.turn_angle_deg / 2.0 + 1e-9:
            raise ValueError("turn threshold must exceed half the discrete turn step")
        if self.lookahead_m <= 0 or self.robot_radius_m < 0:
            raise ValueError("invalid geometry")
        if self.local_horizon_m <= 0 or self.subgoal_advance_radius_m <= 0:
            raise ValueError("invalid local horizon configuration")
        if self.blacklist_cooldown_steps < 1 or self.arrival_cooldown_steps < 1:
            raise ValueError("invalid cooldown")
        if not 0 < self.critical_zone_deg <= 90:
            raise ValueError("critical_zone_deg must be in (0, 90]")
        if self.geometric_scan_turn_steps < 1 or self.geometric_escape_steps < 0:
            raise ValueError("invalid geometric recovery steps")
        if self.cloud_stride < 1 or self.cloud_local_radius_m <= 0:
            raise ValueError("invalid cloud configuration")
        if self.cloud_source not in ("rgbd", "lidar"):
            raise ValueError("cloud_source must be 'rgbd' or 'lidar'")
        if (self.lidar_local_radius_m <= 0 or self.lidar_stride < 1 or
                self.lidar_max_points < 1 or self.lidar_sensor_height_m <= 0):
            raise ValueError("invalid LiDAR cloud configuration")
        if self.cloud_source == "lidar" and abs(
                float(self.camera_height_m) - float(self.lidar_sensor_height_m)) > 1e-6:
            raise ValueError(
                "cloud_source='lidar' must set camera_height_m == lidar_sensor_height_m "
                "so the SCAN ray origin matches the LiDAR sensor height")
        if self.body_height_m <= 0 or self.camera_height_m <= 0:
            raise ValueError("invalid heights")

    @property
    def turn_threshold_rad(self) -> float:
        return math.radians(self.turn_threshold_deg)

    @property
    def turn_angle_rad(self) -> float:
        return math.radians(self.turn_angle_deg)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def make_lidar_scan_config(robot_radius_m: float = 0.18,
                           **overrides: Any) -> ScanPlannerConfig:
    """Construct the explicit N2-L (LiDAR-input) SCAN configuration."""
    values: Dict[str, Any] = dict(
        robot_radius_m=float(robot_radius_m),
        cloud_source="lidar",
        camera_height_m=0.65,
        lidar_sensor_height_m=0.65,
        lidar_local_radius_m=5.0,
    )
    values.update(overrides)
    if "lidar_sensor_height_m" in overrides and "camera_height_m" not in overrides:
        values["camera_height_m"] = float(overrides["lidar_sensor_height_m"])
    return ScanPlannerConfig(**values)


# ---------------------------------------------------------------------------
# Coordinate conversion / geometry / B-spline helpers (pure, testable)
# ---------------------------------------------------------------------------

def habitat_pose_to_ros(robot_xy: Sequence[float], heading: float,
                        camera_height: float = 0.88,
                        body_height: float = 0.44) -> Dict[str, Any]:
    """Convert Habitat episodic (x, y, yaw, z-up) pose to ROS ENU representation.

    VLFM's episodic frame already uses +x / +y as a right-handed z-up ENU-like
    frame (Habitat GPS y is flipped in ``_cache_observations``), so the planar
    coordinates and yaw are identity; only z heights for the robot body and
    depth sensor are explicit.
    """
    x, y = float(robot_xy[0]), float(robot_xy[1])
    yaw = float(_wrap_angle(float(heading)))
    return {
        "body_xyz": [x, y, float(body_height)],
        "sensor_xyz": [x, y, float(camera_height)],
        "yaw": yaw,
        "quaternion": [0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw)],
    }


def ros_pose_to_habitat(body_xyz: Sequence[float], yaw: float) -> Dict[str, Any]:
    """Inverse of :func:`habitat_pose_to_ros` (planar pose + yaw)."""
    return {
        "robot_xy": [float(body_xyz[0]), float(body_xyz[1])],
        "z": float(body_xyz[2]),
        "heading": float(_wrap_angle(float(yaw))),
    }


def habitat_yaw_to_ros_yaw(yaw: float) -> float:
    return float(_wrap_angle(float(yaw)))


def ros_yaw_to_habitat_yaw(yaw: float) -> float:
    return float(_wrap_angle(float(yaw)))


def project_local_horizon(robot_xy: Sequence[float],
                          raw_goal_xy: Sequence[float],
                          horizon_m: float) -> np.ndarray:
    """Project/truncate a distant goal onto the SCAN local planning horizon."""
    robot = np.asarray(robot_xy, dtype=float).reshape(2)
    goal = np.asarray(raw_goal_xy, dtype=float).reshape(2)
    delta = goal - robot
    dist = float(np.linalg.norm(delta))
    if dist <= 1e-9:
        return robot.copy()
    if dist <= float(horizon_m):
        return goal.copy()
    return robot + delta / dist * float(horizon_m)


def next_local_subgoal(robot_xy: Sequence[float], raw_goal_xy: Sequence[float],
                       active_subgoal: Optional[Sequence[float]],
                       horizon_m: float, advance_radius_m: float = 0.50,
                       switch_threshold_m: float = 0.50
                       ) -> Tuple[np.ndarray, bool, bool]:
    """Return ``(subgoal, forced_replan, is_local_projection)``.

    The fixed local-horizon subgoal is held until the robot gets within
    ``advance_radius_m`` of it, then re-projected toward the raw goal.  A
    replan is requested only if the subgoal jumps by more than
    ``switch_threshold_m`` (consistent with the target-switch threshold).
    """
    robot = np.asarray(robot_xy, dtype=float).reshape(2)
    goal = np.asarray(raw_goal_xy, dtype=float).reshape(2)
    is_local = bool(np.linalg.norm(goal - robot) > float(horizon_m) + 1e-9)
    if active_subgoal is None:
        return project_local_horizon(robot, goal, horizon_m), True, is_local
    active = np.asarray(active_subgoal, dtype=float).reshape(2)
    if float(np.linalg.norm(active - robot)) > float(advance_radius_m):
        return active.copy(), False, is_local
    cand = project_local_horizon(robot, goal, horizon_m)
    changed = bool(np.linalg.norm(cand - active) > float(switch_threshold_m))
    return cand, changed, is_local


def depth_to_world_cloud(
    raw_depth: np.ndarray,
    tf_camera_to_episodic: Optional[np.ndarray],
    min_depth: float,
    max_depth: float,
    fx: float,
    fy: float,
    *,
    stride: int = 4,
    min_z: float = 0.05,
    max_z: float = 2.50,
    local_radius_m: float = 4.00,
    robot_xy: Optional[Sequence[float]] = None,
    max_points: int = 60000,
) -> np.ndarray:
    """Back-project the current normalized Habitat RGB-D depth to a world cloud.

    Uses the same camera convention as ``vlfm.utils.geometry_utils.get_point_cloud``
    and the provided camera-to-episodic transform.  Floor points below
    ``min_z`` are removed while low furniture/chair legs are preserved.  No
    LiDAR or ground truth is used.
    """
    depth = np.asarray(raw_depth, dtype=np.float32)
    if depth.ndim == 3:
        depth = depth[..., 0]
    depth = np.squeeze(depth)
    if depth.ndim != 2 or depth.size == 0:
        return np.zeros((0, 3), dtype=np.float32)
    h, w = depth.shape
    st = max(1, int(stride))
    d = depth[::st, ::st]
    v_idx = np.arange(0, h, st)
    u_idx = np.arange(0, w, st)
    if d.shape != (len(v_idx), len(u_idx)):
        v_idx = v_idx[:d.shape[0]]
        u_idx = u_idx[:d.shape[1]]
    valid = np.isfinite(d) & (d > 1e-5)
    z = float(min_depth) + d.astype(np.float64) * (float(max_depth) - float(min_depth))
    valid &= np.isfinite(z) & (z > 0.05) & (z < float(max_depth) * 1.5)
    if not np.any(valid):
        return np.zeros((0, 3), dtype=np.float32)
    vv, uu = np.meshgrid(v_idx, u_idx, indexing="ij")
    xc = (uu.astype(np.float64) - float(w // 2)) * z / float(fx)
    yc = (vv.astype(np.float64) - float(h // 2)) * z / float(fy)
    # VLFM camera convention: (forward, left, up) from pixel rows/cols.
    pts_cam = np.stack((z, -xc, -yc), axis=-1)
    tf = (np.eye(4, dtype=np.float64) if tf_camera_to_episodic is None
          else np.asarray(tf_camera_to_episodic, dtype=np.float64))
    if tf.shape != (4, 4):
        tf = np.eye(4, dtype=np.float64)
    pts = pts_cam[valid].reshape(-1, 3)
    pts_w = pts @ tf[:3, :3].T + tf[:3, 3]
    keep = (np.isfinite(pts_w).all(axis=1) &
            (pts_w[:, 2] >= float(min_z)) &
            (pts_w[:, 2] <= float(max_z)))
    if robot_xy is not None:
        rxy = np.asarray(robot_xy, dtype=np.float64).reshape(2)
        dx = pts_w[:, 0] - rxy[0]
        dy = pts_w[:, 1] - rxy[1]
        keep &= (dx * dx + dy * dy) <= float(local_radius_m) ** 2
    pts_w = pts_w[keep]
    if len(pts_w) > int(max_points):
        step = int(math.ceil(len(pts_w) / float(max_points)))
        pts_w = pts_w[::step]
    return pts_w.astype(np.float32)


def evaluate_uniform_bspline(pos_pts: Sequence[Sequence[float]],
                             knots: Sequence[float],
                             order: int,
                             t: float) -> Optional[np.ndarray]:
    """Evaluate SCAN's UniformBspline::evaluateDeBoorT at time ``t`` (de Boor).

    Matches ``scan_planner::UniformBspline`` control point / knot layout sent
    in the ``planning/bspline`` message (order 3, uniform non-clamped knots).
    """
    pts = np.asarray(pos_pts, dtype=float)
    u = np.asarray(knots, dtype=float).reshape(-1)
    p = int(order)
    if pts.ndim != 2 or pts.shape[1] != 3 or p < 0:
        return None
    cols = pts.shape[0]
    if cols < p + 1 or len(u) < cols + p + 1:
        # Message knots may be shortened; allow the exact minimum length.
        if cols < p + 1 or len(u) < p + 1 + cols:
            return None
    umax_index = len(u) - 1 - p
    if umax_index <= p:
        return None
    if p == 0:
        return pts[0].copy()
    ub = float(np.clip(float(t) + u[p], u[p], u[umax_index]))
    k = p
    while k < len(u) - 1 and u[k + 1] < ub:
        k += 1
    if k - p < 0 or k >= cols:
        return None
    d = [pts[k - p + i].copy() for i in range(p + 1)]
    for r in range(1, p + 1):
        for i in range(p, r - 1, -1):
            left_idx = i + k - p
            right_idx = i + 1 + k - r
            if right_idx >= len(u) or left_idx >= len(u):
                return None
            denom = u[right_idx] - u[left_idx]
            if abs(denom) <= 1e-12:
                alpha = 0.0
            else:
                alpha = (ub - u[left_idx]) / denom
            d[i] = (1.0 - alpha) * d[i - 1] + alpha * d[i]
    return d[p]


def sample_bspline_trajectory(pos_pts: Sequence[Sequence[float]],
                              knots: Sequence[float],
                              order: int,
                              max_time_step: float = 0.05,
                              max_samples: int = 240
                              ) -> Tuple[np.ndarray, float]:
    """Sample the SCAN B-spline into an ordered 3D polyline and duration."""
    pts = np.asarray(pos_pts, dtype=float)
    u = np.asarray(knots, dtype=float).reshape(-1)
    p = int(order)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(u) < p + 2 or pts.shape[0] < p + 1:
        return np.zeros((0, 3), dtype=float), 0.0
    umax_index = len(u) - 1 - p
    duration = float(u[umax_index] - u[p])
    if not np.isfinite(duration) or duration <= 1e-4:
        return np.zeros((0, 3), dtype=float), 0.0
    n = int(min(max_samples, max(2, math.ceil(duration / max(1e-3, max_time_step)) + 1)))
    samples = []
    for t in np.linspace(0.0, duration, n):
        q = evaluate_uniform_bspline(pts, u, p, float(t))
        if q is not None and np.isfinite(q).all():
            if not samples or np.linalg.norm(q[:2] - samples[-1][:2]) > 1e-4:
                samples.append(q)
    if not samples:
        return np.zeros((0, 3), dtype=float), 0.0
    arr = np.asarray(samples, dtype=float)
    return arr, duration


def decide_lookahead_action(delta_theta_rad: float, forward_safe: bool,
                            config: ScanPlannerConfig,
                            turn_memory_dir: Optional[int] = None
                            ) -> Tuple[Optional[int], str, bool]:
    """30-deg discrete lookahead with 20-deg hysteresis and +/-180 memory.

    ``turn_memory_dir`` persists across replans.  If the new lookahead angle
    falls in the +/-180 deg critical band and its raw sign would reverse the
    previous turn direction, the previous turn direction is continued to avoid
    L-R-L flipping.  Returns ``(action or None, status, memory_used)``.
    """
    delta = float(_wrap_angle(delta_theta_rad))
    memory_used = False
    if abs(delta) > config.turn_threshold_rad:
        desired = TURN_LEFT if delta > 0 else TURN_RIGHT
        near_pi = abs(abs(delta) - math.pi) <= math.radians(config.critical_zone_deg)
        if (near_pi and turn_memory_dir in (TURN_LEFT, TURN_RIGHT) and
                desired != turn_memory_dir):
            desired = int(turn_memory_dir)
            memory_used = True
        return int(desired), "lookahead_turn", memory_used
    if forward_safe:
        return MOVE_FORWARD, "lookahead_forward", False
    return None, "forward_blocked", False


# ---------------------------------------------------------------------------
# Synchronous worker process transport (default; tests inject a fake worker)
# ---------------------------------------------------------------------------

_HEADER = struct.Struct("<I")


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        n = os.write(fd, view)
        if n <= 0:
            raise BrokenPipeError("worker pipe write failed")
        view = view[n:]


def _write_msg(fd: int, obj: Any) -> None:
    payload = pickle.dumps(obj, protocol=4)
    _write_all(fd, _HEADER.pack(len(payload)))
    _write_all(fd, payload)


def _read_exact_fd(fd: int, n: int, timeout_s: float) -> bytes:
    import time as _time
    deadline = _time.monotonic() + float(timeout_s)
    chunks = []
    got = 0
    while got < n:
        remaining = deadline - _time.monotonic()
        if remaining <= 0:
            raise TimeoutError("scan worker response timeout")
        r, _, _ = select.select([fd], [], [], remaining)
        if not r:
            raise TimeoutError("scan worker response timeout")
        b = os.read(fd, n - got)
        if not b:
            raise EOFError("scan worker exited")
        chunks.append(b)
        got += len(b)
    return b"".join(chunks)


def _read_msg_timeout(fd: int, timeout_s: float) -> Any:
    hdr = _read_exact_fd(fd, _HEADER.size, timeout_s)
    (length,) = _HEADER.unpack(hdr)
    payload = _read_exact_fd(fd, length, timeout_s)
    return pickle.loads(payload)


def _default_scan_root() -> Path:
    env = os.environ.get("SCAN_PLANNER_ROS2_ROOT")
    if env:
        return Path(env).resolve()
    # .../workspace3/bamos_vlfm/vlfm/navigation/scan_planner_adapter.py
    ws3 = Path(__file__).resolve().parents[3]
    return (ws3 / "SCAN-Planner-Ros2").resolve()


class _SubprocessScanWorker:
    """Spawns the ROS 2 bridge worker and its per-episode SCAN node."""

    def __init__(self, config: ScanPlannerConfig, scan_root: Path,
                 log_dir: Path) -> None:
        self.config = config
        self.scan_root = Path(scan_root)
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.proc: Optional[subprocess.Popen] = None
        self.log_file = None
        self.ready = False
        self.startup_info: Dict[str, Any] = {}
        self._start()

    def _start(self) -> None:
        root = Path(__file__).resolve().parents[2]
        worker_py = root / "scripts/nav_backend/scan_bridge_worker.py"
        setup = self.scan_root / "install/setup.bash"
        if not worker_py.exists():
            raise RuntimeError(f"missing bridge worker {worker_py}")
        if not setup.exists():
            raise RuntimeError(f"missing SCAN install setup {setup}")
        env = os.environ.copy()
        env["ROS_DOMAIN_ID"] = str(int(env.get(
            "SCAN_PLANNER_ROS_DOMAIN_ID",
            str(110 + (os.getpid() % 110)))))
        env["ROS_LOCALHOST_ONLY"] = "1"
        # The host shell may export a CycloneDDS profile; use FastRTPS for the
        # isolated worker domain so the bridge is self-contained.
        env["RMW_IMPLEMENTATION"] = "rmw_fastrtps_cpp"
        env.pop("CYCLONEDDS_URI", None)
        env["PYTHONNOUSERSITE"] = "1"
        # Avoid leaking conda / project Python settings into the ROS system
        # Python and SCAN C++ binaries; the wrapper sources ROS setup itself.
        for k in ("PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH",
                  "CONDA_PREFIX", "CONDA_DEFAULT_ENV", "CONDA_PYTHON_EXE",
                  "VIRTUAL_ENV"):
            env.pop(k, None)
        cmd = [
            "/bin/bash", "-c",
            f"source /opt/ros/humble/setup.bash && "
            f"source {setup} && exec /usr/bin/python3 -u {worker_py}",
        ]
        self.log_path = self.log_dir / f"scan_worker_{os.getpid()}.log"
        self.log_file = open(self.log_path, "a", buffering=1)
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.log_file, cwd=str(root), env=env,
            start_new_session=True)
        init_req = {
            "cmd": "init",
            "scan_root": str(self.scan_root),
            "log_dir": str(self.log_dir),
            "sim_start": 10.0,
            "robot_radius": float(self.config.robot_radius_m),
            "robot_height": float(self.config.robot_height_m),
            "body_height": float(self.config.body_height_m),
            "camera_height": float(self.config.camera_height_m),
            "ack_timeout_s": float(self.config.scan_ack_timeout_s),
            "plan_timeout_s": float(self.config.scan_plan_timeout_s),
        }
        _write_msg(self.proc.stdin.fileno(), init_req)
        resp = _read_msg_timeout(self.proc.stdout.fileno(), 25.0)
        if not resp.get("ok"):
            raise RuntimeError(f"worker init failed: {resp.get('error')}; log={self.log_path}")
        self.ready = True
        self.startup_info = dict(resp)

    def step(self, request: Dict[str, Any]) -> Dict[str, Any]:
        if not self.ready or self.proc is None or self.proc.poll() is not None:
            raise RuntimeError("scan worker is not running")
        fd_in = self.proc.stdin.fileno()
        fd_out = self.proc.stdout.fileno()
        req = dict(request)
        req.setdefault("cmd", "step")
        _write_msg(fd_in, req)
        return _read_msg_timeout(fd_out, float(self.config.scan_step_timeout_s))

    def close(self) -> None:
        proc = self.proc
        self.proc = None
        self.ready = False
        if proc is not None:
            try:
                if proc.poll() is None:
                    try:
                        _write_msg(proc.stdin.fileno(), {"cmd": "close"})
                    except Exception:
                        pass
                    try:
                        proc.wait(timeout=1.0)
                    except Exception:
                        try:
                            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                        except Exception:
                            pass
                        try:
                            proc.wait(timeout=2.0)
                        except Exception:
                            try:
                                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                            except Exception:
                                pass
            except Exception:
                pass
            try:
                proc.stdin.close()
            except Exception:
                pass
            try:
                proc.stdout.close()
            except Exception:
                pass
        try:
            if self.log_file is not None:
                self.log_file.close()
        except Exception:
            pass
        self.log_file = None


# ---------------------------------------------------------------------------
# Navigator (state machine + integration with VLFM policy)
# ---------------------------------------------------------------------------

class ScanPlannerNavigator:
    """Stateful N2 navigation backend on top of the SCAN ROS 2 planner."""

    def __init__(self, config: Optional[ScanPlannerConfig] = None,
                 worker_factory: Optional[Callable[["ScanPlannerNavigator"], Any]] = None,
                 scan_root: Optional[Path] = None,
                 worker_log_dir: Optional[Path] = None) -> None:
        self.config = config or ScanPlannerConfig()
        self._worker_factory = worker_factory
        self._scan_root = Path(scan_root) if scan_root is not None else _default_scan_root()
        if worker_log_dir is None:
            root = Path(__file__).resolve().parents[2]
            worker_log_dir = root / "runtime/nav_backend/scan_worker"
        self._worker_log_dir = Path(worker_log_dir)
        self._worker: Any = None
        self._worker_error: Optional[str] = None
        self.worker_startup_info: Dict[str, Any] = {}
        self._closed = False
        _registry.add(self)
        self.reset()

    # -- lifecycle --------------------------------------------------------
    def reset(self) -> None:
        """Clear all per-episode state and tear down the SCAN worker/planner.

        Tearing down the worker kills its ``scan_planner_node`` subprocess, so
        the next episode starts with an empty 3D occupancy map, trajectory
        history and FSM state (no cross-episode contamination).
        """
        self._close_worker()
        self.active_goal: Optional[np.ndarray] = None
        self.active_subgoal: Optional[np.ndarray] = None
        self.latest_goal: Optional[np.ndarray] = None
        self.trajectory_pts: Optional[np.ndarray] = None
        self.trajectory_3d: Optional[np.ndarray] = None
        self.trajectory_cum: Optional[np.ndarray] = None
        self.trajectory_length = 0.0
        self.trajectory_traj_id: Optional[int] = None
        self.trajectory_seq: int = 0
        self.trajectory_start_time: Optional[float] = None
        self._trajectory_is_local_subgoal = False
        self.progress = 0.0
        self.deviation_m = 0.0
        self.window: deque = deque(maxlen=int(self.config.oscillation_window_steps))
        self.action_window: deque = deque(maxlen=int(self.config.oscillation_window_steps))
        self.last_action: Optional[int] = None
        self.last_heading = 0.0
        self.blacklist: List[Dict[str, Any]] = []
        self.blacklist_events: List[Dict[str, Any]] = []
        self.blacklist_unfreeze_events: List[Dict[str, Any]] = []
        self.plan_count = 0
        self.replan_count = 0
        self.replan_reasons: Counter = Counter()
        self.plan_reasons: Counter = Counter()
        self.blacklist_count = 0
        self.blacklist_unfreeze_count = 0
        self.arrival_count = 0
        self.oscillation_events = 0
        self.stall_events = 0
        self.unreachable_count = 0
        self.goal_switches = 0
        self.forward_blocked_count = 0
        self.actual_collision_count = 0
        self.escape_events = 0
        self.escape_turns = 0
        self.geometric_recovery_count = 0
        self.geometric_scan_cycles = 0
        self.geometric_scan_turns = 0
        self._geom_scan_remaining = 0
        self._geom_scan_dir: int = TURN_LEFT
        self._geom_escape_remaining = 0
        self.geometric_escape_turns = 0
        self.scan_timeout_count = 0
        self.scan_ack_timeout_count = 0
        self.scan_plan_timeout_count = 0
        self.scan_unreachable_count = 0
        self.scan_auto_replan_count = 0
        self.scan_worker_error_count = 0
        self.scan_plan_calls = 0
        self.scan_step_ms_total = 0.0
        self.scan_step_ms_n = 0
        self.scan_worker_step_ms_total = 0.0
        self.scan_map_ms_total = 0.0
        self.scan_plan_ms_total = 0.0
        self.scan_plan_ms_n = 0
        self.temporary_collision_points: List[np.ndarray] = []
        # Accumulated observed depth points around the robot for local safety
        # checks (solves the 0.5 m depth near-clip blind spot while the SCAN
        # planner keeps its own full 3D occupancy map).
        self.obstacle_memory: np.ndarray = np.zeros((0, 3), dtype=np.float32)
        self.turn_memory_dir: Optional[int] = None
        self.turn_memory_uses = 0
        self.stall_replans_for_goal = 0
        self._stall_replan_progress = 0.0
        self._motion_check: Optional[Dict[str, Any]] = None
        self._last_forward_clearance = float("inf")
        self._last_cloud_low_points = 0
        self._last_pose_xy: Optional[np.ndarray] = None
        self._ever_planned = False
        self._active_stop = False
        self._escape_dir: Optional[int] = None
        self._escape_steps = 0
        self._last_telemetry: Dict[str, Any] = {}
        self._last_worker_resp: Dict[str, Any] = {}
        self._last_worker_step_ms = 0.0
        self._reset_count = int(getattr(self, "_reset_count", 0)) + 1

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._close_worker()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _close_worker(self) -> None:
        w = getattr(self, "_worker", None)
        self._worker = None
        if w is not None:
            try:
                w.close()
            except Exception:
                pass

    def _ensure_worker(self) -> bool:
        if self._worker is not None:
            return True
        try:
            if self._worker_factory is not None:
                self._worker = self._worker_factory(self)
            else:
                self._worker = _SubprocessScanWorker(
                    self.config, self._scan_root, self._worker_log_dir)
            self._worker_error = None
            if self._worker_factory is None:
                self.worker_startup_info = dict(
                    getattr(self._worker, "startup_info", {}) or {})
            return True
        except Exception as e:
            self._worker = None
            self._worker_error = repr(e)
            self.scan_worker_error_count += 1
            self.scan_timeout_count += 1
            return False

    # -- blacklist / frontier filtering ----------------------------------
    def _prune(self, step: int) -> None:
        if not self.blacklist:
            return
        self.blacklist = [e for e in self.blacklist
                          if int(e["expiry_step"]) > int(step)]

    def is_blacklisted(self, xy: Sequence[float], step: int) -> bool:
        self._prune(int(step))
        p = np.asarray(xy, float).reshape(2)
        for e in self.blacklist:
            if np.linalg.norm(p - e["xy"]) <= self.config.blacklist_radius_m:
                return True
        return False

    def filter_frontiers(self, frontiers: np.ndarray, step: int) -> np.ndarray:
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

    def geometric_scan_active(self) -> bool:
        return (int(self._geom_scan_remaining) > 0 or
                int(self._geom_escape_remaining) > 0)

    def arm_geometric_scan(self) -> None:
        """Start a controlled in-place turn scan (pure geometry, no PointNav)."""
        self._geom_scan_remaining = int(self.config.geometric_scan_turn_steps)
        self._geom_escape_remaining = 0
        self._geom_scan_dir = TURN_LEFT
        self.geometric_scan_cycles += 1
        self.geometric_recovery_count += 1
        self.window.clear()
        self.action_window.clear()
        self._escape_dir = None
        self._escape_steps = 0

    def cancel_geometric_scan(self) -> None:
        self._geom_scan_remaining = 0
        self._geom_escape_remaining = 0

    def unfreeze_earliest(self, step: int) -> Optional[Dict[str, Any]]:
        """Pure-geometry recovery when every candidate frontier is in cooldown.

        Releases the temporary blacklist entry with the shortest remaining
        cooldown instead of delegating to the legacy PointNav fallback.
        """
        self._prune(int(step))
        if not self.blacklist:
            return None
        self.blacklist.sort(key=lambda e: (int(e["expiry_step"]), int(e["step"])))
        entry = self.blacklist.pop(0)
        self.blacklist_unfreeze_count += 1
        self.blacklist_unfreeze_events.append(dict(
            step=int(step), xy=entry["xy"].tolist(), reason=entry.get("reason"),
            expiry_step=int(entry["expiry_step"])))
        return entry

    # -- cloud / collision helpers ---------------------------------------
    def _append_collision_points(self, cloud: np.ndarray) -> np.ndarray:
        if self.temporary_collision_points:
            extra = np.vstack(self.temporary_collision_points).astype(np.float32)
            cloud = (np.vstack([cloud.astype(np.float32), extra])
                     if len(cloud) else extra)
        return np.asarray(cloud, dtype=np.float32).reshape(-1, 3)

    def _build_cloud(self, raw_depth: np.ndarray, tf_camera_to_episodic: Any,
                     min_depth: float, max_depth: float, fx: float, fy: float,
                     robot_xy: np.ndarray) -> np.ndarray:
        cfg = self.config
        cloud = depth_to_world_cloud(
            raw_depth, tf_camera_to_episodic, min_depth, max_depth, fx, fy,
            stride=cfg.cloud_stride, min_z=cfg.cloud_min_z_m,
            max_z=cfg.cloud_max_z_m, local_radius_m=cfg.cloud_local_radius_m,
            robot_xy=robot_xy)
        return self._append_collision_points(cloud)

    def _lidar_cloud(self, lidar_points: Optional[np.ndarray],
                     robot_xy: np.ndarray) -> np.ndarray:
        cfg = self.config
        if lidar_points is None:
            raise RuntimeError(
                "scan_planner_lidar (cloud_source='lidar') requires LiDAR points; "
                "no RGB-D fallback is allowed")
        pts = np.asarray(lidar_points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"lidar_points must have shape (N,3), got {pts.shape}")
        if len(pts) == 0:
            return self._append_collision_points(np.zeros((0, 3), np.float32))
        keep = np.isfinite(pts).all(axis=1)
        keep &= (pts[:, 2] >= float(cfg.cloud_min_z_m))
        keep &= (pts[:, 2] <= float(cfg.cloud_max_z_m))
        rxy = np.asarray(robot_xy, dtype=np.float64).reshape(2)
        dx = pts[:, 0] - rxy[0]
        dy = pts[:, 1] - rxy[1]
        keep &= (dx * dx + dy * dy) <= float(cfg.lidar_local_radius_m) ** 2
        pts = pts[keep]
        if len(pts) == 0:
            return self._append_collision_points(np.zeros((0, 3), np.float32))
        if int(cfg.lidar_stride) > 1:
            pts = pts[::int(cfg.lidar_stride)]
        if len(pts) > int(cfg.lidar_max_points):
            step = int(math.ceil(len(pts) / float(cfg.lidar_max_points)))
            pts = pts[::step]
        return self._append_collision_points(pts.astype(np.float32))

    def _build_step_cloud(self, raw_depth: Optional[np.ndarray],
                          tf_camera_to_episodic: Any,
                          min_depth: float, max_depth: float,
                          fx: Optional[float], fy: Optional[float],
                          robot_xy: np.ndarray,
                          lidar_points: Optional[np.ndarray]) -> np.ndarray:
        cfg = self.config
        rxy = np.asarray(robot_xy, dtype=float).reshape(2)
        if cfg.cloud_source == "lidar":
            return self._lidar_cloud(lidar_points, rxy)
        if raw_depth is None:
            return self._append_collision_points(np.zeros((0, 3), np.float32))
        fx_u = float(fx if fx is not None else 387.229248046875)
        fy_u = float(fy if fy is not None else fx_u)
        return self._build_cloud(
            raw_depth, tf_camera_to_episodic, float(min_depth),
            float(max_depth), fx_u, fy_u, rxy)

    def _add_collision_points(self, contact_xy: Sequence[float]) -> None:
        cfg = self.config
        cx, cy = float(contact_xy[0]), float(contact_xy[1])
        xy_offsets = (-0.05, 0.0, 0.05)
        z_levels = np.linspace(max(0.06, cfg.cloud_min_z_m),
                               max(0.10, cfg.robot_height_m - 0.06), 6)
        pts = []
        for dx in xy_offsets:
            for dy in xy_offsets:
                for z in z_levels:
                    pts.append([cx + dx, cy + dy, float(z)])
        # 3x3x6 points at ~0.05 m spacing guarantee occupied voxels after
        # SCAN's 0.05 m voxelization + inflation (no RGB-D ObstacleMap edit).
        self.temporary_collision_points.append(np.asarray(pts, dtype=np.float32))
        if len(self.temporary_collision_points) > 256:
            self.temporary_collision_points = self.temporary_collision_points[-256:]

    def _accumulate_memory(self, cloud: Optional[np.ndarray],
                           robot_xy: np.ndarray) -> None:
        cfg = self.config
        if cloud is None or len(cloud) == 0:
            allp = self.obstacle_memory
        else:
            arr = np.asarray(cloud, dtype=np.float32).reshape(-1, 3)
            keep = (np.isfinite(arr).all(axis=1) &
                    (arr[:, 2] >= cfg.cloud_min_z_m) &
                    (arr[:, 2] <= cfg.robot_height_m + 0.05))
            arr = arr[keep]
            if len(self.obstacle_memory):
                allp = np.vstack([self.obstacle_memory, arr])
            else:
                allp = arr
        if len(allp) == 0:
            self.obstacle_memory = np.zeros((0, 3), dtype=np.float32)
            return
        rxy = np.asarray(robot_xy, float).reshape(2)
        dx = allp[:, 0] - rxy[0]
        dy = allp[:, 1] - rxy[1]
        local = (dx * dx + dy * dy) <= 6.0 ** 2
        allp = allp[local]
        if len(allp) == 0:
            self.obstacle_memory = np.zeros((0, 3), dtype=np.float32)
            return
        if len(allp) > 80000:
            step = int(math.ceil(len(allp) / 80000.0))
            allp = allp[::step]
        voxel = np.array([0.06, 0.06, 0.10], dtype=np.float64)
        keys = np.floor(allp.astype(np.float64) / voxel).astype(np.int64)
        _, idx = np.unique(keys, axis=0, return_index=True)
        self.obstacle_memory = allp[np.sort(idx)].astype(np.float32)

    def _collision_tree(self, cloud: Optional[np.ndarray]) -> Optional[cKDTree]:
        if cloud is None or len(cloud) == 0:
            return None
        cfg = self.config
        z = cloud[:, 2]
        mask = (z >= cfg.cloud_min_z_m) & (z <= cfg.robot_height_m)
        if not np.any(mask):
            tree = cKDTree(cloud[:, :2])
        else:
            tree = cKDTree(cloud[mask, :2])
        return tree

    def _segment_safe(self, tree: Optional[cKDTree], p0: np.ndarray,
                      p1: np.ndarray) -> bool:
        if tree is None:
            self._last_forward_clearance = float("inf")
            return True
        cfg = self.config
        r = max(0.02, float(cfg.robot_radius_m) +
                float(getattr(cfg, "forward_clearance_margin_m", 0.10)))
        min_clear = float("inf")
        for frac in (0.17, 0.34, 0.5, 0.67, 0.84, 1.0):
            pt = p0 + frac * (p1 - p0)
            try:
                dist, _ = tree.query(pt)
                min_clear = min(min_clear, float(dist))
                hits = tree.query_ball_point(pt, r=r)
            except Exception:
                return True
            if hits:
                self._last_forward_clearance = min_clear
                return False
        self._last_forward_clearance = min_clear
        return True

    def _forward_safe(self, robot_xy: np.ndarray, heading: float,
                      tree: Optional[cKDTree]) -> bool:
        step = self.config.forward_step
        nxt = robot_xy + step * np.array([math.cos(heading), math.sin(heading)], float)
        return self._segment_safe(tree, robot_xy, nxt)

    def _trajectory_blocked(self, tree: Optional[cKDTree]) -> bool:
        if tree is None or self.trajectory_pts is None or len(self.trajectory_pts) < 2:
            return False
        total = float(self.trajectory_cum[-1]) if self.trajectory_cum is not None else 0.0
        start_s = min(total, max(0.0, self.progress + 0.20))
        end_s = min(total, max(start_s, self.progress + max(1.0, self.config.lookahead_m + 0.7)))
        if end_s <= start_s + 1e-3:
            return False
        r = max(0.02, float(self.config.robot_radius_m) +
                float(getattr(self.config, "trajectory_clearance_margin_m", 0.05)))
        s = start_s
        while s <= end_s + 1e-9:
            p = _point_at_arclength(self.trajectory_pts, self.trajectory_cum, s)
            try:
                if tree.query_ball_point(p, r=r):
                    return True
            except Exception:
                return False
            s += 0.15
        return False

    # -- trajectory update -------------------------------------------------
    def _update_trajectory_from_resp(self, resp: Dict[str, Any], is_new: bool) -> Optional[bool]:
        """Update local B-spline polyline. Returns True if new valid traj loaded."""
        if not resp.get("ok"):
            return None
        seq = int(resp.get("traj_seq", 0) or 0)
        pos_pts = resp.get("pos_pts") or []
        knots = resp.get("knots") or []
        order = int(resp.get("order", 3) or 3)
        if seq <= 0 or len(pos_pts) < 2 or len(knots) < 2:
            return None
        if seq == self.trajectory_seq and self.trajectory_pts is not None and not is_new:
            return False
        pts3, duration = sample_bspline_trajectory(pos_pts, knots, order)
        if len(pts3) < 2:
            return None
        pts2 = pts3[:, :2].copy()
        self.trajectory_3d = pts3
        self.trajectory_pts = pts2
        self.trajectory_cum = _polyline_cumlen(pts2)
        self.trajectory_length = float(self.trajectory_cum[-1])
        self.trajectory_traj_id = int(resp.get("traj_id", -1))
        self.trajectory_seq = int(seq)
        self.trajectory_start_time = float(resp.get("start_time", 0.0))
        self.trajectory_duration = float(duration)
        self._ever_planned = True
        return True

    # -- worker request ----------------------------------------------------
    def _worker_step(self, robot_xy: np.ndarray, heading: float,
                     cloud: np.ndarray, goal: Optional[np.ndarray],
                     request_replan: bool, step: int) -> Tuple[Dict[str, Any], float]:
        if not self._ensure_worker():
            return {"ok": False, "error": self._worker_error or "worker unavailable",
                    "ack_timeout": False, "plan_timeout": False,
                    "planned": False, "new_traj_this_step": False,
                    "traj_seq": 0, "traj_id": -1, "order": 3,
                    "knots": [], "pos_pts": [], "start_time": 0.0,
                    "map_ms": 0.0, "plan_ms": 0.0, "step_ms": 0.0}, 0.0
        cfg = self.config
        if self._last_pose_xy is None:
            dt = 0.06
        else:
            moved = float(np.linalg.norm(robot_xy - self._last_pose_xy))
            dt = float(min(0.80, max(0.06, moved / 0.75)))
        self._last_pose_xy = np.asarray(robot_xy, float).copy()
        req = {
            "cmd": "step",
            "step": int(step),
            "pose": [float(robot_xy[0]), float(robot_xy[1]), float(heading)],
            "cloud": cloud,
            "goal": None if goal is None else [float(goal[0]), float(goal[1])],
            "request_replan": bool(request_replan),
            "dt": float(dt),
        }
        t0 = time.perf_counter()
        try:
            resp = self._worker.step(req)
        except Exception as e:
            self.scan_worker_error_count += 1
            self.scan_timeout_count += 1
            if request_replan:
                self.unreachable_count += 1
                self.scan_unreachable_count += 1
                self.scan_plan_timeout_count += 1
            self._close_worker()
            resp = {"ok": False, "error": repr(e),
                    "ack_timeout": False, "plan_timeout": bool(request_replan),
                    "planned": False, "new_traj_this_step": False,
                    "traj_seq": 0, "traj_id": -1, "order": 3,
                    "knots": [], "pos_pts": [], "start_time": 0.0,
                    "map_ms": 0.0, "plan_ms": 0.0, "step_ms": 0.0,
                    "worker_error": True}
        wall_ms = float((time.perf_counter() - t0) * 1000.0)
        self._last_worker_step_ms = wall_ms
        self._last_worker_resp = resp
        if resp.get("ok"):
            self.scan_worker_step_ms_total += float(resp.get("step_ms", 0.0))
            self.scan_map_ms_total += float(resp.get("map_ms", 0.0))
            if request_replan:
                self.scan_plan_ms_total += float(resp.get("plan_ms", 0.0))
                self.scan_plan_ms_n += 1
            if resp.get("ack_timeout"):
                self.scan_ack_timeout_count += 1
                self.scan_timeout_count += 1
            if resp.get("plan_timeout"):
                self.scan_plan_timeout_count += 1
                self.scan_timeout_count += 1
                self.scan_unreachable_count += 1
        else:
            if resp.get("ack_timeout"):
                self.scan_ack_timeout_count += 1
            if resp.get("plan_timeout"):
                self.scan_plan_timeout_count += 1
        return resp, wall_ms

    # -- observations during frozen initialization -------------------------
    def observe_from_observation(self, *, raw_depth: Optional[np.ndarray],
                                 tf_camera_to_episodic: Any,
                                 min_depth: float, max_depth: float,
                                 fx: float, fy: float,
                                 robot_xy: Sequence[float], heading: float,
                                 camera_height: float, step: int,
                                 lidar_points: Optional[np.ndarray] = None) -> None:
        """Feed pose/cloud to SCAN without planning (initialization phase).

        Upper-layer initialization actions remain unchanged; this only lets
        the 3D occupancy map accumulate the same observations during
        initialization.  N2-L consumes LiDAR points; N2 consumes RGB-D depth.
        """
        rxy = np.asarray(robot_xy, dtype=float).reshape(2)
        cloud = self._build_step_cloud(
            raw_depth, tf_camera_to_episodic, float(min_depth), float(max_depth),
            fx, fy, rxy, lidar_points)
        self._accumulate_memory(cloud, rxy)
        resp, _ = self._worker_step(rxy, float(heading), cloud, None, False, int(step))
        if resp.get("ok"):
            self._update_trajectory_from_resp(resp, is_new=False)

    # -- telemetry ---------------------------------------------------------
    def mean_scan_step_ms(self) -> float:
        if self.scan_step_ms_n <= 0:
            return 0.0
        return float(self.scan_step_ms_total / float(self.scan_step_ms_n))

    def mean_scan_worker_step_ms(self) -> float:
        if self.scan_step_ms_n <= 0:
            return 0.0
        return float(self.scan_worker_step_ms_total / float(self.scan_step_ms_n))

    def mean_scan_map_ms(self) -> float:
        if self.scan_step_ms_n <= 0:
            return 0.0
        return float(self.scan_map_ms_total / float(self.scan_step_ms_n))

    def mean_scan_plan_ms(self) -> float:
        if self.scan_plan_ms_n <= 0:
            return 0.0
        return float(self.scan_plan_ms_total / float(self.scan_plan_ms_n))

    def summary_fields(self) -> Dict[str, Any]:
        return dict(
            cloud_source=str(self.config.cloud_source),
            legacy_fallback_steps=0,
            plan_count=int(self.plan_count),
            replan_count=int(self.replan_count),
            replan_reasons=dict(self.replan_reasons),
            plan_reasons=dict(self.plan_reasons),
            blacklist_count=int(self.blacklist_count),
            blacklist_events=list(self.blacklist_events),
            blacklist_unfreeze_count=int(self.blacklist_unfreeze_count),
            arrival_count=int(self.arrival_count),
            oscillation_events=int(self.oscillation_events),
            stall_events=int(self.stall_events),
            unreachable_count=int(self.unreachable_count),
            goal_switches=int(self.goal_switches),
            forward_blocked_count=int(self.forward_blocked_count),
            actual_collision_count=int(self.actual_collision_count),
            escape_events=int(self.escape_events),
            escape_turns=int(self.escape_turns),
            geometric_recovery_count=int(self.geometric_recovery_count),
            geometric_scan_cycles=int(self.geometric_scan_cycles),
            geometric_scan_turns=int(self.geometric_scan_turns),
            geometric_escape_turns=int(self.geometric_escape_turns),
            scan_timeout_count=int(self.scan_timeout_count),
            scan_ack_timeout_count=int(self.scan_ack_timeout_count),
            scan_plan_timeout_count=int(self.scan_plan_timeout_count),
            scan_unreachable_count=int(self.scan_unreachable_count),
            scan_auto_replan_count=int(self.scan_auto_replan_count),
            scan_worker_error_count=int(self.scan_worker_error_count),
            scan_plan_calls=int(self.scan_plan_calls),
            mean_scan_step_ms=float(self.mean_scan_step_ms()),
            mean_scan_worker_step_ms=float(self.mean_scan_worker_step_ms()),
            mean_scan_map_ms=float(self.mean_scan_map_ms()),
            mean_scan_plan_ms=float(self.mean_scan_plan_ms()),
            turn_memory_uses=int(self.turn_memory_uses),
            config=self.config.to_dict(),
        )

    def _telemetry(self, *, step: int, action: Optional[int], status: str,
                   arrived: bool = False, needs_new_goal: bool = False,
                   blacklisted_goal: bool = False, replanned: bool = False,
                   replan_reason: Optional[str] = None,
                   delta_theta: Optional[float] = None,
                   lookahead_xy: Optional[np.ndarray] = None,
                   forward_safe: Optional[bool] = None,
                   extra: Optional[Dict[str, Any]] = None,
                   step_start: Optional[float] = None,
                   alternations: int = 0, lrl_windows: int = 0,
                   net_disp: Optional[float] = None,
                   arc_gain: Optional[float] = None,
                   window_len: int = 0,
                   self_collision: bool = False,
                   memory_used: bool = False,
                   goal_distance_m: Optional[float] = None,
                   subgoal_distance_m: Optional[float] = None,
                   cloud_points: int = 0,
                   trajectory_blocked: bool = False,
                   replan_plan_requested: bool = False) -> Dict[str, Any]:
        resp = self._last_worker_resp or {}
        elapsed_ms = 0.0
        if step_start is not None:
            elapsed_ms = float((time.perf_counter() - step_start) * 1000.0)
        path_xy = ([] if self.trajectory_pts is None
                   else np.asarray(self.trajectory_pts[:120], float).tolist())
        raw_goal = None if self.latest_goal is None else self.latest_goal.tolist()
        active_goal = None if self.active_goal is None else self.active_goal.tolist()
        approach = None if self.active_subgoal is None else self.active_subgoal.tolist()
        action_int = -1 if action is None else int(action)
        tele = dict(
            backend=("scan_planner_lidar" if self.config.cloud_source == "lidar"
                     else "scan_planner"),
            legacy_fallback=False,
            step=int(step),
            raw_goal_xy=raw_goal,
            active_goal_xy=active_goal,
            approach_xy=approach,
            approach_kind=("local_horizon_subgoal"
                           if self._trajectory_is_local_subgoal else "raw_goal"),
            path_xy=path_xy,
            path_length_m=float(self.trajectory_length),
            snapped_start=False,
            progress_m=float(self.progress),
            lookahead_xy=(None if lookahead_xy is None
                          else [float(lookahead_xy[0]), float(lookahead_xy[1])]),
            delta_theta_deg=(None if delta_theta is None
                             else float(np.degrees(delta_theta))),
            action=int(action_int),
            action_name=ACTION_NAMES.get(int(action_int), "UNKNOWN"),
            status=str(status),
            arrived=bool(arrived),
            needs_new_goal=bool(needs_new_goal),
            blacklisted_goal=bool(blacklisted_goal),
            replanned=bool(replanned),
            replan_reason=replan_reason,
            replan_plan_requested=bool(replan_plan_requested),
            plan_count=int(self.plan_count),
            replan_count=int(self.replan_count),
            blacklist_count=int(self.blacklist_count),
            blacklist_unfreeze_count=int(self.blacklist_unfreeze_count),
            arrival_count=int(self.arrival_count),
            oscillation_events=int(self.oscillation_events),
            stall_events=int(self.stall_events),
            unreachable_count=int(self.unreachable_count),
            goal_switches=int(self.goal_switches),
            forward_blocked_count=int(self.forward_blocked_count),
            actual_collision_count=int(self.actual_collision_count),
            self_collision_now=bool(self_collision),
            escape_events=int(self.escape_events),
            escape_turns=int(self._escape_steps),
            geometric_recovery_count=int(self.geometric_recovery_count),
            geometric_scan_cycles=int(self.geometric_scan_cycles),
            geometric_scan_remaining=int(self._geom_scan_remaining),
            geometric_escape_remaining=int(self._geom_escape_remaining),
            geometric_escape_turns=int(self.geometric_escape_turns),
            turn_alternations_window=int(alternations),
            lrl_windows_window=int(lrl_windows),
            window_len=int(window_len),
            net_displacement_window_m=(None if net_disp is None else float(net_disp)),
            arc_progress_window_m=(None if arc_gain is None else float(arc_gain)),
            turn_threshold_deg=float(self.config.turn_threshold_deg),
            lookahead_m=float(self.config.lookahead_m),
            forward_safe=forward_safe,
            forward_clearance_m=(None if not np.isfinite(self._last_forward_clearance)
                                 else float(self._last_forward_clearance)),
            memory_points=int(len(self.obstacle_memory)),
            deviation_m=float(self.deviation_m),
            goal_distance_m=(None if goal_distance_m is None else float(goal_distance_m)),
            subgoal_distance_m=(None if subgoal_distance_m is None
                                else float(subgoal_distance_m)),
            stop_requested=bool(self._active_stop),
            stop_radius=float(getattr(self, "_stop_radius", 0.9)),
            pointnav_reset_count=0,
            pointnav_reset_now=False,
            # N2 / SCAN fields
            scan_step_ms=float(elapsed_ms),
            scan_worker_step_ms=float(self._last_worker_step_ms),
            scan_map_ms=float(resp.get("map_ms", 0.0) or 0.0),
            scan_plan_ms=float(resp.get("plan_ms", 0.0) or 0.0
                               if resp.get("plan_requested", False) else 0.0),
            scan_plan_requested=bool(resp.get("plan_requested", False)),
            scan_plan_timeout=bool(resp.get("plan_timeout", False)),
            scan_ack_timeout=bool(resp.get("ack_timeout", False)),
            scan_cloud_points=int(cloud_points),
            cloud_source=str(self.config.cloud_source),
            cloud_low_points=int(self._last_cloud_low_points),
            trajectory_points=int(0 if self.trajectory_pts is None
                                  else len(self.trajectory_pts)),
            trajectory_traj_id=(None if self.trajectory_traj_id is None
                                else int(self.trajectory_traj_id)),
            trajectory_blocked=bool(trajectory_blocked),
            local_horizon_m=float(self.config.local_horizon_m),
            turn_memory_dir=(None if self.turn_memory_dir is None
                             else ACTION_NAMES.get(int(self.turn_memory_dir))),
            turn_memory_used=bool(memory_used),
            scan_timeout_count=int(self.scan_timeout_count),
            scan_ack_timeout_count=int(self.scan_ack_timeout_count),
            scan_plan_timeout_count=int(self.scan_plan_timeout_count),
            scan_unreachable_count=int(self.scan_unreachable_count),
            scan_auto_replan_count=int(self.scan_auto_replan_count),
            scan_worker_error_count=int(self.scan_worker_error_count),
            scan_plan_calls=int(self.scan_plan_calls),
            scan_geometric_recovery_count=int(self.geometric_recovery_count),
        )
        if extra:
            tele.update(extra)
        return tele

    # -- motion memory / window helpers -----------------------------------
    def _action_history_metrics(self) -> Tuple[int, int, int]:
        acts = [a for a in self.action_window if a in (TURN_LEFT, TURN_RIGHT)]
        alternations = sum(1 for a, b in zip(acts, acts[1:]) if a != b)
        all_acts = list(self.action_window)
        lrl = 0
        for a, b, c in zip(all_acts, all_acts[1:], all_acts[2:]):
            if (a, b, c) in ((TURN_LEFT, TURN_RIGHT, TURN_LEFT),
                             (TURN_RIGHT, TURN_LEFT, TURN_RIGHT)):
                lrl += 1
        return alternations, lrl, len(acts)

    def _remember_motion(self, step: int, robot_xy: np.ndarray,
                         heading: float, action: int) -> None:
        self._motion_check = dict(step=int(step),
                                  xy=np.asarray(robot_xy, float).copy(),
                                  heading=float(heading), action=int(action))

    def _forward_probe_safe_cloud(self, robot_xy: np.ndarray, heading: float,
                                  tree: Optional[cKDTree]) -> bool:
        return self._forward_safe(robot_xy, heading, tree)

    def _choose_escape_turn(self, robot_xy: np.ndarray, heading: float,
                            tree: Optional[cKDTree],
                            preferred: Optional[int] = None) -> int:
        cfg = self.config
        if preferred in (TURN_LEFT, TURN_RIGHT):
            return int(preferred)
        if self._escape_dir in (TURN_LEFT, TURN_RIGHT):
            return int(self._escape_dir)
        # Prefer the direction whose next forward probe is clear.
        left_h = _wrap_angle(heading + cfg.turn_angle_rad)
        right_h = _wrap_angle(heading - cfg.turn_angle_rad)
        left_ok = self._forward_safe(robot_xy, left_h, tree)
        right_ok = self._forward_safe(robot_xy, right_h, tree)
        if left_ok and not right_ok:
            return TURN_LEFT
        if right_ok and not left_ok:
            return TURN_RIGHT
        if self.turn_memory_dir in (TURN_LEFT, TURN_RIGHT):
            return int(self.turn_memory_dir)
        return TURN_LEFT

    def _open_space_action(self, robot_xy: np.ndarray, heading: float,
                           tree: Optional[cKDTree]) -> Tuple[int, str, float]:
        """Reactive pure-geometry open-space motion from the depth obstacle cloud.

        Chooses among 30-degree headings the safe one closest to the current
        heading; if none is immediately safe, turns toward the heading with the
        largest sampled ray clearance.  Unknown space ahead is allowed (cloud
        has no points there), enabling controlled exploration out of a dead end.
        """
        cfg = self.config
        step = cfg.forward_step
        r = cfg.robot_radius_m + cfg.forward_clearance_margin_m
        best_safe = None
        best_any = None
        order = [0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180]
        for deg in order:
            h = _wrap_angle(heading + math.radians(deg))
            nxt = robot_xy + step * np.array([math.cos(h), math.sin(h)], float)
            clearance = float("inf")
            if tree is not None:
                try:
                    for frac in (0.25, 0.5, 0.75, 1.0):
                        pt = robot_xy + frac * (nxt - robot_xy)
                        d, _ = tree.query(pt)
                        clearance = min(clearance, float(d))
                except Exception:
                    clearance = float("inf")
            safe = (tree is None) or (clearance >= r)
            score = (clearance if np.isfinite(clearance) else 10.0)
            if best_any is None or score > best_any[0]:
                best_any = (score, deg, h)
            if safe and best_safe is None:
                best_safe = (deg, h)
        if best_safe is not None:
            deg, h = best_safe
            if abs(deg) <= cfg.turn_threshold_deg + 1e-9:
                return MOVE_FORWARD, "forward", (0.0 if tree is None else
                                                 float(best_any[0]))
            return (TURN_LEFT if deg > 0 else TURN_RIGHT), "turn", (
                0.0 if tree is None else float(best_any[0]))
        if best_any is not None:
            _, deg, h = best_any
            if deg == 0:
                return MOVE_FORWARD, "force_forward", float(best_any[0])
            return (TURN_LEFT if deg > 0 else TURN_RIGHT), "turn_best", float(best_any[0])
        return TURN_LEFT, "turn_default", 0.0

    def _geometric_turn_action(self, robot_xy: np.ndarray, heading: float,
                               tree: Optional[cKDTree],
                               preferred: Optional[int] = None) -> int:
        self.geometric_recovery_count += 1
        self.escape_events += 1
        if self._escape_dir is None:
            self._escape_dir = self._choose_escape_turn(robot_xy, heading, tree, preferred)
            self._escape_steps = 0
        action = int(self._escape_dir)
        self._escape_steps += 1
        self.escape_turns += 1
        self.turn_memory_dir = action
        return action

    # -- main step ---------------------------------------------------------
    def act(
        self,
        robot_xy: Sequence[float],
        heading: float,
        goal: Sequence[float],
        obstacle_map: Any = None,  # accepted for interface parity; never read
        *,
        step: int,
        stop: bool = False,
        allow_fallback: bool = False,
        stop_radius: float = 0.9,
        raw_depth: Optional[np.ndarray] = None,
        tf_camera_to_episodic: Any = None,
        min_depth: float = 0.5,
        max_depth: float = 5.0,
        fx: Optional[float] = None,
        fy: Optional[float] = None,
        camera_height: Optional[float] = None,
        lidar_points: Optional[np.ndarray] = None,
        geometric_recovery_only: bool = False,
    ) -> NavResult:
        cfg = self.config
        step_start = time.perf_counter()
        rxy = np.asarray(robot_xy, dtype=float).reshape(2)
        yaw = float(_wrap_angle(float(heading)))
        goal_xy = np.asarray(goal, dtype=float).reshape(2)
        self._active_stop = bool(stop)
        self._stop_radius = float(stop_radius)
        self.last_heading = yaw
        n_steps = int(step)
        prev_action = self.last_action
        if not geometric_recovery_only:
            self._geom_scan_remaining = 0
            self._geom_escape_remaining = 0

        if geometric_recovery_only:
            # Controlled geometric recovery used when every candidate Frontier
            # is in temporary cooldown: (1) in-place turn scan for fresh RGB-D
            # observations, then (2) reactive open-space motion to leave a
            # local dead end.  Pure geometry, never PointNav fallback.
            self_collision = False
            if (self._motion_check is not None and
                    int(self._motion_check["step"]) == n_steps - 1 and
                    int(self._motion_check["action"]) == MOVE_FORWARD):
                moved = float(np.linalg.norm(rxy - self._motion_check["xy"]))
                if moved < cfg.self_collision_threshold_m:
                    self_collision = True
                    self.actual_collision_count += 1
                    prev_h = float(self._motion_check["heading"])
                    clearance = cfg.robot_radius_m + 0.17
                    contact = rxy + clearance * np.array(
                        [math.cos(prev_h), math.sin(prev_h)], float)
                    self._add_collision_points(contact)
            cloud = self._build_step_cloud(
                raw_depth, tf_camera_to_episodic, float(min_depth),
                float(max_depth), fx, fy, rxy, lidar_points)
            self._last_cloud_low_points = (
                int(np.sum(cloud[:, 2] <= 0.50)) if len(cloud) else 0)
            self._accumulate_memory(cloud, rxy)
            tree = self._collision_tree(self.obstacle_memory)
            resp, _ = self._worker_step(rxy, yaw, cloud, None, False, n_steps)
            if self._geom_scan_remaining > 0:
                action = int(self._geom_scan_dir) if self._geom_scan_dir in (
                    TURN_LEFT, TURN_RIGHT) else TURN_LEFT
                self._geom_scan_remaining = max(0, int(self._geom_scan_remaining) - 1)
                self.geometric_scan_turns += 1
                status = "geometric_scan"
                if self._geom_scan_remaining == 0:
                    self._geom_escape_remaining = int(cfg.geometric_escape_steps)
            elif self._geom_escape_remaining > 0:
                action, esc_kind, _clr = self._open_space_action(rxy, yaw, tree)
                self._geom_escape_remaining = max(0, int(self._geom_escape_remaining) - 1)
                self.geometric_escape_turns += 1
                status = "geometric_escape_" + esc_kind
            else:
                self._geom_escape_remaining = int(cfg.geometric_escape_steps)
                action, esc_kind, _clr = self._open_space_action(rxy, yaw, tree)
                self.geometric_escape_turns += 1
                status = "geometric_escape_" + esc_kind
            if action in (TURN_LEFT, TURN_RIGHT):
                self.turn_memory_dir = action
            self.last_action = action
            self.action_window.append(action)
            self._remember_motion(n_steps, rxy, yaw, action)
            forward_safe = self._forward_safe(rxy, yaw, tree) if action == MOVE_FORWARD else False
            tele = self._telemetry(
                step=n_steps, action=action, status=status,
                step_start=step_start,
                goal_distance_m=float(np.linalg.norm(goal_xy - rxy)),
                subgoal_distance_m=None, cloud_points=len(cloud),
                forward_safe=forward_safe, window_len=len(self.window),
                self_collision=self_collision)
            self._last_telemetry = tele
            self.scan_step_ms_total += tele["scan_step_ms"]
            self.scan_step_ms_n += 1
            return NavResult(action=action, status=status, telemetry=tele)

        # ---- 1) self-motion collision feedback (<0.10 m after forward) ----
        self_collision = False
        contact = None
        if (self._motion_check is not None and
                int(self._motion_check["step"]) == n_steps - 1 and
                int(self._motion_check["action"]) == MOVE_FORWARD):
            moved = float(np.linalg.norm(rxy - self._motion_check["xy"]))
            if moved < cfg.self_collision_threshold_m:
                self_collision = True
                self.actual_collision_count += 1
                prev_h = float(self._motion_check["heading"])
                # Place the temporary 3D obstacle far enough ahead of the
                # *current* robot center that SCAN's radius inflation leaves
                # the replan start cell free (partial forward collisions can
                # stop the robot less than a full 0.25 m step from its pose).
                clearance = cfg.robot_radius_m + 0.17
                contact = rxy + clearance * np.array(
                    [math.cos(prev_h), math.sin(prev_h)], float)
                self._add_collision_points(contact)
                self.stall_replans_for_goal = 0
                self._stall_replan_progress = 0.0

        # ---- 2) goal + Local Horizon Subgoal ------------------------------
        first_goal = self.active_goal is None
        goal_switched = False
        if first_goal:
            self.active_goal = goal_xy.copy()
            self.latest_goal = goal_xy.copy()
            self.active_subgoal = project_local_horizon(rxy, goal_xy, cfg.local_horizon_m)
            self.stall_replans_for_goal = 0
            self._stall_replan_progress = 0.0
            goal_switch_reason = "initial"
        else:
            jump = float(np.linalg.norm(goal_xy - self.active_goal))
            if jump > cfg.goal_switch_threshold_m:
                goal_switched = True
                self.goal_switches += 1
                self.active_goal = goal_xy.copy()
                self.latest_goal = goal_xy.copy()
                self.active_subgoal = project_local_horizon(rxy, goal_xy, cfg.local_horizon_m)
                self.stall_replans_for_goal = 0
                self._stall_replan_progress = 0.0
                goal_switch_reason = "goal_switch"
            else:
                self.latest_goal = goal_xy.copy()
                new_sub, sub_changed, _ = next_local_subgoal(
                    rxy, goal_xy, self.active_subgoal, cfg.local_horizon_m,
                    cfg.subgoal_advance_radius_m, cfg.goal_switch_threshold_m)
                self.active_subgoal = new_sub
                goal_switch_reason = "subgoal_advance" if sub_changed else None
        raw_goal_dist = float(np.linalg.norm(goal_xy - rxy))
        self._trajectory_is_local_subgoal = bool(
            raw_goal_dist > cfg.local_horizon_m + 1e-9)
        subgoal_dist = (float(np.linalg.norm(self.active_subgoal - rxy))
                        if self.active_subgoal is not None else None)

        # ---- 3) LiDAR world points or RGB-D depth -> local 3D cloud ----
        cloud = self._build_step_cloud(
            raw_depth, tf_camera_to_episodic, float(min_depth),
            float(max_depth), fx, fy, rxy, lidar_points)
        self._last_cloud_low_points = (
            int(np.sum(cloud[:, 2] <= 0.50)) if len(cloud) else 0)
        self._accumulate_memory(cloud, rxy)
        tree = self._collision_tree(self.obstacle_memory)

        # ---- 4) current trajectory progress / checks ----------------------
        delta_theta = None
        look_pt = None
        forward_safe = self._forward_safe(rxy, yaw, tree)
        traj_blocked = False
        if self.trajectory_pts is not None and len(self.trajectory_pts) >= 2:
            s_near, dev = _project_to_polyline(
                rxy, self.trajectory_pts, self.trajectory_cum)
            self.progress = float(np.clip(max(self.progress, s_near),
                                          0.0, self.trajectory_length))
            self.deviation_m = float(dev)
            traj_blocked = self._trajectory_blocked(tree)
        else:
            self.progress = 0.0
            self.deviation_m = 0.0

        # Arrival at raw goal for frontier exploration (no premature stop for
        # navigate: BaseObjectNavPolicy decides mission STOP at stop_radius).
        if (not stop and raw_goal_dist <= cfg.arrival_tolerance_m):
            # Still synchronize the current cloud to SCAN (map update only).
            resp, _ = self._worker_step(rxy, yaw, cloud, None, False, n_steps)
            if resp.get("ok"):
                self._update_trajectory_from_resp(resp, is_new=False)
            self.arrival_count += 1
            self.blacklist_goal(goal_xy, n_steps, "arrived",
                                cfg.arrival_cooldown_steps, kind="arrived")
            self.trajectory_pts = None
            self.trajectory_3d = None
            self.trajectory_cum = None
            self.trajectory_length = 0.0
            self.active_goal = None
            self.active_subgoal = None
            self._escape_dir = None
            self._escape_steps = 0
            action = TURN_LEFT
            self.turn_memory_dir = None
            self.last_action = action
            self.action_window.append(action)
            self._remember_motion(n_steps, rxy, yaw, action)
            tele = self._telemetry(
                step=n_steps, action=action, status="arrived", arrived=True,
                needs_new_goal=True, step_start=step_start,
                goal_distance_m=raw_goal_dist, subgoal_distance_m=subgoal_dist,
                cloud_points=len(cloud), forward_safe=forward_safe,
                alternations=self._action_history_metrics()[0],
                lrl_windows=self._action_history_metrics()[1],
                window_len=len(self.window))
            self._last_telemetry = tele
            self.scan_step_ms_total += tele["scan_step_ms"]
            self.scan_step_ms_n += 1
            return NavResult(action=action, status="arrived", arrived=True,
                             needs_new_goal=True, telemetry=tele)

        # ---- 5) sliding-window oscillation / stall monitor -----------------
        prev_progress = float(self.progress)
        self.window.append(dict(step=n_steps, xy=rxy.copy(),
                                progress=float(self.progress),
                                prev_action=prev_action))
        if self.window and self.progress - self._stall_replan_progress > 0.50:
            self.stall_replans_for_goal = 0
            self._stall_replan_progress = self.progress
        alternations, lrl_windows, _ = self._action_history_metrics()
        net_disp = None
        arc_gain = None
        if len(self.window) >= 2:
            net_disp = float(np.linalg.norm(rxy - self.window[0]["xy"]))
            arc_gain = float(self.window[-1]["progress"] - self.window[0]["progress"])
        no_progress_window = (len(self.window) >= cfg.oscillation_window_steps and
                              net_disp is not None and arc_gain is not None and
                              arc_gain < cfg.min_arc_progress_m and
                              net_disp < cfg.min_net_displacement_m)
        oscillating = (len(self.window) >= cfg.min_window_actions and
                       alternations >= cfg.max_turn_alternations)
        stall_replan_reason = None
        force_blacklist = False
        force_escape_action = None
        if oscillating or no_progress_window:
            self.stall_events += 1
            if oscillating:
                self.oscillation_events += 1
            reason = "oscillation" if oscillating else "stall"
            if self.stall_replans_for_goal < cfg.max_stall_replans:
                self.stall_replans_for_goal += 1
                stall_replan_reason = f"{reason}_replan"
                self.window.clear()
                self.action_window.clear()
                self._stall_replan_progress = 0.0
            else:
                # Second stage: explore blacks out only this frontier (upper
                # chooses another); navigate does a pure-geometric escape turn.
                self.window.clear()
                self.action_window.clear()
                if not stop:
                    self.blacklist_goal(goal_xy, n_steps, reason,
                                        cfg.blacklist_cooldown_steps, kind="blacklist")
                    self.trajectory_pts = None
                    self.trajectory_3d = None
                    self.trajectory_cum = None
                    self.trajectory_length = 0.0
                    self.active_goal = None
                    self.active_subgoal = None
                    self._escape_dir = None
                    self._escape_steps = 0
                    force_blacklist = True
                else:
                    self._escape_dir = self._choose_escape_turn(rxy, yaw, tree)
                    self._escape_steps = 0
                    self.escape_events += 1
                    force_escape_action = int(self._escape_dir)
                    self.geometric_recovery_count += 1

        # ---- 6) persistent escape turn after forward blocked / oscillation --
        if not force_blacklist and self._escape_dir is not None:
            if self._forward_safe(rxy, yaw, tree):
                action = MOVE_FORWARD
                status = "escape_forward"
                self._escape_dir = None
                self._escape_steps = 0
                resp, _ = self._worker_step(rxy, yaw, cloud, None, False, n_steps)
                if resp.get("ok"):
                    self._update_trajectory_from_resp(resp, is_new=False)
                self.last_action = action
                self.action_window.append(action)
                self._remember_motion(n_steps, rxy, yaw, action)
                tele = self._telemetry(
                    step=n_steps, action=action, status=status,
                    step_start=step_start, goal_distance_m=raw_goal_dist,
                    subgoal_distance_m=subgoal_dist, cloud_points=len(cloud),
                    forward_safe=True, alternations=alternations,
                    lrl_windows=lrl_windows, window_len=len(self.window))
                self._last_telemetry = tele
                self.scan_step_ms_total += tele["scan_step_ms"]
                self.scan_step_ms_n += 1
                return NavResult(action=action, status=status, telemetry=tele)
            action = int(self._escape_dir)
            self._escape_steps += 1
            self.escape_turns += 1
            if self._escape_steps >= 8:
                # Full rotation without a clear forward probe: re-arm planning
                # (or blacklist for explore) on the next step rather than loop.
                if not stop:
                    self.blacklist_goal(goal_xy, n_steps, "escape_stuck",
                                        cfg.blacklist_cooldown_steps, kind="blacklist")
                    self.trajectory_pts = None
                    self.trajectory_3d = None
                    self.trajectory_cum = None
                    self.trajectory_length = 0.0
                    self.active_goal = None
                    self.active_subgoal = None
                    force_blacklist = True
                    status = "escape_stuck_blacklist"
                    action = TURN_LEFT
                self._escape_dir = None
                self._escape_steps = 0
                if not force_blacklist:
                    status = "escape_retry_turn"
            else:
                status = "escape_turn"
            if not force_blacklist:
                resp, _ = self._worker_step(rxy, yaw, cloud, None, False, n_steps)
                if resp.get("ok"):
                    self._update_trajectory_from_resp(resp, is_new=False)
                self.last_action = action
                self.action_window.append(action)
                self.turn_memory_dir = action if action in (TURN_LEFT, TURN_RIGHT) else self.turn_memory_dir
                self._remember_motion(n_steps, rxy, yaw, action)
                tele = self._telemetry(
                    step=n_steps, action=action, status=status,
                    step_start=step_start, goal_distance_m=raw_goal_dist,
                    subgoal_distance_m=subgoal_dist, cloud_points=len(cloud),
                    forward_safe=False, alternations=alternations,
                    lrl_windows=lrl_windows, net_disp=net_disp,
                    arc_gain=arc_gain, window_len=len(self.window))
                self._last_telemetry = tele
                self.scan_step_ms_total += tele["scan_step_ms"]
                self.scan_step_ms_n += 1
                return NavResult(action=action, status=status, telemetry=tele)
            else:
                # blacklist escape_stuck: still sync cloud once, then return.
                action = TURN_LEFT
                self.turn_memory_dir = action
                if force_escape_action is not None:
                    action = int(force_escape_action)

        # ---- 7) determine replan reason -----------------------------------
        plan_reason: Optional[str] = None
        if force_blacklist:
            # blacklist branch below will return action; no planning for goal.
            plan_reason = None
        elif force_escape_action is not None:
            # navigate oscillation escape: no requested plan this step
            plan_reason = None
        elif (not self._ever_planned) or self.trajectory_pts is None:
            plan_reason = "initial" if (not self._ever_planned) else "replan_retry"
        elif self_collision:
            plan_reason = "actual_collision"
        elif goal_switch_reason in ("initial", "goal_switch"):
            plan_reason = goal_switch_reason
        elif goal_switch_reason == "subgoal_advance":
            plan_reason = "subgoal_advance"
        elif traj_blocked:
            plan_reason = "trajectory_blocked"
        elif self.deviation_m > cfg.replan_deviation_m:
            plan_reason = "deviation"
        elif stall_replan_reason is not None:
            plan_reason = stall_replan_reason

        # Blacklist / oscillation escape actions still update the SCAN map.
        if force_blacklist or force_escape_action is not None:
            resp, _ = self._worker_step(rxy, yaw, cloud, None, False, n_steps)
            if resp.get("ok") and not force_blacklist:
                self._update_trajectory_from_resp(resp, is_new=False)
            if force_blacklist:
                action = TURN_LEFT
                status = "blacklisted"
                self.turn_memory_dir = None
                self.last_action = action
                self.action_window.append(action)
                self._remember_motion(n_steps, rxy, yaw, action)
                tele = self._telemetry(
                    step=n_steps, action=action, status=status,
                    needs_new_goal=True, blacklisted_goal=True,
                    step_start=step_start, goal_distance_m=raw_goal_dist,
                    subgoal_distance_m=subgoal_dist, cloud_points=len(cloud),
                    forward_safe=forward_safe, alternations=alternations,
                    lrl_windows=lrl_windows, net_disp=net_disp,
                    arc_gain=arc_gain, window_len=len(self.window))
                self._last_telemetry = tele
                self.scan_step_ms_total += tele["scan_step_ms"]
                self.scan_step_ms_n += 1
                return NavResult(action=action, status=status,
                                 needs_new_goal=True, blacklisted_goal=True,
                                 replanned=False, replan_reason=stall_replan_reason,
                                 telemetry=tele)
            else:
                action = int(force_escape_action)
                self._escape_turns_inc = True
                self.escape_turns += 1
                self.turn_memory_dir = action
                self.last_action = action
                self.action_window.append(action)
                self._remember_motion(n_steps, rxy, yaw, action)
                tele = self._telemetry(
                    step=n_steps, action=action, status="oscillation_escape",
                    step_start=step_start, goal_distance_m=raw_goal_dist,
                    subgoal_distance_m=subgoal_dist, cloud_points=len(cloud),
                    forward_safe=False, alternations=alternations,
                    lrl_windows=lrl_windows, net_disp=net_disp,
                    arc_gain=arc_gain, window_len=len(self.window),
                    replan_reason=stall_replan_reason)
                self._last_telemetry = tele
                self.scan_step_ms_total += tele["scan_step_ms"]
                self.scan_step_ms_n += 1
                return NavResult(action=action, status="oscillation_escape",
                                 replanned=False, replan_reason=stall_replan_reason,
                                 telemetry=tele)

        # ---- 8) synchronous SCAN planning / map update ---------------------
        request_replan = plan_reason is not None
        replanned_this_step = False
        replan_reason = None
        if request_replan:
            self.plan_count += 1
            self.scan_plan_calls += 1
            self.plan_reasons[plan_reason] += 1
            if plan_reason != "initial":
                self.replan_count += 1
                self.replan_reasons[plan_reason] += 1
            if plan_reason in ("initial", "goal_switch", "actual_collision"):
                self._escape_dir = None
                self._escape_steps = 0
        resp, wall_ms = self._worker_step(
            rxy, yaw, cloud,
            self.active_subgoal if request_replan else None,
            request_replan, n_steps)
        resp_ok = bool(resp.get("ok"))
        planned_new = bool(resp.get("planned"))
        plan_timeout = bool(resp.get("plan_timeout"))
        worker_error = not resp_ok or bool(resp.get("worker_error"))
        # Update local polyline from latest SCAN B-spline.
        loaded_new = False
        if resp_ok:
            loaded = self._update_trajectory_from_resp(resp, is_new=planned_new)
            loaded_new = bool(loaded)
            if not request_replan and loaded_new and resp.get("new_traj_this_step"):
                # SCAN's safety timer replanned after new 3D obstacle -> count.
                self.scan_auto_replan_count += 1
                self.plan_count += 1
                self.replan_count += 1
                self.plan_reasons["scan_auto_replan"] += 1
                self.replan_reasons["scan_auto_replan"] += 1
                replanned_this_step = True
                replan_reason = "scan_auto_replan"
                self.window.clear()
                self.action_window.clear()
        if request_replan:
            if planned_new and loaded_new:
                replanned_this_step = plan_reason != "initial"
                replan_reason = plan_reason if replanned_this_step else None
            else:
                # No new solution / timeout / planner error.
                if not plan_timeout:
                    self.unreachable_count += 1
                    self.scan_unreachable_count += 1
                if self_collision:
                    self.window.clear()
                    self.action_window.clear()
                if stop:
                    # Target navigation: never fall back to PointNav and never
                    # silently STOP.  Pure geometric turn / retry.
                    action = self._geometric_turn_action(rxy, yaw, tree)
                    status = "scan_unreachable_turn"
                    self.last_action = action
                    self.action_window.append(action)
                    self._remember_motion(n_steps, rxy, yaw, action)
                    tele = self._telemetry(
                        step=n_steps, action=action, status=status,
                        step_start=step_start, goal_distance_m=raw_goal_dist,
                        subgoal_distance_m=subgoal_dist, cloud_points=len(cloud),
                        forward_safe=forward_safe, alternations=alternations,
                        lrl_windows=lrl_windows, net_disp=net_disp,
                        arc_gain=arc_gain, window_len=len(self.window),
                        replan_plan_requested=True,
                        replan_reason=plan_reason)
                    self._last_telemetry = tele
                    self.scan_step_ms_total += tele["scan_step_ms"]
                    self.scan_step_ms_n += 1
                    return NavResult(action=action, status=status,
                                     replanned=False, replan_reason=plan_reason,
                                     telemetry=tele)
                # Explore frontier: cooldown-blacklist the goal and let the
                # upper layer select the next frontier.
                self.blacklist_goal(goal_xy, n_steps, plan_reason or "unreachable",
                                    cfg.blacklist_cooldown_steps, kind="blacklist")
                self.trajectory_pts = None
                self.trajectory_3d = None
                self.trajectory_cum = None
                self.trajectory_length = 0.0
                self.active_goal = None
                self.active_subgoal = None
                action = TURN_LEFT
                self.turn_memory_dir = None
                self.last_action = action
                self.action_window.append(action)
                self._remember_motion(n_steps, rxy, yaw, action)
                tele = self._telemetry(
                    step=n_steps, action=action, status="blacklisted",
                    needs_new_goal=True, blacklisted_goal=True,
                    step_start=step_start, goal_distance_m=raw_goal_dist,
                    subgoal_distance_m=subgoal_dist, cloud_points=len(cloud),
                    forward_safe=forward_safe, alternations=alternations,
                    lrl_windows=lrl_windows, net_disp=net_disp,
                    arc_gain=arc_gain, window_len=len(self.window),
                    replan_plan_requested=True,
                    replan_reason=plan_reason)
                self._last_telemetry = tele
                self.scan_step_ms_total += tele["scan_step_ms"]
                self.scan_step_ms_n += 1
                return NavResult(action=action, status="blacklisted",
                                 needs_new_goal=True, blacklisted_goal=True,
                                 replanned=False, replan_reason=plan_reason,
                                 telemetry=tele)

        # ---- 9) no trajectory available -> geometric recovery --------------
        if self.trajectory_pts is None or len(self.trajectory_pts) < 2:
            action = self._geometric_turn_action(rxy, yaw, tree)
            status = "scan_unavailable_turn"
            self.last_action = action
            self.action_window.append(action)
            self._remember_motion(n_steps, rxy, yaw, action)
            tele = self._telemetry(
                step=n_steps, action=action, status=status,
                step_start=step_start, goal_distance_m=raw_goal_dist,
                subgoal_distance_m=subgoal_dist, cloud_points=len(cloud),
                forward_safe=forward_safe, alternations=alternations,
                lrl_windows=lrl_windows, net_disp=net_disp,
                arc_gain=arc_gain, window_len=len(self.window),
                replan_plan_requested=request_replan,
                replan_reason=plan_reason)
            self._last_telemetry = tele
            self.scan_step_ms_total += tele["scan_step_ms"]
            self.scan_step_ms_n += 1
            return NavResult(action=action, status=status,
                             replanned=replanned_this_step,
                             replan_reason=replan_reason, telemetry=tele)

        # ---- 10) lookahead on continuous SCAN B-spline + hysteresis --------
        if loaded_new or request_replan:
            s_near, dev = _project_to_polyline(
                rxy, self.trajectory_pts, self.trajectory_cum)
            self.progress = float(np.clip(s_near if loaded_new else max(self.progress, s_near),
                                          0.0, self.trajectory_length))
            self.deviation_m = float(dev)
        total = float(self.trajectory_cum[-1]) if self.trajectory_cum is not None else 0.0
        s_look = min(total, self.progress + cfg.lookahead_m)
        look_pt = _point_at_arclength(self.trajectory_pts, self.trajectory_cum, s_look)
        if np.linalg.norm(look_pt - rxy) < 0.05 and total > 0:
            look_pt = _point_at_arclength(self.trajectory_pts, self.trajectory_cum, total)
        delta_theta = _wrap_angle(math.atan2(look_pt[1] - rxy[1],
                                             look_pt[0] - rxy[0]) - yaw)
        # Recompute forward safety on current cloud (could be stale if no tree).
        forward_safe = self._forward_safe(rxy, yaw, tree)
        action, status, memory_used = decide_lookahead_action(
            delta_theta, forward_safe, cfg, self.turn_memory_dir)
        if memory_used:
            self.turn_memory_uses += 1
        if action is None or status == "forward_blocked":
            self.forward_blocked_count += 1
            action = self._choose_escape_turn(rxy, yaw, tree)
            if self._escape_dir is None:
                self._escape_dir = action
                self._escape_steps = 0
                self.escape_events += 1
            self._escape_steps += 1
            self.escape_turns += 1
            self.turn_memory_dir = action
            status = "forward_blocked_turn"
        elif action in (TURN_LEFT, TURN_RIGHT):
            self.turn_memory_dir = action
            if status == "lookahead_turn" and memory_used:
                status = "lookahead_turn_memory"
        if replanned_this_step and status in ("lookahead_forward", "lookahead_turn",
                                              "lookahead_turn_memory"):
            status = "replanned_" + status
        if status == "lookahead_forward":
            self._escape_dir = None
            self._escape_steps = 0

        self.last_action = int(action)
        self.action_window.append(int(action))
        if self_collision:
            self.window.clear()
            self.action_window.clear()
            self.action_window.append(int(action))
        self._remember_motion(n_steps, rxy, yaw, int(action))
        status_extra = {}
        tele = self._telemetry(
            step=n_steps, action=int(action), status=status,
            arrived=False, needs_new_goal=False, blacklisted_goal=False,
            replanned=bool(replanned_this_step), replan_reason=replan_reason,
            delta_theta=delta_theta, lookahead_xy=look_pt,
            forward_safe=forward_safe, step_start=step_start,
            alternations=alternations, lrl_windows=lrl_windows,
            net_disp=net_disp, arc_gain=arc_gain, window_len=len(self.window),
            self_collision=self_collision, memory_used=memory_used,
            goal_distance_m=raw_goal_dist, subgoal_distance_m=subgoal_dist,
            cloud_points=len(cloud), trajectory_blocked=traj_blocked,
            replan_plan_requested=request_replan, extra=status_extra)
        self._last_telemetry = tele
        self.scan_step_ms_total += tele["scan_step_ms"]
        self.scan_step_ms_n += 1
        self._forward_safe_cache = forward_safe
        return NavResult(action=int(action), status=status,
                         replanned=bool(replanned_this_step),
                         replan_reason=replan_reason, telemetry=tele)


# Weak registry so atexit closes workers cleanly if a process exits without
# explicitly calling ScanPlannerNavigator.close().
_registry: "weakref.WeakSet[ScanPlannerNavigator]" = weakref.WeakSet()


def _close_all_navigators() -> None:
    for navigator in list(_registry):
        try:
            navigator.close()
        except Exception:
            pass


atexit.register(_close_all_navigators)
