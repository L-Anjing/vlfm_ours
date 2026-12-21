#!/usr/bin/env python3
"""Synchronous ROS 2 bridge worker for the N2 SCAN-Planner backend.

This process is launched by ``vlfm/navigation/scan_planner_adapter.py`` using
the system Python / ROS 2 Humble environment.  It owns a single isolated
``scan_planner_node`` subprocess (one per episode; restarting it guarantees a
clean 3D occupancy map, trajectory and FSM state) and speaks a simple
length-prefixed pickle protocol over stdin/stdout with the main VLFM process.

Each ``step`` request:
  1. publishes ``body_pose``, ``sensor_pose`` and the world-frame 3D cloud
     (``sensor_pose`` and ``cloud`` carry exactly the same header stamp so the
     planner's message_filters ExactTime synchronizer fires deterministically);
  2. blocks until the planner's synchronous occupancy ack
     (``grid_map/occupancy_ack``) is received;
  3. optionally publishes a goal on ``move_base_simple/goal``;
  4. advances the simulated ``/clock`` (planner timers are clock-driven in the
     workspace3 SCAN source adaptation) and blocks until a new
     ``planning/bspline`` message arrives or the timeout expires;
  5. returns the latest B-spline, status and timings.

Only ROS 2 / rclpy imports live here; the VLFM policy/adapter stays in the
project's Python 3.9 environment.
"""
import math
import os
import pickle
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

try:
    import yaml
except Exception:  # pragma: no cover
    yaml = None

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from builtin_interfaces.msg import Time as TimeMsg
from geometry_msgs.msg import PoseStamped, Vector3Stamped
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from scan_planner_msgs.msg import Bspline


HEADER = struct.Struct("<I")


def log(msg):
    sys.stderr.write(f"[scan_worker {os.getpid()}] {msg}\n")
    sys.stderr.flush()


def _read_exact(fd, n):
    chunks = []
    got = 0
    while got < n:
        b = os.read(fd, n - got)
        if not b:
            return None
        chunks.append(b)
        got += len(b)
    return b"".join(chunks)


def read_msg(fd):
    hdr = _read_exact(fd, HEADER.size)
    if hdr is None:
        return None
    (length,) = HEADER.unpack(hdr)
    payload = _read_exact(fd, length)
    if payload is None:
        return None
    return pickle.loads(payload)


def write_all(fd, data):
    view = memoryview(data)
    while view:
        n = os.write(fd, view)
        if n <= 0:
            raise BrokenPipeError("write failed")
        view = view[n:]


def write_msg(fd, obj):
    data = pickle.dumps(obj, protocol=4)
    write_all(fd, HEADER.pack(len(data)))
    write_all(fd, data)


def make_time(sec):
    sec = float(sec)
    s = int(math.floor(sec))
    ns = int(round((sec - s) * 1e9))
    if ns >= 1000000000:
        s += 1
        ns -= 1000000000
    return TimeMsg(sec=s, nanosec=ns)


def quat_from_yaw(yaw):
    return (0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw))


def odom_msg(x, y, z, yaw, vx, vy, stamp, frame_id, child_frame_id):
    msg = Odometry()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.child_frame_id = child_frame_id
    msg.pose.pose.position.x = float(x)
    msg.pose.pose.position.y = float(y)
    msg.pose.pose.position.z = float(z)
    qx, qy, qz, qw = quat_from_yaw(float(yaw))
    msg.pose.pose.orientation.x = qx
    msg.pose.pose.orientation.y = qy
    msg.pose.pose.orientation.z = qz
    msg.pose.pose.orientation.w = qw
    msg.twist.twist.linear.x = float(vx)
    msg.twist.twist.linear.y = float(vy)
    msg.twist.twist.linear.z = 0.0
    return msg


def default_params(body_height=0.44, radius=0.18, height=0.88):
    z_inflate = max(float(height) - float(body_height), float(body_height)) + 0.11
    return {
        "use_sim_time": True,
        "fsm.navi_mode": 1,
        "fsm.thresh_replan": 1.0e6,
        "fsm.thresh_no_replan": 0.1,
        "fsm.planning_horizon": 3.5,
        "fsm.emergency_time": 1.0,
        "fsm.fail_safe": True,
        "fsm.max_replan_fail_count": 1000000,
        "grid_map.resolution": 0.05,
        "grid_map.sliding_map_size_x": 10.0,
        "grid_map.sliding_map_size_y": 10.0,
        "grid_map.sliding_map_size_z": 5.0,
        "grid_map.local_update_range_x": 5.0,
        "grid_map.local_update_range_y": 5.0,
        "grid_map.local_update_range_z": 2.5,
        "grid_map.map_sliding_en": True,
        "grid_map.map_sliding_thresh": 0.2,
        "grid_map.double_cylinder_radius": float(radius),
        "grid_map.double_cylinder_offset": 0.0,
        "grid_map.body_height": float(body_height),
        "grid_map.obstacles_inflation_z_up": float(z_inflate),
        "grid_map.obstacles_inflation_z_down": float(z_inflate),
        "grid_map.frame_id": "world",
        "grid_map.sliding_map_frame_id": "world",
        "grid_map.ground_height": 0.0,
        "grid_map.sensor_type": "lidar",
        "grid_map.cloud_is_world": True,
        "grid_map.need_extrinsic": False,
        "grid_map.sync_cloud_pose": True,
        "grid_map.cx": 321.04638671875,
        "grid_map.cy": 243.44969177246094,
        "grid_map.fx": 387.229248046875,
        "grid_map.fy": 387.229248046875,
        "grid_map.depth_filter_maxdist": 3.0,
        "grid_map.depth_filter_mindist": 0.3,
        "grid_map.depth_filter_margin": 1,
        "grid_map.k_depth_scaling_factor": 1000.0,
        "grid_map.skip_pixel": 2,
        "grid_map.p_hit": 0.85,
        "grid_map.p_miss": 0.30,
        "grid_map.p_min": 0.12,
        "grid_map.p_max": 0.98,
        "grid_map.p_occ": 0.80,
        "grid_map.max_ray_length": 5.0,
        "grid_map.vis_height": 0.3,
        "grid_map.show_occ_time": False,
        "manager.max_vel": 0.75,
        "manager.max_acc": 0.5,
        "manager.max_jerk": 4.0,
        "manager.control_points_distance": 0.2,
        "manager.feasibility_tolerance": 0.5,
        "manager.planning_horizon": 3.5,
        "optimization.lambda_smooth": 1.0,
        "optimization.lambda_collision": 1.0,
        "optimization.lambda_feasibility": 0.1,
        "optimization.lambda_fitness": 1.0,
        "optimization.dist0": 0.2,
        "optimization.max_vel": 0.75,
        "optimization.max_acc": 0.5,
        "optimization.order": 3,
    }


def write_params_file(path, params):
    if yaml is not None:
        with open(path, "w") as f:
            yaml.safe_dump({"scan_planner_node": {"ros__parameters": params}}, f,
                           sort_keys=False)
        return
    with open(path, "w") as f:
        f.write("scan_planner_node:\n  ros__parameters:\n")
        for k, v in params.items():
            if isinstance(v, bool):
                s = "true" if v else "false"
            elif isinstance(v, str):
                s = '"' + v.replace('"', '\\"') + '"'
            else:
                s = repr(float(v)) if isinstance(v, float) else str(v)
            f.write(f"    {k}: {s}\n")


class BridgeNode(Node):
    def __init__(self):
        super().__init__("vlfm_scan_bridge")
        self.clock_pub = self.create_publisher(Clock, "/clock", 10)
        self.body_pub = self.create_publisher(Odometry, "body_pose", qos_profile_sensor_data)
        self.sensor_pub = self.create_publisher(Odometry, "sensor_pose", qos_profile_sensor_data)
        self.cloud_pub = self.create_publisher(PointCloud2, "cloud", qos_profile_sensor_data)
        self.goal_pub = self.create_publisher(PoseStamped, "move_base_simple/goal", 1)
        self.bspline_sub = self.create_subscription(
            Bspline, "planning/bspline", self._on_bspline, 10)
        self.ack_sub = self.create_subscription(
            Vector3Stamped, "grid_map/occupancy_ack", self._on_ack, 10)
        self.ack_count = 0
        self.bspline_seq = 0
        self.latest_bspline = None

    def _on_ack(self, msg):
        self.ack_count = max(self.ack_count, int(round(float(msg.vector.x))))

    def _on_bspline(self, msg):
        pos_pts = [[float(p.x), float(p.y), float(p.z)] for p in msg.pos_pts]
        knots = [float(k) for k in msg.knots]
        self.bspline_seq += 1
        start_sec = float(msg.start_time.sec) + 1e-9 * float(msg.start_time.nanosec)
        self.latest_bspline = {
            "seq": int(self.bspline_seq),
            "traj_id": int(msg.traj_id),
            "order": int(msg.order),
            "knots": knots,
            "pos_pts": pos_pts,
            "start_time": start_sec,
        }

    def publish_clock(self, sim_time):
        msg = Clock()
        msg.clock = make_time(sim_time)
        self.clock_pub.publish(msg)

    def spin_for(self, seconds):
        end = time.monotonic() + float(seconds)
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.004)

    def spin_once(self, timeout=0.004):
        rclpy.spin_once(self, timeout_sec=timeout)


class ScanWorker:
    def __init__(self):
        self.node = None
        self.planner_proc = None
        self.planner_log = None
        self.params_path = None
        self.sim_time = 10.0
        self.body_height = 0.44
        self.camera_height = 0.88
        self.prev_pose = None
        self.initialized = False
        self.ack_timeout_s = 1.0
        self.plan_timeout_s = 1.5

    def init(self, req):
        t0 = time.perf_counter()
        scan_root = Path(req.get("scan_root", "")).resolve()
        log_dir = Path(req.get("log_dir", "/tmp")).resolve()
        log_dir.mkdir(parents=True, exist_ok=True)
        self.sim_time = float(req.get("sim_start", 10.0))
        self.body_height = float(req.get("body_height", 0.44))
        self.camera_height = float(req.get("camera_height", 0.88))
        self.ack_timeout_s = float(req.get("ack_timeout_s", 1.0))
        self.plan_timeout_s = float(req.get("plan_timeout_s", 1.5))
        exe = scan_root / "install/scan_planner/lib/scan_planner/scan_planner_node"
        if not exe.exists():
            raise RuntimeError(f"SCAN planner executable missing: {exe}")
        params = default_params(self.body_height,
                                req.get("robot_radius", 0.18),
                                req.get("robot_height", 0.88))
        params.update(req.get("params", {}) or {})
        tag = f"{os.getpid()}"
        self.params_path = log_dir / f"scan_params_{tag}.yaml"
        write_params_file(self.params_path, params)
        p_log_path = log_dir / f"scan_planner_{tag}.log"
        self.planner_log = open(p_log_path, "a", buffering=1)
        cmd = [str(exe), "--ros-args", "--params-file", str(self.params_path)]
        log("starting planner: " + " ".join(cmd))
        self.planner_proc = subprocess.Popen(
            cmd, stdout=self.planner_log, stderr=subprocess.STDOUT,
            start_new_session=True, env=os.environ.copy())

        rclpy.init(args=None)
        self.node = BridgeNode()

        deadline = time.monotonic() + 15.0
        connected = False
        while time.monotonic() < deadline:
            if self.planner_proc.poll() is not None:
                raise RuntimeError(
                    f"scan_planner_node exited early rc={self.planner_proc.returncode}; "
                    f"see {p_log_path}")
            self.node.spin_once(0.05)
            try:
                pubs_ok = (self.node.body_pub.get_subscription_count() > 0 and
                           self.node.sensor_pub.get_subscription_count() > 0 and
                           self.node.cloud_pub.get_subscription_count() > 0 and
                           self.node.goal_pub.get_subscription_count() > 0)
                planner_pubs = (self.node.count_publishers("planning/bspline") > 0 and
                                self.node.count_publishers("grid_map/occupancy_ack") > 0)
            except Exception:
                pubs_ok = False
                planner_pubs = False
            if pubs_ok and planner_pubs:
                connected = True
                break
        if not connected:
            raise RuntimeError("timed out waiting for scan_planner_node connections")

        # Advance the clock a few times so clock-driven timers start cleanly.
        for k in range(3):
            self.node.publish_clock(self.sim_time)
            self.node.spin_once(0.03)
        self.node.spin_for(0.08)
        self.initialized = True
        return {
            "ok": True,
            "worker_pid": int(os.getpid()),
            "planner_pid": int(self.planner_proc.pid),
            "startup_ms": float((time.perf_counter() - t0) * 1000.0),
            "params_path": str(self.params_path),
            "planner_log": str(p_log_path),
            "planner_alive": self.planner_proc.poll() is None,
        }

    def _planner_alive(self):
        return self.planner_proc is not None and self.planner_proc.poll() is None

    def _latest_payload(self):
        b = self.node.latest_bspline if self.node is not None else None
        if not b:
            return {
                "traj_seq": 0, "traj_id": -1, "order": 3,
                "knots": [], "pos_pts": [], "start_time": 0.0,
            }
        return {
            "traj_seq": int(b["seq"]),
            "traj_id": int(b["traj_id"]),
            "order": int(b["order"]),
            "knots": list(b["knots"]),
            "pos_pts": [list(p) for p in b["pos_pts"]],
            "start_time": float(b["start_time"]),
        }

    def step(self, req):
        t0 = time.perf_counter()
        resp = {
            "ok": False, "error": None,
            "ack_timeout": False, "plan_timeout": False,
            "cloud_empty": False, "map_ms": 0.0, "plan_ms": 0.0,
            "step_ms": 0.0, "planned": False, "new_traj_this_step": False,
            "plan_requested": bool(req.get("request_replan", False)),
            "planner_alive": self._planner_alive(),
        }
        if not self.initialized or self.node is None:
            resp["error"] = "worker not initialized"
            return resp
        if not self._planner_alive():
            resp["error"] = "planner process is not alive"
            return resp

        pose = req["pose"]  # [x, y, heading]
        x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
        dt = float(req.get("dt", 0.08))
        dt = min(max(dt, 0.005), 1.0)
        cloud = np.asarray(req.get("cloud", np.zeros((0, 3), np.float32)),
                           dtype=np.float32).reshape(-1, 3)
        goal = req.get("goal")
        request_replan = bool(req.get("request_replan", False))
        step_start_seq = int(self.node.bspline_seq)
        prev_ack = int(self.node.ack_count)

        stamp = make_time(self.sim_time)
        if self.prev_pose is None:
            vx = vy = 0.0
        else:
            px, py, _ = self.prev_pose
            vx = (x - px) / dt
            vy = (y - py) / dt
            vmax = 1.5
            vn = math.hypot(vx, vy)
            if vn > vmax:
                vx, vy = vx / vn * vmax, vy / vn * vmax
        self.prev_pose = (x, y, yaw)

        # 1) Pose + world cloud sync (same stamp for message_filters ExactTime).
        self.node.body_pub.publish(
            odom_msg(x, y, self.body_height, yaw, vx, vy, stamp,
                     "world", "base_link"))
        self.node.sensor_pub.publish(
            odom_msg(x, y, self.camera_height, yaw, vx, vy, stamp,
                     "world", "depth_camera"))
        if len(cloud) > 0:
            from std_msgs.msg import Header
            header = Header()
            header.stamp = stamp
            header.frame_id = "world"
            pc = point_cloud2.create_cloud_xyz32(header, cloud.astype(np.float32))
            self.node.cloud_pub.publish(pc)
        else:
            resp["cloud_empty"] = True

        t_map0 = time.perf_counter()
        if len(cloud) > 0:
            deadline = time.monotonic() + self.ack_timeout_s
            got_ack = False
            attempts = 0
            while time.monotonic() < deadline:
                self.node.spin_once(0.004)
                if int(self.node.ack_count) > prev_ack:
                    got_ack = True
                    break
                # Retry the exact-time pair once if it was somehow dropped.
                if (not got_ack and attempts == 0 and
                        time.monotonic() - t_map0 > 0.35):
                    attempts = 1
                    self.node.sensor_pub.publish(
                        odom_msg(x, y, self.camera_height, yaw, vx, vy, stamp,
                                 "world", "depth_camera"))
                    self.node.cloud_pub.publish(pc)
            if not got_ack:
                resp["ack_timeout"] = True
        resp["map_ms"] = float((time.perf_counter() - t_map0) * 1000.0)

        # 2) Optional goal request.
        seq_after_map = int(self.node.bspline_seq)
        if request_replan and goal is not None:
            goal_msg = PoseStamped()
            goal_msg.header.stamp = stamp
            goal_msg.header.frame_id = "world"
            goal_msg.pose.position.x = float(goal[0])
            goal_msg.pose.position.y = float(goal[1])
            goal_msg.pose.position.z = float(self.body_height)
            gyaw = math.atan2(float(goal[1]) - y, float(goal[0]) - x)
            gqx, gqy, gqz, gqw = quat_from_yaw(gyaw)
            goal_msg.pose.orientation.x = gqx
            goal_msg.pose.orientation.y = gqy
            goal_msg.pose.orientation.z = gqz
            goal_msg.pose.orientation.w = gqw
            self.node.goal_pub.publish(goal_msg)

        # 3) Advance simulated clock; clock-driven planner timers fire now.
        self.sim_time += dt
        self.node.publish_clock(self.sim_time)
        t_plan0 = time.perf_counter()
        target_seq = seq_after_map if request_replan else step_start_seq
        last_pump = time.monotonic()
        deadline = time.monotonic() + (self.plan_timeout_s if request_replan else 0.015)
        got_new = False
        while True:
            self.node.spin_once(0.004)
            if request_replan and int(self.node.bspline_seq) > target_seq:
                got_new = True
                break
            now = time.monotonic()
            if not request_replan:
                if now >= deadline:
                    break
            else:
                if now >= deadline:
                    break
                if now - last_pump > 0.035:
                    # Pump small simulated-clock ticks to let the FSM retry.
                    self.sim_time += 0.011
                    self.node.publish_clock(self.sim_time)
                    last_pump = now
        resp["plan_ms"] = float((time.perf_counter() - t_plan0) * 1000.0)
        resp["planned"] = bool(request_replan and got_new)
        if request_replan and not got_new:
            resp["plan_timeout"] = True
        resp["new_traj_this_step"] = bool(int(self.node.bspline_seq) > step_start_seq)
        payload = self._latest_payload()
        resp.update(payload)
        resp["sim_time"] = float(self.sim_time)
        resp["ok"] = True
        resp["planner_alive"] = self._planner_alive()
        resp["step_ms"] = float((time.perf_counter() - t0) * 1000.0)
        return resp

    def close(self):
        try:
            if self.node is not None:
                self.node.destroy_node()
        except Exception:
            pass
        try:
            if self.initialized:
                rclpy.shutdown()
        except Exception:
            pass
        if self.planner_proc is not None:
            try:
                if self.planner_proc.poll() is None:
                    os.killpg(os.getpgid(self.planner_proc.pid), signal.SIGTERM)
                    for _ in range(40):
                        if self.planner_proc.poll() is not None:
                            break
                        time.sleep(0.02)
                    if self.planner_proc.poll() is None:
                        os.killpg(os.getpgid(self.planner_proc.pid), signal.SIGKILL)
            except Exception as e:
                log(f"close planner error: {e}")
            self.planner_proc = None
        try:
            if self.planner_log is not None:
                self.planner_log.close()
        except Exception:
            pass


def main():
    in_fd = sys.stdin.fileno()
    out_fd = sys.stdout.fileno()
    worker = ScanWorker()
    try:
        while True:
            req = read_msg(in_fd)
            if req is None:
                break
            cmd = req.get("cmd", "step")
            if cmd == "init":
                try:
                    resp = worker.init(req)
                except Exception as e:
                    resp = {"ok": False, "error": repr(e)}
                write_msg(out_fd, resp)
                if not resp.get("ok"):
                    break
            elif cmd == "step":
                try:
                    resp = worker.step(req)
                except Exception as e:
                    resp = {"ok": False, "error": repr(e),
                            "ack_timeout": False, "plan_timeout": False,
                            "planned": False, "new_traj_this_step": False,
                            "traj_seq": 0}
                write_msg(out_fd, resp)
            elif cmd == "close":
                try:
                    write_msg(out_fd, {"ok": True})
                except Exception:
                    pass
                break
            else:
                write_msg(out_fd, {"ok": False, "error": f"unknown cmd {cmd}"})
    finally:
        worker.close()


if __name__ == "__main__":
    main()
