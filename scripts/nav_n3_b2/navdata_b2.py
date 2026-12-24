"""N3-B2 paths layered on the frozen N3 data helpers (no historical writes)."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nav_n3"))
from navdata import (  # noqa: E402
    root, old, manifest, tasks, cfgfile, fixture, fixturedata, cfg, sim,
    agent, pc, cam, fx, hist, setup, newmap, pose, observe, footprint,
    rows, record, frames, read, sha,
)

B2_BASE = root / "runtime/nav_n3_b2"
B2_DEST = root / "results/nav_backend_n3b2"
B2_GROUPS = ["N3_B2"]


def path(g, i):
    return B2_BASE / "runs" / g / f"task_{i:02d}"


def data(g, i):
    return B2_BASE / "replay" / f"{g}_{i}.bin"


def low_surface(raw_depth, robot_pose, low=0.10):
    """RGB-D surface endpoints below the frozen ObstacleMap height band.

    Used only as a planner-local collision-safety layer; never written into
    the upstream ObstacleMap or Frontier map.  Dense stride-2 sampling keeps
    thin low obstacle legs/edges that can fall between coarse samples while
    visible in the lower camera frustum (before entering the near blind zone).
    """
    x, y, h = robot_pose
    co, si = np.cos(h), np.sin(h)
    z = np.asarray(raw_depth).squeeze()[::2, ::2]
    d = z * (cam.max_depth - cam.min_depth) + cam.min_depth
    j = (cam.width / 2 - np.arange(0, cam.width, 2)) / fx
    height = cam.position[1] + d * ((cam.height / 2 - np.arange(0, cam.height, 2)) / fx)[:, None]
    hit = (z > 0) & (z < 1) & (height >= low) & (height < float(pc.min_obstacle_height))
    end = np.rint(np.stack([
        500 - 20 * (y + d[hit] * (si + co * j[np.where(hit)[1]])),
        500 + 20 * (x + d[hit] * (co - si * j[np.where(hit)[1]])),
    ], -1)).astype(int)
    if len(end) == 0:
        return np.empty(0, np.int64)
    u, v = end.T
    ok = (u >= 0) & (u < 1000) & (v >= 0) & (v < 1000)
    return np.unique(v[ok] * 1000 + u[ok]).astype(np.int64)


def b2_path(g, i):
    return path(g, i)


def b2_data(g, i):
    return data(g, i)
