"""Shared Multi-Target Continuous Exploration (No-STOP) wrapper & offline GT evaluator.

Opt-in strictly via ``VLFM_MULTITARGET_NO_STOP=1`` (default OFF so single-object
G0/G1/G2/G3 behavior remains 100% untouched).

Online wrapper (zero GT):
  1. Accepts detections passing standard VLFM detector + MobileSAM + 3D depth cloud check.
  2. Never emits early STOP and never enters the 0.1 m single-object approach loop.
  3. Deduplicates accepted 3D centroids within ``merge_radius_m`` (1.0 m Euclidean).
  4. Applies post-discovery local suppression (1.0 m radius) to spatial uncertainty
     ``U_sp`` / local re-obs triggers (and ``ValueMap`` / frontiers for M-G0).

Offline GT evaluator:
  - Strict 1-to-1 Hungarian matching (``scipy.optimize.linear_sum_assignment``)
    within ``1.0 m`` Euclidean distance to same-floor GT 3D AABB surface.
  - Computes MT-AUC (step-based & path-normalized), Recall@100/250/500, Avg Unique TP,
    Precision, F1, FP/ep, TTFD, Steps/TP, Meters/TP, and per-step recall curves.
"""
from dataclasses import asdict, dataclass
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class RegisteredInstance:
    instance_id: int
    centroid_3d: np.ndarray  # episodic (x, y, z)
    discovery_step: int
    last_seen_step: int
    hits: int = 1
    max_conf: float = 0.0
    discovery_path_m: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "instance_id": int(self.instance_id),
            "centroid_3d": [round(float(v), 4) for v in self.centroid_3d],
            "discovery_step": int(self.discovery_step),
            "last_seen_step": int(self.last_seen_step),
            "hits": int(self.hits),
            "max_conf": round(float(self.max_conf), 4),
            "discovery_path_m": round(float(self.discovery_path_m), 4),
        }


class MultiTargetSearchWrapper:
    """Shared online No-STOP multi-target discovery & local suppression wrapper."""

    def __init__(
        self,
        merge_radius_m: float = 1.0,
        suppress_radius_m: float = 1.0,
        budget_steps: int = 500,
    ) -> None:
        self.merge_radius_m = float(merge_radius_m)
        self.suppress_radius_m = float(suppress_radius_m)
        self.budget_steps = int(budget_steps)
        self.reset()

    @classmethod
    def from_env(cls) -> Optional["MultiTargetSearchWrapper"]:
        flag = os.environ.get("VLFM_MULTITARGET_NO_STOP", "0").strip().lower()
        if flag not in ("1", "true", "yes", "on"):
            return None
        merge_r = float(os.environ.get("VLFM_MT_MERGE_RADIUS_M", "1.0"))
        supp_r = float(os.environ.get("VLFM_MT_SUPPRESS_RADIUS_M", "1.0"))
        budget = int(os.environ.get("VLFM_MT_BUDGET_STEPS", "500"))
        return cls(merge_radius_m=merge_r, suppress_radius_m=supp_r, budget_steps=budget)

    def reset(self) -> None:
        self.instances: List[RegisteredInstance] = []
        self._next_id: int = 0
        self.total_accepted_detections: int = 0
        self.merged_detections: int = 0
        self._cum_path_m: float = 0.0
        self._last_xy: Optional[np.ndarray] = None
        self.discovery_events: List[Dict[str, Any]] = []

    def update_odometry(self, robot_xy: Sequence[float]) -> float:
        xy = np.asarray(robot_xy, dtype=float).reshape(2)
        if self._last_xy is not None:
            self._cum_path_m += float(np.linalg.norm(xy - self._last_xy))
        self._last_xy = xy.copy()
        return self._cum_path_m

    def register_accepted_cloud(
        self,
        cloud_xyz: np.ndarray,
        step: int,
        conf: float = 1.0,
    ) -> Tuple[Optional[int], bool]:
        """Register or spatially deduplicate (<= merge_radius_m) an accepted 3D cloud."""
        arr = np.asarray(cloud_xyz, dtype=float)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 3:
            return None, False
        pts = arr[:, :3]
        finite = np.all(np.isfinite(pts), axis=1)
        pts = pts[finite]
        if len(pts) == 0:
            return None, False

        centroid = np.median(pts, axis=0)
        self.total_accepted_detections += 1

        best_inst: Optional[RegisteredInstance] = None
        best_dist = float("inf")
        for inst in self.instances:
            d = float(np.linalg.norm(centroid - inst.centroid_3d))
            if d <= self.merge_radius_m and d < best_dist:
                best_dist = d
                best_inst = inst

        if best_inst is not None:
            n = best_inst.hits
            best_inst.centroid_3d = (best_inst.centroid_3d * n + centroid) / float(n + 1)
            best_inst.hits = n + 1
            best_inst.last_seen_step = int(step)
            best_inst.max_conf = max(best_inst.max_conf, float(conf))
            self.merged_detections += 1
            return best_inst.instance_id, False

        inst = RegisteredInstance(
            instance_id=self._next_id,
            centroid_3d=centroid.copy(),
            discovery_step=int(step),
            last_seen_step=int(step),
            hits=1,
            max_conf=float(conf),
            discovery_path_m=float(self._cum_path_m),
        )
        self._next_id += 1
        self.instances.append(inst)
        self.discovery_events.append(inst.to_dict())
        return inst.instance_id, True

    def suppressed_centers_xy(self) -> List[np.ndarray]:
        return [inst.centroid_3d[:2].copy() for inst in self.instances]

    def apply_post_discovery_suppression(
        self,
        spatial_map: Any = None,
        value_map: Any = None,
        nbv_planner: Any = None,
    ) -> None:
        """Suppress U_sp / re-obs triggers (and ValueMap for M-G0) within 1.0 m."""
        centers = self.suppressed_centers_xy()
        if not centers:
            return

        if nbv_planner is not None and hasattr(nbv_planner, "set_discovered_suppression"):
            nbv_planner.set_discovered_suppression(centers, self.suppress_radius_m)

        if spatial_map is not None:
            ppm = float(spatial_map.ppm)
            origin = int(spatial_map.origin)
            size = int(spatial_map.size)
            rad_cells = int(math.ceil(self.suppress_radius_m * ppm))
            for cx, cy in centers:
                rc = spatial_map.xy_to_rc((cx, cy))
                r0, r1 = max(0, rc[0] - rad_cells), min(size, rc[0] + rad_cells + 1)
                c0, c1 = max(0, rc[1] - rad_cells), min(size, rc[1] + rad_cells + 1)
                if r0 >= r1 or c0 >= c1:
                    continue
                rr, cc = np.mgrid[r0:r1, c0:c1]
                wx = (rr - origin) / ppm
                wy = (origin - cc) / ppm
                mask = ((wx - cx) ** 2 + (wy - cy) ** 2) <= (self.suppress_radius_m ** 2)
                spatial_map._b_sp[r0:r1, c0:c1][mask] = 1.0

        if value_map is not None and hasattr(value_map, "_value_map"):
            vmap = value_map._value_map
            ppm = float(getattr(value_map, "pixels_per_meter", 20.0))
            origin_arr = getattr(value_map, "_episode_pixel_origin", None)
            size = int(vmap.shape[0])
            origin = int(np.ravel(origin_arr)[0]) if origin_arr is not None else size // 2
            rad_cells = int(math.ceil(self.suppress_radius_m * ppm))
            for cx, cy in centers:
                cr = int(round(cx * ppm + origin))
                cc0 = int(round(origin - cy * ppm))
                r0, r1 = max(0, cr - rad_cells), min(size, cr + rad_cells + 1)
                c0, c1 = max(0, cc0 - rad_cells), min(size, cc0 + rad_cells + 1)
                if r0 >= r1 or c0 >= c1:
                    continue
                rr, cc = np.mgrid[r0:r1, c0:c1]
                wx = (rr - origin) / ppm
                wy = (origin - cc) / ppm
                mask = ((wx - cx) ** 2 + (wy - cy) ** 2) <= (self.suppress_radius_m ** 2)
                if vmap.ndim == 3:
                    vmap[r0:r1, c0:c1, :][mask] = 0.0
                else:
                    vmap[r0:r1, c0:c1][mask] = 0.0

    def filter_frontiers(self, frontiers: np.ndarray) -> np.ndarray:
        """Filter out frontiers within suppress_radius_m of registered instances (for M-G0)."""
        frs = np.asarray(frontiers, dtype=float).reshape(-1, 2)
        if len(frs) == 0 or not self.instances:
            return frs
        centers = np.asarray(self.suppressed_centers_xy(), dtype=float).reshape(-1, 2)
        dists = np.linalg.norm(frs[:, None, :] - centers[None, :, :], axis=2)
        keep = np.all(dists > self.suppress_radius_m, axis=1)
        if np.any(keep):
            return frs[keep]
        return frs

    def summary_dict(self) -> Dict[str, Any]:
        return {
            "multitarget_no_stop": True,
            "n_registered_instances": len(self.instances),
            "total_accepted_detections": int(self.total_accepted_detections),
            "merged_detections": int(self.merged_detections),
            "registered_instances": [inst.to_dict() for inst in self.instances],
        }


def point_to_aabb_distance_3d(
    point_xyz: Sequence[float],
    aabb_center: Sequence[float],
    aabb_sizes: Optional[Sequence[float]] = None,
) -> float:
    """Euclidean distance from 3D point to 3D AABB surface (0.0 if inside)."""
    p = np.asarray(point_xyz, dtype=float).reshape(3)
    c = np.asarray(aabb_center, dtype=float).reshape(3)
    if aabb_sizes is None:
        return float(np.linalg.norm(p - c))
    half = np.maximum(np.asarray(aabb_sizes, dtype=float).reshape(3) * 0.5, 0.0)
    clamped = np.clip(p, c - half, c + half)
    return float(np.linalg.norm(p - clamped))


def evaluate_multitarget_episode(
    registered_instances: Sequence[Dict[str, Any]],
    gt_instances: Sequence[Dict[str, Any]],
    match_radius_m: float = 1.0,
    budget_steps: int = 500,
    total_steps: int = 500,
    total_path_m: float = 0.0,
    coord_key: str = "centroid_3d",
) -> Dict[str, Any]:
    """Strict 1-to-1 Hungarian multi-target GT evaluation for a single episode.

    Each entry in ``registered_instances`` has ``coord_key`` (3D coords in same
    frame as GT), ``discovery_step`` (0-indexed), and optional ``discovery_path_m``.
    Each entry in ``gt_instances`` has ``object_id``, ``center_3d``, and optional
    ``aabb_sizes_3d``.
    """
    n_reg = len(registered_instances)
    n_gt = len(gt_instances)
    B = max(1, int(budget_steps))

    matches: List[Dict[str, Any]] = []
    matched_reg_idx = set()
    matched_gt_idx = set()

    if n_reg > 0 and n_gt > 0:
        BIG = 1e6
        cost = np.full((n_reg, n_gt), BIG, dtype=np.float64)
        raw_d = np.full((n_reg, n_gt), float("inf"), dtype=np.float64)
        for i, reg in enumerate(registered_instances):
            p = reg[coord_key]
            for j, gt in enumerate(gt_instances):
                d = point_to_aabb_distance_3d(p, gt["center_3d"], gt.get("aabb_sizes_3d"))
                raw_d[i, j] = d
                if d <= match_radius_m:
                    cost[i, j] = d
        row_ind, col_ind = linear_sum_assignment(cost)
        for i, j in zip(row_ind.tolist(), col_ind.tolist()):
            if raw_d[i, j] <= match_radius_m:
                matched_reg_idx.add(i)
                matched_gt_idx.add(j)
                matches.append(
                    {
                        "reg_idx": i,
                        "reg_instance_id": int(registered_instances[i].get("instance_id", i)),
                        "gt_idx": j,
                        "gt_object_id": int(gt_instances[j].get("object_id", j)),
                        "distance_m": round(float(raw_d[i, j]), 4),
                        "discovery_step": int(registered_instances[i]["discovery_step"]),
                        "discovery_path_m": float(registered_instances[i].get("discovery_path_m", 0.0)),
                    }
                )

    matches.sort(key=lambda m: m["discovery_step"])
    n_tp = len(matches)
    n_fp = n_reg - n_tp

    # Per-step cumulative TP curve N_TP(t) for t = 1..B (instance found at step d counts for t >= d + 1)
    disc_steps = [m["discovery_step"] for m in matches]
    disc_paths = [m["discovery_path_m"] for m in matches]
    tp_curve = np.zeros(B, dtype=np.int32)
    for d_s in disc_steps:
        if 0 <= d_s < B:
            tp_curve[d_s:] += 1

    if n_gt > 0:
        recall_curve = (tp_curve.astype(np.float64) / float(n_gt)).tolist()
        mt_auc = float(np.mean(recall_curve))
        recall_100 = float(tp_curve[min(99, B - 1)] / float(n_gt))
        recall_250 = float(tp_curve[min(249, B - 1)] / float(n_gt))
        recall_500 = float(tp_curve[B - 1] / float(n_gt))
        if total_path_m > 1e-6:
            mt_auc_dist = float(
                sum(max(0.0, total_path_m - p_m) / total_path_m for p_m in disc_paths) / float(n_gt)
            )
        else:
            mt_auc_dist = 0.0
    else:
        recall_curve = [0.0] * B
        mt_auc = 0.0
        mt_auc_dist = 0.0
        recall_100 = 0.0
        recall_250 = 0.0
        recall_500 = 0.0

    precision = float(n_tp / n_reg) if n_reg > 0 else 0.0
    f1 = (2.0 * precision * recall_500 / (precision + recall_500)) if (precision + recall_500) > 0 else 0.0
    ttfd = int(min(disc_steps)) if disc_steps else B
    steps_per_tp = float(total_steps / n_tp) if n_tp > 0 else None
    meters_per_tp = float(total_path_m / n_tp) if n_tp > 0 else None

    fp_records = [
        {
            "reg_idx": i,
            "reg_instance_id": int(registered_instances[i].get("instance_id", i)),
            "discovery_step": int(registered_instances[i]["discovery_step"]),
            "centroid": registered_instances[i][coord_key],
        }
        for i in range(n_reg)
        if i not in matched_reg_idx
    ]

    return {
        "n_gt": int(n_gt),
        "n_registered": int(n_reg),
        "n_tp": int(n_tp),
        "n_fp": int(n_fp),
        "mt_auc": round(mt_auc, 6),
        "mt_auc_dist": round(mt_auc_dist, 6),
        "recall_100": round(recall_100, 6),
        "recall_250": round(recall_250, 6),
        "recall_500": round(recall_500, 6),
        "precision": round(precision, 6),
        "f1": round(f1, 6),
        "ttfd": int(ttfd),
        "steps_per_tp": round(steps_per_tp, 3) if steps_per_tp is not None else None,
        "meters_per_tp": round(meters_per_tp, 3) if meters_per_tp is not None else None,
        "matches": matches,
        "fp_records": fp_records,
        "recall_curve_500": [round(v, 4) for v in recall_curve],
    }
