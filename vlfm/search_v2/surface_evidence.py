"""Surface-aware search evidence on a lightweight 2.5D height-banded grid.

Each valid raw-depth pixel is a directly observed 3D surface point.  Evidence is
stored only on those surface voxels (height bands x BEV cell), never on unknown
or occluded space.  Free space is tracked separately by the original obstacle
map.  Q is an observation-opportunity proxy, not a calibrated detection
probability.
"""

import numpy as np


def pixel_quality(raw_depth, pose, near, far, fx, fy, stride=1, far_fraction=0.95, cx=None, cy=None):
    """Project sampled valid raw-depth pixels to episodic XYZ and quality Q.

    Returns (xy, z, q, rows, cols, quality_terms).  Invalid/saturated depth is
    omitted, never treated as a no-detection observation.
    """
    depth = np.asarray(raw_depth)
    if depth.ndim == 3:
        depth = depth[..., 0]
    h, w = depth.shape
    if cx is None:
        cx = w // 2
    if cy is None:
        cy = h // 2
    stride = int(stride)
    rows = np.arange(stride // 2, h, stride)
    cols = np.arange(stride // 2, w, stride)
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    raw = depth[rr, cc]
    valid = np.isfinite(raw) & (raw > 0) & (raw < 1)
    if not valid.any():
        empty = np.zeros((0, 2), np.float32)
        zero = np.zeros(0, np.float32)
        return empty, zero, zero, rr[valid], cc[valid], {}
    raw = raw[valid].astype(np.float64)
    rr, cc = rr[valid], cc[valid]
    dep = near + raw * (far - near)
    far_eff = far * far_fraction
    valid2 = (dep >= near) & (dep <= far_eff)
    raw, rr, cc, dep = raw[valid2], rr[valid2], cc[valid2], dep[valid2]
    if not len(dep):
        empty = np.zeros((0, 2), np.float32)
        zero = np.zeros(0, np.float32)
        return empty, zero, zero, rr, cc, {}
    # Camera frame: forward +x, left +y, up +z (same convention as deployed VLFM).
    cam_x = dep
    cam_y = -(cc - cx) * dep / fx
    cam_z = -(rr - cy) * dep / fy
    rot = np.asarray(pose)[:3, :3]
    trans = np.asarray(pose)[:3, 3]
    world = np.stack((cam_x, cam_y, cam_z), axis=1) @ rot.T + trans
    radial = np.sqrt(cam_x**2 + cam_y**2 + cam_z**2)
    dist_factor = np.clip((far_eff - radial) / max(far_eff - near, 1e-6), 0.0, 1.0)
    half_h = np.arctan(cx / fx)
    half_v = np.arctan(cy / fy)
    th_h = np.arctan2(np.abs(cam_y), cam_x)
    th_v = np.arctan2(np.abs(cam_z), cam_x)
    ah = np.cos(np.clip(th_h / half_h, 0, 1) * np.pi / 2) ** 2
    av = np.cos(np.clip(th_v / half_v, 0, 1) * np.pi / 2) ** 2
    q = (dist_factor * ah * av).astype(np.float32)
    keep = np.isfinite(q) & (q > 0)
    terms = dict(distance=dist_factor[keep] if False else dist_factor, horizontal=ah, vertical=av, radial=radial)
    return (
        world[keep, :2].astype(np.float32),
        world[keep, 2].astype(np.float32),
        q[keep],
        rr[keep],
        cc[keep],
        {k: v[keep] for k, v in terms.items()},
    )


def quality_from_geometry(cam_xyz, near, far, fx, fy, cx, cy, far_fraction=0.95):
    """Quality for explicit camera-frame points, used by prediction and tests."""
    cam = np.asarray(cam_xyz, float)
    if not len(cam):
        return np.zeros(0, np.float32)
    x, y, z = cam[:, 0], cam[:, 1], cam[:, 2]
    far_eff = far * far_fraction
    radial = np.sqrt(x * x + y * y + z * z)
    dist = np.clip((far_eff - radial) / max(far_eff - near, 1e-6), 0, 1)
    ah = np.cos(np.clip(np.arctan2(np.abs(y), x) / np.arctan(cx / fx), 0, 1) * np.pi / 2) ** 2
    av = np.cos(np.clip(np.arctan2(np.abs(z), x) / np.arctan(cy / fy), 0, 1) * np.pi / 2) ** 2
    inside = (x > 0) & (radial >= near) & (radial <= far_eff)
    return np.where(inside, dist * ah * av, 0.0).astype(np.float32)


class SurfaceSearchEvidence:
    """Sparse per-view evidence factors with binary/max/accumulated aggregation."""

    def __init__(self, grid, config):
        self.grid = grid
        self.config = config
        self.height, self.width = grid._map.shape
        self.size = self.height
        self.ppm = float(grid.pixels_per_meter)
        self.cell_area = 1.0 / (self.ppm**2)
        self.n_bands = int(config.n_bands)
        self.band_height = float(config.band_height)
        self.flat_size = self.n_bands * self.height * self.width
        self.enabled = config.evidence != "off"
        self.reset()

    def reset(self):
        self.views = []
        self.frames = set()
        self.eb = np.zeros(self.flat_size, dtype=bool)
        self.emax = np.zeros(self.flat_size, dtype=np.float32)
        self.eacc = np.zeros(self.flat_size, dtype=np.float32)
        self.observed_flat = np.zeros(self.flat_size, dtype=bool)
        self.obs_ids = np.zeros(0, np.int64)
        self.obs_xy = np.zeros((0, 2), np.float32)
        self.obs_z = np.zeros(0, np.float32)
        self.e2d = np.zeros(self.height * self.width, dtype=np.float32)
        self.surface2d = np.zeros(self.height * self.width, dtype=bool)
        self.q2d = np.zeros(self.height * self.width, dtype=np.float32)
        self._q2d_cells = np.zeros(0, np.int64)
        self.obs_xy_count = 0
        self.frames_seen = set()
        self.last = {}
        self.camera_height = 0.88
        self.obs_params = None

    # -- map views ---------------------------------------------------------
    def active_flat(self):
        if self.config.evidence == "binary":
            return self.eb
        if self.config.evidence == "maximum":
            return self.emax
        if self.config.evidence == "accumulated":
            return self.eacc
        return None

    def active_2d(self):
        return self.e2d

    def values_for_ids(self, ids):
        active = self.active_flat()
        if active is None:
            return np.zeros(len(ids), np.float32)
        return active[np.asarray(ids, np.int64)].astype(np.float32)

    def map_2d(self):
        return self.e2d.reshape(self.height, self.width)

    def current_q_2d(self):
        return self.q2d.reshape(self.height, self.width)

    def surface_2d(self):
        return self.surface2d.reshape(self.height, self.width)

    def observed_mask_3d(self):
        return self.observed_flat.reshape(self.n_bands, self.height, self.width)

    def depth_valid_fraction(self, raw_depth):
        depth = np.asarray(raw_depth)
        if depth.ndim == 3:
            depth = depth[..., 0]
        return float(np.mean(np.isfinite(depth) & (depth > 0) & (depth < 1)))

    # -- observation -------------------------------------------------------
    def _group_index(self, xy, yaw):
        for i, (anchor, view_yaw, _, _) in enumerate(self.views):
            delta = (yaw - view_yaw + np.pi) % (2 * np.pi) - np.pi
            if np.linalg.norm(xy - anchor) < self.config.view_translation and abs(delta) < self.config.view_rotation:
                return i
        return len(self.views)

    def observe(self, raw_depth, pose, near, far, fx, fy, detector_ok=True, frame_id=None, episode_id=None):
        depth_shape = np.asarray(raw_depth).shape
        self.obs_params = dict(
            height=int(depth_shape[0]),
            width=int(depth_shape[1]),
            near=float(near),
            far=float(far),
            fx=float(fx),
            fy=float(fy),
        )
        self.camera_height = float(np.asarray(pose)[2, 3])
        self.last = dict(
            status="INVALID" if not detector_ok else "VALID",
            visible_voxels=0,
            new_voxels=0,
            improved_voxels=0,
            repeated_voxels=0,
            new_surface_cells=0,
            changed_cells=np.zeros(0, np.int64),
            changed_delta=np.zeros(0, np.float32),
            new_surface_cells_idx=np.zeros(0, np.int64),
            delta=0.0,
            evidence_delta=0.0,
            q_mean=0.0,
            correlated=False,
            view_group=None,
            depth_valid_fraction=self.depth_valid_fraction(raw_depth),
        )
        # Current-frame Q is cleared on every frame, including invalid ones.
        if len(self._q2d_cells):
            self.q2d[self._q2d_cells] = 0.0
            self._q2d_cells = np.zeros(0, np.int64)
        if frame_id is not None:
            key = (episode_id, int(frame_id))
            if key in self.frames_seen:
                self.last["status"] = "REPEATED_FRAME"
                return self.last
            self.frames_seen.add(key)
        if not detector_ok:
            return self.last
        if not self.enabled:
            self.last["status"] = "EVIDENCE_OFF"
            return self.last
        pose = np.asarray(pose, float)
        xy, z, q, rr, cc, terms = pixel_quality(
            raw_depth,
            pose,
            float(near),
            float(far),
            float(fx),
            float(fy),
            stride=self.config.pixel_stride,
            far_fraction=self.config.far_fraction,
        )
        if not len(q):
            return self.last
        # 2D current quality proxy (independent of evidence accumulation).
        cells0 = self._xy_to_cell(xy)
        valid_cell = cells0 >= 0
        cells0 = cells0[valid_cell]
        q0 = q[valid_cell]
        if len(cells0):
            cell_u = np.unique(cells0)
            q_by_cell = np.zeros(len(cell_u), np.float32)
            # maximum q per current cell
            order = np.argsort(cells0, kind="stable")
            cs = cells0[order]
            qs = q0[order]
            starts = np.r_[0, np.flatnonzero(np.diff(cs)) + 1]
            q_by_cell = np.maximum.reduceat(qs, starts)
            self.q2d[cell_u] = q_by_cell.astype(np.float32)
            self._q2d_cells = cell_u.astype(np.int64)
        # Height-band voxel ids.
        zc = np.clip(z, -0.05, self.n_bands * self.band_height - 1e-6)
        bands = np.floor(np.maximum(zc, 0.0) / self.band_height).astype(np.int64)
        in_band = (z >= -0.05) & (z < self.n_bands * self.band_height)
        if not in_band.any():
            return self.last
        xy, z, q = xy[in_band], z[in_band], q[in_band]
        bands = bands[in_band]
        cells = cells0[:0]  # replaced below for the in-band subset
        # Recompute cells for filtered points (xy changed).
        cells = self._xy_to_cell(xy)
        ok = cells >= 0
        if not ok.any():
            return self.last
        xy, z, q, bands, cells = xy[ok], z[ok], q[ok], bands[ok], cells[ok]
        ids = (bands * (self.height * self.width) + cells).astype(np.int64)
        # Combine duplicate voxels in this observation (max quality).
        order = np.argsort(ids, kind="stable")
        ids_s, q_s = ids[order], q[order]
        uniq, starts = np.unique(ids_s, return_index=True)
        q_u = np.maximum.reduceat(q_s, starts).astype(np.float32)
        ids, q = uniq.astype(np.int64), q_u
        if not len(ids):
            return self.last
        cells = ids % (self.height * self.width)
        seen_before = self.observed_flat[ids].copy()
        active = self.active_flat()
        e_before = active[ids].astype(np.float32).copy()
        xy_w = pose[:2, 3]
        yaw = float(np.arctan2(pose[1, 0], pose[0, 0]))
        group = self._group_index(xy_w, yaw)
        correlated = group < len(self.views)
        if group == len(self.views):
            self.views.append((xy_w.copy(), yaw, np.zeros(0, np.int64), np.zeros(0, np.float32)))
        anchor, view_yaw, prev_ids, prev_q = self.views[group]
        old = np.zeros(len(ids), np.float32)
        if len(prev_ids):
            pos = np.searchsorted(prev_ids, ids)
            inb = pos < len(prev_ids)
            inb[inb] &= prev_ids[pos[inb]] == ids[inb]
            old[inb] = prev_q[pos[inb]]
        gain = np.maximum(q - old, 0.0).astype(np.float32)
        # Merge this view group's per-voxel max quality factor.
        if len(prev_ids):
            merged = np.union1d(prev_ids, ids)
            combined = np.zeros(len(merged), np.float32)
            combined[np.searchsorted(merged, prev_ids)] = prev_q
            pos_new = np.searchsorted(merged, ids)
            combined[pos_new] = np.maximum(combined[pos_new], q)
        else:
            merged, combined = ids.copy(), q.copy()
        self.views[group] = (anchor, view_yaw, merged, combined)
        # Update selected evidence mode.
        if self.config.evidence == "binary":
            self.eb[ids] = True
        elif self.config.evidence == "maximum":
            self.emax[ids] = np.maximum(self.emax[ids], q)
        else:  # accumulated: 1 - prod_g (1 - q_g); replace improved factor in same group.
            denom = np.where(old < 1.0 - 1e-6, 1.0 - old, 1.0)
            step = np.where(old < 1.0 - 1e-6, (1.0 - self.eacc[ids]) * gain / denom, 0.0)
            self.eacc[ids] = np.clip(self.eacc[ids] + step.astype(np.float32), 0.0, 1.0)
        active = self.active_flat()
        e_after = active[ids].astype(np.float32)
        changed_vox = e_after > e_before + 1e-6
        # Global observed surface state and cached coordinates for prediction.
        new_vox = ~seen_before
        if new_vox.any():
            self.observed_flat[ids[new_vox]] = True
            nb = np.flatnonzero(new_vox)
            pix = ids[nb] % (self.height * self.width)
            rr2 = (pix // self.width).astype(int)
            cc2 = (pix % self.width).astype(int)
            xy2 = self.grid._px_to_xy(np.column_stack((cc2, rr2))).astype(np.float32)
            z2 = ((ids[nb] // (self.height * self.width)) + 0.5) * self.band_height
            self.obs_ids = np.concatenate((self.obs_ids, ids[nb]))
            self.obs_xy = np.vstack((self.obs_xy, xy2.reshape(-1, 2)))
            self.obs_z = np.concatenate((self.obs_z, z2.astype(np.float32)))
        # Update 2D aggregated evidence incrementally on touched cells.
        cell_u = np.unique(cells)
        colmax = active.reshape(self.n_bands, self.height * self.width)[:, cell_u].max(axis=0).astype(np.float32)
        diff = colmax - self.e2d[cell_u]
        changed_mask = diff > 1e-6
        changed_cells = cell_u[changed_mask]
        changed_delta = diff[changed_mask]
        self.e2d[changed_cells] = colmax[changed_mask]
        new_surface_mask = ~self.surface2d[cell_u]
        new_surface_cells = cell_u[new_surface_mask]
        self.surface2d[cell_u] = True
        improved_vox = (~new_vox) & changed_vox
        repeated_vox = (~new_vox) & (~changed_vox)
        self.last = dict(
            status="VALID",
            visible_voxels=int(len(ids)),
            new_voxels=int(new_vox.sum()),
            improved_voxels=int(improved_vox.sum()),
            repeated_voxels=int(repeated_vox.sum()),
            new_surface_cells=int(len(new_surface_cells)),
            changed_cells=changed_cells.astype(np.int64),
            changed_delta=changed_delta.astype(np.float32),
            new_surface_cells_idx=new_surface_cells.astype(np.int64),
            delta=float(len(new_surface_cells) * self.cell_area),
            evidence_delta=float(changed_delta.sum() * self.cell_area),
            q_mean=float(q.mean()),
            correlated=bool(correlated),
            view_group=int(group),
            depth_valid_fraction=self.depth_valid_fraction(raw_depth),
        )
        return self.last

    def _xy_to_cell(self, xy):
        if not len(xy):
            return np.zeros(0, np.int64)
        px = self.grid._xy_to_px(np.asarray(xy, float))  # col,row
        inside = (px[:, 0] >= 0) & (px[:, 0] < self.width) & (px[:, 1] >= 0) & (px[:, 1] < self.height)
        out = np.full(len(xy), -1, np.int64)
        out[inside] = px[inside, 1].astype(np.int64) * self.width + px[inside, 0]
        return out

    def values_for_world(self, xy, z, band_only=None):
        """Evaluation helper: lookup evidence at world XYZ by band/cell."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        z = np.asarray(z, float).reshape(-1)
        cell = self._xy_to_cell(xy)
        zc = np.clip(z, -0.05, self.n_bands * self.band_height - 1e-6)
        bands = np.floor(np.maximum(zc, 0.0) / self.band_height).astype(np.int64)
        ok = (cell >= 0) & (z >= -0.05) & (z < self.n_bands * self.band_height)
        ids = np.full(len(z), -1, np.int64)
        ids[ok] = bands[ok] * (self.height * self.width) + cell[ok]
        active = self.active_flat()
        vals = np.zeros(len(z), np.float32)
        if active is not None and ok.any():
            vals[ok] = active[ids[ok]].astype(np.float32)
        return vals, ok

    def current_q_world(self, xy, z):
        xy = np.asarray(xy, float).reshape(-1, 2)
        z = np.asarray(z, float).reshape(-1)
        cell = self._xy_to_cell(xy)
        vals = np.zeros(len(z), np.float32)
        ok = cell >= 0
        vals[ok] = self.q2d[cell[ok]]
        return vals, ok
