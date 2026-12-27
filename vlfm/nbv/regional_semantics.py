"""Offline, causal semantic features. No policy hooks, simulator or target labels."""
from __future__ import annotations

import math
import numpy as np

QUERIES = ("Direct Target", "Concise Target", "Abstract Context", "Explicit Context",
           "Contrastive Abstract Context", "Contrastive Explicit Context")
CUES = {
    "chair": "A dining table, desk or seating area.",
    "bed": "A nightstand, headboard or sleeping area.",
    "couch": "A coffee table or lounge area.",
    "toilet": "A sink, tiled washroom or bathroom mirror.",
    "tv": "A media console or living room wall.",
    "potted plant": "A windowsill, patio or corner decor.",
}


def prompts(target):
    plural = {"couch": "couches", "tv": "TVs"}.get(target, target + "s")
    return [f"Seems like there is a {target} ahead.", f"A {target}.",
            f"An indoor environment where {plural} are commonly found.", CUES[target],
            "A view of an indoor environment."]


def contrasts(cosines):
    return np.concatenate((cosines[..., :4], cosines[..., 2:4] - cosines[..., 4:5]), axis=-1)


def pixels(points, ppm, origin):
    return np.rint(np.asarray(points) * [ppm, -ppm] + origin).astype(int)


def clear_lines(start, ends, blocked):
    """Conservative raster LOS. Include both side cells on a diagonal crossing."""
    ends = np.asarray(ends).reshape(-1, 2)
    if not len(ends):
        return np.zeros(0, bool)
    delta = ends - start
    steps = int(np.max(np.abs(delta))) * 2 + 1
    path = np.rint(start + delta[:, None, :] * np.linspace(0, 1, steps + 1)[None, :, None]).astype(int)
    row, col = path.transpose(2, 0, 1)
    hits = blocked[row, col].any(1)
    hits |= blocked[row[:, :-1], col[:, 1:]].any(1) | blocked[row[:, 1:], col[:, :-1]].any(1)
    return ~hits


def ownership(points, anchors, normals, blocked, ppm, origin, crossing=False):
    """Partition visible basins; never renormalize onto another branch when evidence is missing."""
    points = np.asarray(points).reshape(-1, 2)
    weights = np.zeros((len(points), len(anchors)))
    for index, (anchor, normal) in enumerate(zip(anchors, normals)):
        delta = points - anchor
        dist = np.linalg.norm(delta, axis=1)
        ids = np.flatnonzero(dist < 1.5)
        if not len(ids):
            continue
        start = pixels(anchor, ppm, origin)
        if np.any(start < 0) or np.any(start >= blocked.shape):
            continue
        ids = ids[clear_lines(start, pixels(points[ids], ppm, origin), blocked)]
        # Emphasize visible cells close to the entrance and its inward axis.
        lateral = np.abs(delta[ids] @ np.array([-normal[1], normal[0]]))
        weights[ids, index] = (1 - dist[ids] / 1.5) * (1 - lateral / 1.5)
    if crossing and len(points):
        # A ray crosses a single doorway; no transfer from an unsupported adjacent doorway.
        winner = np.argmax(weights, axis=1)
        weights *= np.arange(len(anchors)) == winner[:, None]
    return weights / np.maximum(1., weights.sum(axis=1, keepdims=True))


def regional_score(uniform, areas, confidence, relevance, alpha):
    return np.asarray(uniform) + alpha * (areas @ (confidence * relevance))


class CausalGrid:
    """Persistent per-cell sums for full frame and directional evidence; running moments per crop family."""
    def __init__(self, size, ppm, origin, fx):
        self.ppm, self.origin, self.fx = ppm, origin, fx
        self.step = -1
        self.mass = np.zeros((size, size), np.float32)
        self.values = np.zeros((size, size, 2, len(QUERIES)), np.float32)
        self.direction = np.zeros((size, size, 2), np.float32)
        self.count = np.zeros((2, 1))
        self.total = np.zeros((2, len(QUERIES)))
        self.square = self.total.copy()
        rad = math.ceil(7 * ppm)
        self.offsets = np.mgrid[-rad:rad+1, -rad:rad+1].reshape(2, -1).T

    def update(self, step, xy, yaw, depth, explored, cosines):
        if step <= self.step:
            raise ValueError("Noncausal or duplicated semantic update")
        self.step = step
        cosines = contrasts(np.asarray(cosines, float))
        for layer, samples in enumerate((cosines[:1], cosines[1:])):
            self.count[layer] += len(samples)
            self.total[layer] += samples.sum(0)
            self.square[layer] += (samples ** 2).sum(0)
        height, width = depth.shape
        band = depth[int(.35 * height):int(.75 * height)]
        valid = np.isfinite(band) & (band >= .5) & (band < 5.)
        # A valid foreground median, ignoring saturated and empty columns.
        counts = valid.sum(0)
        depths = np.sort(np.where(valid, band, np.inf), axis=0)
        limit = depths[np.maximum(0, (counts - 1) // 2), np.arange(width)]
        limit[counts == 0] = 0.
        indices = pixels(xy, self.ppm, self.origin) + self.offsets
        indices = indices[((indices >= 0) & (indices < explored.shape)).all(1)]
        indices = indices[explored[tuple(indices.T)]]
        delta = (indices - self.origin) / [self.ppm, -self.ppm] - xy
        forward = np.array([math.cos(yaw), math.sin(yaw)])
        axial = delta @ forward
        lateral = delta @ np.array([-forward[1], forward[0]])
        column = np.floor(width / 2 - self.fx * lateral / np.maximum(.5, axial)).astype(int)
        ok = (column >= 0) & (column < width) & (axial >= .5)
        ok &= axial <= limit[column.clip(0, width - 1)]
        idx = tuple(indices[ok].T)
        image_x = (column[ok] + .5) / width
        confidence = .25 + .75 * np.cos(np.pi * (image_x - .5)) ** 2
        window = np.maximum(0., 1 - 4 * np.abs(image_x[:, None] - [.25, .5, .75]))
        window /= window.sum(1, keepdims=True)
        self.mass[idx] += confidence
        self.values[idx] += confidence[:, None, None] * np.stack(
            (np.broadcast_to(cosines[0], (len(window), len(QUERIES))), window @ cosines[1:]), axis=1)
        self.direction[idx] += confidence[:, None] * delta[ok] / np.linalg.norm(delta[ok], axis=1)[:, None]
        return indices[ok]

    def statistics(self, step):
        if step != self.step:
            raise ValueError("Only the causal prefix may be queried")
        mean = self.total / self.count
        return mean, np.sqrt(np.maximum(0., self.square / self.count - mean ** 2)) + 1e-6

    def cells(self, step, indices):
        mean, scale = self.statistics(step)
        idx = tuple(indices.T)
        mass = self.mass[idx]
        value = self.values[idx] / np.maximum(mass, 1e-8)[:, None, None]
        confidence = np.minimum(mass, 1.)
        return confidence, np.tanh((value - mean) / scale)

    def basins(self, step, anchors, normals, explored, occupied):
        mean, scale = self.statistics(step)
        confidence, relevance, support_cells = [], [], []
        offsets = self.offsets[np.linalg.norm(self.offsets, axis=1) < 1.5 * self.ppm]
        for anchor, normal in zip(anchors, normals):
            start = pixels(anchor, self.ppm, self.origin)
            cells = offsets + start
            cells = cells[((cells >= 0) & (cells < explored.shape)).all(1)]
            cells = cells[explored[tuple(cells.T)] & ~occupied[tuple(cells.T)]]
            cells = cells[clear_lines(start, cells, occupied)]
            idx = tuple(cells.T)
            mass = self.mass[idx]
            facing = np.maximum(0, (self.direction[idx] @ normal) / np.maximum(mass, 1e-8))
            distance = np.linalg.norm(cells - start, axis=1) / self.ppm
            radial = np.maximum(0, 1 - distance / 1.5)
            weights = radial * facing * np.minimum(mass, 1.)
            support_cells.append(cells[weights > 0])
            confidence.append(weights.sum() / max(radial.sum(), 1e-8))
            if weights.sum() > 0:
                pooled = weights @ (self.values[idx][:, 1] / np.maximum(mass[:, None], 1e-8)) / weights.sum()
                relevance.append(np.tanh((pooled - mean[1]) / scale[1]))
            else:
                relevance.append(np.zeros(len(QUERIES)))
        return np.clip(confidence, 0, 1), np.asarray(relevance), support_cells


def footprint(pose, yaw, occupied, explored, memory, ppm, origin, cfg):
    """Mirror the frozen scalar ray walk and retain per-ray provenance before cell deduplication."""
    from vlfm.nbv.trajectory_search import evaluate_spatial_gain
    sensor = cfg.sensor
    args = dict(alpha_0=1., alpha_1=0., use_semantics=False, decay_length_m=cfg.decay_length_m,
                n_rays=cfg.n_rays, ray_step_m=cfg.ray_step_m, ell_unknown_m=cfg.ell_unknown_m)
    totals = evaluate_spatial_gain(pose, yaw, occupied, explored, memory, None, ppm, origin, sensor, **args)
    known, unknown, rays = {}, {}, []
    angles = yaw + np.linspace(-sensor.half_fov_rad, sensor.half_fov_rad, max(5, cfg.n_rays))
    size = len(occupied)
    for cosine, sine in zip(np.cos(angles), np.sin(angles)):
        boundary, penetration = None, 0.
        ray = dict(seen_known=[], seen_unk=[])
        for index in range(1, int(sensor.max_range_m / cfg.ray_step_m) + 1):
            dist = index * cfg.ray_step_m
            row = round((float(pose[0]) + dist * float(cosine)) * ppm + origin)
            col = round(origin - (float(pose[1]) + dist * float(sine)) * ppm)
            if not (0 <= row < size and 0 <= col < size) or occupied[row, col]:
                break
            flat = row * size + col
            if explored[row, col]:
                if boundary is not None:
                    break
                if dist >= sensor.min_range_m:
                    ray["seen_known"].append(flat)
                    known[flat] = min(dist, known.get(flat, dist))
            else:
                if boundary is None:
                    boundary = (row, col)
                else:
                    penetration += cfg.ray_step_m
                probability = math.exp(-penetration / cfg.ell_unknown_m)
                if probability < .05:
                    break
                if dist >= sensor.min_range_m:
                    ray["seen_unk"].append(flat)
                    if flat not in unknown or probability > unknown[flat][1]:
                        unknown[flat] = dist, probability, boundary
        rays.append(ray)

    def gains(data, unseen):
        cells = np.column_stack(np.divmod(np.array(list(data), dtype=int), size))
        delta = (cells - origin) / [ppm, -ppm] - pose
        along, lateral = (delta @ np.array([[math.cos(yaw), -math.sin(yaw)],
                                            [math.sin(yaw), math.cos(yaw)]])).T
        quality = np.exp(-.5 * ((along - sensor.optimal_range_m) / sensor.sigma_a_m) ** 2
                         -.5 * (lateral / sensor.sigma_r_m) ** 2)
        if unseen:
            dist = np.array([value[0] for value in data.values()])
            quality *= np.array([value[1] for value in data.values()])
        else:
            dist = np.array(list(data.values()))
            quality = np.maximum(0, quality - memory[tuple(cells.T)])
        return cells, quality * np.exp(-dist / cfg.decay_length_m) / ppm ** 2

    visible, known_gain = gains(known, False)
    hidden, unknown_gain = gains(unknown, True)
    if not np.allclose([known_gain.sum(), unknown_gain.sum()], totals[1:3], atol=1e-10, rtol=0):
        raise ValueError("Ray decomposition diverged from frozen ExpectedArea")
    crossings = np.array([value[2] for value in unknown.values()]).reshape(-1, 2)
    return totals[:3], rays, visible, known_gain, hidden, unknown_gain, crossings
