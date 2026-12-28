"""Replay the frozen Uniform trajectories. No closed-loop actions or policy updates."""
from __future__ import annotations
import csv
import fcntl
import gzip
import hashlib
import itertools
import subprocess
import json
import math
import os
from pathlib import Path
import sys
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vlfm.nbv import regional_semantics as regional
from vlfm.nbv.multitarget import evaluate_multitarget_episode, MultiTargetSearchWrapper
from vlfm.nbv.search_verify_nbv import (SearchVerifyConfig, SearchVerifyNBVPlanner,
    generate_frontier_probes, build_safe_grid, _connected_labels, multi_target_astar_costs_m)

ACTIVE = ROOT / "results/active"
RUN = ACTIVE / "expected_area_reobs_uniform"
OUT = ACTIVE / "semantic_offline_eval"
CACHE = ROOT / "runtime/cache/semantic_offline_eval"
FIXTURE = ROOT / "results/fixtures/hm3d_24.json.gz"
QUERIES = regional.QUERIES
REGIMES = ("Pure Context", "Weak Evidence", "Continued Search", "All")
STRENGTHS = (.35, .50, .75)
ACTION_NAMES = {1: "move_forward", 2: "turn_left", 3: "turn_right"}


def encode(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value))


def write_json(path, data):
    temporary = CACHE / (path.name + ".pending")
    temporary.write_text(json.dumps(data, default=encode, allow_nan=False, indent=1))
    os.replace(temporary, path)


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def trace(index):
    return RUN / "episodes" / f"ep_{index:03d}" / "steps.jsonl"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def frozen_inputs():
    """Final registry used ONLY for endpoint audit. Never expose it to prefix reconstruction."""
    import yaml
    cfg = yaml.safe_load((RUN / "hydra/.hydra/config.yaml").read_text())
    require(cfg["habitat"]["seed"] == 100, "seed mismatch")
    with gzip.open(FIXTURE) as stream:
        fixture = json.load(stream)
    goals = json.loads((ACTIVE / "gt_instances_cache.json").read_text())
    summaries = {item["ep_idx"]: item for item in lines(RUN / "episodes_summary.jsonl")}
    jobs = []
    with (RUN / "episodes.csv").open() as stream:
        for row in csv.DictReader(stream):
            index = int(row["ep_idx"])
            final = summaries[index]
            ep = next(entry for entry in fixture["episodes"]
                      if Path(entry["scene_id"]).name == Path(row["scene_id"]).name
                      and str(entry["episode_id"]) == row["episode_id"])
            name = Path(ep["scene_id"]).name
            objects = goals[f"{name}::{ep['episode_id']}"]
            gt = [dict(item, center_3d=item["center_episodic"]) for item in objects]
            check = evaluate_multitarget_episode(final["registered_instances"], gt, 1., 500, 500)
            records = lines(trace(index))
            scores = final["score_components"]
            require(len(records) == 500 and [rec["step"] for rec in records] == list(range(500))
                    and [rec["action"] for rec in records] == final["actions"]
                    and final["sv_variant"] == "expected_area_uniform" and final["multitarget_no_stop"]
                    and final["global_nav_backend"] == "pointnav"
                    and (scores["lambda_cost"], scores["alpha_0"], scores["alpha_1"]) == (.025, 1., 0.)
                    and check["n_tp"] == int(row["n_tp"]) and len(gt) == int(row["n_gt"])
                    and abs(check["mt_auc"] - float(row["mt_auc"])) < 1e-6, f"baseline mismatch {index}")
            points = np.array([rec["pose_xy"] for rec in records])
            jobs.append((dict(episode=index, scene=name, category=row["target_category"], targets=len(gt),
                              frozen_tp=check["n_tp"], frozen_auc=check["mt_auc"],
                              path_metres=float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()),
                              trace_hash=hashlib.sha256(trace(index).read_bytes()).hexdigest()),
                         ep, objects, fixture["goals_by_category"].get(f"{name}_{ep['object_category']}", [])))
    primary = [row for row, *_ in jobs if row["targets"] >= 2]
    require(len(jobs) == len(set(row["trace_hash"] for row, *_ in jobs)) == 24 and len(primary) == 17
            and sum(r["targets"] for r in primary) == 88 and sum(r["frozen_tp"] for r in primary) == 53
            and round(np.mean([r["frozen_auc"] for r in primary]), 4) == .4675
            and sum(row["targets"] for row, *_ in jobs) == 94, "frozen dataset mismatch")
    print("Frozen Uniform verified, 24 trajectories, 12000 actions, MT-17 TP 53/88, AUC 0.4675")
    return cfg, jobs


def aabb_pixels(depth, position, rotation, boxes, focal):
    """Exact pinhole ray-box entry depth at pixel centres, in Habitat world coordinates."""
    height, width = depth.shape
    counts = []
    corners = np.array(list(itertools.product([-.5, .5], repeat=3)))
    for center, size in boxes:
        rays = (center + corners * size - position) @ rotation
        if np.all(rays[:, 2] >= 0):
            counts.append(0)
            continue
        lower, upper = np.array([0, 0]), np.array([width, height])
        if np.all(rays[:, 2] < 0):
            projected = [width / 2, height / 2] + rays[:, :2] * [-focal, focal] / rays[:, 2:]
            lower = np.maximum(lower, np.floor(projected.min(0)).astype(int))
            upper = np.minimum(upper, np.ceil(projected.max(0)).astype(int))
        if np.any(lower >= upper):
            counts.append(0)
            continue
        cols, rows = (slice(left, right) for left, right in zip(lower, upper))
        vertical, horizontal = np.mgrid[rows, cols]
        dx = (horizontal + .5 - width/2) / focal
        dy = (height/2 - vertical - .5) / focal
        near, far = np.zeros_like(dx), np.full_like(dx, np.inf)
        for axis, (right, up, back) in enumerate(rotation):
            slope = dx * right + dy * up - back
            offset = center[axis] - position[axis]
            parallel = np.abs(slope) < 1e-12
            slope[parallel] = 1.
            first = (offset - size[axis] / 2) / slope
            last = (offset + size[axis] / 2) / slope
            near = np.maximum(near, np.where(parallel, 0, np.minimum(first, last)))
            far = np.minimum(far, np.where(parallel, np.where(abs(offset) <= size[axis]/2, np.inf, -1),
                                           np.maximum(first, last)))
        measured = depth[rows, cols]
        counts.append(np.count_nonzero((far >= near) & (far > 0) & (measured > 0) & (near <= measured + 1e-5)))
    return np.array(counts, dtype=int)


class LocalCosines:
    def __init__(self):
        from vlfm.vlm.blip2itm import BLIP2ITM
        self.encoder = BLIP2ITM()
        self.checked = False

    def __call__(self, rgb, category):
        from PIL import Image
        import torch
        encoder = self.encoder
        width = rgb.shape[1]
        crops = [rgb] + [rgb[:, left:left + width//2] for left in (0, width//4, width//2)]
        words = regional.prompts(category)
        with torch.inference_mode():
            views = torch.stack([encoder.vis_processors["eval"](Image.fromarray(crop)) for crop in crops])
            texts = [encoder.text_processors["eval"](word) for word in words]
            # LAVIS ITC tokenization does not pad unlike-length text in a batch.
            batch = views.to(encoder.device)
            result = torch.stack([
                encoder.model({"image": batch, "text_input": [text]*len(views)}, match_head="itc").flatten()
                for text in texts], dim=1).cpu().numpy()
            if not self.checked:
                scalar = encoder.cosine(rgb, words[0])
                require(abs(result[0, 0] - scalar) < .002, "batched ITC differs from BLIP2ITM")
                print("Local BLIP2ITM itc checked against scalar, absolute difference", abs(result[0, 0]-scalar))
                self.checked = True
        require(np.isfinite(result).all(), "nonfinite image text scores")
        return result


def episode_xy(world, episode):
    local = Rotation.from_quat(episode["start_rotation"]).inv().apply(world - np.array(episode["start_position"]))
    return -local[..., [2, 0]]


def boxes_for(sim, objects):
    annotated = {int(obj.id.rsplit("_", 1)[-1]): obj for obj in sim.semantic_scene.objects
                 if obj and obj.id.rsplit("_", 1)[-1].isdigit()}
    boxes = []
    for item in objects:
        obj = annotated[item["object_id"]]
        box = obj.aabb
        gap = np.linalg.norm(box.center - item["center_3d"])
        if gap >= .01:
            nearest = min(annotated, key=lambda key: np.linalg.norm(annotated[key].aabb.center-item["center_3d"]))
            require(nearest == item["object_id"] and gap < .20, "annotation identity mismatch")
        boxes.append((np.array(box.center), np.array(box.sizes)))
    return boxes


def effective_positions(sim, episode, objects, goals):
    """Label-only visibility from annotated navigable poses, never fed to semantic memory."""
    import quaternion
    result = []
    agent = sim.get_agent(0)
    for item in objects:
        goal = next(g for g in goals if int(g["object_id"]) == item["object_id"])
        center = np.asarray(goal["position"])
        candidates = []
        for view in goal["view_points"]:
            pos = np.array(view["agent_state"]["position"])
            if np.linalg.norm(pos + [0, .88, 0] - center) <= 2. and sim.pathfinder.is_navigable(pos):
                candidates.append((pos, view["agent_state"]["rotation"]))
        # Check direct line of sight using the target's actual semantic pixels at its annotated pose.
        verified = []
        for pos, rot in candidates:
            st = agent.get_state()
            st.position = pos.astype(np.float32)
            st.rotation = quaternion.from_float_array([rot[3], *rot[:3]])
            agent.set_state(st)
            mask = sim.get_sensor_observations()["semantic"] == item["object_id"]
            if mask.any():
                verified.append(pos)
        result.append(np.asarray(verified).reshape(-1, 3))
    return result


class NavigationLabels:
    """Offline pathfinder raster, with corner-safe geodesic Voronoi cells and branch access costs."""
    resolution = .10

    def __init__(self, sim, episode, objects, goals):
        pf = sim.pathfinder
        require(pf.is_loaded, "missing scene navigation mesh")
        lower, _ = pf.get_bounds()
        height = episode["start_position"][1]
        walk = pf.get_topdown_view(self.resolution, height, .5).astype(bool)
        rows, cols = np.where(walk)
        world = np.column_stack((lower[0] + self.resolution * cols, np.full(len(cols), height),
                                 lower[2] + self.resolution * rows))
        self.xy = episode_xy(world, episode)
        self.tree = cKDTree(self.xy)
        identifiers = np.full(walk.shape, -1)
        identifiers[walk] = np.arange(len(rows))
        edges = []
        for down, right in ((0, 1), (1, 0), (1, 1), (1, -1)):
            valid = ((rows + down < walk.shape[0]) & (cols + right >= 0) & (cols + right < walk.shape[1]))
            src = np.flatnonzero(valid)
            if down and right:
                src = src[walk[rows[src]+down, cols[src]] & walk[rows[src], cols[src]+right]]
            dst = identifiers[rows[src] + down, cols[src] + right]
            edges.append(np.stack([src[dst >= 0], dst[dst >= 0]]))
        start, end = np.concatenate(edges, axis=1)
        lengths = np.linalg.norm(self.xy[start] - self.xy[end], axis=1)
        graph = csr_matrix((lengths, (start, end)), shape=(len(rows), len(rows)))
        self.graph = graph + graph.T
        self.pf = pf
        self.episode = episode
        self.height = height
        positions = effective_positions(sim, episode, objects, goals)
        self.world_poses = positions
        self.poses = []
        for group in positions:
            if len(group):
                gap, node = self.tree.query(episode_xy(group, episode))
                self.poses.append(np.unique(node[gap <= .20]))
            else:
                self.poses.append(np.array([], dtype=int))
        print("Label-only visible observation poses per GT", [len(ids) for ids in self.poses])

    def world(self, xy):
        return self.pf.snap_point(np.array(self.episode["start_position"]) +
            Rotation.from_quat(self.episode["start_rotation"]).apply([-xy[1], 0., -xy[0]]))

    def shortest(self, start, goal):
        import habitat_sim
        path = habitat_sim.ShortestPath()
        path.requested_start, path.requested_end = start, goal
        if not self.pf.find_path(path):
            return np.inf, np.empty((0, 2))
        return path.geodesic_distance, episode_xy(np.array(path.points).reshape(-1, 3), self.episode)

    @staticmethod
    def first_gate(path, anchors, normals):
        # Test ordered path segments, including their interiors, for a doorway crossing.
        if len(path) < 2:
            return None
        delta = np.diff(path, axis=0)
        relative = anchors[None, :, :] - path[:-1, None, :]
        fraction = np.clip(np.einsum("sij,sj->si", relative, delta) /
                           np.maximum(1e-12, (delta**2).sum(1)[:, None]), 0., 1.)
        gap = np.linalg.norm(relative - fraction[:, :, None] * delta[:, None, :], axis=2)
        hits = (gap <= .75) & (delta @ normals.T > 0)
        if not hits.any():
            return None
        segment = np.flatnonzero(hits.any(axis=1))[0]
        return int(np.argmin(np.where(hits[segment], fraction[segment], np.inf)))

    def routes(self, robot, anchors, normals, heading, registered, step):
        start = self.world(robot)
        gates = [self.world(anchor) for anchor in anchors]
        access = [self.shortest(start, gate) for gate in gates]
        utility = np.zeros(len(gates))
        shares = {}
        for index, points in enumerate(self.world_poses):
            if index in registered or not len(points):
                continue
            # Admissible Euclidean bound; the first feasible pose need not be nearest by path.
            lower = np.linalg.norm(points-start, axis=1)
            nearest, goal, direct = np.inf, None, None
            for candidate in np.argsort(lower):
                if lower[candidate] > nearest + 1e-5:
                    break
                length, path = self.shortest(start, points[candidate])
                if length < nearest:
                    nearest, goal, direct = length, points[candidate], path
            if goal is None:
                continue
            branch = self.first_gate(direct, anchors, normals)
            if branch is None:
                continue
            distances, costs = np.full(len(gates), np.inf), np.zeros(len(gates))
            for which, gate in enumerate(gates):
                if which == branch:
                    length, via = nearest, direct
                else:
                    prefix, before = access[which]
                    if prefix + np.linalg.norm(goal-gate) >= nearest + 1.:
                        continue
                    suffix, after = self.shortest(gate, goal)
                    length = prefix + suffix
                    if length >= nearest + 1. or not len(after):
                        continue
                    via = np.vstack((before, after[1:]))
                    if self.first_gate(via, anchors, normals) != which:
                        continue
                distances[which] = length
                segments = np.diff(via, axis=0)
                angles = np.arctan2(segments[:, 1], segments[:, 0])[np.linalg.norm(segments, axis=1) > .01]
                turns = np.abs(np.angle(np.exp(1j*np.diff(np.r_[heading, angles]))))
                costs[which] = np.ceil(length/.25) + np.rint(turns/(np.pi/6)).sum()
            weights = np.maximum(0., 1. - (distances - nearest))
            shares[index] = weights / weights.sum()
            utility += shares[index] * np.maximum(0., 1. - costs / (500-step))
        return utility, shares

    def evaluate(self, anchors, normals, robot, heading, step, explored, memory, ppm, origin, registered):
        gap, sources = self.tree.query(anchors)
        start = self.tree.query(robot)[1]
        # Regional density uses local, corner-safe navigation mesh distances.
        robot_dist = dijkstra(self.graph, indices=start)
        access = robot_dist[sources]
        distances = dijkstra(self.graph, indices=sources)
        distances[(gap > .75) | ~np.isfinite(access)] = np.inf
        coords = regional.pixels(self.xy, ppm, origin)
        valid = ((coords >= 0) & (coords < explored.shape)).all(1)
        idx = tuple(coords[valid].T)
        searchable = np.zeros(len(coords))
        searchable[valid] = np.where(explored[idx], 1. - memory[idx], 1.)
        initial_distances = distances.copy()
        for branch, (anchor, normal) in enumerate(zip(anchors, normals)):
            # Restrict entry to the outward half of the doorway, allowing turns beyond it.
            behind = ((self.xy - anchor) @ normal < -.15) & (distances[branch] < .8)
            other = np.delete(np.arange(len(sources)), branch)
            behind |= (initial_distances[other] < .35).any(axis=0)
            behind[sources[branch]] = False
            if behind.any() and np.isfinite(distances[branch, sources[branch]]):
                mask = ~behind
                restricted = self.graph.multiply(mask).multiply(mask[:, None]).tocsr()
                restricted.eliminate_zeros()
                distances[branch] = dijkstra(restricted, indices=sources[branch], limit=6.)
        closest = distances.min(0)
        membership = (distances <= 6.) & (distances <= closest + 1e-8)
        fraction = membership / np.maximum(1, membership.sum(0))
        areas = fraction @ searchable * self.resolution**2
        density_count = np.zeros(len(anchors))
        utility, assignments = self.routes(robot, anchors, normals, heading, registered, step)
        for index, poses in enumerate(self.poses):
            if index in registered or not len(poses):
                continue
            leg = distances[:, poses].min(1)
            eligible = (leg <= 6.) & (areas > 0)
            if eligible.any():
                nearest = leg[eligible].min()
                owners = eligible & (leg <= nearest + 1e-8)
                density_count += owners / owners.sum()
        return np.divide(density_count, areas, out=np.zeros_like(areas), where=areas > 0), utility, areas, assignments


def candidate_pool(planner, grid, xy, step):
    safe = build_safe_grid(grid, planner._astar_cfg)
    planner._apply_temp_blocked_to_safe_grid(safe, step)
    start, _ = safe.snap_start_cell(xy, planner._astar_cfg.snap_start_cells)
    if start is None:
        start = safe.xy_to_cell(xy)
    if not safe.in_bounds(*start):
        return []
    labels = _connected_labels(safe)
    reachable = labels == labels[start] if labels[start] else safe.safe.copy()
    occupied, explored = grid._map.astype(bool), grid.explored_area.astype(bool)
    probes = generate_frontier_probes(np.asarray(grid.frontiers).reshape(-1, 2), xy,
                                      occupied, explored, safe, reachable, planner.config)
    costs = multi_target_astar_costs_m(safe, start, [safe.xy_to_cell(p[0]) for p in probes])
    pool = []
    for pose, yaw, anchor, _ in probes:
        cost = costs.get(safe.xy_to_cell(pose))
        if cost is None or planner._is_suppressed(anchor, step):
            continue
        gain, rays, *support = regional.footprint(pose, yaw, occupied, explored, planner.spatial_map.b_sp,
                                                 safe.ppm, safe.origin, planner.config)
        pool.append(dict(anchor=anchor, pose=pose, yaw=yaw, distance=cost, gain=gain[0], known=gain[1],
                         unknown=gain[2], uniform=gain[0] - .025*cost, rays=rays, support=support))
    return sorted(pool, key=lambda p: -p["uniform"])


def representatives(pool):
    anchors, indices = [], []
    for index, probe in enumerate(pool):
        if all(np.linalg.norm(anchor-probe["anchor"]) >= 1.5 for anchor in anchors):
            anchors.append(probe["anchor"])
            indices.append(index)
    return np.asarray(anchors), indices


def duplicate(last, step, xy, anchors):
    if last is None:
        return False
    tick, position, previous = last
    return (step - tick < 8 and np.linalg.norm(xy-position) < .75
            and np.max(np.linalg.norm(anchors[:2] - previous, axis=1)) < .75)


def inward(anchor, pose, grid, explored, occupied):
    start = regional.pixels(anchor, grid.ppm, grid.origin)
    offsets = grid.offsets[np.linalg.norm(grid.offsets, axis=1) <= .6*grid.ppm]
    cells = start + offsets
    cells = cells[((cells >= 0) & (cells < explored.shape)).all(1)]
    unseen = cells[~explored[tuple(cells.T)] & ~occupied[tuple(cells.T)]]
    delta = ((unseen.mean(0) - start) / [grid.ppm, -grid.ppm]) if len(unseen) else anchor-pose
    if np.linalg.norm(delta) < .05:
        delta = anchor-pose
    return delta / max(np.linalg.norm(delta), 1e-9)


def features(pool, anchors, indices, semantic, step, explored, occupied):
    """Label-free feature extraction. Every candidate retains its own frozen physical footprint."""
    normals = np.array([inward(anchor, pool[index]["pose"], semantic, explored, occupied)
                        for anchor, index in zip(anchors, indices)])
    confidence, relevance, cells = semantic.basins(step, anchors, normals, explored, occupied)
    ppm, origin = semantic.ppm, semantic.origin
    first_weights = {}
    for probe in pool:
        visible, gain, hidden, unseen, crossings = probe.pop("support")
        mass, values = semantic.cells(step, visible)
        probe["cell_delta"] = np.einsum("i,ijk->jk", mass * gain, values)
        probe["max_cell_support"] = float(mass.max(initial=0))
        weights = dict(zip(visible[:, 0]*len(explored)+visible[:, 1], mass*gain))
        if probe is pool[0]:
            first_weights = weights
        probe["cell_bound"] = sum(abs(weights.get(cell, 0) - first_weights.get(cell, 0))
                                  for cell in weights.keys() | first_weights.keys())
        points = (visible-origin) / [ppm, -ppm]
        known = regional.ownership(points, anchors, normals, occupied, ppm, origin)
        probe["known_mass"] = gain @ known
        boundary = (crossings-origin) / [ppm, -ppm]
        unknown = regional.ownership(boundary, anchors, normals, occupied, ppm, origin, True)
        if len(hidden):
            depth = np.linalg.norm(hidden-crossings, axis=1) / ppm
            projected = (hidden-origin) / [ppm, -ppm] - probe["pose"]
            unknown *= (projected @ normals.T > 0)
            unknown *= np.exp(-depth[:, None] / 1.2)
        probe["full_unknown_mass"] = unseen @ unknown
        for index, support in enumerate(cells):
            selected = np.flatnonzero(unknown[:, index] > 0)
            if not len(selected):
                continue
            if not len(support):
                unknown[:, index] = 0
                continue
            # Require aligned evidence within 0.5 m of this actual ray crossing.
            unique, inverse = np.unique(crossings[selected], axis=0, return_inverse=True)
            gap, nearest = cKDTree(support).query(unique)
            local = np.array([d <= .5 * ppm and regional.clear_lines(
                point, support[n:n+1], occupied)[0] for point, d, n in zip(unique, gap, nearest)])
            unknown[selected, index] *= local[inverse.reshape(-1)]
        probe["unknown_mass"] = unseen @ unknown
        probe["branch"] = int(np.argmin(np.linalg.norm(anchors - probe["anchor"], axis=1)))
    return normals, confidence, relevance, cells


class PrefixRegistry:
    """Lean traces contain sampled clouds, not full masks. Enforce observed prefix counts."""
    def __init__(self, objects):
        self.registry = MultiTargetSearchWrapper(merge_radius_m=1.)
        self.gt = [dict(item, center_3d=item["center_episodic"]) for item in objects]
        self.adjustments = 0

    def update(self, record, xy):
        self.registry.update_odometry(xy)
        points = [np.asarray(event["cloud_sample_3d"])[:, :3] for event in record["sam_cloud_events"]
                  if event["accepted"] and len(event["cloud_sample_3d"])]
        expected = record["mt_n_registered"]
        for order, cloud in enumerate(points):
            center = np.median(cloud, axis=0)
            distances = [np.linalg.norm(obj.centroid_3d-center) for obj in self.registry.instances]
            new = not distances or min(distances) > 1.
            # Only use the current record to resolve uncertainty from the 64-point subsample.
            required = expected - len(distances)
            if new and required == 0:
                self.adjustments += 1
                nearest = self.registry.instances[int(np.argmin(distances))]
                nearest.centroid_3d += (center - nearest.centroid_3d) / (nearest.hits + 1)
                nearest.hits += 1
            elif not new and required == len(points)-order:
                self.adjustments += 1
                extra = MultiTargetSearchWrapper()
                extra.register_accepted_cloud(cloud, record["step"])
                extra.instances[0].instance_id = len(distances)
                self.registry.instances.extend(extra.instances)
            else:
                self.registry.register_accepted_cloud(cloud, record["step"])
        require(len(self.registry.instances) == expected, "prefix registration count mismatch")

    def matched(self):
        evaluated = evaluate_multitarget_episode([obj.to_dict() for obj in self.registry.instances], self.gt)
        return {match["gt_idx"] for match in evaluated["matches"]}


def decision_record(pool, indices, anchors, semantic, occupied, explored, step, xy, yaw, logged,
                    labeler, registry, evidence, memory, ray_stream):
    normals, confidence, relevance, cells = features(pool, anchors, indices, semantic, step, explored, occupied)
    registered = registry.matched()
    density, utility, area, shares = labeler.evaluate(anchors, normals, xy, yaw, step, explored, memory,
                                                       semantic.ppm, semantic.origin, registered)
    regimes = []
    for anchor, basin in zip(anchors, cells):
        seen = int(np.bitwise_or.reduce(evidence[tuple(basin.T)], initial=0))
        continued = any((seen & (1 << index)) or
                        np.linalg.norm(np.array(registry.gt[index]["center_3d"][:2])-anchor) <= 1.5
                        for index in registered)
        regimes.append(2 if continued else int(seen != 0))
    actual = np.asarray(logged["chosen_goal_xy"])
    gaps = np.linalg.norm(anchors - actual, axis=1)
    best = int(gaps.argmin()) if min(gaps) <= .85 else None
    ray_stream.write(json.dumps(dict(step=step, probes=[p.pop("rays") for p in pool]),
                                separators=(",", ":")) + "\n")
    return dict(step=step, xy=xy, yaw=yaw, actual_anchor=actual, actual_branch=best, reason=logged["reason"],
                actual_score=logged.get("chosen_score"), actual_gain=logged.get("chosen_g_search"),
                actual_distance=logged.get("chosen_cost_m"), uniform_top_anchor=anchors[0],
                regime=REGIMES[max(regimes)],
                anchors=anchors, normals=normals, confidence=confidence, relevance=relevance, regimes=regimes,
                registered=sorted(registered), searchable_area=area, density=density, utility=utility,
                attribution=shares, probes=pool)


def replay(row, episode, objects, goals, replayer, encoder, directory, limit=500):
    import quaternion
    from scripts.eval.diagnostic_video_renderer import ObstacleMap, filter_depth, xyz_yaw_to_tf_matrix
    cfg = SearchVerifyConfig.from_variant("expected_area_uniform")
    require((cfg.alpha_0, cfg.alpha_1, cfg.lambda_cost) == (1., 0., .025) and cfg.disable_spatial_zeroing
            and not cfg.use_trajectory_gain and not cfg.use_verify and not cfg.use_discrete_action_cost,
            "unfrozen planner preset")
    replayer.reset_episode(episode)
    sim = replayer.sim
    boxes = boxes_for(sim, objects)
    labeler = NavigationLabels(sim, episode, objects, goals)
    replayer.reset_episode(episode)
    records = lines(trace(row["episode"]))
    grid = ObstacleMap(min_height=.61, max_height=.88, area_thresh=1.5,
                       agent_radius=.18, hole_area_thresh=100000)
    planner = SearchVerifyNBVPlanner(cfg, grid.size, grid.pixels_per_meter)
    semantic = regional.CausalGrid(grid.size, grid.pixels_per_meter, grid.size//2, replayer.fx)
    evidence = np.zeros((grid.size, grid.size), dtype=np.uint64)
    registry = PrefixRegistry(objects)
    origin = np.asarray(episode["start_position"], dtype=np.float32)
    rotation = quaternion.from_float_array([episode["start_rotation"][3], *episode["start_rotation"][:3]])
    last, last_goal, previous, path = None, None, None, 0.
    decisions, errors, pixels, cosines, poses = [], [], [], [], []
    folder = directory / "frames"
    folder.mkdir(exist_ok=True)
    observations = sim.get_sensor_observations()
    with gzip.open(directory / "rays.jsonl.gz", "wt", compresslevel=2) as rays:
        for step, rec in enumerate(records[:limit]):
            state = sim.get_agent(0).get_state()
            loc = quaternion.rotate_vectors(rotation.inverse(), state.position - origin)
            xy = np.array([-loc[2], -loc[0]], dtype=np.float32).astype(float)
            vec = quaternion.rotate_vectors(state.rotation.inverse()*rotation, [0., 0., -1.])
            yaw = float(np.float32(math.atan2(vec[0], -vec[2])))
            rgb, depth = observations["rgb"][..., :3].copy(), observations["depth"].astype(np.float32)
            err = np.linalg.norm(xy-rec["pose_xy"])
            angle_err = abs(np.angle(np.exp(1j*(yaw-rec["heading"]))))
            rgb_err = np.abs(rgb[30::60,40::80] - np.array(rec["rgb_fp"])).mean()
            errors.append((err, angle_err, rgb_err))
            require(err < .001 and angle_err < .001 and rgb_err < 3.,
                    f"replay misalignment at {step}: {errors[-1]}")
            if previous is not None:
                path += np.linalg.norm(xy-previous)
            tf = xyz_yaw_to_tf_matrix(np.array([*xy, replayer.cam_height]), yaw)
            depth_norm = filter_depth(np.clip((depth - .5)/4.5, 0., 1.), blur_type=None)
            grid.update_map(depth_norm, tf, .5, 5., replayer.fx, replayer.fy, math.radians(replayer.hfov))
            grid.update_agent_traj(xy, yaw)
            occupied = grid._map.astype(bool)
            explored = grid.explored_area.astype(bool)
            memory = planner.spatial_map
            memory.update(xy, yaw, occupied, explored, origin=semantic.origin)
            registry.update(rec, xy)
            camera = state.sensor_states["depth"]
            counts = aabb_pixels(depth, camera.position, quaternion.as_rotation_matrix(camera.rotation), boxes, replayer.fx)
            pixels.append(counts)
            poses.append(tf)
            cache = folder / f"{step:03d}.npz"
            if cache.exists():
                with np.load(cache) as stored:
                    require(np.array_equal(rgb, stored["rgb"]) and np.allclose(tf, stored["tf_camera_to_episodic"]),
                            "stale frame cache")
                    scores = stored["cosines"]
            else:
                scores = encoder(rgb, row["category"])
                temporary = folder / "pending.npz"
                np.savez(temporary, rgb=rgb, depth=depth, tf_camera_to_episodic=tf, visibility=counts, cosines=scores)
                os.replace(temporary, cache)
            cosines.append(scores)
            updated = semantic.update(step, xy, yaw, depth, explored, scores)
            evidence[tuple(updated.T)] |= np.uint64(sum(1 << int(i) for i in np.flatnonzero(counts)))
            logged = rec.get("nbv_decision") or {}
            if step >= 12 and logged.get("decision") == "global_frontier":
                pool = candidate_pool(planner, grid, xy, step)
                anchors, indices = representatives(pool)
                if len(anchors) >= 2 and not duplicate(last, step, xy, anchors):
                    last = step, xy, anchors[:2]
                    decisions.append(decision_record(pool, indices, anchors, semantic, occupied, explored, step,
                                                     xy, yaw, logged, labeler, registry, evidence, memory.b_sp, rays))
                    if len(decisions) == 1:
                        print("First retained decision", step, len(anchors), "branches", len(pool),
                              "probes, Uniform score", pool[0]["uniform"])
            if logged.get("reason") in ("arrived_switch", "stall_switch") and last_goal is not None:
                planner._suppress(last_goal, step)
            if logged.get("chosen_goal_xy") is not None:
                last_goal = np.asarray(logged["chosen_goal_xy"])
            if previous is not None and records[step-1]["action"] == 1 and np.linalg.norm(xy-previous) < .05:
                if ((records[step-1].get("nbv_decision") or {}).get("decision") or "").startswith("local_reobs"):
                    planner._temp_blocked_pts.append((previous + .25*np.array([math.cos(yaw),math.sin(yaw)]),
                                                      step + cfg.temp_block_ttl_steps))
            previous = xy
            if step in (0, 12, 100, 250, 499):
                print("Replay", row["episode"], "step", step, "pose error", err, "rgb error", rgb_err,
                      "decisions", len(decisions), "registered", len(registry.registry.instances))
            observations = sim.step(ACTION_NAMES[rec["action"]])
    if limit == 500:
        require(abs(path-row["path_metres"]) < .01, "path length mismatch")
    np.savez_compressed(directory / "observations.npz", visibility=pixels, cosines=cosines, transforms=poses)
    diagnostics = dict(max_pose_error=max(e[0] for e in errors), max_heading_error=max(e[1] for e in errors),
                       max_fingerprint_error=max(e[2] for e in errors), replay_metres=path,
                       sampled_registry_adjustments=registry.adjustments, prefix_final_tp=len(registry.matched()),
                       gt_without_effective_pose=sum(not len(nodes) for nodes in labeler.poses),
                       decisions=len(decisions), logged_anchor_matched=sum(d["actual_branch"] is not None for d in decisions))
    require(limit < 500 or diagnostics["prefix_final_tp"] == row["frozen_tp"], "prefix registry diverged")
    return decisions, diagnostics


def pairs(labels, regimes, scores):
    """Within-decision PairAcc; omit equal-label pairs. Leading score dimensions are replicates."""
    left, right = np.triu_indices(len(labels), 1)
    delta = labels[left] - labels[right]
    kind = np.maximum(regimes[left], regimes[right])
    diff = scores[..., left] - scores[..., right]
    credit = np.where(np.abs(diff) <= 1e-12, .5, (diff*delta > 0).astype(float))
    answers = {}
    for code, name in enumerate(REGIMES):
        mask = (np.abs(delta) > 1e-12) & ((kind == code) | (name == "All"))
        if mask.any():
            answers[name] = credit[..., mask].mean(axis=-1)
    return answers


def method_scores(decision, alpha, permutations):
    """Always compare the best probe per separated anchor after scoring all probes."""
    probes = decision["probes"]
    def field(key):
        return np.asarray([p[key] for p in probes])

    branch = field("branch")
    uniform = field("uniform")
    confidence = np.asarray(decision["confidence"])
    known = field("known_mass")
    areas = known + field("unknown_mass")
    evidence = np.asarray(decision["relevance"])
    truth = np.asarray(decision["utility"])
    oracle = 2 * (truth - truth.min()) / np.ptp(truth) - 1 if np.ptp(truth) else np.zeros_like(truth)
    margin = uniform[0] - uniform
    cell_delta = field("cell_delta")
    cell_bound = field("cell_bound")
    count = len(QUERIES)
    group = [np.flatnonzero(branch == index) for index in range(len(truth))]
    def reduce_probes(scores):
        return np.stack([np.max(scores[..., ids], axis=-1) for ids in group], axis=-1)

    def feasible(bound):
        return (np.asarray(bound)[..., branch != 0] > margin[branch != 0] + 1e-12).any(axis=-1)

    def regional_bound(weights, mass):
        return feasible(alpha * (weights @ np.abs(mass - mass[0]).T))

    has_support = (confidence >= .25).any()
    # Exact per-cell overlap bound for both non-regional variants is stored at extraction time.
    physical = np.broadcast_to(uniform, (count, len(uniform)))
    yield "Uniform", reduce_probes(physical), False, False
    for layer, name in enumerate(("Frame Semantic", "Directional Semantic")):
        yield (name, reduce_probes(physical + alpha*cell_delta[:, layer].T),
               bool(max(p["max_cell_support"] for p in probes) >= .25), feasible(alpha*cell_bound))
    for name, mass in (("Regional Semantic", known), ("Regional + Extrapolation", areas)):
        scores = regional.regional_score(uniform[:, None], mass, confidence[:, None], evidence, alpha)
        yield name, reduce_probes(scores.T), has_support, regional_bound(confidence, mass)
    shuffled = (confidence[:, None]*evidence)[permutations]
    scores = uniform + alpha * (shuffled.transpose(0, 2, 1) @ areas.T)
    yield ("Shuffle Control", reduce_probes(scores), has_support,
           regional_bound(confidence[permutations], areas).mean())
    for name, support in (("Constrained Oracle (Observed Support)", confidence),
                          ("Constrained Oracle (Full Support)", np.ones_like(confidence))):
        geometry = known + field("full_unknown_mass") if name.endswith("(Full Support)") else areas
        scores = regional.regional_score(uniform, geometry, support, oracle, alpha)
        yield name, reduce_probes(np.broadcast_to(scores, physical.shape)), (support >= .25).any(), regional_bound(support, geometry)
    yield "Unconstrained Oracle", np.broadcast_to(truth, (count, len(truth))), None, None


def episode_metrics(decisions, episode):
    random = np.random.default_rng(100 + episode)
    collected = defaultdict(lambda: defaultdict(list))
    for decision in decisions:
        utility = np.array(decision["utility"])
        regimes = np.array(decision["regimes"])
        relevance = np.array(decision["relevance"]) * np.asarray(decision["confidence"])[:, None]
        for label in ("density", "utility"):
            for regime, values in pairs(np.asarray(decision[label]), regimes, relevance.T).items():
                collected[("Prompt", label, regime)]["PairAcc"].append(values)
        distance = np.array([next(p["distance"] for p in decision["probes"] if p["branch"] == i)
                             for i in range(len(utility))])
        far = (distance > distance[0]) & (utility > 0)
        nearer_zero = (distance < distance[0]) & (utility == 0)
        permutations = np.array([random.permutation(len(utility)) for _ in range(100)])
        for alpha in STRENGTHS:
            for method, scores, support, bound in method_scores(decision, alpha, permutations):
                table = collected[("Spatial", str(alpha), method)]
                chosen = np.argmax(scores, axis=-1).reshape(-1, len(QUERIES))
                delta = utility[chosen] - utility[0]
                def add(key, arr):
                    table[key].append(np.broadcast_to(np.asarray(arr, float), chosen.shape).mean(0))
                if support is not None:
                    add("Support coverage", support)
                    add("Flip feasibility", bound)
                add("Top choice changed", chosen != 0)
                add("Effective corrections", delta > 1e-12)
                add("Damaging flips", delta < -1e-12)
                add("Net correction", (delta > 1e-12).astype(float) - (delta < -1e-12))
                add("Branch utility gain", delta)
                logged = decision.get("actual_branch")
                if logged is not None:
                    add("Top choice differs from recorded anchor", chosen != logged)
                    add("Utility difference from recorded anchor", utility[chosen] - utility[logged])
                    if decision["reason"] not in ("hold_hysteresis", "resume_stashed_goal"):
                        add("Fresh selection utility difference", utility[chosen] - utility[logged])
                if utility[0] == 0 and far.any():
                    add("Skip low value near branch", far[chosen])
                if utility[0] > 0 and nearer_zero.any():
                    add("Reverse error", nearer_zero[chosen])
                if utility[0] > 0 and ((distance > distance[0]) & (utility == 0)).any():
                    add("Leave valuable near branch for empty far branch",
                        ((distance > distance[0]) & (utility == 0))[chosen])
                pair = pairs(utility, regimes, scores)
                if "Pure Context" in pair:
                    add("Pure Context PairAcc", np.asarray(pair["Pure Context"]).reshape(chosen.shape))
    output = {}
    for key, metrics in collected.items():
        for metric, values in metrics.items():
            output[key + (metric,)] = np.mean(values, axis=0), len(values)
    for key, (value, size) in list(output.items()):
        if key[0] == "Prompt":
            output[key[:-1] + ("Difference from Direct Target",)] = value - value[0], size
        elif key[2] == "Regional + Extrapolation" and key[-1] == "Branch utility gain":
            for other in ("Shuffle Control", "Regional Semantic"):
                ref, _ = output[key[:2] + (other, key[-1])]
                output[key[:3] + ("Utility difference from " + other,)] = value - ref, size
    return output


def aggregate(results):
    """Episode-balanced means and paired resampling; no imputation of missing pair strata."""
    tables = {}
    for split, minimum in (("MT-17", 2), ("Valid-23", 1)):
        eligible = [(row, metrics) for row, metrics in results if row["targets"] >= minimum]
        included = [(row, metrics) for row, metrics in eligible if row["decisions"]]
        table = tables[split] = dict(episodes=len(eligible), contributing_episodes=len(included),
            decisions=sum(r["decisions"] for r, _ in included),
            excluded=[r["episode"] for r, _ in eligible if not r["decisions"]], prompts={}, spatial={})
        keys = sorted(set().union(*(m for _, m in included)))
        for key in keys:
            samples, sizes = zip(*(metrics[key] for _, metrics in included if key in metrics))
            matrix = np.stack(samples)
            weights = np.array(sizes)
            # Resample episode identities jointly across all methods and prompts of a given stratum.
            rng = np.random.default_rng(100)
            draws = rng.integers(len(matrix), size=(5000, len(matrix)))
            low, high = np.quantile(matrix[draws].mean(axis=1), [.025, .975], axis=0)
            for index, query in enumerate(QUERIES):
                record = dict(mean=matrix[:, index].mean(), lower=low[index], upper=high[index],
                              episodes=len(matrix), decisions=int(weights.sum()))
                if key[-1] in ("Effective corrections", "Damaging flips"):
                    record["count"] = weights @ matrix[:, index]
                if key[0] == "Prompt":
                    dest = table["prompts"].setdefault(query, {}).setdefault(key[1], {})
                    if key[-1] == "PairAcc":
                        dest[key[2]] = record
                    else:
                        dest.setdefault("Paired difference from Direct Target", {})[key[2]] = record
                else:
                    dest = table["spatial"].setdefault(query, {}).setdefault(key[1], {}).setdefault(key[2], {})
                    dest[key[3]] = record
        for query in QUERIES:
            for label in ("density", "utility"):
                for regime in REGIMES:
                    table["prompts"].setdefault(query, {}).setdefault(label, {}).setdefault(regime, None)
        candidates = {query: table["prompts"][query]["utility"]["Pure Context"]
                      for query in QUERIES if "Explicit" not in query}
        table["descriptive_best_non_handcrafted"] = max(
            (name for name in candidates if candidates[name]),
            key=lambda name: candidates[name]["mean"], default=None)
    return tables


def write_csv(path, rows):
    tmp = CACHE / (path.name + ".pending")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def finish(results):
    tables = aggregate(results)
    write_json(OUT / "summary.json", tables)
    rows = []
    for row, metrics in results:
        for key, (values, count) in metrics.items():
            for query, value in zip(QUERIES, values):
                rows.append(dict(**row, query=query, experiment=key[0], label_or_strength=key[1],
                                 regime_or_method=key[2], metric=key[3], mean=value, samples=count))
        if not metrics:
            rows.append(dict(**row, query="", experiment="", label_or_strength="", regime_or_method="",
                             metric="", mean=None, samples=0))
    write_csv(OUT / "episodes.csv", rows)
    # Frozen recall only. An offline change in utility is not a counterfactual recall curve.
    curves = []
    for split, minimum in (("MT-17", 2), ("Valid-23", 1)):
        ids = [row["episode"] for row, _ in results if row["targets"] >= minimum]
        summaries = {item["ep_idx"]: item for item in lines(RUN / "episodes_summary.jsonl")}
        goals = json.loads((ACTIVE / "gt_instances_cache.json").read_text())
        recalls = []
        for index in ids:
            item = summaries[index]
            objects = goals[f"{Path(item['scene_id']).name}::{item['episode_id']}"]
            gt = [dict(obj, center_3d=obj["center_episodic"]) for obj in objects]
            check = evaluate_multitarget_episode(item["registered_instances"], gt)
            recalls.append(check["recall_curve_500"])
        for step, recall in enumerate(np.mean(recalls, axis=0), 1):
            curves.append(dict(split=split, method="ExpectedArea + Re-obs (Uniform)", step=step, recall=recall))
    write_csv(OUT / "recall_curves.csv", curves)
    primary = tables["MT-17"]
    query = primary["descriptive_best_non_handcrafted"]
    print("MT-17 decisions", primary["decisions"], "descriptive query", query)
    for name, prompt in primary["prompts"].items():
        print(name, {label: {regime: (round(values[regime]["mean"], 4) if values[regime] else None)
                              for regime in REGIMES} for label, values in prompt.items()})
    for name, metrics in primary["spatial"].get(query, {}).get("0.5", {}).items():
        print(name, metrics["Branch utility gain"])


def study():
    from scripts.eval.diagnostic_video_renderer import _OfflineHabitatReplayer
    cfg, jobs = frozen_inputs()
    files = [Path(__file__), Path(regional.__file__), FIXTURE, RUN / "episodes_summary.jsonl",
             RUN / "hydra/.hydra/config.yaml", ACTIVE / "gt_instances_cache.json",
             ROOT / "vlfm/nbv/trajectory_search.py", ROOT / "vlfm/nbv/search_verify_nbv.py",
             ROOT / "vlfm/vlm/blip2itm.py", ROOT / "vlfm/nbv/refbelief_lite.py",
             ROOT / "vlfm/mapping/obstacle_map.py", ROOT / "scripts/eval/diagnostic_video_renderer.py"]
    signatures = {str(path.resolve().relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in files}
    manifest = dict(status="Starting", revision=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(), source="ExpectedArea + Re-obs (Uniform)", directory=str(RUN),
                    seed=100, budget=500, navigation="PointNav", distance_cost=.025, merge_metres=1.,
                    fixture=str(FIXTURE), inputs=signatures, episodes=[row.copy() for row, *_ in jobs],
                    strengths=STRENGTHS, default_strength=.5, shuffle_replicates=100,
                    prompts={target: regional.prompts(target) for target in regional.CUES},
                    head="BLIP2ITM itc", support="Middle 35 to 75 percent column median, 3 half-width windows",
                    sampling="All 500 causal pre-action states. Logged global frontier steps from 12, "
                             "1.5 m separated anchors. Drop redundant decisions within 8 steps and 0.75 m.",
                    registry="Causal sampled-cloud medians constrained by logged current count. "
                             "Endpoint TP and AUC checked separately from original full registry.",
                    alignment="GPS and heading tolerances 0.001 m/rad, mean RGB fingerprint difference below 3. "
                              "The archived path column is zero; compare distances over the 499 recorded intervals.",
                    labels="World AABB ray entry vs raw axial depth. Branch regime takes strongest causal "
                           "evidence in contributing views or matched registration within 1.5 m. "
                           "Density uses a 10 cm corner-safe PathFinder raster, 6 m ownership and "
                           "unexplored plus residual-equivalent known area. Utility uses shortest mesh path "
                           "to nearest visible annotated view within 2 m, first inward crossing within 0.75 m, "
                           "linear ties over 1 m. Cost is 0.25 m steps plus 30 degree heading changes.",
                    decisions="All reachable probes. Highest score per separated anchor. Uniform argmax for score "
                              "comparisons; recorded held choice preserved separately. Regional pooling uses "
                              "causal standardized signed ITC with confidence, unknown penetration scale 1.2 m.",
                    reporting="Rates are fractions. Equal labels excluded, prediction ties half credit. "
                              "Per-decision then per-episode means, 5000 paired episode resamples. "
                              "No eligible observations yield null or absent fields. Best prompt is descriptive "
                              "using pure-context utility only, never an input to any scores. Recall is frozen.",
                    completed=[])
    OUT.mkdir(exist_ok=True)
    version = hashlib.sha256(json.dumps(
        {key: value for key, value in manifest.items() if key != "revision"}, sort_keys=True).encode()).hexdigest()
    manifest["version"] = version
    path = OUT / "manifest.json"
    if path.exists():
        prior = json.loads(path.read_text())
        require(prior["version"] == version, "Refusing to mix results from different frozen inputs")
        if prior["status"] == "Complete":
            print("Verified study already complete")
            return
    write_json(path, manifest)
    results = []
    encoder = replayer = None
    try:
        for row, episode, objects, goals in jobs:
            index = row["episode"]
            directory = CACHE / f"episode_{index:02d}"
            directory.mkdir(exist_ok=True)
            checkpoint = directory / "decisions.json.gz"
            manifest.update(status="Evaluating frozen trajectories", current_episode=index)
            write_json(path, manifest)
            print("Processing", index, row["scene"], row["category"])
            if checkpoint.exists():
                with gzip.open(checkpoint) as stream:
                    stored = json.load(stream)
                require(stored["version"] == version, "Mismatched episode checkpoint")
                decisions, diagnostics = stored["decisions"], stored["diagnostics"]
            else:
                if encoder is None:
                    encoder = LocalCosines()
                    replayer = _OfflineHabitatReplayer(cfg)
                decisions, diagnostics = replay(row, episode, objects, goals, replayer, encoder, directory)
                with gzip.open(directory / "pending.gz", "wt", compresslevel=3) as stream:
                    json.dump(dict(version=version, decisions=decisions, diagnostics=diagnostics), stream,
                              default=encode, allow_nan=False, separators=(",", ":"))
                os.replace(directory / "pending.gz", checkpoint)
            row.update(diagnostics)
            results.append((row, episode_metrics(decisions, index)))
            manifest["completed"].append(row)
            print("Validated", index, diagnostics)
            write_json(path, manifest)
        finish(results)
        manifest.update(status="Complete", current_episode=None)
        write_json(path, manifest)
        print("Offline semantic study complete", OUT)
    except Exception as exc:
        manifest.update(status="Interrupted", error=str(exc))
        write_json(path, manifest)
        raise
    finally:
        if replayer:
            replayer.close()


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True, parents=True)
    with (CACHE / "study.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        from scripts.eval.publish_semantic_offline import finalize_study
        from scripts.eval.score_cached_semantic_decisions import update
        # A sealed study is publication-only. The publisher verifies all trace and snapshot hashes.
        manifest_path = OUT / "manifest.json"
        if not manifest_path.exists() or json.loads(manifest_path.read_text())["status"] != "Complete":
            study()
        if "Cached decision diagnostics" not in json.loads((OUT / "summary.json").read_text()):
            update()
        finalize_study()
