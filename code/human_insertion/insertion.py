#!/usr/bin/env python3
"""Independent HAPS/HM3D smoke test for Habitat-Sim 0.2.4. Run from any cwd."""
import argparse
import json
import math
import re
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
# Allow use outside scripts/ with explicit paths.
ARCHIVE = ROOT / 'data/humans/downloads/HAPS2_0.zip'
HUMANS = ROOT / 'data/humans/HAPS2_0'
SELECTED = ROOT / 'data/humans/selected'
SCENES = ROOT / 'data/scene_datasets/hm3d'
OUT = ROOT / 'outputs/human_insertion'


def natural(s):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r'(\d+)', str(s))]


def index_models(a):
    groups = defaultdict(list)
    if a.archive.is_file():
        with zipfile.ZipFile(a.archive) as z:
            for item in z.infolist():
                if item.is_dir() or not item.filename.lower().endswith('.glb'):
                    continue
                p = PurePosixPath(item.filename)
                groups[str(p.parent)].append(item.filename)
        source = 'zip'
    elif a.humans.is_dir():
        for p in a.humans.rglob('*.glb'):
            groups[str(p.parent.relative_to(a.humans))].append(str(p))
        source = 'directory'
    else:
        raise FileNotFoundError(f'Neither archive nor extracted folder found: {a.archive}, {a.humans}')
    if not groups:
        raise RuntimeError('No GLB files found; check download/extraction.')
    for k in groups:
        groups[k].sort(key=natural)
    return source, groups


KEYWORDS = {'standing': ('standing', 'stand'), 'sitting': ('sitting', 'sit'),
            'lying': ('lying', 'lie', 'lay', 'sleep', 'prone', 'supine')}


def match_group(groups, pose):
    # Name-based candidates only; pose must be visually verified.
    matches = [k for k in groups if any(re.search(r'(?<![a-z])'+word+r'(?![a-z])', k.lower())
                                        for word in KEYWORDS[pose])]
    return sorted(matches, key=lambda k: (not any(x in k.lower() for x in KEYWORDS[pose][:1]),
                                           len(PurePosixPath(k).name), natural(k)))


def list_models(a):
    source, groups = index_models(a)
    a.output.mkdir(parents=True, exist_ok=True)
    p = a.output / 'haps_categories.txt'
    p.write_text(''.join(f'{k}\t{len(groups[k])}\n' for k in sorted(groups, key=natural)), encoding='utf8')
    print(f'Source: {source}; {len(groups)} groups; {sum(map(len, groups.values()))} GLB files')
    for pose in KEYWORDS:
        print(f'\n{pose} candidates (verify visually):')
        for k in match_group(groups, pose)[:15]:
            print(f'  {k} ({len(groups[k])} frames)')
    print(f'Full list: {p}')


def extract(a):
    source, groups = index_models(a)
    if a.category:
        matches = [k for k in groups if k == a.category or PurePosixPath(k).name == a.category]
        if len(matches) != 1:
            raise ValueError(f'Category must match exactly one folder, got {matches}. Run list first.')
        group = matches[0]
    else:
        matches = match_group(groups, a.pose)
        if not matches:
            raise ValueError(f'No {a.pose} candidate by name. Run list and specify --category.')
        group = matches[0]
    files = groups[group]
    index = len(files)//2 if a.frame is None else a.frame
    if not 0 <= index < len(files):
        raise ValueError(f'Frame index outside 0..{len(files)-1}')
    member = files[index]
    a.selected.mkdir(parents=True, exist_ok=True)
    target = a.selected / (a.pose + '.glb')
    if target.exists() and not a.overwrite:
        raise FileExistsError(f'{target} already exists; use --overwrite to replace it.')
    partial = target.with_suffix('.glb.part')
    try:
        if source == 'zip':
            with zipfile.ZipFile(a.archive) as z, z.open(member) as src, partial.open('wb') as dst:
                shutil.copyfileobj(src, dst)
        else:
            shutil.copyfile(member, partial)
        with partial.open('rb') as f:
            if f.read(4) != b'glTF':
                raise ValueError('Selected file does not have a valid GLB signature.')
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    target.with_suffix('.json').write_text(json.dumps({'source': source, 'member': member,
        'category': group, 'frame_index': index, 'pose_name_unverified': a.pose}, indent=2))
    print(f'Extracted {member}\n -> {target}\nPose selected by name, confirm visually.')


def scene_path(a):
    if a.scene_file:
        p = a.scene_file.resolve()
        if not p.is_file():
            raise FileNotFoundError(p)
        return p
    hits = [p for p in a.scene_root.rglob(f'{a.scene}*.glb') if p.name in (f'{a.scene}.basis.glb', f'{a.scene}.glb')]
    hits.sort(key=lambda p: (not p.name.endswith('.basis.glb'), str(p)))
    if not hits:
        raise FileNotFoundError(f'Scene {a.scene} not found in {a.scene_root}; use --scene-file.')
    best = [p for p in hits if p.name == hits[0].name]
    if len(best) != 1:
        raise RuntimeError(f'Multiple scene files: {best}. Use --scene-file.')
    return best[0].resolve()


def render(a):
    import cv2
    import numpy as np
    import habitat_sim as hs
    import magnum as mn
    from habitat_sim.utils.common import quat_from_angle_axis, quat_to_coeffs

    human = (a.human if a.human else a.selected / (a.pose + '.glb')).resolve()
    if not human.is_file():
        raise FileNotFoundError(f'{human}; run extract first.')
    scene = scene_path(a)
    out = a.output / a.scene / a.pose
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'{out} already contains results. Use a different --output for a new run.')
    out.mkdir(parents=True, exist_ok=True)
    print('Scene:', scene, '\nHuman:', human, '\nOutput:', out, flush=True)
    backend = hs.SimulatorConfiguration()
    backend.scene_id = str(scene)
    backend.gpu_device_id = a.gpu
    backend.enable_physics = True
    config = a.dataset_config
    if config is None:
        candidates = list(a.scene_root.rglob('hm3d_annotated_basis.scene_dataset_config.json'))
        if not candidates:
            candidates = list(a.scene_root.rglob('hm3d_basis.scene_dataset_config.json'))
        if len(candidates) == 1:
            config = candidates[0]
    if config:
        backend.scene_dataset_config_file = str(config.resolve())
    print('Dataset config:', config or 'default', flush=True)
    agent_cfg = hs.agent.AgentConfiguration()
    sensors = []
    for key, kind in [('rgb', hs.SensorType.COLOR), ('depth', hs.SensorType.DEPTH)]:
        s = hs.CameraSensorSpec()
        s.uuid = key
        s.sensor_type = kind
        s.sensor_subtype = hs.SensorSubType.PINHOLE
        s.resolution = [a.height, a.width]
        s.position = [0.0, a.camera_height, 0.0]
        s.hfov = a.hfov
        sensors.append(s)
    agent_cfg.sensor_specifications = sensors
    sim = hs.Simulator(hs.Configuration(backend, [agent_cfg]))
    try:
        pf = sim.pathfinder
        if not pf.is_loaded:
            navs = [scene.with_suffix('.navmesh'), scene.with_name(a.scene + '.navmesh')]
            for nav in dict.fromkeys(navs):
                if nav.is_file():
                    pf.load_nav_mesh(str(nav))
                    if pf.is_loaded:
                        break
        if not pf.is_loaded:
            raise RuntimeError('Scene NavMesh not loaded. Check dataset config and navmesh paths; no original assets changed.')
        sim.seed(a.seed)
        pf.seed(a.seed)
        rng = np.random.default_rng(a.seed)
        agent = sim.get_agent(0)
        tm = sim.get_object_template_manager()
        rm = sim.get_rigid_object_manager()
        # Use explicit metadata so the source GLB remains untouched.
        cfg = out / 'human.object_config.json'
        cfg.write_text(json.dumps({'render_asset': str(human), 'collision_asset': str(human),
                                   'requires_lighting': True, 'scale': [a.scale]*3}, indent=2))
        ids = tm.load_configs(str(cfg))
        if not ids or ids[0] < 0:
            raise RuntimeError('Could not register the GLB object template.')
        obj = rm.add_object_by_template_id(ids[0])
        if obj is None or obj.object_id < 0:
            raise RuntimeError('Habitat could not instantiate the GLB.')
        obj.motion_type = hs.physics.MotionType.KINEMATIC
        obj.root_scene_node.compute_cumulative_bb()
        bb = obj.root_scene_node.cumulative_bb
        low, high = np.array(bb.min, float), np.array(bb.max, float)
        if not np.isfinite([low, high]).all() or np.any(high <= low):
            raise RuntimeError(f'Invalid local mesh bounds: {low}, {high}')
        rot = mn.Quaternion.rotation(mn.Deg(a.yaw), mn.Vector3(0,1,0)) * mn.Quaternion.rotation(mn.Deg(a.pitch), mn.Vector3(1,0,0))
        obj.rotation = rot
        corners = np.array([list(rot.transform_vector(mn.Vector3(float(x),float(y),float(z))))
                            for x in (low[0],high[0]) for y in (low[1],high[1]) for z in (low[2],high[2])])
        lo, hi = corners.min(0), corners.max(0)
        size = hi-lo
        print('Rotated model bounds (m):', size, flush=True)
        if size.max() > 3.5 or size.max() < .35:
            raise RuntimeError('Unexpected model size; adjust --scale after inspecting model.')
        if a.pose == 'standing' and size[1] < 0.9:
            raise RuntimeError('Standing model looks short or has wrong up-axis; inspect candidate or try --pitch 90 / -90.')
        center = (lo+hi)/2
        off = np.array([center[0], lo[1]-a.floor_gap, center[2]])
        hidden = mn.Vector3(10000,10000,10000)
        obj.translation = hidden
        radius = float(np.linalg.norm(size[[0,2]])/2)

        def set_camera(p, target):
            delta = np.asarray(target)-np.asarray(p)
            yaw = math.atan2(-delta[0], -delta[2])
            st = hs.AgentState()
            st.position = np.asarray(p, dtype=np.float32)
            st.rotation = quat_from_angle_axis(yaw, np.array([0,1,0], dtype=float))
            agent.set_state(st, reset_sensors=True)
            return yaw

        def capture():
            obs = sim.get_sensor_observations()
            return np.array(obs['rgb'][...,:3], copy=True), np.array(obs['depth'], dtype=np.float32, copy=True).squeeze()

        def compare(p, anchor, trans):
            set_camera(p, anchor)
            obj.translation = hidden
            before = capture()
            obj.translation = mn.Vector3(*map(float, trans))
            after = capture()
            d0,d1 = before[1],after[1]
            # Only nearer, valid newly rendered surfaces; not a semantic GT mask.
            mask = np.isfinite(d1) & (d1 > .05) & ((d0-d1 > .03) | ~np.isfinite(d0) | (d0 <= 0))
            return before,after,mask

        def snap(p):
            q = np.asarray(pf.snap_point(np.array(p, dtype=np.float32)), float)
            return q if np.isfinite(q).all() else None

        def direct(p,q):
            step = np.asarray(pf.try_step(np.asarray(p,dtype=np.float32), np.asarray(q,dtype=np.float32)), float)
            return np.isfinite(step).all() and np.linalg.norm(step-q)<.08

        def visible(m):
            ys,xs = np.nonzero(m)
            if len(xs) < a.min_pixels:
                return False
            # Keep the newly rendered object away from image boundaries.
            return xs.min()>3 and ys.min()>3 and xs.max()<a.width-4 and ys.max()<a.height-4

        found = None
        best_score = (-1, -1)
        debug = out / 'diagnostics'
        debug.mkdir(exist_ok=True)
        rendered = 0

        for i in range(1 if a.position else a.attempts):
            anchor = snap(a.position) if a.position else np.asarray(pf.get_random_navigable_point(), float)
            if anchor is None or not np.isfinite(anchor).all():
                continue

            trans = anchor - off

            for angle in rng.permutation(np.arange(8)) * math.pi / 4:
                direction = np.array([math.cos(angle), 0, math.sin(angle)])

                for distance in dict.fromkeys([a.distance, 1.5, 2.0, 2.5, 3.0]):
                    start = snap(anchor + distance * direction)

                    if start is None or abs(start[1]-anchor[1]) > .35 or np.linalg.norm((start-anchor)[[0,2]]) < max(.7, radius+.15):
                        continue

                    before, after, mask = compare(start, anchor, trans)
                    rendered += 1

                    rgb_diff = np.max(np.abs(before[0].astype(np.int16)-after[0].astype(np.int16)), axis=2) > 12
                    score = (int(mask.sum()), int(rgb_diff.sum()))

                    if score > best_score:
                        best_score = score

                        for name, obs in [('before', before), ('after', after)]:
                            cv2.imwrite(str(debug / f'best_{name}_rgb.png'), cv2.cvtColor(obs[0], cv2.COLOR_RGB2BGR))
                            np.save(debug / f'best_{name}_depth_m.npy', obs[1])

                        cv2.imwrite(str(debug / 'best_comparison.png'), cv2.cvtColor(np.concatenate([before[0], after[0]], axis=1), cv2.COLOR_RGB2BGR))
                        cv2.imwrite(str(debug / 'best_depth_change.png'), mask.astype(np.uint8)*255)
                        cv2.imwrite(str(debug / 'best_rgb_change.png'), rgb_diff.astype(np.uint8)*255)

                    if score[0] < a.min_pixels:
                        continue

                    path = np.repeat(start[None, :], a.frames, axis=0)

                    end = snap(start + (anchor-start)/max(np.linalg.norm(anchor-start), 1e-6)*a.travel)

                    if end is not None and abs(end[1]-start[1]) < .15 and direct(start,end):
                        trial = np.linspace(start,end,a.frames)

                        if np.linalg.norm(start-end) > .1 and all(pf.is_navigable(np.asarray(q,dtype=np.float32)) and np.linalg.norm((q-anchor)[[0,2]]) > radius+.3 for q in trial):
                            _, _, end_mask = compare(end,anchor,trans)

                            if int(end_mask.sum()) >= a.min_pixels:
                                path = trial

                    found = (anchor,trans,path,before,after,mask)
                    break

                if found is not None:
                    break

            if found is not None:
                break

            print(f'Attempt {i+1}: rendered={rendered}, best depth pixels={best_score[0]}', flush=True)

        (debug / 'search.json').write_text(json.dumps({
            'rendered_views': rendered,
            'best_depth_pixels': best_score[0],
            'best_rgb_pixels': best_score[1],
            'success': found is not None
        }, indent=2))

        if found is None:
            raise RuntimeError('No visible placement; inspect diagnostics: ' + str(debug))
        anchor,trans,path,before,after,mask = found
        print('Placement selected:', anchor, 'Visible changed pixels:', int(mask.sum()), flush=True)
        def write_img(p,rgb):
            if not cv2.imwrite(str(p), cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)):
                raise IOError(p)
        def depth_vis(d):
            valid=np.isfinite(d)&(d>0)
            x=np.zeros(d.shape,np.uint8)
            x[valid]=np.clip(d[valid]/a.depth_vis_max*255,0,255).astype(np.uint8)
            return x
        for name, (rgb,d) in [('before',before),('after',after)]:
            write_img(out/f'{name}_rgb.png',rgb)
            np.save(out/f'{name}_depth_m.npy',d)
            cv2.imwrite(str(out/f'{name}_depth.png'),depth_vis(d))
        cv2.imwrite(str(out/'depth_change_mask.png'),mask.astype(np.uint8)*255)
        write_img(out/'rgb_comparison.png',np.concatenate([before[0],after[0]],axis=1))
        frames_dir=out/'rgb_frames'; frames_dir.mkdir()
        depths_dir=out/'depth_frames'; depths_dir.mkdir()
        video=out/'rgb.mp4'
        writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),a.fps,(a.width,a.height))
        if not writer.isOpened():
            raise RuntimeError('OpenCV could not open MP4 writer.')
        poses=[]
        obj.translation=mn.Vector3(*map(float,trans))
        try:
            for i,p in enumerate(path):
                yaw=set_camera(p,anchor)
                rgb,depth=capture()
                write_img(frames_dir/f'{i:04d}.png',rgb)
                np.save(depths_dir/f'{i:04d}.npy',depth)
                writer.write(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
                st=agent.get_state()
                sensor=st.sensor_states['rgb']
                poses.append({'frame':i,'time_s':i/a.fps,'agent_position_xyz_m':list(map(float,st.position)),
                              'camera_position_xyz_m':list(map(float,sensor.position)),
                              'camera_rotation_xyzw':quat_to_coeffs(sensor.rotation).tolist(),'yaw_rad':yaw})
        finally:
            writer.release()
        meta={'scene':str(scene),'dataset_config':str(config) if config else None,'human_glb':str(human),
              'human_object_id':int(obj.object_id),'human_floor_xyz_m':anchor.tolist(),
              'human_translation_xyz_m':trans.tolist(),'human_aabb_world_min_xyz_m':(trans+lo).tolist(),
              'human_aabb_world_max_xyz_m':(trans+hi).tolist(),'human_size_xyz_m':size.tolist(),
              'yaw_deg':a.yaw,'pitch_deg':a.pitch,'scale':a.scale,'seed':a.seed,
              'width':a.width,'height':a.height,'hfov_deg':a.hfov,'camera_height_m':a.camera_height,
              'fps':a.fps,'frames':a.frames,'travel_m':float(np.linalg.norm(path[-1]-path[0])),
              'depth_change_pixels_start':int(mask.sum()),'depth_units':'metres',
              'camera_motion':'moving' if np.linalg.norm(path[-1]-path[0])>.01 else 'static_repeated_frames',
              'limitations':'Scripted camera trajectory; original navmesh; approximate placement and depth-change mask, not validated collision or semantic GT. Pose name requires visual verification.',
              'camera_poses':poses}
        (out/'metadata.json').write_text(json.dumps(meta,indent=2))
        print(f'Completed: {out}\nRGB video: {video}',flush=True)
    finally:
        sim.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    for cmd in ('list','extract','render'):
        p=sub.add_parser(cmd)
        p.add_argument('--output',type=Path,default=OUT)
        if cmd in ('list','extract'):
            p.add_argument('--archive',type=Path,default=ARCHIVE)
            p.add_argument('--humans',type=Path,default=HUMANS)
        if cmd in ('extract','render'):
            p.add_argument('--selected',type=Path,default=SELECTED)
            p.add_argument('--pose',choices=KEYWORDS,default='standing')
        if cmd=='extract':
            p.add_argument('--category')
            p.add_argument('--frame',type=int,help='0-based index in sorted GLB sequence; default middle')
            p.add_argument('--overwrite',action='store_true')
        if cmd=='render':
            p.add_argument('--human',type=Path)
            p.add_argument('--scene',default='5cdEh9F2hJL')
            p.add_argument('--scene-root',type=Path,default=SCENES)
            p.add_argument('--scene-file',type=Path)
            p.add_argument('--dataset-config',type=Path)
            p.add_argument('--gpu',type=int,default=0)
            p.add_argument('--seed',type=int,default=100)
            p.add_argument('--position',type=float,nargs=3)
            p.add_argument('--attempts',type=int,default=80)
            p.add_argument('--min-pixels',type=int,default=900)
            p.add_argument('--scale',type=float,default=1)
            p.add_argument('--yaw',type=float,default=0)
            p.add_argument('--pitch',type=float,default=0)
            p.add_argument('--floor-gap',type=float,default=.025)
            p.add_argument('--distance',type=float,default=3)
            p.add_argument('--travel',type=float,default=.65)
            p.add_argument('--width',type=int,default=640)
            p.add_argument('--height',type=int,default=480)
            p.add_argument('--hfov',type=float,default=79)
            p.add_argument('--camera-height',type=float,default=.88)
            p.add_argument('--depth-vis-max',type=float,default=5)
            p.add_argument('--frames',type=int,default=40)
            p.add_argument('--fps',type=int,default=10)
    a=parser.parse_args()
    if a.command=='render' and (a.frames<33 or a.fps<=0 or a.distance<=a.travel or a.travel<.25 or a.scale<=0 or a.attempts<1):
        parser.error('render requires >=33 frames, positive fps/scale/attempts, distance > travel >=0.25')
    {'list':list_models,'extract':extract,'render':render}[a.command](a)


if __name__=='__main__':
    main()
