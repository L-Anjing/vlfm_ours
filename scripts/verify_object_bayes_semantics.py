#!/usr/bin/env python3
"""OFFLINE semantic instance verification. Never imported by policy/backend.

Uses recorded camera poses and existing HM3D instance meshes. Every reported
label requires RGB reprojection agreement; ambiguous labels remain UNKNOWN.
"""
import argparse
import os
import csv
import gzip
import json
from pathlib import Path
import numpy as np
import quaternion
import yaml
import habitat_sim
from scipy.ndimage import find_objects

ROOT=Path(__file__).resolve().parents[1]


class OfflineRenderer:
    def __init__(self, config):
        self.config=config;self.sim=None;self.scene=None
        self.sensor=config['habitat']['simulator']['agents']['main_agent']['sim_sensors']['rgb_sensor']

    def render(self, episode, pose):
        path=ROOT/'data/scene_datasets'/episode['scene_id']
        if self.scene!=str(path):
            if self.sim:self.sim.close()
            s=habitat_sim.SimulatorConfiguration();s.scene_id=str(Path('data/scene_datasets')/episode['scene_id'])
            s.scene_dataset_config_file=episode.get('scene_dataset_config') or self.config['habitat']['simulator'].get('scene_dataset','default')
            s.gpu_device_id=0;s.enable_physics=False
            if hasattr(s,'load_semantic_mesh'):s.load_semantic_mesh=True
            specs=[]
            for name,kind in [('rgb_eval',habitat_sim.SensorType.COLOR),('semantic_eval',habitat_sim.SensorType.SEMANTIC),('depth_eval',habitat_sim.SensorType.DEPTH)]:
                spec=habitat_sim.CameraSensorSpec();spec.uuid=name;spec.sensor_type=kind
                spec.resolution=[self.sensor['height'],self.sensor['width']]
                spec.hfov=self.sensor['hfov'];spec.position=self.sensor['position'];spec.orientation=self.sensor['orientation']
                specs.append(spec)
            agent=habitat_sim.agent.AgentConfiguration();agent.sensor_specifications=specs
            self.sim=habitat_sim.Simulator(habitat_sim.Configuration(s,[agent]));self.scene=str(path)
        x,y=pose[:2,3];yaw=float(np.arctan2(pose[1,0],pose[0,0]))
        q=episode['start_rotation'];origin=np.quaternion(q[3],q[0],q[1],q[2]);origin=origin/abs(origin)
        state=habitat_sim.AgentState()
        state.position=np.asarray(episode['start_position'])+quaternion.rotate_vectors(origin,np.array([-y,0.,-x]))
        state.rotation=origin*quaternion.from_rotation_vector(np.array([0.,yaw,0.]))
        self.sim.get_agent(0).set_state(state,reset_sensors=True)
        return self.sim.get_sensor_observations()

    def close(self):
        if self.sim:self.sim.close()


def episode_for(key,fixture):
    scene,index=key.rsplit('::',1)
    e=fixture['episodes'][int(index)]
    if Path(scene).name!=Path(e['scene_id']).name:raise ValueError('scene/episode fixture identity mismatch')
    return e


def annotation_ids(episode):
    path=ROOT/'data/scene_datasets'/episode['scene_id']
    text=path.parent/(path.name.replace('.basis.glb','.semantic.txt'))
    names={}
    for row in csv.reader(text.open()):
        if row and row[0].isdigit():names[int(row[0])]=row[2]
    return names


def iou(box,boxes):
    if not len(boxes):return np.array([])
    b=np.asarray(boxes,float);a=np.asarray(box,float)
    intersection=np.maximum(0,np.minimum(a[2:],b[:,2:])-np.maximum(a[:2],b[:,:2])).prod(1)
    area=max(0,a[2]-a[0])*max(0,a[3]-a[1]);other=np.maximum(0,b[:,2:]-b[:,:2]).prod(1)
    return intersection/np.maximum(area+other-intersection,1e-10)


def verify_report(report,episode,fixture,renderer):
    pose=np.asarray(report['camera_pose']);obs=renderer.render(episode,pose)
    rgb=obs['rgb_eval'][...,:3];sem=obs['semantic_eval'].astype('int64');depth=obs['depth_eval']
    names=annotation_ids(episode);sem=np.where((sem>=0)&(sem<=max(names,default=0)),sem,0)
    slices=find_objects(sem);counts=np.bincount(sem.ravel())
    boxes=[];ids=[]
    for i,s in enumerate(slices,1):
        if s is not None and i in names and counts[i]>=25:
            boxes.append([s[1].start,s[0].start,s[1].stop,s[0].stop]);ids.append(i)
    key=Path(episode['scene_id']).name+'_'+episode['object_category']
    targets={int(g['object_id']) for g in fixture['goals_by_category'][key]}
    output=[]
    for detection in report['detections']:
        uv=np.asarray(detection['mask_pixels'],int).reshape(-1,2)
        expected=np.asarray(detection['rgb_samples'],float).reshape(-1,3)
        error=float(np.mean(np.abs(rgb[uv[:,1],uv[:,0]].astype(float)-expected))) if len(uv) else None
        agreement=float(np.mean(np.max(np.abs(rgb[uv[:,1],uv[:,0]].astype(float)-expected),axis=1)<=12)) if len(uv) else 0.
        valid=error is not None and error<=6 and agreement>=.75
        scores=iou(detection['box'],boxes)
        target=[float(v) for v,i in zip(scores,ids) if i in targets]
        other=[float(v) for v,i in zip(scores,ids) if i not in targets]
        target_iou=max(target,default=0.);other_iou=max(other,default=0.)
        label='TRUE' if valid and target_iou>=.5 else 'FALSE' if valid and target_iou<=.1 and other_iou>=.5 else 'UNKNOWN'
        pixel_ids=sem[uv[:,1],uv[:,0]] if len(uv) else np.array([],int)
        target_fraction=float(np.isin(pixel_ids,list(targets)).mean()) if len(uv) else 0.
        non_target_fraction=float(((pixel_ids>0)&~np.isin(pixel_ids,list(targets))).mean()) if len(uv) else 0.
        proposal='TRUE' if valid and target_fraction>=.6 else 'FALSE' if valid and target_fraction<=.05 and non_target_fraction>=.8 else 'UNKNOWN'
        cloud=np.asarray(detection.get('cloud_samples',[]),float).reshape(-1,3)
        points=[]
        if valid and len(cloud):
            camera=(cloud-pose[:3,3])@pose[:3,:3];d=camera[:,0]
            u=np.rint(-camera[:,1]*report['fx']/np.maximum(d,1e-8)+report['width']//2).astype(int)
            v=np.rint(-camera[:,2]*report['fy']/np.maximum(d,1e-8)+report['height']//2).astype(int)
            inside=(d>0)&(u>=0)&(u<report['width'])&(v>=0)&(v<report['height'])
            for j in np.flatnonzero(inside):
                if abs(d[j]-float(depth[v[j],u[j]]))>max(.08,.02*d[j]):continue
                sid=int(sem[v[j],u[j]])
                if sid in names:points.append(dict(xyz=cloud[j].tolist(),instance_id=sid,is_target=sid in targets))
        output.append(dict(hypothesis_id=detection.get('hypothesis_id'),bbox=detection['box'],
            rgb_mean_absolute_error=error,rgb_agreement=agreement,pose_verified=valid,
            detector_label=label,proposal_label=proposal,target_bbox_iou=target_iou,
            other_bbox_iou=other_iou,mask_target_fraction=target_fraction,
            mask_other_fraction=non_target_fraction,cloud_sample_count=len(cloud),verified_cloud_points=points))
    return dict(episode_id=report['episode_id'],frame_id=report['frame_id'],detections=output)


def main():
    p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('--output',required=True)
    p.add_argument('--fixture',default=str(ROOT/'results/bayesian_object_map/source_analysis/expanded_fixture/hm3d_24.json.gz'))
    p.add_argument('--probe',action='store_true');a=p.parse_args()
    run=Path(a.run).resolve();out=Path(a.output).resolve();out.relative_to(ROOT);out.mkdir(parents=True,exist_ok=False)
    os.chdir(ROOT)
    fixture=json.loads(gzip.decompress(Path(a.fixture).read_bytes()))
    config=yaml.safe_load((run/'hydra/.hydra/config.yaml').read_text());renderer=OfflineRenderer(config)
    try:
        if a.probe:
            snapshot=next(iter(sorted((run/'object_snapshots').glob('*.npz'))),None)
            if snapshot is None:raise ValueError('No original RGB-D snapshot for pose validation')
            z=np.load(snapshot);key=str(z['episode_id']);episode=episode_for(key,fixture)
            obs=renderer.render(episode,z['pose'])
            rgb_error=float(np.mean(np.abs(obs['rgb_eval'][...,:3].astype(float)-z['rgb'].astype(float))))
            near=config['habitat']['simulator']['agents']['main_agent']['sim_sensors']['depth_sensor']['min_depth']
            far=config['habitat']['simulator']['agents']['main_agent']['sim_sensors']['depth_sensor']['max_depth']
            raw=z['depth'];valid=np.isfinite(raw)&(raw>0)&(raw<1)
            depth_error=float(np.median(np.abs(obs['depth_eval'][valid]-(raw[valid]*(far-near)+near)))) if valid.any() else None
            report=dict(snapshot=str(snapshot),episode=key,frame=int(z['frame_id']),rgb_error=rgb_error,
                median_depth_error_m=depth_error,pose_verified=rgb_error<=6 and depth_error is not None and depth_error<=.03,
                semantic_instances=len(np.unique(obs['semantic_eval'])),
                semantic_available=bool(np.any(obs['semantic_eval']>0)))
            (out/'probe.json').write_text(json.dumps(report,indent=2));print(report)
            import cv2
            cv2.imwrite(str(out/'rgb_alignment.png'),cv2.cvtColor(obs['rgb_eval'][...,:3],cv2.COLOR_RGB2BGR))
            if not report['pose_verified'] or not report['semantic_available']:raise SystemExit('Pose verification FAILED; no truth metrics published')
            return
        source=run/'detection_reports_eval.jsonl'
        if not source.exists():raise ValueError('No per-detection evaluation records; do not infer labels')
        counts={'TRUE':0,'FALSE':0,'UNKNOWN':0};frames=0
        with source.open() as f,(out/'verified_detections.jsonl').open('w') as destination:
            for line in f:
                report=json.loads(line);episode=episode_for(report['episode_id'],fixture)
                verified=verify_report(report,episode,fixture,renderer)
                destination.write(json.dumps(verified)+'\n');frames+=1
                for d in verified['detections']:counts[d['detector_label']]+=1
        (out/'summary.json').write_text(json.dumps({'frames':frames,'detector_labels':counts,
            'thresholds':{'rgb_mae':6,'rgb_pixel_agreement':.75,'true_bbox_iou':.5,'false_bbox_iou_max':.1,'other_bbox_iou_min':.5},
            'evaluation_only':True},indent=2))
    finally:renderer.close()

if __name__=='__main__':main()
