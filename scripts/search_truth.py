"""Offline-only GT at actually recorded poses. No module in vlfm imports this file."""
from collections import defaultdict
from pathlib import Path
import gzip
import json
import os
import struct
import zlib
import numpy as np
import yaml
from run_search import ROOT, OUT, FIX, HOLD, frames, records
from verify_object_bayes_semantics import OfflineRenderer, verify_report, episode_for, iou


def patches(d):
    with (d/'eval.bin').open('rb') as f:
        for row in frames(d):
            y,x,h,w,n=struct.unpack('<4HI',f.read(12))
            blob=np.frombuffer(zlib.decompress(f.read(n)),np.uint8)
            yield row,blob[:192].reshape(8,8,3),blob[192:].reshape(2,h,w),y,x
        if f.read(1):raise ValueError('extra evidence frame')


def pose_at(row,height):
    x,y,yaw=row['pose'];c,s=np.cos(yaw),np.sin(yaw)
    return np.array([[c,-s,0,x],[s,c,0,y],[0,0,1,height],[0,0,0,1]])


def checked_render(renderer,ep,pose,rgb):
    """Replay at recorded XY/yaw. Resolve missing floor height only offline."""
    def matches(obs):
        diff=np.abs(rgb.astype(float)-obs['rgb_eval'][20::60,20::80,:3].astype(float))
        return bool(diff.mean()<=6 and (diff.max(axis=2)<=12).mean()>=.75)
    obs=renderer.render(ep,pose)
    if matches(obs):return obs,True,False
    sim=renderer.sim
    if sim.pathfinder.is_loaded:
        agent=sim.get_agent(0)
        state=agent.get_state()
        here=state.position.copy()
        surface=sim.pathfinder.snap_point(here)
        if (np.all(np.isfinite(surface)) and np.linalg.norm((surface-here)[[0,2]])<=.03
                and abs(surface[1]-here[1])<=.5):
            here[1]=surface[1]
            state.position=here
            agent.set_state(state,reset_sensors=True)
            retry=sim.get_sensor_observations()
            if matches(retry):return retry,True,True
    return obs,False,False


class SingleFrame:
    def __init__(self,obs):self.obs=obs
    def render(self,episode,pose):return self.obs


def support(obs,targets,pose,fx,patch,r,c):
    """Map visible target surface pixels to the logged 2D proxy. No inference inputs."""
    sem=obs['semantic_eval']
    depth=obs['depth_eval']
    items=[]
    for target in targets:
        v,u=np.nonzero(sem==target)
        if len(u)<25:continue
        box=[int(u.min()),int(v.min()),int(u.max()+1),int(v.max()+1)]
        step=max(1,len(u)//300)
        u,v=u[::step],v[::step]
        d=depth[v,u]
        ok=np.isfinite(d)&(d>0)
        if not ok.any():continue
        u,v,d=u[ok],v[ok],d[ok]
        l=-(u-320)*d/fx
        distance=float(np.median(np.sqrt(d*d+l*l+((v-240)*d/fx)**2)))
        xy=np.stack([d,l],axis=1)@pose[:2,:2].T+pose[:2,3]
        rr=500+np.rint(xy[:,0]*20).astype(int)-r
        cc=500-np.rint(xy[:,1]*20).astype(int)-c
        valid=(rr>=0)&(cc>=0)&(rr<patch.shape[1])&(cc<patch.shape[2])
        samples=np.zeros((2,len(u)))
        samples[:,valid]=patch[:,rr[valid],cc[valid]]/255
        q,prior=samples.mean(axis=1)
        items.append((box,distance,float(q),float(prior),target))
    return items


def verify(d,fixture,renderer):
    dest=d/'verified.jsonl'
    replay=set()
    if dest.exists():
        if sum(1 for _ in dest.open())!=sum(e['episode_steps'] for e in records(d)):raise ValueError(dest)
        with dest.open() as stream:
            for row in frames(d):
                label=json.loads(next(stream))
                if not label['aligned'] and 'floor_retry' not in label:replay.add(row['episode'])
        if not replay:return
    reports={}
    f=d/'detection_reports_eval.jsonl'
    if f.exists():
        for report in map(json.loads,f.open()):reports[report['episode_id'],report['frame_id']]=report
    cfg=renderer.sensor
    assert (cfg['width'],cfg['height'],cfg['hfov'])==(640,480,79)
    fx=320/np.tan(np.deg2rad(39.5))
    nav=iter(map(json.loads,(d/'navigation_eval.jsonl').open()))
    tmp=dest.with_suffix('.partial')
    prev=None
    from contextlib import nullcontext
    with tmp.open('w') as out, (dest.open() if replay else nullcontext()) as old:
        for row,rgb,patch,r,c in patches(d):
            key=row['episode'];step=row['step']
            actual=next(nav)
            assert (actual['episode_id'],actual['frame_id'])==(key,step)
            if replay:
                original=next(old)
                if key not in replay:
                    reports.pop((key,step),None)
                    out.write(original)
                    continue
            if key!=prev:
                points=[];labels=[];prev=key
                ep=episode_for(key,fixture)
                ids=[int(g['object_id']) for g in fixture['goals_by_category'][Path(ep['scene_id']).name+'_'+ep['object_category']]]
            pose=pose_at(row,cfg['position'][1])
            obs,aligned,recovered=checked_render(renderer,ep,pose,rgb)
            items=support(obs,ids,pose,fx,patch,r,c) if aligned else []
            report=reports.pop((key,step),None)
            verified=[]
            if report and aligned:
                verified=verify_report(report,ep,fixture,SingleFrame(obs))['detections']
                for det in verified:
                    for pt in det['verified_cloud_points']:
                        points.append(pt['xyz']);labels.append(pt['is_target'])
            detected=[e for e in verified if e['detector_label']=='TRUE']
            hit=bool(detected)
            unknown=bool((report and not aligned) or any(e['detector_label']=='UNKNOWN' for e in verified))
            target=None
            if hit and items:
                scores=np.array([iou(e['bbox'],[item[0] for item in items]) for e in detected])
                target=items[int(scores.max(axis=0).argmax())]
            elif items:target=max(items,key=lambda e:e[2])
            goal='UNKNOWN'
            if actual['goal_xyz'] is not None and points:
                nearby=np.linalg.norm(np.asarray(points)-actual['goal_xyz'],axis=1)<=.1
                choices=set(np.asarray(labels)[nearby].tolist())
                if len(choices)==1:goal='TRUE' if True in choices else 'FALSE'
            out.write(json.dumps(dict(aligned=aligned,floor_retry=recovered,hit=hit,unknown=unknown,visible=bool(items),
                distance=target[1] if hit and target else None,q=target[2] if target else None,
                prior=target[3] if target else None,goal=goal))+'\n')
    assert not reports
    tmp.rename(dest)


def main():
    os.chdir(ROOT)
    for stage in ('normal','miss0.2','miss0.4','holdout'):
        if not (OUT/stage/'A/COMPLETED.json').exists():continue
        fixture=json.load(gzip.open(HOLD if stage=='holdout' else FIX))
        config=yaml.safe_load((OUT/stage/'A/hydra/.hydra/config.yaml').read_text())
        renderer=OfflineRenderer(config)
        try:
            for d in sorted((OUT/stage).iterdir()):
                if d.name=='S' or not (d/'COMPLETED.json').exists():continue
                print('VERIFY',stage,d.name,flush=True)
                verify(d,fixture,renderer)
        finally:renderer.close()


if __name__=='__main__':main()
