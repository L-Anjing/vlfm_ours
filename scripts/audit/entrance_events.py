"""Prefix-only opening evidence. Reference seams and outcomes are offline labels."""
import json
from collections import Counter
import numpy as np
from scripts.audit.region_opportunity import (CACHE,GROUP,BASE,RESIDUAL,episode,lines,trace,reference,changes,
                                            locations,matches,events,save,mean)
from scripts.eval.evaluate_offline_semantic_decisions import PrefixRegistry
from vlfm.nbv.entrance_geometry import centers
OUT=GROUP/'entrance_semantics'
REFERENCE='Reference entrances'
CAUSAL='Causal proposals'
SCENES={'chair':([215,121,102,244,92,217],['dining table','desk','laptop']),
        'bed':([52,182,240],['pillow','book','clock']),
        'sofa':([215,217,328],['tv','remote','chair']),
        'tv_monitor':([215,328,102],['remote','couch','chair']),
        'plant':([259,215,217],['vase','bench']),
        'toilet':([45],['sink','toothbrush'])}
XY=centers(np.indices((250,250))[::-1].transpose(1,2,0))
def views(pos,h,point,t):
    steps=np.arange(max(0,t-5),t+1)
    vec=point-pos[steps]
    angle=np.angle(np.exp(1j*(np.arctan2(vec[:,1],vec[:,0])-h[steps])))
    valid=(abs(angle)<np.deg2rad(39.5))&(np.linalg.norm(vec,axis=1)>.3)
    return steps[valid],np.where(angle[valid]>.20,1,np.where(angle[valid]<-.20,3,2))


def proposal_events(rows,pos,h):
    seen=[]
    for row in rows:
        t=int(row[0])
        point=row[1:3]
        if not .5<=np.linalg.norm(point-pos[t])<=2.5:continue
        steps,_=views(pos,h,point,t)
        if not len(steps) or steps[-1]!=t:continue
        prior=next((a for a,p in reversed(seen) if np.linalg.norm(point-p)<1.),None)
        if prior is not None and (t-prior<12 or np.max(np.linalg.norm(pos[prior:t+1]-point,axis=1))<3.):continue
        seen.append((t,point))
        yield t,point,row[3:5],prior is not None


def reference_events(cross,ports,pos,h):
    seen=set()
    for ev in cross:
        k=ev['portal']
        point=ports[k,2:4]
        for t in range(max(0,ev['t']-12),ev['t']):
            steps,_=views(pos,h,point,t)
            if len(steps) and steps[-1]==t and .5<=np.linalg.norm(point-pos[t])<=2.5:
                direction=point-pos[t]
                yield t,point,direction/np.linalg.norm(direction),k in seen
                break
        seen.add(k)


def evidence(t,point,normal,category,pos,h,seq,maps,q,cos,scene):
    steps,window=views(pos,h,point,t)
    assert max(steps)==t
    direct,short,_,context,_=cos[steps,window].mean(axis=0)
    labels,cues=SCENES[category]
    target={'tv_monitor':'tv','sofa':'couch','plant':'potted plant'}.get(category,category)
    detected=Counter()
    for a,w in zip(steps,window):
        for detector in seq[a]['raw_detections']:
            for obj in detector['items']:
                left,_,right,_=obj['box_norm']
                if (w-1)*.25<=(left+right)/2<=(w+1)*.25:
                    key=obj['phrase']
                    detected[key]=max(detected[key],obj['conf'])
    compat=scene[steps][:,labels].sum(axis=1).mean()
    cue=max(detected[k] for k in cues)
    dist=np.linalg.norm(point-pos[t])
    if normal@(point-pos[t])<0:normal=-normal
    dxy=XY-point
    forward=dxy@normal
    mask=(forward>0)&(forward<2.)&(abs(dxy@np.array([-normal[1],normal[0]]))<1.)
    residual=(1-q[t,mask])*(maps[t,mask]!=100)
    area=residual.sum()*.04
    cost=np.ceil((dist+1)/.25)
    return dict(t=t,pose=pos[t].tolist(),heading=h[t],portal=point.tolist(),normal=normal.tolist(),
                frames=steps.tolist(),registry=seq[t]['mt_n_registered'],distance=dist,
                cost=cost,round_trip=2*cost+6,area=area,unknown=mean(maps[t,mask]==-1),
                geometry=area/cost,quality=mean(q[t,mask]),direct=direct,concise=short,
                explicit=context,fusion=(short+context)/2,scene=compat,cooccurrence=cue,
                scene_objects=(compat+cue)/2,raw_target=detected[target],
                likely_scene=int(scene[steps].mean(axis=0).argmax()),objects=[k for k in cues if detected[k]],
                known_occlusion=mean(maps[t,mask]==100),view_demand=area/4)


def process(i,row):
    seq=trace(BASE,i)
    pos,h=locations(seq)
    at,ports,goals,labels=reference(i)
    visited=at(pos)
    _,cross=changes(i,seq)
    ep,gt=episode(i)
    maps=np.load(CACHE/f'maps_{i:02}.npz')
    q,occ=maps['quality'],maps['maps']
    obs=np.load(CACHE.parent/f'semantic_offline_eval/episode_{i:02}/observations.npz')
    cos,vis=obs['cosines'],obs['visibility']
    scene=np.load(CACHE/f'places_{i:02}.npz')['scores']
    props=np.load(CACHE/f'proposals_{i:02}.npz')['proposals']
    registry=PrefixRegistry(gt)
    found=[]
    for k,r in enumerate(seq):
        registry.update(r,pos[k])
        found.append(registry.matched())
    hits=sorted((m['discovery_step'],m['gt_idx']) for m in matches(row,i)['matches'])
    room=at(XY.reshape(-1,2)).reshape(250,250)
    records=[]
    for kind,candidates in [(CAUSAL,proposal_events(props,pos,h)),(REFERENCE,reference_events(cross,ports,pos,h))]:
        for t,point,n,revisit in candidates:
            e=evidence(t,point,n,ep['object_category'],pos,h,seq,occ,q,cos,scene)
            e.update(episode=i,gt=len(gt),source=kind,revisit=revisit,category=ep['object_category'],
                     alternatives=sum(int(p[0])==t and np.linalg.norm(point-p[1:3])>=1 for p in props),
                     matched=False)
            records.append(e)
            # All reference-dependent fields below are restricted to outcome evaluation.
            choices=[(np.linalg.norm(p[2:4]-point),k) for k,p in enumerate(ports) if visited[t] in p[:2]]
            if not choices:continue
            gap,k=min(choices)
            if gap>1.:continue
            dest=int(next(r for r in ports[k,:2] if r!=visited[t]))
            objects=set(np.flatnonzero(goals==dest))
            missing=objects-found[t]
            visible=any(vis[a,j]>0 for a in e['frames'] for j in missing)
            covered=objects&found[t]
            later=[(a,j) for a,j in hits if j in missing and t<a<=t+50]
            zone=room==dest
            if not zone.any():continue
            delta=np.maximum(0,q[min(t+50,499),zone]-q[t,zone]).sum()*.04
            e.update(matched=True,destination=dest,remaining=len(missing),visible=int(visible),
               density=len(missing)/max(.04,zone.sum()*.04),opportunity=len(later),
               utility=len(missing)/e['cost'],covered=int(np.mean(q[t,zone]>.25)>.5),
               quality_gain=delta,entered=bool(dest in visited[t+1:t+51]),
               regime='Continued search' if covered else 'Weak evidence' if visible else 'Pure context')
    local=[]
    for a,b in events(seq):
        k=min(range(len(ports)),key=lambda k:np.linalg.norm(pos[a]-ports[k,2:4]),default=None)
        near=k is not None and np.linalg.norm(pos[a]-ports[k,2:4])<=1.
        side=near and visited[a] in ports[k,:2]
        dest=int(next(r for r in ports[k,:2] if r!=visited[a])) if side else None
        exit_soon=any(a<e['t']<=b+6 for e in cross)
        end=min(499,b)
        zone=(room==dest)&(np.linalg.norm(XY-ports[k,2:4],axis=2)<2) if side else np.zeros_like(room,bool)
        improvement=np.maximum(0,q[end,zone]-q[a,zone]).sum()*.04 if side and b<500 else None
        returns=any(visited[j]==visited[a] and visited[j-1]!=visited[a] for j in range(end+1,min(end+51,500)))
        local.append(dict(episode=i,gt=len(gt),step=a,length=b-a,near=bool(near),exit_soon=exit_soon,
             interior=bool(not near and visited[a]>=0),side_known=bool(side),improvement=improvement,
             implicit=bool(improvement is not None and improvement>=.05 and all(visited[a:end+1]==visited[a])),
             revisit=returns,additional=sum(a<t<=end+25 for t,g in hits[1:])))
    return dict(events=records,local=local,adjustments=registry.adjustments)


if __name__=='__main__':
    for row in lines(BASE/'episodes_summary.jsonl'):
        i=row['ep_idx']
        dest=CACHE/f'events_{i:02}.json'
        if dest.exists() or not (CACHE/f'places_{i:02}.npz').exists():continue
        info=process(i,row)
        save(dest,info)
        print(i,len(info['events']),sum(r['matched'] for r in info['events']),flush=True)
