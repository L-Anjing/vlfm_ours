"""ROSE² & measured opening shadow. Reference labels enter only evaluation functions."""
import sys,time,math,json
from pathlib import Path
import numpy as np,cv2,yaml
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from types import SimpleNamespace
from scripts.audit.region_opportunity import (BASE,trace,locations,reference,changes,CACHE,events,Counter,
    matches,lines,DATA,mean,GROUP,save,defaultdict)
from vlfm.nbv.entrance_geometry import centers,cells,openings
thermal=Path('../thermal_detection_explore/ros2_pkgs/thermalnav_active').resolve()
sys.path.insert(0,str(thermal/'scripts'))
from stable_regions import StableRegions,update_stable_map
from room_manager import RoomMap

OUT=GROUP/'entrance_shadow'
cfg=yaml.safe_load((thermal/'config/target_aware.yaml').read_text())
cfg.update(nbv_backend='python',room_footprint_radius_m=.18)
cv2.setNumThreads(1)


def propose(occ,raw):
    kinds={}
    labels=np.zeros_like(raw,dtype=np.int32)
    for k in list(np.unique(raw[raw>0]))+[0]:
        mask=(occ==0)&((raw==k) if k else (labels==0))
        n,cc,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=4)
        for j in range(1,n):
            if stats[j,cv2.CC_STAT_AREA]<.5/.04:continue
            idx=len(kinds)+1
            labels[cc==j]=idx
            kinds[idx]='rose2_observed_component' if k else 'provisional_unassigned_known_free'
    assert not np.any(labels[occ!=0])
    return labels,kinds


def stable(maps,archive,period):
    topology=RoomMap()
    topology.cfg=cfg
    topology.tracker=StableRegions(cfg)
    topology.segmenter=SimpleNamespace(notify_portal=lambda:None)
    raw=np.zeros_like(maps[0],dtype='int32')
    prior=None
    samples=[]
    for t,inference,error,latency in zip(archive['t'],archive['labels'],archive['errors'],archive['seconds']):
        if t%period:continue
        occ=maps[t]
        start=time.monotonic()
        if not error:raw=inference
        proposal,kinds=propose(occ,raw)
        free=occ==0
        grid=SimpleNamespace(res=.2,last_scan=t,frames=t,occupancy=lambda:occ,
            safe=lambda radius:free&(cv2.distanceTransform((occ!=100).astype(np.uint8),cv2.DIST_L2,5)*.2>=radius))
        update_stable_map(topology,grid,proposal,kinds,not bool(error))
        labels=topology.labels.copy()
        assert not np.any(labels[~free])
        stable_ids=[k for k,r in topology.rooms.items() if r['kind'].startswith('rose2')]
        portals=[centers(p['cell']) for p in topology.portals if not p['tentative'] and p['traversable']
                 and p['wall_supported'] and all(k in stable_ids for k in p['rooms'])]
        samples.append((int(t),labels,portals,stable_ids,float(latency),str(error),time.monotonic()-start))
    return samples,topology.tracker.stats


def detect(maps,xy):
    detections=[]
    for occ,pt in zip(maps,xy):
        detections.append([np.r_[p,v,width] for p,v,width in openings(occ,pt)])
    return detections


def clusters(frames):
    tracks=[]
    for t,props in enumerate(frames):
        for pose in props:
            if not any(np.linalg.norm(pose[:2]-x[:2])<=.8 for x in tracks):tracks.append(pose)
    return tracks


def evaluate(i,period):
    m=np.load(CACHE/f'maps_{i:02d}.npz')
    maps=m['maps']
    q=m['quality']
    archive=np.load(CACHE/f'rose/rose_{i:02d}.npz')
    samples,stats=stable(maps,archive,period)
    seq=trace(BASE,i)
    xy,h=locations(seq)
    geom=detect(maps,xy) if period==10 else [[] for _ in seq]
    if period==10:
        rows=np.array([np.r_[t,line] for t,group in enumerate(geom) for line in group]).reshape(-1,6)
        np.savez_compressed(CACHE/f'proposals_{i:02d}.npz',proposals=rows)
    # Ground truth below this line only.
    at,portals,goals,labels=reference(i)
    v,cross=changes(i,seq)
    physical=[p for p in portals if p[4]<=1.8]
    frames=[[] for _ in seq]
    assignment=[]
    area=[]
    consistency=[]
    old=None
    switches=stationary=0
    robot_ids=[]
    established={}
    for t,mask,p,ids,_,_,_ in samples:
        frames[t]=p
        assignment.append((mask>0).sum()/max(1,(maps[t]==0).sum()))
        if old is not None:
            both=(old>0)&(mask>0)
            if np.any(both):consistency.append(np.mean(old[both]==mask[both]))
            x,y=cells(xy[t]).clip(0,249)
            if old[y,x] and mask[y,x]:
                stationary+=1
                switches+=int(old[y,x]!=mask[y,x])
        old=mask
        for k in ids:
            region=at(centers(np.argwhere(mask==k)[:,::-1]))
            if len(region):
                winner,count=Counter(region).most_common(1)[0]
                if winner>=0 and count>=max(12,.5*len(region)):established.setdefault(int(winner),t)
        x,y=cells(xy[t]).clip(0,249)
        robot_ids.append((t,mask[y,x]))
    mask=samples[-1][1]
    ids=samples[-1][3]
    area=[int((mask==k).sum())*.04 for k in ids]
    rows,cols=np.where(mask>0)
    ref=at(centers(np.c_[cols,rows]))
    assigned=mask[rows,cols]
    refs=sorted(set(ref)-{-1})
    overlap=np.zeros((len(ids),len(refs)))
    significant=np.zeros_like(overlap)
    for a,k in enumerate(ids):
        for b,r in enumerate(refs):
            same=((assigned==k)&(ref==r)).sum()
            overlap[a,b]=same/((assigned==k)|(ref==r)).sum()
            significant[a,b]=same>=max(12,.2*min(sum(assigned==k),sum(ref==r)))
    matched=overlap[linear_sum_assignment(-overlap)]
    revisits=[]
    prior_hits={}
    for a,b,r in v:
        current=[k for t,k in robot_ids if a<=t<b and k and r>=0]
        if current:
            top=Counter(current).most_common(1)[0][0]
            if r in prior_hits:revisits.append(int(top==prior_hits[r]))
            prior_hits[r]=top
    by_kind={}
    for kind,obs in [('Candidate openings',geom),('Stable physical portals',frames)]:
        if period!=10 and kind=='Candidate openings':continue
        detected=clusters(obs)
        def closest(pt):
            pairs=[(np.linalg.norm(pt[:2]-p[2:4]),k) for k,p in enumerate(portals) if p[4]<=1.8]
            dist,k=min(pairs,default=(np.inf,-1))
            return int(k) if dist<=1. else -1
        found={closest(pt) for pt in detected}-{-1}
        records=[]
        seen=set()
        for ev in cross:
            k=ev['portal']
            if ev['width']>1.8:continue
            a=ev['t']
            goal=portals[k][2:4]
            # Exclude superseded portal estimates by also reporting recent support.
            known=[t for t,group in enumerate(obs) if any(closest(pt)==k for pt in group)]
            first=min(known,default=None)
            recent=[t for t in known if max(0,a-25)<=t<a]
            x,y=cells(goal).clip(1,248)
            geom_seen=np.where(np.any(maps[:,y-1:y+2,x-1:x+2]==0,axis=(1,2)))[0]
            records.append(dict(**ev,revisit=k in seen,geometry_seen=int(geom_seen[0]) if len(geom_seen) else None,
                first=first,stable_destination=established.get(ev['dst']),lead=a-first if first is not None else None,
                recent_lead=a-min(recent) if recent else None,
                lead_distance=float(np.linalg.norm(xy[first]-goal)) if first is not None and first<a else None))
            seen.add(k)
        by_kind[kind]=dict(detected=len(detected),matched=len(found),physical=len(physical),crossings=records,
             multiple_pairs=sum(len(s)>1 for s in group_pairs(portals).values()),
             recovered_pairs=sum(len(s&found)>1 for s in group_pairs(portals).values()))
    return dict(episode=i,period=period,reference=len(set(labels)-{-1}),observed_reference=len(refs),valid=int(sum(matched>=.25)),
        stable=len(ids),areas=area,assignment=mean(assignment),id_retention=mean(consistency),
        fixed_cell_switches=switches,fixed_cell_comparisons=stationary,revisit_recovery=revisits,stats=stats,
        fragmentation=int(sum(significant.sum(0)>1)),conflation=int(sum(significant.sum(1)>1)),
        latency=[s[4] for s in samples],tracking=[s[6] for s in samples],failures=sum(bool(s[5]) for s in samples),
        quality_retained=bool(np.all(q[1:]>=q[:-1]-1e-6)),portals=by_kind)


def group_pairs(portals):
    groups=defaultdict(set)
    for k,p in enumerate(portals):
        if p[4]<=1.8:groups[tuple(p[:2])].add(k)
    return groups


def summary(rows):
    total=lambda key:sum(r[key] for r in rows)
    flat=lambda key:sum((r[key] for r in rows),[])
    res=dict(episodes=len(rows),**{k:total(k) for k in ('reference','observed_reference','valid','stable','fixed_cell_switches',
             'fixed_cell_comparisons','fragmentation','conflation','failures','quality_retained')},
             **{k:mean([r[k] for r in rows if r[k] is not None]) for k in ('assignment','id_retention')},
             area_quantiles=np.percentile(flat('areas'),[10,50,90]) if flat('areas') else [],
             timings=np.percentile(flat('latency'),[50,95]),tracker_time=np.percentile(flat('tracking'),[50,95]),
             requests=len(flat('latency')),revisit_recovery=mean(flat('revisit_recovery')),revisit_count=len(flat('revisit_recovery')),
             **{k:sum(r['stats'].get(k,0) for r in rows) for k in ['pending_proposals','rejected_unsupported','commits','reacquired','splits','merges']})
    for method in rows[0]['portals']:
        block=[r['portals'][method] for r in rows]
        ev=sum([b['crossings'] for b in block],[])
        out={k:sum(b[k] for b in block) for k in ['detected','matched','physical','multiple_pairs','recovered_pairs']}
        out.update(crossings=len(ev),late=sum(e['first'] is not None and e['lead']<=0 for e in ev),
            no_detection=sum(e['first'] is None for e in ev),revisits=sum(e['revisit'] for e in ev),
            geometry_before=sum(e['geometry_seen'] is not None and e['geometry_seen']<e['t'] for e in ev),
            distance=mean([e['lead_distance'] for e in ev if e['lead_distance'] is not None]))
        for key in ['lead','recent_lead']:
            for a in [1,3,6]:out[f'{key}_{a}']=sum((e[key] or 0)>=a for e in ev)
        out['precision']=out['matched']/max(1,out['detected'])
        out['recall']=out['matched']/max(1,out['physical'])
        res[method]=out
    return res


def run(job):
    i,period=job
    path=CACHE/f'aligned_tracking_{period}_{i:02d}.json'
    if path.exists():return json.loads(path.read_text())
    row=evaluate(i,period)
    save(path,row)
    print('Shadow',i,period,row['stable'],row['failures'],flush=True)
    return row


def main():
    from multiprocessing import Pool
    available=[i for i in range(24) if (CACHE/f'rose/rose_{i:02d}.npz').exists()]
    jobs=[(i,10) for i in available]+[(i,k) for i in (0,7,16) if i in available for k in [5,20]]
    with Pool(4) as pool:rows=pool.map(run,jobs,chunksize=1)
    report={}
    for name,group in [('All-24',available),('MT-17',[i for i in available if int(DATA[i]['n_gt'])>=2])]:
        report[name]=summary([r for r in rows if r['period']==10 and r['episode'] in group])
    for period in (5,10,20):
        small=[r for r in rows if r['period']==period and r['episode'] in (0,7,16)]
        if small:report[f'{period} steps']=summary(small)
    if len(available)==24:
        save(OUT/'summary.json',report)
        save(OUT/'episodes.csv',[dict(**{k:v for k,v in r.items() if k!='portals'},portals=json.dumps(r['portals'])) for r in rows])
        save(OUT/'manifest.json',dict(geometry='0.05 m raster to 0.20 m, any occupied wins, all 16 explored required for free. RGB-D raw walls only. No footprint reinflation.',
          tracking='Pinned ROSE2 + ThermalNav StableRegions. One simulated second per action as time convention. 10-step refresh with 5/20 sensitivity. Unchanged input skipped. Read-only M.',
          reference='Observed floor label seams <=1.8m; physical portal proxy, not annotated door. Nearest 1m assignment, dedup at 0.8m. Recent means detected in preceding 25 steps.',
          reliability='Final Hungarian IoU >=.25; fragmentation/conflation based on >=12 overlapping cells and 20% of smaller mask. Fixed-cell switches at current pose, not robot motion.'))
    print(report['MT-17'])


if __name__=='__main__':main()
