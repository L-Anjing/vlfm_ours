"""Independent offline reconstruction. Only measured trajectory poses, never online."""
from audit import *
import base64, yaml, habitat_sim, quaternion
from search_truth import checked_render,pose_at
from offline_verify import OfflineRenderer
from verify_multi import match_detection,iou
from vlfm.search_v2.surface_evidence import quality_from_geometry,pixel_quality,SurfaceSearchEvidence
from vlfm.search_v2.config import SearchV2Config
from vlfm.mapping.base_map import BaseMap

FX=320/np.tan(np.deg2rad(39.5))
CK=[50,100,150,200,300,400]
def xyz(u,v,z):return np.stack((z,(320-u)*z/FX,(240-v)*z/FX),1)
def world(ep,points):
    q=ep['start_rotation']
    a=quaternion.rotate_vectors(np.quaternion(q[3],*q[:3]).inverse(),np.array(points)-ep['start_position'])
    return np.stack([-a[...,2],-a[...,0],a[...,1]],-1)
def ids_for(s,pts):
    cell=s._xy_to_cell(pts[:,:2])
    ok=(cell>=0)&(pts[:,2]>=-.05)&(pts[:,2]<2)
    return (np.maximum(0,pts[ok,2])*4).astype(int)*1000000+cell[ok]
def heights(r,ep,common,actions):
    from native import prefix
    states,aligned,collisions,errors=prefix(r,ep,common,actions)
    return (states,aligned,collisions,errors)

def render(r,ep,c,ys=None):
    rgb=np.frombuffer(base64.b64decode(c['rgb_samples']),np.uint8).reshape(8,8,3)
    p=pose_at(c,.88)
    t=c['step']
    if ys is not None and ys[1][t]:
        r.sim.get_agent(0).set_state(ys[0][t],reset_sensors=True)
        obs=r.sim.get_sensor_observations()
        err=abs(obs['rgb_eval'][20::60,20::80,:3].astype(float)-rgb)
        if err.mean()<=6 and (err.max(axis=2)<=12).mean()>=.75:
            return obs,True,3,p
    obs,ok,fix=checked_render(r,ep,p,rgb)
    return obs,ok,fix,p
def check_start(sim,ep,goals,i):
    pf=sim.pathfinder
    reachable=[]
    for g in goals:
        for vp in g['view_points']:
            pos=np.asarray(vp['agent_state']['position'],np.float32)
            if not pf.is_navigable(pos):continue
            path=habitat_sim.ShortestPath()
            path.requested_start=np.array(ep['start_position'],np.float32)
            path.requested_end=pos
            if pf.find_path(path) and path.geodesic_distance<=40:
                reachable.append(int(g['object_id']));break
    assert sorted(reachable)==sorted(M[i]['reachable_target_ids']),(i,reachable)
    lo,hi=pf.get_bounds()
    nav=pf.get_topdown_view(.05,ep['start_position'][1])
    np.savez_compressed(OUT/'gt'/f'{i}.npz',nav=nav,lo=lo,hi=hi)

def run(r,g,i,d,e):
    ep=F['episodes'][i]
    goals=F['goals_by_category'][Path(ep['scene_id']).name+'_chair']
    targets=[int(x['object_id']) for x in goals]
    docs={x['frame_id']:x for x in rows(d,'detection_reports_eval',e)}
    common=rows(d,'common_observation',e)
    trace=rows(d,'search_v2',e)
    assert len(common)==len(trace)==e['episode_steps']
    full=g in ('M0','M1','M2','M4') or g.startswith('Branch')
    s=SurfaceSearchEvidence(BaseMap(),SearchV2Config())
    counts=np.zeros(s.flat_size,np.uint16)
    mx=np.zeros(s.flat_size,np.float32)
    owner=np.zeros(s.flat_size,np.int32)
    out=[]; checkpoints=[]; known={}; latest={}; samples={}; visits=[]
    valid_grid=np.zeros(1000000,bool)
    ys=heights(r,ep,common,e['actions'])
    from surface_panel import Panel
    panel=Panel() if g=='M0' else None
    for t,(c,h) in enumerate(zip(common,trace)):
        assert c['step']==h['step']==t and h['action']==e['actions'][t]
        doc=docs.get(t,{})
        if not full and not any(v.get('report_id') is not None for v in doc.get('detections',[])):continue
        obs,ok,fix,p=render(r,ep,c,ys)

        record=dict(t=t,collision=ys[2][t] if ys[1][t] else None,aligned=ok,fix=fix,items=[],dets=[])
        out.append(record)
        if not ok:continue
        sem=obs['semantic_eval'];dep=obs['depth_eval']
        hit={}
        for det in doc.get('detections',[]):
            label,k,_,why=match_detection(obs,det,targets,FX,FX)
            cloud=det['cloud_samples']
            a=det['instance_association']
            z=dict(id=k,label=label,why=why,box=det['box'],sam=bool(det['mask_pixels']),
                cloud=len(cloud),association=a,instance=det['instance_id'],report=det['report_id'])
            if k is not None:
                hit.setdefault(k,[]).append(z)
            record['dets'].append(z)
        if not full:continue
        vg=s._group_index(p[:2,3],c['pose'][2])
        record['group']=vg
        for k in targets:
            v,u=np.nonzero(sem==k)
            n=len(v)
            if n==0:continue
            box=[int(u.min()),int(v.min()),int(u.max()+1),int(v.max()+1)]
            take=np.linspace(0,n-1,min(n,384),dtype=int)
            u,v=u[take],v[take];z=dep[v,u]
            cam=xyz(u,v,z);distance=np.linalg.norm(cam,axis=1)
            valid=np.isfinite(z)&(z>.5)&(z<5)
            q=quality_from_geometry(cam,.5,5,FX,FX,320,240)
            q[~valid]=0
            angle=np.degrees(np.arctan2(np.linalg.norm(cam[:,1:],axis=1),z))
            pts=cam@p[:3,:3].T+p[:3,3]
            ids=ids_for(s,pts[valid])
            def avg(arr):return float(np.mean(arr[ids])) if len(ids) else None
            prev=s.eacc[ids]>0
            item=dict(k=k,pix=n,box=box,ratio=n/307200,valid=float(valid.mean()),
                distance=float(np.median(distance)),angle=float(np.median(angle)),
                q=float(q.mean()),qmax=float(q.max()),qmed=float(np.median(q)),positive=float((q>0).mean()),
                binary=avg(s.observed_flat),maximum=avg(mx),acc=avg(s.eacc),count=avg(counts),
                self_fraction=float((owner[ids[prev]]==k).mean()) if prev.any() else None,
                detector=h['detector_ok'],det=k in hit,group=vg)
            if k in hit:
                item['geo']=any(x['association'] not in (None,'no_geometry') for x in hit[k])
                item['assoc']=any(x['instance'] is not None for x in hit[k])
                if len(ids):
                    for z0 in hit[k]:
                        hyp=next((a for a in h['instance_status'] if a['instance_id']==z0['instance']),None)
                        if hyp:item['err']=float(np.linalg.norm(pts[valid]-hyp['position_mean'],axis=1).min())
            item['uncertain']=any(a['label']=='unknown' and iou(a['box'],[box])[0]>=.1 for a in record['dets'])
            record['items'].append(item)
            if n>=25 and len(ids):latest[k]=np.unique(ids)
        raw=np.clip((dep-.5)/4.5,0,1).astype('f')
        if h['detector_ok']:
            xy,z,q,rr,cc,_=pixel_quality(raw,p,.5,5,FX,FX,stride=3)
            keep=(z>=-.05)&(z<2)
            cells=s._xy_to_cell(xy)
            valid_grid[cells[cells>=0]]=True
            keep&=cells>=0
            ids=(np.maximum(0,z[keep])*4).astype(int)*1000000+cells[keep]
            unique,first=np.unique(ids,return_index=True)
            owner[unique]=sem[rr[keep][first],cc[keep][first]]
            counts[unique]+=1
            np.maximum.at(mx,ids,q[keep])
            samples[t]=unique
        ev=s.observe(raw,p,.5,5,FX,FX,h['detector_ok'],t,str(i))
        if panel:
            panel.add(t,p,dep,sem,s,FX)
            if t+1 in CK:panel.freeze(t+1,s,mx)
        record.update(new=ev['new_voxels'],gain=ev['evidence_delta'])
        if h.get('decision'):
            candidates=np.array(h['decision']['selection']['candidate_xy'])
            record['local']=[]
            for x,y in s.grid._xy_to_px(candidates):
                sl=np.s_[max(0,y-10):y+11,max(0,x-10):x+11]
                a=s.map_2d()[sl];a=a[a>0]
                record['local'].append(float(a.mean()) if len(a) else None)
        if t+1 in CK or t==len(trace)-1:
            obsids=np.flatnonzero(s.observed_flat)
            bands=np.minimum(4,(s.eacc[obsids]*5).astype(int))
            ch=dict(t=t+1,areas=(np.bincount(bands,minlength=5)*.0025).tolist(),targets=[])
            for k in M[i]['reachable_target_ids']:
                a=latest.get(k)
                if a is None:continue
                ch['targets'].append(dict(k=k,binary=avg0(s.observed_flat,a),maximum=avg0(mx,a),
                    acc=avg0(s.eacc,a),count=avg0(counts,a),geometry=avg0(valid_grid,a%1000000)))
            checkpoints.append(ch)
            if g=='M0':
                visits.append((t+1,obsids,bands))
    for ch,(start,a,b) in zip(checkpoints,visits):
        again=np.zeros(s.flat_size,bool)
        for t,v in samples.items():
            if t>=start:again[v]=1
        ch['revisited']=(np.bincount(b[again[a]],minlength=5)*.0025).tolist()
    if panel:np.savez_compressed(OUT/'gt'/f'footprint_{i}.npz',cells=np.flatnonzero(valid_grid).astype(np.int32))
    if panel:panel.finish(out,M[i]['reachable_target_ids'],OUT/'gt'/f'surface_{i}.npz')
    return dict(recovery=3,group=g,task=i,frames=out,checkpoints=checkpoints)
def avg0(x,a):return float(x[a].mean())
def main():
    ART.mkdir(parents=True,exist_ok=True)
    dst=OUT/'gt';dst.mkdir(exist_ok=True)
    r=OfflineRenderer(yaml.safe_load((OLD/'multi_main/M0_s0/hydra/.hydra/config.yaml').read_text()))
    try:
        if not all((dst/f"{i}.npz").exists() for g,i,d,e in multi()):
            ref=OfflineRenderer(yaml.safe_load((OLD/"multi_main/M0_s0/hydra/.hydra/config.yaml").read_text()))
            for g,i,d,e in multi():
                if g!="M0":continue
                ep=F["episodes"][i]
                ref.render(ep,pose_at(rows(d,"common_observation",e)[0],.88))
                check_start(ref.sim,ep,F["goals_by_category"][Path(ep["scene_id"]).name+"_chair"],i)
            ref.close()
        for g,i,d,e in sorted([*multi(),*multi(OUT)],key=lambda a:(a[1],a[0])):
            f=dst/f'{g}_{i}.json.gz'
            if f.exists():
                old=json.load(gzip.open(f))
                if old.get('recovery')==3 or (old['frames'] and all(a['aligned'] for a in old['frames']) and (g!='M0' or (dst/f'surface_{i}.npz').exists())):continue
            data=run(r,g,i,d,e)
            f.with_suffix('.tmp').write_bytes(gzip.compress(json.dumps(data,allow_nan=False).encode()))
            f.with_suffix('.tmp').rename(f)
            print('DONE',g,i,len(data['frames']),sum(not x['aligned'] for x in data['frames']),flush=True)
    finally:r.close()
if __name__=='__main__':main()
