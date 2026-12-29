"""Read-only audit of frozen HM3D departures. Run from the repository root, CPU only."""
import csv, json, math, struct, traceback
from collections import Counter, defaultdict
from pathlib import Path
from functools import lru_cache
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from sklearn.metrics import average_precision_score, roc_auc_score
from scripts.audit.effective_memory_results import (BASE, CACHE, DATA, DISABLED, GROUP, METHODS,
    RESIDUAL, episode, lines, matches, trace, events, metrics, paired, mean, save)
from scripts.audit.region_opportunity import changes, reference, locations
from scripts.eval.evaluate_offline_semantic_decisions import PrefixRegistry
from vlfm.nbv import regional_semantics as semantic
from vlfm.nbv.search_verify_nbv import SearchVerifyConfig, SearchVerifyNBVPlanner
from vlfm.nbv.refbelief_lite import SpatialBeliefMap
from vlfm.nbv.trajectory_search import predict_action_trajectory, evaluate_spatial_gain
from vlfm.navigation.astar_lookahead import build_safe_grid, segment_clear_xy
from vlfm.mapping.obstacle_map import ObstacleMap
from depth_camera_filtering import filter_depth

OUT=GROUP/'pre_exit_audit'
CONFIG=SearchVerifyConfig.from_variant('expected_area_uniform')
SENSOR=CONFIG.sensor
FOCAL=320/math.tan(SENSOR.half_fov_rad)
cv2.setNumThreads(1)


def exits(i,method,row):
    records=trace(METHODS[method],i)
    ev=matches(row,i)
    assert len(records)==500 and row['actions']==[s['action'] for s in records]
    hits={m['gt_idx']:m['discovery_step'] for m in ev['matches']}
    assert abs(metrics(list(hits.values()),ev['n_gt'])['auc']-ev['mt_auc'])<=5.01e-7
    visits,cross=changes(i,records)
    at,portals,goals,_=reference(i)
    pos,_=locations(records)
    path=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pos,axis=0),axis=1))]
    crossing={e['t']:e for e in cross}
    valid=[]
    for j,(a,b,room) in enumerate(visits[:-1]):
        if b not in crossing:continue
        door=crossing[b]['portal']
        assigned=set(np.flatnonzero(goals==room))
        pending=sorted(g for g in assigned if hits.get(g,500)>=b)
        found=[g for g in assigned if a<=hits.get(g,500)<b]
        same=[t for t,end,r in visits[j+1:] if r==room and t in crossing]
        back=min(same) if same else None
        outcomes={}
        for g in pending:
            time=hits.get(g)
            if time is None:outcome='never discovered'
            elif back is not None and back<=time:outcome='discovered after return'
            elif at(pos[time]) not in (-1,room) and not any(r==room and s<=time for s,_,r in visits[j+1:]):
                outcome='discovered from outside'
            else:outcome='uncertain return'
            outcomes[g]=dict(outcome=outcome,discovery=time,delay=time-b if time is not None else None)
        region_doors=sum(room in p[:2] for p in portals)
        productive_return=back is not None and any(back<=hits.get(g,500)<crossing[back]['end'] for g in pending)
        through=a in crossing and crossing[a]['portal']!=door
        category=('partial' if found else 'none this visit') if pending else ('exhausted' if assigned else 'empty')
        valid.append(dict(entry=a,exit=b,room=room,portal=door,doors=region_doors,category=category,
             pending=pending,found=found,prior=bool(set(hits)&assigned-set(pending)-set(found)),
             cross_room_hits=sum(a<=t<b and g not in assigned for g,t in hits.items()),
             through=through,back=back,productive_return=productive_return,
             back_actions=back-b if back is not None else None,back_distance=path[back]-path[b] if back is not None else None,
             outcomes=outcomes))
    return dict(i=i,method=method,n=len(goals),hits=hits,auc=metrics(list(hits.values()),ev['n_gt'])['auc'],exits=valid,
                ambiguous=len(visits)-1-len(valid),terminal=1), records


@lru_cache(maxsize=1)
def surface_scene(base):
    """First-hit queries against static annotated triangles. No simulator or camera rendering."""
    import open3d as o3
    lookup=np.full(1<<24,-1,np.int32)
    for k,color,_,_ in list(csv.reader(open(base+'.semantic.txt')))[1:]:
        lookup[int(color,16)]=int(k)
    with open(base+'.semantic.glb','rb') as f:
        f.seek(12)
        meta=json.loads(f.read(struct.unpack('<II',f.read(8))[0]))
        buf=memoryview(f.read())[8:]
    def view(index):
        v=meta['bufferViews'][index]
        off=v.get('byteOffset',0)
        return buf[off:off+v['byteLength']]
    def array(idx,width):
        a=meta['accessors'][idx]
        assert 'byteStride' not in meta['bufferViews'][a['bufferView']]
        return np.frombuffer(view(a['bufferView']),{5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']],
                             a['count']*width,offset=a.get('byteOffset',0)).reshape(-1,width)
    assert not any(set(n)&{'translation','matrix','scale','rotation'} for n in meta['nodes'])
    xyz,uv,tri,material,atlas=[],[],[],[],[]
    offset=0
    for mesh in meta['meshes']:
        for p in mesh['primitives']:
            attr=p['attributes']
            v=array(attr['POSITION'],3)
            f=array(p['indices'],1).reshape(-1,3).astype('uint32')
            xyz.append(v)
            tri.append(f+offset)
            offset+=len(v)
            uv.append(array(attr['TEXCOORD_0'],2) if 'TEXCOORD_0' in attr else np.zeros((len(v),2)))
            material.append(np.full(len(f),p['material'] if 'TEXCOORD_0' in attr else -1))
    for m in meta['materials']:
        if 'baseColorTexture' not in m.get('pbrMetallicRoughness',{}):
            atlas.append(None)
            continue
        tex=m['pbrMetallicRoughness']['baseColorTexture']['index']
        image=meta['images'][meta['textures'][tex]['source']]
        b,g,r=cv2.imdecode(np.frombuffer(view(image['bufferView']),np.uint8),1).astype(np.int32).transpose(2,0,1)
        atlas.append(lookup[r*65536+g*256+b].astype(np.int16))
    scene=o3.t.geometry.RaycastingScene(nthreads=1)
    faces=np.vstack(tri)
    scene.add_triangles(np.vstack(xyz),faces)
    return scene,faces,np.vstack(uv),np.concatenate(material),atlas


class SurfaceViews:
    """Sparse pixel-centre sampling over the actual GT extent, with occlusion and depth checks."""
    def __init__(self,i,cam_height):
        ep,gt=episode(i)
        self.ids=[x['object_id'] for x in gt]
        self.scene,self.faces,self.uv,self.mat,self.atlas=surface_scene(DATA[i]['scene_id'][:-10])
        self.origin=np.array(ep['start_position'])
        self.transform=Rotation.from_quat(ep['start_rotation'])
        import habitat_sim
        self.nav=habitat_sim.PathFinder()
        assert self.nav.load_nav_mesh(DATA[i]['scene_id'].replace('.glb','.navmesh'))
        self.height=cam_height
        row,col=np.mgrid[4:480:8,4:640:8].reshape(2,-1)
        self.left=(319.5-col)/FOCAL
        self.up=(239.5-row)/FOCAL
        self.error=[]

    def query(self,xy,yaw,depth=None):
        c,s=np.cos(yaw),np.sin(yaw)
        loc=self.origin+self.transform.apply([-xy[1],self.height,-xy[0]])
        floor=loc.copy()
        floor[1]-=self.height
        snapped=np.asarray(self.nav.snap_point(floor))
        if not np.isfinite(snapped).all() or abs(snapped[1]-floor[1])>.5 or np.linalg.norm(snapped[[0,2]]-floor[[0,2]])>.15:
            return np.full(len(self.ids),np.nan),np.zeros(len(self.ids),int)
        loc[1]=snapped[1]+self.height
        rays=self.transform.apply(np.c_[-s-c*self.left,self.up,-c+s*self.left])
        # glTF mesh positions are Habitat (x,-z,y).
        rays=np.c_[np.broadcast_to(loc,(len(rays),3)),rays][:,[0,2,1,3,5,4]]
        rays[:,[1,4]]*=-1
        hit=self.scene.cast_rays(rays.astype(np.float32),nthreads=1)
        z=hit['t_hit'].numpy()
        ok=np.isfinite(z)&(z>=.5)&(z<=SENSOR.max_range_m)
        if depth is not None:
            recorded=depth[4::8,4::8].reshape(-1)
            agrees=abs(z-recorded)<=.08
            if ok.any():self.error.append(float(agrees[ok].mean()))
            ok &= agrees
        distance=z[ok]
        index=hit['primitive_ids'].numpy()[ok]
        u,v=hit['primitive_uvs'].numpy()[ok].T
        coords=np.einsum('ij,ijk->ik',np.c_[1-u-v,u,v],self.uv[self.faces[index]])
        labels=np.full(len(coords),-1)
        textures=self.mat[index]
        for m in np.unique(textures):
            if m<0 or self.atlas[m] is None:continue
            image=self.atlas[m]
            size=np.array(image.shape[::-1])
            sel=textures==m
            x,y=np.clip(coords[sel]*size,0,size-1).astype(int).T
            labels[sel]=image[y,x]
        lateral=distance*self.left[ok]
        quality=np.exp(-.5*((distance-SENSOR.optimal_range_m)/SENSOR.sigma_a_m)**2-.5*(lateral/SENSOR.sigma_r_m)**2)
        quality[np.hypot(distance,lateral)>SENSOR.max_range_m]=0
        # Fourth highest surface Q requires 4 sampled rays (~256 pixel equivalents), not one centroid.
        counts=np.array([sum(labels==g) for g in self.ids])
        score=np.array([np.partition(quality[labels==g],-4)[-4] if n>=4 else 0. for g,n in zip(self.ids,counts)])
        return score,counts


def proxy(safe,xy,h,anchor,n):
    if anchor is None:return []
    tr=predict_action_trajectory(xy,h,anchor,safe,max_actions=n,
        forward_step_m=CONFIG.forward_step_m,turn_angle_deg=CONFIG.turn_angle_deg,
        turn_tol_deg=CONFIG.align_hysteresis_deg)
    if not tr.feasible or not tr.poses:return []
    for act,(point,yaw) in zip(tr.actions,tr.poses):
        if act==1:
            if np.linalg.norm(xy+.25*np.array([math.cos(h),math.sin(h)])-point)>.001:return []
            if not segment_clear_xy(xy,point,safe,1):return []
        xy,h=point,yaw
    return tr.poses


def future_memory(poses,occ,exp):
    spatial=SpatialBeliefMap(sensor=SENSOR)
    for point,yaw in poses:spatial.update(point,yaw,occ,exp)
    return spatial.b_sp


def gextra(c,occ,exp,mem,other):
    # Unknown cells normally start at zero. Charge predicted/observed overlap there too.
    virtual={int(k):float(other.flat[k]) for k in np.flatnonzero((other>0)&~exp)}
    return evaluate_spatial_gain(c.pose_xy,c.yaw,occ,exp,np.maximum(mem,other),None,20,500,SENSOR,
               alpha_0=1.,alpha_1=0.,use_semantics=False,n_rays=CONFIG.n_rays,ray_step_m=CONFIG.ray_step_m,
               decay_length_m=CONFIG.decay_length_m,ell_unknown_m=CONFIG.ell_unknown_m,virtual_q=virtual)[0]


def evidence(c,occ,exp,mem,layer,t,instances):
    # Define blind spots by positive terminal gain, independently of GT labels.
    gains,_,known,w,unknown,u,_=semantic.footprint(c.pose_xy,c.yaw,occ,exp,mem,20,500,CONFIG)
    assert abs(gains[0]-c.j_unc)<1e-6
    mass,signal=layer.cells(t,known)
    norm=max(1e-10,gains[0])
    total=np.sum(w*mass)
    scores=(signal*(w*mass)[:,None,None]).sum(0)/norm
    focus=(np.vstack([known,unknown])-500)/[20,-20]
    weights=np.r_[w,u]
    center=weights@focus/norm
    proximity=max((np.exp(-np.linalg.norm(center-inst.centroid_3d[:2])) for inst in instances),default=0.)
    direction=(scores[1,0]+scores[1,3])/2
    return dict(geometry=c.j_unc,direct=scores[0,0],context=scores[0,3],direction=direction,
                proximity=proximity,combined=c.j_unc*(1+.5*direction),support=total/norm,
                focus=center,known=gains[1],unknown=gains[2])


def local_reason(cfg,t,dec,can,temporal,spatial,pool,aligned):
    if not pool:return 'no safe candidate'
    if not aligned:return 'unresolved replay'
    if t<cfg.local_min_step:return 'initialization'
    if temporal:return 'temporal cooldown'
    if spatial:return 'pose cooldown'
    if not can:return 'lifecycle or fallback'
    if pool[0][0].j_unc<cfg.local_search_min_gain:return 'absolute gain'
    if dec=='local_reobs_start':return 'triggered'
    return 'relative global score'


def departure(i,seq,table):
    folder=CACHE.parent/f'semantic_offline_eval/episode_{i:02}'
    z=np.load(folder/'observations.npz')
    tf=z['transforms']
    pos,head=locations(seq)
    assert np.linalg.norm(tf[:,:2,3]-pos,axis=1).max()<.001
    ep,gt=episode(i)
    cfg=CONFIG
    planner=SearchVerifyNBVPlanner(cfg,1000,20)
    layer=semantic.CausalGrid(1000,20,500,FOCAL)
    registry=PrefixRegistry(gt)
    grid=ObstacleMap(min_height=.61,max_height=.88,agent_radius=.18,area_thresh=1.5,hole_area_thresh=100000)
    surf=SurfaceViews(i,float(tf[0,2,3]))
    # Per-view sparse supports allow retrospective overlap without a map archive.
    frame_map=SpatialBeliefMap(sensor=SENSOR)
    actual=[]
    observed=[]
    onsets=dict(events(seq))
    cached=np.load(CACHE/f'maps_{i:02}.npz')
    maps=cached['maps']
    integral=cached['integral']
    props=np.load(CACHE/f'proposals_{i:02}.npz')['proposals']
    first_event={t:e for e in table['exits'] for t in range(max(e['entry'],e['exit']-6,12),e['exit'])}
    work=[]
    budgets=[]
    replay_errors=[]
    captured=[]
    original=planner._sample_discrete_local_candidates
    def record(*args):
        candidates=original(*args)
        captured.append(candidates)
        return candidates
    planner._sample_discrete_local_candidates=record
    for t,r in enumerate(seq):
        xy=tf[t,:2,3].astype(float)
        h=math.atan2(tf[t,1,0],tf[t,0,0])
        assert abs(np.angle(np.exp(1j*(h-head[t]))))<.001
        with np.load(folder/f'frames/{t:03}.npz') as f:
            depth=f['depth']
        grid.update_map(filter_depth(np.clip((depth-.5)/4.5,0,1),blur_type=None),tf[t],.5,5.,FOCAL,FOCAL,math.radians(79))
        grid.update_agent_traj(xy,h)
        occ=grid._map.astype(bool)
        exp=grid.explored_area.astype(bool)
        planner.update_from_observation(xy,h,grid,step=t)
        mem=planner.spatial_map.b_sp
        assert abs(mem.sum(dtype=float)/400-integral[t])<1e-4
        layer.update(t,xy,h,depth,exp,z['cosines'][t])
        registry.update(r,xy)
        score,seen=surf.query(xy,h,depth)
        observed.append((score,seen))
        frame_map.update(xy,h,occ,exp)
        flat=np.flatnonzero(frame_map.b_sp)
        actual.append((flat,frame_map.b_sp.flat[flat]))
        frame_map.b_sp.flat[flat]=0
        logged=r.get('nbv_decision') or {}
        dec=logged.get('decision','')
        if not dec:continue
        fr=np.asarray(grid.frontiers).reshape(-1,2)
        if len(fr)==1 and not fr.any():fr=np.empty((0,2))
        anchor=planner._active_goal_xy
        captured.clear()
        _,_,_,now=planner.select_and_act(None,xy,h,fr,grid,None,t)
        aligned=(now['decision']==dec and now.get('chosen_goal_xy')==logged.get('chosen_goal_xy')
                 and now.get('plan_len')==logged.get('plan_len'))
        if not aligned:replay_errors.append(t)
        action_event=t in onsets
        if not action_event and (t not in first_event or dec=='local_reobs_exec'):continue
        safe=build_safe_grid(grid,planner._astar_cfg)
        planner._apply_temp_blocked_to_safe_grid(safe,t)
        if action_event:
            # Check against the immediately preceding logged navigation target.
            prev=(seq[t-1].get('nbv_decision') or {}).get('chosen_goal_xy')
            if prev is None or anchor is None or np.linalg.norm(prev-anchor)>.002:anchor=None
            end=onsets[t]
            expected=proxy(safe,xy,h,anchor,end-t)
            budgets.append((t,end,mem.copy(),future_memory(expected,occ,exp) if expected else None,prev))
        if t not in first_event:continue
        e=first_event[t]
        pool=captured[0] if captured else original(xy,h,safe,occ,exp,mem,None,None,np.empty((0,0)),t,set())
        temporal=t-planner._last_local_end_step<cfg.local_cooldown_steps
        cooled=any(t<expiry and np.linalg.norm(center-xy)<=cfg.local_pose_cooldown_radius_m
                    for center,expiry in planner._local_pose_cooldowns)
        gate=local_reason(cfg,t,dec,bool(captured),temporal and not action_event,cooled and not action_event,pool,aligned)
        nearest=min(np.linalg.norm(fr-xy,axis=1),default=None)
        points=props[props[:,0]==t,1:3]
        opening=min(np.linalg.norm(points-xy,axis=1),default=None)
        goal=logged.get('chosen_goal_xy',anchor)
        astar=proxy(safe,xy,h,goal,6)
        direction=astar[-1][0]-xy if astar else None
        natural=future_memory(astar,occ,exp) if astar else None
        state=dict(t=t,exit=e['exit'],room=e['room'],single=e['doors']==1,closest=nearest,
                   free=nearest is None or nearest>=3.5,opening=opening,
                   changed=logged.get('reason','').endswith('switch'),
                   demand=pool[0][0].j_unc if pool else 0.,gate=gate,pose_cooled=cooled and not action_event,
                   temporal=temporal and not action_event,astar=bool(astar),candidates=[])
        for c,_ in pool:
            if c.j_unc<=1e-9:continue
            item=evidence(c,occ,exp,mem,layer,t,registry.registry.instances)
            item.update(cost=len(c.actions),xy=c.pose_xy,yaw=c.yaw,plan=c.actions,
                        surface=surf.query(c.pose_xy,c.yaw)[0],selected=action_event and c is pool[0][0],
                        predicted_extra=gextra(c,occ,exp,mem,natural) if natural is not None else None)
            state['candidates'].append(item)
        if direction is not None and len(state['candidates']) and np.linalg.norm(direction)>.05:
            toward=state['candidates'][0]['focus']-xy
            state['moving_away']=float(-direction@toward/(np.linalg.norm(direction)*max(.001,np.linalg.norm(toward))))
        else:state['moving_away']=None
        state['legal']=len(pool)
        work.append((state,occ,exp,mem.copy(),[c for c,_ in pool if c.j_unc>1e-9]))
    return finish(i,seq,table,work,budgets,actual,observed,surf.error,replay_errors,registry.adjustments)


def union(frames):
    memory=np.zeros((1000,1000),np.float32)
    for ids,quality in frames:
        memory.flat[ids]=np.maximum(memory.flat[ids],quality)
    return memory


def finish(i,seq,table,work,budgets,actual,observed,errors,replay_errors,adjustments):
    pos,h=locations(seq)
    gt_room=reference(i)[2]
    hits=table['hits']
    surface,counts=map(np.array,zip(*observed))
    prefix=np.maximum.accumulate(np.nan_to_num(surface),axis=0)
    by_exit={e['exit']:e for e in table['exits']}
    outcomes=[]
    for t,end,before,natural,anchor in budgets:
        row=dict(t=t,end=end,cost=end-t,anchor=anchor,new_hits=sum(t<x<=end for x in hits.values()),
                 following_hits=sum(end<x<=end+25 for x in hits.values()),complete=end<500)
        outcomes.append(row)
        if end>=500:continue
        view=union(actual[t+1:end+1])
        gain=np.maximum(0,view-before)
        mass=gain.sum(dtype=float)
        row.update(improvement=mass/400,area=(gain>0).sum()/400,new_area=((gain>0)&(before==0)).sum()/400)
        for name,comp in [('astar',natural),('later',union(actual[end+1:end+26]) if end+25<500 else None)]:
            if comp is None:continue
            overlap=np.minimum(gain,np.maximum(0,comp-before)).sum(dtype=float)
            row[name+'_overlap']=overlap/400
            row[name+'_unique']=(mass-overlap)/400
            row[name+'_fraction']=overlap/mass if mass>0 else None
    intervention={t for a,b in events(seq) for t in range(a,b)}
    states=[]
    for state,occ,exp,mem,pool in work:
        t,b=state['t'],state['exit']
        e=by_exit[b]
        states.append(state)
        clean=all((seq[k].get('nbv_decision') or {}).get('decision','').startswith('global_')
                  and k not in intervention for k in range(t,b))
        state.update(clean=clean,loss=False)
        departure_map=union(actual[t+1:b+1])
        remaining=[g for g in range(len(gt_room)) if gt_room[g]==e['room'] and hits.get(g,500)>t]
        registered=seq[t]['mt_n_registered']>0
        # Labels only. Historical selected detections never become features via final matching.
        state['regime']='Continued search' if registered else ('Weak evidence' if np.any(counts[:t+1]>0) else 'Pure context')
        for item,c in zip(state['candidates'],pool):
            item['extra']=gextra(c,occ,exp,mem,departure_map)
            item['targets']=[]
            item['extra_targets']=[]
            item['evidence']=[]
            quality=item.pop('surface')
            item['assessed']=bool(np.isfinite(quality).all())
            item['positive']=any(quality[g]>=.5 and quality[g]>prefix[t,g] for g in remaining)
            item['empty']=not any(quality[g]>0 for g in remaining)
            for g in e['pending']:
                if not (quality[g]>=.5 and quality[g]>prefix[t,g]):continue
                item['targets'].append(g)
                if not clean or quality[g]<=prefix[b,g] or not np.isfinite(surface[t:b+1,g]).all():continue
                item['extra_targets'].append(g)
                # Corroboration only: a genuine later TP at almost the same view, never a simulated registration.
                d=hits.get(g)
                if (d is not None and np.linalg.norm(pos[d]-c.pose_xy)<=.05
                    and abs(np.angle(np.exp(1j*(h[d]-c.yaw))))<=math.radians(3) and counts[d,g]>=4):
                    item['evidence'].append(g)
                if b+12<500 and quality[g]>prefix[b+12,g]:state['loss']=True
            item.pop('focus')
        if not clean or b+12>=500 or any(k in intervention for k in range(b,b+12)) or not any(x['assessed'] for x in state['candidates']):
            state['loss']=None
    for e in table['exits']:
        group=[s for s in states if s['exit']==e['exit']]
        for g,out in e['outcomes'].items():
            target=[(s,x) for s in group for x in s['candidates'] if g in x['targets']]
            extra=[(s,x) for s,x in target if g in x['extra_targets']]
            out.update(reachable=any(s['legal'] for s in group),assessed=any(x['assessed'] for s in group for x in s['candidates']),
                     improved=bool(target),extra=bool(extra),clean_available=any(s['clean'] for s in group),
                     evidence=any(g in x['evidence'] for _,x in extra),
                     supported=any(x['support']>0 for _,x in extra),
                     reasons=sorted(set('selected' if x['selected'] else 'other candidate' if s['gate']=='triggered'
                                 else s['gate'] for s,x in target)))
            if target:
                s,x=min(extra or target,key=lambda row:(row[1]['cost'],-row[1]['extra'],row[0]['t']))
                out.update(step=s['t'],cost=x['cost'],plan=x['plan'],predicted_extra=x['predicted_extra'],
                           recorded_extra=x['extra'],clean=s['clean'],support=x['support'])
    table.update(states=states,budgets=outcomes,agreement=mean(errors),unaligned=replay_errors,
                 corrections=adjustments,missing_surface_poses=int(np.isnan(surface[:,0]).sum()))
    return table


def counts(group):
    es=[(r['i'],e) for r in group for e in r['exits']]
    pairs=[(i,g,x) for i,e in es for g,x in e['outcomes'].items()]
    def subset(entries):
        missing=[e for i,e in entries if e['pending']]
        returned=[e for e in missing if e['back'] is not None]
        opportunities=[x for e in missing for x in e['outcomes'].values()]
        return dict(exits=len(entries),incomplete=len(missing),visits=Counter(e['category'] for i,e in entries),
            previously_productive=sum(e['prior'] for e in missing),returned=len(returned),
            productive_first_returns=sum(e['productive_return'] for e in returned),
            return_actions=mean([e['back_actions'] for e in returned]),return_metres=mean([e['back_distance'] for e in returned]),
            different_portals_transit_proxy=sum(e['through'] for e in missing),cross_room_discoveries=sum(e['cross_room_hits'] for e in missing),
            exit_target_pairs=len(opportunities),unique=len(set((i,g) for i,e in entries for g in e['pending'])),
            outcomes=Counter(x['outcome'] for x in opportunities),delay=mean([x['delay'] for x in opportunities if x['delay'] is not None]))
    first={}
    for i,g,x in pairs:first.setdefault((i,g),x)
    return dict(**subset(es),episodes=len(group),ambiguous=sum(r['ambiguous'] for r in group),terminal=len(group),
        unique_by_first_exit=Counter(x['outcome'] for x in first.values()),
        unique_delay=mean([x['delay'] for x in first.values() if x['delay'] is not None]),
        single=subset([(i,e) for i,e in es if e['doors']==1]),multiple=subset([(i,e) for i,e in es if e['doors']>1]))


def estimate(rows,key):
    present=[(i,r[key]) for i,r in rows if r.get(key) is not None]
    if not present:return None
    data=paired([v for _,v in present],[i for i,_ in present])
    return dict(mean=data['delta'],episodes=len(present),scenes=data['scenes'],ci=data['episode_ci'],cluster_ci=data['scene_ci'])


def discrimination(y,s):
    if len(set(y))<2:return {}
    auc=roc_auc_score(y,s)
    return dict(auroc=auc,pair_accuracy=auc,ap=average_precision_score(y,s))


def semantics(group,slice_name):
    keys=['geometry','direct','context','direction','proximity','combined','shuffle']
    stats=defaultdict(list)
    n=positive=supported=matched=0
    for r in group:
        rng=np.random.default_rng([100,r['i']])
        rows=[]
        comparisons=[]
        for st in r['states']:
            if slice_name!='all' and st['regime']!=slice_name:continue
            usable=[x for x in st['candidates'] if x['assessed'] and (x['positive'] or x['empty'])]
            if not usable:continue
            shuffled=rng.permutation([x['direction'] for x in usable])
            base=len(rows)
            for j,x in enumerate(usable):
                rows.append(dict(**x,shuffle=x['geometry']*(1+.5*shuffled[j])))
            for a,x in enumerate(usable):
                if not x['positive']:continue
                for b,y in enumerate(usable):
                    if not y['positive'] and min(x['geometry'],y['geometry'])>=.8*max(x['geometry'],y['geometry']):
                        comparisons.append((base+a,base+b))
        if not rows:continue
        y=[int(x['positive']) for x in rows]
        n+=len(rows)
        positive+=sum(y)
        supported+=sum(x['support']>0 for x in rows)
        matched+=len(comparisons)
        scores={}
        for key in keys:
            s=np.array([x[key] for x in rows])
            report=discrimination(y,s)
            report['prevalence']=mean(y)
            report['support']=mean([float(x['support']>0) for x in rows])
            if comparisons:report['within_state_similar_gain']=mean([.5+.5*np.sign(s[a]-s[b]) for a,b in comparisons])
            scores[key]=report
            stats[key].append((r['i'],report))
        for key in keys[1:]:
            for metric in ('auroc','ap','within_state_similar_gain'):
                if metric in scores[key]:
                    scores[key][metric+'_minus_geometry']=scores[key][metric]-scores['geometry'][metric]
    return dict(candidates=n,positive=positive,available=supported,pairs=matched,
        scores={k:{metric:estimate(rows,metric) for metric in ('prevalence','support','auroc','pair_accuracy','ap','within_state_similar_gain',
                  'auroc_minus_geometry','ap_minus_geometry','within_state_similar_gain_minus_geometry')} for k,rows in stats.items()})


def predictors(group):
    read={'frontier distance':lambda s:s['closest'],'frontier free':lambda s:int(s['free']),
          'near opening':lambda s:-s['opening'] if s['opening'] is not None else -5.,
          'goal change':lambda s:int(s['changed']),'proxy moving away':lambda s:s['moving_away'],
          'local demand':lambda s:s['demand']}
    out={}
    for key,fn in read.items():
        rows=[]
        total=positives=0
        for r in group:
            states=[s for s in r['states'] if s['loss'] is not None and fn(s) is not None]
            y=[int(s['loss']) for s in states]
            total+=len(y)
            positives+=sum(y)
            rows.append((r['i'],discrimination(y,[fn(s) for s in states])))
        out[key]=dict(n=total,positive=positives,auroc=estimate(rows,'auroc'),ap=estimate(rows,'ap'))
    states=[s for r in group for s in r['states']]
    out['frontier_free_v_single_portal']=dict(
        states=len(states),no_frontier=sum(s['closest'] is None for s in states),joint=sum(s['free'] and s['single'] for s in states),
        single=sum(s['single'] for s in states),free=sum(s['free'] for s in states))
    return out


def budget(group):
    data=[b for r in group for b in r['budgets']]
    out=dict(triggers=len(data),actions=sum(b['cost'] for b in data),share=sum(b['cost'] for b in data)/(500*len(group)),
             discoveries=sum(b['new_hits'] for b in data),complete=sum(b['complete'] for b in data))
    for key in ('improvement','area','new_area','astar_fraction','later_fraction','astar_unique','later_unique'):
        values=[b[key] for b in data if b.get(key) is not None]
        out[key]=dict(n=len(values),mean=mean(values),quantiles=np.quantile(values,[.1,.5,.9]) if values else [])
    for name in ('astar','later'):
        available=[b for b in data if name+'_overlap' in b]
        out[name+'_proxy']=dict(available=len(available),missing=len(data)-len(available),
            weighted_overlap=sum(b[name+'_overlap'] for b in available)/max(1e-10,sum(b['improvement'] for b in available)),
            overlap_equivalent_actions=sum(b['cost']*(b[name+'_fraction'] or 0) for b in available),
            high_overlap_no_discovery_actions=sum(b['cost'] for b in available if (b[name+'_fraction'] or 0)>=.8 and not b['new_hits']))
    return out


def funnel(r):
    entries=defaultdict(list)
    for e in r['exits']:
        for g,x in e['outcomes'].items():entries[g].append(x)
    report=dict(remaining=len(entries))
    for key in ('reachable','assessed','improved','extra','supported','evidence'):
        report[key]=sum(any(x[key] for x in values) for values in entries.values())
    for name in ('never discovered','discovered after return','discovered from outside','uncertain return'):
        report[name]=sum(values[0]['outcome']==name for values in entries.values())
    report['achievable_then_missed']=sum(g not in r['hits'] and any(x['extra'] for x in v) for g,v in entries.items())
    report['achievable_then_found']=report['extra']-report['achievable_then_missed']
    report['exits']=len(r['exits'])
    report['incomplete']=sum(bool(e['pending']) for e in r['exits'])
    # One earliest nominal success per GT. A shared (time, action list) is charged once.
    interventions=defaultdict(list)
    for g,values in entries.items():
        choices=[x for x in values if x['extra'] and x['step']+x['cost']<min(500,r['hits'].get(g,500))]
        if choices:
            x=min(choices,key=lambda d:(d['step']+d['cost'],d['cost']))
            interventions[(x['step'],tuple(x['plan']))].append(g)
    timing=dict(r['hits'])
    costs={}
    origin={}
    for (t,plan),targets in sorted(interventions.items()):
        if t in costs:continue
        costs[t]=len(plan)
        timing.update(dict.fromkeys(targets,t+len(plan)))
        origin.update(dict.fromkeys(targets,t))
    gross=metrics(list(timing.values()),r['n'])['auc']
    delayed=[t+sum(cost for step,cost in costs.items() if step<origin.get(g,t)) for g,t in timing.items()]
    net=metrics(delayed,r['n'])['auc']
    report.update(extra_actions=sum(costs.values()),new=sum(g not in r['hits'] for g in timing),
                  earlier=sum(t<r['hits'].get(g,0) for g,t in timing.items()),
                  gross=gross-r['auc'],charged=net-r['auc'])
    return report


def primary(rows,limit):
    included=[r for r in rows if r['n']>=limit]
    methods={k:[r for r in included if r['method']==k] for k in (RESIDUAL,DISABLED)}
    group=methods[RESIDUAL]
    assert [r['i'] for r in group]==[r['i'] for r in methods[DISABLED]]
    result=dict(regional_exits={k:counts(v) for k,v in methods.items()})
    by_ep=[(a['i'],counts([a]),counts([b])) for a,b in zip(group,methods[DISABLED])]
    result['residual_minus_disabled']={key:paired([x[key]-y[key] for _,x,y in by_ep],[i for i,_,_ in by_ep])
                       for key in ('exits','incomplete','unique','exit_target_pairs','productive_first_returns')}
    if not all('states' in r for r in group):return result
    fb=[(r['i'],funnel(r)) for r in group]
    result['funnel']={k:sum(x[k] for i,x in fb) for k in fb[0][1] if k not in ('gross','charged')}
    result['optimistic_auc_change']={k:estimate(fb,k) for k in ('gross','charged')}
    ss=[s for r in group for s in r['states']]
    opportunities=[o for r in group for e in r['exits'] for o in e['outcomes'].values()]
    extra=[x for s in ss for x in s['candidates'] if x['extra_targets']]
    result['feasibility']=dict(departure_states=len(ss),ordinary=sum(s['clean'] for s in ss),
        astar_states=sum(s['astar'] for s in ss),intervened_or_nonordinary=sum(not s['clean'] for s in ss),
        exit_pairs_without_clean_state=sum(not o['clean_available'] for o in opportunities),
        gates=Counter(s['gate'] for s in ss),
        no_candidate_states=sum(not s['legal'] for s in ss),
        unsupported_target_pairs=sum(not o['assessed'] for o in opportunities),
        both_cooldowns=sum(s['temporal'] and s['pose_cooled'] for s in ss),
        exit_pairs_with_improvement=sum(o['improved'] for o in opportunities),
        intervention_or_unknown_only=sum(o['improved'] and not o['clean_available'] for o in opportunities),
        exit_pairs_with_extra=sum(o['extra'] for o in opportunities),
        improved_opportunity_reasons=Counter(k for o in opportunities for k in o['reasons']),
        extra_opportunity_reasons=Counter(k for o in opportunities if o['extra'] for k in o['reasons']),
        clean_extra_candidates=len(extra),extra_zero_grid_gain=sum(x['extra']<=1e-9 for x in extra),
        mean_recorded_extra=mean([x['extra'] for x in extra]),
        mean_predicted_extra=mean([x['predicted_extra'] for x in extra if x['predicted_extra'] is not None]),
        predicted_available=sum(x['predicted_extra'] is not None for x in extra),
        loss_predictors=predictors(group))
    result['semantic_evidence']={k:semantics(group,k) for k in ('all','Pure context','Weak evidence','Continued search')}
    result['local_budget']=budget(group)
    if limit==2 and len(group)==17:assert (result['local_budget']['triggers'],result['local_budget']['actions'])==(212,903)
    result['nominal_auc'] = mean([r['auc'] for r in group])
    result['paired_net_budget']=estimate([(r['i'],dict(actions=budget([r])['astar_proxy']['high_overlap_no_discovery_actions']
                          -funnel(r)['extra_actions'])) for r in group],'actions')
    return result


def records(rows):
    for r in rows:
        i=r['i']
        gt=episode(i)[1]
        meta=dict(method=r['method'],episode=DATA[i]['episode_id'],scene=Path(DATA[i]['scene_id']).name,n_gt=len(gt))
        for e in r['exits']:
            info={k:v for k,v in e.items() if k not in ('pending','outcomes','found')}
            for g in e['pending'] or [None]:
                label=gt[g]['object_id'] if g is not None else None
                yield dict(**meta,kind='exit',**info,remaining=len(e['pending']),regional_tp=len(e['found']),
                           object_id=label,**e['outcomes'].get(g,{}))
        for b in r.get('budgets',[]):yield dict(**meta,kind='maneuver',**b)
        for s in r.get('states',[]):
            fields={k:v for k,v in s.items() if k!='candidates'}
            selected=s['candidates']
            yield dict(**meta,kind='departure state',**fields,views=len(selected),
                       improved_views=sum(bool(c['targets']) for c in selected),
                       extra_views=sum(bool(c['extra_targets']) for c in selected),
                       available_views=sum(c['support']>0 for c in selected))


def analyze(i):
    row=lines(BASE/'episodes_summary.jsonl')[i]
    a,seq=exits(i,RESIDUAL,row)
    result=departure(i,seq,a)
    # Discard per-view details not needed by episode aggregation.
    for s in result['states']:
        for x in s['candidates']:
            for k in ('xy','yaw','known','unknown','plan','cost'):x.pop(k,None)
    print('Verified episode',i,'depth agreement',result['agreement'],'decision mismatches',len(result['unaligned']),
          'states',len(result['states']),'actions',sum(b['cost'] for b in result['budgets']),flush=True)
    return result


def audit():
    from multiprocessing import get_context
    import yaml
    frozen=json.loads((GROUP/'random_reobs/manifest.json').read_text())['config']
    for key in ('sensor','local_min_step','local_cooldown_steps','local_pose_cooldown_steps',
                'local_pose_cooldown_radius_m','local_search_min_gain','local_rel_score_ratio',
                'local_max_actions','lambda_cost','lambda_local_action','alpha_0','alpha_1','spatial_gain_mode'):
        assert frozen[key]==CONFIG.to_dict()[key],key
    assert CONFIG.disable_spatial_zeroing
    rows=[]
    for method in [RESIDUAL,DISABLED]:
        d=METHODS[method]
        cfg=yaml.safe_load((d/'hydra/.hydra/config.yaml').read_text())['habitat']
        assert cfg['seed']==100 and cfg['environment']['max_episode_steps']==500
        for i,row in enumerate(lines(d/'episodes_summary.jsonl')):
            assert row['ep_idx']==i and row['global_nav_backend']=='pointnav' and row['multitarget_no_stop']
            score=row['score_components']
            assert (score['alpha_0'],score['alpha_1'],score['lambda_cost'])==(1.,0.,.025)
            if method==RESIDUAL:assert row['sv_variant']=='expected_area_uniform'
            result,_=exits(i,method,row)
            if result['n']:rows.append(result)
    group=[r for r in rows if r['method']==RESIDUAL]
    assert len(group)==23 and sum(r['n'] for r in group)==94
    if (OUT/'summary.json').exists() and json.loads((OUT/'summary.json').read_text()).get('status')=='complete':
        raise FileExistsError('Completed audit preserved')
    info=dict(status='regional exits complete; candidate analysis running',
        input={k:str(METHODS[k]) for k in (RESIDUAL,DISABLED)},episode_ids=[r['i'] for r in group],
        excluded='Episode 6 has no same-floor GT. Single-target episodes excluded only from MT-17.',
        preset=CONFIG.variant_name,parameters={k:v for k,v in frozen.items() if k.startswith('local_') or k in
             ('sensor','n_rays','ray_step_m','decay_length_m','ell_unknown_m','alpha_0','alpha_1','lambda_cost','lambda_local_action')},
        definitions=dict(
        exits='Same reference segmentation. Only crossings matched to physical seams per changes(). Half-open visits. Discovery at crossing is after exit. Productive return means first confirmed return visit found a pending target. No inference of unnecessary transit.',
        visibility='Offline mesh first-hit instance texture at 80x60 pixel centres, observed depth tolerance 8cm. Offline NavMesh floor correction, missing if horizontal snap exceeds 15cm or height difference exceeds 50cm. Fourth strongest Gaussian ray Q >=.5 (~256 pixel equivalents), improving over previous best. No centre-only labels. Sparse proxy; not a detector.',
        reach='Original BFS pool after safety and 28 terminal cap, including rotations. Reachability alone says nothing about viewing target. Final six in-region steps, exclude executing local queue. Only Residual has cached RGB-D. Gate attribution uses matched decisions and nonexclusive target-pair labels. No neighborhood zeroing in this preset.',
        extra='Recorded best through first outside frame incl exit, from state before crossing. Clean requires all intervening actions global. Intervened departures excluded from extra, never treated as unassisted. ExpectedArea attenuation on identical frozen rays, including later measured overlap in then-unknown cells. A* is separate six-action kinematic proxy. Missing proxy is not zero gain.',
        support='Positive local gain supported by historical semantic mass. Does not imply predictive power. Registration corroboration requires actual later matched discovery within 5cm and 3 degrees plus actual depth-confirmed GT pixels. No detector simulation.',
        registration='GT outcome uses canonical final matched IDs at discovery time. Causal features never use those matches. Any same-class registered instance defines continued search.',
        evidence='Causal depth-truncated BLIP ITC on known marginal footprint. Direct whole frame, explicit context, mean of directional direct and explicit. Combined = gain times (1 + 0.5 directional). Prefix registered centroid proximity from sampled clouds. Negative control permutes direction within decision. Compare enhanced versus geometry on identical rows. No fitting.',
        labels='Only terminal views with positive gain; positive means a current-room, still unregistered by canonical timestamp target improves. Negative means no sampled support on remaining targets. Intermediate cases excluded. Regimes use prefix registration or any earlier/current same-class surface pixel. PairAcc is AUROC; stricter matched pairs share time and region with smaller gain >=80% of larger.',
        features='Among pre-exit states predict at least one clean improvement also absent for 12 steps after exit, excluding post-exit local actions. Retrospective sampling is not a general online classifier. Test raw frontier distance >=3.5m or no frontier separately against portal count; openings from causal cached wall geometry.',
        overlap='Same duration A* toward pre-trigger logged stable anchor, reject invalid snaps or missing anchor. Dense Q measured end minus trigger, compared cell-wise with A* or following 25 logged frames. 80% overlap without new TP is diagnostic only; final truncated observations excluded. Neither overlap nor equivalent actions guarantees removable steps.',
        auc='Optimistic, only clean extra views. One earliest nominal TP per ID, at most one plan per decision. Gross grants TP after plan. Charged also delays all downstream discoveries, including added instances, clipping at 500. No route rejoin or perception guarantee. No additional observations fabricated.',
        statistics='Within-episode ranking then macro over eligible episodes. Paired 5000 episode and cluster bootstraps; scene count is small. All labels are retrospective.'))
    split={'MT-17':2,'Valid-23':1}
    for name,k in split.items():info[name]=primary(rows,k)
    save(OUT/'summary.json',info)
    save(OUT/'opportunities.csv',list(records(rows)))
    print('Exit counts',info['MT-17']['regional_exits'],flush=True)
    with get_context('spawn').Pool(2) as pool:
        processed=pool.map(analyze,[r['i'] for r in group],chunksize=1)
    rows=processed+[r for r in rows if r['method']==DISABLED]
    for name,k in split.items():info[name]=primary(rows,k)
    info['episodes']=[dict(method=r['method'],episode=r['i'],regional=counts([r]),
          **(dict(funnel=funnel(r),local_budget=budget([r]),depth_agreement=r['agreement'],
                  unmatched_steps=r['unaligned'],missing_floor_poses=r['missing_surface_poses'],
                  prefix_adjustments=r['corrections']) if 'states' in r else {})) for r in rows]
    info['status']='complete'
    save(OUT/'opportunities.csv',list(records(rows)))
    save(OUT/'summary.json',info)
    for name,k in split.items():
        data=info[name]
        print(name,'unique opportunities',data['funnel'],'AUC scenarios',data['optimistic_auc_change'],
              'local overlap',data['local_budget']['astar_proxy'],flush=True)


if __name__=='__main__':
    try:
        audit()
    except Exception:
        path=OUT/'summary.json'
        if path.exists():
            state=json.loads(path.read_text())
            if state.get('status')!='complete':
                state.update(status='failed',error=traceback.format_exc()[-1600:])
                save(path,state)
        raise
