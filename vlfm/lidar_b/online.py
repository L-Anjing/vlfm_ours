"""Install on one experiment policy instance. Deployment and A retain M0 selection."""
import json,hashlib
import numpy as np
from time import perf_counter as now
from vlfm.lidar.sensor import Sensor,tf
from vlfm.search_v2.controller import _finite_round
from .lookahead import C,CELL,Plane,candidate,rank

def no_frontier(grid,xy,depth,step):
    if not np.isfinite(xy).all() or not np.any((depth>0)&(depth<1)):return 'sensor_invalid'
    if np.max(np.abs(xy))>=grid.size/40-.25:return 'map_edge'
    if not grid.explored_area.any():return 'empty_explored'
    if not grid._navigable_map.any():return 'closed_after_inflation'
    import cv2
    from frontier_exploration.frontier_detection import detect_frontier_waypoints
    mask=cv2.dilate(grid.explored_area.astype('uint8'),np.ones((5,5),'B'))
    def exists(m):return len(detect_frontier_waypoints(m.astype('uint8'),mask.copy(),0))>0
    if exists(grid._navigable_map):return 'area_filtered'
    if exists(~grid._map.astype(bool)):return 'inflation_limited'
    return 'no_executable_frontier'

def alternatives(pts,failed):
    return [j for j,p in enumerate(pts) if all(np.linalg.norm(p-q)>C.avoid_radius for q in failed)]

def retry(pointnav,pts,chosen,available,order):
    tried=[chosen]
    for _ in range(C.retries):
        choices=alternatives(pts,[pts[j] for j in tried])
        choices=[j for j in choices if j in available]
        if not choices:break
        j=order(choices)
        tried.append(j)
        action=pointnav(pts[j],stop=False)
        if int(action.item())!=0:return action,tried
    return None,tried

def digest(*args):
    h=hashlib.sha256()
    for a in args:h.update(np.ascontiguousarray(a))
    return h.hexdigest()

class Online:
    def __init__(self,ctrl,group,out,override):
        self.ctrl=ctrl;self.group=group;self.out=out;self.override=override
        self.cam=Plane();self.laser=Plane();self.sensor=Sensor()
        self.policy=ctrl.policy
        self.reset()
    def reset(self):
        self.cam.reset();self.laser.reset()
        self.history=[];self.delay=[];self.row={};self.frames=0;self.seen=0
    def observe(self,policy,rgb,raw,pose,*args,**kw):
        t=policy._num_steps
        if t==0 and self.frames:self.reset()
        assert self.frames==t
        self.frames+=1
        s=now()
        self.ctrl.surface.enabled=True
        self.original_observe(policy,rgb,raw,pose,*args,**kw)
        surface=self.ctrl.surface
        vg=surface.last.get("view_group")
        if vg is not None:
            _,_,ids,q=surface.views[vg]
            surface.emax[ids]=np.maximum(surface.emax[ids],q)
        ev=now()
        xy=pose[:2,3]
        base=tf(*xy,yaw=policy._observations_cache['robot_heading'])
        area,new=self.cam.camera(.5+raw[2::4,2::4]*4.5,base,t)
        self.current=area
        self.seen+=len(new)
        b=now()
        self.laser.add(*self.sensor.rays(self.packet,t,base),t)
        self.row=dict(t=t,new_area=len(new)*CELL,visible=len(area)*CELL,coverage=self.seen*CELL,
            mapping_ms=(now()-b)*1e3,camera_ms=(b-ev)*1e3,evidence_ms=(ev-s)*1e3,reason='init',
            raw_hash=digest(raw,rgb),reset=0)
        self.history.append(np.r_[xy,base[:2,0]])
        if t%25==0:
            c=self.cam.state.reshape(2048,2048)[524:1524,524:1524]>0
            e=self.ctrl.grid.explored_area.astype(bool)
            self.row.update(camera_only_vs_explored=np.sum(c&~e)*CELL,explored_only=np.sum(e&~c)*CELL)
    def select(self,policy,obs,raw,pts,vals):
        start=now()
        t=policy._num_steps;c=self.ctrl
        robot=policy._observations_cache['robot_xy']
        pts=np.asarray(pts,float)
        self.pts=pts;self.vals=vals
        hi=c._hold_index(policy,pts,vals,robot)
        self.row.update(held=hi is not None,reason='hold' if hi is not None else 'semantic',
                        last_value=policy._last_value,semantic_top=pts[0],original=hi if hi is not None else 0)
        self.delay=[(end,p) for end,p in self.delay if t<end]
        self.available=alternatives(pts,[p for end,p in self.delay])
        if not self.available:self.available=list(range(len(pts)))
        self.dist=np.linalg.norm(pts-robot,axis=1)
        self.features=None
        if hi is None:
            point=policy._pointnav_policy
            self.row["pre_state"]=digest(point.pointnav_test_recurrent_hidden_states.cpu().numpy(),point.pointnav_prev_actions.cpu().numpy(),policy._last_goal,self.cam.state,self.laser.state,c.surface.e2d)
        def prepare():
            if self.features is not None:return
            b=now()
            hist=self.history[-C.history_steps-1:-5]
            self.features=[dict(candidate(self.cam,self.laser,c.surface,p,robot,hist),xy=p,id=j,V=vals[j]) for j,p in enumerate(pts)]
            self.row.update(prediction_ms=(now()-b)*1000,features=self.features)
        self.prepare=prepare
        if hi is None:
            prepare()
            allowed=[j for j in self.available if not policy._acyclic_enforcer.check_cyclic(robot,pts[j],tuple(vals[:2]))]
            if allowed:
                self.available=allowed
                plans={g:rank(g,vals,self.features,self.dist,allowed) for g in 'BCDEFGHI'}
                plan=plans['B' if self.group=='A' else self.group]
                j=plan['choice']
                if self.override and t==self.override['step']:
                    j=self.override['index']
                    assert j in allowed and np.allclose(pts[j],self.override['xy'],atol=.0001)
                self.row.update(original=allowed[0],choices={g:z['choice'] for g,z in plans.items()},
                    scores=plan,reason=plan['reason'],allowed=allowed,rank_top=j,blocked=len(pts)-len(allowed))
                # Original select still updates raw values, signature, cycle history and tracks.
                original=c._select_from_ordered
                if self.group!='A':
                    c._select_from_ordered=lambda *a,**k:(j,0,0,False)
                try:result=self.original_select(policy,obs,raw,pts,vals)
                finally:c._select_from_ordered=original
            else:result=self.original_select(policy,obs,raw,pts,vals)
        else:result=self.original_select(policy,obs,raw,pts,vals)
        idx=c.pending_decision['chosen']['index_base']
        assert hi is None or hi==idx
        assert float(policy._last_value)==float(vals[idx])
        self.row.update(chosen=idx,value=vals[idx],goal=pts[idx],selection_ms=(now()-start)*1e3)
        return result
    def explore(self,obs):
        p=self.policy;t=p._num_steps
        act=self.original_explore(obs)
        if int(act.item())!=0:return act
        xy=p._observations_cache['robot_xy']
        if 'chosen' not in self.row:
            self.row.update(reason=no_frontier(self.ctrl.grid,xy,p._observations_cache['bamos_raw_depth'],t),empty=True)
            return act
        j=self.row['chosen']
        self.row.update(unexpected=True,reason='local_reached' if self.dist[j]<p._pointnav_stop_radius else 'local_failure')
        if self.group=='A':return act
        self.prepare()
        def pick(ids):return rank(self.group,self.vals,self.features,self.dist,ids)['choice']
        new,tried=retry(p._pointnav,self.pts,j,self.available,pick)
        self.row['attempts']=tried
        if new is None:return act
        for z in tried[:-1]:self.delay.append((t+C.avoid_steps,self.pts[z].copy()))
        k=tried[-1]
        p._last_frontier=self.pts[k].copy();p._last_value=float(self.vals[k])
        p._acyclic_enforcer.add_state_action(xy,p._last_frontier,tuple(self.vals[:2]))
        self.row.update(recovered=True,chosen=k,goal=p._last_frontier,value=p._last_value)
        self.ctrl.pending_decision['chosen'].update(xy=p._last_frontier.tolist(),index_base=k,value=p._last_value,reason='recovery')
        return new
    def finish(self,policy,action,mode):
        self.original_finish(policy,action,mode)
        vm=policy._value_map
        self.row.update(action=action,vc_hash=digest(vm._value_map,vm._map),
                        map_hash=digest(self.ctrl.grid._map,self.ctrl.grid.explored_area))
        if self.row.get('features'):
            point=policy._pointnav_policy
            self.row['state']=digest(point.pointnav_test_recurrent_hidden_states.cpu().numpy(),point.pointnav_prev_actions.cpu().numpy())
        with (self.out/'decisions.jsonl').open('a') as f:
            print(json.dumps(_finite_round(self.row),allow_nan=False,separators=(',',':')),file=f)
        if hasattr(self,'record'):self.record(self,policy)
def attach(ctrl,group,out,override=None):
    assert group in 'ABCDEFGHI' and ctrl.config.persistence=='original' and ctrl.config.selection=='original'
    hook=Online(ctrl,group,out,override)
    p=ctrl.policy
    hook.original_select=ctrl.select_frontier;ctrl.select_frontier=hook.select
    hook.original_observe=ctrl.observe_evidence;ctrl.observe_evidence=hook.observe
    hook.original_explore=p._explore;p._explore=hook.explore
    hook.original_finish=ctrl.finish;ctrl.finish=hook.finish
    reset=p._pointnav_policy.reset
    def log_reset():
        if hook.row:hook.row['reset']+=1
        reset()
    p._pointnav_policy.reset=log_reset
    return hook
