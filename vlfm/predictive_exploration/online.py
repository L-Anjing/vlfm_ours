"""Opt-in online path evaluation, independent sensing and frozen-map queries."""
import json
import numpy as np
from vlfm.lidar.sensor import Sensor,tf
from vlfm.lidar_b.lookahead import Plane,CELL,center
from .candidates import candidate_plan,choose,gains

class Online:
    def __init__(self,p,env,method,out):
        self.p,self.env,self.method,self.out=p,env,method,out
        self.sensor=Sensor();self.cam=Plane();self.laser=Plane();self.selected=None
        self.e=np.zeros(2048**2,'f');self.last=None;self.records=[]
        original=p._explore
        best=p._get_best_frontier
        def explore(obs):
            self.observe()
            return original(obs)
        p._explore=explore
        def select(obs,pts):
            # Run original hold/cycle policy exactly once. Preserve raw semantic state.
            raw,value=best(obs,pts)
            if self.method=='C':return raw,value
            nav=p._discrete
            if nav.plan is not None and nav.next<len(nav.plan['actions']) and nav.anchor is not None and np.linalg.norm(nav.anchor-raw)<.5:
                return raw,value
            points,values=p._sort_frontiers_by_value(obs,pts)
            points=np.asarray(points);values=np.asarray(values,float)
            if len(points)<2:return raw,value
            ix=np.flatnonzero(np.isfinite(values)&(values!=-1))[:5]
            if not len(ix):return raw,value
            # Include the actual original selection as neutral fallback.
            match=np.flatnonzero(np.linalg.norm(points-raw,axis=1)<1e-5)
            if not len(match) or match[0] not in ix:return raw,value
            s=self.pose();features=[]
            for j in ix:
                plan=candidate_plan(nav,p._obstacle_map,s,points[j],10)
                poses=plan.get('prediction_poses',[])
                views=[];supports=[]
                for q in poses:
                    view=self.laser.cast(tf(*q[:2],yaw=q[2]),2)
                    views.append(view.bev[self.laser.state[view.bev]==1]);supports.append(view.support)
                vv=views[-1:] if self.method=='D' else views
                gain=gains(vv,self.cam.state>0,self.e)
                features.append(dict(index=int(j),xy=points[j].tolist(),V=float(values[j]),plan=plan,gain=gain,support=float(np.mean(supports)) if supports else 0,valid=bool(views and np.mean(supports)>=.25)))
            original_index=list(ix).index(match[0])
            # Keep original winner first for stable tie handling.
            order=[original_index]+[k for k in range(len(ix)) if k!=original_index]
            fs=[features[k] for k in order]
            key='accumulated' if self.method in 'FH' else 'binary'
            chosen=choose([x['V'] for x in fs],[x['gain'][key] for x in fs],[x['valid'] for x in fs],'soft' if self.method in 'GH' else 'tie')
            f=fs[chosen];changed=bool(np.linalg.norm(raw-f['xy'])>1e-5)
            self.selected=f
            row=dict(step=int(p._num_steps),method=self.method,original=np.asarray(raw).tolist(),chosen=f['xy'],changed=changed,candidates=features,lidar_known=int(np.count_nonzero(self.laser.state)))
            with (self.out/'prediction.jsonl').open('a') as file:print(json.dumps(row,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item()),file=file,flush=True)
            print('PREDICTIVE',p._num_steps,'plans',len(fs),'valid',sum(x['valid'] for x in fs),'gain',f['gain'],'changed',changed,flush=True)
            if changed:
                p._last_frontier=np.asarray(f['xy']);p._last_value=f['V']
            return np.asarray(f['xy']),f['V']
        p._get_best_frontier=select
        import cv2
        self.video=cv2.VideoWriter(str(out/'visual.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),8,(1600,900))
        self.track=[]
        act=p.act
        def recorded(*args,**kwargs):
            result=act(*args,**kwargs)
            c=p._observations_cache
            if 'robot_xy' in c:
                self.track.append(np.asarray(c['robot_xy']).copy())
                canvas=np.full((900,1600,3),35,np.uint8)
                rgb=c['object_map_rgbd'][0][0]
                canvas[:450,:800]=cv2.resize(np.asarray(rgb)[:,:,::-1],(800,450))
                for col,grid in [(0,p._obstacle_map),(1,None)]:
                    if grid is not None:
                        image=np.full((1000,1000,3),55,np.uint8)
                        image[grid.explored_area.astype(bool)]=(170,220,170)
                        image[grid._map.astype(bool)]=0
                    else:
                        laser=self.laser.state.reshape(2048,2048)[524:1524,524:1524]
                        camera=self.cam.state.reshape(2048,2048)[524:1524,524:1524]
                        image=np.full((1000,1000,3),55,np.uint8)
                        image[laser==1]=230;image[laser==2]=0
                        image[(laser==1)&(camera==0)]=(210,140,65)
                    def xy(q):return tuple(np.rint([500-20*q[1],500+20*q[0]]).astype(int))
                    if len(self.track)>1:cv2.polylines(image,[np.array([xy(q) for q in self.track])],False,(255,230,30),2)
                    for q in np.asarray(c['frontier_sensor']).reshape(-1,2):cv2.circle(image,xy(q),5,(255,80,30),1)
                    if self.selected:
                        plan=self.selected['plan']['prediction_poses']
                        if len(plan)>1:cv2.polylines(image,[np.array([xy(q) for q in plan])],False,(30,230,30),2)
                    cv2.circle(image,xy(c['robot_xy']),7,(30,30,255),-1)
                    canvas[450:900,col*800:(col+1)*800]=cv2.resize(image,(800,450))
                ctrl=getattr(p,'_search_v2',None)
                n=getattr(ctrl,'reported_total',0)
                cv2.putText(canvas,f'{self.method} step {p._num_steps} action {int(result.actions.item())} reports {n}',(820,40),0,.7,(240,240,240),2)
                if self.selected:
                    cv2.putText(canvas,str(self.selected['gain']),(820,85),0,.45,(240,240,240),1)
                cv2.putText(canvas,'Full episodic map 50m x 50m',(820,120),0,.6,(240,240,240),1)
                self.video.write(canvas)
            return result
        p.act=recorded
    def pose(self):
        c=self.p._observations_cache
        return np.r_[c['robot_xy'],c['robot_heading']]
    def observe(self):
        t=int(self.p._num_steps);s=self.pose();base=tf(*s[:2],yaw=s[2])
        raw=np.asarray(self.p._observations_cache['bamos_raw_depth']).squeeze()
        area,new=self.cam.camera(.5+raw[2::4,2::4]*4.5,base,t)
        depth=np.stack([self.env.sim._prev_sim_obs['mid_'+str(k)] for k in range(5)])
        packet=self.sensor.measure(depth,t)
        self.laser.add(*self.sensor.rays(packet,t,base),t)
        # BEV observation opportunity proxy on the same camera coverage support.
        # Pose grouping prevents correlated stationary frames accumulating forever.
        key=tuple(np.r_[np.floor(s[:2]/.5),np.floor(s[2]/np.deg2rad(30))].astype(int))
        if not hasattr(self,'groups'):self.groups=set()
        if key not in self.groups:
            self.groups.add(key)
            d=center(area)-s[:2];dist=np.linalg.norm(d,axis=1)
            angle=np.arctan2(d[:,1],d[:,0])-s[2]
            q=np.clip(1-dist/5,0,1)*np.clip(np.cos(angle),0,1)
            self.e[area]+= (1-self.e[area])*q
        with (self.out/'sensing.jsonl').open('a') as file:
            print(json.dumps(dict(step=t,lidar_known=int(np.count_nonzero(self.laser.state)),camera_known=int(np.count_nonzero(self.cam.state)),new_area=len(new)*CELL)),file=file,flush=True)
