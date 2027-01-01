"""Frozen-map 12-action ExpectedArea envelopes. No writes to the live planner."""
import math
import numpy as np
from numba import njit
from vlfm.navigation.astar_lookahead import LookaheadTracker,plan_path,segment_clear_xy
from vlfm.navigation.discrete import advance,Params
CONTROLS=('equal_horizon_coverage','equal_horizon_latency')
MOTION=Params(.25,30,.18,.88,False,79)
def horizon(t):return min(12,max(0,499-t))
def admissible(m,t):return 1<=m<=min(6,horizon(t))
def complete(actions,poses,h):return 0<h<=12 and len(actions)==len(poses)==h

@njit
def _rays(x,y,ch,sh,ca,sa,occ,exp,mem):
    # Match the original insertion order and tie breaking: minimum r on known,
    # largest visibility on unknown, first sampled r on equal visibility.
    n=len(occ);origin=n//2
    slots=np.full((125,125),-1,np.int32)
    a0=round(x*20+origin)-62;b0=round(origin-y*20)-62
    flat=np.empty(2220,np.int32);r=np.empty(2220);pv=np.empty(2220);m=0
    for angle in range(37):
        u=0.;started=False
        for j in range(1,61):
            d=j*.05;i=round((x+d*ca[angle])*20+origin);k=round(origin-(y+d*sa[angle])*20)
            if i<0 or k<0 or i>=n or k>=n or occ[i,k]:break
            if exp[i,k]:
                if started:break
                p=1.
            else:
                if started:u+=.05
                started=True;p=math.exp(-u*(1/1.2))
                if p<.05:break
            if d<.5:continue
            s=slots[i-a0,k-b0]
            if s<0:
                s=m;m+=1;slots[i-a0,k-b0]=s;flat[s]=i*n+k
            elif (started and p<=pv[s]) or (not started and d>=r[s]):continue
            r[s]=d;pv[s]=p
    q=np.empty(m);w=np.empty(m);height=np.empty(m)
    for s in range(m):
        i=flat[s]//n;k=flat[s]%n
        dx=(i-origin)/20.-x;dy=(origin-k)/20.-y
        u=dx*ch+dy*sh;v=-dx*sh+dy*ch
        q[s]=math.exp(-.5*(v*v)*4-.5*(u-1.75)**2)
        w[s]=pv[s]*math.exp(-r[s]*(1./3))
        height[s]=max(0.,q[s]-(mem[i,k] if exp[i,k] else 0.))
    return flat[:m],q,w,height

@njit
def _integral(ids,h,w,frame,H,area):
    # Each cell occurs at most once per frame. Recompute the exact envelope
    # only when a new rectangle arrives, in stable cell-ID summation order.
    out=np.zeros(H)
    order=np.argsort(ids)
    bounds=np.zeros(H);weights=np.zeros(H);at=np.empty(H,np.int32)
    i=0
    while i<len(order):
        start=i;v=ids[order[i]]
        for k in range(H):at[k]=-1
        while i<len(order) and ids[order[i]]==v:
            p=order[i];at[frame[p]]=p;i+=1
        length=0;value=0.
        for k in range(H):
            p=at[k]
            if p>=0 and h[p]>0:
                j=length
                while j>0 and bounds[j-1]>h[p]:
                    bounds[j]=bounds[j-1];weights[j]=weights[j-1];j-=1
                bounds[j]=h[p];weights[j]=w[p];length+=1
                top=0.;value=0.
                for a in range(length-1,-1,-1):
                    top=max(top,weights[a])
                    value+=top*(bounds[a]-(bounds[a-1] if a else 0.))
            out[k]+=value*area
    return out

def coverage(views,area=.0025):
    if not 1<=len(views)<=12:raise ValueError('one to twelve post-action views required')
    ids,_,w,h=zip(*views)
    frame=np.repeat(np.arange(len(views),dtype=np.int32),[len(a) for a in ids])
    return _integral(np.concatenate(ids),np.concatenate(h),np.concatenate(w),frame,len(views),float(area))

class Frozen:
    def __init__(self,occ,exp,mem):
        self.maps=occ,exp,mem
        self.memo={}
        self.angles=np.linspace(-np.deg2rad(39.5),np.deg2rad(39.5),37)
    def frame(self,pose):
        key=tuple(map(float,pose))
        if key not in self.memo:
            x,y,heading=key
            a=self.angles+heading
            self.memo[key]=_rays(x,y,math.cos(heading),math.sin(heading),np.cos(a),np.sin(a),*self.maps)
        return self.memo[key]
    def curve(self,poses):return coverage([self.frame(p) for p in poses])
def winner(rows,measure,h):
    def score(r):
        v=r['curve'][:h]
        return float(v[-1] if measure=='coverage' else sum(v))
    if not rows or h<=0 or not rows[0].get('curve'):return 0
    # Rows already in stable BFS order. Index zero always wins an exact tie.
    return max((j for j,r in enumerate(rows) if r.get('curve') and len(r['curve'])>=h),
               key=lambda j:(score(rows[j]),-rows[j]['m'],-j))
class Transit:
    def __init__(self,grid,labels,goal,config):
        self.grid=grid;self.labels=labels;self.goal=np.asarray(goal);self.config=config
        self.cache={}
    def path(self,xy):
        c=self.grid.xy_to_cell(xy)
        if c not in self.cache:self.cache[c]=plan_path(xy,self.goal,self.grid,self.config,self.labels)
        return self.cache[c]
    def remaining(self,xy):
        if np.linalg.norm(xy-self.goal)<=.65:return 0.
        p=self.path(xy)
        return float(p.length) if p.reachable else None
    def forecast(self,origin,steps):
        state=np.asarray(origin,float)
        actions=[];poses=[]
        if not steps:return actions,poses,'complete'
        if np.linalg.norm(state[:2]-self.goal)<=.65:return actions,poses,'arrival'
        plan=self.path(state[:2])
        if not plan.reachable:return actions,poses,plan.reason
        tracker=LookaheadTracker(self.config);tracker.set_path(plan.path_xy)
        clear=lambda a,b:segment_clear_xy(a,b,self.grid,self.config.line_sample_cells)
        for _ in range(steps):
            if np.linalg.norm(state[:2]-self.goal)<=.65:return actions,poses,'arrival'
            if np.linalg.norm(state[:2]-plan.approach_xy)<=self.config.arrival_tolerance_m:
                return actions,poses,'approach_arrival'
            a=tracker.decide(state[:2],state[2],clear_fn=clear)['action']
            if a not in (1,2,3):return actions,poses,'no_action'
            nxt=advance(state,a,MOTION)
            if a==1 and not clear(state[:2],nxt[:2]):return actions,poses,'blocked'
            actions.append(int(a));poses.append(nxt.tolist());state=nxt
        return actions,poses,'complete'
def compare(t,start,pool,transit,frozen):
    h=horizon(t);rows=[]
    for j,c in enumerate([None]+pool):
        acts=[] if j==0 else list(c.actions)
        poses=[] if j==0 else [[float(p[0]),float(p[1]),float(a)] for p,a in c.poses_seq]
        m=len(acts)
        row=dict(m=m,local=acts.copy(),actions=acts,poses=poses)
        rows.append(row)
        if j:row.update(legacy=[c.j_unc,c.score])
        if h==0 or (j and not admissible(m,t)):
            row['status']='budget';continue
        if len(poses)!=m:raise ValueError('unaligned local sequence')
        if j and rows[0]['status']!='complete':
            row['status']='normal_incomplete';continue
        a,q,why=transit.forecast(poses[-1] if poses else start,h-m)
        acts.extend(a);poses.extend(q)
        row['status']=why
        if not complete(acts,poses,h):
            if why=='complete':row['status']='short'
            continue
        curve=frozen.curve(poses)
        row.update(curve=curve.tolist(),coverage=float(curve[-1]),latency=float(sum(curve)))
    winners={m:winner(rows,m,h) for m in ('coverage','latency')}
    diagnostic={m:winner(rows,m,6) for m in winners} if h==12 else {}
    return dict(t=t,h=h,rows=rows,winners=winners,prefix=diagnostic,comparable=any('curve' in r for r in rows[1:]))
