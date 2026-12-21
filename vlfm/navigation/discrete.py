"""Known RGB-D discrete action navigation. No simulator, detector, evaluator or goal policy dependency."""
import ctypes as ct
from dataclasses import dataclass,asdict
from functools import lru_cache
from pathlib import Path
import math,time,hashlib
import numpy as np
import cv2
from scipy.ndimage import label

@dataclass(frozen=True)
class Params:
    step:float
    angle:float
    radius:float
    height:float
    sliding:bool
    hfov:float
    tolerance:float=.25
    approach:float=1.
    limit:int=80000
    quant:int=2
    drift:float=.5
    miss:float=.08
    cooldown:int=40
    progress_area:float=.25
    def __post_init__(self):
        if not np.isclose(round(360/self.angle)*self.angle,360) or self.step<=0:raise ValueError('invalid actions')
    @classmethod
    def load(cls,c):
        s=c.habitat.simulator;a=s.agents.main_agent
        return cls(s.forward_step_size,s.turn_angle,a.radius,a.height,s.habitat_sim_v0.allow_sliding,a.sim_sensors.depth_sensor.hfov)
    def to_dict(self):return asdict(self)

def wrap(h):return math.atan2(math.sin(h),math.cos(h))
def advance(s,act,c):
    x,y,h=s
    if act==1:return np.array([x+c.step*math.cos(h),y+c.step*math.sin(h),h])
    if act not in [2,3]:raise ValueError('not a motion')
    return np.array([x,y,wrap(h+(1 if act==2 else -1)*math.radians(c.angle))])
@lru_cache(None)
def engine():
    z=ct.CDLL(str(Path(__file__).resolve().parents[2]/'runtime/nav_n3/discrete.so'))
    P,D,I=ct.c_void_p,ct.c_double,ct.c_int
    z.safe.argtypes=[P,I,D,D,D,D]
    z.discrete.argtypes=[P,P,I,D,D,D,I,D,D,D,D,D,I,I,P,P]
    return z
def idx(x,n=1000,ppm=20):
    return np.asarray(x)[:2]*[ppm,-ppm]+n//2
def rc(x,n=1000,ppm=20):
    return tuple(np.floor(idx(x,n,ppm)+.5).astype(int))
def src(m):return m.explored_area,m._map,m._navigable_map.astype(bool)
def validmap(m,c):
    seen,obs,nav=src(m); ppm=m.pixels_per_meter
    radius=math.ceil(c.radius*ppm)
    a,b=np.mgrid[-radius:radius+1,-radius:radius+1]
    disk=(a*a+b*b<=(c.radius*ppm)**2).astype('B')
    # Unknown outside the observed footprint and raw returns are expanded once.
    # Already inflated excluded cells are not treated as a second set of raw obstacles.
    support=((seen|~nav)&~obs).astype('B')
    clear=cv2.erode(support,disk,borderType=cv2.BORDER_CONSTANT,borderValue=0)
    return np.ascontiguousarray(clear&seen&nav,dtype='B')
def segment(mask,p,q,ppm=20):
    assert mask.itemsize==1 and mask.flags.c_contiguous and mask.shape[0]==mask.shape[1]
    n=len(mask)
    return bool(engine().safe(mask.ctypes.data,n,*idx(p,n,ppm),*idx(q,n,ppm)))
def targets(m,c,s,f,grid,full=True):
    n=len(grid);ppm=m.pixels_per_meter
    a,b=rc(s,n,ppm);u,v=idx(f,n,ppm)
    if min(a,b)<0 or max(a,b)>=n or not grid[a,b]:return None,None,'INVALID_START'
    if min(u,v)<0 or max(u,v)>=n:return None,None,'INVALID_GOAL'
    radius=c.approach if full else c.tolerance
    r=math.ceil(radius*ppm)+1
    i,j=int(round(u)),int(round(v))
    lo=max(0,i-r);left=max(0,j-r)
    ij=np.argwhere(grid[lo:i+r+1,left:j+r+1])+[lo,left]
    if not len(ij):return None,None,'INVALID_GOAL'
    comp=label(grid)[0]
    ij=ij[comp[tuple(ij.T)]==comp[a,b]]
    if not len(ij):return None,None,'NO_PATH'
    d=np.linalg.norm(ij-[u,v],axis=1)/ppm
    out=np.zeros_like(grid)
    free=np.ascontiguousarray(~m._map,dtype='B')
    # Do not jump across an unobserved gap to claim a distant approach.
    seen=np.ascontiguousarray(m.explored_area,dtype='B')
    best=math.inf
    for k in np.argsort(d):
        if d[k]>min(radius,best+c.step)+math.sqrt(.5)/ppm:break
        x,y=ij[k]
        if not engine().safe(free.ctypes.data,n,x,y,u,v):continue
        frac=max(0.,1-.35/max(.001,d[k]))
        if not engine().safe(seen.ctypes.data,n,x,y,x+frac*(u-x),y+frac*(v-y)):continue
        best=min(best,d[k]);out[x,y]=1
    if not math.isfinite(best):return None,None,'INVALID_GOAL'
    return out,min(radius,max(c.tolerance,best+c.step)),None

def plan(m,c,s,f,full=True,grid=None,resolution=None):
    now=time.perf_counter()
    if grid is None:grid=validmap(m,c)
    n=len(grid);ppm=m.pixels_per_meter
    goals,tol,error,f=resolution if resolution is not None else (*targets(m,c,s,f,grid,full),f)
    actions=np.empty(2048,'i');stats=np.zeros(3,'i')
    count=0
    if not error:
        count=engine().discrete(grid.ctypes.data,goals.ctypes.data,n,*idx(s,n,ppm),s[2],round(360/c.angle),
            c.step*ppm,*idx(f,n,ppm),tol*ppm,math.radians(c.hfov/2) if full else math.pi,
            c.limit,c.quant,actions.ctypes.data,stats.ctypes.data)
        if count<0:error={-1:'SEARCH_EXHAUSTED',-2:'EXPANSION_LIMIT'}[count]
    seq=actions[:max(0,count)].tolist()
    poses=[np.asarray(s,float)]
    for a in seq:poses.append(advance(poses[-1],a,c))
    return dict(expanded_nodes=int(stats[0]),generated_nodes=int(stats[1]),pruned=int(stats[2]),failure_reason=error,
        search_time_ms=(time.perf_counter()-now)*1000,actions=seq,predicted=np.array(poses).tolist(),tolerance=tol,
        path_length_m=c.step*seq.count(1),turn_count=len(seq)-seq.count(1))

def support(m,f,r=1.25):
    # Freeze the adjacent unexplored component around the boundary representative.
    a,b=rc(f,m.size,m.pixels_per_meter);w=round(r*m.pixels_per_meter)
    rr,cc=np.mgrid[max(0,a-w):min(m.size,a+w+1),max(0,b-w):min(m.size,b+w+1)]
    near=(rr-a)**2+(cc-b)**2
    mask=(near<=w*w)&~m.explored_area[rr,cc]&m._navigable_map[rr,cc].astype(bool)
    if not mask.any():return np.empty(0,int)
    seed=np.unravel_index(np.where(mask,near,1e9).argmin(),mask.shape)
    if near[seed]>(.35*m.pixels_per_meter)**2:return np.empty(0,int)
    comp=label(mask)[0];sel=comp==comp[seed]
    return (rr[sel]*m.size+cc[sel]).astype(int)
def stamp(m,f):
    a,b=rc(f,m.size,m.pixels_per_meter);w=m.pixels_per_meter
    sl=np.s_[max(0,a-w):a+w+1,max(0,b-w):b+w+1]
    return np.array([int(m.explored_area[sl].sum()),int(m._map[sl].sum())])
class Discrete:
    def __init__(self,c,full,legacy=False):
        from .goal_resolver import ReachableGoalResolver
        self.resolver=ReachableGoalResolver(c,legacy)
        self.c=c;self.full=full;self.reset()
    def reset(self):
        self.plan=None;self.anchor=None;self.next=0;self.calls=0;self.replans=0
        self.blocked=[];self.history=[];self.bans=[];self.events=[];self.serial=0;self.gain=0
        self.last=None;self.collision=False;self.attempts=[];self.unfreeze=0;self.area=0
        self.grid=None;self.omega=np.empty(0,int);self.observed=set()
    def begin(self,m,s,t,observed=()):
        self.t=t;self.attempts=[];self.grid=validmap(m,self.c)
        if self.last is not None:
            p,a,target=self.last
            self.collision=a==1 and np.linalg.norm(s[:2]-p[:2])<.10
            if self.collision:
                self.blocked.append((t+self.c.cooldown,target[:2]))
            self.last=None
        self.blocked=[(u,x) for u,x in self.blocked if u>t]
        for _,x in self.blocked:cv2.circle(self.grid,rc(x,m.size,m.pixels_per_meter)[::-1],2,0,-1)
        self.area=int(m.explored_area.sum())
        self.history.append((s.copy(),self.area))
        self.observed.update(set(observed).intersection(self.omega))
        self.gain=sum(m.explored_area.flat[k] for k in self.observed)/m.pixels_per_meter**2
        keep=[]
        for u,f,old,why in self.bans:
            diff=stamp(m,f)-old
            if t>=u or diff[0]>=100 or abs(diff[1])>=30:
                self.unfreeze+=1;self.events.append(dict(t=t,event='unfreeze',reason='expiry' if t>=u else 'local_change',xy=f.tolist()))
            else:keep.append((u,f,old,why))
        self.bans=keep
    def allowed(self,pts):
        return np.array([p for p in pts if not any(np.linalg.norm(p-b)<.5 for _,b,_,_ in self.bans)]).reshape(-1,2)
    def finish(self,m,f,reason):
        self.events.append(dict(event='release',t=self.t,xy=f.tolist(),reason=reason,local=stamp(m,f).tolist()))
        if self.full:self.bans.append((self.t+(1 if reason=='productive' else 15 if reason=='arrived' else self.c.cooldown),f.copy(),stamp(m,f),reason))
        self.plan=None;self.anchor=None
    def command(self,m,s,f,frozen=False):
        c=self.c;f=np.asarray(f,float);s=np.asarray(s,float)
        fresh=self.anchor is None or np.linalg.norm(f-self.anchor)>c.drift
        reason='new_goal' if fresh else None
        if fresh:
            self.anchor=f.copy();self.omega=support(m,f);self.gain=0;self.observed.clear()
            self.serial+=1;self.start=self.t
        elif self.full and not frozen and self.gain>=c.progress_area and np.linalg.norm(f-self.anchor)>=.25:
            self.attempts.append(dict(reason='productive',xy=f.tolist(),gain=self.gain))
            self.finish(m,f,'productive');return None
        elif not self.full:reason='raw_refresh'
        elif self.collision:reason='collision'
        elif self.plan is None:reason='resume'
        else:
            expected=self.plan['predicted'][self.next]
            tail=self.plan['predicted'][self.next:]
            if np.linalg.norm(s[:2]-expected[:2])>c.miss or abs(wrap(s[2]-expected[2]))>.04:reason='deviation'
            elif np.linalg.norm(np.array(tail[-1][:2])-f)>self.plan['tolerance']+c.drift:reason='shift'
            elif not segment(np.ascontiguousarray(~m._map),tail[-1],f):reason='lost_los'
            elif not all(segment(self.grid,p,q) for p,q in zip([s]+tail[1:],tail[1:])):reason='blocked'
            elif self.next==len(self.plan['actions']):
                self.attempts.append(dict(reason='arrived',xy=f.tolist()))
                self.finish(m,f,'arrived');return None
        if self.full and self.t-self.start>=14 and len(self.history)>=15:
            w=self.history[-15:]
            if max(np.linalg.norm(p[:2]-s[:2]) for p,n in w)<.10 and self.area-w[0][1]<20:
                self.attempts.append(dict(reason='stall',xy=f.tolist()))
                self.finish(m,f,'stall');return None
        if reason:
            result=plan(m,c,s,f,self.full,self.grid,self.resolver.frontier(m,s,f,self.grid,self.full))
            self.calls+=1;self.replans+=int(not fresh);self.plan=result;self.next=0
            self.attempts.append(dict(reason=reason,xy=f.tolist(),plan=result))
            if not result['actions']:
                self.finish(m,f,result['failure_reason'] or 'arrived')
                return None
        l=self.next;self.next+=1;act=self.plan['actions'][l];tail=self.plan['predicted'][l:]
        if act==1 and not segment(self.grid,s,tail[1]):
            self.finish(m,f,'blocked');return None
        self.last=(s.copy(),act,np.array(tail[1]))
        return act
    def telemetry(self,f,act):
        ok=self.plan is not None and act>0
        k=self.next-1 if ok else 0
        seq=self.plan['actions'][k:] if ok else []
        tail=self.plan['predicted'][k:] if ok else []
        return dict(backend='discrete_full' if self.full else 'discrete_raw',raw_goal_xy=None if f is None else list(map(float,f)),
            approach_xy=tail[-1][:2] if ok else None,action=act,status='planned' if ok else 'no_executable_candidate',
            path_xy=[x[:2] for x in tail],future=tail,sequence=seq,progress_m=(self.plan['actions'][:k].count(1)*self.c.step if ok else None),
            plan_count=self.calls,replan_count=self.replans,blacklist_count=len(self.events),unfreeze=self.unfreeze,
            attempts=self.attempts,legacy_fallback=False,observed_m2=self.gain,serial=self.serial,remaining_actions=len(seq))

class ObjectApproach(Discrete):
    def navigate(self,m,s,f,cloud,radius,t):
        self.begin(m,s,t)
        if np.linalg.norm(s[:2]-f)<radius:return 0,'mission_stop'
        reason=None
        if self.plan is None or self.next>=len(self.plan['actions']):reason='new_object'
        elif self.collision:reason='collision'
        else:
            tail=self.plan['predicted'][self.next:]
            if np.linalg.norm(s[:2]-tail[0][:2])>self.c.miss:reason='deviation'
            elif np.linalg.norm(np.array(tail[-1][:2])-f)>=radius or np.linalg.norm(self.anchor-f)>.1:reason='object_shift'
            elif not all(segment(self.grid,x,y) for x,y in zip([s]+tail[1:],tail[1:])):reason='blocked'
            elif self.local!=stamp(m,f).tolist():reason='check_los'
        if reason:
            a=self.resolver.object(m,s,f,self.grid,cloud,radius)
            self.local=stamp(m,f).tolist()
            if reason=='check_los' and not a[2] and a[0][rc(tail[-1],m.size,m.pixels_per_meter)]:reason=None
        if reason:
            self.anchor=f.copy()
            self.calls+=1;self.replans+=int(self.calls>1)
            self.plan=plan(m,self.c,s,f,True,self.grid,a);self.next=0
            self.attempts.append(dict(reason=reason,xy=f.tolist(),plan=self.plan))
            if not self.plan['actions']:return 0,self.plan['failure_reason'] or 'NO_EXECUTABLE_ACTION'
        act=self.plan['actions'][self.next];self.next+=1
        self.last=(s.copy(),act,np.array(self.plan['predicted'][self.next]))
        return act,'planned'
