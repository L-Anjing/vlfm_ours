"""Read-only local queries. Independent raw depth grids, no simulator or task access."""
from dataclasses import dataclass
from functools import lru_cache
from scipy.ndimage import label
import numpy as np
from vlfm.lidar.geometry import Grid,addr
from vlfm.lidar.sensor import tf,FX,camera_cloud

@dataclass(frozen=True)
class Config:
    radius:float=3.
    normal_radius:float=1.
    min_direction:float=.2
    max_offset:float=.75
    min_support:float=.25
    max_support_gap:float=.5
    min_diff:float=.05
    delta:float=.01
    epsilon:float=.015
    eta:float=.015
    G0:float=5.
    weak:float=.8
    min_memory_area:float=.05
    low_novel:float=.25
    repeat_support:float=.75
    history_steps:int=100
    similar_position:float=1.
    similar_yaw:float=30.
    avoid_steps:int=12
    avoid_radius:float=.5
    retries:int=2

C=Config()
CELL=.0025

class Plane(Grid):
    """Use the unchanged V2.2-A 2D integrator without building the 3D layer."""
    def __init__(self):
        super().__init__()
        self.state=np.zeros(2048**2,np.uint8)
    def reset(self):
        super().reset()
        self.state.fill(0)
    def add(self,o,p,hit,t):
        o=np.ascontiguousarray(o,'d');p=np.ascontiguousarray(p,'d')
        h=np.ascontiguousarray(hit,np.uint8)
        assert o.shape==(3,) and p.shape==(len(h),3) and np.isfinite(o).all() and np.isfinite(p).all()
        assert .12<=o[2]<=.88 and h.ndim==1
        end=np.empty(len(p),'i')
        n=self._lib.integrate2(self.ptr,len(h),addr(o),addr(p),addr(h),t,addr(self.buf),addr(end))
        ids=self.buf[:n].copy()
        new=ids[self.state[ids]==0]
        self.state[new]=1
        self.state[end[end>=0]]=2
        return ids,new
    def camera(self,d,p,t):
        o,x,_=camera_cloud(d,p,4)
        return self.add(o,x,np.ones(len(x),'B'),t)

def center(ids):
    return np.column_stack((ids//2048-1024,1024-ids%2048))*.05

def projected(ids):
    x,y=ids//2048-524,ids%2048-524
    return x*1000+y,(x>=0)&(x<1000)&(y>=0)&(y<1000)

@lru_cache(None)
def disk(r):
    a,b=np.mgrid[-r:r+1,-r:r+1]
    m=a*a+b*b<=r*r
    return a,b,m

def patch(f,r):
    a,b,m=disk(r)
    x,y=np.rint(f*20).astype(int)
    i=1024+x+a;j=1024-y+b
    if min(i.min(),j.min())<0 or max(i.max(),j.max())>=2048:return None
    return i*2048+j,m

def direction(camera,f,robot):
    tile=patch(f,round(20*C.normal_radius))
    if tile is None:return None
    ids,m=tile;s=camera.state[ids]
    known=m&(s==1);unseen=m&(s==0)
    if min(known.sum(),unseen.sum())<12:return None
    # Centroid displacement estimates the known-to-unknown normal, independent of navigation yaw.
    d=center(ids[unseen]).mean(0)-center(ids[known]).mean(0)
    conf=min(1.,np.linalg.norm(d)/C.normal_radius)
    if conf<C.min_direction:return None
    d=d/np.linalg.norm(d)
    pts=center(ids[known])
    delta=pts-f
    nearest=np.linalg.norm(delta,axis=1)
    k=np.argmin(np.where(delta@d<=.001,nearest,np.inf))
    if nearest[k]>C.max_offset or delta[k]@d>.001:return None
    return pts[k],d,conf

def local(laser,camera,f,site,normal):
    ids,m=patch(f,round(C.radius*20))
    s=laser.state[ids];free=(s==1)&m
    missing=free&(camera.state[ids]==0)
    a,b,_=disk(round(C.radius*20))
    forward=(a*normal[0]-b*normal[1])>=0
    # Four connected, no passage through diagonal cracks. Seed must be supported.
    i,j=np.rint((site-f)*[20,-20]).astype(int)+len(a)//2
    connected=np.zeros_like(free)
    if free[i,j]:
        cc=label(free)[0]
        connected=cc==cc[i,j]
    support=float((s[m&forward]>0).mean())
    return dict(circle=missing.sum()*CELL,forward=(missing&forward).sum()*CELL,
                connected=(missing&connected).sum()*CELL,local_support=support,
                local=(missing&connected&forward).sum()*CELL if free[i,j] and support>=C.min_support else None)

def memory(ids,site,d,surf):
    # One vote per BEV cell with compatible measured surface bands, never extend a hit up a column.
    idx,ok=projected(ids)
    w=center(ids)-site
    depth=w@d
    ix=ok&(depth>.5)&(depth<5)
    idx=idx[ix];depth=depth[ix]
    z=np.arange(8)[:,None]*.25+.125
    indices=idx[None,:]+1000000*np.arange(8)[:,None]
    valid=(np.abs(z-.88)<=depth[None,:]*240/FX)&surf.observed_flat[indices]
    count=valid.sum(0)
    n=np.sum(count>0)
    result=dict(memory_area=n*CELL,memory_missing=1-n/max(1,len(ids)))
    for name,arr in [('binary',surf.observed_flat),('acc',surf.eacc),('maximum',surf.emax)]:
        values=(arr[indices]*valid).sum(0)[count>0]/count[count>0]
        result[name]=float(values.mean()) if n else None
        result['remaining_'+name]=float((1-values).sum()*CELL)
        if name=='acc':
            result['high']=float((values>=C.weak).sum()*CELL)
            result['weak']=float((values<C.weak).sum()*CELL)
    return result

def inspect(grid,camera,surf,site,d,history,laser):
    q=tf(*site,yaw=np.arctan2(d[1],d[0]))
    view=grid.cast(q,2)
    free=view.bev[grid.state[view.bev]==1]
    new=free[camera.state[free]==0];old=free[camera.state[free]!=0]
    valid=bool(grid.state[(1024+round(site[0]*20))*2048+1024-round(site[1]*20)]==1 and view.support>=C.min_support)
    v=dict(support=view.support,unknown=1-view.support,valid=valid,visible=len(free)*CELL,
           gain=len(new)*CELL if valid else None,repeat=len(old)*CELL,unknown_area=None)
    if surf is None:return v
    ids=view.bev[camera.state[view.bev]>0]
    v.update(memory(ids,site,d,surf))
    # Historical repeat requires an actual, comparable prior viewpoint. No persistent ban.
    prior=any(np.linalg.norm(x[:2]-site)<=C.similar_position and x[2:]@d>=np.cos(np.deg2rad(C.similar_yaw)) for x in history)
    v['prior']=prior
    v['eligible']=bool(valid and prior and v['support']>=C.repeat_support and
        v['memory_area']>=C.min_memory_area and v['gain']<=C.low_novel and (laser or v['unknown']<.1))
    return v

def candidate(camera,laser,surf,f,robot,history=()):
    r=direction(camera,f,robot)
    if r is None or patch(f,round(20*C.radius)) is None:
        return dict(direction_uncertain=True,valid=False,gain=None,local=None,support=0.,local_support=0.,eligible=False,cam={})
    site,d,conf=r
    a=dict(direction_uncertain=False,q=[*site,np.arctan2(d[1],d[0])],confidence=conf)
    a.update(local(laser,camera,f,site,d))
    a.update(inspect(laser,camera,surf,site,d,history,True))
    a['cam']=inspect(camera,camera,surf,site,d,history,False) if surf is not None else {}
    return a

def bonus(g):
    return 0. if g is None else C.epsilon*g/(g+C.G0)

def rank(g,V,features,dist,allowed=None):
    """Semantic input is already sorted. Keep cycle/hold signature in this order."""
    ids=list(range(len(V))) if allowed is None else list(allowed)
    assert ids
    top=ids[0]
    valid=[i for i in ids if np.isfinite(V[i]) and V[i]!=-1]
    rivals=[i for i in valid if V[i]>=V[top]-C.delta]
    score=np.array(V,float);b=np.zeros(len(V));p=b.copy()
    key='local' if g=='C' else 'gain'
    support='local_support' if g=='C' else 'support'
    cand=[i for i in ids if features[i][key] is not None]
    reason='semantic'
    winner=top
    if g=='I':
        winner=min(cand,key=lambda i:(-features[i]['gain'],dist[i],*features[i]['xy'])) if cand else min(ids,key=lambda i:(dist[i],*features[i]['xy']))
        score=[x['gain'] for x in features];reason='geometry' if cand else 'nearest_fallback'
    elif g in 'CDEGHF' and top in valid and len(ids)>1:
        if g in 'CD':
            ok=[i for i in rivals if i in cand]
            if top not in ok or any(abs(features[top][support]-features[j][support])>C.max_support_gap for j in ok):
                reason='unknown'
            else:
                best=max(ok,key=lambda i:features[i][key])
                if features[best][key]>features[top][key]+C.min_diff:
                    winner=best;reason='tiebreak'
        else:
            for i in valid:
                z=features[i]
                if g!='F' and top in cand and i in cand and abs(features[top][support]-z[support])<=C.max_support_gap:
                    b[i]=bonus(z['gain'])
                if g in 'FGH':
                    m=z['cam'] if g=='F' else z
                    r=m.get('binary' if g=='G' else 'acc')
                    if m.get('eligible') and r is not None and r>=C.weak:
                        p[i]=C.eta*r
            score=score+b-p
            winner=max(valid,key=lambda i:score[i])
            if winner!=top:reason='memory' if max(valid,key=lambda i:V[i]+b[i])!=winner else 'bonus'
            elif g!='F' and top not in cand:reason='unknown'
    return dict(choice=winner,reason=reason,competitive=len(rivals),score=list(score),bonus=b.tolist(),penalty=p.tolist())
