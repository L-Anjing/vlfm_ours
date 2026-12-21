"""Pure frozen-map queries. Positions may be supplied by an external offline evaluator."""
import numpy as np
from .geometry import quality,evidence_at,center,flat2,tf
from dataclasses import dataclass
from time import perf_counter

METHODS=('A','B','C','D','E')
def forecast(camera,lidar,base,method):
    if method not in METHODS:raise ValueError(method)
    grid=camera if method in 'AC' else lidar
    return grid.cast(base,2 if method in 'AB' else 3,camera if method=='E' else None)

def action_poses(p):
    return [p@tf(.25),p@tf(yaw=np.pi/6),p@tf(yaw=-np.pi/6)]

def approach(p,goal,limit=25):
    # Rotate towards the original point, then a straight-line kinematic approximation.
    d=np.asarray(goal)-p[:2,3]
    dist=np.linalg.norm(d)
    a=np.arctan2(d[1],d[0])-np.arctan2(p[1,0],p[0,0])
    n=int(np.rint(np.arctan2(np.sin(a),np.cos(a))/(np.pi/6)))
    turn=[p@tf(yaw=np.sign(n)*k*np.pi/6) for k in range(1,abs(n)+1)]
    move=[]
    for k in range(1,min(limit-len(turn),int(np.ceil(dist/.25)))+1):
        xy=p[:2,3]+min(1.,k*.25/max(dist,1e-8))*d
        move.append(tf(*xy,p[2,3],np.arctan2(d[1],d[0])))
    return (turn+move)[:limit] or [p.copy()]

@dataclass
class Union:
    area:np.ndarray
    surface:np.ndarray
    score:float
    support:float
    unsupported:float
    def new(self,history):
        return self.area[history.bev[self.area]==0],self.surface[history.vox[self.surface]==0]

def combine(views,poses,evidence,floor,dim):
    """Deduplicate a path and retain the best opportunity per physical voxel."""
    area=np.unique(np.concatenate([v.bev for v in views]))
    rays=np.concatenate([v.hit for v in views])
    support=float(np.mean(rays!=-1))
    score=np.nan
    ids=np.empty(0,'i')
    if dim==3:
        raw=np.concatenate([v.surf for v in views])
        if len(raw):
            ids,inv=np.unique(raw,return_inverse=True)
            q=np.concatenate([quality(v.surf,p) for v,p in zip(views,poses)])
            best=np.zeros(len(ids),'f')
            np.maximum.at(best,inv,q)
            e,valid=evidence_at(ids,evidence,floor)
            score=.01*float(((1-e[valid])*best[valid]).sum())
        elif support:score=0.
    return Union(area,ids,score,support,1-support)
