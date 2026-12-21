"""Read-only reachable observation goal sets. Final approach and stop reference are distinct."""
import numpy as np
from scipy.ndimage import label
from .discrete import rc, idx, segment, engine, targets

class ReachableGoalResolver:
    def __init__(self,config,legacy=False):
        self.config=config
        self.legacy=legacy
    def frontier(self,m,s,f,grid,full):
        c=self.config
        if not self.legacy:
            return (*targets(m,c,s,f,grid,full),f)
        # Preserve N1's snapping choice only. Its polyline is not used to generate actions.
        from .astar_lookahead import build_safe_grid,plan_path
        z=plan_path(s[:2],f,build_safe_grid(m))
        if not z.reachable:return None,None,'NO_PATH',f
        return (*targets(m,c,s,z.approach_xy,grid,False),z.approach_xy)
    def object(self,m,s,f,grid,cloud,radius):
        n=m.size;ppm=m.pixels_per_meter
        a,b=rc(s,n,ppm)
        if min(a,b)<0 or max(a,b)>=n or not grid[a,b]:return None,None,'INVALID_START',f
        x,y=idx(f,n,ppm);w=int(np.ceil(radius*ppm))
        if min(x,y)<0 or max(x,y)>=n:return None,None,'INVALID_GOAL',f
        pts=np.asarray(cloud)[:,:3]
        pts=pts[np.isfinite(pts).all(1)]
        pts=pts[np.linalg.norm(pts[:,:2]-f,axis=1)<.35]
        if not len(pts):return None,None,'NO_LOCAL_CLOUD',f
        # Representative hits in the sensor's vertical field. Only a terminal cell
        # occupied by the object itself may terminate the sight line.
        pts=pts[np.argsort(np.linalg.norm(pts[:,:2]-f,axis=1))]
        pts=pts[np.unique(np.rint(pts/.05),axis=0,return_index=True)[1]]
        pts=pts[np.argsort(np.linalg.norm(pts[:,:2]-f,axis=1))[:24]]
        cell=label(grid)[0]
        free=np.ascontiguousarray(~m._map,dtype='B')
        seen=np.ascontiguousarray(m.explored_area,dtype='B')
        goal=np.zeros_like(grid)
        aa,bb=np.mgrid[max(0,int(x)-w):min(n,int(x)+w+2),max(0,int(y)-w):min(n,int(y)+w+2)]
        ok=(cell[aa,bb]==cell[a,b])&(np.hypot(aa-x,bb-y)<radius*ppm)
        for z in pts:
            u,v=idx(z,n,ppm);ii,jj=rc(z,n,ppm)
            if min(ii,jj)<0 or max(ii,jj)>=n:continue
            prev=free[ii,jj];free[ii,jj]=1
            usable=ok&(goal[aa,bb]==0)&(abs(z[2]-self.config.height)<np.hypot(aa-u,bb-v)*.615/ppm)
            for i,j in zip(aa[usable],bb[usable]):
                frac=max(0.,1-.35*ppm/max(.01,np.hypot(i-u,j-v)))
                if engine().safe(seen.ctypes.data,n,i,j,i+frac*(u-i),j+frac*(v-j)) and engine().safe(free.ctypes.data,n,i,j,u,v):
                    goal[i,j]=1
            free[ii,jj]=prev
        return goal,radius-1e-5,None if goal.any() else 'NO_VISIBLE_APPROACH',f
