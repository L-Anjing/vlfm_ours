"""Detection opportunities in episodic XY, never an object posterior."""
from dataclasses import dataclass
import numpy as np
from vlfm.bamos.observation_adapter import Status


@dataclass(frozen=True)
class Settings:
    mode: str = 'off'
    evidence: str = 'accumulated'
    scoring: str = 'gain'
    distance_fraction: float = .95
    translation: float = .25
    rotation: float = np.pi/12
    bonus: float = .01
    approach: float = 1.

    def __post_init__(self):
        if (self.mode not in ('off','shadow','active') or
            self.evidence not in ('binary','maximum','accumulated') or
            self.scoring not in ('suppress','gain') or
            not 0 < self.distance_fraction <= 1 or
            not all(np.isfinite(v) and v>0 for v in
                    (self.translation,self.rotation,self.approach,self.bonus))):
            raise ValueError('invalid search configuration')


def quality(distance, angle, half_fov, near, far):
    return np.clip((far-distance)/(far-near),0,1)*np.cos(
        np.clip(angle/half_fov,-1,1)*np.pi/2)**2


class SearchEvidence:
    def __init__(self, grid, settings):
        self.grid, self.settings = grid,settings
        self.ppm=grid.pixels_per_meter
        self.shape=grid._map.shape
        self.reset()

    def reset(self):
        self.observation_count=np.zeros(self.shape,np.uint16)
        self.best_observation_quality=np.zeros(self.shape,np.float32)
        self.accumulated=np.zeros(self.shape,np.float32)
        self.current=np.zeros(self.shape,np.float32)
        self.frames=set()
        self.views=[]
        self.last={}
        self.obs=None

    @property
    def observed_mask(self):
        return self.observation_count>0

    @property
    def search_evidence(self):
        return {'binary':lambda:self.observed_mask.astype(np.float32),
                'maximum':lambda:self.best_observation_quality,
                'accumulated':lambda:self.accumulated}[self.settings.evidence]()

    @property
    def remaining_search(self):
        return 1-self.search_evidence

    def known(self):
        return self.grid.explored_area | self.grid._map.astype(bool)

    def _project(self, obs):
        # Only a horizontal, camera-centred band. The nearest return over
        # seven rows and three adjacent columns bounds each ray. No hole filling.
        depth=obs.depth
        h,w=depth.shape
        sample=depth[np.rint(np.linspace(.35,.65,7)*(h-1)).astype(int)]
        z=np.where(np.isfinite(sample)&(sample>0)&(sample<1),sample,0).min(axis=0)
        z=np.minimum(np.minimum(z[:-2],z[1:-1]),z[2:])
        limit=obs.min_depth+z*(obs.max_depth-obs.min_depth)
        far=obs.max_depth*self.settings.distance_fraction
        if far<=obs.min_depth:raise ValueError('empty observation range')
        center=self.grid._xy_to_px(obs.pose[None,:2,3])[0]
        radius=int(np.ceil(far*self.ppm))+1
        x,y=center
        a,b=max(0,y-radius),min(self.shape[0],y+radius+1)
        c,d=max(0,x-radius),min(self.shape[1],x+radius+1)
        if b<=a or d<=c:return np.array([],int),np.array([],np.float32)
        known=self.grid.explored_area[a:b,c:d] | self.grid._map[a:b,c:d].astype(bool)
        r,col=np.nonzero(known)
        r+=a; col+=c
        xy=self.grid._px_to_xy(np.column_stack((col,r)))
        cam=(xy-obs.pose[:2,3])@obs.pose[:2,:2]
        f,l=cam.T
        dist=np.hypot(f,l)
        u=np.rint(w//2-obs.fx*l/np.maximum(1e-6,f)).astype(int)
        ok=(f>obs.min_depth)&(dist<far)&(u>=1)&(u<w-1)
        idx=np.flatnonzero(ok)
        k=u[idx]-1
        seen=idx[(z[k]>0)&(f[idx]<=limit[k])]
        q=quality(dist[seen],np.arctan2(l[seen],f[seen]),np.arctan(w/(2*obs.fx)),obs.min_depth,far)
        return r[seen]*self.shape[1]+col[seen],q.astype(np.float32)

    def _group(self,obs):
        xy=obs.pose[:2,3]
        for i,(anchor,yaw,_,_) in enumerate(self.views):
            delta=(obs.yaw-yaw+np.pi)%(2*np.pi)-np.pi
            if np.linalg.norm(xy-anchor)<self.settings.translation and abs(delta)<self.settings.rotation:
                return i
        return len(self.views)

    def observe(self,obs):
        self.current.fill(0)
        self.obs=obs
        key=(obs.episode_id,obs.frame_id)
        out=dict(status=obs.status.value,visible=0,new=0,repeated=0,delta=0.,acc_delta=0.,correlated=False)
        self.last=out
        if key in self.frames:
            out['status']='REPEATED_FRAME'
            return out
        self.frames.add(key)
        if obs.status==Status.INVALID_OBSERVATION:
            if obs.reason=='detector_failure':out['status']='DETECTOR_FAILURE'
            return out
        ids,q=self._project(obs)
        if not len(ids):return out
        self.current.flat[ids]=q
        group=self._group(obs)
        if group==len(self.views):
            self.views.append((obs.pose[:2,3].copy(),obs.yaw,np.array([],int),np.array([],np.float32)))
        else:out['correlated']=True
        anchor,yaw,previous,weights=self.views[group]
        # One factor per pose group and cell. Replace, never multiply, a similar view.
        merged=np.union1d(previous,ids)
        old_idx=np.searchsorted(merged,previous)
        new_idx=np.searchsorted(merged,ids)
        combined=np.zeros(len(merged),np.float32)
        combined[old_idx]=weights
        old=combined[new_idx]
        combined[new_idx]=np.maximum(old,q)
        self.views[group]=(anchor,yaw,merged,combined)
        best=self.best_observation_quality.ravel()
        count=self.observation_count.ravel()
        acc=self.accumulated.ravel()
        unseen=count[ids]==0
        gain=np.maximum(q-old,0)
        step=(1-acc[ids])*np.divide(gain,1-old,out=np.zeros_like(q),where=old<1)
        dbest=np.maximum(q-best[ids],0)
        count[ids]+=old==0
        best[ids]+=dbest
        acc[ids]=np.clip(acc[ids]+step,0,1)
        delta={'binary':unseen,'maximum':dbest,'accumulated':step}[self.settings.evidence]
        out.update(visible=len(ids),new=int(unseen.sum()),repeated=int((old>0).sum()),
                   delta=float(delta.sum()/self.ppm**2),acc_delta=float(step.sum()/self.ppm**2))
        return out
