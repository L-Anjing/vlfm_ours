import zlib
import struct
import json
import os
from pathlib import Path
from time import perf_counter
import numpy as np
from vlfm.bamos.observation_adapter import make_observation
from .evidence import Settings,SearchEvidence
from .ranking import rank


class SearchController:
    def __init__(self,policy):
        self.settings=Settings(**json.loads(os.environ['SEARCH_SETTINGS']))
        if policy._object_bayes is not None or policy._bamos_config.enabled:
            raise ValueError('Search trials require original object backend and no IG')
        self.map=SearchEvidence(policy._obstacle_map,self.settings)
        self.root=Path(os.environ['BAMOS_OUTPUT']).resolve()
        self.root.relative_to(Path(__file__).resolve().parents[2])
        self.reset()

    def reset(self):
        self.map.reset()
        self.pending=None
        self.prev=None
        self.distance=0.
        self.path=[]

    def observe(self,policy,rgb,pose,near,far,fx,fy,detected,ok=True):
        t=perf_counter()
        self.pending=None
        obs=make_observation(episode_id=os.environ['BAMOS_EPISODE_KEY'],frame_id=policy._num_steps,
            rgb=rgb,depth=policy._observations_cache['bamos_raw_depth'],pose=pose,
            min_depth=near,max_depth=far,fx=fx,fy=fy,category=policy._target_object,
            detected=detected,detector_ok=ok,confidence=[],boxes=[],masks=[])
        if not ok:obs.reason='detector_failure'
        # Evaluation-only, bounded patch for later independent geometric verification.
        # No semantic labels exist in this process.
        grid=self.map.grid
        x,y=grid._xy_to_px(pose[None,:2,3])[0]
        self.window=(max(0,y-100),max(0,x-100))
        r,c=self.window
        self.patch=np.s_[r:r+201,c:c+201]
        self.before=self.map.accumulated[self.patch].copy()
        self.map.observe(obs)
        self.seconds=perf_counter()-t
        if not ok:self.finish(policy,None,'invalid')

    def sort(self,policy,frontiers,points,values):
        self.signature=tuple(values[:2])
        if self.settings.mode=='off':return points,values
        t=perf_counter()
        ordered,raw,self.pending=rank(policy,frontiers,points,values,self.map)
        self.seconds+=perf_counter()-t
        return (ordered,raw) if self.settings.mode=='active' else (points,values)

    def selected(self,point):
        if self.pending is None:return
        r=self.pending
        expected=r['proposal'] if self.settings.mode=='active' else r['original']
        if not np.array_equal(point,r['xy'][expected]):raise AssertionError('postprocessing mismatch')
        r['actual']=expected

    def finish(self,policy,action,mode):
        m=self.map;obs=m.obs
        xy=obs.pose[:2,3]
        if self.prev is not None:self.distance+=float(np.linalg.norm(xy-self.prev))
        self.prev=xy.copy()
        self.path.append(xy.tolist())
        ev=m.last
        row=dict(episode=obs.episode_id,step=obs.frame_id,pose=[*xy,obs.yaw],distance=self.distance,
                 action=action,mode=mode,ms=self.seconds*1000,**ev)
        if self.pending is not None:row['rank']=self.pending
        r,c=self.window
        quality=m.current[self.patch]
        payload=np.rint(255*np.stack([quality,self.before])).astype(np.uint8)
        samples=obs.rgb[20::60,20::80,:3].astype(np.uint8)
        data=zlib.compress(samples.tobytes()+payload.tobytes(),1)
        with (self.root/'eval.bin').open('ab') as f:
            f.write(struct.pack('<4HI',r,c,*quality.shape,len(data)))
            f.write(data)
        if action==0 or obs.frame_id%25==0 or obs.frame_id>=499:
            row['known_unseen']=float(np.count_nonzero(m.known()&~m.observed_mask)/m.ppm**2)
        with (self.root/'search.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        if self.root.parent.name=='normal' and self.pending is not None:
            # At most one event per variant. Identical observation for both choices.
            a=self.pending
            if a['original']!=a['actual'] and not (self.root/'event.npz').exists():
                g=m.grid
                np.savez_compressed(self.root/'event.npz',occupancy=g._map,known=m.known(),
                    value=policy._value_map._value_map[...,0],q=m.current,e=m.search_evidence,
                    path=np.array(self.path),rgb=obs.rgb,meta=json.dumps(row))
