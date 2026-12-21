"""Matched voxel panel. Offline only, no labels or future views in map features."""
import numpy as np

class Panel:
    def __init__(self):
        self.count=np.zeros(8000000,np.int16)
        self.last=np.zeros(8000000,np.float32)
        self.who=np.zeros(8000000,np.int32)
        self.maxq=np.zeros(8000000,np.float32)
        self.visits=[]
        self.snap=[]
    def add(self,t,p,depth,sem,s,fx):
        v,u=np.mgrid[1:480:3,1:640:3]
        z=depth[v,u]
        ok=(z>.5)&(z<5)
        z=z[ok];v=v[ok];u=u[ok]
        cam=np.stack([z,(320-u)*z/fx,(240-v)*z/fx],1)
        pts=cam@p[:3,:3].T+p[:3,3]
        cell=s._xy_to_cell(pts[:,:2].astype('f'))
        ok=(cell>=0)&(pts[:,2]>=-.05)&(pts[:,2]<2)
        ids=cell[ok]+1000000*(np.maximum(pts[ok,2],0)*4).astype(int)
        uniq,first=np.unique(ids,return_index=True)
        self.count[uniq]+=1
        self.who[uniq]=sem[v[ok][first],u[ok][first]]
        r=np.linalg.norm(cam[ok],axis=1)
        q=np.clip((4.75-r)/4.25,0,1)*np.divide(cam[ok,0],r)**2
        self.last[uniq]=q[first]
        self.visits.append((t,uniq.astype(np.int32)))
    def freeze(self,t,s,mx):
        ids=np.flatnonzero(self.count)
        self.snap.append((t,ids,self.who[ids],self.count[ids],s.eb[ids]|s.observed_flat[ids],mx[ids],s.eacc[ids],self.last[ids]))
    def finish(self,fs,reachable,output):
        firstdet={};firstrep={};opp={};rows=[]
        for f in fs:
            for a in f['items']:
                if a['pix']>=400 and a['distance']<=4 and a['angle']<=30 and a['valid']>=.5:opp.setdefault(a['k'],f['t'])
                if a['det']:firstdet.setdefault(a['k'],f['t'])
            for a in f['dets']:
                if a['id'] and a['report'] is not None:firstrep.setdefault(a['id'],f['t'])
        for t,ids,who,count,binary,mx,acc,last in self.snap:
            again=np.zeros(len(self.count),bool)
            for step,u in self.visits:
                if step>=t:again[u]=1
            # Sample all targets and a fixed systematic 1/20 of background.
            target=np.isin(who,list(reachable));keep=target|(ids%20==0)
            def event(d):return np.array([d.get(k,9999) for k in who[keep]])
            rows.append(np.stack([np.full(keep.sum(),t),ids[keep],who[keep],target[keep],count[keep],
                binary[keep],mx[keep],acc[keep],last[keep],again[ids[keep]],event(opp),event(firstdet),event(firstrep)],1).astype('f'))
        if rows:np.savez_compressed(output,x=np.concatenate(rows))
