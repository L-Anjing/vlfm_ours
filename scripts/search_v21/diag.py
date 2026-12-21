import numpy as np
import json

def attach():
    from vlfm.mapping.value_map import ValueMap
    old=ValueMap._fuse_new_data
    def tap(self,new_map,values):
        prev=self._map.copy()
        old(self,new_map,values)
        self.factor=np.divide(new_map,prev+new_map,out=np.zeros_like(prev),where=(prev+new_map)>0)
        self.cosine=float(values[0])
    ValueMap._fuse_new_data=tap

def sample(ctrl,policy,pts,vals):
    vm=policy._value_map
    step=policy._num_steps
    save=ctrl.reported_total>0 and step%5==0
    support=[]; conf=[]; patches=[]
    for x,y in pts:
        a=500-int(-x*20);b=500+int(-y*20)
        ix,iy=np.nonzero(np.add.outer(np.arange(-10,11)**2,np.arange(-10,11)**2)<=100)
        ix,iy=ix+a-10,iy+b-10
        m=(ix>=0)&(ix<1000)&(iy>=0)&(iy<1000)
        ix,iy=ix[m],iy[m]
        v=vm._value_map[ix,iy,0]
        c=vm._map[ix,iy]
        support.append(int((v>0).sum()))
        conf.append(float(np.median(c[v>0])) if support[-1] else None)
        if save:patches.append(np.stack((v,vm.factor[ix,iy]),axis=1).astype('f'))
    if save:np.savez_compressed(ctrl.root/f"patch_{len(ctrl.path)}_{step}_{__import__('os').environ['BAMOS_EPISODE_KEY'].split('::')[-1]}.npz",*patches)
    return dict(conf=conf,support=support,cosine=vm.cosine)
