"""Opt-in causal inspection of an observed opening. No map or goal suppression."""
import numpy as np
from .entrance_geometry import openings,coarse
from .regional_semantics import CUES

MODES=('region_shadow','geometry_peek','semantic_peek','shuffled_semantic_peek','semantic_without_peek')


def bearing(vector,heading):
    return float(np.angle(np.exp(1j*(np.arctan2(vector[1],vector[0])-heading))))


def enters(goal,point,axis):
    delta=goal-point
    return delta@axis>=-.5 and abs(delta@np.array([-axis[1],axis[0]]))<1.25


class EntranceInspection:
    def __init__(self,mode,episode):
        assert mode in MODES
        self.mode=mode
        self.rng=np.random.default_rng([100,episode])
        self.handled=[]
        self.log={}
        self.pending=None

    def propose(self,t,pos,h,explored,occupied,locals_,globals_,minimum):
        if self.pending is not None or not locals_ or t>496:return
        # Bound exposure to false openings. Never mark the destination as searched.
        if len(self.handled)>=6:return
        anchors=[c.goal_xy for c,_ in globals_ if c.kind=='frontier' and c.j_unc>=minimum]
        if len(anchors)<2:return
        for p,n,width in openings(coarse(explored,occupied),pos):
            if not .5<=np.linalg.norm(p-pos)<=2.5 or abs(bearing(p-pos,h))>np.deg2rad(39.5):continue
            if any(np.linalg.norm(p-old)<1. for old in self.handled):continue
            inside=[g for g in anchors if enters(g,p,n)]
            if not inside or not any(not enters(g,p,n) and np.linalg.norm(g-inside[0])>=1.5 for g in anchors):continue
            valid=[c for c,_ in locals_ if c.kind=='local_reobs' and 1<=len(c.actions)<=3 and c.score>0
                   and abs(bearing(p+.75*n-c.pose_xy,c.yaw))<=np.deg2rad(30)]
            if not valid:continue
            best=max(valid,key=lambda c:c.score)
            self.handled.append(p)
            self.log[t]=dict(portal=p.tolist(),axis=n.tolist(),width=float(width),plan=list(map(int,best.actions)),
                             proposed=True,execute=self.mode not in ('region_shadow','semantic_without_peek'))
            if self.mode=='region_shadow':return
            if self.mode!='geometry_peek':self.pending=(t,p,n)
            if self.mode!='semantic_without_peek':return best
            return

    def compare(self,policy,t,pos,h,chosen,pool,minimum):
        start,p,n=self.pending
        self.pending=None
        diag=self.log.setdefault(t,{})
        diag.update(considered=True,start=start)
        if t-start>4 or chosen.kind!='frontier' or not enters(chosen.goal_xy,p,n):return
        options=[(c,hid) for c,hid in pool if c.kind=='frontier' and c.j_unc>=minimum
                 and not enters(c.goal_xy,p,n) and np.linalg.norm(c.goal_xy-chosen.goal_xy)>=1.5]
        if not options:return
        relative=bearing(p+.75*n-pos,h)
        if abs(relative)>np.deg2rad(39.5):return
        rgb=policy._observations_cache['object_map_rgbd'][0][0]
        name=policy._target_object.split('|')[0].strip()
        name={'tv_monitor':'tv','sofa':'couch','plant':'potted plant'}.get(name,name)
        if name not in CUES:return
        crops=[np.ascontiguousarray(rgb[:,x:x+rgb.shape[1]//2,:3]) for x in (0,rgb.shape[1]//4,rgb.shape[1]//2)]
        values=np.array([np.mean([policy._itm.cosine(image,prompt) for prompt in (f"A {name}.",CUES[name])])
                         for image in crops])
        idx=0 if relative>.2 else 2 if relative<-.2 else 1
        if self.mode=='shuffled_semantic_peek':values=self.rng.permutation(values)
        defer=bool(values[idx]<np.median(values))
        diag.update(similarities=values.tolist(),sector=idx,defer=defer)
        if defer:return options[0]
