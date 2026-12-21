"""Process-local diagnostic interventions. No changes to deployment imports."""
import os,runpy,sys,json
from pathlib import Path
import numpy as np

def install(group):
    from vlfm.search_v2.controller import SearchV2Controller as Controller
    from vlfm.search_v2.progress import ProgressMonitor
    base=Controller.select_frontier
    if group=='Replay':
        from diag import attach,sample
        attach()
    if group in ('H','MH'):
        evaluate=ProgressMonitor.evaluate
        def persist(self,*args,**kw):
            assert not self.c.surface.enabled and self.c.config.selection=='original'
            p=evaluate(self,*args,**kw)
            p.update(would_release_without_gate=p['release'],release=False,release_primary=None)
            return p
        ProgressMonitor.evaluate=persist
    def select(self,policy,observations,frontiers,pts,vals):
        robot=policy._observations_cache['robot_xy']
        dist=np.linalg.norm(pts-robot,axis=1)
        order=np.arange(len(pts))
        extra=[]
        grid=policy._obstacle_map
        for x,y in grid._xy_to_px(pts):
            p=np.s_[max(y-20,0):y+21,max(x-20,0):x+21]
            unknown=~(grid.explored_area[p]|grid._map[p].astype(bool))
            extra.append(int(unknown.sum()))
        # Ties always broken by original frontier extraction order, never V.
        idx=np.array([np.argmin(np.linalg.norm(pts-p,axis=1)) for p in frontiers])
        if group in ('Nearest','M5','NearFixed'):
            order=idx[np.argsort(dist[idx],kind='stable')]
        if group.startswith('Random'):
            order=np.random.default_rng([int(group[6:]),policy._num_steps]).permutation(idx)
        if group=='Geometry':
            order=idx[np.argsort(-np.array(extra)[idx],kind='stable')]
        if group.startswith('Branch'):
            spec=json.loads(os.environ['BRANCH_SPEC'])
            if policy._num_steps==spec['step']:
                j=int(np.argmin(np.linalg.norm(pts-spec['point'],axis=1)))
                assert np.linalg.norm(pts[j]-spec['point'])<.001
                order=np.r_[j,order[order!=j]]
        values=np.asarray(vals)[order].tolist()
        if group in ('M5','NearFixed','SemFixed'):values=[0.]*len(order)
        result=base(self,policy,observations,frontiers,pts[order],values)
        self.pending_decision['diagnostic']=dict(order=order.tolist(),values=list(map(float,vals)),
            distance=dist.tolist(),unknown_cells=extra)
        if group=="Replay":self.pending_decision["diagnostic"].update(sample(self,policy,pts,vals))
        return result
    Controller.select_frontier=select

if __name__=='__main__':
    install(os.environ['V21_GROUP'])
    runpy.run_path('scripts/evaluate_bamos.py',run_name='__main__')
