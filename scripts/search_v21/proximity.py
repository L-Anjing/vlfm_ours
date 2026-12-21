"""Post-hoc geodesic distance from an actual path to annotated observation positions."""
from native import *
from analyze import save,pd
from scipy.spatial.distance import cdist

def main():
    r=OfflineRenderer(yaml.safe_load((OLD/'multi_main/M0_s0/hydra/.hydra/config.yaml').read_text()))
    records=[]
    for g,i,d,e in sorted(multi(),key=lambda v:v[1]):
        ep=F['episodes'][i]
        common=rows(d,'common_observation',e)
        states,ok,_,_=prefix(r,ep,common,e['actions'])
        assert all(ok)
        pf=r.sim.pathfinder
        path=np.asarray([s.position for s in states],np.float32)
        pos,times=np.unique(path,axis=0,return_index=True)
        for goal in F['goals_by_category'][Path(ep['scene_id']).name+'_chair']:
            k=int(goal['object_id'])
            if k not in M[i]['reachable_target_ids']:continue
            vp=np.asarray([v['agent_state']['position'] for v in goal['view_points'] if pf.is_navigable(v['agent_state']['position'])],np.float32)
            z=dict(method=g,task=i,id=k,views=len(vp),minimum=None,start=None,closest_step=None)
            if len(vp):
                m=cdist(pos,vp)
                best=np.inf
                for index in np.argsort(m.min(axis=1)):
                    if m[index].min()>=best:break
                    q=habitat_sim.MultiGoalShortestPath()
                    q.requested_start=pos[index];q.requested_ends=vp
                    if pf.find_path(q) and q.geodesic_distance<best:
                        best=q.geodesic_distance;z.update(minimum=best,closest_step=int(times[index]))
                q=habitat_sim.MultiGoalShortestPath();q.requested_start=path[0];q.requested_ends=vp
                if pf.find_path(q):z['start']=q.geodesic_distance
            records.append(z)
        print('DIST',i,g,len(records),flush=True)
    r.close();save(pd.DataFrame(records),'proximity',True)
if __name__=='__main__':main()
