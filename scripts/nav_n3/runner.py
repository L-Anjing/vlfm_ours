"""Process-local selector for the original frozen live.py driver."""
from navdata import *
from vlfm.navigation.discrete import Params,Discrete,ObjectApproach
import torch
import vlfm.run
from vlfm.policy.habitat_policies import HabitatITMPolicyV2 as Policy
import live
from vlfm.navigation.scan_planner_adapter import ScanPlannerNavigator
tags=dict(N3_A='pointnav',N3_C='pointnav',N3_raw='pointnav',N3_full='pointnav',N1c='astar_lookahead',N2c='scan_planner',N2Lc='scan_planner_lidar')
def install(p,g,c):
    original=p._pointnav
    obj=ObjectApproach(Params.load(c),True) if g=="N3_C" else None
    if g.startswith('N2'):p._nav_backend_obj._worker_log_dir=base/'scan'
    def controller(goal,stop=False):
        if stop and obj is not None:
            obs=p._observations_cache
            s=np.r_[obs['robot_xy'],obs['robot_heading']]
            cloud=p._object_map.get_target_cloud(p._target_object)
            act,status=obj.navigate(p._obstacle_map,s,goal,cloud,p._pointnav_stop_radius,p._num_steps)
            p._last_goal=goal.copy()
            p._called_stop=status=='mission_stop'
            p._last_nav_telemetry=dict(obj.telemetry(goal,act),status=status,stop_requested=True,
                stop_reference=goal.tolist(),cloud_size=len(cloud),stop_radius=p._pointnav_stop_radius)
            return torch.tensor([[act]],dtype=torch.long)
        if stop:return p._pointnav_legacy(goal,stop=True)
        if g.startswith('N3'):raise AssertionError('unexpected Frontier PointNav fallback')
        return original(goal,stop)
    p._pointnav=controller
    if not g.startswith('N3'):return
    nav=Discrete(Params.load(c),g!='N3_raw',g=='N3_A')
    p._discrete=nav
    reset=p._reset
    def clear(*args,**kw):
        nav.reset()
        if obj is not None:obj.reset()
        return reset(*args,**kw)
    p._reset=clear
    def explore(obs):
        if obj is not None:obj.plan=None
        t=p._num_steps;cache=p._observations_cache
        pts=np.array(cache['frontier_sensor'],float).reshape(-1,2)
        p._last_frontiers=pts.copy()
        s=np.r_[cache['robot_xy'],cache['robot_heading']]
        seen,surf=footprint(cache['bamos_raw_depth'],s)
        nav.begin(p._obstacle_map,s,t,np.union1d(seen,surf))
        options=nav.allowed(pts);f=None;act=0
        if not np.array_equal(pts,np.zeros((1,2))):
            while len(options):
                f,_=p._get_best_frontier(obs,options)
                act=nav.command(p._obstacle_map,s,f,frozen=len(options)==1) or 0
                if act:break
                options=options[np.linalg.norm(options-f,axis=1)>.5]
                if not nav.full:break
        p._last_nav_telemetry=nav.telemetry(f,act)
        if not len(pts):p._last_nav_telemetry['status']='no_frontier'
        if f is not None:p._last_goal=np.asarray(f).copy()
        return torch.tensor([[act]],dtype=torch.long)
    p._explore=explore

def main():
    g,i,stage=sys.argv[1],int(sys.argv[2]),sys.argv[3]
    p=path(g,i) if stage=='formal' else base/stage/f'{g}_{i}'
    if p.exists():raise FileExistsError(p)
    limit=int(sys.argv[4]) if len(sys.argv)>4 else 500
    original=Policy.from_config
    holder=[]
    def factory(c):
        obj=original(c)
        install(obj,g,c);holder.append(obj);return obj
    Policy.from_config=staticmethod(factory)
    sys.argv=['live.py','--backend',tags[g],'--task',str(i),'--out',str(p),'--max-steps',str(limit)]
    live.main()
    obj=holder[0]
    if hasattr(obj,'_discrete'):
        nav=obj._discrete
        (p/'planner.json').write_text(json.dumps(dict(method=g,plans=nav.calls,replans=nav.replans,events=nav.events)))
    (p/'complete').write_text(g)
if __name__=='__main__':main()
