"""Extra registered intervention for task 7. N1 exploration until sofa, real online object map, no reference trajectory input."""
from runner import *
from vlfm.navigation.discrete import plan,validmap
from vlfm.mapping.object_point_cloud_map import ObjectPointCloudMap
import sys
variant=sys.argv[1]
assert variant in ('resolved','center')
out=base/'diagnostic'/variant
assert not out.exists()
old=Policy.from_config
orig=ObjectPointCloudMap.get_best_object
def track(self,name,pos):
    old=None if self.last_target_coord is None else self.last_target_coord.copy()
    res=orig(self,name,pos)
    self.reused=old is not None and np.array_equal(old,res)
    return res
ObjectPointCloudMap.get_best_object=track
def factory(cfg):
    p=old(cfg);original=p._pointnav;n=ObjectApproach(Params.load(cfg),True)
    if variant=='center':
        from vlfm.navigation.discrete import targets
        n.resolver.object=lambda m,s,f,grid,cloud,radius:(*targets(m,n.c,s,f,grid,False),f)
    def branch(goal,stop=False):
        if not stop:return original(goal,stop=False)
        a=p._observations_cache
        s=np.r_[a['robot_xy'],a['robot_heading']]
        cloud=p._object_map.get_target_cloud(p._target_object)
        act,status=n.navigate(p._obstacle_map,s,goal,cloud,p._pointnav_stop_radius,p._num_steps)
        p._last_goal=goal.copy();p._called_stop=status=='mission_stop'
        p._last_nav_telemetry=dict(n.telemetry(goal,act),status=status,reused=p._object_map.reused,cloud_size=len(cloud))
        return torch.tensor([[act]],dtype=torch.long)
    p._pointnav=branch
    return p
Policy.from_config=staticmethod(factory)
sys.argv=['live.py','--backend','astar_lookahead','--task','7','--out',str(out)]
live.main()
a=rows(path('N1',7));b=rows(out)
assert len(b)>=115
for j in range(115):
    assert np.allclose(a[j]['pose'],b[j]['pose']) and np.allclose(a[j]['nav'].get('raw_goal_xy',[0,0]),b[j]['nav'].get('raw_goal_xy',[0,0]))
    if j<114:assert a[j]['action']==b[j]['action']
print('MATCHED PREFIX',variant,len(b),b[-1]['nav']['status'])
