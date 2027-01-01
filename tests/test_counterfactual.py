import numpy as np
from vlfm.nbv.pointnav_controls import matched_residual
from vlfm.nbv.trajectory_search import evaluate_spatial_gain
from vlfm.nbv.search_verify_nbv import SearchVerifyConfig

def test_matched():
    assert matched_residual(np.array([.49,.5,.6,.7]),np.array([0,.49,.5,.9])).tolist()==[0,1,0,0]
    cfg=SearchVerifyConfig.from_variant('expected_area_uniform')
    empty=np.zeros((180,180),bool)
    for seen in [empty,~empty]:
        m=empty.astype(float)
        def run(**kw):
            return evaluate_spatial_gain([0.,0.],0,empty,seen,m,None,20,90,cfg.sensor,alpha_0=1.,alpha_1=0.,residual_mode='matched_binary050',**kw)
        rows=[]
        val=run(cell_records=rows)
        assert val[0]>0 and val[0]==val[1 if seen.any() else 2]
        flat,q,w,_=rows[0]
        assert np.array_equal(w>0,q>=.50)
        assert run(virtual_q=dict.fromkeys(map(int,flat),.50))[0]==0
        assert run(excluded_cells=~empty)[0]==0 and run()==val
        assert not m.any()

def test_dense():
    from scripts.audit.fork_geometry import dense
    free=np.zeros((200,200),bool);exp=~free
    exp[135:155]=False
    a=dense([0,0],0,free,exp)
    assert a[110,100] and a[134,102] and a[140,101] and not a[156,100]
    assert not a[105,100] and not a[130,145] and not a[85,100]
    free[129,:]=True
    b=dense([0,0],0,free,exp)
    assert b[128,102] and not b[129:].any()

def test_restore_rng():
    import torch,random
    from scripts.audit.fork_geometry import rng_state,restore_rng
    def sample():return random.random(),np.random.rand(),torch.rand(1).item()
    state=rng_state();a=sample();restore_rng(state);assert a==sample()

def test_snapshot_and_restore():
    # Isolate the Habitat-specific hooks from all other policy tests.
    import sys,subprocess
    subprocess.run([sys.executable,'-c',"""
from scripts.audit.fork_runtime import *
from types import SimpleNamespace as NS
state=NS(position=np.array([1.,2.,3.]),rotation=1.)
class Agent:
    scene_node=NS(rotation=1.)
    def get_state(self):return copy.deepcopy(state)
    def set_state(self,s):state.__dict__.update(vars(s))
pn=NS(policy=object(),pointnav_test_recurrent_hidden_states=torch.tensor([3.]),pointnav_prev_actions=torch.tensor([1]))
pol=NS(_pointnav_policy=pn,_nbv_planner=NS(_local_active=False),_obstacle_map=np.ones(3),_observations_cache={'rgb':np.ones(3)},_num_steps=28)
e=NS(agent=Agent(),pol=pol,history=[],clouds=[],outer=(torch.ones(3),),last_det=None)
frame=dict.fromkeys(keys);frame['self']=pol._nbv_planner
snap=snapshot(e,frame)
pol._obstacle_map[:]=0;state.position[:]=0;pn.pointnav_prev_actions*=3
restore(e,snap)
assert e.pol._obstacle_map.all() and state.position[0]==1 and e.pol._pointnav_policy.pointnav_prev_actions.item()==1
e.pol._nbv_planner._local_active=True;e.pol._pointnav_policy.pointnav_test_recurrent_hidden_states.zero_()
restore(e,snap)
assert not e.pol._nbv_planner._local_active and e.pol._pointnav_policy.pointnav_test_recurrent_hidden_states.item()==3
"""],check=True)

def test_action_billing():
    from scripts.audit.fork_results import payoff
    b=[dict(strict={'1':t}) for t in [493,494,499]]
    result=payoff(b,492,2)
    assert result['look_now_minus_defer_6']==1/1000
    assert result['look_now_minus_skip_region_full']==6/1000
    assert result['look_now_minus_skip_region_50']==6/1000
