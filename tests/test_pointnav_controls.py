import numpy as np
from types import SimpleNamespace
from vlfm.nbv.pointnav_controls import ARMS,history,prioritize

def test_binary():
    q=np.zeros(4)
    for x in ([.49,.50,.71,0],[.49,.1,.1,0]):
        q=np.maximum(q,x)
        assert list(history(q))==[0,1,1,0]
    assert q[0]==.49

def test_sort():
    p=[(SimpleNamespace(cost_m=d,frontier_idx=i,score=g-.025*d,kind="frontier",
         pose_xy=np.array([d,0]),goal_xy=np.array([i,0])),None)
       for i,(d,g) in enumerate([(2,4),(1,.2),(1,1)])]
    before=[(id(c),c.score) for c,_ in p]
    for arm in ARMS:
        pool=list(p)
        x=prioritize(pool,arm)
        assert x["best"]==3.95 and pool[0][0].frontier_idx==int(arm in ARMS[:2])
        assert sorted(before)==sorted((id(c),c.score) for c,_ in pool)
    assert prioritize([],ARMS[1])["fallback"]=="geometric"

def test_empty_pool_guard():
    import torch
    from scripts.eval.pointnav_nostop import guard
    class Policy:
        _multitarget=object()
        _nbv_planner=SimpleNamespace()
        _num_steps=263
        def _explore(self,obs):
            return torch.tensor([[obs]])
    guard(Policy)
    obj=Policy()
    assert [obj._explore(i).item() for i in range(4)]==[2,1,2,3]
    assert obj._nbv_planner.last_decision["reason"]=="empty_pool_no_stop"
