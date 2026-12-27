from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np

from vlfm.nbv.semantic_gain import METHODS, weights, relative_gate
from vlfm.nbv.search_verify_nbv import SearchVerifyConfig, SearchVerifyNBVPlanner, ActiveGoalState
from vlfm.nbv.trajectory_search import evaluate_spatial_gain
from vlfm.nbv.refbelief_lite import SensorFOVParams


def test_neutral_and_observation_only():
    support = np.array([0., .249999, .25, 1.])
    for mode in ("neutral_legacy", "target_attenuation", "centered_relevance"):
        w = weights(mode, support, np.zeros(4), dict(mu=.2,sigma=.02))
        assert np.array_equal(w[:2], np.ones(2)) and w[2] < 1
    assert np.array_equal(weights("obs_only_attenuation", support, object(), beta_obs=.5),
                          np.array([1., 1., .875, .5]))


def test_physical_gate_independent_of_semantic_winner():
    pool = [(NS(score=20.,physical_score=.1),None),(NS(score=.1,physical_score=1.),None)]
    assert not relative_gate(.6,pool,.65)
    assert relative_gate(.65,pool[::-1],.65)


def test_ray_window():
    shape=(240,240)
    occ=np.zeros(shape,bool)
    exp=occ.copy()
    exp[:140]=True
    w=np.ones(shape)
    w[:134]=.2
    args=([0,0],0.,occ,exp,np.zeros(shape),None,20.,120,SensorFOVParams())
    d={}
    evaluate_spatial_gain(*args,weights_2d=w,diagnostics=d,n_rays=3)
    assert d["unknown"]>0 and d["inherited"]>0
    w[:140]=1
    w[:125]=.2
    evaluate_spatial_gain(*args,weights_2d=w,diagnostics=d,n_rays=3)
    assert d["inherited"]==0


def state(key):
    planner=SearchVerifyNBVPlanner(SearchVerifyConfig.from_variant(key),map_size=200,ppm=20.)
    mask=np.zeros((200,200),bool)
    obs=NS(_map=mask,explored_area=~mask,_navigable_map=~mask,size=200,pixels_per_meter=20.,
           _episode_pixel_origin=np.array([100,100]))
    vm=NS(_map=np.full(mask.shape,.8),_value_map=np.full((*mask.shape,1),.24))
    return planner,obs,vm


def test_fixed_map_local_invariance():
    decisions=[]
    for key,(_,mode) in METHODS.items():
        if mode=='local_legacy':
            continue
        p,obs,vm=state(key)
        if mode=='obs_only_attenuation':
            del vm._value_map
        _,a,_,info=p.select_and_act(NS(_target_object='chair'),[0.,0.],0.,np.array([[2.,0.],[0.,2.]]),obs,vm,30)
        d=info['semantic']
        assert d['local']['n'] and not d['local_trigger_changed']
        decisions.append((a,d['uniform_max'],d['local']['weighted']))
    assert len(set(decisions))==1


def test_duplicate_probe_physical_hold_and_resume():
    goal=np.array([2.,0.])
    probes=[(goal,0.,goal,0),(goal,.5,goal,0)]
    for stashed in (False,True):
        for physical,keep in ((.13,True),(.11,False)):
            p,obs,vm=state(next(iter(METHODS)))
            ag=ActiveGoalState(4,'frontier',goal,goal,0.,10,np.zeros(2),10)
            if stashed:
                p._stashed_goal=ag
            else:
                p._active_goal=ag
            def fake(*args,diagnostics,**kwargs):
                weighted,uni=(.02,physical) if args[1]==0 else (.15,.01)
                diagnostics.update(uniform=uni,weighted=weighted,unknown=0.,inherited=0.,unsupported=0,cells=1)
                return weighted,weighted,0.,1,0
            prefix='vlfm.nbv.search_verify_nbv.'
            with patch(prefix+'generate_frontier_probes',return_value=probes), patch(prefix+'evaluate_spatial_gain',fake):
                info=p.select_and_act(NS(_target_object='chair'),[0.,0.],0.,goal[None],obs,vm,11)[-1]
            assert (info['reason'] in ('hold_hysteresis','resume_stashed_goal'))==keep
