import numpy as np
from test_search_verify_regression import _DummyObstacleMap
from vlfm.nbv.search_verify_nbv import SearchVerifyConfig, SearchVerifyNBVPlanner


def test_frozen_selection_gate():
    for step, filled in [(12, False),(25, True),(25, False)]:
        rows = []
        for variant in ('expected_area_uniform','random_reobs','geometry_only_reobs'):
            cfg = SearchVerifyConfig.from_variant(variant)
            p = SearchVerifyNBVPlanner(cfg,200,20.)
            grid = _DummyObstacleMap()
            grid.explored_area[:] = True
            p.spatial_map.b_sp[:] = int(filled)
            snapshots = []
            original = p._sample_discrete_local_candidates
            def capture(*args):
                pool = original(*args)
                snapshots.extend((c.actions,c.score) for c,_ in pool)
                return pool
            p._sample_discrete_local_candidates = capture
            rng = np.random.get_state()
            *_, info = p.select_and_act(None, [0.,0.], 0., np.array([[2.5,0.]]),grid,None,step=step)
            assert np.random.get_state()[2:] == rng[2:]
            assert np.array_equal(np.random.get_state()[1],rng[1])
            rows.append((info['decision'], snapshots, info.get('chosen_score')))
            assert np.all(p.spatial_map.b_sp==int(filled))
            if step==25 and not filled:
                assert info['decision']=='local_reobs_start'
                assert 0 < info['plan_len'] <= 6
                if variant!='expected_area_uniform':
                    assert info['matched_selection']['residual_plan']==snapshots[0][0]
        assert rows[0]==rows[1]==rows[2]


def test_coordinate_convention_conservative_reduction():
    from vlfm.nbv.entrance_geometry import coarse,centers,cells
    seen=np.ones((1000,1000),bool)
    occupied=np.zeros_like(seen)
    occupied[500,500]=True
    seen[504,500]=False
    grid=coarse(seen,occupied)
    assert grid[124,125]==100 and grid[124,126]==-1 and grid[124,127]==0
    assert np.allclose(centers([125,124]),[.075,-.075])
    assert np.array_equal(cells(centers([123,100])),[123,100])


def test_inspection_is_bounded_and_event_only(monkeypatch):
    from types import SimpleNamespace
    import vlfm.nbv.entrance_inspection as trial
    monkeypatch.setattr(trial,'openings',lambda *a:[(np.array([1.,0.]),np.array([1.,0.]),1.)])
    grid=np.ones((1000,1000),bool)
    pos=np.zeros(2)
    search=[(SimpleNamespace(kind='frontier',goal_xy=np.array(p),j_unc=1.),None)
            for p in [[2.,0.],[0.,3.]]]
    local=[(SimpleNamespace(kind='local_reobs',pose_xy=pos,yaw=0.,actions=[2]*n,score=n),None)
           for n in [1,2,3,4,5,6]]
    for name in trial.MODES:
        control=trial.EntranceInspection(name,0)
        assert control.propose(12,pos,0,grid,~grid,local,search[:1],.12) is None
        target=control.propose(13,pos,0,grid,~grid,local,search,.12)
        assert (target is None)==(name in ('region_shadow','semantic_without_peek'))
        assert control.log[13]['plan']==[2]*3
        if control.pending is not None:
            policy=SimpleNamespace(_observations_cache={'object_map_rgbd':[(np.zeros((480,640,3)),)]},
                                   _target_object='chair',_itm=SimpleNamespace(cosine=lambda *a:.2))
            assert control.compare(policy,16,pos,0,search[0][0],search,.12) is None
        assert control.propose(25,pos,0,grid,~grid,local,search,.12) is None
        assert control.pending is None


def test_episode_weighted_auc_accounting():
    from scripts.audit.effective_memory_results import metrics
    assert np.isclose(metrics([50,250],4)['auc'],.35)
    assert np.isclose(metrics([50,250],4)['additional'],.125)
    assert metrics([50,250],4)['recall_250']==.25
    assert metrics([],0)['auc']==0


def test_semantic_ranking_ties():
    from scripts.audit.score_entrances import score_group
    scores=score_group([1,1],np.array([0,2]),np.ones(2))
    assert scores['auroc']==scores['pair_accuracy']==.5
    assert scores['regret']==1
