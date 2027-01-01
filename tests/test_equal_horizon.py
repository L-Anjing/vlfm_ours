import copy,pytest
from types import SimpleNamespace as NS
from vlfm.nbv.equal_horizon import *
from vlfm.nbv.trajectory_search import evaluate_spatial_gain,evaluate_trajectory_gain
from vlfm.nbv.search_verify_nbv import SearchVerifyConfig

def one(q,w,m=.2,k=1):
    return (np.array([k]),np.array([q]),np.array([float(w)]),np.array([max(0.,q-m)]))
def test_breaks():
    a,b=one(.8,.4),one(.5,1)
    x=coverage([a,b],1);y=coverage([b,a],1)
    assert np.allclose(x,[.24,.42]) and np.allclose(y,[.3,.42])
    assert np.allclose([sum(x),sum(y)],[.66,.72])
    assert coverage([a]*12,1)[6]==coverage([a],1)[0]
    for j,f,expect in [(0,.2,[1.2,2.4]),(5,.75,[.75,5.25]),(11,.7,[0,.7])]:
        z=[one(0,1)]*12;z[j]=one(f,1,0)
        v=coverage(z,1)
        assert np.allclose([sum(v[:6]),sum(v)],expect)
def test_frames():
    cfg=SearchVerifyConfig.from_variant('expected_area_uniform')
    mem=np.zeros((200,200),np.float32);occ=mem.astype(bool);occ[149:151,91:100]=True
    for cut in [0,120,200]:
        exp=np.indices(mem.shape)[0]<cut
        mem[:]=np.random.default_rng(2).uniform(0,.75,mem.shape)
        before=mem.copy()
        f=Frozen(occ,exp,mem)
        s=np.array([0.,0.,.2])
        args=(occ,exp,mem,None,20,100,cfg.sensor)
        kw=dict(n_rays=37,ray_step_m=.05,alpha_0=1.,alpha_1=0.)
        v=evaluate_spatial_gain(s[:2],s[2],*args,**kw)[0]
        curve=f.curve([s]*12)
        assert np.allclose(curve,v,atol=1e-12,rtol=0) and abs(sum(curve)-12*v)<1e-11
        old=evaluate_trajectory_gain([(s[:2],s[2])]*2,*args,**kw)[0]
        print('cut',cut,'single',v,'old twice',old,'new twice',curve[1])
        if cut==120:assert old>v
        assert np.array_equal(mem,before)
def test_budget_ties():
    assert [horizon(499-v) for v in (0,4,6,9,12,50)]==[0,4,6,9,12,12]
    assert not admissible(7,100) and not admissible(1,499)
    assert not complete([1]*12,[[0]*3]*11,12)
    z=[dict(m=k,curve=[v]*12) for k,v in [(0,1),(6,1),(2,1),(2,1)]]
    for name in ('coverage','latency'):
        assert winner(z,name,12)==0
        z[0]['curve']=[0]*12
        assert winner(z,name,12)==2
        z[0]['curve']=[1]*12
def test_return():
    class Mock:
        def forecast(self,s,n):
            a=[2]*4+[1]*2 if n==6 else [1]*n
            return a,[[j,0,0] for j in range(n)],'complete'
    c=NS(actions=[3]*6,poses_seq=[([0,0],0)]*6,j_unc=1.,score=1.)
    f=NS(curve=lambda seq: np.arange(1,len(seq)+1))
    x=compare(30,[0,0,0],[c],Mock(),f)
    assert x['rows'][1]['actions']==[3]*6+[2]*4+[1]*2 and c.actions==[3]*6
    assert x['rows'][1]['latency']==78 and x['winners']['latency']==0
    near=NS(forecast=lambda s,n:([1],[[0,0,0]],'arrival'))
    assert not compare(30,[0,0,0],[c],near,f)['comparable']
    assert compare(495,[0,0,0],[c],Mock(),f)['rows'][1]['status']=='budget'

def test_view_order_and_incomplete_suffix():
    # No synthesis of views for early arrival, even if the shorter path is collision free.
    c=NS(actions=[3],poses_seq=[([0,0],0)],j_unc=1.,score=1.)
    class Early:
        def forecast(self,s,n):return [1],[[1.,0.,0.]],'arrival'
    class Partial:
        def forecast(self,s,n):
            if n<12:return [1],[[1.,0.,0.]],'arrival'
            return [1]*12,[[1.,0.,0.]]*12,'complete'
    f=NS(curve=lambda seq: np.arange(1,len(seq)+1))
    for tx in (Early(),Partial()):
        r=compare(30,[0.,0.,0.],[c],tx,f)
        assert not r['comparable'] and not any(r['winners'].values())
        assert 'curve' not in r['rows'][1]
    views=[one(.8,.4),one(.5,1)]
    seq=coverage(views)
    coverage(list(reversed(views)))
    assert np.array_equal(seq,coverage(views))

def test_binary_history_or():
    from vlfm.nbv.pointnav_controls import history,matched_residual
    q=np.zeros(3)
    for v,expected in [([.49,.50,.51],[0,1,1]),([.49,.12,1],[0,1,1])]:
        q=np.maximum(q,v)
        assert list(history(q))==expected
    assert list(matched_residual(np.array([.5,1,1]),q))==[1,0,0]

def test_full_credit_last_available_frame():
    from scripts.audit.fork_results import payoff,key
    branches=[{'strict':{'1':498,'2':499}},{'strict':{'1':498}},{'strict':{'1':498}}]
    r=payoff(branches,498,2)
    assert r[key(0,1,'full')]==r[key(0,1,'6')]==1/1000
    assert payoff(branches[1:]+branches[1:2],499,2)[key(0,2,'full')]==0

def test_equivalent_path_and_queues():
    class Same:
        def forecast(self,p,n):
            return [2]*n,[[0.,0.,0.]]*n,'complete'
    f=NS(curve=lambda p:np.repeat(.3,len(p)))
    c=NS(actions=[2]*6,poses_seq=[([0.,0.],0.)]*6,j_unc=1.,score=1.)
    for remaining in [0,4,6,9,12,18]:
        r=compare(499-remaining,[0.,0.,0.],[c],Same(),f)
        assert not any(r['winners'].values())
        assert r['rows'][1]['local']==[2]*6
        assert r['rows'][1]['status']==('budget' if remaining<6 else 'complete')
        if remaining>=6:
            assert r['rows'][1]['curve']==r['rows'][0]['curve']
            assert len(r['rows'][1]['actions'])==min(12,remaining)
    c.actions=[2]*7;c.poses_seq+=[([0.,0.],0.)]
    assert compare(100,[0.,0.,0.],[c],Same(),f)['rows'][1]['status']=='budget'
