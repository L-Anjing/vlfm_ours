import math
import numpy as np
from vlfm.nbv.representation import *
from vlfm.nbv.refbelief_lite import SpatialBeliefMap
from vlfm.nbv.trajectory_search import evaluate_spatial_gain

def test_updates():
    b=accumulate(accumulate(0.,.2),.2)
    assert np.allclose([b,.9-.2,.9*.8,.9*(1-b)],[.36,.7,.72,.576])
    assert np.isclose(accumulate(.2,.9),accumulate(.9,.2))
    assert np.isclose(.2*(1-.2),.16)
    assert np.isclose(accumulate(.8,0),.8)
    sp=SpatialBeliefMap(size=180);sp.collect_visible=True
    opt=Representation(CUMULATIVE,180)
    free=np.zeros((180,180),bool)
    for t in range(2):
        sp.update([0,0],0,free,~free);opt.observe(sp,t)
    assert np.all(opt.used>=sp.b_sp-1e-12) and opt.used[20,20]==0
    opt.reset();assert not opt.used.any() and opt.step==-1

def test_sesm():
    assert np.allclose(confidence(0,np.radians([0,39.5,-39.5])),[1,0,0])
    for g,v in [(1,3.495794),(0,1+.2*math.log(11))]:
        s,n=1,0
        for _ in range(10):s,n,*_=spatial_update(s,n,g,.2)
        assert n==10 and abs(s-v)<1.e-6,(s,v)
    assert abs((5-3.495794)/4-.376052)<1e-6
    assert spatial_update(4.99,100,1,1)[0]==5
    a=Representation(SESM,50)
    a.s[1,1]=2;a.n[1,1]=3;a.reset()
    assert (a.s==1).all() and not a.n.any()

def test_project():
    d=np.full((4,6),1/3)
    opts=(d,np.eye(4),.5,5,2.,2.,160,20,80)
    assert not project([], *opts).any()
    m=np.zeros_like(d,bool);m[2,3]=True
    a=[dict(segmentation=m,area=1),dict(segmentation=np.ones_like(m),area=m.size)]
    v=project(a,*opts)
    assert v[120,80]==v[120,60]==1 and v.max()==1
    assert np.array_equal(v,project(a[::-1],*opts))
    d[:]=0;assert not project(a,*opts).any()

def test_rays():
    sp=SpatialBeliefMap(size=180)
    m=sp.b_sp;m.fill(.2);old=m.copy()
    occ=np.zeros_like(m,bool);exp=~occ
    exp[130:]=False;occ[140,:]=True
    def gain(k,decay=3.):
        rec=[]
        a=evaluate_spatial_gain([0,0],0,occ,exp,m,None,20,90,sp.sensor,alpha_0=1.,alpha_1=0.,n_rays=37,ray_step_m=.05,
            residual_mode=k,decay_length_m=decay,cell_records=rec)
        flat=np.concatenate([r[0] for r in rec])
        assert len(set(flat))==len(flat) and max(flat//180)<140
        return a,dict(zip(rec[0][0],rec[0][2]))
    r,u=gain("positive");p,_=gain("multiplicative");v,w=gain("positive",math.inf)
    assert r[1]<p[1] and r[2]==p[2]>0 and v[1]>r[1] and v[2]>r[2]
    assert np.isclose(w[125*180+90]/u[125*180+90],math.exp(1.75/3))
    assert np.array_equal(m,old)
