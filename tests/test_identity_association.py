import numpy as np
import pytest
from scripts.audit.identity_association import (associate,assignment,score_tracks,public,
    direct,timing,ORIGINAL,FRAME,CHECK)


def box(x,bits=15):
    return dict(mask=np.array([bits],np.uint8),xyz=np.array([[x,0.,0.]]),
                median=np.array([x,0.,0.]),points=1,distance=2.,score=.9)


def run(rule,*steps):
    frames=[{(t,j):v for j,v in enumerate(row)} for t,row in enumerate(steps)]
    return associate(frames,rule)


def test_sequential():
    events=run(ORIGINAL,[box(0),box(1),box(1.4)])
    assert [e[1] for e in events]==[0,0,0]
    assert events[-1][2][0]==pytest.approx(.8)


def test_three():
    assert len({e[1] for e in run(FRAME,[box(0),box(.2),box(.3)])})==3


def test_compete():
    events=run(FRAME,[box(0)],[box(.8),box(.3)])
    assert next(e[1] for e in events if e[0]==(1,1))==0


def test_cardinality():
    assert assignment([[.2],[-.9]],[[0],[1.1]])=={0:1,1:0}


def test_radius():
    assert assignment([[1.01]],[[0]])=={}
    assert assignment([[1.]],[[0]])=={0:0}


def test_order():
    frame={(0,0):box(.4),(0,1):box(.3)}
    assert [x[:2] for x in associate([frame],FRAME)]==[x[:2] for x in associate([dict(reversed(list(frame.items())))],FRAME)]


def test_non_transitive():
    events=run(CHECK,[box(0),box(.15),box(.30)])
    assert sum(e[-1] for e in events)==1


def test_disjoint():
    assert len({e[1] for e in run(CHECK,[box(0),box(.05,240)])})==2


def test_large():
    assert [e[1] for e in run(CHECK,[box(0)],[box(.95)],[box(-.9)])]==[0,0,1]


def score(items):
    objects={g:dict(center_episodic=[0]*3,aabb_sizes_3d=[.5]*3) for g in (10,11)}
    events=[((t,j),track,np.array([x,0,0]),False) for j,(t,track,g,x) in enumerate(items)]
    labels={(t,j):dict(gt=g,pixels=j+50,score=.9,points=200) for j,(t,track,g,x) in enumerate(items)}
    return score_tracks(events,labels,objects)


def test_duplicates():
    tracks,credit,_=score([(0,0,10,0),(1,1,10,0),(2,1,11,0)])
    assert credit=={10:(0,0)} and tracks[1]['bound']==10


def test_switch():
    tracks,credit,counts=score([(30,0,10,0),(200,0,11,0)])
    assert credit=={10:(30,0)} and counts['identity switches']==1


def test_late():
    assert score([(0,0,None,0),(20,0,10,1.5),(25,0,None,.5)])[1]=={10:(25,0)}


def test_conflict():
    assert score([(0,0,10,0),(0,0,11,0)])[1]=={11:(0,0)}


def test_ambiguity():
    assert direct(dict(identity=11,closest=10)) is None
    assert score([(0,0,None,0)])[1]=={}


def test_empty():
    assert run(FRAME,[],[])==[]


def test_zero():
    assert timing([],0)['auc']==0


def test_invariance():
    data=[dict(box(.1),identity=10,closest=10),dict(box(.15),identity=11,closest=11)]
    for rule in (FRAME,ORIGINAL,CHECK):
        run(rule,[public(d) for d in data])
        assert [direct(d) for d in data]==[10,11]


def test_no_identity():
    assert set(public(dict(box(0),gt=10,identity=11,closest=11)))==set(box(0))
