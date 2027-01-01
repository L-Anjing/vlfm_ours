import numpy as np
from scripts.audit.cached_pockets import decompose,indicators,dense,stats
from scripts.audit.pocket_routes import align
from scripts.audit.pocket_statistics import band,gate
from scripts.audit.pocket_reconstruction import count_cells,positive_mask

def test_last_observation():
    r=decompose(498,1,{"a":499},{})
    assert r['F']==1 and r['full']==.002 and r['window_6']==.002 and r['tail_change_6']==0
    assert decompose(499,1,{}, {})['full']==0

def test_catchup_negative_tail_and_cancelling_targets():
    r=decompose(100,2,{"a":101},{"a":130})
    assert r['g_12']==.5 and np.isclose(r['tail_change_12'],-370/1000)
    assert np.isclose(r['full'],29/1000)
    r=decompose(100,2,{"a":101,"b":200},{"a":200,"b":101})
    assert r['full']==0 and r['cancellation'] and r['affected']==2

def test_real_motions():
    a=dict(actions='221',poses=[[0,0]]*3,starts=[],strict={},hits={})
    b=dict(a,actions='321')
    c=indicators(a,b,497)
    assert c['first_action']==497 and c['first_pose']==498 and c['ids_equal']
    assert indicators(a,dict(a,actions='222'),497)['observed_pose_equal']

def test_bands_and_order():
    assert [band(x) for x in [None,2.99,3,6,6.01]]==['NA','<3','3-6','3-6','>6']
    a=[dict(anchor=[x,0],start=x,kind='frontier') for x in (0,3,7)]
    assert align(a,a[::-1])[0]=='inverted_unique_pair'
    assert align(a,a[1:])[0]=='insertion_or_omission'
    assert align(a,[dict(v,start=v['start']+2) for v in a])[0]=='same_order_shift'

def test_nested_gate():
    x=dict(local_gain=.4,length=1,reference=.4,winner_g=.35,winner_j=.315,winner_m=1,j_ref1=.5,
        winner_margin00=.105,winner_margin01=.04,winner_margin10=.055,winner_margin11=-.01,top_replaced=True)
    gate(x,'winner')
    assert x['winner_reject']=='relative' and x['winner_relative_test']=='joint'

def test_positive_sector():
    occ=np.zeros((1000,1000),bool)
    occ[532,500:540]=True
    exp=~occ;exp[540:560]=False
    mem=np.zeros_like(occ,dtype=float);mem[520,500]=1
    q=positive_mask([0,0,0],occ,exp,mem)
    assert not q[520,500] and not q[539,500] and not q[560,498]
    assert q[540,492]
    ids=np.argwhere(q)
    for h in [0,.5235987756,-1.0471975512]:
        expected=int((q&dense([.25,0],h,occ,exp)).sum())
        assert expected==count_cells(.25,0.,h,ids,occ,exp)
def test_equal_episode_weight():
    assert np.isclose(stats([{'i':0,'z':0},{'i':0,'z':0},{'i':1,'z':1}],'z')['delta'],.5)
