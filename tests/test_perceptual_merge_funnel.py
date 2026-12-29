"""Offline audit invariants. No model services, policy steps or historical writes."""
import numpy as np
import pytest

from scripts.audit.perceptual_merge_funnel import (
    CURRENT, FROZEN, OVERLAP, RELAX, SMALL, Registration, endpoint, mask_iou,
    nearest, owner, trajectory_stats, missed_case,
)


def example(center, identity=101, mask=15):
    xyz = np.tile([center, 0., 0.], (120, 1))
    return dict(xyz=xyz, median=xyz[0], points=len(xyz), distance=1.,
                score=.93, identity=identity, closest=identity, box_owner=identity,
                mask=np.array([mask], np.uint8), accepted=True, failure=None,
                pixels={str(identity):120}, time=2)


@pytest.mark.parametrize('rule, distance, created', [
    (CURRENT, .99, False), (CURRENT, 1., True), (RELAX, .5, True), (RELAX, .49, False)])
def test_near_gate(rule, distance, created):
    reg = Registration(rule)
    assert reg.insert(dict(example(0), distance=distance), 1, 1)[1] == created


def test_same_frame_and_running_mean():
    reg = Registration(CURRENT)
    first, second = example(0.), example(1., 102, 240)
    assert mask_iou(first,second)==0
    for d in [first,second]:
        d['instance'],d['new'] = reg.insert(d,2,2)
    assert len(reg.centers)==1 and reg.centers[0][0]==.5
    records = [dict(visible={'101':120,'102':120}, clouds=[first,second],boxes=[first,second])]
    counts = trajectory_stats(records)
    assert counts['extra same instance']==counts['merged pairs distinct targets']==1
    ev = dict(matches=[dict(reg_instance_id=0,gt_object_id=101)])
    assert missed_case(records,102,ev)['stage']=='same frame neighbor merge'
    assert missed_case(records,101,ev)['stage']=='created but assigned elsewhere'


def test_surface_separation_across_and_within_frames():
    for frame in [1,2]:
        reg = Registration(OVERLAP)
        reg.insert(example(0),1,1)
        assert reg.insert(example(.35,102,240),frame,frame)==(1,True)
        assert reg.insert(example(.04),frame,frame)==(0,False)
    reg = Registration(SMALL)
    reg.insert(example(0),1,1)
    assert reg.insert(example(.61),2,2)==(1,True)


def test_current_mask_veto_even_if_historical_overlap():
    reg = Registration(OVERLAP)
    reg.insert(example(0),1,1)
    reg.insert(example(.15),2,2)
    assert reg.insert(example(-.15,102,240),2,2)==(1,True)


def test_frozen_center_and_ambiguous_identity():
    reg = Registration(FROZEN)
    reg.insert(example(0.),1,1)
    reg.insert(example(.1),2,2)
    assert reg.centers[0][0]==0.
    assert owner({'12':49}) is None and owner({'3':100,'4':100}) is None
    assert owner({'3':100,'4':101})==4
    boxes=[dict(center_episodic=[x,0,0],aabb_sizes_3d=[.5]*3,object_id=i)
           for i,x in enumerate([-.1,.1])]
    assert nearest([0,0,0],boxes) is None


def test_endpoint_no_forward_simulation():
    start=np.eye(4)
    end=endpoint(start,[2,2,2,1,3])
    np.testing.assert_allclose(end[:3,3],[0,.25,.88],atol=1e-10)
    assert np.isclose(end[0,0],.5)
    np.testing.assert_equal(start,np.eye(4))


def test_neighbor_box_does_not_count_as_target_detection():
    d = dict(example(0), pixels={'101':500,'102':80}, box_owner=101)
    records = [dict(visible=d['pixels'],clouds=[d],boxes=[d])]
    case = missed_case(records,102,dict(matches=[]))
    assert case['stage']=='no qualifying detection'
    assert case['overlap_stage']=='overlap with other object mask'


def test_near_rejection_is_exclusive():
    d = dict(example(0), accepted=False, box_owner=101, distance=.83)
    records = [dict(visible=d['pixels'],clouds=[d],boxes=[d])]
    assert missed_case(records,101,dict(matches=[]))['stage']=='near range only'
