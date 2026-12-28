"""Offline replay and scoring invariants on small deterministic fixtures."""
import math
import numpy as np
import pytest

from vlfm.nbv.regional_semantics import CausalGrid, QUERIES, footprint, ownership, regional_score
from vlfm.nbv.search_verify_nbv import SearchVerifyConfig
from scripts.eval.evaluate_offline_semantic_decisions import (
    NavigationLabels, aabb_pixels, duplicate, method_scores, pairs, representatives,
)


def test_neutrality():
    scores = np.array([.5, .2, -.1])
    mass = np.arange(6).reshape(3, 2)
    for alpha, confidence in [(0., np.ones(2)), (.75, np.zeros(2))]:
        actual = regional_score(scores, mass, confidence, np.array([.6, -.1]), alpha)
        np.testing.assert_allclose(actual, scores, atol=1e-10, rtol=0)


def test_causal_prefix():
    grid = CausalGrid(101, 10, 50, 20.)
    explored = np.ones((101, 101), bool)
    depth = np.full((30, 40), 2.)
    scores = np.arange(20).reshape(4, 5)*.01
    grid.update(0, np.zeros(2), 0., depth, explored, scores)
    before = grid.statistics(0)[0]
    assert grid.mass[65, 50] > 0 and grid.mass[71, 50] == 0
    with pytest.raises(ValueError):
        grid.statistics(1)
    grid.update(1, np.zeros(2), 0., depth, explored, scores+5)
    assert before.max() < .25
    with pytest.raises(ValueError):
        grid.statistics(0)
    with pytest.raises(ValueError):
        grid.update(0, np.zeros(2), 0., depth, explored, scores)


def test_visibility_partition_and_wall():
    blocked = np.zeros((81, 81), bool)
    anchors = np.array([[.2, -.3], [.2, .3]])
    points = np.array([[.3, -.3], [.3, .3]])
    normals = np.array([[1., 0.], [1., 0.]])
    for crossing in (False, True):
        for wall in (False, True):
            blocked[:, 40] = wall
            allocation = ownership(points, anchors, normals, blocked, 20, 40, crossing)
            assert np.all(allocation.sum(1) <= 1 + 1e-12)
            assert np.all(allocation.diagonal() > 0)
            if wall:
                assert allocation[0, 1] == allocation[1, 0] == 0.


def test_frozen_raycast_has_known_and_unknown_contributions():
    cfg = SearchVerifyConfig.from_variant("expected_area_uniform")
    blocked = np.zeros((161, 161), bool)
    explored = ~blocked
    explored[111:] = False
    memory = np.full(blocked.shape, .25)
    totals, rays, _, known, _, unknown, _ = footprint(
        np.zeros(2), 0., blocked, explored, memory, 20., 80, cfg)
    assert min(totals) > 0 and len(rays) == cfg.n_rays
    assert abs(totals[0] - known.sum() - unknown.sum()) < 1e-10
    blocked[105] = True
    result = footprint(np.zeros(2), .2, blocked, explored, memory, 20., 80, cfg)
    assert result[0][2] == 0.


def test_boxes_use_optical_depth_and_pixel_centres():
    boxes = [(np.array([0., 0., -2.]), np.ones(3)), (np.array([0., 0., 1.]), np.ones(3))]
    image = np.full((8, 8), 3.)
    assert list(aabb_pixels(image, np.zeros(3), np.eye(3), boxes, 6.)) == [16, 0]
    image[:] = 1.
    assert aabb_pixels(image, np.zeros(3), np.eye(3), boxes, 6.).sum() == 0


def test_decision_deduplication():
    anchors, idx = representatives([dict(anchor=np.array([x, 0.])) for x in (0., .4, 1.5)])
    assert idx == [0, 2]
    previous = 12, np.zeros(2), anchors
    assert duplicate(previous, 19, np.zeros(2), anchors)
    assert not duplicate(previous, 20, np.zeros(2), anchors)
    assert not duplicate(previous, 13, np.zeros(2), anchors+1)


def test_first_gate_uses_path_order_and_direction():
    anchors = np.array([[2., 0.], [1., 0.]])
    normals = np.array([[1., 0.], [1., 0.]])
    path = np.array([[0., 0.], [4., 0.]])
    assert NavigationLabels.first_gate(path, anchors, normals) == 1
    assert NavigationLabels.first_gate(path[::-1], anchors, normals) is None


def test_disjoint_pairs_and_ties():
    actual = pairs(np.array([1., 0., 0.]), np.array([0, 0, 2]), np.array([[.5, .5, .1]]))
    assert actual["All"][0] == .75 and actual["Pure Context"][0] == .5
    assert actual["Continued Search"][0] == 1. and "Weak Evidence" not in actual


def test_controls_share_candidate_pool():
    decision = dict(probes=[
        dict(uniform=score, branch=i, known_mass=[0., 0.], unknown_mass=[0., 0.],
             full_unknown_mass=[0., .5*i], cell_delta=np.zeros((2, len(QUERIES))),
             cell_bound=0., max_cell_support=0.)
        for i, score in enumerate([.3, .2])],
        relevance=np.ones((2, len(QUERIES))), confidence=[0., 0.], utility=[0., 1.])
    for name, scores, _, _ in method_scores(decision, .5, np.tile([1, 0], (100, 1))):
        expected = int(name in ("Unconstrained Oracle", "Constrained Oracle (Full Support)"))
        assert np.all(np.argmax(scores, axis=-1) == expected)


def test_corpus_scale_uses_only_features_and_matches_mean_absolute_gain():
    from scripts.eval.score_cached_semantic_decisions import scale_match
    decision = dict(confidence=[.5], relevance=[[-.5]*len(QUERIES)],
                    probes=[dict(known_mass=[1.], unknown_mass=[3.]), dict(known_mass=[2.], unknown_mass=[0.])])
    calibration = scale_match([decision])
    assert calibration["constant"] == pytest.approx(2.)
    assert abs(calibration["residual"]) < 1e-12
    decision["confidence"] = [0.]
    with pytest.raises(ValueError):
        scale_match([decision])


def test_previous_anchor_and_hold_use_prefix_and_physical_gain():
    from scripts.eval.score_cached_semantic_decisions import previous_goals, active_probe, penalized
    records = [dict(nbv_decision=dict(decision="global_frontier", chosen_goal_xy=[x, 0.])) for x in (1., 3.)]
    records.insert(1, dict(nbv_decision=dict(decision="local_reobs_exec")))
    prev = previous_goals(records)
    assert prev == [None, [1., 0.], [1., 0.]]
    probes = [dict(anchor=[3., 0.], gain=.26, uniform=.23), dict(anchor=[1., 0.], gain=.13, uniform=.1)]
    decision = dict(probes=probes, reason="hold_hysteresis")
    matched = active_probe(decision, prev[-1])
    adjusted = penalized(decision, matched)
    assert adjusted["probes"][0]["uniform"] == pytest.approx(.08)
    assert probes[0]["uniform"] == .23
    assert adjusted["probes"][1]["uniform"] == .1
    probes[-1]["gain"] = .11
    assert active_probe(decision, prev[-1]) is None


def test_flip_direction_and_overlap_of_slices():
    from scripts.eval.score_cached_semantic_decisions import slices, blocked
    decision = dict(anchors=[[1., 0.], [4., .1]], xy=[0., 0.], confidence=[0., .25])
    assert slices(decision, 1).all()
    correct, incorrect = blocked(np.array([.2, .3, .1]), np.array([1, 2, 1]), np.array([0, 0, 2]), 0, 0)
    assert correct.tolist() == [True, False, False]
    assert incorrect.tolist() == [False, True, False]


def test_uniform_can_choose_the_same_correction_without_blocking_it():
    from scripts.eval.score_cached_semantic_decisions import flip_outcomes
    outcomes = flip_outcomes(np.array([0., 2.]), np.array([1]), np.array([1]), 0, 1)
    assert outcomes["Correct flips also selected by held Uniform"][0]
    assert not outcomes["Correct flips blocked"][0]
    assert outcomes["Net blocked benefit"][0] == 0


def test_offline_journal_backfill_is_scoped_and_repeatable(tmp_path):
    from scripts.eval.publish_semantic_offline import backfill

    journal = tmp_path / "UPDATE.md"
    name = "semantic_offline_eval_2026-12-27/frozen_uniform"
    heading = f"### Frozen Uniform · `{name}`"
    prior = (f"## 2026-12-28\n\n{heading}\n\nIncremental scoring\n\n"
             f"## 2026-12-27\n\n{heading}\n\nOriginal scoring\n\n### Older method\n")
    key = ("2026-12-27", name)
    journal.write_text(prior)
    backfill(journal, {key: "first result"})
    backfill(journal, {key: "verified result"})
    backfill(journal, {key: "verified result"})
    assert journal.read_text() == prior.replace("### Older", "**结果**　verified result\n\n### Older")
