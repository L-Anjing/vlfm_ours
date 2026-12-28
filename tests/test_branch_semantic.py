"""Unit tests for Branch-Level Fresh Semantic Selection (tiebreak / ranking / bounded_bonus)."""
from types import SimpleNamespace
import numpy as np

from vlfm.nbv.branch_semantic import query_vlfm_frontier_median, select_fresh_semantic_frontier
from vlfm.nbv.search_verify_nbv import SearchVerifyConfig


def _make_vmap(size: int = 200, ppm: float = 20.0):
    origin = size // 2
    vmap = np.zeros((size, size, 1), dtype=np.float32)
    return SimpleNamespace(_value_map=vmap, pixels_per_meter=ppm, _episode_pixel_origin=(origin, origin))


def _paint_xy(vm, x: float, y: float, val: float, half_px: int = 3):
    ppm = vm.pixels_per_meter
    ox, oy = vm._episode_pixel_origin
    px = int(-x * ppm) + ox
    py = int(-y * ppm) + oy
    row = vm._value_map.shape[0] - px
    col = py
    vm._value_map[row - half_px : row + half_px + 1, col - half_px : col + half_px + 1, 0] = val


def _cand(gx: float, gy: float, score: float, j_unc: float = 0.35):
    return SimpleNamespace(
        kind="frontier",
        goal_xy=np.array([gx, gy], dtype=float),
        pose_xy=np.array([gx, gy], dtype=float),
        yaw=0.0,
        score=float(score),
        j_unc=float(j_unc),
        j_tar=0.0,
    )


def test_vlfm_median_ignores_zeros():
    vm = _make_vmap()
    assert query_vlfm_frontier_median(vm, (1.0, 0.0), radius_m=0.5) == -1.0
    _paint_xy(vm, 1.0, 0.0, 0.25, half_px=2)
    val = query_vlfm_frontier_median(vm, (1.0, 0.0), radius_m=0.5)
    assert abs(val - 0.25) < 1e-5


def test_tiebreak_flips_only_within_competitive_delta():
    vm = _make_vmap()
    # Ep 16-like competitive pair (0.313 vs 0.304, gap 0.009 <= 0.08)
    _paint_xy(vm, 1.0, 0.0, 0.11)
    _paint_xy(vm, -1.0, 0.0, 0.18)
    cands = [(_cand(1.0, 0.0, 0.313), None), (_cand(-1.0, 0.0, 0.304), None)]
    (chosen, _), diag = select_fresh_semantic_frontier(cands, vm, "tiebreak", tiebreak_delta=0.08)
    assert diag["flipped"] is True
    assert np.allclose(chosen.goal_xy, [-1.0, 0.0])

    # Ep 01-like wide gap (0.376 vs 0.146, gap 0.230 > 0.08) -> tiebreak must NOT flip
    cands_wide = [(_cand(1.0, 0.0, 0.376), None), (_cand(-1.0, 0.0, 0.146), None)]
    (chosen_w, _), diag_w = select_fresh_semantic_frontier(cands_wide, vm, "tiebreak", tiebreak_delta=0.08)
    assert diag_w["flipped"] is False
    assert np.allclose(chosen_w.goal_xy, [1.0, 0.0])


def test_ranking_flips_wide_gap_but_skips_dead_zero_gain():
    vm = _make_vmap()
    _paint_xy(vm, 1.0, 0.0, 0.1077)
    _paint_xy(vm, -1.0, 0.0, 0.1160)
    cands = [(_cand(1.0, 0.0, 0.376, j_unc=0.396), None), (_cand(-1.0, 0.0, 0.146, j_unc=0.166), None)]
    (chosen, _), diag = select_fresh_semantic_frontier(cands, vm, "ranking", min_gain=0.12)
    assert diag["flipped"] is True
    assert np.allclose(chosen.goal_xy, [-1.0, 0.0])

    # Dead frontier (j_unc=0.02, score=-0.05) should not beat valid frontier
    cands_dead = [(_cand(1.0, 0.0, 0.30, j_unc=0.32), None), (_cand(-1.0, 0.0, -0.05, j_unc=0.02), None)]
    (chosen_d, _), diag_d = select_fresh_semantic_frontier(cands_dead, vm, "ranking", min_gain=0.12)
    assert diag_d["flipped"] is False
    assert np.allclose(chosen_d.goal_xy, [1.0, 0.0])


def test_bounded_bonus_respects_bounds_and_std_floor():
    vm = _make_vmap()
    # Strong semantic contrast (0.10 vs 0.22) flips a 0.20 geometric gap
    _paint_xy(vm, 1.0, 0.0, 0.10)
    _paint_xy(vm, -1.0, 0.0, 0.22)
    cands = [(_cand(1.0, 0.0, 0.35), None), (_cand(-1.0, 0.0, 0.15), None)]
    (chosen, _), diag = select_fresh_semantic_frontier(cands, vm, "bounded_bonus", bonus_beta=0.25)
    assert diag["flipped"] is True
    assert np.allclose(chosen.goal_xy, [-1.0, 0.0])

    # Tiny noise (0.100 vs 0.101) must NOT flip a 0.10 gap due to std_floor=0.015
    vm2 = _make_vmap()
    _paint_xy(vm2, 1.0, 0.0, 0.100)
    _paint_xy(vm2, -1.0, 0.0, 0.101)
    cands2 = [(_cand(1.0, 0.0, 0.30), None), (_cand(-1.0, 0.0, 0.20), None)]
    (chosen2, _), diag2 = select_fresh_semantic_frontier(cands2, vm2, "bounded_bonus", bonus_beta=0.25)
    assert diag2["flipped"] is False


def test_presets_strictly_match_uniform_backbone():
    base = SearchVerifyConfig.from_variant("expected_area_uniform").to_dict()
    for preset, expected_mode in [
        ("fresh_sem_tiebreak", "tiebreak"),
        ("fresh_sem_ranking", "ranking"),
        ("fresh_sem_bounded_bonus", "bounded_bonus"),
    ]:
        cfg = SearchVerifyConfig.from_variant(preset).to_dict()
        diffs = {k: (base[k], cfg[k]) for k in base if base[k] != cfg[k]}
        assert diffs == {
            "variant_name": ("expected_area_uniform", preset),
            "fresh_semantic_mode": ("", expected_mode),
        }, f"Unexpected config drift for {preset}: {diffs}"
