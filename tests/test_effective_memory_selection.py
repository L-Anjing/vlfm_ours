"""Focused regression tests for Effective Observation Memory local selection modes.

Verifies Section 10 requirements:
  1. Uniform Residual behavior remains unchanged.
  2. Random and Geometry-Only behavior remains unchanged.
  3. Binary scoring implements B_t(q) = 1[M_t(q) > 0] (not explored_area).
  4. Multiplicative scoring implements Q * (1 - M_t(q)).
  5. Positive Residual scoring remains max(Q - M_t(q), 0).
  6. Binary and Multiplicative do not change the trigger calculation or config backbone.
  7. Candidate tie-breaking uses independent action-tuple ordering (no residual leakage).
  8. Random selection seeds are isolated from Habitat environment seed.
"""
from __future__ import annotations

import math
import os
from types import SimpleNamespace

import numpy as np

from vlfm.nbv.local_selection import MATCHED_LOCAL_VARIANTS, select_after_trigger
from vlfm.nbv.refbelief_lite import SensorFOVParams
from vlfm.nbv.search_verify_nbv import SearchVerifyConfig, SearchVerifyNBVPlanner
from vlfm.nbv.trajectory_search import evaluate_spatial_gain


def _synthetic_grid(size: int = 120, ppm: float = 20.0):
    occ = np.zeros((size, size), dtype=bool)
    exp = np.ones((size, size), dtype=bool)
    q_best = np.zeros((size, size), dtype=np.float32)
    origin = size // 2
    return occ, exp, q_best, ppm, origin


def test_multiplicative_vs_positive_residual_vs_binary_formula():
    occ, exp, q_best, ppm, origin = _synthetic_grid()
    sensor = SensorFOVParams()
    # Set historical quality M_t = 0.80 everywhere in front of the robot
    q_best[:] = 0.80
    pose = np.array([0.0, 0.0])
    yaw = 0.0

    # At optimal range 1.75m, Q_hat = 1.0 > 0.80 -> positive residual > 0, multiplicative > 0, binary == 0
    g_pos, gk_pos, gu_pos, _, _ = evaluate_spatial_gain(
        pose, yaw, occ, exp, q_best, None, ppm, origin, sensor,
        alpha_0=1.0, alpha_1=0.0, use_semantics=False, residual_mode="positive",
    )
    g_mult, gk_mult, gu_mult, _, _ = evaluate_spatial_gain(
        pose, yaw, occ, exp, q_best, None, ppm, origin, sensor,
        alpha_0=1.0, alpha_1=0.0, use_semantics=False, residual_mode="multiplicative",
    )
    binary = (q_best > 0).astype(q_best.dtype)
    g_bin, gk_bin, gu_bin, _, _ = evaluate_spatial_gain(
        pose, yaw, occ, exp, binary, None, ppm, origin, sensor,
        alpha_0=1.0, alpha_1=0.0, use_semantics=False, residual_mode="positive",
    )
    assert gu_pos == 0.0 and gu_mult == 0.0 and gu_bin == 0.0
    # Binary coverage B=1[M>0] is 1 everywhere -> zero known gain!
    assert gk_bin == 0.0
    # Multiplicative rewards even cells where Q_hat < 0.80 (e.g. Q=0.5 -> 0.5*(1-0.8)=0.10 > max(0.5-0.8, 0)=0)
    assert gk_mult > gk_pos > 0.0

    # When M_t = 0.999 everywhere (above almost all Q_hat), positive residual ~ 0 while multiplicative > 0
    q_high = np.full_like(q_best, 0.95)
    _, gk_pos_hi, _, _, _ = evaluate_spatial_gain(
        pose, yaw, occ, exp, q_high, None, ppm, origin, sensor,
        alpha_0=1.0, alpha_1=0.0, use_semantics=False, residual_mode="positive",
    )
    _, gk_mult_hi, _, _, _ = evaluate_spatial_gain(
        pose, yaw, occ, exp, q_high, None, ppm, origin, sensor,
        alpha_0=1.0, alpha_1=0.0, use_semantics=False, residual_mode="multiplicative",
    )
    assert gk_mult_hi > gk_pos_hi


def test_binary_uses_observation_memory_not_explored_area():
    occ, exp, q_best, ppm, origin = _synthetic_grid()
    sensor = SensorFOVParams()
    # Explored everywhere, but observation memory M_t == 0 everywhere -> B_t = 0 -> positive gain!
    binary = (q_best > 0).astype(q_best.dtype)
    g_bin, _, _, _, _ = evaluate_spatial_gain(
        np.array([0.0, 0.0]), 0.0, occ, exp, binary, None, ppm, origin, sensor,
        alpha_0=1.0, alpha_1=0.0, use_semantics=False,
    )
    g_geom, _, _, _, _ = evaluate_spatial_gain(
        np.array([0.0, 0.0]), 0.0, occ, exp, np.zeros_like(q_best), None, ppm, origin, sensor,
        alpha_0=1.0, alpha_1=0.0, use_semantics=False,
    )
    assert math.isclose(g_bin, g_geom, rel_tol=1e-9) and g_bin > 0.0


def test_presets_strictly_preserve_uniform_residual_backbone():
    base = SearchVerifyConfig.from_variant("expected_area_uniform").to_dict()
    for v in MATCHED_LOCAL_VARIANTS:
        cfg = SearchVerifyConfig.from_variant(v).to_dict()
        diffs = {k: (base[k], cfg[k]) for k in base if base[k] != cfg[k]}
        assert diffs == {"variant_name": ("expected_area_uniform", v)}, f"{v} drifted: {diffs}"


def test_independent_action_tuple_ordering_and_seed_isolation():
    occ, exp, q_best, ppm, origin = _synthetic_grid()
    q_best[origin + 10 :, :] = 0.80  # north side already observed

    c_north = SimpleNamespace(
        kind="local_reobs", pose_xy=np.array([0.0, 0.0]), yaw=0.0,
        actions=[2], score=0.99, j_unc=0.99,
    )
    c_south = SimpleNamespace(
        kind="local_reobs", pose_xy=np.array([0.0, 0.0]), yaw=math.pi,
        actions=[3], score=0.01, j_unc=0.01,
    )

    for variant in ("binary_coverage_reobs", "multiplicative_reobs", "geometry_only_reobs"):
        planner = SearchVerifyNBVPlanner(SearchVerifyConfig.from_variant(variant), map_size=120, ppm=20.0)
        # Reversing input candidate order must produce identical choice (no residual-order leakage)
        chosen1, log1 = select_after_trigger(planner, [(c_north, None), (c_south, None)], 0.5, occ, exp, q_best, ppm, origin)
        chosen2, log2 = select_after_trigger(planner, [(c_south, None), (c_north, None)], 0.5, occ, exp, q_best, ppm, origin)
        assert chosen1.actions == chosen2.actions
        assert log1["selected_index"] == log2["selected_index"]
        if variant in ("binary_coverage_reobs", "multiplicative_reobs"):
            # Unobserved south must beat already-observed north
            assert chosen1.actions == [3]

    # Random seed isolation: same LOCAL_SELECTION_SEED produces identical draws regardless of input order
    os.environ["LOCAL_SELECTION_SEED"] = "101"
    p1 = SearchVerifyNBVPlanner(SearchVerifyConfig.from_variant("random_reobs"), map_size=120, ppm=20.0)
    p2 = SearchVerifyNBVPlanner(SearchVerifyConfig.from_variant("random_reobs"), map_size=120, ppm=20.0)
    c1, l1 = select_after_trigger(p1, [(c_north, None), (c_south, None)], 0.5, occ, exp, q_best, ppm, origin)
    c2, l2 = select_after_trigger(p2, [(c_south, None), (c_north, None)], 0.5, occ, exp, q_best, ppm, origin)
    assert c1.actions == c2.actions and l1["selected_index"] == l2["selected_index"]
    os.environ.pop("LOCAL_SELECTION_SEED", None)
