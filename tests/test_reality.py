"""Tests for White (2000) Reality Check and Hansen (2005) SPA (WO-037)."""

import numpy as np
import pytest

from parapix import RealityCheckResult, reality_check


def test_null_case_all_noise_p_not_small():
    rng = np.random.default_rng(20261230)
    candidates = rng.normal(0.0, 0.01, size=(250, 10))
    res = reality_check(candidates, n_boot=999, seed=12345)
    assert isinstance(res, RealityCheckResult)
    assert res.n_obs == 250
    assert res.n_candidates == 10
    assert res.rc_p > 0.10
    assert res.spa_p > 0.10


def test_planted_winner_p_small():
    rng = np.random.default_rng(42)
    candidates = rng.normal(0.0, 0.01, size=(250, 10))
    candidates[:, 3] = rng.normal(0.004, 0.01, size=250)
    res = reality_check(candidates, n_boot=999, seed=99)
    assert res.best_index == 3
    assert res.rc_p < 0.05
    assert res.spa_p < 0.05


def test_spa_le_rc_ordering_on_same_data():
    rng = np.random.default_rng(777)
    # Mix of poor models (negative mean) and noise/mild positive models:
    # Hansen SPA consistent centering drops deeply negative models from the null,
    # yielding spa_p <= rc_p on the same data.
    candidates = rng.normal(0.0, 0.01, size=(300, 15))
    candidates[:, :8] -= 0.005
    candidates[:, 8] += 0.0012
    res = reality_check(candidates, n_boot=999, seed=2026)
    assert res.spa_p <= res.rc_p


def test_determinism_same_seed():
    rng = np.random.default_rng(11)
    candidates = rng.normal(0.0, 0.01, size=(120, 5))
    r1 = reality_check(candidates, n_boot=499, seed=555)
    r2 = reality_check(candidates, n_boot=499, seed=555)
    assert r1 == r2


def test_benchmark_series_subtracted():
    rng = np.random.default_rng(19)
    bench = rng.normal(0.005, 0.01, size=200)
    # Candidates match benchmark + zero-mean noise -> no excess edge vs benchmark
    candidates = bench[:, np.newaxis] + rng.normal(0.0, 0.005, size=(200, 4))
    res_vs_bench = reality_check(candidates, benchmark=bench, n_boot=499, seed=7)
    res_vs_zero = reality_check(candidates, benchmark=None, n_boot=499, seed=7)
    assert res_vs_bench.spa_p > 0.10
    assert res_vs_zero.spa_p < 0.05


def test_all_negative_candidates_spa_p_is_one():
    rng = np.random.default_rng(5)
    candidates = rng.normal(-0.01, 0.005, size=(100, 5))
    res = reality_check(candidates, n_boot=299, seed=1)
    assert res.spa_stat == 0.0
    assert res.spa_p == 1.0


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"candidates": np.zeros((2, 3, 4))},
        {"candidates": np.zeros((9, 3))},
        {"candidates": np.zeros((20, 0))},
        {"candidates": np.array([[0.0, np.nan]] * 20)},
        {"candidates": np.array([[0.0, np.inf]] * 20)},
        {"candidates": np.zeros((20, 2)), "benchmark": np.zeros(19)},
        {"candidates": np.zeros((20, 2)), "benchmark": np.zeros((20, 1))},
        {"candidates": np.zeros((20, 2)), "benchmark": np.array([np.nan] * 20)},
        {"candidates": np.zeros((20, 2)), "n_boot": 0},
        {"candidates": np.zeros((20, 2)), "n_boot": True},
        {"candidates": np.zeros((20, 2)), "seed": False},
        {"candidates": np.zeros((20, 2)), "block_length": 0.5},
        {"candidates": np.zeros((20, 2)), "block_length": 25.0},
    ],
)
def test_validation_errors(bad_kwargs):
    with pytest.raises(ValueError):
        reality_check(**bad_kwargs)
