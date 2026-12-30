"""WO-036 widening II generator and runner unit tests.

Moments, autocorrelation, exact marginal skew preservation, and DSR direct
equivalence. Deterministic, offline, no network.
"""

import math

import numpy as np

from parapix.evaluate import evaluate_sharpe
from parapix.selfvalidate import (
    WO036_ALPHA,
    WO036_CASES,
    WO036_CI_MU,
    WO036_COUNTS,
    WO036_MASTER,
    WO036_PATHS,
    WO036_PILOT_N,
    WO036_REGISTERED_PREDICTIONS,
    WO036_SIGMA,
    _wo036_dsr_direct,
    _wo036_generator,
    _wo036_prereg,
    _wo036_run_cell,
    regime_shift,
    skew_ar,
)


def test_regime_shift_zero_mean_sigma_and_kurtosis():
    """Unconditional mean=0, SD=sigma, zero lag-1 autocorr, raw kurtosis ~5.336."""
    n = 300_000
    x = regime_shift(n, seed=20261229, sigma=WO036_SIGMA)
    assert abs(float(x.mean())) < 1e-4
    assert abs(float(x.std(ddof=1)) - WO036_SIGMA) < 5e-4
    ac1 = float(np.corrcoef(x[:-1], x[1:])[0, 1])
    assert abs(ac1) < 0.02
    from scipy.stats import kurtosis, skew
    assert abs(float(skew(x, bias=False))) < 0.05
    raw_k = float(kurtosis(x, fisher=False, bias=False))
    expected_k = 3.0 * (0.5 * (0.005**4 + 0.02**4)) / ((0.5 * (0.005**2 + 0.02**2)) ** 2)
    assert abs(raw_k - expected_k) < 0.25


def test_skew_ar_preserves_marginal_skew_sd_and_phi():
    """Exact marginal skew=-1.0, SD=0.01, and AR(1) phi=0.3 are preserved."""
    n = 300_000
    x = skew_ar(n, seed=20261229, sigma=WO036_SIGMA)
    assert abs(float(x.mean())) < 2e-4
    assert abs(float(x.std(ddof=1)) - WO036_SIGMA) < 5e-4
    ac1 = float(np.corrcoef(x[:-1], x[1:])[0, 1])
    assert abs(ac1 - 0.3) < 0.02
    from scipy.stats import skew
    g1 = float(skew(x, bias=False))
    assert abs(g1 - (-1.0)) < 0.05


def test_wo036_registered_predictions_cover_all_9_cells():
    """All 9 cells have valid registered predictions matching Phase A."""
    assert len(WO036_REGISTERED_PREDICTIONS) == 9
    expected = {(a, n, p) for a, n in WO036_CASES for p in WO036_PATHS}
    got = {(p["arm"], p["n_obs"], p["path"]) for p in WO036_REGISTERED_PREDICTIONS}
    assert got == expected
    for pred in WO036_REGISTERED_PREDICTIONS:
        assert pred["label"] in ("INFORMED", "UNINFORMED")
        assert 0.0 < pred["band_low"] < pred["band_high"] <= 1.0
        if pred["point"] is not None:
            assert pred["band_low"] <= pred["point"] <= pred["band_high"]


def test_wo036_constants_sane():
    assert WO036_MASTER == 20261229
    assert WO036_ALPHA == 0.05
    assert WO036_SIGMA == 0.01
    assert WO036_CI_MU / WO036_SIGMA == 0.2
    assert WO036_COUNTS == {"permutation": 2000, "dsr": 20000, "sharpe_ci": 2000}
    assert WO036_PILOT_N == 20


def test_wo036_dsr_direct_matches_evaluate_sharpe_exactly():
    """DSR direct computation equals evaluate_sharpe(...).dsr float-for-float."""
    for arm, n_obs in WO036_CASES:
        for seed in (11, 222):
            r = _wo036_generator(arm, n_obs, seed, WO036_SIGMA)
            direct = _wo036_dsr_direct(r)
            via = evaluate_sharpe(r, _wo036_prereg("sharpe", 7),
                                  trial_sharpes=None, n_boot=9).dsr
            assert math.isnan(direct) == math.isnan(via)
            if not math.isnan(direct):
                assert direct == via


def test_wo036_run_cell_smoke():
    """Tiny-n smoke over all 3 paths."""
    for path in WO036_PATHS:
        cell = _wo036_run_cell("skew_ar", 250, path, 2, n_perm=49, n_boot=9)
        assert cell["n_series"] == 2
        assert cell["verdict"] in ("HIT", "MISS")
        assert cell["hits"] + cell["nan_count"] <= 2
