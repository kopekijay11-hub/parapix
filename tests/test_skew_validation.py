"""WO-021 skewed-null generator unit tests.

Moments vs algebra on large seeded draws; mirror exactness. Deterministic,
offline, no network. The full run_skew_validation bound run is manual
(operator-gated via --pilot then full); it is NOT exercised here so the suite
stays fast and the tree stays clean.
"""

import math

import numpy as np

from parapix.selfvalidate import (
    WO021_ALPHA, WO021_COUNTS, WO021_CI_MU, WO021_GAMMA1, WO021_N_OBS,
    WO021_PILOT_N, WO021_SIGMA, _lognormal_s_for_skew, skew_lognormal,
)


def test_lognormal_skew_inversion_recovers_gamma1():
    """_lognormal_s_for_skew inverts (exp(s^2)+2)*sqrt(exp(s^2)-1) = gamma1."""
    s = _lognormal_s_for_skew(WO021_GAMMA1)
    u = math.exp(s * s)
    gamma_back = (u + 2.0) * math.sqrt(u - 1.0)
    assert abs(gamma_back - WO021_GAMMA1) < 1e-9
    # Mirror: negative gamma1 uses the same |s|.
    s_neg = _lognormal_s_for_skew(-WO021_GAMMA1)
    assert abs(s_neg - s) < 1e-12


def test_skew_lognormal_zero_mean_and_sigma_exact():
    """Standardized lognormal: E[X] = 0 and SD[X] = sigma exactly (up to fp)."""
    n = 200_000
    seed = 20261216
    sigma = 0.01
    for sign in (+1.0, -1.0):
        x = skew_lognormal(n, seed, sigma, sign * WO021_GAMMA1)
        assert abs(float(x.mean())) < 1e-4, float(x.mean())
        assert abs(float(x.std(ddof=1)) - sigma) < 5e-4, float(x.std(ddof=1))


def test_skew_lognormal_skewness_and_kurtosis_match_algebra():
    """Large-draw sample skew/kurtosis match the standardized lognormal algebra."""
    n = 400_000
    seed = 7
    sigma = 0.01
    s = _lognormal_s_for_skew(WO021_GAMMA1)
    u = math.exp(s * s)
    # Population skew of lognormal(0, s): (exp(s^2)+2)*sqrt(exp(s^2)-1)
    gamma_pop = (u + 2.0) * math.sqrt(u - 1.0)
    # Population excess kurtosis: exp(4s^2)+2exp(3s^2)+3exp(2s^2)-6; raw = +3
    gamma2_pop = (math.exp(4 * s * s) + 2.0 * math.exp(3 * s * s)
                  + 3.0 * math.exp(2 * s * s) - 6.0)
    raw_kurt_pop = 3.0 + gamma2_pop

    from scipy.stats import kurtosis, skew as _skew

    x = skew_lognormal(n, seed, sigma, +WO021_GAMMA1)
    g3 = float(_skew(x, bias=False))
    g4 = float(kurtosis(x, fisher=False, bias=False))
    # MCSE of skew ~ sqrt(6/n) = 0.0039; of kurtosis ~ sqrt(24/n) = 0.0077.
    assert abs(g3 - gamma_pop) < 0.04, g3
    assert abs(g4 - raw_kurt_pop) < 0.08, g4
    assert 4.7 < raw_kurt_pop < 5.0, raw_kurt_pop  # ~4.85, milder than WO-015 t5's 9


def test_skew_lognormal_neg_is_exact_mirror():
    """For the same seed, gamma1=-1 is the exact pointwise mirror of gamma1=+1:
    x_neg == -x_pos, so skew flips sign, kurtosis/mean/sd unchanged."""
    n = 50_000
    seed = 12345
    sigma = 0.01
    x_pos = skew_lognormal(n, seed, sigma, +WO021_GAMMA1)
    x_neg = skew_lognormal(n, seed, sigma, -WO021_GAMMA1)
    assert np.array_equal(x_neg, -x_pos)
    from scipy.stats import kurtosis, skew as _skew
    assert abs(float(_skew(x_neg)) + float(_skew(x_pos))) < 1e-12
    assert abs(float(kurtosis(x_neg, fisher=False, bias=False))
               - float(kurtosis(x_pos, fisher=False, bias=False))) < 1e-12
    assert abs(float(x_neg.mean()) + float(x_pos.mean())) < 1e-12
    assert abs(float(x_neg.std(ddof=1)) - float(x_pos.std(ddof=1))) < 1e-12


def test_skew_lognormal_different_seeds_independent():
    """Two seeds give different draws (no degenerate constant output)."""
    n = 1_000
    a = skew_lognormal(n, 1, 0.01, +WO021_GAMMA1)
    b = skew_lognormal(n, 2, 0.01, +WO021_GAMMA1)
    assert not np.array_equal(a, b)
    assert float(a.std(ddof=1)) > 0
    assert float(b.std(ddof=1)) > 0


def test_wo021_constants_sane():
    """Registered design constants are internally consistent."""
    assert WO021_GAMMA1 == 1.0
    assert WO021_N_OBS == 1000
    assert WO021_SIGMA == 0.01
    assert WO021_CI_MU / WO021_SIGMA == 0.2  # planted edge -> true SR 0.2
    assert WO021_COUNTS["permutation"] == 4000
    assert WO021_COUNTS["dsr"] == 20000
    assert WO021_COUNTS["sharpe_ci"] == 2000
    assert WO021_PILOT_N == 20
    assert abs(WO021_GAMMA1 / math.sqrt(WO021_N_OBS) - 0.0316) < 0.001  # distortion scale
