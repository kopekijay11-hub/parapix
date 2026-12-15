"""WO-014: input contract for evaluate_mean / evaluate_sharpe.

Invalid returns raise ValueError before any statistic is computed;
mostly-flat (zero-heavy) valid series warn in Results.warnings without
gating the verdict.
"""

import math

import numpy as np
import pytest

from parapix.dsr import dsr, sharpe_stats
from parapix.evaluate import MIN_N_OBS, ZERO_FRACTION_WARN, evaluate_mean, evaluate_sharpe
from parapix.prereg import PreReg, content_hash, data_fingerprint
from parapix.verdict import verdict


def _prereg(metric="mean", n_trials=1):
    return PreReg(
        run_id="r",
        created_utc="2026-01-01T00:00:00Z",
        hypothesis="h",
        metric=metric,
        minimum_effect=0.0,
        alpha=0.05,
        n_candidates_tried=1,
        n_trials=n_trials,
        seeds={"data": 1, "permutation": 2, "split": 3},
        split_scheme="x",
        bars={"ci_level": 0.95},
        code_version={"git_sha": "a", "dirty": False},
    )


def _valid(n=100, seed=0):
    return np.random.default_rng(seed).normal(0.001, 0.01, size=n)


def _run(kind, returns, prereg=None, **kw):
    if kind == "mean":
        p = prereg if prereg is not None else _prereg(metric="mean")
        return evaluate_mean(returns, p, n_perm=999, n_boot=99)
    p = prereg if prereg is not None else _prereg(metric="sharpe")
    return evaluate_sharpe(returns, p, n_boot=99, **kw)


KINDS = ["mean", "sharpe"]


def _with_zero_fraction(zero_count, n=100):
    x = _valid(n, seed=1)
    x[:zero_count] = 0.0
    return x


# ------------------------- raising contract (both evaluators) -----------


def test_constants_landed():
    assert MIN_N_OBS == 10
    assert ZERO_FRACTION_WARN == 0.5


@pytest.mark.parametrize("kind", KINDS)
def test_nan_raises_naming_count(kind):
    x = _valid()
    x[0] = np.nan
    x[5] = np.nan
    with pytest.raises(ValueError) as exc:
        _run(kind, x)
    assert "2 NaN" in str(exc.value)


@pytest.mark.parametrize("kind", KINDS)
def test_pos_inf_raises(kind):
    x = _valid()
    x[3] = np.inf
    with pytest.raises(ValueError) as exc:
        _run(kind, x)
    assert "inf" in str(exc.value)
    assert "1 +inf" in str(exc.value)


@pytest.mark.parametrize("kind", KINDS)
def test_neg_inf_raises(kind):
    x = _valid()
    x[3] = -np.inf
    x[4] = -np.inf
    with pytest.raises(ValueError) as exc:
        _run(kind, x)
    assert "inf" in str(exc.value)
    assert "2 -inf" in str(exc.value)


@pytest.mark.parametrize("kind", KINDS)
def test_empty_raises(kind):
    with pytest.raises(ValueError, match="non-empty"):
        _run(kind, [])


@pytest.mark.parametrize("kind", KINDS)
def test_two_dimensional_raises(kind):
    x = _valid(100).reshape(20, 5)
    with pytest.raises(ValueError, match="1-D"):
        _run(kind, x)


@pytest.mark.parametrize("kind", KINDS)
def test_scalar_raises(kind):
    with pytest.raises(ValueError, match="1-D"):
        _run(kind, 0.01)


@pytest.mark.parametrize("kind", KINDS)
def test_non_numeric_raises(kind):
    with pytest.raises(ValueError, match="convertible to a numeric array"):
        _run(kind, ["a"] * 20)


@pytest.mark.parametrize("kind", KINDS)
def test_n_obs_9_raises(kind):
    x = np.linspace(0.001, 0.01, 9)
    with pytest.raises(ValueError) as exc:
        _run(kind, x)
    msg = str(exc.value)
    assert "n_obs=9" in msg
    assert "MIN_N_OBS=10" in msg


@pytest.mark.parametrize("kind", KINDS)
def test_n_obs_10_passes_validation(kind):
    x = np.linspace(0.001, 0.01, 10)
    res = _run(kind, x)
    assert res.n_obs == 10


@pytest.mark.parametrize("kind", KINDS)
def test_constant_nonzero_raises(kind):
    with pytest.raises(ValueError, match="constant"):
        _run(kind, np.full(100, 0.01))


@pytest.mark.parametrize("kind", KINDS)
def test_all_zeros_raises(kind):
    with pytest.raises(ValueError, match="constant"):
        _run(kind, np.zeros(100))


# ------------------------- zero-fraction warning (non-gating) -----------


@pytest.mark.parametrize("kind", KINDS)
def test_zero_fraction_warning_at_exactly_half(kind):
    res = _run(kind, _with_zero_fraction(50))
    assert any(
        "zero fraction 0.50 >= 0.50" in w for w in res.warnings
    ), res.warnings
    assert any("mostly flat" in w for w in res.warnings)


@pytest.mark.parametrize("kind", KINDS)
def test_zero_fraction_no_warning_at_049(kind):
    res = _run(kind, _with_zero_fraction(49))
    assert not any("zero fraction" in w for w in res.warnings), res.warnings


@pytest.mark.parametrize("kind", KINDS)
def test_zero_warning_non_gating_verdict_still_computes(kind):
    p = _prereg(metric="mean" if kind == "mean" else "sharpe")
    res = _run(kind, _with_zero_fraction(50), prereg=p)
    assert any("zero fraction" in w for w in res.warnings)
    v = verdict(p, res)
    assert v["verdict"] in ("PASS", "FAIL")
    assert any("zero fraction" in w for w in v["warnings"])


def test_both_zero_and_sample_v_warnings_appear():
    p = _prereg(metric="sharpe", n_trials=5)
    x = _with_zero_fraction(50)
    res = evaluate_sharpe(
        x, p, trial_sharpes=[0.01, 0.02, -0.01, 0.0, 0.015], n_boot=99
    )
    assert any("zero fraction" in w for w in res.warnings)
    assert any(w.startswith("small-N sample-V") for w in res.warnings)


# ------------------------- normal series unaffected ---------------------


def test_normal_series_mean_unaffected():
    p = _prereg(metric="mean")
    x = _valid(200, seed=7)
    res = evaluate_mean(x, p, n_perm=999, n_boot=99)
    assert res.warnings == ()
    assert res.estimate == pytest.approx(float(np.mean(x)), rel=1e-12)
    assert res.n_obs == 200
    assert res.p_method == "signflip_permutation_bonferroni"
    assert res.ci_level == 0.95
    assert res.prereg_hash == content_hash(p)
    assert res.data_fingerprint == data_fingerprint(x)
    assert res.corrected_p == pytest.approx(min(1.0, res.p_raw), rel=1e-12)


def test_normal_series_sharpe_unaffected():
    p = _prereg(metric="sharpe", n_trials=1)
    x = _valid(200, seed=7)
    res = evaluate_sharpe(x, p, n_boot=99)
    assert res.warnings == ()
    stats = sharpe_stats(x)
    assert res.sr_raw == pytest.approx(stats["sr"], rel=1e-12)
    assert res.skew == pytest.approx(stats["skew"], rel=1e-12)
    assert res.kurtosis == pytest.approx(stats["kurtosis"], rel=1e-12)
    assert res.sr0 == 0.0
    assert res.trial_sr_rule == "null_theoretical"
    assert res.trial_sr_std == pytest.approx(math.sqrt(1.0 / 199), rel=1e-12)
    expected_dsr = dsr(stats["sr"], 200, stats["skew"], stats["kurtosis"], 1, res.trial_sr_std)
    assert res.dsr == pytest.approx(expected_dsr, rel=1e-12)
    assert res.corrected_p == pytest.approx(1.0 - expected_dsr, rel=1e-12)
    assert res.estimate == pytest.approx(stats["sr"], rel=1e-12)
    assert res.n_obs == 200
    assert res.p_method == "deflated_sharpe"
    assert res.prereg_hash == content_hash(p)
    assert res.data_fingerprint == data_fingerprint(x)
