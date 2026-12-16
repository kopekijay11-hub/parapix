"""WO-016: MDE stamping, UNDERPOWERED state (D4 sign guard), Ljung-Box warning."""

import dataclasses
import json
import math

import numpy as np
import pytest

from parapix.evaluate import (
    Results,
    _autocorrelation_warning,
    _ljung_box,
    _mde_sharpe,
    evaluate_mean,
    evaluate_sharpe,
)
from parapix.plain import PLAIN_VERDICT_VERSION, VerdictState, plain_verdict, render
from parapix.prereg import PreReg, content_hash
from parapix.sim import ar1, iid_noise, vol_cluster

Z95 = 1.6448536269514722
Z80 = 0.8416212335729143
Z9875 = 2.241402727604947  # norm.ppf(1 - 0.05/4)


def base_prereg(**kw):
    base = dict(
        run_id="r",
        created_utc="2026-01-01T00:00:00+00:00",
        hypothesis="h",
        metric="mean",
        minimum_effect=0.1,
        alpha=0.05,
        n_candidates_tried=1,
        n_trials=1,
        seeds={"data": 1, "permutation": 2, "split": 3},
        split_scheme="s",
        bars={"ci_level": 0.95},
        code_version={"git_sha": "abc", "dirty": False},
    )
    base.update(kw)
    return PreReg(**base)


def make_results(prereg=None, **kw):
    if prereg is None:
        prereg = base_prereg()
    base = dict(
        estimate=0.2, ci_low=0.11, ci_high=0.3, ci_level=0.95, n_obs=1000,
        corrected_p=0.5, p_method="signflip_permutation_bonferroni",
        prereg_hash=content_hash(prereg),
    )
    base.update(kw)
    return Results(**base)


# ------------------------- MDE arithmetic -------------------------

def test_mde_mean_hand_computed():
    p = base_prereg()
    x = np.random.default_rng(3).normal(0.001, 0.01, size=200)
    res = evaluate_mean(x, p, n_perm=999, n_boot=99)
    expected = (Z95 + Z80) * float(np.std(x, ddof=1)) / math.sqrt(200)
    assert res.mde == pytest.approx(expected, rel=1e-12)


def test_mde_mean_prices_alpha_over_n():
    x = np.random.default_rng(3).normal(0.001, 0.01, size=200)
    res1 = evaluate_mean(x, base_prereg(n_candidates_tried=1), n_perm=999, n_boot=99)
    res4 = evaluate_mean(x, base_prereg(n_candidates_tried=4), n_perm=3999, n_boot=99)
    sd = float(np.std(x, ddof=1))
    assert res4.mde == pytest.approx((Z9875 + Z80) * sd / math.sqrt(200), rel=1e-12)
    assert res4.mde > res1.mde


def test_mde_sharpe_hand_computed_net_scale():
    p = base_prereg(metric="sharpe", minimum_effect=0.0)
    x = np.random.default_rng(3).normal(0.001, 0.01, size=200)
    res = evaluate_sharpe(x, p, n_boot=99)
    den_sq = 1.0 - res.skew * res.sr_raw + ((res.kurtosis - 1.0) / 4.0) * res.sr_raw ** 2
    expected = (Z95 + Z80) * math.sqrt(den_sq / 199)
    assert res.mde == pytest.approx(expected, rel=1e-12)
    # Net scale: SR0 (=0 at N=1 here) is not added.
    assert res.sr0 == 0.0


def test_mde_sharpe_wald_guard_returns_none():
    # den_sq = 1 - 10*2 + 0.5*4 = -17 <= 0 -> None (same guard as dsr/psr)
    assert _mde_sharpe(2.0, 10.0, 3.0, 100, 0.05) is None
    assert _mde_sharpe(float("nan"), 0.0, 3.0, 100, 0.05) is None


def test_results_mde_defaults_none_for_hand_built():
    assert make_results().mde is None


# ------------------------- UNDERPOWERED precedence -------------------------

def test_underpowered_fires_on_nonrejection():
    p = base_prereg(minimum_effect=0.1)
    res = make_results(prereg=p, corrected_p=0.5, mde=0.2, n_obs=1000)
    assert plain_verdict(p, res) is VerdictState.UNDERPOWERED
    md = render(p, res)
    assert "Verdict: UNDERPOWERED" in md
    assert "- mde: 0.2" in md
    assert "uninformative about effects of that size" in md


def test_underpowered_mde_still_renders_when_min_effect_zero():
    # D4 ruling: sign guard -> NO_EVIDENCE, figure still rendered.
    p = base_prereg(minimum_effect=0.0)
    res = make_results(prereg=p, corrected_p=0.5, mde=0.2, n_obs=1000)
    assert plain_verdict(p, res) is VerdictState.NO_EVIDENCE
    assert "- mde: 0.2" in render(p, res)


def test_underpowered_negative_min_effect_no_evidence():
    p = base_prereg(minimum_effect=-0.1)
    res = make_results(prereg=p, corrected_p=0.5, mde=0.2, n_obs=1000)
    assert plain_verdict(p, res) is VerdictState.NO_EVIDENCE


def test_underpowered_strict_greater_than():
    p = base_prereg(minimum_effect=0.1)
    res = make_results(prereg=p, corrected_p=0.5, mde=0.1, n_obs=1000)
    assert plain_verdict(p, res) is VerdictState.NO_EVIDENCE


def test_underpowered_mde_below_min_effect_no_evidence():
    p = base_prereg(minimum_effect=0.1)
    res = make_results(prereg=p, corrected_p=0.5, mde=0.05, n_obs=1000)
    assert plain_verdict(p, res) is VerdictState.NO_EVIDENCE


def test_underpowered_mde_none_no_evidence():
    p = base_prereg(minimum_effect=0.1)
    res = make_results(prereg=p, corrected_p=0.5, mde=None, n_obs=1000)
    assert plain_verdict(p, res) is VerdictState.NO_EVIDENCE


def test_insufficient_data_overrides_underpowered():
    p = base_prereg(minimum_effect=0.1)
    thin = make_results(prereg=p, corrected_p=0.5, mde=0.2, n_obs=20)
    assert plain_verdict(p, thin) is VerdictState.INSUFFICIENT_DATA
    sample_v = make_results(
        prereg=p, corrected_p=0.5, mde=0.2, n_obs=1000,
        warnings=("small-N sample-V: PASS conservative",),
    )
    assert plain_verdict(p, sample_v) is VerdictState.INSUFFICIENT_DATA


def test_strong_promising_never_demoted_by_mde():
    p = base_prereg(minimum_effect=0.1, search_space="declared")
    strong = make_results(prereg=p, corrected_p=0.005, mde=99.0, n_obs=1000)
    assert plain_verdict(p, strong) is VerdictState.STRONG
    promising = make_results(prereg=p, corrected_p=0.03, mde=99.0, n_obs=1000)
    assert plain_verdict(p, promising) is VerdictState.PROMISING


def test_underpowered_missing_corrected_p():
    p = base_prereg(minimum_effect=0.1)
    res = make_results(prereg=p, corrected_p=None, mde=0.2, n_obs=1000)
    assert plain_verdict(p, res) is VerdictState.UNDERPOWERED


def test_plain_version_bumped():
    assert PLAIN_VERDICT_VERSION == "1.2.0"


# ------------------------- byte identity -------------------------

def test_byte_identity_results_with_mde_across_plain():
    p = base_prereg(minimum_effect=0.0)
    x = np.random.default_rng(3).normal(0.001, 0.01, size=200)
    res = evaluate_mean(x, p, n_perm=999, n_boot=99)
    before = json.dumps(dataclasses.asdict(res), sort_keys=True, default=str)
    _ = plain_verdict(p, res)
    _ = render(p, res)
    after = json.dumps(dataclasses.asdict(res), sort_keys=True, default=str)
    assert before == after


# ------------------------- Ljung-Box warning -------------------------

def test_ljung_box_ar1_fires_both_evaluators():
    p = base_prereg(minimum_effect=0.0)
    x = ar1(1000, 7, 0.01, 0.3)
    q, pv, m = _ljung_box(x)
    assert m == 10 and pv < 0.01
    res_mean = evaluate_mean(x, p, n_perm=999, n_boot=99)
    assert any(w.startswith("autocorrelation warning") for w in res_mean.warnings)
    assert any("permutation FPR 0.111" in w for w in res_mean.warnings)
    assert any("0.8915" in w for w in res_mean.warnings)
    res_sh = evaluate_sharpe(x, base_prereg(metric="sharpe", minimum_effect=0.0), n_boot=99)
    assert any(w.startswith("autocorrelation warning") for w in res_sh.warnings)


def test_ljung_box_iid_seeded_does_not_fire():
    x = iid_noise(1000, 7, 0.01)
    _, pv, _ = _ljung_box(x)
    assert pv >= 0.01
    assert _autocorrelation_warning(x) == ()


def test_ljung_box_iid_rate_band():
    fires = 0
    n_series = 2000
    for s in range(n_series):
        x = np.random.default_rng(100000 + s).normal(0.0, 0.01, size=1000)
        if _ljung_box(x)[1] < 0.01:
            fires += 1
    rate = fires / n_series
    assert 0.002 <= rate <= 0.025, rate


def test_ljung_box_vol_cluster_seeded_nonfiring():
    # Registered typical case (seed 7): returns uncorrelated in levels.
    x = vol_cluster(1000, 7, 0.01)
    _, pv, _ = _ljung_box(x)
    assert pv >= 0.01
    assert _autocorrelation_warning(x) == ()


def test_ljung_box_small_n_uses_m5():
    x = iid_noise(15, 7, 0.01)
    _, _, m = _ljung_box(x)
    assert m == 5


def test_power_grid_registered_predictions_embedded():
    from parapix.selfvalidate import (
        WO016_BANDS, WO016_N_OBS_GRID, WO016_N_SERIES, WO016_PATHS,
        WO016_REGISTERED_PREDICTIONS, _wo016_true_mu,
    )

    assert WO016_N_SERIES == 2000
    assert len(WO016_REGISTERED_PREDICTIONS) == 24
    assert len(WO016_BANDS) == 8
    for path in WO016_PATHS:
        for n in WO016_N_OBS_GRID:
            assert (path, n) in WO016_BANDS
    # Population MDE values match the Phase A table (k=1).
    assert _wo016_true_mu("permutation_mean", 1000, 1.0) == pytest.approx(0.000786292, rel=1e-6)
    assert _wo016_true_mu("dsr_sharpe", 1000, 1.0) / 0.01 == pytest.approx(0.0788, rel=1e-3)
    assert _wo016_true_mu("dsr_sharpe", 100, 1.0) / 0.01 == pytest.approx(0.2539, rel=1e-3)


def test_autocorr_warning_non_gating_passthrough():
    from parapix.verdict import verdict

    p = base_prereg(minimum_effect=0.0)
    x = ar1(1000, 7, 0.01, 0.3)
    res = evaluate_mean(x, p, n_perm=999, n_boot=99)
    v = verdict(p, res)
    assert v["verdict"] in ("PASS", "FAIL")
    assert any(w.startswith("autocorrelation warning") for w in v["warnings"])
    # Plain layer does not key off the warning: state follows corrected_p bands.
    assert plain_verdict(p, res) is not VerdictState.INSUFFICIENT_DATA or res.n_obs < 30
