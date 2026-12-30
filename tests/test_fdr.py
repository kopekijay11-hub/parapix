"""Tests for ``parapix.fdr.bh_qvalues`` (Benjamini & Hochberg 1995)."""

import math
import pytest
from scipy.stats import false_discovery_control

from parapix.fdr import bh_qvalues


def test_bh_textbook_example_and_ties():
    # Classic 5-test step-up example where step-up monotonicity binds on ranks 1..3
    pvals = [0.025, 0.005, 0.060, 0.009, 0.011]
    expected = [
        0.03125,               # 0.025 -> rank 4: 5/4 * 0.025 = 0.03125
        0.011 * 5 / 3,         # 0.005 -> rank 1: capped by rank 3 = 0.018333...
        0.060,                 # 0.060 -> rank 5: 5/5 * 0.060 = 0.060
        0.011 * 5 / 3,         # 0.009 -> rank 2: capped by rank 3 = 0.018333...
        0.011 * 5 / 3,         # 0.011 -> rank 3: 5/3 * 0.011 = 0.018333...
    ]
    got = bh_qvalues(pvals)
    for g, e in zip(got, expected):
        assert math.isclose(g, e, rel_tol=1e-12, abs_tol=1e-15)

    # Cross-check against scipy's reference implementation
    ref = list(false_discovery_control(pvals, method="bh"))
    for g, r in zip(got, ref):
        assert math.isclose(g, r, rel_tol=1e-12, abs_tol=1e-15)


def test_bh_ties_receive_identical_qvalues():
    pvals = [0.05, 0.01, 0.01, 0.20, 0.01]
    got = bh_qvalues(pvals)
    # All three 0.01 entries (ranks 1, 2, 3) get (5/3)*0.01 = 0.016666...
    assert got[1] == got[2] == got[4]
    assert math.isclose(got[1], 0.05 / 3.0, rel_tol=1e-12)
    ref = list(false_discovery_control(pvals, method="bh"))
    for g, r in zip(got, ref):
        assert math.isclose(g, r, rel_tol=1e-12)


def test_bh_monotonicity_and_bounds():
    pvals = [0.42, 0.001, 0.15, 0.03, 0.99, 0.004, 0.03, 0.50]
    got = bh_qvalues(pvals)
    paired = sorted(zip(pvals, got))
    for i in range(len(paired) - 1):
        assert paired[i][1] <= paired[i + 1][1]
    for p, q in paired:
        assert p <= q + 1e-15
        assert 0.0 <= q <= 1.0


def test_bh_edges_empty_single_all_null_all_signal():
    assert bh_qvalues([]) == []
    assert bh_qvalues([0.037]) == [0.037]

    # All-null (large p-values)
    all_null = [0.5, 0.7, 0.8, 0.9, 0.95]
    got_null = bh_qvalues(all_null)
    assert all(q >= 0.5 for q in got_null)
    assert got_null[-1] == 0.95

    # All-signal (zeros and tiny p-values)
    assert bh_qvalues([0.0, 0.0, 0.0]) == [0.0, 0.0, 0.0]
    all_sig = [0.0001, 0.0002, 0.0003, 0.0004]
    got_sig = bh_qvalues(all_sig)
    assert all(q <= 0.0004 for q in got_sig)


@pytest.mark.parametrize(
    "bad",
    [
        [-0.01],
        [1.0001],
        [float("nan")],
        [float("inf")],
        [float("-inf")],
        [0.1, float("nan")],
        [True],
        [False],
        ["not-a-number"],
    ],
)
def test_bh_rejects_invalid_inputs(bad):
    with pytest.raises(ValueError):
        bh_qvalues(bad)
