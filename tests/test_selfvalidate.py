import json
import math
import os
import subprocess

import numpy as np
import pytest

from parapix.selfvalidate import (
    binding_fields,
    enforce_clean_tree,
    git_info,
    runner_sha256,
    verify_binding,
)


def test_git_info_returns_head_and_dirty():
    sha, dirty, untracked = git_info()
    assert len(sha) == 40 or sha == "UNKNOWN"
    assert isinstance(dirty, bool)
    assert isinstance(untracked, list)


def test_runner_sha256_matches_committed_file():
    h = runner_sha256()
    assert len(h) == 64
    # Recompute independently
    import hashlib
    out = subprocess.run(
        ["git", "show", "HEAD:src/parapix/selfvalidate.py"],
        capture_output=True, text=True,
    ).stdout
    expected = hashlib.sha256(out.encode("utf-8")).hexdigest()
    assert h == expected


def test_binding_fields_present():
    fields = binding_fields()
    for key in ["git_sha", "dirty", "runner_sha256", "command_line",
                "python_version", "numpy_version", "scipy_version",
                "pip_freeze_hash", "PYTHONHASHSEED", "blas_threads"]:
        assert key in fields, key
    assert fields["dirty"] is False
    assert fields["git_sha"] != "UNKNOWN"


def test_verify_binding_passes_on_current_tree():
    # Build a synthetic artifact with the current tree's binding
    fields = binding_fields()
    artifact = {
        "git_sha": fields["git_sha"],
        "runner_sha256": fields["runner_sha256"],
    }
    ok, reason = verify_binding(artifact)
    assert ok is True, reason


def test_verify_binding_fails_on_tampered_runner_hash():
    fields = binding_fields()
    artifact = {
        "git_sha": fields["git_sha"],
        "runner_sha256": "0" * 64,  # tampered
    }
    ok, reason = verify_binding(artifact)
    assert ok is False
    assert "mismatch" in reason


def test_verify_binding_fails_on_unknown_sha():
    artifact = {"git_sha": "0" * 40, "runner_sha256": "0" * 64}
    ok, reason = verify_binding(artifact)
    assert ok is False


def test_enforce_clean_tree_passes_on_clean_tree():
    # Should not raise on a clean tree
    sha, dirty, untracked = enforce_clean_tree(allow_unbound=False)
    assert dirty is False
    assert untracked == []


def test_enforce_clean_tree_refuses_dirty_tree(tmp_path, monkeypatch):
    # Create a dirty file outside results/ and verify refusal
    dirty_file = os.path.join(tmp_path, "dirty_marker.txt")
    with open(dirty_file, "w") as f:
        f.write("dirty")

    # Monkeypatch git_info to simulate a dirty tree
    import parapix.selfvalidate as sv

    orig_git_info = sv.git_info
    sv.git_info = lambda repo=".": ("abc123" * 7, True, [])
    try:
        with pytest.raises(RuntimeError, match="Refusing to run"):
            sv.enforce_clean_tree(allow_unbound=False)
    finally:
        sv.git_info = orig_git_info


def test_enforce_clean_tree_allows_unbound(monkeypatch):
    import parapix.selfvalidate as sv

    orig_git_info = sv.git_info
    sv.git_info = lambda repo=".": ("abc123" * 7, True, ["junk.txt"])
    try:
        # Should not raise when allow_unbound=True
        sha, dirty, untracked = sv.enforce_clean_tree(allow_unbound=True)
        assert dirty is True
        assert untracked == ["junk.txt"]
    finally:
        sv.git_info = orig_git_info


def test_wo015_registered_predictions_cover_all_cells():
    from parapix.selfvalidate import (
        WO015_ARMS, WO015_PATHS, WO015_REGISTERED_PREDICTIONS,
    )
    assert len(WO015_REGISTERED_PREDICTIONS) == 9
    cells = {(p["arm"], p["path"]) for p in WO015_REGISTERED_PREDICTIONS}
    assert cells == {(a, p) for a in WO015_ARMS for p in WO015_PATHS}
    for pred in WO015_REGISTERED_PREDICTIONS:
        assert pred["label"] in ("INFORMED", "PARTIALLY INFORMED", "UNINFORMED")
        assert pred["band_low"] < pred["band_high"]
        assert 0.0 < pred["band_low"] and pred["band_high"] <= 1.0
        if pred["point"] is not None:
            assert pred["band_low"] <= pred["point"] <= pred["band_high"]


def test_wo015_counts_and_master():
    from parapix.selfvalidate import WO015_COUNTS, WO015_MASTER, WO015_PILOT_N
    assert WO015_COUNTS == {"permutation": 2000, "dsr": 20000, "sharpe_ci": 2000}
    assert WO015_MASTER == 20261215
    assert WO015_PILOT_N == 20


def test_wo015_generator_dispatch():
    from parapix.selfvalidate import _wo015_generator
    for arm in ("t4", "t5", "vol_cluster"):
        a = _wo015_generator(arm, 100, 42, 0.01)
        b = _wo015_generator(arm, 100, 42, 0.01)
        assert a.shape == (100,)
        assert np.array_equal(a, b)  # deterministic per seed


def test_wo015_run_cell_smoke():
    # Tiny-n smoke over the real evaluate_* paths (reduced inner counts).
    from parapix.selfvalidate import _wo015_run_cell
    for path in ("permutation", "dsr", "sharpe_ci"):
        cell = _wo015_run_cell("t5", path, 3, n_perm=99, n_boot=9)
        assert cell["n_series"] == 3
        assert 0.0 <= cell["measured"] <= 1.0
        assert cell["hits"] + cell["nan_count"] <= 3
        assert cell["namespace_seed"] == 20261215 + 1000 * (
            ["permutation", "dsr", "sharpe_ci"].index(path)) + 100


def test_wo015_dsr_direct_matches_evaluate_sharpe_exactly():
    # WO-015 amendment equivalence test: the DSR-cell direct computation must
    # equal evaluate_sharpe(...).dsr EXACTLY (float equality), NaN included.
    import math as _math
    from parapix.evaluate import evaluate_sharpe
    from parapix.selfvalidate import _wo015_dsr_direct, _wo015_prereg, _wo015_generator
    from parapix.sim import iid_noise
    series = []
    for seed in (11, 222, 3333):
        series.append(iid_noise(1000, seed, 0.01))               # Gaussian
        series.append(_wo015_generator("t4", 1000, seed, 0.01))
        series.append(_wo015_generator("t5", 1000, seed, 0.01))
        series.append(_wo015_generator("vol_cluster", 1000, seed, 0.01))
    for r in series:
        direct = _wo015_dsr_direct(r)
        via = evaluate_sharpe(r, _wo015_prereg("sharpe", 7),
                              trial_sharpes=None, n_boot=9).dsr
        assert _math.isnan(direct) == _math.isnan(via)
        if not _math.isnan(direct):
            assert direct == via  # exact float equality, no tolerance


def test_artifact_contains_all_binding_fields():
    # Minimal check: binding_fields() returns all required keys
    fields = binding_fields()
    required = ["git_sha", "dirty", "untracked_files", "runner_sha256",
                "command_line", "python_version", "numpy_version",
                "scipy_version", "pip_freeze_hash", "PYTHONHASHSEED",
                "blas_threads"]
    for key in required:
        assert key in fields, f"missing binding field: {key}"
