"""Self-validation v3 runner with hash-binding.

Port of the recovered v2 selfvalidation logic (validate_v2.py, commit 92db7a7)
into the package as ``python -m parapix.selfvalidate``. Every artifact is
bound to the git commit that produced it; the runner refuses to run on a
dirty or untracked-file tree unless ``--unbound`` is passed, which labels the
artifact UNBOUND.

Binding fields recorded in every artifact:
  git_sha, dirty, runner_sha256, command_line, python_version,
  numpy_version, scipy_version, pip_freeze_hash, PYTHONHASHSEED,
  blas_threads, all seeds, start_time_utc, end_time_utc, wall_clock_seconds.

Resume / binding integrity: at run end the runner re-verifies HEAD and clean
state are unchanged from run start; a resume refuses if the SHA differs from
the checkpoint's.

Verifier: an artifact's git_sha must be an ANCESTOR of HEAD
(git merge-base --is-ancestor, not mere object existence) and its runner
sha256 must match ``git show <sha>:src/parapix/selfvalidate.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np

from parapix.bootstrap import ci_mean, ci_sharpe
from parapix.dsr import dsr, expected_max_sharpe, sharpe_stats, psr
from parapix.evaluate import evaluate_mean, evaluate_sharpe
from parapix.permtest import permutation_pvalue
from parapix.prereg import PreReg, content_hash
from parapix.sim import ar1, iid_noise, injected_edge, student_t_noise, vol_cluster
from parapix.verdict import verdict

RESULTS_DIR = "results"


# ---------------------------------------------------------------------------
# Git / binding helpers
# ---------------------------------------------------------------------------

def _run(cmd, repo=".", check=False):
    return subprocess.run(
        cmd, cwd=repo, capture_output=True, text=True, check=check
    )


def git_info(repo="."):
    """Return (head_sha, is_dirty, untracked_files).

    results/ is excluded from the dirty check (it holds per-arm checkpoints
    and the final artifact).
    """
    sha = _run(["git", "rev-parse", "HEAD"], repo).stdout.strip()
    if not sha:
        sha = "UNKNOWN"

    # Porcelain output, excluding results/
    out = _run(["git", "status", "--porcelain"], repo).stdout.strip()
    dirty_lines = []
    for line in out.splitlines():
        if not line:
            continue
        path = line[3:] if line.startswith((" M", " A", " D", " R", " C", " U", "??", "!!")) else line
        if path.startswith("results/"):
            continue
        dirty_lines.append(line)
    is_dirty = len(dirty_lines) > 0

    untracked = _run(["git", "ls-files", "--others", "--exclude-standard"], repo).stdout.strip()
    untracked_files = [l for l in untracked.splitlines() if l and not l.startswith("results/")]

    return sha, is_dirty, untracked_files


def runner_sha256(repo="."):
    """sha256 of src/parapix/selfvalidate.py as committed at HEAD."""
    out = _run(
        ["git", "show", "HEAD:src/parapix/selfvalidate.py"], repo
    ).stdout
    if not out:
        # Fallback: hash the working tree file
        path = os.path.join(repo, "src", "parapix", "selfvalidate.py")
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    return hashlib.sha256(out.encode("utf-8")).hexdigest()


def pip_freeze_hash():
    """sha256 of `pip freeze` output (pinned dependency snapshot)."""
    out = _run([sys.executable, "-m", "pip", "freeze"]).stdout
    return hashlib.sha256(out.encode("utf-8")).hexdigest()


def blas_threads():
    """Best-effort BLAS thread count from environment."""
    for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
        v = os.environ.get(var)
        if v is not None:
            return int(v)
    return None


def binding_fields(repo=".", extra=None):
    """All binding fields recorded in every artifact."""
    sha, is_dirty, untracked = git_info(repo)
    fields = {
        "git_sha": sha,
        "dirty": is_dirty,
        "untracked_files": untracked,
        "runner_sha256": runner_sha256(repo),
        "command_line": " ".join(sys.argv),
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "scipy_version": __import__("scipy").__version__,
        "pip_freeze_hash": pip_freeze_hash(),
        "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
        "blas_threads": blas_threads(),
    }
    if extra:
        fields.update(extra)
    return fields


def verify_binding(artifact, repo="."):
    """Verify an artifact's binding: git_sha is an ancestor of HEAD and
    runner_sha256 matches git show <sha>:src/parapix/selfvalidate.py.

    Returns (ok, reason). git_sha must be an ancestor of HEAD (merge-base
    --is-ancestor), not mere object existence.
    """
    git_sha = artifact.get("git_sha")
    runner_hash = artifact.get("runner_sha256")
    if not git_sha or git_sha == "UNKNOWN":
        return False, "missing or UNKNOWN git_sha"

    # git_sha must be an ancestor of HEAD
    r = _run(["git", "merge-base", "--is-ancestor", git_sha, "HEAD"], repo)
    if r.returncode != 0:
        return False, f"git_sha {git_sha} is not an ancestor of HEAD"

    # runner_sha256 must match git show <sha>:src/parapix/selfvalidate.py
    committed = _run(
        ["git", "show", f"{git_sha}:src/parapix/selfvalidate.py"], repo
    ).stdout
    if not committed:
        return False, f"selfvalidate.py not present at {git_sha}"
    expected_hash = hashlib.sha256(committed.encode("utf-8")).hexdigest()
    if runner_hash != expected_hash:
        return False, f"runner_sha256 mismatch: {runner_hash} != {expected_hash}"

    return True, "binding verified"


# ---------------------------------------------------------------------------
# Dirty-tree guard
# ---------------------------------------------------------------------------

def enforce_clean_tree(allow_unbound=False, repo="."):
    """Refuse to run on a dirty or untracked-file tree unless allow_unbound.

    results/ is excluded from the dirty check.
    """
    sha, is_dirty, untracked = git_info(repo)
    if is_dirty or untracked:
        if not allow_unbound:
            problems = []
            if is_dirty:
                problems.append("modified files")
            if untracked:
                problems.append(f"untracked files: {untracked}")
            raise RuntimeError(
                "Refusing to run on a non-clean tree (" + "; ".join(problems)
                + "). Use --unbound to label the artifact UNBOUND and proceed."
            )
    return sha, is_dirty, untracked


# ---------------------------------------------------------------------------
# v3 runner logic (port of validate_v2)
# ---------------------------------------------------------------------------

def _ckpt(out_dir, name, obj):
    path = os.path.join(out_dir, f"checkpoint_{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, sort_keys=True, indent=2)
    return path


def run_validation(out_dir=RESULTS_DIR, unbound=False, n_strategies=2000,
                   n_obs=1000, n_perm=999, n_boot=999, n_series=1000,
                   master=20261125, sigma=0.01, alpha=0.05,
                   repo=".", start_time=None):
    """Run the v3 selfvalidation suite and write per-arm checkpoints + final artifact.

    Returns (final_dict, artifact_path).
    """
    if start_time is None:
        start_time = datetime.now(timezone.utc)
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)

    # Bind at run start
    start_sha, start_dirty, start_untracked = git_info(repo)
    start_runner_hash = runner_sha256(repo)

    # --- Permutation FPR ---
    ss = np.random.SeedSequence(master).spawn(n_strategies * 2)
    iid_rej = 0
    ar1_rej = 0
    for i in range(n_strategies):
        r = iid_noise(n_obs, int(ss[2 * i].generate_state(1)[0]), sigma)
        p = permutation_pvalue(r, int(ss[2 * i + 1].generate_state(1)[0]), n_perm=n_perm)
        if p * 1 <= alpha:
            iid_rej += 1
    ss2 = np.random.SeedSequence(master + 1).spawn(n_strategies * 2)
    for i in range(n_strategies):
        r = ar1(n_obs, int(ss2[2 * i].generate_state(1)[0]), sigma, 0.3)
        p = permutation_pvalue(r, int(ss2[2 * i + 1].generate_state(1)[0]), n_perm=n_perm)
        if p <= alpha:
            ar1_rej += 1
    perm = {
        "iid_fpr": iid_rej / n_strategies,
        "ar1_fpr": ar1_rej / n_strategies,
        "n_strategies": n_strategies,
        "n_obs": n_obs,
        "n_perm": n_perm,
        "mc_se_iid": math.sqrt((iid_rej / n_strategies) * (1 - iid_rej / n_strategies) / n_strategies),
        "mc_se_ar1": math.sqrt((ar1_rej / n_strategies) * (1 - ar1_rej / n_strategies) / n_strategies),
    }
    _ckpt(out_dir, "perm", perm)

    # --- Bootstrap coverage ---
    cases = [("iid", 0.0), ("iid", 0.002), ("ar1", 0.0), ("ar1", 0.002)]
    mean_cov = {}
    sharpe_cov = {}
    for kind, mu in cases:
        cover = 0
        for i in range(n_series):
            s = np.random.SeedSequence(master + 100 + i).spawn(1)[0]
            seed = int(s.generate_state(1)[0])
            if kind == "iid":
                r = injected_edge(n_obs, seed, sigma, mu)
            else:
                base = ar1(n_obs, seed, sigma, 0.3)
                r = base + mu
            lo, hi = ci_mean(r, 0.95, seed + 1, n_boot=n_boot)
            if lo <= mu <= hi:
                cover += 1
        mean_cov[f"{kind}_mu{mu}"] = cover / n_series
    PHI = 0.3
    MARGINAL_FACTOR = math.sqrt(1.0 - PHI * PHI)

    for kind in ["iid", "ar1"]:
        cover = 0
        for i in range(n_series):
            s = np.random.SeedSequence(master + 200 + i).spawn(1)[0]
            seed = int(s.generate_state(1)[0])
            if kind == "iid":
                r = injected_edge(n_obs, seed, sigma, 0.002)
                true = 0.002 / sigma
            else:
                base = ar1(n_obs, seed, sigma, PHI)
                r = base + 0.002
                # ar1 sigma is innovation sd; ci_sharpe uses marginal sd
                # (sharpe_stats uses np.std ddof=1). True Sharpe = mu / marginal_sd
                # = mu * sqrt(1-phi^2) / sigma.
                true = 0.002 * MARGINAL_FACTOR / sigma
            lo, hi = ci_sharpe(r, 0.95, seed + 1, n_boot=n_boot)
            if lo <= true <= hi:
                cover += 1
        sharpe_cov[f"{kind}_mu0.002"] = cover / n_series
    cov = {"mean": mean_cov, "sharpe": sharpe_cov, "n_series": n_series, "n_obs": n_obs, "n_boot": n_boot}
    _ckpt(out_dir, "coverage", cov)

    # --- End-to-end ---
    def make_prereg():
        return PreReg(
            run_id="r", created_utc="2026-01-01T00:00:00Z", hypothesis="h", metric="mean",
            minimum_effect=0.001, alpha=0.05, n_candidates_tried=1, n_trials=1,
            seeds={"data": 20261125, "permutation": 20261126, "split": 20261127},
            split_scheme="x", bars={"ci_level": 0.95},
            code_version={"git_sha": "a", "dirty": False},
        )

    arms = {
        "iid": lambda seed: iid_noise(n_obs, seed, sigma),
        "ar1": lambda seed: ar1(n_obs, seed, sigma, 0.3),
        "student_t": lambda seed: student_t_noise(n_obs, seed, sigma, 5),
        "vol_cluster": lambda seed: vol_cluster(n_obs, seed, sigma),
    }
    e2e = {}
    for name, gen in arms.items():
        passes = 0
        es = np.random.SeedSequence(master + 300).spawn(500)
        for i in range(500):
            dseed = int(es[i].generate_state(1)[0])
            r = gen(dseed)
            prereg = make_prereg()
            res = evaluate_mean(r, prereg, n_perm, n_boot)
            v = verdict(prereg, res)
            if v["verdict"] == "PASS":
                passes += 1
        e2e[name] = passes / 500
    _ckpt(out_dir, "e2e", e2e)

    # --- Final artifact ---
    end_time = datetime.now(timezone.utc)
    wall_clock = time.time() - t0

    final = {
        "convention": "v2 permutation rates are one-sided",
        "permutation_fpr": perm,
        "bootstrap_coverage": cov,
        "end_to_end_fpr": e2e,
        "python_version": sys.version,
        "wall_clock_seconds": wall_clock,
        # Binding fields
        "git_sha": start_sha,
        "dirty": start_dirty,
        "untracked_files": start_untracked,
        "runner_sha256": start_runner_hash,
        "command_line": " ".join(sys.argv),
        "numpy_version": np.__version__,
        "scipy_version": __import__("scipy").__version__,
        "pip_freeze_hash": pip_freeze_hash(),
        "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
        "blas_threads": blas_threads(),
        "start_time_utc": start_time.strftime("%Y%m%dT%H%M%SZ"),
        "end_time_utc": end_time.strftime("%Y%m%dT%H%M%SZ"),
        "wall_clock_seconds": wall_clock,
        "unbound": bool(unbound),
    }
    if unbound:
        final["binding_status"] = "UNBOUND"
    else:
        final["binding_status"] = "BOUND"

    ts = end_time.strftime("%Y%m%dT%H%M%SZ")
    path = os.path.join(out_dir, f"selfvalidation_{ts}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(final, f, sort_keys=True, indent=2)

    # --- Resume / binding integrity: re-verify at run end ---
    end_sha, end_dirty, end_untracked = git_info(repo)
    if end_sha != start_sha:
        raise RuntimeError(
            f"HEAD changed during run: {start_sha} -> {end_sha}; binding integrity broken"
        )
    if end_dirty != start_dirty or end_untracked != start_untracked:
        raise RuntimeError(
            "Tree cleanliness changed during run; binding integrity broken"
        )

    return final, path


# ---------------------------------------------------------------------------
# WO-015 validation widening (Phase A grade PASS, predictions registered)
# Additive only: run_validation above is untouched. Arms are existing
# generators at shipped settings; sigma is the marginal sd for every arm
# (see sim.py docstrings), so a shift mu has true Sharpe mu/sigma.
# ---------------------------------------------------------------------------

WO015_MASTER = 20261215
WO015_N_OBS = 1000
WO015_SIGMA = 0.01
WO015_ALPHA = 0.05
WO015_ARMS = ("t4", "t5", "vol_cluster")
WO015_PATHS = ("permutation", "dsr", "sharpe_ci")
WO015_COUNTS = {"permutation": 2000, "dsr": 20000, "sharpe_ci": 2000}
WO015_PILOT_N = 20
WO015_N_PERM = 999
WO015_N_BOOT_DIAGNOSTIC = 99   # perm/DSR arms: CI not under test there
WO015_N_BOOT_CI = 999          # Sharpe CI arm: the point under test
WO015_CI_MU = 0.002            # true Sharpe CI_MU/SIGMA = 0.2 for every arm

# Registered in Phase A, graded PASS by Puck 2026-12-15 before any run.
# Embedded verbatim so the bound artifact carries the predictions;
# editing them after a run would change runner_sha256.
WO015_REGISTERED_PREDICTIONS = [
    {"arm": "t4", "path": "permutation", "nominal": 0.05, "point": 0.05,
     "band_low": 0.040, "band_high": 0.060, "label": "INFORMED",
     "derivation": "iid symmetric: signs iid Rademacher independent of magnitudes; sign-flip distribution conditional on magnitudes is the exact null. Band = nominal +-2SE (SE 0.00487 at n=2000)."},
    {"arm": "t5", "path": "permutation", "nominal": 0.05, "point": 0.05,
     "band_low": 0.040, "band_high": 0.060, "label": "INFORMED",
     "derivation": "Same conditional sign argument as t4."},
    {"arm": "vol_cluster", "path": "permutation", "nominal": 0.05, "point": 0.05,
     "band_low": 0.040, "band_high": 0.060, "label": "INFORMED",
     "derivation": "sign(eps_t)=sign(z_t) independent of sigma_t (even function of past) and of |z_t|; signs iid Rademacher independent of the magnitude vector despite magnitude clustering. Contrast AR(1) measured 0.111 where signs are serially dependent."},
    {"arm": "t4", "path": "dsr", "nominal": 0.05, "point": 0.05,
     "band_low": 0.035, "band_high": 0.065, "label": "PARTIALLY INFORMED",
     "derivation": "At SR=0 the sd/kurtosis delta term is multiplied by sr=O_p(1/sqrt(n)); asymp Var(sr)=1/n. Sample kurtosis diverges (df=4) but multiplied by sr^2 it is negligible; finite 3rd moment gives CLT at slow, unknown rate. Band widened ~5x the +-2SE_MC band."},
    {"arm": "t5", "path": "dsr", "nominal": 0.05, "point": 0.05,
     "band_low": 0.043, "band_high": 0.057, "label": "INFORMED",
     "derivation": "Finite kurtosis 9; plug-in term approx 2*sr^2 negligible at SR~0. Expect tracking Gaussian iid 0.05035. Band approx +-4.5 SE_MC (SE 0.00154 at n=20000)."},
    {"arm": "vol_cluster", "path": "dsr", "nominal": 0.05, "point": None,
     "band_low": 0.040, "band_high": 0.075, "label": "PARTIALLY INFORMED",
     "derivation": "Asymptotically calibrated by the SR=0 argument (gamma4->4.43, plug-in negligible). Finite sample: eps^2 LRV inflation order 30x makes sd_hat fluctuate strongly; mean independent of sd_hat under symmetry, so second-order multiplicative inflation of sr spread, sketch ~0.055-0.065."},
    {"arm": "t5", "path": "sharpe_ci", "nominal": 0.95, "point": None,
     "band_low": 0.925, "band_high": 0.955, "label": "PARTIALLY INFORMED",
     "derivation": "iid resampling captures finite kurtosis 9; expected shortfall is generic percentile ratio-CI undercoverage (Gaussian iid measured 0.9475), worsened modestly by heavy-tail sd noise."},
    {"arm": "t4", "path": "sharpe_ci", "nominal": 0.95, "point": None,
     "band_low": 0.80, "band_high": 0.96, "label": "UNINFORMED",
     "derivation": "At SR=0.2 sd fluctuation enters Sharpe variance at first order; infinite kurtosis => no finite delta variance, stable-type sd fluctuations, bootstrap percentile not generally consistent. No point prediction derivable."},
    {"arm": "vol_cluster", "path": "sharpe_ci", "nominal": 0.95, "point": None,
     "band_low": 0.82, "band_high": 0.93, "label": "PARTIALLY INFORMED",
     "derivation": "At SR=0.2 eps^2 LRV enters Var(sr) at first order (sketch ~2x inflation, SE understated ~1.4x); auto block length keys on eps autocovariance (~0, short blocks) not the ~50-obs square-dependence timescale. Predicted at/below AR(1) measured 0.9215-0.9335."},
]


def _wo015_generator(arm, n, seed, sigma):
    if arm == "t4":
        return student_t_noise(n, seed, sigma, 4)
    if arm == "t5":
        return student_t_noise(n, seed, sigma, 5)
    if arm == "vol_cluster":
        return vol_cluster(n, seed, sigma)
    raise ValueError(f"unknown WO-015 arm: {arm}")


def _wo015_arm_settings(arm):
    if arm == "t4":
        return {"generator": "student_t_noise", "df": 4, "sigma_basis": "marginal_sd"}
    if arm == "t5":
        return {"generator": "student_t_noise", "df": 5, "sigma_basis": "marginal_sd"}
    if arm == "vol_cluster":
        return {"generator": "vol_cluster", "alpha_g": 0.08, "beta_g": 0.90,
                "sigma_basis": "unconditional_marginal_sd"}
    raise ValueError(f"unknown WO-015 arm: {arm}")


def _wo015_prereg(metric, aux_seed):
    return PreReg(
        run_id="wo015", created_utc="2026-01-01T00:00:00Z", hypothesis="h",
        metric=metric, minimum_effect=0.0, alpha=0.05,
        n_candidates_tried=1, n_trials=1,
        seeds={"data": int(aux_seed), "permutation": int(aux_seed),
               "split": int(aux_seed)},
        split_scheme="x", bars={"ci_level": 0.95},
        code_version={"git_sha": "a", "dirty": False},
    )


WO015_DSR_PATH = ("direct via dsr.py functions, equivalence-tested against "
                  "evaluate_sharpe (WO-015 amendment 2026-12-15); diagnostic CI "
                  "not computed in DSR cells")


def _wo015_dsr_direct(r):
    """DSR at N=1 computed exactly as evaluate_sharpe does (WO-015 amendment):
    sharpe_stats, SR0=0 at N=1, null-theoretical trial_sr_std=sqrt(1/(n-1)),
    dsr() denominator NaN guard. Equivalence-tested (exact float equality)
    against evaluate_sharpe(...).dsr in tests/test_selfvalidate.py."""
    stats = sharpe_stats(r)
    n_obs = stats["n_obs"]
    trial_sr_std = math.sqrt(1.0 / (n_obs - 1)) if n_obs > 1 else 0.0
    return dsr(stats["sr"], n_obs, stats["skew"], stats["kurtosis"], 1, trial_sr_std)


def _wo015_run_cell(arm, path, n_series, n_perm=WO015_N_PERM,
                      n_boot=WO015_N_BOOT_DIAGNOSTIC):
    """Run one WO-015 cell; returns the result dict (no checkpoint I/O)."""
    arm_idx = WO015_ARMS.index(arm)
    path_idx = WO015_PATHS.index(path)
    namespace_seed = WO015_MASTER + 1000 * path_idx + 100 * arm_idx
    children = np.random.SeedSequence(namespace_seed).spawn(n_series)
    hits = 0
    nan_count = 0
    for child in children:
        data_seed = int(child.generate_state(1)[0])
        aux_seed = int(child.spawn(1)[0].generate_state(1)[0])
        if path == "permutation":
            r = _wo015_generator(arm, WO015_N_OBS, data_seed, WO015_SIGMA)
            res = evaluate_mean(r, _wo015_prereg("mean", aux_seed), n_perm, n_boot)
            if math.isnan(res.corrected_p):
                nan_count += 1
            elif res.corrected_p <= WO015_ALPHA:
                hits += 1
        elif path == "dsr":
            # Amendment 2026-12-15: direct dsr.py computation, bit-identical
            # to evaluate_sharpe at N=1 (equivalence test); the diagnostic
            # bootstrap CI evaluate_sharpe builds is never tallied here.
            r = _wo015_generator(arm, WO015_N_OBS, data_seed, WO015_SIGMA)
            d = _wo015_dsr_direct(r)
            if d is None or math.isnan(d):
                nan_count += 1
            elif d > 0.95:
                hits += 1
        elif path == "sharpe_ci":
            r = _wo015_generator(arm, WO015_N_OBS, data_seed, WO015_SIGMA) + WO015_CI_MU
            res = evaluate_sharpe(r, _wo015_prereg("sharpe", aux_seed),
                                  trial_sharpes=None, n_boot=n_boot)
            if (res.ci_raw_low is None or res.ci_raw_high is None
                    or math.isnan(res.ci_raw_low) or math.isnan(res.ci_raw_high)):
                nan_count += 1
            elif res.ci_raw_low <= WO015_CI_MU / WO015_SIGMA <= res.ci_raw_high:
                hits += 1
        else:
            raise ValueError(f"unknown WO-015 path: {path}")
    measured = hits / n_series
    return {
        "arm": arm,
        "path": path,
        "measured": measured,
        "hits": hits,
        "nan_count": nan_count,
        "n_series": n_series,
        "n_obs": WO015_N_OBS,
        "sigma": WO015_SIGMA,
        "alpha": WO015_ALPHA,
        "n_perm": n_perm if path == "permutation" else None,
        "n_boot": n_boot,
        "master_seed": WO015_MASTER,
        "namespace_seed": namespace_seed,
        "seeding": "SeedSequence(master+1000*path_idx+100*arm_idx).spawn(n_series); "
                   "data seed=generate_state, aux seed=child.spawn(1)",
        "mc_se_at_measured": math.sqrt(measured * (1.0 - measured) / n_series),
        "arm_settings": _wo015_arm_settings(arm),
        "true_sharpe_ci_arm": (WO015_CI_MU / WO015_SIGMA) if path == "sharpe_ci" else None,
        "dsr_path": WO015_DSR_PATH if path == "dsr" else None,
    }


def run_widening_validation(out_dir=RESULTS_DIR, unbound=False, pilot=False, repo="."):
    """WO-015 widening runner. Pilot: 20 series/cell, checkpoints only,
    returns (summary_dict, None). Full: bound artifact + 9 checkpoints."""
    start_time = datetime.now(timezone.utc)
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    start_fields = binding_fields(repo)
    start_sha = start_fields["git_sha"]

    cells = []
    for arm in WO015_ARMS:
        for path in WO015_PATHS:
            n_series = WO015_PILOT_N if pilot else WO015_COUNTS[path]
            n_boot = WO015_N_BOOT_CI if path == "sharpe_ci" else WO015_N_BOOT_DIAGNOSTIC
            ct0 = time.time()
            cell = _wo015_run_cell(arm, path, n_series, n_boot=n_boot)
            cell["wall_clock_seconds"] = time.time() - ct0
            cell["pilot"] = bool(pilot)
            ckpt_name = f"wo015_pilot_{arm}_{path}" if pilot else f"wo015_{arm}_{path}"
            _ckpt(out_dir, ckpt_name, cell)
            cells.append(cell)
            proj = ""
            if pilot:
                proj = (f" projected_full_s={(cell['wall_clock_seconds'] * WO015_COUNTS[path] / n_series):.1f}")
            print(f"[wo015{'/pilot' if pilot else ''}/{arm}/{path}] "
                  f"n={n_series} measured={cell['measured']:.4f} "
                  f"nan={cell['nan_count']} wall={cell['wall_clock_seconds']:.1f}s{proj}")

    end_time = datetime.now(timezone.utc)
    wall_clock = time.time() - t0
    # Binding integrity re-check (results/ excluded from dirty check)
    end_sha, end_dirty, end_untracked = git_info(repo)
    if end_sha != start_sha:
        raise RuntimeError(f"HEAD changed during run: {start_sha} -> {end_sha}; "
                           "binding integrity broken")
    if end_dirty != start_fields["dirty"] or end_untracked != start_fields["untracked_files"]:
        raise RuntimeError("Tree cleanliness changed during run; binding integrity broken")

    if pilot:
        projection = {
            f"{c['arm']}/{c['path']}": c["wall_clock_seconds"] * WO015_COUNTS[c["path"]] / c["n_series"]
            for c in cells
        }
        summary = {
            "pilot": True,
            "cells": cells,
            "projected_full_wall_seconds_per_cell": projection,
            "projected_full_wall_seconds_total": sum(projection.values()),
            "wall_clock_seconds": wall_clock,
            "binding_status": "UNBOUND" if unbound else "BOUND",
            "git_sha": start_sha,
        }
        return summary, None

    final = dict(start_fields)
    final.update({
        "convention": "WO-015 widening: permutation corrected_p<=0.05 (n_candidates=1); "
                      "DSR>0.95 at N=1 via evaluate_sharpe (null_theoretical); "
                      "Sharpe CI coverage of ci_raw at true SR=0.2",
        "registered_predictions": WO015_REGISTERED_PREDICTIONS,
        "cells": cells,
        "settings": {
            "arms": list(WO015_ARMS),
            "paths": list(WO015_PATHS),
            "counts_per_arm": dict(WO015_COUNTS),
            "n_obs": WO015_N_OBS,
            "sigma": WO015_SIGMA,
            "alpha": WO015_ALPHA,
            "n_perm": WO015_N_PERM,
            "n_boot_diagnostic": WO015_N_BOOT_DIAGNOSTIC,
            "n_boot_ci": WO015_N_BOOT_CI,
            "master_seed": WO015_MASTER,
            "ci_mu": WO015_CI_MU,
            "ci_true_sharpe": WO015_CI_MU / WO015_SIGMA,
            "dsr_path": WO015_DSR_PATH,
        },
        "start_time_utc": start_time.strftime("%Y%m%dT%H%M%SZ"),
        "end_time_utc": end_time.strftime("%Y%m%dT%H%M%SZ"),
        "wall_clock_seconds": wall_clock,
        "unbound": bool(unbound),
        "binding_status": "UNBOUND" if unbound else "BOUND",
        "pilot": False,
    })
    ts = end_time.strftime("%Y%m%dT%H%M%SZ")
    path = os.path.join(out_dir, f"selfvalidation_wo015_{ts}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(final, f, sort_keys=True, indent=2)
    return final, path


# ---------------------------------------------------------------------------
# WO-016 power-grid validation (Phase A grade PASS with D4 ruling, 2026-12-15)
# Additive only: run_validation / WO-015 widening above are untouched.
# Validates the MDE claim empirically: at true effect = population MDE
# (normal approximation, sigma_true), rejection rate through the real
# evaluate path should be ~0.80. Rejection = corrected_p <= alpha (the
# test the MDE formula prices), not the verdict PASS conjunction.
# ---------------------------------------------------------------------------

WO016_MASTER = 20261216
WO016_PATHS = ("permutation_mean", "dsr_sharpe")
WO016_N_OBS_GRID = (100, 150, 250, 1000)
WO016_MULTIPLIERS = (0.8, 1.0, 1.25)
WO016_N_SERIES = 2000
WO016_PILOT_N = 20
WO016_N_PERM = 999
WO016_N_BOOT_DIAGNOSTIC = 99  # CI not tallied in power cells (disclosed)
WO016_SIGMA = 0.01
WO016_ALPHA = 0.05

# Registered in Phase A before any run; band = point +- (4*MCSE_at_point
# at n_series=2000 + discreteness allowance). Points from the normal
# approximation Phi(k*Z - z_{1-alpha}), Z = 2.486475 at alpha=0.05:
# k=0.8 -> 0.6347, k=1.0 -> 0.8000, k=1.25 -> 0.9283.
WO016_POINTS = {0.8: 0.6347, 1.0: 0.8000, 1.25: 0.9283}
WO016_BANDS = {
    ("permutation_mean", 1000): {0.8: (0.587, 0.683), 1.0: (0.759, 0.841), 1.25: (0.900, 0.956)},
    ("permutation_mean", 250): {0.8: (0.577, 0.693), 1.0: (0.749, 0.851), 1.25: (0.890, 0.966)},
    ("permutation_mean", 150): {0.8: (0.572, 0.698), 1.0: (0.744, 0.856), 1.25: (0.885, 0.971)},
    ("permutation_mean", 100): {0.8: (0.562, 0.708), 1.0: (0.734, 0.866), 1.25: (0.875, 0.981)},
    ("dsr_sharpe", 1000): {0.8: (0.577, 0.693), 1.0: (0.749, 0.851), 1.25: (0.890, 0.966)},
    ("dsr_sharpe", 250): {0.8: (0.567, 0.703), 1.0: (0.739, 0.861), 1.25: (0.880, 0.976)},
    ("dsr_sharpe", 150): {0.8: (0.557, 0.713), 1.0: (0.729, 0.871), 1.25: (0.870, 0.986)},
    ("dsr_sharpe", 100): {0.8: (0.542, 0.728), 1.0: (0.714, 0.886), 1.25: (0.855, 1.000)},
}
WO016_DERIVATION = (
    "Normal approximation: point = Phi(k*(z_{1-alpha}+z_0.80) - z_{1-alpha}) at "
    "alpha=0.05. Band = point +- (4*MCSE(point, n_series=2000) + discreteness "
    "allowance); allowances cover the t-vs-z critical-value shift at small n, "
    "permutation discreteness (mean path), and Wald plug-in skew/kurtosis "
    "noise (Sharpe path). A two-sided-alpha error would give k=1 power 0.70, "
    "outside every n>=250 band."
)
WO016_REGISTERED_PREDICTIONS = [
    {"path": path, "n_obs": n_obs, "multiplier": k, "point": WO016_POINTS[k],
     "band_low": WO016_BANDS[(path, n_obs)][k][0],
     "band_high": WO016_BANDS[(path, n_obs)][k][1],
     "label": "INFORMED", "derivation": WO016_DERIVATION}
    for path in WO016_PATHS for n_obs in WO016_N_OBS_GRID for k in WO016_MULTIPLIERS
]


def _wo016_zsum():
    from scipy.stats import norm

    return float(norm.ppf(1.0 - WO016_ALPHA) + norm.ppf(0.80))


def _wo016_true_mu(path, n_obs, k, sigma=WO016_SIGMA):
    """Population mu at k x population MDE (sigma_true), per A4 design."""
    zsum = _wo016_zsum()
    if path == "permutation_mean":
        return k * zsum * sigma / math.sqrt(n_obs)
    if path == "dsr_sharpe":
        sr_mde = (zsum / math.sqrt(n_obs - 1)) / math.sqrt(1.0 - zsum * zsum / (2.0 * (n_obs - 1)))
        return k * sr_mde * sigma
    raise ValueError(f"unknown WO-016 path: {path}")


def _wo016_prereg(path, aux_seed):
    return PreReg(
        run_id="wo016", created_utc="2026-01-01T00:00:00Z", hypothesis="h",
        metric=("mean" if path == "permutation_mean" else "sharpe"),
        minimum_effect=0.0, alpha=WO016_ALPHA,
        n_candidates_tried=1, n_trials=1,
        seeds={"data": int(aux_seed), "permutation": int(aux_seed), "split": int(aux_seed)},
        split_scheme="x", bars={"ci_level": 0.95},
        code_version={"git_sha": "a", "dirty": False},
    )


def _wo016_run_cell(path, n_obs, k, n_series):
    path_idx = WO016_PATHS.index(path)
    n_idx = WO016_N_OBS_GRID.index(n_obs)
    k_idx = WO016_MULTIPLIERS.index(k)
    namespace_seed = WO016_MASTER + 100000 * path_idx + 10000 * n_idx + 1000 * k_idx
    mu = _wo016_true_mu(path, n_obs, k)
    children = np.random.SeedSequence(namespace_seed).spawn(n_series)
    hits = 0
    nan_count = 0
    for child in children:
        data_seed = int(child.generate_state(1)[0])
        aux_seed = int(child.spawn(1)[0].generate_state(1)[0])
        r = injected_edge(n_obs, data_seed, WO016_SIGMA, mu)
        if path == "permutation_mean":
            res = evaluate_mean(r, _wo016_prereg(path, aux_seed), WO016_N_PERM, WO016_N_BOOT_DIAGNOSTIC)
        else:
            res = evaluate_sharpe(r, _wo016_prereg(path, aux_seed), n_boot=WO016_N_BOOT_DIAGNOSTIC)
        if res.corrected_p is None or math.isnan(res.corrected_p):
            nan_count += 1
        elif res.corrected_p <= WO016_ALPHA:
            hits += 1
    measured = hits / n_series
    band_low, band_high = WO016_BANDS[(path, n_obs)][k]
    return {
        "path": path, "n_obs": n_obs, "multiplier": k, "true_mu": mu,
        "true_sharpe": mu / WO016_SIGMA, "measured": measured, "hits": hits,
        "nan_count": nan_count, "n_series": n_series, "sigma": WO016_SIGMA,
        "alpha": WO016_ALPHA, "n_perm": WO016_N_PERM if path == "permutation_mean" else None,
        "n_boot_diagnostic": WO016_N_BOOT_DIAGNOSTIC,
        "diagnostic_ci_not_tallied": True,
        "master_seed": WO016_MASTER, "namespace_seed": namespace_seed,
        "seeding": "SeedSequence(master+100000*path_idx+10000*n_idx+1000*k_idx).spawn(n_series); "
                   "data seed=generate_state, aux seed=child.spawn(1)",
        "mc_se_at_measured": math.sqrt(measured * (1.0 - measured) / n_series),
        "registered_point": WO016_POINTS[k], "registered_band": [band_low, band_high],
        "hit": bool(band_low <= measured <= band_high),
        "rejection": "corrected_p <= alpha through the real evaluate path",
    }


def run_power_grid_validation(out_dir=RESULTS_DIR, unbound=False, pilot=False, repo="."):
    """WO-016 power-grid runner. Pilot: 20 series/cell, checkpoints only,
    returns (summary_dict, None). Full: bound artifact + 24 checkpoints."""
    start_time = datetime.now(timezone.utc)
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    start_fields = binding_fields(repo)
    start_sha = start_fields["git_sha"]

    cells = []
    for path in WO016_PATHS:
        for n_obs in WO016_N_OBS_GRID:
            for k in WO016_MULTIPLIERS:
                n_series = WO016_PILOT_N if pilot else WO016_N_SERIES
                ct0 = time.time()
                cell = _wo016_run_cell(path, n_obs, k, n_series)
                cell["wall_clock_seconds"] = time.time() - ct0
                cell["pilot"] = bool(pilot)
                ckpt_name = f"wo016_pilot_{path}_n{n_obs}_k{k}" if pilot else f"wo016_{path}_n{n_obs}_k{k}"
                _ckpt(out_dir, ckpt_name, cell)
                cells.append(cell)
                proj = ""
                if pilot:
                    proj = f" projected_full_s={(cell['wall_clock_seconds'] * WO016_N_SERIES / n_series):.1f}"
                print(f"[wo016{'/pilot' if pilot else ''}/{path}/n{n_obs}/k{k}] "
                      f"n={n_series} measured={cell['measured']:.4f} "
                      f"nan={cell['nan_count']} wall={cell['wall_clock_seconds']:.1f}s{proj}")

    end_time = datetime.now(timezone.utc)
    wall_clock = time.time() - t0
    end_sha, end_dirty, end_untracked = git_info(repo)
    if end_sha != start_sha:
        raise RuntimeError(f"HEAD changed during run: {start_sha} -> {end_sha}; "
                           "binding integrity broken")
    if end_dirty != start_fields["dirty"] or end_untracked != start_fields["untracked_files"]:
        raise RuntimeError("Tree cleanliness changed during run; binding integrity broken")

    if pilot:
        projection = {
            f"{c['path']}/n{c['n_obs']}/k{c['multiplier']}":
                c["wall_clock_seconds"] * WO016_N_SERIES / c["n_series"] for c in cells
        }
        summary = {
            "pilot": True, "cells": cells,
            "projected_full_wall_seconds_per_cell": projection,
            "projected_full_wall_seconds_total": sum(projection.values()),
            "wall_clock_seconds": wall_clock,
            "binding_status": "UNBOUND" if unbound else "BOUND",
            "git_sha": start_sha,
        }
        return summary, None

    final = dict(start_fields)
    final.update({
        "convention": "WO-016 power grid: rejection = corrected_p <= 0.05 through "
                      "evaluate_mean (n_perm=999) / evaluate_sharpe (N=1), "
                      "n_boot=99 diagnostic CI not tallied; true effect = k x "
                      "population MDE at sigma_true=0.01",
        "registered_predictions": WO016_REGISTERED_PREDICTIONS,
        "cells": cells,
        "settings": {
            "paths": list(WO016_PATHS), "n_obs_grid": list(WO016_N_OBS_GRID),
            "multipliers": list(WO016_MULTIPLIERS), "n_series_per_cell": WO016_N_SERIES,
            "sigma": WO016_SIGMA, "alpha": WO016_ALPHA, "n_perm": WO016_N_PERM,
            "n_boot_diagnostic": WO016_N_BOOT_DIAGNOSTIC, "master_seed": WO016_MASTER,
            "population_mde_formulas": {
                "permutation_mean": "mu = k*(z_{1-alpha}+z_0.80)*sigma/sqrt(n)",
                "dsr_sharpe": "SR = k*(zsum/sqrt(n-1))/sqrt(1 - zsum^2/(2(n-1))), mu = SR*sigma",
            },
            "derivation": WO016_DERIVATION,
        },
        "start_time_utc": start_time.strftime("%Y%m%dT%H%M%SZ"),
        "end_time_utc": end_time.strftime("%Y%m%dT%H%M%SZ"),
        "wall_clock_seconds": wall_clock,
        "unbound": bool(unbound),
        "binding_status": "UNBOUND" if unbound else "BOUND",
        "pilot": False,
        "hits": sum(1 for c in cells if c["hit"]),
        "misses": sum(1 for c in cells if not c["hit"]),
    })
    ts = end_time.strftime("%Y%m%dT%H%M%SZ")
    path = os.path.join(out_dir, f"selfvalidation_wo016_{ts}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(final, f, sort_keys=True, indent=2)
    return final, path


# ---------------------------------------------------------------------------
# WO-021 skewed-null validation (Phase A graded PASS WITH BINDING CORRECTIONS)
# Additive only: run_validation / WO-015 widening / WO-016 power grid above
# are untouched. sim.py is untouched (content SHA-256 pinned by Puck from a
# fresh clone); the skewed generator lives here, in additive mode, per the
# WO-015 precedent.
#
# Design: standardized lognormal null. Draw Y ~ LogNormal(0, s), then
# X = sigma * (Y - E[Y]) / SD[Y]. E[X] = 0 and SD[X] = sigma exactly
# (up to floating point) for every draw. Skewness gamma1 and raw kurtosis
# are set by s; gamma1 = +/-1.0 arms (mirror: -X), native raw kurtosis
# ~4.85 bundled (skew and kurtosis travel together; claim bounded as
# skew-dominant, with WO-015 t5 excess-kurtosis-6 / raw-9 as the kurtosis
# control which was DSR-calibrated at 0.0502).
# ---------------------------------------------------------------------------

WO021_MASTER = 20261216
WO021_N_OBS = 1000
WO021_SIGMA = 0.01
WO021_ALPHA = 0.05
WO021_ARMS = ("skew_pos", "skew_neg")  # +1.0 / -1.0 mirror
WO021_PATHS = ("permutation", "dsr", "sharpe_ci")
WO021_COUNTS = {"permutation": 4000, "dsr": 20000, "sharpe_ci": 2000}
WO021_PILOT_N = 20
WO021_N_PERM = 999
WO021_N_BOOT_DIAGNOSTIC = 99   # perm/DSR arms: CI not under test there
WO021_N_BOOT_CI = 999          # Sharpe CI arm: the point under test
WO021_CI_MU = 0.002            # planted edge: mu = 0.2 * sigma -> true SR 0.2
WO021_CI_TRUE_SHARPE = WO021_CI_MU / WO021_SIGMA
WO021_GAMMA1 = 1.0


def _lognormal_s_for_skew(gamma1):
    """Invert (exp(s^2)+2)*sqrt(exp(s^2)-1) = gamma1 for s > 0 by bisection."""
    lo, hi = 1e-9, 8.0
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        u = math.exp(mid * mid)
        g = (u + 2.0) * math.sqrt(u - 1.0)
        if g < abs(gamma1):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def skew_lognormal(n, seed, sigma, gamma1):
    """Zero-mean skewed null, sigma = marginal sd per period.

    Y ~ LogNormal(0, s) chosen so skew(Y) = |gamma1|; X = sigma*(Y-E[Y])/SD[Y].
    E[X] = 0 and SD[X] = sigma exactly (up to floating point). Negative gamma1
    returns the exact mirror (-X) of the positive draw for the same seed.
    """
    s = _lognormal_s_for_skew(gamma1)
    u = math.exp(s * s)
    mean_y = math.exp(0.5 * s * s)          # mu_log = 0
    var_y = (u - 1.0) * u                   # (exp(s^2)-1)*exp(2*mu_log+s^2)
    sd_y = math.sqrt(var_y)
    rng = np.random.default_rng(seed)
    y = rng.lognormal(mean=0.0, sigma=s, size=n)
    x = sigma * (y - mean_y) / sd_y
    if gamma1 < 0:
        x = -x
    return x


def _skew21_arm_settings(arm):
    if arm == "skew_pos":
        return {"generator": "skew_lognormal", "gamma1": +WO021_GAMMA1,
                "sigma_basis": "marginal_sd", "label": "trend / long-option-like (positive skew)"}
    if arm == "skew_neg":
        return {"generator": "skew_lognormal", "gamma1": -WO021_GAMMA1,
                "sigma_basis": "marginal_sd", "label": "short-vol / crash-risk-like (negative skew)"}
    raise ValueError(f"unknown WO-021 arm: {arm}")


def _skew21_generator(arm, n, seed, sigma):
    if arm == "skew_pos":
        return skew_lognormal(n, seed, sigma, +WO021_GAMMA1)
    if arm == "skew_neg":
        return skew_lognormal(n, seed, sigma, -WO021_GAMMA1)
    raise ValueError(f"unknown WO-021 arm: {arm}")


def _skew21_prereg(metric, aux_seed):
    return PreReg(
        run_id="wo021", created_utc="2026-01-01T00:00:00Z", hypothesis="h",
        metric=metric, minimum_effect=0.0, alpha=WO021_ALPHA,
        n_candidates_tried=1, n_trials=1,
        seeds={"data": int(aux_seed), "permutation": int(aux_seed),
               "split": int(aux_seed)},
        split_scheme="x", bars={"ci_level": 0.95},
        code_version={"git_sha": "a", "dirty": False},
    )


def _skew21_dsr_direct(r):
    """DSR at N=1 via dsr.py directly (WO-015 amendment pattern): sharpe_stats,
    SR0 = 0 at N=1, null-theoretical trial_sr_std = sqrt(1/(n-1)), dsr().
    Equivalent to evaluate_sharpe(...).dsr at N=1; diagnostic CI not tallied."""
    stats = sharpe_stats(r)
    n_obs = stats["n_obs"]
    trial_sr_std = math.sqrt(1.0 / (n_obs - 1)) if n_obs > 1 else 0.0
    return dsr(stats["sr"], n_obs, stats["skew"], stats["kurtosis"], 1, trial_sr_std)


# One-sided permutation test (permtest.py): p = (1+#{perm_mean >= obs})/(n_perm+1),
# rejection iff p <= alpha. Permutation null is symmetric; under population skew
# gamma1 the sample-mean law has standardized skew gamma1/sqrt(n) ~ 0.0316, so the
# symmetric permutation null mis-calibrates the one-sided tail:
#   skew_pos (positive skew): observed mean tends right -> p small -> FPR above 0.05
#   skew_neg (mirror):        observed mean tends left  -> p large -> FPR below 0.05
# Edgeworth first-order size distortion O(gamma1/(6*sqrt(n))) ~ 0.005; band
# half-width ~ 3*MCSE (n_series=4000, MCSE ~ 0.0034 at p~0.05); full width 0.020
# < distortion scale gamma1/sqrt(n) ~ 0.032 -> falsifiable at the distortion scale.
# Refute iff measured outside the registered band.
WO021_REGISTERED_PREDICTIONS = [
    {"arm": "skew_pos", "path": "permutation", "nominal": 0.05, "point": 0.056,
     "band_low": 0.046, "band_high": 0.066, "label": "INFORMED",
     "derivation": "One-sided sign-flip p=(1+#{perm_mean>=obs})/(n_perm+1); the "
                   "permutation null is symmetric while the skewed sample-mean law "
                   "has standardized skew gamma1/sqrt(n) ~ 0.0316 (gamma1=+1, n=1000). "
                   "Edgeworth first-order distortion O(gamma1/(6*sqrt(n))) ~ 0.005: "
                   "positive skew puts the observed mean in the right tail of the "
                   "symmetric permutation null, so p is systematically small and the "
                   "one-sided rejection rate lands above 0.05. Band = point 0.056 "
                   "+- ~3*MCSE (MCSE ~ 0.0034 at n_series=4000, p~0.05); width 0.020 "
                   "< distortion scale 0.032, so an Edgeworth-order distortion is "
                   "detectable. Label: trend / long-option-like."},
    {"arm": "skew_neg", "path": "permutation", "nominal": 0.05, "point": 0.044,
     "band_low": 0.034, "band_high": 0.054, "label": "INFORMED",
     "derivation": "Mirror of skew_pos: negative skew puts the observed mean in the "
                   "left tail, p systematically large, one-sided rejection rate below "
                   "0.05. Same band arithmetic (width 0.020 < 0.032). Label: "
                   "short-vol / crash-risk-like."},
    {"arm": "skew_pos", "path": "dsr", "nominal": 0.05, "point": 0.050,
     "band_low": 0.040, "band_high": 0.060, "label": "INFORMED",
     "derivation": "DSR at N=1 (SR0 = 0): DSR > 0.95 is a one-sided z > 1.645 test, "
                   "calibrated ~0.05 at the null. At SR~0 the gamma1*sr and "
                   "((gamma4-1)/4)*sr^2 denominator terms are O(1/sqrt(n)) and O(1/n) "
                   "-> inert; WO-015 t5 (excess kurtosis 6, raw 9) DSR measured 0.0502 "
                   "shows kurtosis alone does not drive distortion. The skew arms "
                   "bundle native raw kurtosis ~4.85 (milder than t5's 9), so DSR is "
                   "expected to stay calibrated; any residual distortion is bounded as "
                   "skew-dominant, not kurtosis-driven."},
    {"arm": "skew_neg", "path": "dsr", "nominal": 0.05, "point": 0.050,
     "band_low": 0.040, "band_high": 0.060, "label": "INFORMED",
     "derivation": "Same as skew_pos DSR; the mirror flips the sign of sample skew "
                   "but the psr denominator depends on gamma1*sr with sr~O(1/sqrt(n)) "
                   "near the null, so the leading term is sign-symmetric and tiny."},
    {"arm": "skew_pos", "path": "sharpe_ci", "nominal": 0.95, "point": None,
     "band_low": 0.82, "band_high": 0.96, "label": "UNINFORMED",
     "derivation": "Planted edge mu = 0.2*sigma on the skewed base -> true SR = 0.2; "
                   "coverage of ci_raw at true SR via the percentile-ratio interval. "
                   "The direction of finite-sample miscoverage under skew (block "
                   "bootstrap x skewed ratio statistic) is not pinned from first "
                   "principles, so no point prediction; band mirrors WO-015 vol_cluster "
                   "[0.82, 0.93] widened by 0.03 for honesty. Refute iff outside "
                   "[0.82, 0.96]."},
    {"arm": "skew_neg", "path": "sharpe_ci", "nominal": 0.95, "point": None,
     "band_low": 0.82, "band_high": 0.96, "label": "UNINFORMED",
     "derivation": "Same as skew_pos Sharpe CI; mirror arm tests two-sidedness of the "
                   "same statement."},
]


def _skew21_run_cell(arm, path, n_series, n_perm=WO021_N_PERM,
                     n_boot=WO021_N_BOOT_DIAGNOSTIC):
    """Run one WO-021 cell; returns the result dict (no checkpoint I/O)."""
    arm_idx = WO021_ARMS.index(arm)
    path_idx = WO021_PATHS.index(path)
    namespace_seed = WO021_MASTER + 1000 * path_idx + 100 * arm_idx
    children = np.random.SeedSequence(namespace_seed).spawn(n_series)
    hits = 0
    nan_count = 0
    for child in children:
        data_seed = int(child.generate_state(1)[0])
        aux_seed = int(child.spawn(1)[0].generate_state(1)[0])
        if path == "permutation":
            r = _skew21_generator(arm, WO021_N_OBS, data_seed, WO021_SIGMA)
            res = evaluate_mean(r, _skew21_prereg("mean", aux_seed), n_perm, n_boot)
            if math.isnan(res.corrected_p):
                nan_count += 1
            elif res.corrected_p <= WO021_ALPHA:
                hits += 1
        elif path == "dsr":
            # Amendment 2026-12-15 pattern: direct dsr.py computation at N=1,
            # diagnostic bootstrap CI not tallied.
            r = _skew21_generator(arm, WO021_N_OBS, data_seed, WO021_SIGMA)
            d = _skew21_dsr_direct(r)
            if d is None or math.isnan(d):
                nan_count += 1
            elif d > 0.95:
                hits += 1
        elif path == "sharpe_ci":
            r = _skew21_generator(arm, WO021_N_OBS, data_seed, WO021_SIGMA) + WO021_CI_MU
            res = evaluate_sharpe(r, _skew21_prereg("sharpe", aux_seed),
                                  trial_sharpes=None, n_boot=n_boot)
            if (res.ci_raw_low is None or res.ci_raw_high is None
                    or math.isnan(res.ci_raw_low) or math.isnan(res.ci_raw_high)):
                nan_count += 1
            elif res.ci_raw_low <= WO021_CI_TRUE_SHARPE <= res.ci_raw_high:
                hits += 1
        else:
            raise ValueError(f"unknown WO-021 path: {path}")
    measured = hits / n_series
    return {
        "arm": arm,
        "path": path,
        "measured": measured,
        "hits": hits,
        "nan_count": nan_count,
        "n_series": n_series,
        "n_obs": WO021_N_OBS,
        "sigma": WO021_SIGMA,
        "alpha": WO021_ALPHA,
        "n_perm": n_perm if path == "permutation" else None,
        "n_boot": n_boot,
        "master_seed": WO021_MASTER,
        "namespace_seed": namespace_seed,
        "seeding": "SeedSequence(master+1000*path_idx+100*arm_idx).spawn(n_series); "
                   "data seed=generate_state, aux seed=child.spawn(1)",
        "mc_se_at_measured": math.sqrt(measured * (1.0 - measured) / n_series),
        "arm_settings": _skew21_arm_settings(arm),
        "true_sharpe_ci_arm": (WO021_CI_TRUE_SHARPE) if path == "sharpe_ci" else None,
        "dsr_path": "direct dsr.py at N=1, null-theoretical trial_sr_std=1/sqrt(n-1)"
                    if path == "dsr" else None,
    }


def run_skew_validation(out_dir=RESULTS_DIR, unbound=False, pilot=False, repo="."):
    """WO-021 skewed-null runner. Pilot: 20 series/cell, checkpoints only,
    returns (summary_dict, None). Full: bound artifact + 6 checkpoints."""
    start_time = datetime.now(timezone.utc)
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    start_fields = binding_fields(repo)
    start_sha = start_fields["git_sha"]

    cells = []
    for arm in WO021_ARMS:
        for path in WO021_PATHS:
            n_series = WO021_PILOT_N if pilot else WO021_COUNTS[path]
            n_boot = WO021_N_BOOT_CI if path == "sharpe_ci" else WO021_N_BOOT_DIAGNOSTIC
            ct0 = time.time()
            cell = _skew21_run_cell(arm, path, n_series, n_perm=WO021_N_PERM,
                                    n_boot=n_boot)
            cell["wall_clock_seconds"] = time.time() - ct0
            cell["pilot"] = bool(pilot)
            ckpt_name = f"wo021_pilot_{arm}_{path}" if pilot else f"wo021_{arm}_{path}"
            _ckpt(out_dir, ckpt_name, cell)
            cells.append(cell)
            proj = ""
            if pilot:
                proj = (f" projected_full_s="
                        f"{cell['wall_clock_seconds'] * WO021_COUNTS[path] / n_series:.1f}")
            print(f"[wo021{'/pilot' if pilot else ''}/{arm}/{path}] "
                  f"n={n_series} measured={cell['measured']:.4f} "
                  f"nan={cell['nan_count']} wall={cell['wall_clock_seconds']:.1f}s{proj}")

    end_time = datetime.now(timezone.utc)
    wall_clock = time.time() - t0
    end_sha, end_dirty, end_untracked = git_info(repo)
    if end_sha != start_sha:
        raise RuntimeError(f"HEAD changed during run: {start_sha} -> {end_sha}; "
                           "binding integrity broken")
    if end_dirty != start_fields["dirty"] or end_untracked != start_fields["untracked_files"]:
        raise RuntimeError("Tree cleanliness changed during run; binding integrity broken")

    if pilot:
        projection = {
            f"{c['arm']}/{c['path']}":
                c["wall_clock_seconds"] * WO021_COUNTS[c["path"]] / c["n_series"]
            for c in cells
        }
        summary = {
            "pilot": True, "cells": cells,
            "projected_full_wall_seconds_per_cell": projection,
            "projected_full_wall_seconds_total": sum(projection.values()),
            "wall_clock_seconds": wall_clock,
            "binding_status": "UNBOUND" if unbound else "BOUND",
            "git_sha": start_sha,
        }
        return summary, None

    final = dict(start_fields)
    final.update({
        "convention": "WO-021 skew validation: one-sided permutation corrected_p<=0.05; "
                      "DSR>0.95 at N=1 via dsr.py directly (null-theoretical); "
                      "Sharpe CI coverage of ci_raw at true SR=0.2 (mu=0.2*sigma planted)",
        "registered_predictions": WO021_REGISTERED_PREDICTIONS,
        "cells": cells,
        "settings": {
            "arms": list(WO021_ARMS),
            "paths": list(WO021_PATHS),
            "counts_per_arm": dict(WO021_COUNTS),
            "pilot_n": WO021_PILOT_N,
            "n_obs": WO021_N_OBS,
            "sigma": WO021_SIGMA,
            "alpha": WO021_ALPHA,
            "n_perm": WO021_N_PERM,
            "n_boot_diagnostic": WO021_N_BOOT_DIAGNOSTIC,
            "n_boot_ci": WO021_N_BOOT_CI,
            "master_seed": WO021_MASTER,
            "ci_mu": WO021_CI_MU,
            "ci_true_sharpe": WO021_CI_TRUE_SHARPE,
            "gamma1": WO021_GAMMA1,
            "dsr_path": "direct dsr.py at N=1, null-theoretical trial_sr_std=1/sqrt(n-1)",
        },
        "start_time_utc": start_time.strftime("%Y%m%dT%H%M%SZ"),
        "end_time_utc": end_time.strftime("%Y%m%dT%H%M%SZ"),
        "wall_clock_seconds": wall_clock,
        "unbound": bool(unbound),
        "binding_status": "UNBOUND" if unbound else "BOUND",
        "pilot": False,
    })
    ts = end_time.strftime("%Y%m%dT%H%M%SZ")
    path = os.path.join(out_dir, f"selfvalidation_wo021_{ts}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(final, f, sort_keys=True, indent=2)
    return final, path


WO036_MASTER = 20261229
WO036_SIGMA = 0.01
WO036_ALPHA = 0.05
WO036_CASES = (("regime_shift", 1000), ("skew_ar", 1000), ("skew_ar", 250))
WO036_PATHS = ("permutation", "dsr", "sharpe_ci")
WO036_COUNTS = {"permutation": 2000, "dsr": 20000, "sharpe_ci": 2000}
WO036_PILOT_N = 20
WO036_N_PERM = 999
WO036_N_BOOT_DIAGNOSTIC = 99
WO036_N_BOOT_CI = 999
WO036_CI_MU = 0.002
WO036_CI_TRUE_SHARPE = WO036_CI_MU / WO036_SIGMA
WO036_REGIME_SIGMA_LOW = 0.005
WO036_REGIME_SIGMA_HIGH = 0.02
WO036_REGIME_P_STAY = 0.98
WO036_SKEW_AR_PHI = 0.3
WO036_SKEW_AR_GAMMA1 = -1.0
WO036_SKEW_AR_BURN_IN = 100


def regime_shift(n, seed, sigma=WO036_SIGMA,
                 sigma_low=WO036_REGIME_SIGMA_LOW,
                 sigma_high=WO036_REGIME_SIGMA_HIGH,
                 p_stay=WO036_REGIME_P_STAY):
    """Zero-mean two-state symmetric Markov volatility null.

    States {0, 1} have volatilities sigma_low, sigma_high with stay prob
    p_stay and stationary distribution (0.5, 0.5), standardized so
    unconditional SD is sigma. Signs are iid +-1 independent of magnitudes.
    """
    scale = sigma / math.sqrt(0.5 * (sigma_low * sigma_low + sigma_high * sigma_high))
    s_low = sigma_low * scale
    s_high = sigma_high * scale
    rng = np.random.default_rng(seed)
    state = 1 if rng.random() < 0.5 else 0
    u = rng.random(n)
    z = rng.normal(0.0, 1.0, size=n)
    out = np.empty(n, dtype=float)
    out[0] = (s_high if state else s_low) * z[0]
    for i in range(1, n):
        if u[i] >= p_stay:
            state = 1 - state
        out[i] = (s_high if state else s_low) * z[i]
    return out


def skew_ar(n, seed, sigma=WO036_SIGMA, phi=WO036_SKEW_AR_PHI,
            gamma1=WO036_SKEW_AR_GAMMA1, burn_in=WO036_SKEW_AR_BURN_IN):
    """Zero-mean skewed AR(1) null preserving exact marginal skew gamma1 and SD sigma.

    X_t = phi * X_{t-1} + eta_t with iid standardized-lognormal innovations eta_t
    having SD sigma*sqrt(1-phi^2) and skew gamma1*(1-phi^3)/(1-phi^2)^(3/2),
    initialized with a burn-in of `burn_in` periods.
    """
    sigma_eta = sigma * math.sqrt(1.0 - phi * phi)
    gamma1_eta = gamma1 * (1.0 - phi ** 3) / ((1.0 - phi * phi) ** 1.5)
    total = n + burn_in
    eta = skew_lognormal(total, seed, sigma_eta, gamma1_eta)
    x = np.empty(total, dtype=float)
    x[0] = eta[0]
    for i in range(1, total):
        x[i] = phi * x[i - 1] + eta[i]
    return x[burn_in:]


def _wo036_arm_settings(arm, n_obs):
    if arm == "regime_shift":
        return {
            "generator": "regime_shift",
            "sigma_low": WO036_REGIME_SIGMA_LOW,
            "sigma_high": WO036_REGIME_SIGMA_HIGH,
            "p_stay": WO036_REGIME_P_STAY,
            "sigma_basis": "unconditional_marginal_sd",
            "n_obs": n_obs,
        }
    if arm == "skew_ar":
        return {
            "generator": "skew_ar",
            "phi": WO036_SKEW_AR_PHI,
            "gamma1": WO036_SKEW_AR_GAMMA1,
            "burn_in": WO036_SKEW_AR_BURN_IN,
            "skew_basis": "exact_marginal_skew_preserved",
            "sigma_basis": "unconditional_marginal_sd",
            "n_obs": n_obs,
        }
    raise ValueError(f"unknown WO-036 arm: {arm}")


def _wo036_generator(arm, n, seed, sigma):
    if arm == "regime_shift":
        return regime_shift(n, seed, sigma)
    if arm == "skew_ar":
        return skew_ar(n, seed, sigma)
    raise ValueError(f"unknown WO-036 arm: {arm}")


def _wo036_prereg(metric, aux_seed):
    return PreReg(
        run_id="wo036", created_utc="2026-01-01T00:00:00Z", hypothesis="h",
        metric=metric, minimum_effect=0.0, alpha=WO036_ALPHA,
        n_candidates_tried=1, n_trials=1,
        seeds={"data": int(aux_seed), "permutation": int(aux_seed),
               "split": int(aux_seed)},
        split_scheme="x", bars={"ci_level": 0.95},
        code_version={"git_sha": "a", "dirty": False},
    )


def _wo036_dsr_direct(r):
    """DSR at N=1 via dsr.py directly (WO-015/021 pattern)."""
    stats = sharpe_stats(r)
    n_obs = stats["n_obs"]
    trial_sr_std = math.sqrt(1.0 / (n_obs - 1)) if n_obs > 1 else 0.0
    return dsr(stats["sr"], n_obs, stats["skew"], stats["kurtosis"], 1, trial_sr_std)


# Registered in Phase A before any run (Puck Phase A PASS).
WO036_REGISTERED_PREDICTIONS = [
    {"arm": "regime_shift", "n_obs": 1000, "path": "permutation", "nominal": 0.05,
     "point": 0.050, "band_low": 0.035, "band_high": 0.065, "label": "INFORMED",
     "derivation": "Conditional on {sigma_tilde_s_t}, signs of X_t = sigma_tilde_s_t * eps_t "
                   "are iid +-1 independent of magnitudes; sign-flip permutation null is exact "
                   "(alpha = 0.050, MCSE ~ 0.0049 at n_series=2000, band +- 3*MCSE)."},
    {"arm": "regime_shift", "n_obs": 1000, "path": "dsr", "nominal": 0.05,
     "point": 0.050, "band_low": 0.040, "band_high": 0.060, "label": "INFORMED",
     "derivation": "Zero return autocorrelation (Var(Xbar) = sigma^2/n), gamma1 = 0, raw "
                   "kurtosis ~ 5.34 (milder than WO-015 t5 raw kurtosis 9 which measured 0.0502). "
                   "At N=1, SR_hat ~ O(1/sqrt(n)) so kurtosis term in psr() is O(1/n) and inert."},
    {"arm": "regime_shift", "n_obs": 1000, "path": "sharpe_ci", "nominal": 0.95,
     "point": None, "band_low": 0.78, "band_high": 0.93, "label": "UNINFORMED",
     "derivation": "Returns are uncorrelated so _auto_block_length selects short blocks, missing "
                   "50-period regime persistence (16:1 variance ratio); sample sigma_hat varies "
                   "strongly across ~20 regimes/series, causing undercoverage below 0.95 "
                   "(paralleling WO-015 vol_cluster 0.8915). Exact finite-sample coverage of "
                   "auto-block percentile-ratio CI is not pinned from first principles."},
    {"arm": "skew_ar", "n_obs": 1000, "path": "permutation", "nominal": 0.05,
     "point": 0.118, "band_low": 0.096, "band_high": 0.140, "label": "INFORMED",
     "derivation": "AR(1) phi=0.3 inflates Var(Xbar) by (1+phi)/(1-phi) = 1.8571 (SE x 1.3628), "
                   "giving normal-theory base FPR 1 - Phi(1.64485/1.36277) = 0.1137. Johnson (1978) "
                   "Edgeworth self-normalized skew term -(gamma1_eta/(6*sqrt(n)))*(2*z_eff^2+1)*phi(z_eff) "
                   "with gamma1_eta=-1.1209, n=1000 adds +0.0045 -> 0.1182 (MCSE ~ 0.0072, band +- 3*MCSE)."},
    {"arm": "skew_ar", "n_obs": 1000, "path": "dsr", "nominal": 0.05,
     "point": 0.114, "band_low": 0.100, "band_high": 0.128, "label": "INFORMED",
     "derivation": "dsr.py uses iid Wald SE, so AR(1) phi=0.3 variance inflation (1.8571x) yields "
                   "base rate 1 - Phi(1.64485/1.36277) = 0.1137. Unlike permutation, psr() denominator "
                   "sqrt(1 - gamma3*SR + ((gamma4-1)/4)*SR^2) already incorporates the Mertens/Johnson "
                   "first-order skew adjustment (as in WO-021 skew_neg 0.0498), leaving AR(1) inflation dominant."},
    {"arm": "skew_ar", "n_obs": 1000, "path": "sharpe_ci", "nominal": 0.95,
     "point": None, "band_low": 0.85, "band_high": 0.95, "label": "UNINFORMED",
     "derivation": "Combines AR(1) phi=0.3 block-bootstrap undercoverage (0.92-0.93 in Phase B) with "
                   "negative skew (0.9420 in WO-021); exact interaction with automatic block length "
                   "on the ratio statistic is not pinned from first principles."},
    {"arm": "skew_ar", "n_obs": 250, "path": "permutation", "nominal": 0.05,
     "point": 0.123, "band_low": 0.095, "band_high": 0.150, "label": "INFORMED",
     "derivation": "Same AR(1) base rate 0.1137 (n_eff ~ 134.6); Johnson (1978) skew term scales as "
                   "1/sqrt(n) and doubles to +0.0089 -> 0.1226 at n=250 (band +- 3*MCSE plus small-n "
                   "higher-order Edgeworth allowance)."},
    {"arm": "skew_ar", "n_obs": 250, "path": "dsr", "nominal": 0.05,
     "point": 0.112, "band_low": 0.095, "band_high": 0.130, "label": "INFORMED",
     "derivation": "Same AR(1) base rate 0.1137, with mild finite-sample attenuation (~ -0.002) from "
                   "((gamma4-1)/4)*SR^2 and downward sample-variance/phi_hat bias at n=250 (n_eff ~ 134.6)."},
    {"arm": "skew_ar", "n_obs": 250, "path": "sharpe_ci", "nominal": 0.95,
     "point": None, "band_low": 0.80, "band_high": 0.95, "label": "UNINFORMED",
     "derivation": "Small-n (n_eff ~ 135) exposure of circular block-bootstrap percentile-ratio CI "
                   "under AR(1) phi=0.3 and gamma1 = -1.0; fewer blocks and skewed ratio statistic "
                   "widen expected undercoverage range."},
]


def _wo036_run_cell(arm, n_obs, path, n_series, n_perm=WO036_N_PERM,
                    n_boot=WO036_N_BOOT_DIAGNOSTIC):
    """Run one WO-036 cell; returns the result dict (no checkpoint I/O)."""
    case_idx = WO036_CASES.index((arm, n_obs))
    path_idx = WO036_PATHS.index(path)
    namespace_seed = WO036_MASTER + 1000 * path_idx + 100 * case_idx
    children = np.random.SeedSequence(namespace_seed).spawn(n_series)
    hits = 0
    nan_count = 0
    for child in children:
        data_seed = int(child.generate_state(1)[0])
        aux_seed = int(child.spawn(1)[0].generate_state(1)[0])
        if path == "permutation":
            r = _wo036_generator(arm, n_obs, data_seed, WO036_SIGMA)
            res = evaluate_mean(r, _wo036_prereg("mean", aux_seed), n_perm, n_boot)
            if math.isnan(res.corrected_p):
                nan_count += 1
            elif res.corrected_p <= WO036_ALPHA:
                hits += 1
        elif path == "dsr":
            r = _wo036_generator(arm, n_obs, data_seed, WO036_SIGMA)
            d = _wo036_dsr_direct(r)
            if d is None or math.isnan(d):
                nan_count += 1
            elif d > 0.95:
                hits += 1
        elif path == "sharpe_ci":
            r = _wo036_generator(arm, n_obs, data_seed, WO036_SIGMA) + WO036_CI_MU
            res = evaluate_sharpe(r, _wo036_prereg("sharpe", aux_seed),
                                  trial_sharpes=None, n_boot=n_boot)
            if (res.ci_raw_low is None or res.ci_raw_high is None
                    or math.isnan(res.ci_raw_low) or math.isnan(res.ci_raw_high)):
                nan_count += 1
            elif res.ci_raw_low <= WO036_CI_TRUE_SHARPE <= res.ci_raw_high:
                hits += 1
        else:
            raise ValueError(f"unknown WO-036 path: {path}")
    measured = hits / n_series
    pred = next(p for p in WO036_REGISTERED_PREDICTIONS
                if p["arm"] == arm and p["n_obs"] == n_obs and p["path"] == path)
    in_band = pred["band_low"] <= measured <= pred["band_high"]
    return {
        "arm": arm,
        "n_obs": n_obs,
        "path": path,
        "measured": measured,
        "hits": hits,
        "nan_count": nan_count,
        "n_series": n_series,
        "sigma": WO036_SIGMA,
        "alpha": WO036_ALPHA,
        "n_perm": n_perm if path == "permutation" else None,
        "n_boot": n_boot,
        "master_seed": WO036_MASTER,
        "namespace_seed": namespace_seed,
        "seeding": "SeedSequence(master+1000*path_idx+100*case_idx).spawn(n_series); "
                   "data seed=generate_state, aux seed=child.spawn(1)",
        "mc_se_at_measured": math.sqrt(measured * (1.0 - measured) / n_series),
        "arm_settings": _wo036_arm_settings(arm, n_obs),
        "true_sharpe_ci_arm": WO036_CI_TRUE_SHARPE if path == "sharpe_ci" else None,
        "dsr_path": "direct dsr.py at N=1, null-theoretical trial_sr_std=1/sqrt(n-1)"
                    if path == "dsr" else None,
        "registered_point": pred["point"],
        "registered_band": [pred["band_low"], pred["band_high"]],
        "prediction_label": pred["label"],
        "verdict": "HIT" if in_band else "MISS",
    }


def run_wo036_validation(out_dir=RESULTS_DIR, unbound=False, pilot=False, repo="."):
    """WO-036 widening II runner (regime_shift + skew_ar). Pilot: 20 series/cell."""
    start_time = datetime.now(timezone.utc)
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    start_fields = binding_fields(repo)
    start_sha = start_fields["git_sha"]

    cells = []
    for arm, n_obs in WO036_CASES:
        for path in WO036_PATHS:
            n_series = WO036_PILOT_N if pilot else WO036_COUNTS[path]
            n_boot = WO036_N_BOOT_CI if path == "sharpe_ci" else WO036_N_BOOT_DIAGNOSTIC
            ct0 = time.time()
            cell = _wo036_run_cell(arm, n_obs, path, n_series, n_perm=WO036_N_PERM,
                                   n_boot=n_boot)
            cell["wall_clock_seconds"] = time.time() - ct0
            cell["pilot"] = bool(pilot)
            ckpt_name = (f"wo036_pilot_{arm}_n{n_obs}_{path}" if pilot
                         else f"wo036_{arm}_n{n_obs}_{path}")
            _ckpt(out_dir, ckpt_name, cell)
            cells.append(cell)
            proj = ""
            if pilot:
                proj = (f" projected_full_s="
                        f"{cell['wall_clock_seconds'] * WO036_COUNTS[path] / n_series:.1f}")
            print(f"[wo036{'/pilot' if pilot else ''}/{arm}/n{n_obs}/{path}] "
                  f"n={n_series} measured={cell['measured']:.4f} "
                  f"verdict={cell['verdict']} nan={cell['nan_count']} "
                  f"wall={cell['wall_clock_seconds']:.1f}s{proj}")

    end_time = datetime.now(timezone.utc)
    wall_clock = time.time() - t0
    end_sha, end_dirty, end_untracked = git_info(repo)
    if end_sha != start_sha:
        raise RuntimeError(f"HEAD changed during run: {start_sha} -> {end_sha}; "
                           "binding integrity broken")
    if end_dirty != start_fields["dirty"] or end_untracked != start_fields["untracked_files"]:
        raise RuntimeError("Tree cleanliness changed during run; binding integrity broken")

    if pilot:
        projection = {
            f"{c['arm']}/n{c['n_obs']}/{c['path']}":
                c["wall_clock_seconds"] * WO036_COUNTS[c["path"]] / c["n_series"]
            for c in cells
        }
        summary = {
            "pilot": True, "cells": cells,
            "projected_full_wall_seconds_per_cell": projection,
            "projected_full_wall_seconds_total": sum(projection.values()),
            "wall_clock_seconds": wall_clock,
            "binding_status": "UNBOUND" if unbound else "BOUND",
            "git_sha": start_sha,
        }
        return summary, None

    hits_in_band = sum(1 for c in cells if c["verdict"] == "HIT")
    misses_in_band = len(cells) - hits_in_band
    final = dict(start_fields)
    final.update({
        "convention": "WO-036 widening II validation: one-sided permutation corrected_p<=0.05; "
                      "DSR>0.95 at N=1 via dsr.py directly (null-theoretical); "
                      "Sharpe CI coverage of ci_raw at true SR=0.2 (mu=0.2*sigma planted)",
        "registered_predictions": WO036_REGISTERED_PREDICTIONS,
        "cells": cells,
        "hits_in_band": hits_in_band,
        "misses_in_band": misses_in_band,
        "settings": {
            "cases": [{"arm": a, "n_obs": n} for a, n in WO036_CASES],
            "paths": list(WO036_PATHS),
            "counts_per_arm": dict(WO036_COUNTS),
            "pilot_n": WO036_PILOT_N,
            "sigma": WO036_SIGMA,
            "alpha": WO036_ALPHA,
            "n_perm": WO036_N_PERM,
            "n_boot_diagnostic": WO036_N_BOOT_DIAGNOSTIC,
            "n_boot_ci": WO036_N_BOOT_CI,
            "master_seed": WO036_MASTER,
            "ci_mu": WO036_CI_MU,
            "ci_true_sharpe": WO036_CI_TRUE_SHARPE,
            "regime_sigma_low": WO036_REGIME_SIGMA_LOW,
            "regime_sigma_high": WO036_REGIME_SIGMA_HIGH,
            "regime_p_stay": WO036_REGIME_P_STAY,
            "skew_ar_phi": WO036_SKEW_AR_PHI,
            "skew_ar_gamma1": WO036_SKEW_AR_GAMMA1,
            "skew_ar_burn_in": WO036_SKEW_AR_BURN_IN,
            "dsr_path": "direct dsr.py at N=1, null-theoretical trial_sr_std=1/sqrt(n-1)",
        },
        "start_time_utc": start_time.strftime("%Y%m%dT%H%M%SZ"),
        "end_time_utc": end_time.strftime("%Y%m%dT%H%M%SZ"),
        "wall_clock_seconds": wall_clock,
        "unbound": bool(unbound),
        "binding_status": "UNBOUND" if unbound else "BOUND",
        "pilot": False,
    })
    ts = end_time.strftime("%Y%m%dT%H%M%SZ")
    path = os.path.join(out_dir, f"selfvalidation_wo036_{ts}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(final, f, sort_keys=True, indent=2)
    return final, path


def main():
    parser = argparse.ArgumentParser(description="Self-validation v3 runner (hash-bound)")
    parser.add_argument("--unbound", action="store_true",
                        help="Run on a non-clean tree; artifact labeled UNBOUND")
    parser.add_argument("--out-dir", default=RESULTS_DIR, help="Output directory")
    parser.add_argument("--n-strategies", type=int, default=2000)
    parser.add_argument("--n-obs", type=int, default=1000)
    parser.add_argument("--n-perm", type=int, default=999)
    parser.add_argument("--n-boot", type=int, default=999)
    parser.add_argument("--n-series", type=int, default=1000)
    parser.add_argument("--master", type=int, default=20261125)
    parser.add_argument("--sigma", type=float, default=0.01)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--widening", action="store_true",
                        help="WO-015 widening runner instead of run_validation")
    parser.add_argument("--skew", action="store_true",
                        help="WO-021 skewed-null runner instead of run_validation")
    parser.add_argument("--wo036", action="store_true",
                        help="WO-036 widening II runner (regime_shift + skew_ar)")
    parser.add_argument("--pilot", action="store_true",
                        help="WO-015/WO-016/WO-021/WO-036 pilot (20 series/cell, checkpoints only)")
    parser.add_argument("--power-grid", action="store_true",
                        help="WO-016 power-grid runner instead of run_validation")
    args = parser.parse_args()

    repo = "."
    # Enforce clean tree unless --unbound
    start_sha, start_dirty, start_untracked = enforce_clean_tree(
        allow_unbound=args.unbound, repo=repo
    )

    if args.power_grid:
        final, path = run_power_grid_validation(
            out_dir=args.out_dir, unbound=args.unbound, pilot=args.pilot, repo=repo,
        )
        if args.pilot:
            print(f"pilot projected_full_wall_seconds_total: "
                  f"{final['projected_full_wall_seconds_total']:.1f}")
            for kk, vv in final["projected_full_wall_seconds_per_cell"].items():
                print(f"  {kk}: {vv:.1f}s")
        else:
            print(path)
            print(f"binding_status: {final['binding_status']}")
            print(f"git_sha: {final['git_sha']}")
            print(f"dirty: {final['dirty']}")
            print(f"wall_clock_seconds: {final['wall_clock_seconds']:.1f}")
            print(f"hits: {final['hits']}/24 misses: {final['misses']}")
            ok, reason = verify_binding(final, repo)
            print(f"binding verification: {'PASS' if ok else 'FAIL'} - {reason}")
        return
    if args.widening:
        final, path = run_widening_validation(
            out_dir=args.out_dir, unbound=args.unbound, pilot=args.pilot, repo=repo,
        )
        if args.pilot:
            print(f"pilot projected_full_wall_seconds_total: "
                  f"{final['projected_full_wall_seconds_total']:.1f}")
            for k, v in final["projected_full_wall_seconds_per_cell"].items():
                print(f"  {k}: {v:.1f}s")
        else:
            print(path)
            print(f"binding_status: {final['binding_status']}")
            print(f"git_sha: {final['git_sha']}")
            print(f"dirty: {final['dirty']}")
            print(f"wall_clock_seconds: {final['wall_clock_seconds']:.1f}")
            ok, reason = verify_binding(final, repo)
            print(f"binding verification: {'PASS' if ok else 'FAIL'} - {reason}")
        return
    if args.pilot and not (args.widening or args.power_grid or args.skew or args.wo036):
        parser.error("--pilot requires --widening or --power-grid or --skew or --wo036")

    if args.wo036:
        final, path = run_wo036_validation(
            out_dir=args.out_dir, unbound=args.unbound, pilot=args.pilot, repo=repo,
        )
        if args.pilot:
            print(f"pilot projected_full_wall_seconds_total: "
                  f"{final['projected_full_wall_seconds_total']:.1f}")
            for kk, vv in final["projected_full_wall_seconds_per_cell"].items():
                print(f"  {kk}: {vv:.1f}s")
        else:
            print(path)
            print(f"binding_status: {final['binding_status']}")
            print(f"git_sha: {final['git_sha']}")
            print(f"dirty: {final['dirty']}")
            print(f"wall_clock_seconds: {final['wall_clock_seconds']:.1f}")
            print(f"hits_in_band: {final['hits_in_band']}/9 misses_in_band: {final['misses_in_band']}")
            ok, reason = verify_binding(final, repo)
            print(f"binding verification: {'PASS' if ok else 'FAIL'} - {reason}")
        return

    if args.skew:
        final, path = run_skew_validation(
            out_dir=args.out_dir, unbound=args.unbound, pilot=args.pilot, repo=repo,
        )
        if args.pilot:
            print(f"pilot projected_full_wall_seconds_total: "
                  f"{final['projected_full_wall_seconds_total']:.1f}")
            for kk, vv in final["projected_full_wall_seconds_per_cell"].items():
                print(f"  {kk}: {vv:.1f}s")
        else:
            print(path)
            print(f"binding_status: {final['binding_status']}")
            print(f"git_sha: {final['git_sha']}")
            print(f"dirty: {final['dirty']}")
            print(f"wall_clock_seconds: {final['wall_clock_seconds']:.1f}")
            ok, reason = verify_binding(final, repo)
            print(f"binding verification: {'PASS' if ok else 'FAIL'} - {reason}")
        return

    final, path = run_validation(
        out_dir=args.out_dir,
        unbound=args.unbound,
        n_strategies=args.n_strategies,
        n_obs=args.n_obs,
        n_perm=args.n_perm,
        n_boot=args.n_boot,
        n_series=args.n_series,
        master=args.master,
        sigma=args.sigma,
        alpha=args.alpha,
        repo=repo,
    )

    print(path)
    print(f"binding_status: {final['binding_status']}")
    print(f"git_sha: {final['git_sha']}")
    print(f"dirty: {final['dirty']}")
    print(f"wall_clock_seconds: {final['wall_clock_seconds']:.1f}")


if __name__ == "__main__":
    main()
