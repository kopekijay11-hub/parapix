"""White (2000) Reality Check and Hansen (2005) SPA test for best-of-N candidates.

Implements:
- Stationary bootstrap resampling of Politis & Romano (1994), "The Stationary
  Bootstrap", Journal of the American Statistical Association, 89(428), 1303-1313.
  Resamples common time indices across all N candidate series (preserving
  cross-sectional dependence) with geometric block lengths of mean ``block_length``
  (restart probability ``q = 1 / block_length``).
- White (2000) Reality Check for Data Snooping, Econometrica, 68(5), 1097-1126:
  Relative performance ``f_{k,t} = r_{k,t} - r_{0,t}`` (benchmark ``r_{0,t} = 0``
  if omitted). Test statistic ``V_RC = max_k sqrt(T) * mean(f_k)``. Bootstrap
  replications centered at the sample mean (Least Favorable Configuration,
  ``mu_k = 0``): ``V_RC,b* = max_k sqrt(T) * (mean(f_k,b*) - mean(f_k))``.
  P-value ``p_RC = (1/B) * sum_b 1{V_RC,b* > V_RC}``.
- Hansen (2005) Superior Predictive Ability (SPA) test, Journal of Business &
  Economic Statistics, 23(4), 365-380:
  Studentized test statistic ``T_SPA = max(0, max_k sqrt(T) * mean(f_k) / omega_k)``
  where ``omega_k^2 = (1/B) * sum_b (sqrt(T) * (mean(f_k,b*) - mean(f_k)))^2``
  is the bootstrap variance estimator (eq. 5). Consistent centering (eq. 6-8):
  ``mu_k^c = mean(f_k) * 1{sqrt(T) * mean(f_k) / omega_k <= -sqrt(2 * log(log(T)))}``,
  yielding centered bootstrap means ``Z_{k,b}* = mean(f_k,b*) - mean(f_k) + mu_k^c``
  and ``T_SPA,b* = max(0, max_k sqrt(T) * Z_{k,b}* / omega_k)``.
  P-value ``p_SPA = (1/B) * sum_b 1{T_SPA,b* > T_SPA}`` (1.0 when ``T_SPA == 0``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from parapix.bootstrap import _auto_block_length

MIN_OBS = 10
DEFAULT_N_BOOT = 1999
DEFAULT_SEED = 20261217


@dataclass(frozen=True)
class RealityCheckResult:
    """Result of White (2000) Reality Check and Hansen (2005) SPA test."""

    rc_p: float
    spa_p: float
    rc_stat: float
    spa_stat: float
    best_index: int
    best_mean: float
    n_obs: int
    n_candidates: int
    n_boot: int
    block_length: float
    seed: int


def _validate_int(value: int, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer (got {type(value).__name__})")
    iv = int(value)
    if minimum is not None and iv < minimum:
        raise ValueError(f"{name} must be at least {minimum} (got {iv})")
    return iv


def _stationary_bootstrap_means(
    f: np.ndarray,
    *,
    n_boot: int,
    block_length: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return bootstrap sample means of shape (n_boot, n_candidates)."""
    n_obs, n_candidates = f.shape
    p_new = 1.0 / block_length
    boot_means = np.empty((n_boot, n_candidates), dtype=float)
    chunk_size = 250

    for start_b in range(0, n_boot, chunk_size):
        m = min(chunk_size, n_boot - start_b)
        idx = np.empty((m, n_obs), dtype=np.intp)
        idx[:, 0] = rng.integers(0, n_obs, size=m)
        if n_obs > 1:
            u = rng.random(size=(m, n_obs - 1))
            starts = rng.integers(0, n_obs, size=(m, n_obs - 1))
            for t in range(1, n_obs):
                restart = u[:, t - 1] < p_new
                idx[:, t] = np.where(restart, starts[:, t - 1], (idx[:, t - 1] + 1) % n_obs)
        boot_means[start_b : start_b + m] = f[idx].mean(axis=1)

    return boot_means


def reality_check(
    candidates: np.ndarray | Sequence[Sequence[float]] | Sequence[float],
    benchmark: np.ndarray | Sequence[float] | None = None,
    *,
    n_boot: int = DEFAULT_N_BOOT,
    block_length: float | None = None,
    seed: int = DEFAULT_SEED,
) -> RealityCheckResult:
    """Run White (2000) Reality Check and Hansen (2005) SPA test.

    Parameters
    ----------
    candidates:
        Array-like of shape ``(n_obs, n_candidates)`` (or 1D ``(n_obs,)`` for a
        single candidate) containing per-period returns.
    benchmark:
        Optional 1D array-like of length ``n_obs`` with benchmark returns.
        If omitted, the benchmark is zero at every period.
    n_boot:
        Number of stationary bootstrap replications (default 1999).
    block_length:
        Expected block length ``b >= 1`` for Politis & Romano (1994) stationary
        bootstrap. If ``None``, selected automatically via Politis-White on the
        cross-sectional mean excess return.
    seed:
        Integer seed for ``numpy.random.default_rng`` (deterministic given seed).
    """
    arr = np.asarray(candidates, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    elif arr.ndim != 2:
        raise ValueError(
            f"candidates must be a 1D or 2D array of shape (n_obs, n_candidates), got {arr.ndim}D"
        )

    n_obs, n_candidates = arr.shape
    if n_candidates < 1:
        raise ValueError("candidates must have at least 1 candidate column")
    if n_obs < MIN_OBS:
        raise ValueError(f"candidates must have at least {MIN_OBS} observations (got {n_obs})")
    if not np.all(np.isfinite(arr)):
        raise ValueError("candidates must be finite (no NaN or inf)")

    if benchmark is not None:
        bench = np.asarray(benchmark, dtype=float)
        if bench.ndim != 1 or bench.shape[0] != n_obs:
            raise ValueError(f"benchmark must be a 1D array of length {n_obs}")
        if not np.all(np.isfinite(bench)):
            raise ValueError("benchmark must be finite (no NaN or inf)")
        f = arr - bench[:, np.newaxis]
    else:
        f = arr

    n_boot_i = _validate_int(n_boot, "n_boot", minimum=1)
    seed_i = _validate_int(seed, "seed")

    if block_length is None:
        mean_series = f.mean(axis=1)
        if float(np.std(mean_series)) > 0.0:
            bl_float, _ = _auto_block_length(mean_series)
            bl = float(min(max(bl_float, 1.0), float(n_obs)))
        else:
            bl = 1.0
    else:
        if isinstance(block_length, bool) or not isinstance(block_length, (int, float, np.number)):
            raise ValueError("block_length must be a finite number >= 1")
        bl = float(block_length)
        if not math.isfinite(bl) or bl < 1.0 or bl > float(n_obs):
            raise ValueError(f"block_length must be finite and in [1, {n_obs}] (got {bl})")

    sqrt_t = math.sqrt(float(n_obs))
    f_bar = f.mean(axis=0)
    best_index = int(np.argmax(f_bar))
    best_mean = float(f_bar[best_index])

    rng = np.random.default_rng(seed_i)
    boot_means = _stationary_bootstrap_means(f, n_boot=n_boot_i, block_length=bl, rng=rng)
    centered_boot = boot_means - f_bar[np.newaxis, :]

    # White (2000) Reality Check: LFC centering, unstudentized max
    rc_stat = float(sqrt_t * np.max(f_bar))
    rc_boot = sqrt_t * np.max(centered_boot, axis=1)
    rc_p = float(np.mean(rc_boot > rc_stat))

    # Hansen (2005) SPA: bootstrap variance estimator and consistent centering
    omega = np.sqrt(np.mean((sqrt_t * centered_boot) ** 2, axis=0))
    positive_var = omega > 0.0

    if np.any(positive_var):
        t_vals = np.zeros(n_candidates, dtype=float)
        t_vals[positive_var] = (sqrt_t * f_bar[positive_var]) / omega[positive_var]
        # Constant series with positive mean would have infinite t-stat
        pos_const = (~positive_var) & (f_bar > 0.0)
        if np.any(pos_const):
            t_vals[pos_const] = float("inf")
        spa_stat = float(max(0.0, float(np.max(t_vals))))
    else:
        spa_stat = float("inf") if best_mean > 0.0 else 0.0

    if spa_stat <= 0.0:
        spa_p = 1.0
    elif not math.isfinite(spa_stat):
        spa_p = 0.0
    else:
        # Consistent centering threshold: -sqrt(2 * log(log(T))) (Hansen 2005, eq. 6-8)
        log_log_t = math.log(math.log(max(n_obs, 16)))
        c_t = math.sqrt(2.0 * max(log_log_t, 0.0))
        mu_c = np.where(positive_var & (t_vals <= -c_t), f_bar, 0.0)
        spa_centered = centered_boot + mu_c[np.newaxis, :]
        spa_t_boot = np.zeros((n_boot_i, n_candidates), dtype=float)
        spa_t_boot[:, positive_var] = (
            sqrt_t * spa_centered[:, positive_var]
        ) / omega[np.newaxis, positive_var]
        spa_boot = np.maximum(0.0, np.max(spa_t_boot, axis=1))
        spa_p = float(np.mean(spa_boot > spa_stat))

    return RealityCheckResult(
        rc_p=rc_p,
        spa_p=spa_p,
        rc_stat=rc_stat,
        spa_stat=spa_stat,
        best_index=best_index,
        best_mean=best_mean,
        n_obs=n_obs,
        n_candidates=n_candidates,
        n_boot=n_boot_i,
        block_length=bl,
        seed=seed_i,
    )
