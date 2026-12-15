import math
from dataclasses import dataclass
from typing import Literal, Optional

from parapix.bootstrap import ci_mean, ci_sharpe
from parapix.dsr import dsr, expected_max_sharpe, sharpe_stats
from parapix.permtest import permutation_pvalue
import importlib.metadata

from parapix.prereg import PreReg, content_hash, data_fingerprint

try:
    from parapix import __version__ as _PKG_VERSION
except Exception:  # pragma: no cover
    _PKG_VERSION = "0.3.0"




# Hard floor on observations: below 10 observations the permutation
# resolution and block bootstrap cannot support an honest verdict at any
# alpha the prereg allows. (The plain layer's INSUFFICIENT_DATA threshold
# at 30 remains the presentation-level guard; this floor is only
# "cannot compute honestly at all".)
MIN_N_OBS = 10

# Fraction of exact zeros at/above which a (non-gating) warning is emitted.
ZERO_FRACTION_WARN = 0.5


def _validate_returns(returns):
    """Convert ``returns`` to a 1-D float64 array, rejecting invalid input.

    Raises ValueError naming the defect (and the count, where countable)
    for non-numeric / non-1-D input, empty input, any NaN, any infinite
    value, n_obs below MIN_N_OBS, or a constant series.
    """
    import numpy as np

    try:
        x = np.asarray(returns, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"returns must be convertible to a numeric array: {exc}"
        ) from exc
    if x.ndim != 1:
        raise ValueError(
            f"returns must be 1-D, got {x.ndim}-D array with shape {x.shape}"
        )
    if x.shape[0] == 0:
        raise ValueError("returns must be non-empty, got 0 observations")
    n_nan = int(np.isnan(x).sum())
    if n_nan:
        raise ValueError(f"returns contain {n_nan} NaN value(s)")
    n_pos_inf = int(np.isposinf(x).sum())
    n_neg_inf = int(np.isneginf(x).sum())
    if n_pos_inf or n_neg_inf:
        raise ValueError(
            f"returns contain infinite values: {n_pos_inf} +inf and "
            f"{n_neg_inf} -inf value(s) ({n_pos_inf + n_neg_inf} infinite total)"
        )
    if x.shape[0] < MIN_N_OBS:
        raise ValueError(
            f"returns have n_obs={x.shape[0]} below minimum MIN_N_OBS={MIN_N_OBS}"
        )
    if bool(np.all(x == x[0])):
        raise ValueError(
            "returns are constant (all values identical; zero variance "
            "makes Sharpe undefined and the permutation distribution "
            "degenerate)"
        )
    return x


def _zero_fraction_warning(x):
    """Non-gating warning tuple for mostly-flat series, else ()."""
    import numpy as np

    f = float(np.mean(x == 0.0)) if x.shape[0] else 0.0
    if f >= ZERO_FRACTION_WARN:
        return (
            f"zero fraction {f:.2f} >= 0.50 — series is mostly flat; "
            "check for zero-filled data gaps",
        )
    return ()


def _parapix_version():
    try:
        return importlib.metadata.version("parapix")
    except importlib.metadata.PackageNotFoundError:
        return _PKG_VERSION


@dataclass(frozen=True)
class Results:
    estimate: float
    ci_low: float
    ci_high: float
    ci_level: float
    n_obs: int
    corrected_p: float
    p_method: Literal["signflip_permutation_bonferroni", "deflated_sharpe"]
    prereg_hash: str
    p_raw: Optional[float] = None
    sr_raw: Optional[float] = None
    sr0: Optional[float] = None
    dsr: Optional[float] = None
    ci_raw_low: Optional[float] = None
    ci_raw_high: Optional[float] = None
    trial_sr_std: Optional[float] = None
    trial_sr_rule: Optional[Literal["sample", "null_theoretical"]] = None
    skew: Optional[float] = None
    kurtosis: Optional[float] = None
    warnings: tuple = ()
    data_fingerprint: Optional[str] = None
    parapix_version: Optional[str] = None


def evaluate_mean(returns, prereg: PreReg, n_perm, n_boot):
    x = _validate_returns(returns)
    if n_perm < prereg.n_candidates_tried / prereg.alpha - 1:
        raise ValueError("resolution: n_perm too small for Bonferroni")
    import numpy as np

    estimate = float(x.mean())
    ci_low, ci_high = ci_mean(
        x, prereg.bars["ci_level"], prereg.seeds["permutation"], n_boot=n_boot
    )
    p_raw = permutation_pvalue(x, prereg.seeds["permutation"], n_perm=n_perm)
    corrected_p = min(1.0, p_raw * prereg.n_candidates_tried)
    prereg_hash = content_hash(prereg)
    return Results(
        estimate=estimate,
        ci_low=ci_low,
        ci_high=ci_high,
        ci_level=prereg.bars["ci_level"],
        n_obs=int(x.shape[0]),
        corrected_p=corrected_p,
        p_method="signflip_permutation_bonferroni",
        prereg_hash=prereg_hash,
        p_raw=p_raw,
        warnings=_zero_fraction_warning(x),
        data_fingerprint=data_fingerprint(x),
        parapix_version=_parapix_version(),
    )


def evaluate_sharpe(returns, prereg: PreReg, trial_sharpes=None, n_boot: int = 1999):
    """Deflated Sharpe Ratio (DSR) evaluation.

    N comes from prereg.n_trials — never a free caller parameter.
    If trial_sharpes is given, its length must equal prereg.n_trials
    (else ValueError) and V = variance across them (ddof=1, N>1).
    If not given, V = 1 / (n_obs - 1) (null-theoretical) and
    trial_sr_rule = "null_theoretical"; if given, "sample".
    N=1: SR0 = 0 regardless.

    ``n_boot`` (default 1999, unchanged) is the bootstrap resample count for
    the Sharpe CI; a smaller value is an additive, opt-in diagnostic knob and
    does not affect the DSR / corrected_p computation.

    estimate = SR - SR0; ci_low / ci_high = ci_sharpe bounds each shifted by
    SR0 (SR0 treated as a constant). minimum_effect is in per-period Sharpe
    units on the NET-of-selection effect. At N=1 this reduces to the raw
    Sharpe evaluation.

    corrected_p = 1 - DSR (one-sided p-like quantity against H0: SR <= SR0;
    the SE is Wald, evaluated at the observed SR).

    Raw SR, raw CI, SR0, DSR all ride in provenance:
    {dsr, sr0, sr_raw, ci_raw_low, ci_raw_high, trial_sr_std,
    trial_sr_rule, p_method: "deflated_sharpe"}.

    ONE CORRECTION PER FAMILY: evaluate_mean's Bonferroni (n_candidates_tried)
    governs the mean path; DSR (n_trials) governs the Sharpe path. A prereg's
    metric selects exactly one path; nothing applies both.
    """
    import numpy as np

    x = _validate_returns(returns)
    n_obs = x.shape[0]
    n_trials = prereg.n_trials
    level = prereg.bars["ci_level"]

    stats = sharpe_stats(x)
    sr_raw = stats["sr"]
    skew = stats["skew"]
    kurt = stats["kurtosis"]

    if trial_sharpes is not None:
        ts = np.asarray(trial_sharpes, dtype=float)
        if ts.shape[0] != n_trials:
            raise ValueError("trial_sharpes length must equal prereg.n_trials")
        if n_trials > 1:
            v = float(np.var(ts, ddof=1))
        else:
            v = 0.0
        trial_sr_std = math.sqrt(v) if v > 0 else 0.0
        trial_sr_rule = "sample"
    else:
        trial_sr_std = math.sqrt(1.0 / (n_obs - 1)) if n_obs > 1 else 0.0
        trial_sr_rule = "null_theoretical"

    sr0 = 0.0 if n_trials == 1 else expected_max_sharpe(n_trials, trial_sr_std)

    estimate = sr_raw - sr0
    try:
        ci_raw_low, ci_raw_high = ci_sharpe(
            x, level, prereg.seeds["permutation"], n_boot=n_boot
        )
    except (ValueError, FloatingPointError):
        ci_raw_low = float("nan")
        ci_raw_high = float("nan")
    ci_low = ci_raw_low - sr0
    ci_high = ci_raw_high - sr0

    d = dsr(sr_raw, n_obs, skew, kurt, n_trials, trial_sr_std)
    corrected_p = 1.0 - d if not math.isnan(d) else float("nan")

    warnings = _zero_fraction_warning(x)
    if trial_sr_rule == "sample" and n_trials < 250:
        warnings = warnings + (
            "small-N sample-V: PASS conservative",
            "under sample-V at small N a PASS is conservative and a FAIL is weak evidence",
        )

    prereg_hash = content_hash(prereg)
    return Results(
        estimate=estimate,
        ci_low=ci_low,
        ci_high=ci_high,
        ci_level=level,
        n_obs=n_obs,
        corrected_p=corrected_p,
        p_method="deflated_sharpe",
        prereg_hash=prereg_hash,
        sr_raw=sr_raw,
        sr0=sr0,
        dsr=d,
        ci_raw_low=ci_raw_low,
        ci_raw_high=ci_raw_high,
        trial_sr_std=trial_sr_std,
        trial_sr_rule=trial_sr_rule,
        skew=skew,
        kurtosis=kurt,
        warnings=warnings,
        data_fingerprint=data_fingerprint(x),
        parapix_version=_parapix_version(),
    )
