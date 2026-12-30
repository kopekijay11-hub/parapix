"""Batch folder evaluation for Parapix (WO-031): ``parapix batch <folder>``.

Additive front end only: reads every ``*.csv`` in a folder (non-recursive,
sorted by name), runs each through the same evaluation as ``parapix check``
with one shared trial declaration, ranks the results by plain evidence state
and corrected p-value, and continues past individual file failures.
"""

from __future__ import annotations

import dataclasses
import math
import shlex
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from parapix import __version__
from parapix.csv_loader import CsvLoadError, load_returns_csv
from parapix.dsr import dsr
from parapix.evaluate import evaluate_mean, evaluate_sharpe
from parapix.fdr import bh_qvalues
from parapix.plain import VerdictState, plain_verdict
from parapix.prereg import PreReg, validate as validate_prereg
from parapix.reality import reality_check as compute_reality_check
from parapix.verdict import verdict

MIN_ROWS = 10
PERCENT_MEDIAN_ABS = 0.5
DEFAULT_ALPHA = 0.05
DEFAULT_CI_LEVEL = 0.95
DEFAULT_SEEDS = {"data": 20261216, "permutation": 20261217, "split": 20261218}
DEFAULT_MINIMUM_EFFECT = {"sharpe": 0.05, "mean": 0.0005}
N_BOOT = 1999
N_PERM = 9999

STATE_ORDER = {
    VerdictState.STRONG.value: 0,
    VerdictState.PROMISING.value: 1,
    VerdictState.UNDERPOWERED.value: 2,
    VerdictState.NO_EVIDENCE.value: 3,
    VerdictState.INSUFFICIENT_DATA.value: 4,
}

SUMMARY_STATES = (
    VerdictState.STRONG.value,
    VerdictState.PROMISING.value,
    VerdictState.UNDERPOWERED.value,
    VerdictState.NO_EVIDENCE.value,
    VerdictState.INSUFFICIENT_DATA.value,
    "ERROR",
)


class BatchError(Exception):
    """A plain-English batch input or usage problem (exit code 2)."""


@dataclass(frozen=True)
class BatchRow:
    """One row in the ranked batch evidence table."""

    name: str
    n_obs: int | None
    state: str
    verdict: str | None
    corrected_p: float | None
    warnings_count: int | None
    error: str | None = None
    q_value: float | None = None


@dataclass(frozen=True)
class BatchRealityCheck:
    """Joint White Reality Check / Hansen SPA result over aligned batch returns."""

    evaluated: bool
    skip_reason: str | None = None
    n_candidates: int = 0
    n_obs_aligned: int | None = None
    alignment_rule: str = "common length truncation (first N observations)"
    rc_p: float | None = None
    spa_p: float | None = None
    best_file: str | None = None
    best_mean: float | None = None
    n_boot: int | None = None
    seed: int | None = None


@dataclass
class BatchReport:
    """Complete result of ``parapix batch <folder>``."""

    folder: Path
    metric: str
    alpha: float
    minimum_effect: float
    trials: int
    search_space: str
    rows: list[BatchRow]
    counts: dict[str, int]
    evaluated_count: int
    reproduce_command: str
    correction: str = "bonferroni"
    reality_check: BatchRealityCheck | None = None

    def render(self) -> str:
        """Render the ranked evidence table, summary counts, and reproduce line."""
        is_bh = self.correction == "bh"
        metric_line = (
            f"Metric: {self.metric} | alpha: {self.alpha:g} | minimum_effect: {self.minimum_effect:g}"
        )
        if is_bh:
            metric_line += " | correction: bh"
        lines = [
            f"Parapix batch: {self.folder}",
            metric_line,
            (
                f"Trials declared once for the batch: {self.trials} "
                f"(search_space={self.search_space!r}); "
                "per-file searching beyond this declaration is not corrected for."
            ),
        ]
        if is_bh:
            lines.append(
                f"Benjamini-Hochberg (BH) FDR correction across {self.evaluated_count} evaluated "
                "file(s): controls the False Discovery Rate (FDR), NOT the Family-Wise Error Rate "
                "(FWER) that Bonferroni controls; state thresholds are applied to q-values."
            )
        lines.append("")

        p_col = "q_value" if is_bh else "corrected_p"
        headers = ["file", "n_obs", "state", "PASS/FAIL", p_col, "warnings"]
        table_rows = []
        for row in self.rows:
            n_obs_s = str(row.n_obs) if row.n_obs is not None else "-"
            verdict_s = row.verdict if row.verdict is not None else "-"
            p_s = (
                f"{row.corrected_p:.6g}"
                if row.corrected_p is not None and math.isfinite(row.corrected_p)
                else "-"
            )
            warn_s = str(row.warnings_count) if row.warnings_count is not None else "-"
            table_rows.append([row.name, n_obs_s, row.state, verdict_s, p_s, warn_s, row.error])

        widths = [len(h) for h in headers]
        for tr in table_rows:
            for idx in range(len(headers)):
                widths[idx] = max(widths[idx], len(tr[idx]))

        def _fmt_cols(cols: list[str]) -> str:
            return "  ".join(cols[i].ljust(widths[i]) for i in range(len(headers)))

        lines.append(_fmt_cols(headers))
        lines.append(_fmt_cols(["-" * w for w in widths]))
        for tr in table_rows:
            line = _fmt_cols(tr[:len(headers)])
            if tr[len(headers)]:
                line = f"{line}  error: {tr[len(headers)]}"
            lines.append(line)

        lines.append("")
        summary_parts = [f"{s}: {self.counts.get(s, 0)}" for s in SUMMARY_STATES]
        lines.append(f"Summary by state ({len(self.rows)} total): " + ", ".join(summary_parts))
        if self.reality_check is not None:
            rc = self.reality_check
            lines.append("")
            if rc.evaluated:
                assert rc.spa_p is not None and rc.rc_p is not None and rc.best_mean is not None
                if rc.spa_p <= self.alpha:
                    meaning = (
                        f"joint test rejects the null at alpha={self.alpha:g}: "
                        "the best candidate is unlikely to be pure data-snooping luck"
                    )
                else:
                    meaning = (
                        f"joint test does NOT reject the null at alpha={self.alpha:g}: "
                        f"the best-of-{rc.n_candidates} result is consistent with data-snooping luck"
                    )
                lines.append("Joint Reality Check / SPA (best-of-N across aligned folder returns):")
                lines.append(f"  alignment: {rc.alignment_rule} ({rc.n_candidates} candidates)")
                lines.append(f"  best candidate: {rc.best_file} (mean={rc.best_mean:.6g})")
                lines.append(
                    f"  White's Reality Check p = {rc.rc_p:.6g} | Hansen's SPA p = {rc.spa_p:.6g} "
                    f"(n_boot={rc.n_boot}, seed={rc.seed})"
                )
                lines.append(f"  plain meaning: {meaning}")
            else:
                lines.append(f"Joint Reality Check / SPA: {rc.skip_reason}")
        lines.append("")
        lines.append("Reproduce this run non-interactively:")
        lines.append(f"  {self.reproduce_command}")
        return "\n".join(lines) + "\n"


def _make_prereg(
    path: Path,
    *,
    metric: str,
    minimum_effect: float,
    alpha: float,
    trials: int,
    search_space: str,
    now: datetime,
) -> PreReg:
    created_utc = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    run_id = f"{path.stem or 'returns'}-{now.strftime('%Y%m%dT%H%M%SZ')}"
    return PreReg(
        run_id=run_id,
        created_utc=created_utc,
        hypothesis=f"edge in {path.name} is real ({metric})",
        metric=metric,
        minimum_effect=float(minimum_effect),
        alpha=float(alpha),
        n_candidates_tried=int(trials),
        n_trials=int(trials),
        seeds=dict(DEFAULT_SEEDS),
        split_scheme="single_series",
        bars={"ci_level": DEFAULT_CI_LEVEL},
        code_version={"parapix_version": __version__, "git_sha": None, "dirty": None},
        search_space=search_space,
    )


def _reproduce_command(
    folder: Path,
    *,
    trials: int,
    search_space: str,
    minimum_effect: float,
    alpha: float,
    metric: str,
    correction: str = "bonferroni",
    reality_check: bool = False,
) -> str:
    parts = [
        "parapix",
        "batch",
        shlex.quote(str(folder)),
        "--trials",
        str(trials),
        "--search-space",
        shlex.quote(search_space),
        "--minimum-effect",
        repr(float(minimum_effect)),
        "--alpha",
        repr(float(alpha)),
        "--metric",
        metric,
    ]
    if correction != "bonferroni":
        parts.extend(["--correction", correction])
    if reality_check:
        parts.append("--reality-check")
    parts.append("--yes")
    return " ".join(parts)


def _rank_key(row: BatchRow) -> tuple[int, float, str]:
    order = STATE_ORDER.get(row.state, 99)
    p = row.corrected_p if (row.corrected_p is not None and math.isfinite(row.corrected_p)) else float("inf")
    return (order, p, row.name)


def _batch_raw_p(res) -> float | None:
    """Pre-adjustment p for one file, for batch BH (F-01).

    Returns the p-value BEFORE any within-file multiple-testing correction, so
    that BH is applied exactly once across the batch family and never stacked
    on top of an already-adjusted p:

    - mean path: ``p_raw`` (sign-flip permutation p, pre-Bonferroni);
    - Sharpe path: the N=1 DSR p (``SR0=0``, no trial deflation), i.e. the
      pre-deflation p. ``evaluate_sharpe``'s ``corrected_p`` is deflated for
      ``n_trials`` and must not feed the batch BH.
    """
    if res.p_method == "signflip_permutation_bonferroni":
        if res.p_raw is None or not math.isfinite(res.p_raw):
            return None
        return res.p_raw
    # Sharpe path: N=1 DSR p = pre-deflation p (expected_max_sharpe(1,·) == 0).
    if (
        res.sr_raw is None
        or res.skew is None
        or res.kurtosis is None
        or res.trial_sr_std is None
    ):
        return None
    p = 1.0 - dsr(res.sr_raw, res.n_obs, res.skew, res.kurtosis, 1, res.trial_sr_std)
    return p if math.isfinite(p) else None


def run_batch(
    folder: str | Path,
    *,
    trials: int,
    search_space: str,
    minimum_effect: float | None = None,
    alpha: float = DEFAULT_ALPHA,
    metric: str = "sharpe",
    correction: str = "bonferroni",
    reality_check: bool = False,
    now: datetime | None = None,
) -> BatchReport:
    """Evaluate every ``*.csv`` in ``folder`` (non-recursive) and rank results."""
    folder_path = Path(folder)
    if not folder_path.exists():
        raise BatchError(f"folder does not exist: {folder_path}")
    if not folder_path.is_dir():
        raise BatchError(f"not a directory: {folder_path}")
    if metric not in ("sharpe", "mean"):
        raise BatchError(f"invalid metric {metric!r}; expected 'sharpe' or 'mean'")
    if correction not in ("bonferroni", "bh"):
        raise BatchError(f"invalid correction {correction!r}; expected 'bonferroni' or 'bh'")
    if trials < 1:
        raise BatchError("--trials must be at least 1")
    if not (0.0 < alpha < 1.0):
        raise BatchError("--alpha must be strictly between 0 and 1")

    eff = DEFAULT_MINIMUM_EFFECT[metric] if minimum_effect is None else float(minimum_effect)
    if not math.isfinite(eff) or eff < 0:
        raise BatchError("--minimum-effect must be finite and zero or positive")

    csv_files = sorted(
        (p for p in folder_path.iterdir() if p.is_file() and p.suffix.lower() == ".csv"),
        key=lambda p: p.name,
    )
    if not csv_files:
        raise BatchError(f"{folder_path}: no *.csv files found")

    eval_now = now or datetime.now(timezone.utc)
    rows: list[BatchRow] = []
    eval_records: list[tuple[int, PreReg, object]] = []
    loaded_series: list[tuple[str, object]] = []
    evaluated_count = 0

    for csv_path in csv_files:
        try:
            values = load_returns_csv(
                csv_path,
                quiet=True,
                label=csv_path.name,
                percent_error=(
                    "{display}: values look like percentages (median |value| = {median_abs:g}); "
                    "batch expects decimal returns"
                ),
            ).values
            prereg = _make_prereg(
                csv_path,
                metric=metric,
                minimum_effect=eff,
                alpha=alpha,
                trials=trials,
                search_space=search_space,
                now=eval_now,
            )
            validate_prereg(prereg)
            if metric == "sharpe":
                results = evaluate_sharpe(values, prereg, n_boot=N_BOOT)
            else:
                n_perm = max(N_PERM, int(math.ceil(trials / alpha)) + 1)
                results = evaluate_mean(values, prereg, n_perm=n_perm, n_boot=N_BOOT)
            v = verdict(prereg, results)
            state = plain_verdict(prereg, results)
            row_idx = len(rows)
            rows.append(
                BatchRow(
                    name=csv_path.name,
                    n_obs=results.n_obs,
                    state=state.value,
                    verdict=v["verdict"],
                    corrected_p=results.corrected_p,
                    warnings_count=len(v.get("warnings") or ()),
                )
            )
            eval_records.append((row_idx, prereg, results))
            loaded_series.append((csv_path.name, values))
            evaluated_count += 1
        except (BatchError, CsvLoadError, ValueError, OSError) as exc:
            rows.append(
                BatchRow(
                    name=csv_path.name,
                    n_obs=None,
                    state="ERROR",
                    verdict=None,
                    corrected_p=None,
                    warnings_count=None,
                    error=str(exc),
                )
            )

    if correction == "bh":
        # F-01: apply BH to each file's PRE-adjustment p-value, never to an
        # already-adjusted p. Stacking BH on Bonferroni/DSR-corrected p
        # double-corrects and yields conservative q-values (false negatives).
        finite_records = [
            (row_idx, prereg, res, raw_p)
            for (row_idx, prereg, res) in eval_records
            if (raw_p := _batch_raw_p(res)) is not None and math.isfinite(raw_p)
        ]
        if finite_records:
            qvals = bh_qvalues([raw_p for (_, _, _, raw_p) in finite_records])
            for (row_idx, prereg, res, raw_p), q_val in zip(finite_records, qvals):
                res_q = dataclasses.replace(res, corrected_p=q_val)
                v_q = verdict(prereg, res_q)
                state_q = plain_verdict(prereg, res_q)
                old = rows[row_idx]
                rows[row_idx] = BatchRow(
                    name=old.name,
                    n_obs=old.n_obs,
                    state=state_q.value,
                    verdict=v_q["verdict"],
                    corrected_p=q_val,
                    warnings_count=len(v_q.get("warnings") or ()),
                    error=old.error,
                    q_value=q_val,
                )

    rows.sort(key=_rank_key)
    counts = {s: 0 for s in SUMMARY_STATES}
    for row in rows:
        counts[row.state] = counts.get(row.state, 0) + 1

    rc_summary: BatchRealityCheck | None = None
    if reality_check:
        if len(loaded_series) < 2:
            rc_summary = BatchRealityCheck(
                evaluated=False,
                skip_reason=(
                    "skipped: need at least 2 valid return series for joint reality check "
                    f"(got {len(loaded_series)})"
                ),
                n_candidates=len(loaded_series),
            )
        else:
            import numpy as np

            lengths = [len(v) for _, v in loaded_series]
            min_len = min(lengths)
            max_len = max(lengths)
            if min_len < MIN_ROWS:
                rc_summary = BatchRealityCheck(
                    evaluated=False,
                    skip_reason=(
                        f"skipped: shortest aligned series has {min_len} observations "
                        f"(minimum {MIN_ROWS} required)"
                    ),
                    n_candidates=len(loaded_series),
                    n_obs_aligned=min_len,
                )
            else:
                aligned = np.column_stack([v[:min_len] for _, v in loaded_series])
                rc_res = compute_reality_check(
                    aligned,
                    n_boot=N_BOOT,
                    seed=DEFAULT_SEEDS["permutation"],
                )
                trunc_note = (
                    f" (truncated from max {max_len})" if min_len != max_len else ""
                )
                rc_summary = BatchRealityCheck(
                    evaluated=True,
                    n_candidates=len(loaded_series),
                    n_obs_aligned=min_len,
                    alignment_rule=f"common length truncation to first {min_len} observations{trunc_note}",
                    rc_p=rc_res.rc_p,
                    spa_p=rc_res.spa_p,
                    best_file=loaded_series[rc_res.best_index][0],
                    best_mean=rc_res.best_mean,
                    n_boot=rc_res.n_boot,
                    seed=rc_res.seed,
                )

    return BatchReport(
        folder=folder_path,
        metric=metric,
        alpha=alpha,
        minimum_effect=eff,
        trials=trials,
        search_space=search_space,
        rows=rows,
        counts=counts,
        evaluated_count=evaluated_count,
        reproduce_command=_reproduce_command(
            folder_path,
            trials=trials,
            search_space=search_space,
            minimum_effect=eff,
            alpha=alpha,
            metric=metric,
            correction=correction,
            reality_check=reality_check,
        ),
        correction=correction,
        reality_check=rc_summary,
    )
