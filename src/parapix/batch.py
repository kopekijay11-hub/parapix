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
from parapix.evaluate import evaluate_mean, evaluate_sharpe
from parapix.fdr import bh_qvalues
from parapix.plain import VerdictState, plain_verdict
from parapix.prereg import PreReg, validate as validate_prereg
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
    parts.append("--yes")
    return " ".join(parts)


def _rank_key(row: BatchRow) -> tuple[int, float, str]:
    order = STATE_ORDER.get(row.state, 99)
    p = row.corrected_p if (row.corrected_p is not None and math.isfinite(row.corrected_p)) else float("inf")
    return (order, p, row.name)


def run_batch(
    folder: str | Path,
    *,
    trials: int,
    search_space: str,
    minimum_effect: float | None = None,
    alpha: float = DEFAULT_ALPHA,
    metric: str = "sharpe",
    correction: str = "bonferroni",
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
        finite_records = [
            (row_idx, prereg, res)
            for (row_idx, prereg, res) in eval_records
            if res.corrected_p is not None and math.isfinite(res.corrected_p)
        ]
        if finite_records:
            qvals = bh_qvalues([res.corrected_p for (_, _, res) in finite_records])
            for (row_idx, prereg, res), q_val in zip(finite_records, qvals):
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
        ),
        correction=correction,
    )
