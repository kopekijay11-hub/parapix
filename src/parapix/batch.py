"""Batch folder evaluation for Parapix (WO-031): ``parapix batch <folder>``.

Additive front end only: reads every ``*.csv`` in a folder (non-recursive,
sorted by name), runs each through the same evaluation as ``parapix check``
with one shared trial declaration, ranks the results by plain evidence state
and corrected p-value, and continues past individual file failures.
"""

from __future__ import annotations

import csv
import io
import math
import shlex
import statistics
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from parapix import __version__
from parapix.evaluate import evaluate_mean, evaluate_sharpe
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

    def render(self) -> str:
        """Render the ranked evidence table, summary counts, and reproduce line."""
        lines = [
            f"Parapix batch: {self.folder}",
            f"Metric: {self.metric} | alpha: {self.alpha:g} | minimum_effect: {self.minimum_effect:g}",
            (
                f"Trials declared once for the batch: {self.trials} "
                f"(search_space={self.search_space!r}); "
                "per-file searching beyond this declaration is not corrected for."
            ),
            "",
        ]

        headers = ["file", "n_obs", "state", "PASS/FAIL", "corrected_p", "warnings"]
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


def _as_number(cell: str) -> float | None:
    try:
        value = float(cell)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return value


def _is_header(row: list[str]) -> bool:
    return not all(_as_number(cell) is not None for cell in row)


def load_returns_csv(path: Path) -> list[float]:
    """Load per-period decimal returns from the first numeric column of a CSV."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise BatchError(f"cannot read {path.name}: {exc.strerror or exc}") from None
    except UnicodeDecodeError:
        raise BatchError(f"cannot read {path.name}: it is not a UTF-8 text file") from None

    rows = [row for row in csv.reader(io.StringIO(text)) if any(c.strip() for c in row)]
    if not rows:
        raise BatchError(f"{path.name} is empty: expected a CSV with one row per period of returns")

    header = rows[0] if _is_header(rows[0]) else None
    data = rows[1:] if header is not None else rows
    width = len(header) if header is not None else len(data[0])
    if width == 0:
        raise BatchError(f"{path.name} has no columns")
    if not data:
        raise BatchError(f"{path.name} has a header but no data rows")
    for i, row in enumerate(data, start=1):
        if len(row) != width:
            raise BatchError(
                f"{path.name}: data row {i} has {len(row)} field(s) but the table has {width}"
            )

    col_idx = None
    for j in range(width):
        if all(_as_number(row[j]) is not None for row in data):
            col_idx = j
            break
    if col_idx is None:
        raise BatchError(f"{path.name}: no column is numeric in every row")

    values: list[float] = []
    for row in data:
        val = _as_number(row[col_idx])
        if val is None:
            raise BatchError(f"{path.name}: non-numeric value in column {col_idx}")
        values.append(val)

    if len(values) < MIN_ROWS:
        raise BatchError(
            f"{path.name}: only {len(values)} row(s) of returns; at least {MIN_ROWS} "
            "are needed for an honest verdict"
        )

    median_abs = statistics.median(abs(v) for v in values)
    if median_abs > PERCENT_MEDIAN_ABS:
        raise BatchError(
            f"{path.name}: values look like percentages (median |value| = {median_abs:g}); "
            "batch expects decimal returns"
        )
    return values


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
) -> str:
    return " ".join(
        [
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
            "--yes",
        ]
    )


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
    evaluated_count = 0

    for csv_path in csv_files:
        try:
            values = load_returns_csv(csv_path)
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
            evaluated_count += 1
        except (BatchError, ValueError, OSError) as exc:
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
        ),
    )
