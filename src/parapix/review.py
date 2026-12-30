"""Trade-history audit for Parapix (WO-028): ``parapix review trades.csv``.

Parapix stays the referee. This module reports evidence about the user's own
past trades and which improvements the data supports -- it never recommends
picks, entries, or future trades. It is additive: it builds a preregistration
itself (the segment search is declared in ``search_space`` and counted in
``n_trials``/``n_candidates_tried``), calls the existing ``evaluate_mean`` for
the overall verdict, and uses the same one-sided sign-flip permutation
machinery (``permtest.permutation_pvalue``) for segment and bleed tests. No
statistic, test, or library behaviour elsewhere is changed.
"""

from __future__ import annotations

import csv
import dataclasses
import io
import math
import re
import shlex
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from parapix import __version__
from parapix.evaluate import evaluate_mean
from parapix.fdr import bh_qvalues
from parapix.permtest import permutation_pvalue
from parapix.plain import VerdictState, plain_verdict, render
from parapix.prereg import PreReg, validate as validate_prereg
from parapix.verdict import verdict

MIN_TRADES = 10
MIN_SEGMENT_N = 10
DEFAULT_ALPHA = 0.05
DEFAULT_CI_LEVEL = 0.95
DEFAULT_SEEDS = {"data": 20261216, "permutation": 20261217, "split": 20261218}
N_BOOT = 1999
N_PERM = 9999

STATE_MEANING = {
    VerdictState.STRONG: "the evidence for a real edge is strong",
    VerdictState.PROMISING: "the evidence is promising but not strong yet",
    VerdictState.NO_EVIDENCE: "no evidence of an edge",
    VerdictState.UNDERPOWERED: (
        "not enough power to tell; a non-result says little about the effect you declared"
    ),
    VerdictState.INSUFFICIENT_DATA: "not enough data for an honest verdict",
}

WEEKDAY_LABELS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
HOLDING_BUCKETS = ["<1h", "1-4h", "4-24h", ">24h"]

# Column roles -> normalised header names (lowercase, non-alphanumerics removed).
_PNL_NAMES = {
    "pnl", "profit", "pl", "net", "profitloss", "netprofit", "netpnl",
    "realizedpnl", "realisedpnl", "pnlusd", "profitusd", "netprofitloss",
}
_SYMBOL_NAMES = {"symbol", "ticker", "instrument", "sym"}
_DIRECTION_NAMES = {"direction", "side", "type", "dir"}
_TIME_NAMES = {
    "entrytime", "opentime", "time", "date", "entry", "open", "entrydate",
    "opendate", "datetime", "timestamp", "tradetime", "tradedate",
    "entrytimestamp", "opentimestamp",
}
_EXIT_TIME_NAMES = {
    "exittime", "closetime", "exitdate", "closedate", "endtime", "exit",
    "close", "exittimestamp", "closetimestamp", "enddate",
}

_ROLES = {
    "pnl": (_PNL_NAMES, "pnl, profit, pl or net", "--pnl-column"),
    "symbol": (_SYMBOL_NAMES, "symbol, ticker or instrument", "--symbol-column"),
    "direction": (_DIRECTION_NAMES, "direction, side or type", "--direction-column"),
    "time": (_TIME_NAMES, "entry_time, open_time, time or date", "--time-column"),
    "exit_time": (_EXIT_TIME_NAMES, "exit_time or close_time", "--exit-time-column"),
}


class ReviewError(Exception):
    """A plain-English input problem (the CLI maps this to exit code 2)."""


def _normalise(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _fmt(value) -> str:
    if value is None:
        return "None"
    if isinstance(value, float):
        return repr(float(value))
    return str(value)


@dataclass
class SegmentResult:
    family: str
    label: str
    n: int
    mean_pnl: float
    total_pnl: float
    win_rate: float
    tested: bool
    p_raw: float | None = None
    corrected_p: float | None = None
    # Negative-side (bleed) test: only computed for negative-mean tested segments.
    p_raw_neg: float | None = None
    corrected_p_neg: float | None = None
    state: str = "INSUFFICIENT_DATA"


@dataclass
class ReviewReport:
    path: Path
    alpha: float
    columns: dict  # role -> (index, header name, source text) or None
    skipped_families: list  # list of plain-English strings
    segments: list
    prereg: object
    results: object
    verdict_dict: dict
    state: object
    total_tests: int
    n_segment_tests: int  # positive-side segment tests
    n_bleed_tests: int  # negative-side segment tests
    n_trades: int
    mean_pnl: float
    total_pnl: float
    win_rate: float
    reproduce_command: str
    n_perm: int
    rendered_report: str = ""  # full plain render() of the overall evaluation
    unparseable_times: int = 0
    correction: str = "bonferroni"

    def render(self) -> str:
        return render_review(self)


def _read_table(path: Path):
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise ReviewError(f"cannot read {path}: {exc.strerror or exc}") from None
    except UnicodeDecodeError:
        raise ReviewError(f"cannot read {path}: it is not a UTF-8 text file") from None
    rows = [row for row in csv.reader(io.StringIO(text)) if any(c.strip() for c in row)]
    if not rows:
        raise ReviewError(f"{path} is empty: expected a CSV trade log with a header row")
    header = [c.strip() for c in rows[0]]
    # A header row names the columns; if every cell parses as a finite number
    # this is really data and column names (hence the pnl column) are unknowable.
    def _is_number(cell):
        try:
            value = float(cell)
        except (TypeError, ValueError):
            return False
        return math.isfinite(value)

    if all(_is_number(cell) for cell in header):
        raise ReviewError(
            f"{path} has no header row naming the columns; a trade log header is "
            "needed so the pnl column can be found (expected a header such as "
            "pnl, symbol, direction, entry_time)"
        )
    data = rows[1:]
    if not data:
        raise ReviewError(f"{path} has a header but no data rows (no trades)")
    width = len(header)
    for i, row in enumerate(data, start=1):
        if len(row) != width:
            raise ReviewError(
                f"{path}: data row {i} has {len(row)} field(s) but the header has "
                f"{width}; is a comma missing?"
            )
    return header, data


def _resolve_column(path, header, role, override):
    """Return (index, source) or None if the role is absent by auto-detection."""
    names, hint, flag = _ROLES[role]
    pretty = {"pnl": "pnl", "symbol": "symbol", "direction": "direction",
              "time": "entry time", "exit_time": "exit time"}[role]
    if override is not None:
        text = str(override).strip()
        # Exact header name, then case-insensitive name, then 0-based index.
        if text in header:
            return header.index(text), f"flag {flag} {text!r}"
        lowered = [h.lower() for h in header]
        if text.lower() in lowered:
            idx = lowered.index(text.lower())
            return idx, f"flag {flag} {text!r}"
        try:
            idx = int(text)
        except ValueError:
            idx = None
        if idx is not None:
            if not (0 <= idx < len(header)):
                raise ReviewError(
                    f"{flag} {idx} is out of range: this table has {len(header)} "
                    f"column(s), numbered 0 to {len(header) - 1}"
                )
            return idx, f"flag {flag} {text!r}"
        raise ReviewError(
            f"{flag} {override!r} not found; available columns: {', '.join(header)}"
        )
    candidates = [i for i, h in enumerate(header) if _normalise(h) in names]
    if len(candidates) > 1:
        found = ", ".join(repr(header[i]) for i in candidates)
        raise ReviewError(
            f"more than one column looks like the {pretty} column ({found}); "
            f"pass {flag} NAME to choose which one"
        )
    if len(candidates) == 1:
        return candidates[0], "auto-detected by name"
    return None


def _parse_time(text):
    if text is None:
        return None
    s = str(text).strip()
    if not s:
        return None
    # ISO 8601, including a trailing Z and offsets; the hour/weekday are read
    # as written (as-given), never converted.
    iso = s[:-1] + "+00:00" if s.endswith(("Z", "z")) else s
    try:
        return datetime.fromisoformat(iso)
    except ValueError:
        pass
    for fmt in (
        "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M",
        "%Y/%m/%d %H:%M:%S.%f", "%Y/%m/%d %H:%M:%S", "%Y/%m/%d %H:%M",
        "%Y-%m-%d", "%Y/%m/%d",
        "%m/%d/%Y %H:%M:%S", "%m/%d/%Y %H:%M", "%m/%d/%Y",
    ):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def _holding_bucket(seconds: float) -> str:
    if seconds < 3600:
        return "<1h"
    if seconds < 4 * 3600:
        return "1-4h"
    if seconds < 24 * 3600:
        return "4-24h"
    return ">24h"


def _segment_plain_state(corrected_p, alpha, tested):
    if not tested:
        return "INSUFFICIENT_DATA"
    if corrected_p is not None and corrected_p <= 0.2 * alpha:
        return "STRONG"
    if corrected_p is not None and corrected_p <= alpha:
        return "PROMISING"
    return "NO_EVIDENCE"


def _reproduce_command(path, columns, alpha, correction="bonferroni"):
    parts = ["parapix", "review", shlex.quote(str(path))]
    flag_for = {
        "pnl": "--pnl-column",
        "symbol": "--symbol-column",
        "direction": "--direction-column",
        "time": "--time-column",
        "exit_time": "--exit-time-column",
    }
    for role in ("pnl", "symbol", "direction", "time", "exit_time"):
        chosen = columns.get(role)
        if chosen is not None:
            parts += [flag_for[role], shlex.quote(chosen[1])]
    parts += ["--alpha", repr(float(alpha))]
    if correction != "bonferroni":
        parts += ["--correction", correction]
    parts += ["--yes"]
    return " ".join(parts)


def review_trades(
    path,
    *,
    alpha=DEFAULT_ALPHA,
    pnl_column=None,
    symbol_column=None,
    direction_column=None,
    time_column=None,
    exit_time_column=None,
    correction="bonferroni",
    now=None,
    n_perm=None,
    n_boot=N_BOOT,
) -> ReviewReport:
    path = Path(path)
    if not (0.0 < float(alpha) < 1.0):
        raise ReviewError("--alpha must be strictly between 0 and 1")
    alpha = float(alpha)
    if correction not in ("bonferroni", "bh"):
        raise ReviewError(
            f"invalid --correction {correction!r}; expected 'bonferroni' or 'bh'"
        )

    header, data = _read_table(path)

    overrides = {
        "pnl": pnl_column,
        "symbol": symbol_column,
        "direction": direction_column,
        "time": time_column,
        "exit_time": exit_time_column,
    }
    columns = {}
    for role in ("pnl", "symbol", "direction", "time", "exit_time"):
        resolved = _resolve_column(path, header, role, overrides[role])
        if resolved is None:
            columns[role] = None
        else:
            idx, source = resolved
            columns[role] = (idx, header[idx], source)

    if columns["pnl"] is None:
        raise ReviewError(
            f"{path}: no pnl column was found; look for a header named pnl, profit, "
            f"pl or net, or pass --pnl-column NAME. Available columns: {', '.join(header)}"
        )

    # One column cannot be two things in this review.
    used = {}
    for role in ("pnl", "symbol", "direction", "time", "exit_time"):
        chosen = columns[role]
        if chosen is None:
            continue
        idx = chosen[0]
        if idx in used:
            raise ReviewError(
                f"column {idx} ({chosen[1]!r}) was chosen as both the {used[idx]} "
                f"column and the {role} column; pass explicit --*-column flags to "
                "choose different columns"
            )
        used[idx] = role

    pnl_idx = columns["pnl"][0]
    pnls = []
    for i, row in enumerate(data, start=1):
        cell = row[pnl_idx]
        try:
            value = float(cell)
        except (TypeError, ValueError):
            value = None
        if value is None or not math.isfinite(value):
            raise ReviewError(
                f"{path}: data row {i}, pnl column {pnl_idx} ({columns['pnl'][1]!r}) "
                f"is {cell!r}, which is not a number"
            )
        pnls.append(value)
    if len(pnls) < MIN_TRADES:
        raise ReviewError(
            f"{path}: only {len(pnls)} trade(s); at least {MIN_TRADES} are needed "
            "for an honest review"
        )
    if all(v == pnls[0] for v in pnls):
        raise ReviewError(
            f"{path}: every pnl value is identical ({pnls[0]!r}); a constant series "
            "has no evidence to review"
        )

    def cell(role, row):
        chosen = columns[role]
        return row[chosen[0]].strip() if chosen is not None else None

    entry_times = []
    exit_times = []
    unparseable_times = 0
    for row in data:
        et = _parse_time(cell("time", row)) if columns["time"] is not None else None
        xt = _parse_time(cell("exit_time", row)) if columns["exit_time"] is not None else None
        if columns["time"] is not None and et is None:
            unparseable_times += 1
        entry_times.append(et)
        exit_times.append(xt)

    # --- Build segment groups (before any test, so the count is computed) ---
    groups = []  # (family, label, [indices]) in deterministic family/label order

    def add_groups(family, labels):
        by_label = {}
        for i, label in enumerate(labels):
            if label is None or label == "":
                continue
            by_label.setdefault(label, []).append(i)
        return by_label

    family_segment_counts = {}

    # symbol
    if columns["symbol"] is not None:
        by = add_groups("symbol", [cell("symbol", row) for row in data])
        for label in sorted(by):
            groups.append(("symbol", label, by[label]))
    # direction
    if columns["direction"] is not None:
        by = add_groups("direction", [cell("direction", row) for row in data])
        for label in sorted(by):
            groups.append(("direction", label, by[label]))
    # entry hour-of-day and weekday (entry time as given)
    if columns["time"] is not None:
        by_hour = add_groups(
            "entry hour-of-day",
            [f"{t.hour:02d}" if t is not None else None for t in entry_times],
        )
        for label in sorted(by_hour, key=lambda s: int(s)):
            groups.append(("entry hour-of-day", f"hour {label}", by_hour[label]))
        by_wd = add_groups(
            "weekday",
            [WEEKDAY_LABELS[t.weekday()] if t is not None else None for t in entry_times],
        )
        for label in WEEKDAY_LABELS:
            if label in by_wd:
                groups.append(("weekday", label, by_wd[label]))
    # holding-time bucket (both entry and exit times)
    if columns["time"] is not None and columns["exit_time"] is not None:
        labels = []
        for et, xt in zip(entry_times, exit_times):
            if et is None or xt is None:
                labels.append(None)
                continue
            try:
                seconds = (xt - et).total_seconds()
            except TypeError:
                # Mixed aware/naive stamps: use the wall-clock reading as given.
                seconds = (xt.replace(tzinfo=None) - et.replace(tzinfo=None)).total_seconds()
            labels.append(_holding_bucket(seconds) if seconds >= 0 else None)
        by_hold = add_groups("holding time", labels)
        for label in HOLDING_BUCKETS:
            if label in by_hold:
                groups.append(("holding time", label, by_hold[label]))

    segments = []
    for family, label, idxs in groups:
        values = [pnls[i] for i in idxs]
        n = len(values)
        total = float(sum(values))
        segments.append(
            SegmentResult(
                family=family,
                label=label,
                n=n,
                mean_pnl=total / n if n else 0.0,
                total_pnl=total,
                win_rate=(sum(1 for v in values if v > 0) / n) if n else 0.0,
                tested=n >= MIN_SEGMENT_N,
            )
        )
        family_segment_counts[family] = family_segment_counts.get(family, 0) + 1

    tested_segments = [s for s in segments if s.tested]
    n_segment_tests = len(tested_segments)
    bleed_segments = [s for s in tested_segments if s.mean_pnl < 0]
    n_bleed_tests = len(bleed_segments)
    total_tests = 1 + n_segment_tests + n_bleed_tests

    # --- Skipped families, stated never silently ---
    skipped = []
    if columns["symbol"] is None:
        skipped.append(
            "symbol segments: skipped — no symbol column was found "
            "(looked for symbol, ticker or instrument; pass --symbol-column NAME to use one)"
        )
    if columns["direction"] is None:
        skipped.append(
            "direction segments: skipped — no direction column was found "
            "(looked for direction, side or type; pass --direction-column NAME to use one)"
        )
    if columns["time"] is None:
        skipped.append(
            "entry hour-of-day segments: skipped — no entry time column was found "
            "(looked for entry_time, open_time, time or date; pass --time-column NAME to use one)"
        )
        skipped.append(
            "weekday segments: skipped — no entry time column was found "
            "(pass --time-column NAME to use one)"
        )
    if columns["time"] is None or columns["exit_time"] is None:
        if columns["time"] is None:
            why = "both an entry time column and an exit time column are needed"
        else:
            why = "an exit time column as well as the entry time column is needed"
        skipped.append(
            f"holding-time segments (<1h, 1-4h, 4-24h, >24h): skipped — {why} "
            "(looked for exit_time or close_time; pass --exit-time-column NAME to use one)"
        )

    # --- Auto-built prereg: the segment search IS the declaration ---
    if now is None:
        now = datetime.now(timezone.utc)
    created_utc = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    run_id = f"{path.stem or 'trades'}-review-{now.strftime('%Y%m%dT%H%M%SZ')}"
    fam_text = []
    for family in ("symbol", "direction", "entry hour-of-day", "weekday", "holding time"):
        if family in family_segment_counts:
            fam_text.append(f"{family} ({family_segment_counts[family]} segment(s))")
    fam_joined = "; ".join(fam_text) if fam_text else "no segment families supported by the columns"
    corr_label = (
        "Bonferroni correction"
        if correction == "bonferroni"
        else "Benjamini-Hochberg FDR correction"
    )
    search_space = (
        f"auto: review of {path.name}: 1 overall test + {n_segment_tests} segment "
        f"test(s) + {n_bleed_tests} bleed (negative-side) test(s) = {total_tests} "
        f"test(s) in the {corr_label}; segment families searched: {fam_joined}"
    )
    prereg = PreReg(
        run_id=run_id,
        created_utc=created_utc,
        hypothesis=f"mean pnl across trades in {path.name} is positive",
        metric="mean",
        minimum_effect=0.0,
        alpha=alpha,
        n_candidates_tried=int(total_tests),
        n_trials=int(total_tests),
        seeds=dict(DEFAULT_SEEDS),
        split_scheme="single_series",
        bars={"ci_level": DEFAULT_CI_LEVEL},
        code_version={"parapix_version": __version__, "git_sha": None, "dirty": None},
        search_space=search_space,
    )
    try:
        validate_prereg(prereg)
    except ValueError as exc:
        raise ReviewError(f"the review settings do not form a valid preregistration: {exc}") from None

    if n_perm is None:
        n_perm = max(N_PERM, int(math.ceil(total_tests / alpha)) + 1)

    try:
        results = evaluate_mean(pnls, prereg, n_perm=n_perm, n_boot=n_boot)
    except ValueError as exc:
        raise ReviewError(str(exc)) from None

    # --- Segment and bleed tests: same sign-flip machinery, same total ---
    perm_seed = DEFAULT_SEEDS["permutation"]
    neg_seed_offset = 100000
    bleed_index = 0
    # Map each segment back to its pnl values in group order.
    values_by_key = {}
    for (family, label, idxs), seg in zip(groups, segments):
        values_by_key[(family, label)] = [pnls[i] for i in idxs]
    for pos, seg in enumerate(tested_segments):
        values = values_by_key[(seg.family, seg.label)]
        seg.p_raw = permutation_pvalue(values, perm_seed + pos, n_perm=n_perm)
        if seg.mean_pnl < 0:
            seg.p_raw_neg = permutation_pvalue(
                [-v for v in values], perm_seed + neg_seed_offset + bleed_index, n_perm=n_perm
            )
            bleed_index += 1

    if correction == "bh":
        raw_pvals = [results.p_raw]
        raw_pvals.extend(seg.p_raw for seg in tested_segments)
        raw_pvals.extend(seg.p_raw_neg for seg in bleed_segments)
        qvals = bh_qvalues(raw_pvals)
        results = dataclasses.replace(results, corrected_p=qvals[0])
        for idx, seg in enumerate(tested_segments):
            seg.corrected_p = qvals[1 + idx]
            seg.state = _segment_plain_state(seg.corrected_p, alpha, True)
        for idx, seg in enumerate(bleed_segments):
            seg.corrected_p_neg = qvals[1 + n_segment_tests + idx]
    else:
        for seg in tested_segments:
            seg.corrected_p = min(1.0, seg.p_raw * total_tests)
            seg.state = _segment_plain_state(seg.corrected_p, alpha, True)
            if seg.mean_pnl < 0:
                seg.corrected_p_neg = min(1.0, seg.p_raw_neg * total_tests)

    v = verdict(prereg, results)
    state = plain_verdict(prereg, results)
    try:
        rendered_report = render(prereg, results)
    except Exception:
        rendered_report = ""

    reproduce = _reproduce_command(path, columns, alpha, correction=correction)

    return ReviewReport(
        path=path,
        alpha=alpha,
        columns=columns,
        skipped_families=skipped,
        segments=segments,
        prereg=prereg,
        results=results,
        verdict_dict=v,
        state=state,
        total_tests=total_tests,
        n_segment_tests=n_segment_tests,
        n_bleed_tests=n_bleed_tests,
        n_trades=len(pnls),
        mean_pnl=float(sum(pnls) / len(pnls)),
        total_pnl=float(sum(pnls)),
        win_rate=sum(1 for x in pnls if x > 0) / len(pnls),
        reproduce_command=reproduce,
        n_perm=n_perm,
        rendered_report=rendered_report,
        unparseable_times=unparseable_times,
        correction=correction,
    )


def _column_line(role, chosen):
    label = {
        "pnl": "pnl column",
        "symbol": "symbol column",
        "direction": "direction column",
        "time": "entry time column",
        "exit_time": "exit time column",
    }[role]
    if chosen is None:
        return f"  {label}: (none found)"
    idx, name, source = chosen
    return f"  {label}: {idx} ({name!r}) — {source}"


def _seg_line(seg, correction="bonferroni"):
    text = (
        f"{seg.family}={seg.label}: n={seg.n}, mean pnl={seg.mean_pnl:.6g}, "
        f"total pnl={seg.total_pnl:.6g}, win rate={seg.win_rate:.4g}"
    )
    if seg.tested:
        p_label = "q-value" if correction == "bh" else "corrected p"
        text += (
            f", raw p={_fmt(seg.p_raw)}, {p_label}={_fmt(seg.corrected_p)}, "
            f"plain state={seg.state}"
        )
        if seg.corrected_p_neg is not None:
            text += f", bleed (negative-side) {p_label}={_fmt(seg.corrected_p_neg)}"
    else:
        text += ", plain state=INSUFFICIENT_DATA"
    return text


def render_review(report: ReviewReport) -> str:
    lines = []
    lines.append(f"Parapix review: {report.path}")
    lines.append(
        "This review reports evidence about your past trades; it does not "
        "recommend picks, entries, or future trades."
    )
    lines.append("")
    lines.append("Columns used:")
    for role in ("pnl", "symbol", "direction", "time", "exit_time"):
        lines.append(_column_line(role, report.columns.get(role)))
    if report.columns.get("time") is not None:
        lines.append(
            "  Entry times are taken as given (timezone as-given; no conversion was applied)."
        )
        if report.unparseable_times:
            lines.append(
                f"  Note: {report.unparseable_times} entry time value(s) could not be read "
                "and were left out of the time-based segment families."
            )
    lines.append("")
    lines.append(f"Plain verdict: {report.state.value} - {STATE_MEANING[report.state]}")
    lines.append(f"PASS/FAIL: {report.verdict_dict.get('verdict')}")
    lines.append("Reasons:")
    for reason in report.verdict_dict.get("reasons") or ["(none)"]:
        lines.append(f"  - {reason}")
    lines.append("Warnings:")
    for warning in report.verdict_dict.get("warnings") or ["(none)"]:
        lines.append(f"  - {warning}")
    lines.append("")
    is_bh = report.correction == "bh"
    p_label = "q-value" if is_bh else "corrected p"
    lines.append("(a) Overall verdict")
    lines.append(
        f"  Trades reviewed: n={report.n_trades}, mean pnl={report.mean_pnl:.6g}, "
        f"total pnl={report.total_pnl:.6g}, win rate={report.win_rate:.4g}, "
        f"{p_label}={_fmt(report.results.corrected_p)} (raw p={_fmt(report.results.p_raw)}), "
        f"trials={report.total_tests}, alpha={report.alpha:g}."
    )
    if is_bh:
        lines.append(
            f"  Benjamini-Hochberg (BH) FDR correction: 1 overall test + {report.n_segment_tests} segment "
            f"test(s) + {report.n_bleed_tests} bleed (negative-side, sign-flipped) test(s) "
            f"= {report.total_tests} tests in total; q-values are computed across all {report.total_tests} "
            "raw p-values and plain state thresholds (STRONG <= 0.2*alpha, PROMISING <= alpha) are applied to q."
        )
        lines.append(
            "  Correction note: BH controls the False Discovery Rate (FDR -- the expected "
            "proportion of false discoveries among rejected tests), NOT the Family-Wise Error "
            "Rate (FWER) that Bonferroni controls."
        )
    else:
        lines.append(
            f"  Bonferroni correction: 1 overall test + {report.n_segment_tests} segment "
            f"test(s) + {report.n_bleed_tests} bleed (negative-side, sign-flipped) test(s) "
            f"= {report.total_tests} tests in total; every corrected p multiplies its raw p by {report.total_tests}."
        )
    lines.append(
        f"  Computed count: this review computed and tested {report.n_segment_tests} "
        f"segment(s) on the positive side and {report.n_bleed_tests} on the negative "
        f"(bleed) side, {report.total_tests - 1} segment-side tests in all, and that "
        "computed count is the correction above."
    )
    lines.append(
        "  Undeclared searching before this review (strategies you tried to produce "
        "these trades) is NOT corrected for here — only the segment search computed "
        "above is corrected for."
    )
    lines.append(f"  search_space: {report.prereg.search_space!r}")
    lines.append(f"  run_id: {report.prereg.run_id}")
    lines.append(f"  n_perm: {report.n_perm}")
    lines.append("")

    lines.append("Skipped segment families:")
    if report.skipped_families:
        for item in report.skipped_families:
            lines.append(f"  - {item}")
    else:
        lines.append("  - (none)")
    lines.append("")

    tested = [s for s in report.segments if s.tested]
    insufficient = [s for s in report.segments if not s.tested]
    lines.append("Every tested segment (n >= 10; smaller segments are listed separately below):")
    if tested:
        for seg in tested:
            lines.append(f"  - {_seg_line(seg, correction=report.correction)}")
    else:
        lines.append("  - (no segment had at least 10 trades)")
    lines.append("")
    lines.append(
        "Segments with too few trades (INSUFFICIENT_DATA — never tested, never ranked):"
    )
    if insufficient:
        for seg in insufficient:
            lines.append(
                f"  - {seg.family}={seg.label}: n={seg.n}, mean pnl={seg.mean_pnl:.6g}, "
                f"total pnl={seg.total_pnl:.6g}, win rate={seg.win_rate:.4g} — "
                "INSUFFICIENT_DATA (fewer than 10 trades)"
            )
    else:
        lines.append("  - (none)")
    lines.append("")

    lines.append("(b) Where the evidence is")
    lines.append(f"  Segments whose {p_label} <= alpha, ranked by {p_label}:")
    surviving = sorted(
        [s for s in tested if s.corrected_p is not None and s.corrected_p <= report.alpha],
        key=lambda s: (s.corrected_p, -s.total_pnl),
    )
    if surviving:
        for seg in surviving:
            lines.append(f"  - {_seg_line(seg, correction=report.correction)}")
    else:
        lines.append(
            "  No tested segment survives the correction at this alpha. "
            "That absence is the finding: the data do not support a segment improvement."
        )
    lines.append("")

    lines.append("(c) Where you bleed")
    bleed_label = (
        "negative-side q-value (sign-flipped pnl, counted in the same BH family)"
        if is_bh
        else "negative-side corrected p (sign-flipped pnl, counted in the same Bonferroni total)"
    )
    lines.append(
        "  Negative-mean segments with at least 10 trades, ranked by total loss "
        f"(largest loss first); 'supported' means the {bleed_label} is <= alpha:"
    )
    bleed = sorted(
        [s for s in tested if s.mean_pnl < 0], key=lambda s: s.total_pnl
    )
    if bleed:
        for seg in bleed:
            if seg.corrected_p_neg is not None and seg.corrected_p_neg <= report.alpha:
                verdict_word = "supported"
            else:
                verdict_word = "not distinguishable from noise"
            lines.append(
                f"  - {seg.family}={seg.label}: n={seg.n}, mean pnl={seg.mean_pnl:.6g}, "
                f"total pnl={seg.total_pnl:.6g}, win rate={seg.win_rate:.4g}, "
                f"bleed {p_label}={_fmt(seg.corrected_p_neg)} — {verdict_word}"
            )
    else:
        lines.append(
            "  No negative-mean segment with at least 10 trades was found."
        )
    lines.append("")

    lines.append("(d) Do not build rules on these")
    lines.append(
        "  Best-looking (positive-mean) segments that do NOT survive correction, "
        "ranked by mean pnl (best-looking first):"
    )
    not_surviving = sorted(
        [
            s
            for s in tested
            if s.mean_pnl > 0
            and not (s.corrected_p is not None and s.corrected_p <= report.alpha)
        ],
        key=lambda s: -s.mean_pnl,
    )
    if not_surviving:
        for seg in not_surviving:
            lines.append(
                f"  - {seg.family}={seg.label}: n={seg.n}, "
                f"mean pnl={seg.mean_pnl:.6g}, total pnl={seg.total_pnl:.6g}, "
                f"win rate={seg.win_rate:.4g}, {p_label}={_fmt(seg.corrected_p)} — "
                "does not survive correction; do not build a rule on this segment"
            )
    else:
        lines.append(
            "  (none — no positive-mean tested segment failed to survive correction)"
        )
    lines.append("")

    lines.append("(e) Reproduce this run non-interactively:")
    lines.append(f"  {report.reproduce_command}")
    return "\n".join(lines) + "\n"
