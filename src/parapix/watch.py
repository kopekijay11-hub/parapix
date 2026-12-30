"""File-watching evaluator for Parapix (WO-031): ``parapix watch <file>``.

Additive front end only: polls a CSV file's mtime and size using stdlib
``os.stat`` and ``time.sleep`` (no daemonizing, no background service, no
network, no third-party watcher dependency). Re-runs ``check`` or ``review``
when the file changes and prints a timestamped line only when the plain
verdict state or PASS/FAIL changes.
"""

from __future__ import annotations

import csv
import io
import math
import os
import shlex
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from parapix import __version__
from parapix.batch import (
    DEFAULT_ALPHA,
    DEFAULT_MINIMUM_EFFECT,
    N_BOOT,
    N_PERM,
    _make_prereg,
)
from parapix.csv_loader import CsvLoadError, as_number, load_returns_csv
from parapix.evaluate import evaluate_mean, evaluate_sharpe
from parapix.json_output import JSON_SCHEMA_VERSION, _num, dumps_json
from parapix.plain import VerdictState, plain_verdict, render
from parapix.prereg import validate as validate_prereg
from parapix.review import _PNL_NAMES, ReviewError, _normalise, review_trades
from parapix.verdict import verdict

DEFAULT_INTERVAL = 60.0
MIN_INTERVAL = 5.0

STATE_MEANING = {
    VerdictState.STRONG: "the evidence for a real edge is strong",
    VerdictState.PROMISING: "the evidence is promising but not strong yet",
    VerdictState.NO_EVIDENCE: "no evidence of an edge",
    VerdictState.UNDERPOWERED: (
        "not enough power to tell; a non-result says little about the effect you declared"
    ),
    VerdictState.INSUFFICIENT_DATA: "not enough data for an honest verdict",
}


class WatchError(Exception):
    """A plain-English watch input or usage problem (exit code 2)."""


def detect_mode(path: Path) -> tuple[str, str]:
    """Auto-detect ``review`` (pnl-like header column present) vs ``check``."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise WatchError(
            f"cannot read {path} to auto-detect mode: {exc.strerror or exc}"
        ) from None
    except UnicodeDecodeError:
        raise WatchError(f"cannot read {path}: it is not a UTF-8 text file") from None

    rows = [row for row in csv.reader(io.StringIO(text)) if any(c.strip() for c in row)]
    if not rows:
        raise WatchError(f"{path} is empty; cannot auto-detect mode")

    first = rows[0]
    has_header = not all(as_number(cell) is not None for cell in first)
    if has_header and any(_normalise(cell) in _PNL_NAMES for cell in first):
        return "review", "auto-detected: review (pnl column found in header)"
    return "check", "auto-detected: check (no pnl column in header)"


def _evaluate_check(
    path: Path,
    *,
    metric: str,
    trials: int,
    search_space: str,
    minimum_effect: float,
    alpha: float,
    now: datetime,
) -> tuple[str, str, str, str, dict]:
    try:
        values = load_returns_csv(
            path,
            quiet=True,
            label=path.name,
            percent_error=(
                "{display}: values look like percentages (median |value| = {median_abs:g}); "
                "batch expects decimal returns"
            ),
        ).values
    except CsvLoadError as exc:
        raise WatchError(str(exc)) from None

    prereg = _make_prereg(
        path,
        metric=metric,
        minimum_effect=minimum_effect,
        alpha=alpha,
        trials=trials,
        search_space=search_space,
        now=now,
    )
    validate_prereg(prereg)
    if metric == "sharpe":
        results = evaluate_sharpe(values, prereg, n_boot=N_BOOT)
    else:
        n_perm = max(N_PERM, int(math.ceil(trials / alpha)) + 1)
        results = evaluate_mean(values, prereg, n_perm=n_perm, n_boot=N_BOOT)
    v = verdict(prereg, results)
    state = plain_verdict(prereg, results)
    report = render(prereg, results)

    lines = [
        f"Parapix watch (check): {path}",
        f"Metric: {metric}",
        f"Plain verdict: {state.value} - {STATE_MEANING[state]}",
        f"PASS/FAIL: {v['verdict']}",
        "Reasons:",
        *[f"  - {r}" for r in (v.get("reasons") or ["(none)"])],
        "Warnings:",
        *[f"  - {w}" for w in (v.get("warnings") or ["(none)"])],
        "",
        report.rstrip("\n"),
    ]
    short_info = f"metric={metric}, corrected_p={results.corrected_p:.6g}, n_obs={results.n_obs}"
    reproduce = " ".join(
        [
            "parapix",
            "watch",
            shlex.quote(str(path)),
            "--mode",
            "check",
            "--metric",
            metric,
            "--trials",
            str(trials),
            "--search-space",
            shlex.quote(search_space),
            "--minimum-effect",
            repr(float(minimum_effect)),
            "--alpha",
            repr(float(alpha)),
            "--once",
            "--yes",
        ]
    )
    payload = {
        "schema_version": JSON_SCHEMA_VERSION,
        "command": "watch",
        "parapix_version": __version__,
        "timestamp": _fmt_ts(now),
        "mode": "check",
        "metric": metric,
        "file": str(path),
        "plain_state": state.value,
        "pass_fail": v["verdict"],
        "corrected_p": _num(results.corrected_p),
        "alpha": _num(alpha),
        "n_obs": results.n_obs,
        "warnings": list(v.get("warnings") or []),
        "reasons": list(v.get("reasons") or []),
        "declaration": {
            "trials": trials,
            "search_space": search_space,
            "metric": metric,
            "minimum_effect": _num(minimum_effect),
        },
        "reproduce_command": reproduce,
    }
    return state.value, v["verdict"], "\n".join(lines) + "\n", short_info, payload


def _evaluate_review(
    path: Path,
    *,
    alpha: float,
    now: datetime,
) -> tuple[str, str, str, str, dict]:
    report = review_trades(path, alpha=alpha, now=now)
    state = plain_verdict(report.prereg, report.results)
    pass_fail = report.verdict_dict["verdict"]
    short_info = f"corrected_p={report.results.corrected_p:.6g}, n_obs={report.results.n_obs}"
    reproduce = " ".join(
        [
            "parapix",
            "watch",
            shlex.quote(str(path)),
            "--mode",
            "review",
            "--alpha",
            repr(float(alpha)),
            "--once",
            "--yes",
        ]
    )
    payload = {
        "schema_version": JSON_SCHEMA_VERSION,
        "command": "watch",
        "parapix_version": __version__,
        "timestamp": _fmt_ts(now),
        "mode": "review",
        "file": str(path),
        "plain_state": state.value,
        "pass_fail": pass_fail,
        "corrected_p": _num(report.results.corrected_p),
        "alpha": _num(alpha),
        "n_trades": report.n_trades,
        "warnings": list(report.verdict_dict.get("warnings") or []),
        "reasons": list(report.verdict_dict.get("reasons") or []),
        "declaration": {
            "type": "computed",
            "overall_tests": 1,
            "segment_tests": report.n_segment_tests,
            "bleed_tests": report.n_bleed_tests,
            "total_tests": report.total_tests,
            "search_space": report.prereg.search_space,
        },
        "reproduce_command": reproduce,
    }
    return state.value, pass_fail, report.render(), short_info, payload


def _fmt_ts(now: datetime) -> str:
    return now.strftime("%Y-%m-%dT%H:%M:%SZ")


def watch_file(
    file: str | Path,
    *,
    mode: str | None = None,
    mode_reason: str | None = None,
    metric: str | None = None,
    interval: float = DEFAULT_INTERVAL,
    trials: int | None = None,
    search_space: str | None = None,
    minimum_effect: float | None = None,
    alpha: float = DEFAULT_ALPHA,
    once: bool = False,
    quiet: bool = False,
    json_output: bool = False,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], datetime] | None = None,
    stat_fn: Callable[[Path], os.stat_result] = os.stat,
    emit: Callable[[str], None] = print,
    diag_emit: Callable[[str], None] | None = None,
    max_polls: int | None = None,
) -> tuple[int, int]:
    """Watch ``file`` for mtime+size changes and re-evaluate on change.

    Returns ``(runs, verdict_changes)``.
    """
    if not math.isfinite(interval) or interval < MIN_INTERVAL:
        raise WatchError(
            f"--interval must be at least {int(MIN_INTERVAL)} seconds (got {interval:g})"
        )
    if not (0.0 < alpha < 1.0):
        raise WatchError("--alpha must be strictly between 0 and 1")

    path = Path(file)
    if mode is None:
        resolved_mode, reason = detect_mode(path)
    else:
        if mode not in ("check", "review"):
            raise WatchError(f"invalid --mode {mode!r}; expected 'check' or 'review'")
        resolved_mode = mode
        reason = mode_reason or f"flag --mode {mode}"

    if resolved_mode == "check":
        resolved_metric = "sharpe" if metric is None else metric
        if resolved_metric not in ("sharpe", "mean"):
            raise WatchError(f"invalid --metric {resolved_metric!r}; expected 'sharpe' or 'mean'")
        if trials is None:
            raise WatchError("--trials is required in check mode")
        if trials < 1:
            raise WatchError("--trials must be at least 1")
        if search_space is None:
            raise WatchError("--search-space is required in check mode")
        eff = (
            DEFAULT_MINIMUM_EFFECT[resolved_metric]
            if minimum_effect is None
            else float(minimum_effect)
        )
        if not math.isfinite(eff) or eff < 0:
            raise WatchError("--minimum-effect must be finite and zero or positive")
    else:
        if metric is not None:
            raise WatchError("--metric is only supported in check mode, not review mode")
        resolved_metric = "mean"
        eff = 0.0

    now_fn = clock_fn or (lambda: datetime.now(timezone.utc))
    diag = diag_emit if diag_emit is not None else (
        (lambda msg: print(msg, file=sys.stderr)) if json_output else emit
    )
    diag(f"Mode: {resolved_mode} ({reason})")

    runs = 0
    verdict_changes = 0
    last_stat: tuple[int, int] | None = None
    last_verdict: tuple[str, str] | None = None
    last_error: str | None = None

    def _run_once() -> tuple[str, str, str, str, dict]:
        now = now_fn()
        if resolved_mode == "check":
            return _evaluate_check(
                path,
                metric=resolved_metric,
                trials=int(trials),  # type: ignore[arg-type]
                search_space=str(search_space),
                minimum_effect=eff,
                alpha=alpha,
                now=now,
            )
        return _evaluate_review(path, alpha=alpha, now=now)

    # Initial evaluation
    try:
        st = stat_fn(path)
        state_s, pf_s, summary, short_info, payload = _run_once()
        last_stat = (st.st_mtime_ns, st.st_size)
        last_verdict = (state_s, pf_s)
        runs += 1
        if json_output:
            emit(dumps_json({**payload, "event": "initial"}, compact=True))
        else:
            emit(summary.rstrip("\n"))
    except (WatchError, ReviewError, ValueError, OSError) as exc:
        if once:
            raise WatchError(str(exc)) from None
        last_error = str(exc)
        diag(f"[{_fmt_ts(now_fn())}] error: {last_error} (keeping watch)")

    if once:
        return runs, verdict_changes

    polls = 0
    try:
        while True:
            if max_polls is not None and polls >= max_polls:
                break
            sleep_fn(interval)
            polls += 1
            try:
                st = stat_fn(path)
            except OSError as exc:
                err_msg = f"cannot stat {path}: {exc.strerror or exc}"
                if err_msg != last_error:
                    last_error = err_msg
                    diag(f"[{_fmt_ts(now_fn())}] error: {err_msg} (keeping watch)")
                continue

            cur_stat = (st.st_mtime_ns, st.st_size)
            if last_stat is not None and cur_stat == last_stat:
                continue

            try:
                state_s, pf_s, summary, short_info, payload = _run_once()
            except (WatchError, ReviewError, ValueError, OSError) as exc:
                last_stat = cur_stat
                err_msg = str(exc)
                if err_msg != last_error:
                    last_error = err_msg
                    diag(f"[{_fmt_ts(now_fn())}] error: {err_msg} (keeping watch)")
                continue

            last_error = None
            last_stat = cur_stat
            runs += 1
            cur_verdict = (state_s, pf_s)
            ts = _fmt_ts(now_fn())

            if last_verdict is None:
                last_verdict = cur_verdict
                if json_output:
                    emit(dumps_json({**payload, "event": "initial"}, compact=True))
                else:
                    emit(summary.rstrip("\n"))
            elif cur_verdict != last_verdict:
                verdict_changes += 1
                if json_output:
                    emit(
                        dumps_json(
                            {
                                **payload,
                                "event": "verdict_changed",
                                "previous_state": last_verdict[0],
                                "previous_pass_fail": last_verdict[1],
                            },
                            compact=True,
                        )
                    )
                else:
                    emit(
                        f"[{ts}] VERDICT CHANGED: {last_verdict[0]} ({last_verdict[1]}) "
                        f"-> {cur_verdict[0]} ({cur_verdict[1]}) [{short_info}]"
                    )
                last_verdict = cur_verdict
            elif not quiet:
                diag(f"[{ts}] unchanged: {cur_verdict[0]} ({cur_verdict[1]}) [{short_info}]")
    except KeyboardInterrupt:
        pass

    diag(f"Stopped watching {path}: {runs} run(s), {verdict_changes} verdict change(s).")
    return runs, verdict_changes
